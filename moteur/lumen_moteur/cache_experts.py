# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Cache des experts en mémoire, lus sur le SSD à la demande (docs/mlx-et-ssd.md).

  - Une « arène » : un seul grand tableau MLX uint8. Une place contient un expert tel qu'il est dans le GGUF :
    [gate | up | down], chaque matrice dans son format, à des décalages multiples de 256 octets. Formats et tailles
    sont lus dans l'en-tête, couche par couche : Flash-Next Q2_0 = 3 × 460 800 o partout ; CYBER-FROST = gate/up
    537 600 o en Q2_K + down 921 600 o en Q4_0 = 1 996 800 o ; Flash-Next IQ3_XXS = de 1 305 600 à 2 329 600 o selon
    la couche (gate/up en IQ2_XXS … IQ3_S, down en Q2_0 ou IQ4_NL). dispositions[l] décrit la couche l pour les noyaux.
  - Places de TAILLE VARIABLE : les couches dont l'expert a la même taille forment une « classe » ; chaque classe a ses
    places, exactement à sa taille, et son propre LRU. Le budget est partagé pour donner autant de places à chaque
    couche. Avec une seule taille (Flash-Next Q2_0, CYBER-FROST), il n'y a qu'une classe : même cache qu'avant. Avec
    une place unique dimensionnée sur le plus gros expert, Flash-Next IQ3_XXS perdait 25 % de la mémoire du cache.
  - Numéro de place : l'arène est découpée en « unités » de `unite` octets (le PGCD des tailles des classes ; une
    seule classe : la taille d'un expert, donc numéro de place = rang de la place). Une place commence à
    numéro × unite ; c'est le pas (Disposition.place) que les noyaux Metal multiplient par le numéro.
  - Les experts manquants sont lus DIRECTEMENT dans la mémoire de l'arène (vue NumPy sans copie de la mémoire MLX),
    par plusieurs fils en parallèle, avec le lecteur disque es.Lecteur (un par fichier du modèle) : sur Mac,
    os.preadv + fcntl(F_NOCACHE), les mêmes appels système qu'avant (~6,7 Go/s, ~4 800 experts/s mesurés sur ce Mac) ;
    Linux et Windows : voir es/lecteur.py.
  - Remplacement : le moins récemment utilisé (LRU) de la classe. Si tous les experts d'une classe sont protégés (ceux
    qu'une même demande utilise, jusqu'aux 512 d'une couche pour un prompt de ≤ 64 jetons), l'expert emprunte une
    place d'une classe plus grande ; la plus grande classe garde pour cela au moins 512 + 16 places.
  - charger(l, ids) rend le même résultat que Experts.charger : la puce graphique sépare échelles et codes
    (format affine 2 bits de MLX) pour les seules places demandées (noyaux.experts_affines, une passe).
  - Long prompt : deux zones tampon de 512 places de la plus grande taille (une par couche, en alternance).
    lancer_couche(l, zone) lit EN FOND tous les experts de la couche l absents du cache pendant que la puce calcule la
    couche précédente ; places_couche(l, zone) donne ensuite la place de chacun des 512 experts (cache ou zone
    tampon). Ces lectures n'évincent rien du cache : les experts « chauds » de la génération restent en place.
    Hors long prompt, la mémoire des zones est prêtée au cache, découpée en places de chaque classe. Une arène a ses
    zones dès qu'elle tient les zones et la moitié d'une zone en plus (_octets_min_zones : 2,78 Gio pour Flash-Next
    IQ3_XXS ; 4,44 Gio avant le 08/12/2026, ce qui les faisait perdre à l'arène d'econome réduite).
  - Changement de taille à chaud (redimensionner : réglage de mémoire, arène élastique d'un long contexte) : les plus
    récents sont relus dans la nouvelle arène ; ceux qui n'y tiennent pas sont retenus et reviennent en premier, en
    fond, quand elle regrandit.

  - Lecture d'avance (décembre 2026, lecture_avance.py) : anticiper(l, ids, limite) lit EN FOND (FILS_AVANCE fils à
    part) des experts que la couche l demandera probablement, dans des places RÉSERVÉES de leur classe (AVANCE_PAR_CLASSE,
    hors du LRU et jamais dans les zones tampon). Une demande qui en trouve un attend la fin de sa lecture (celles pas
    encore commencées passent dans ses lectures urgentes), puis il entre dans le LRU et la classe reprend une place
    réservée au bout froid du LRU (comme l'aurait fait le défaut évité). Ceux qu'aucune demande ne prend sont abandonnés
    (places rendues) sans avoir rien évincé. stats()["lecture_avance"] : lancées, utiles, perdues, annulées.

Variable LUMEN_PLACES_UNIFORMES=1 (diagnostic, mesures) : une seule taille de place, celle du plus gros expert de
toutes les couches, comme avant le 26/11/2026.

Précaution : MLX calcule de façon paresseuse. Une place ne doit pas être réécrite tant qu'un calcul qui la lit n'a
pas été évalué ; le modèle évalue chaque couche (mx.eval) avant de charger les experts de la suivante, et une même
demande n'évince jamais un expert qu'elle utilise.
"""
from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from . import noyaux
from .es.lecteur import Lecteur
from .gguf import Gguf

PROJECTIONS = ("gate", "up", "down")
CONTOURNER_CACHE_SYSTEME = True   # lectures des experts hors du cache de fichiers (macOS : F_NOCACHE) : la RAM sert à l'arène
ALIGNEMENT = 256          # chaque matrice d'une place commence à un multiple de 256 octets (lectures alignées du GPU)
MIN_PLACES = 16           # places au moins par classe
MARGE = 16                # la plus grande classe : au moins `nombre` (512) + MARGE places (voir _place_libre)
AVANCE_PAR_CLASSE = 24    # lecture d'avance (lecture_avance.py) : places réservées par classe, hors du LRU (un expert lu
                          # d'avance et jamais demandé n'évince donc rien du cache) ; au plus 1/16 des places de la classe
FILS_AVANCE = 4           # fils des lectures d'avance (le SSD sature dès 4 ; les demandes ont leurs 16 fils à elles)
RESTE_ZONES = 0.5         # arène avec zones tampon : au moins les zones et la moitié d'une zone pour le cache
                          # (_octets_min_zones : 2,8 Gio pour Flash-Next IQ3_XXS, sous le plancher d'econome)


def _aligner(n: int) -> int:
    return -(-n // ALIGNEMENT) * ALIGNEMENT


def places_uniformes() -> bool:
    return os.environ.get("LUMEN_PLACES_UNIFORMES") == "1"


class _Classe:
    """Les places d'une taille donnée : places libres et LRU des experts qui y sont (clé (couche, expert))."""

    def __init__(self, taille: int, couches: list[int]):
        self.taille = taille                      # octets par place
        self.couches = couches                    # couches dont l'expert a cette taille
        self.quota = 0                            # places du cache (hors zones prêtées)
        self.libres: list[int] = []               # numéros de place libres (le prochain servi en fin de liste)
        self.lru: OrderedDict[tuple[int, int], int] = OrderedDict()   # du plus ancien au plus récent
        self.avance: list[int] = []               # places libres réservées à la lecture d'avance (hors du LRU)


class ExpertsEnCache:
    def __init__(self, modele: Gguf, budget_gio: float = 12.0, fils: int = 16, zones: int = 2,
                 nb_couches: int | None = None, uniformes: bool | None = None, profil: np.ndarray | None = None):
        """budget_gio : taille totale de l'arène (cache + zones tampon du prompt). nb_couches : couches de la passe
        avant (les couches en plus, comme la couche MTP « blk.48 » de CYBER-FROST, sont ignorées). uniformes : une
        seule taille de place (par défaut : variable LUMEN_PLACES_UNIFORMES). profil : usage des experts (couches ×
        experts, outils/profil.py --calibrer) ; il règle la part de chaque classe (_parts), sinon autant par couche."""
        self.modele = modele
        # Format et taille de chaque matrice d'expert, lus dans l'en-tête :
        # (couche, proj) → (lecteur du fichier, offset, octets/expert)
        self._lecteurs: dict = {}                                              # fichier du modèle → Lecteur
        self._debut: dict[tuple[int, str], tuple[Lecteur, int, int]] = {}
        formats: dict[int, list[str]] = {}
        octets: dict[int, list[int]] = {}
        dims = None
        for nom, tt in modele.tenseurs.items():
            if not (nom.endswith("_exps.weight") and nom.startswith("blk.")):
                continue
            l, proj = int(nom.split(".")[1]), nom.split(".")[2][4:-5]          # « ffn_gate_exps » → « gate »
            if proj not in PROJECTIONS or (nb_couches is not None and l >= nb_couches):
                continue
            if len(tt.dims) != 3:
                raise ValueError(f"{nom} : forme {tt.dims}, attendu [entrée, sortie, experts]")
            if proj == "gate":
                dims = tt.dims
            if tt.fichier not in self._lecteurs:
                self._lecteurs[tt.fichier] = Lecteur(tt.fichier, sans_cache=CONTOURNER_CACHE_SYSTEME)
            par_expert = tt.nb_octets // tt.dims[2]
            self._debut[(l, proj)] = (self._lecteurs[tt.fichier], tt.offset, par_expert)
            formats.setdefault(l, ["", "", ""])[PROJECTIONS.index(proj)] = tt.nom_type
            octets.setdefault(l, [0, 0, 0])[PROJECTIONS.index(proj)] = par_expert
        if dims is None:
            raise ValueError("aucune matrice d'experts (ffn_gate_exps) dans ce modèle")
        for l, f in formats.items():
            if "" in f:
                raise ValueError(f"couche {l} : il manque une des matrices d'experts gate/up/down")
        self.entree, self.largeur, self.nombre = dims                          # 2560, 640, 512
        self.k = int(modele.meta.get(f"{modele.meta.get('general.architecture', '')}.expert_used_count", 10))

        # Rangement d'une place, couche par couche : [gate | up | down], chaque matrice alignée sur 256 octets.
        self.uniformes = places_uniformes() if uniformes is None else uniformes
        if self.uniformes:                                                     # une taille : le plus gros de chaque matrice
            plus_gros = [max(o[k] for o in octets.values()) for k in range(3)]
            octets = {l: list(plus_gros) for l in octets}
        debuts, tailles = {}, {}
        for l, o in octets.items():
            a = [_aligner(x) for x in o]
            debuts[l], tailles[l] = (0, a[0], a[0] + a[1]), sum(a)
        self.tailles = tailles                                                 # octets par place, par couche
        self.taille = max(tailles.values())                                    # plus grande place (Flash-Next Q2_0 : 1 382 400)
        self.taille_moyenne = sum(tailles.values()) / len(tailles)
        self.unite = math.gcd(*tailles.values())                               # pas des numéros de place
        self.dispositions = {
            l: noyaux.Disposition(tuple(f), debuts[l], self.unite, self.entree, self.largeur)
            for l, f in formats.items()}

        # Classes : une par taille de place, de la plus petite à la plus grande
        par_taille: dict[int, list[int]] = {}
        for l in sorted(tailles):
            par_taille.setdefault(tailles[l], []).append(l)
        self.classes = [_Classe(t, c) for t, c in sorted(par_taille.items())]
        self._classe_de = {l: i for i, c in enumerate(self.classes) for l in c.couches}
        self._ou: dict[tuple[int, int], int] = {}                              # expert en cache → classe qui le loge
        self.octets_zone = self.nombre * self.taille                           # une zone tampon : 512 plus grandes places
        self._nb_zones = zones

        self._verrou = threading.Lock()
        self._fils = ThreadPoolExecutor(fils, thread_name_prefix="experts")
        self._fils_fond = ThreadPoolExecutor(4, thread_name_prefix="experts-fond")   # préchauffage en fond
        self._fils_avance = ThreadPoolExecutor(FILS_AVANCE, thread_name_prefix="experts-avance")
        # Lecture d'avance (anticiper) : (couche, expert) → (classe, place réservée, lectures) ; pas encore demandés
        self._vol: dict[tuple[int, int], tuple[int, int, list]] = {}
        self.avance = {"lancees": 0, "utiles": 0, "perdues": 0, "annulees": 0, "attente_s": 0.0}
        # Lecture d'un prompt par l'union des experts choisis (lancer_experts, places_experts) : lancés en fond (prédits),
        # utiles (prédits et demandés), urgents (demandés sans avoir été prédits), inutiles (prédits à tort)
        self.prompt = {"lances": 0, "utiles": 0, "urgents": 0, "inutiles": 0}
        self._proteges: set[tuple[int, int]] = set()                         # mode cache : jamais évincés
        self._en_lecture: dict[tuple[int, int], list] = {}                    # mode cache : lus en fond dans le cache
        self._froids: set[tuple[int, int]] = set()                            # mode cache : lus par le segment (au bout
                                                                               # froid une fois la protection levée)
        self._fond: threading.Thread | None = None
        self._stop_fond = threading.Event()
        self.trouves = self.lus = 0
        self.usage = np.zeros((1 + max(l for l, _ in self._debut), self.nombre), dtype=np.int64)  # demandes par expert
        self._en_fond: dict[int, tuple[int, dict]] = {}                       # zone → (couche, {expert: lectures})
        self._profil = profil if profil is not None and profil.shape == self.usage.shape else None
        self._oublies: list[list[tuple[int, int]]] = []                       # redimensionner : par classe, experts
                                                                               # qu'une réduction a fait sortir
        self.arene = None
        self._construire(budget_gio)

    def _construire(self, budget_gio: float) -> None:
        """Arène neuve et vide pour `budget_gio` : zones tampon (2 × 512 places de la plus grande taille) puis places
        du cache de chaque classe (selon _parts) ; la mémoire des zones est ensuite prêtée au cache."""
        total = int(budget_gio * 2**30)
        self.budget_gio = budget_gio
        # Arène trop petite : pas de zone (un long prompt est alors lu « à la demande », sans lecture en fond)
        self.zones = self._nb_zones if total >= self._octets_min_zones() else 0
        self._poids = self._parts(total)
        # Garantie d'emprunt (voir _place_libre) : sans zones, elle doit tenir dans le cache lui-même ; avec des zones,
        # leur mémoire, prêtée au cache pendant la génération, la complète (rendre_zones).
        quotas = self._decouper(total - self.zones * self.octets_zone, garantie=0 if self.zones else self._besoin())
        quotas = [max(MIN_PLACES, q) for q in quotas]
        if self.zones:
            # Petit cache à côté des zones (arène réduite) : les MIN_PLACES de chaque classe ne doivent pas faire
            # dépasser le budget ; on les reprend aux classes qui ont le plus de places
            exces = sum(q * c.taille for q, c in zip(quotas, self.classes)) - (total - self.zones * self.octets_zone)
            for i in sorted(range(len(quotas)), key=lambda i: -quotas[i] * self.classes[i].taille):
                if exces <= 0:
                    break
                n = min(quotas[i] - MIN_PLACES, -(-exces // self.classes[i].taille))
                quotas[i] -= n
                exces -= n * self.classes[i].taille
        for c, q in zip(self.classes, quotas):
            c.quota, c.libres, c.lru = q, [], OrderedDict()
        self._ou.clear()
        self._en_fond.clear()
        self.places = sum(c.quota for c in self.classes)                       # places du cache (hors zones)
        debut, pos = [], 0
        for c in self.classes:
            debut.append(pos)
            pos += c.quota * c.taille
        self.debut_zones = pos                                                 # octets ; multiple de self.unite
        octets_arene = pos + self.zones * self.octets_zone
        self.arene = mx.zeros((octets_arene // self.unite, self.unite), dtype=mx.uint8)
        mx.eval(self.arene)
        self._vue = np.array(self.arene, copy=False)                           # même mémoire, modifiable par le CPU
        self._plat = self._vue.reshape(-1)                                     # vue à plat (aucune copie)
        for c, d in zip(self.classes, debut):
            c.libres = [(d + i * c.taille) // self.unite for i in range(c.quota - 1, -1, -1)]
        self._vol.clear()
        self.rendre_zones()                                                    # hors long prompt : places du cache
        # Places de la lecture d'avance : prises dans le cache lui-même (jamais dans les zones tampon, reprises par les
        # longs prompts), sans toucher à la garantie d'emprunt de la plus grande classe (_besoin)
        limite = self.debut_zones // self.unite
        for c in self.classes:
            n_av = min(AVANCE_PAR_CLASSE, c.quota // 16)
            if c is self.classes[-1] and len(self.classes) > 1:
                n_av = min(n_av, max(0, len(c.libres) - self._besoin()))
            c.avance = [p for p in c.libres if p < limite][:n_av]
            for p in c.avance:
                c.libres.remove(p)

    def _octets_min_zones(self) -> int:
        """Arène la plus petite qui garde ses zones tampon : les zones, plus RESTE_ZONES d'une zone pour le cache
        pendant un long prompt (ses experts ne servent alors qu'à éviter quelques lectures ; hors long prompt, les
        zones lui sont prêtées et il retrouve toute l'arène). Avant le 08/12/2026 : deux fois les zones (4,4 Gio pour
        Flash-Next IQ3_XXS) ; l'arène d'econome réduite pour un long contexte (jusqu'à 2,8 Gio) les perdait, et un
        prompt de 7 218 jetons se lisait en 108 s au lieu d'≈ 50 (journal de Lumen)."""
        return self._nb_zones * self.octets_zone + int(RESTE_ZONES * self.octets_zone) if self._nb_zones else 0

    def budget_min_zones_gio(self) -> float:
        """_octets_min_zones en Gio (modele.Modele.plancher_arene : l'arène élastique ne descend pas en dessous)."""
        return self._octets_min_zones() / 2**30

    def _besoin(self) -> int:
        """Places qu'il faut à la plus grande classe pour qu'une demande (jusqu'aux 512 experts d'une couche) trouve
        toujours de quoi se loger (une seule classe : aucune contrainte de plus qu'avant)."""
        return self.nombre + MARGE if len(self.classes) > 1 else 0

    def _parts(self, octets: int) -> list[float]:
        """Part de chaque classe : le nombre de places qu'elle mérite pour une arène de `octets`. Sans profil, autant
        par couche (le nombre de couches de la classe). Avec un profil d'usage : les experts les plus demandés
        d'abord, toutes couches confondues, jusqu'à remplir l'arène (chacun coûte sa taille) ; une couche aux choix
        dispersés reçoit plus de places qu'une couche qui revient toujours aux mêmes experts. Le classement ne divise
        pas par la taille : un défaut de cache coûte la lecture de l'expert sur le SSD, proportionnelle à sa taille,
        donc garder un gros expert demandé n fois évite autant de lecture par octet qu'un petit demandé n fois."""
        if self._profil is None or len(self.classes) == 1:
            return [float(len(c.couches)) for c in self.classes]
        couches = sorted(self.tailles)
        u = -np.sort(-self._profil[couches].astype(np.float64), axis=1)        # chaque couche : du plus au moins demandé
        s = np.array([self.tailles[l] for l in couches], np.float64)
        rang = np.broadcast_to(np.arange(self.nombre), u.shape)
        # Plus demandé d'abord ; à égalité (experts jamais vus, notamment), chaque couche à tour de rôle
        ordre = np.lexsort((rang.reshape(-1), -u.reshape(-1)))
        cumul = np.cumsum(np.repeat(s, self.nombre)[ordre])
        n = np.bincount(ordre[: int(np.searchsorted(cumul, octets, "right"))] // self.nombre, minlength=len(couches))
        par_couche = dict(zip(couches, n.tolist()))
        return [max(1.0, float(sum(par_couche[l] for l in c.couches))) for c in self.classes]

    def _decouper(self, octets: int, garantie: int) -> list[int]:
        """Nombre de places de chaque classe dans `octets`, selon les parts (_parts) ; la plus grande classe en
        reçoit au moins `garantie` si le budget le permet ; le reste d'octets en places de la plus petite taille."""
        classes, w = self.classes, self._poids
        somme = sum(c.taille * p for c, p in zip(classes, w))
        n = [int(max(0, octets) * p // somme) for p in w]
        grande = classes[-1]
        if len(classes) > 1 and n[-1] < garantie and octets >= 2 * garantie * grande.taille:
            n[-1] = garantie
            reste = octets - garantie * grande.taille
            somme = sum(c.taille * p for c, p in zip(classes[:-1], w[:-1]))
            for i in range(len(classes) - 1):
                n[i] = int(reste * w[i] // somme)
        reste = octets - sum(q * c.taille for q, c in zip(n, classes))
        if reste > 0:
            n[0] += reste // classes[0].taille
        return n

    # ---------- lecture sur le SSD

    def tranche(self, place: int, debut: int, n: int) -> np.ndarray:
        """Les n octets de la place `place` à partir de `debut` (vue NumPy sur l'arène, sans copie)."""
        a = place * self.unite + debut
        return self._plat[a : a + n]

    def _lire(self, travail: tuple[int, int, int, int]) -> None:
        """Lit la matrice k de l'expert e de la couche l à sa place dans l'arène (sur Mac : un seul os.preadv, comme
        avant ; une lecture incomplète lève es.lecteur.LectureIncomplete, une OSError)."""
        place, l, e, k = travail
        lecteur, debut, taille = self._debut[(l, PROJECTIONS[k])]
        lecteur.lire(debut + e * taille, taille, self.tranche(place, self.dispositions[l].debuts[k], taille))

    def _place_libre(self, l: int, proteges) -> tuple[int, int]:
        """(classe, place) où ranger un expert de la couche l : une place libre de sa classe, sinon celle de son plus
        ancien expert non protégé ; si tous le sont, une place d'une classe plus grande (libre, puis la plus ancienne).
        """
        i = self._classe_de[l]
        for j in range(i, len(self.classes)):
            c = self.classes[j]
            if c.libres:
                return j, c.libres.pop()
            for ancien in c.lru:
                if ancien not in proteges:
                    del self._ou[ancien]
                    return j, c.lru.pop(ancien)
        raise RuntimeError("cache d'experts trop petit : aucune place libérable")

    def _ranger(self, cle: tuple[int, int], j: int, place: int) -> None:
        self.classes[j].lru[cle] = place
        self._ou[cle] = j

    def _place_en_cache(self, cle: tuple[int, int]) -> int | None:
        j = self._ou.get(cle)
        return None if j is None else self.classes[j].lru[cle]

    def places_de(self, l: int, ids: list[int], froid: bool = False, chauds=()) -> list[int]:
        """Les places des experts demandés, après avoir lu sur le SSD ceux qui manquent.
        froid : segment de prompt lu « à la demande » (modele.SEUIL_COUCHE) ; ses experts ne chassent pas ceux de la
        génération : ceux qu'il lit vont au bout FROID du LRU (évincés les premiers) et ceux qu'il trouve ne remontent
        pas, sauf `chauds` (les experts des derniers jetons du prompt, qui serviront aux premiers mots de la réponse ;
        comme adopter pour la lecture couche par couche). Sans cela, un segment de 65 à 256 jetons (5 000 à 11 000
        experts lus) vidait le cache d'econome de ses experts chauds : génération suivante 3 à 9 % plus lente."""
        with self._verrou:
            places, travaux, attendre = [], [], []
            demandes = {(l, e) for e in ids} | set(self._vol)          # jamais évincé : en cours de lecture d'avance
            self.usage[l, ids] += 1
            for e in ids:
                cle = (l, e)
                chaud = not froid or e in chauds
                if cle in self._vol:                                    # lu d'avance (lecture_avance.py) : il entre
                    place = self._adopter_avance(cle, demandes, travaux, attendre)   # dans le cache
                    places.append(place)
                    continue
                j = self._ou.get(cle)
                if j is not None:
                    lru = self.classes[j].lru
                    if chaud:
                        lru.move_to_end(cle)
                    place = lru[cle]
                    self.trouves += 1
                else:
                    j, place = self._place_libre(l, demandes)
                    self._ranger(cle, j, place)
                    if not chaud:
                        self.classes[j].lru.move_to_end(cle, last=False)
                    travaux += [(place, l, e, k) for k in range(3)]
                    self.lus += 1
                places.append(place)
            if travaux:
                list(self._fils.map(self._lire, travaux))
            if attendre:
                t0 = time.perf_counter()
                for f in attendre:
                    f.result()
                self.avance["attente_s"] += time.perf_counter() - t0
            self._recycler_avance(l)
            return places

    # ---------- lecture d'avance des experts de la couche suivante (lecture_avance.py, décembre 2026)

    def anticiper(self, l: int, ids, limite: int) -> int:
        """Lance EN FOND (FILS_AVANCE fils, à part de ceux des demandes) la lecture d'au plus `limite` experts de `ids`
        (couche l, le plus probable d'abord) absents du cache, chacun dans une place réservée de sa classe (hors du
        LRU : un expert lu d'avance et jamais demandé n'évince rien). Une demande qui le trouve (places_de) attend la
        fin de sa lecture, puis il entre dans le cache comme un autre ; sinon sa place est rendue (_recycler_avance).
        Rend le nombre de lectures lancées. Les places des experts de la demande en cours ne sont jamais touchées."""
        lances = 0
        with self._verrou:
            c = self.classes[self._classe_de[l]]
            for e in ids:
                if lances >= limite or not c.avance:
                    break
                cle = (l, int(e))
                if cle in self._ou or cle in self._vol:
                    continue
                place = c.avance.pop()
                lectures = [self._fils_avance.submit(self._lire, (place, l, int(e), k)) for k in range(3)]
                self._vol[cle] = (self._classe_de[l], place, lectures)
                lances += 1
            self.avance["lancees"] += lances
        return lances

    def _adopter_avance(self, cle, demandes, travaux: list, attendre: list) -> int:
        """Sous le verrou : l'expert `cle`, lu d'avance, entre dans le cache à sa place (ses lectures pas encore
        commencées sont annulées et passent dans les lectures urgentes de la demande) ; la classe récupère une place
        réservée en reprenant la plus ancienne du LRU (ou une libre), comme l'aurait fait le défaut évité."""
        j, place, lectures = self._vol.pop(cle)
        l, e = cle
        for k, f in enumerate(lectures):
            if f.cancel():
                travaux.append((place, l, e, k))
            else:
                attendre.append(f)
        self._ranger(cle, j, place)
        self.lus += 1                                                   # lu sur le SSD, mais d'avance
        self.avance["utiles"] += 1
        # La classe récupère une place réservée, prise dans le cache lui-même et JAMAIS dans les zones tampon (un long
        # prompt les reprend, puis rendre_zones les rend au cache : la place serait alors à deux endroits à la fois)
        c, limite = self.classes[j], self.debut_zones // self.unite
        libre = next((i for i in range(len(c.libres) - 1, -1, -1) if c.libres[i] < limite), None)
        if libre is not None:
            c.avance.append(c.libres.pop(libre))
        else:
            for ancien, p in c.lru.items():
                if ancien not in demandes and p < limite:
                    del self._ou[ancien]
                    del c.lru[ancien]
                    c.avance.append(p)
                    break
        return place

    def _recycler_avance(self, l: int | None = None, attendre: bool = False) -> None:
        """Sous le verrou : les lectures d'avance des couches ≤ l (toutes si l est None) qu'aucune demande n'a prises
        sont abandonnées (mauvaise prédiction) : annulées si elles n'ont pas commencé, et leur place rendue une fois
        la lecture finie (attendre=True : on attend les lectures commencées)."""
        for cle in [k for k in self._vol if l is None or k[0] <= l]:
            j, place, lectures = self._vol[cle]
            annulees = [f.cancel() for f in lectures]
            if attendre:
                for f, a in zip(lectures, annulees):
                    if not a:
                        f.result()
            if all(a or f.done() for f, a in zip(lectures, annulees)):
                del self._vol[cle]
                self.classes[j].avance.append(place)
                self.avance["perdues" if not any(annulees) else "annulees"] += 1

    def finir_anticipations(self) -> None:
        """Fin d'une passe (et avant toute opération sur l'arène entière) : plus aucune lecture d'avance en vol."""
        with self._verrou:
            self._recycler_avance(None, attendre=True)

    def charger(self, l: int, ids: list[int], froid: bool = False, chauds=()) -> dict[str, tuple[mx.array, mx.array, mx.array]]:
        """Même résultat que Experts.charger : {"gate"|"up"|"down": (codes, échelles, biais)} dans l'ordre de `ids`.
        Experts Q2_0 seulement (format affine 2 bits de MLX) ; les autres formats passent par noyaux.moe_experts.
        froid, chauds : voir places_de."""
        places = self.places_de(l, ids, froid, chauds) if froid else self.places_de(l, ids)
        return noyaux.experts_affines(self.arene, mx.array(np.asarray(places, dtype=np.int32)), self.dispositions[l])

    # ---------- état du cache (tests, mesures)

    def en_cache(self, l: int, e: int) -> bool:
        return (l, e) in self._ou

    def nb_libres(self) -> int:
        return sum(len(c.libres) for c in self.classes)

    def ordre(self) -> list[tuple[int, int]]:
        """Experts en cache, classe par classe, du moins au plus récemment utilisé."""
        return [cle for c in self.classes for cle in c.lru]

    # ---------- long prompt : couche entière, lue en fond dans une zone tampon

    def _zone(self, zone: int) -> int:
        """Premier octet de la zone tampon `zone`."""
        return self.debut_zones + zone * self.octets_zone

    def liberer_zones(self) -> None:
        """Avant un long prompt : les zones tampon, prêtées au cache pendant la génération, lui sont reprises (les
        experts qui y étaient sont oubliés). Aucun calcul en cours ne doit lire l'arène."""
        self.finir_anticipations()
        debut = self.debut_zones // self.unite
        with self._verrou:
            for c in self.classes:
                for cle in [k for k, place in c.lru.items() if place >= debut]:
                    del c.lru[cle]
                    del self._ou[cle]
                c.libres = [place for place in c.libres if place < debut]
                c.avance = [place for place in c.avance if place < debut]          # (jamais dans les zones)

    def rendre_zones(self) -> None:
        """Après un long prompt (et au départ) : la mémoire des zones tampon sert de places de cache en plus, découpée
        en places de chaque classe (selon _parts, comme le cache, la plus grande classe complétée jusqu'à la
        garantie d'emprunt ; une seule classe : 2 × 512 places, comme avant)."""
        for zone in list(self._en_fond):                                       # plus aucune lecture en vol vers les
            self._attendre_zone(zone)                                          # zones (elles redeviennent du cache)
        if not self.zones:
            return
        grande = self.classes[-1]
        nombres = self._decouper(self.zones * self.octets_zone, garantie=max(0, self._besoin() - grande.quota))
        with self._verrou:
            deja = ({p for c in self.classes for p in c.libres} | {p for c in self.classes for p in c.lru.values()}
                    | {p for c in self.classes for p in c.avance} | {v[1] for v in self._vol.values()})
            pos = self.debut_zones
            for n, c in zip(nombres, self.classes):
                nouvelles = [(pos + i * c.taille) // self.unite for i in range(n)]
                pos += n * c.taille
                c.libres += [p for p in reversed(nouvelles) if p not in deja]

    def lancer_couche(self, l: int, zone: int) -> None:
        """Lance (sans attendre) la lecture des experts de la couche l absents du cache, vers la zone `zone`.
        La zone ne doit plus être lue par un calcul en cours (le modèle évalue chaque couche avant d'y revenir)."""
        debut, pas = self._zone(zone), self.tailles[l]
        lectures = {}
        for e in range(self.nombre):
            if (l, e) not in self._ou:
                place = (debut + e * pas) // self.unite
                lectures[e] = [self._fils.submit(self._lire, (place, l, e, k)) for k in range(3)]
        self._en_fond[zone] = (l, lectures)

    def places_couche(self, l: int, zone: int) -> np.ndarray:
        """Place des 512 experts de la couche l (int32) : celle du cache s'il y est, sinon celle de la zone tampon
        (on attend alors sa lecture, lancée par lancer_couche ou faite ici si elle manque)."""
        couche, lectures = self._en_fond.pop(zone, (None, {}))
        if couche != l:
            lectures = {}
        debut, pas = self._zone(zone), self.tailles[l]
        sortie = np.empty(self.nombre, dtype=np.int32)
        for e in range(self.nombre):
            place = self._place_en_cache((l, e))
            if place is not None:
                sortie[e] = place
                self.trouves += 1
                continue
            place = (debut + e * pas) // self.unite
            for f in lectures.get(e) or [self._fils.submit(self._lire, (place, l, e, k)) for k in range(3)]:
                f.result()
            sortie[e] = place
            self.lus += 1
        return sortie

    # ---------- lecture d'un prompt par l'UNION des experts choisis (décembre 2026, branche opti-prefill)

    def _attendre_zone(self, zone: int) -> None:
        """Les lectures encore en vol vers la zone `zone` (d'une autre couche) finissent avant qu'on la réécrive : un
        expert e de la couche l et l'expert e de la couche l + 2 ont la même place dans la zone."""
        _, lectures = self._en_fond.pop(zone, (None, {}))
        for fs in lectures.values():
            for f in fs:
                if not f.cancel():
                    f.result()

    def lancer_experts(self, l: int, zone: int, experts) -> int:
        """Lance EN FOND la lecture des experts `experts` de la couche l absents du cache (et pas déjà lancés vers
        cette zone pour cette couche) vers la zone tampon `zone`, sans rien évincer du cache. Plusieurs appels pour
        la même couche s'ajoutent. Rend le nombre d'experts lancés."""
        couche, lectures = self._en_fond.get(zone, (None, None))
        if couche != l:
            self._attendre_zone(zone)
            lectures = {}
            self._en_fond[zone] = (l, lectures)
        debut, pas = self._zone(zone), self.tailles[l]
        n = 0
        for e in experts:
            e = int(e)
            if e in lectures or (l, e) in self._ou:
                continue
            place = (debut + e * pas) // self.unite
            lectures[e] = [self._fils.submit(self._lire, (place, l, e, k)) for k in range(3)]
            n += 1
        self.prompt["lances"] += n
        return n

    def places_experts(self, l: int, zone: int, experts) -> np.ndarray:
        """(nombre,) int32 : la place de chacun des experts `experts` de la couche l (celle du cache s'il y est, sinon
        celle de la zone tampon : on attend sa lecture, lancée par lancer_experts ou faite ici, en urgence) ; −1 pour
        les autres. Les lectures lancées pour des experts qui n'en font pas partie (prédiction fausse) sont annulées
        si elles n'ont pas commencé ; au retour, plus aucune lecture n'est en vol vers cette zone."""
        couche, lectures = self._en_fond.pop(zone, (None, {}))
        if couche != l:
            self._en_fond[zone] = (couche, lectures)
            self._attendre_zone(zone)
            lectures = {}
        voulus = sorted({int(e) for e in experts})
        garder = set(voulus)
        for e, fs in lectures.items():
            if e not in garder:
                for f in fs:
                    f.cancel()
                self.prompt["inutiles"] += 1
        debut, pas = self._zone(zone), self.tailles[l]
        sortie = np.full(self.nombre, -1, dtype=np.int32)
        attente = []
        for e in voulus:
            place = self._place_en_cache((l, e))
            if place is not None:
                sortie[e] = place
                self.trouves += 1
                continue
            place = (debut + e * pas) // self.unite
            fs = lectures.get(e)
            if fs is None:
                fs = [self._fils.submit(self._lire, (place, l, e, k)) for k in range(3)]
                self.prompt["urgents"] += 1
            else:
                self.prompt["utiles"] += 1
            attente += fs
            sortie[e] = place
            self.lus += 1
        for f in attente:
            f.result()
        for fs in lectures.values():                     # aussi celles d'un expert trouvé entre-temps dans le cache,
            for f in fs:                                 # ou prédit à tort et déjà commencées : la zone sera réécrite
                if not f.cancelled():
                    f.result()
        return sortie

    # ---------- petit segment de prompt : l'union lue DANS le cache, au bout froid (sans reprendre les zones tampon)

    def lancer_cache(self, l: int, experts) -> int:
        """Comme lancer_experts, mais vers des places du CACHE : chaque expert absent prend la place du plus ancien non
        protégé et reste protégé jusqu'à la couche d'après la sienne (places_cache), puis passe au bout FROID du LRU
        (évincé le premier ensuite, comme un segment lu « à la demande »). Les zones tampon restent prêtées au cache : un petit
        segment n'en oublie plus le contenu (≈ 1 200 experts, un tiers du cache d'econome). Rend le nombre lancé."""
        n = 0
        with self._verrou:
            for e in experts:
                cle = (l, int(e))
                if cle in self._ou or cle in self._vol:
                    continue
                try:
                    j, place = self._place_libre(l, self._proteges)
                except RuntimeError:                                   # tout est protégé : le reste attendra
                    break
                self._ranger(cle, j, place)                            # au bout CHAUD tant qu'il est protégé
                self._proteges.add(cle)
                self._froids.add(cle)
                self._en_lecture[cle] = [self._fils.submit(self._lire, (place, l, int(e), k)) for k in range(3)]
                n += 1
        self.prompt["lances"] += n
        return n

    def _oublier(self, cle) -> None:
        """Sous le verrou : l'expert quitte le cache, sa place redevient libre."""
        j = self._ou.pop(cle)
        self.classes[j].libres.append(self.classes[j].lru.pop(cle))

    def places_cache(self, l: int, experts) -> np.ndarray:
        """Comme places_experts, en mode cache (lancer_cache) : (nombre,) int32, la place de chaque expert demandé (−1
        pour les autres), une fois lu. Les protections des couches d'avant sont levées (leurs calculs sont évalués) ;
        celles de la couche l restent jusqu'à la suivante. Un expert lancé à tort est annulé (place rendue) ou, déjà
        lu, gardé au bout froid. Les absents non lancés sont lus ici, en urgence."""
        voulus = sorted({int(e) for e in experts})
        garder = set(voulus)
        sortie = np.full(self.nombre, -1, dtype=np.int32)
        attente, travaux = [], []
        with self._verrou:
            self._lever(l)
            for cle in [c for c in self._en_lecture if c[0] == l and c[1] not in garder]:
                fs = self._en_lecture.pop(cle)
                annulees = [f.cancel() for f in fs]
                for f, a in zip(fs, annulees):
                    if not a:
                        f.result()
                self._proteges.discard(cle)
                self._froids.discard(cle)
                if any(annulees):                                       # lecture incomplète : place rendue
                    self._oublier(cle)
                else:
                    self._refroidir(cle)
                self.prompt["inutiles"] += 1
            demandes = self._proteges | {(l, e) for e in voulus}
            for e in voulus:
                cle = (l, e)
                fs = self._en_lecture.pop(cle, None)
                if fs is not None:
                    attente += fs
                    self.prompt["utiles"] += 1
                    self.lus += 1
                    sortie[e] = self._place_en_cache(cle)
                    continue
                place = self._place_en_cache(cle)
                if place is not None:
                    self.trouves += 1
                else:
                    j, place = self._place_libre(l, demandes)
                    self._ranger(cle, j, place)                         # au bout chaud tant qu'il est protégé
                    self._froids.add(cle)
                    travaux += [(place, l, e, k) for k in range(3)]
                    self.prompt["urgents"] += 1
                    self.lus += 1
                self._proteges.add(cle)
                sortie[e] = place
            if travaux:
                attente += [self._fils.submit(self._lire, t) for t in travaux]
        for f in attente:
            f.result()
        return sortie

    def rechauffer(self, l: int, experts) -> None:
        """Les experts de la couche l (ceux des derniers jetons d'un segment, qui serviront aux premiers mots de la
        réponse) passent au bout CHAUD du LRU (mode cache ; en mode zones, adopter les copie dans le cache)."""
        with self._verrou:
            for e in experts:
                cle = (l, int(e))
                j = self._ou.get(cle)
                if j is not None:
                    self.classes[j].lru.move_to_end(cle)
                    self._froids.discard(cle)

    def _refroidir(self, cle) -> None:
        """Sous le verrou : l'expert passe au bout FROID du LRU (évincé le premier)."""
        j = self._ou.get(cle)
        if j is not None:
            self.classes[j].lru.move_to_end(cle, last=False)

    def _lever(self, l: int) -> None:
        """Sous le verrou : fin de la protection des experts des couches avant l (leurs calculs sont évalués) ; ceux que
        le segment a lus passent au bout froid. Protégés, ils restaient au bout chaud : rangés tout de suite au bout
        froid, chaque recherche d'une place à libérer (_place_libre, depuis le bout froid) devait d'abord les sauter
        tous (centaines par couche), soit 1 à 2 s de Python pour 500 jetons."""
        for cle in [c for c in self._proteges if c[0] < l]:
            self._proteges.discard(cle)
            if cle in self._froids:
                self._froids.discard(cle)
                self._refroidir(cle)

    def finir_cache(self) -> None:
        """Fin d'un segment en mode cache (ou erreur au milieu) : plus de lecture en vol, plus de protection."""
        with self._verrou:
            for cle, fs in list(self._en_lecture.items()):
                annulees = [f.cancel() for f in fs]
                for f, a in zip(fs, annulees):
                    if not a:
                        f.result()
                if any(annulees):
                    self._oublier(cle)
                    self._froids.discard(cle)
            self._en_lecture.clear()
            self._lever(1 << 30)
            for cle in list(self._froids):
                self._refroidir(cle)
            self._froids.clear()
            self._proteges.clear()

    def adopter(self, l: int, zone: int, experts, places: np.ndarray | None = None) -> None:
        """Copie dans le cache (par le processeur, ~0,1 ms par expert) les experts de la couche l pris dans la zone
        tampon : ceux des derniers jetons du prompt, qui serviront aux premiers mots de la réponse. À n'appeler
        qu'une fois les calculs qui lisent la zone et le cache évalués. places : ce que places_couche(l, zone) a rendu
        (l'endroit où chaque expert a vraiment été lu) ; à défaut, la place de l'expert dans la zone.

        Les experts adoptés sont protégés pendant l'adoption : sans cela, adopter l'un pouvait évincer un autre de la
        liste encore EN CACHE, que places_couche n'avait donc pas lu dans la zone ; il était ensuite « adopté » depuis
        sa place de la zone, qui contenait l'expert d'une autre couche (poids faux, puis NaN au long prompt suivant ;
        vu sur Flash-Next IQ3_XXS, dont les petites classes ont des LRU de quelques dizaines de places)."""
        debut, pas = self._zone(zone), self.tailles[l]
        proteges = {(l, int(e)) for e in experts}
        with self._verrou:
            for e in experts:
                cle = (l, int(e))
                j = self._ou.get(cle)
                if j is not None:
                    self.classes[j].lru.move_to_end(cle)
                    continue
                source = int(places[int(e)]) * self.unite if places is not None else debut + int(e) * pas
                if not debut <= source < debut + self.octets_zone:
                    continue                                                   # pas lu dans la zone : rien à copier
                try:
                    j, place = self._place_libre(l, proteges)
                except RuntimeError:                                           # cache minuscule : on n'adopte pas
                    return
                np.copyto(self.tranche(place, 0, pas), self._plat[source : source + pas])
                self._ranger(cle, j, place)

    # ---------- préchauffage (profil d'utilisation des experts)

    def prechauffer(self, usage: np.ndarray) -> int:
        """Remplit les places libres avec les experts les plus demandés d'après `usage` (couches × experts, par exemple
        relevé par outils/profil.py --calibrer), classe par classe ; les plus demandés entrent en dernier dans le LRU
        (évincés en dernier). Lecture parallèle sur le SSD (~6,7 Go/s). Rend le nombre d'experts lus."""
        if usage.shape != self.usage.shape:                                    # profil d'un autre modèle : ignoré
            return 0
        self.finir_anticipations()
        travaux, n = [], 0
        for j, c in enumerate(self.classes):
            if not c.libres:
                continue
            sous = usage[c.couches]                                            # (couches de la classe, experts)
            rang = np.argsort(-sous.reshape(-1), kind="stable")
            choisis = [(c.couches[i // self.nombre], i % self.nombre) for i in rang if sous.reshape(-1)[i] > 0]
            choisis = [cle for cle in choisis if cle not in self._ou][: len(c.libres)]
            for l, e in reversed(choisis):                                     # du moins au plus demandé
                place = c.libres.pop()
                self._ranger((l, e), j, place)
                travaux += [(place, l, e, k) for k in range(3)]
            n += len(choisis)
        list(self._fils.map(self._lire, travaux))
        return n

    # ---------- changement de taille à chaud (réglage de mémoire rapide / econome)

    def redimensionner(self, budget_gio: float, profil: np.ndarray | None = None) -> dict:
        """Nouvelle taille d'arène sans arrêter le moteur. L'ancienne arène est rendue AVANT d'allouer la nouvelle
        (jamais les deux en mémoire : 14 + 6,5 Gio ne tiendraient pas à côté du reste sur 32 Go) ; les experts qui y
        étaient, du plus au moins récemment utilisé, sont relus sur le SSD (~6,7 Go/s) dans la nouvelle autant qu'il
        en tient. Ceux qui n'y tiennent pas sont retenus (_oublies, du moins au plus récent) : quand l'arène regrandit,
        ses places restantes se remplissent EN FOND (_remplir_en_fond) d'abord avec eux, du plus récent au plus ancien
        (le contenu d'avant la réduction revient), puis avec les plus demandés (usage relevé depuis le démarrage, plus
        `profil`). Aucun calcul ne doit lire l'arène pendant l'appel (le serveur attend la fin de la génération en
        cours, ou le générateur l'appelle entre deux jetons). Rend les durées et les nombres d'experts."""
        t0 = time.perf_counter()
        self.arreter_fond()
        self.finir_anticipations()
        if profil is not None and profil.shape == self.usage.shape:
            self._profil = profil
        with self._verrou:
            # Experts en cache, groupés par classe de leur couche, du moins au plus récemment utilisé
            chauds: list[list[tuple[int, int]]] = [[] for _ in self.classes]
            for c in self.classes:
                for cle in c.lru:
                    chauds[self._classe_de[cle[0]]].append(cle)
            avant = len(self._ou)
            self.arene = self._vue = self._plat = None
            mx.clear_cache()                                                   # l'ancienne arène rendue au système
        self._construire(budget_gio)
        t1 = time.perf_counter()
        anciens = self._oublies if len(self._oublies) == len(self.classes) else [[] for _ in self.classes]
        limite = self.debut_zones // self.unite
        with self._verrou:
            travaux, gardes = [], 0
            self._oublies = []
            for j, c in enumerate(self.classes):
                n = len(c.libres)
                garder = chauds[j][-n:] if n else []                           # les plus récents qui tiennent
                evinces = chauds[j][:-n] if n else chauds[j]
                en_cache = set(chauds[j])
                # Oubliés par cette réduction ou une précédente, du moins au plus récent ; au plus 2 fois les places
                oublies = [k for k in anciens[j] if k not in en_cache] + evinces
                self._oublies.append(oublies[-2 * max(1, c.quota + n):])
                # Les plus récents d'abord dans les places du cache lui-même, puis dans celles des zones prêtées (un
                # long prompt les reprend : avant, les plus récents y allaient en premier et en sortaient au suivant)
                preferees = [p for p in c.libres if p < limite] + [p for p in c.libres if p >= limite]
                place_de = dict(zip(reversed(garder), preferees))
                prises = set(place_de.values())
                c.libres = [p for p in c.libres if p not in prises]
                for l, e in garder:                                            # dans l'ordre : le plus récent en dernier
                    place = place_de[(l, e)]
                    self._ranger((l, e), j, place)
                    travaux += [(place, l, e, k) for k in range(3)]
                gardes += len(garder)
            list(self._fils.map(self._lire, travaux))
        t2 = time.perf_counter()
        score = self.usage + (profil if profil is not None and profil.shape == self.usage.shape else 0)
        restaurer = [list(reversed(o)) for o in self._oublies]                # le plus récent d'abord
        if self.nb_libres():
            self._fond = threading.Thread(target=self._remplir_en_fond, args=(score, restaurer), daemon=True,
                                          name="experts-prechauffage")
            self._fond.start()
        return {"experts_avant": avant, "experts_gardes": gardes, "places": self.places,
                "experts_oublies": sum(len(o) for o in self._oublies),
                "allocation_s": round(t1 - t0, 3), "relecture_s": round(t2 - t1, 3)}

    def _remplir_en_fond(self, score: np.ndarray, restaurer: list | None = None, lot: int = 64) -> None:
        """Remplit les places LIBRES du cache (pas celles des zones tampon, reprises par les longs prompts) d'abord
        avec `restaurer` (par classe : experts oubliés par une réduction de l'arène, le plus récent d'abord), puis avec
        les experts les mieux classés par `score`, par lots : place réservée sous le verrou, lecture hors du verrou,
        expert inscrit seulement une fois lu (jamais visible à moitié lu), au bout froid du LRU (évincé avant les
        experts vraiment utilisés ; les restaurés gardent leur ordre entre eux). S'arrête dès que arreter_fond() le
        demande."""
        limite = self.debut_zones // self.unite
        candidats = []
        for j, c in enumerate(self.classes):
            sous = score[c.couches]
            rang = np.argsort(-sous.reshape(-1), kind="stable")
            d_abord = list(restaurer[j]) if restaurer and j < len(restaurer) else []
            suite = [(c.couches[i // self.nombre], i % self.nombre) for i in rang if sous.reshape(-1)[i] > 0]
            candidats.append(list(dict.fromkeys(d_abord + suite)))             # chacun une fois (jamais deux places)
        for j, c in enumerate(self.classes):
            liste, i = candidats[j], 0
            while i < len(liste) and not self._stop_fond.is_set():
                with self._verrou:
                    libres = [p for p in c.libres if p < limite]
                    pris = []
                    while i < len(liste) and len(pris) < min(lot, len(libres)):
                        cle = liste[i]
                        i += 1
                        if cle not in self._ou:
                            place = libres[len(pris)]
                            c.libres.remove(place)
                            pris.append((cle, place))
                if not pris:
                    break
                list(self._fils_fond.map(self._lire, [(p, l, e, k) for (l, e), p in pris for k in range(3)]))
                with self._verrou:
                    for cle, place in pris:
                        if cle in self._ou:                                    # lu entre-temps par une demande
                            c.libres.append(place)
                        else:
                            self._ranger(cle, j, place)
                            c.lru.move_to_end(cle, last=False)

    def arreter_fond(self) -> None:
        """Arrête le remplissage en fond (et attend la fin de son lot en cours)."""
        if self._fond is not None:
            self._stop_fond.set()
            self._fond.join()
            self._fond = None
            self._stop_fond.clear()

    def stats(self) -> dict:
        total = self.trouves + self.lus
        return {"places": self.places, "occupees": len(self._ou), "trouves": self.trouves, "lus": self.lus,
                "taux": self.trouves / total if total else 0.0, "classes": len(self.classes),
                "places_par_classe": [len(c.lru) + len(c.libres) for c in self.classes],
                "lecture_avance": dict(self.avance), "prompt": dict(self.prompt)}

    def fermer(self) -> None:
        self.arreter_fond()
        self.finir_anticipations()
        self._fils_avance.shutdown()
        self._fils_fond.shutdown()
        self._fils.shutdown()
        for lecteur in self._lecteurs.values():
            lecteur.fermer()
        self._lecteurs.clear()
