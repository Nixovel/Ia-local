# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Cache des experts en mémoire, lus sur le SSD à la demande (docs/mlx-et-ssd.md).

  - Une « arène » : un seul grand tableau MLX uint8 (places × taille d'un expert). Une place contient un expert tel
    qu'il est dans le GGUF : [gate | up | down], chaque matrice dans son format, à des décalages fixes (multiples de
    256 octets). Formats et tailles sont lus dans l'en-tête : Flash-Next = 3 × 460 800 o en Q2_0 ; CYBER-FROST =
    gate/up 537 600 o en Q2_K + down 921 600 o en Q4_0 = 1 996 800 o. dispositions[l] les décrit pour les noyaux.
  - Les experts manquants sont lus par os.preadv DIRECTEMENT dans la mémoire de l'arène (vue NumPy sans copie de
    la mémoire MLX), par plusieurs fils en parallèle : ~6,7 Go/s, ~4 800 experts/s mesurés sur ce Mac.
  - Remplacement : le moins récemment utilisé (LRU), sur l'ensemble des couches.
  - charger(l, ids) rend le même résultat que Experts.charger : la puce graphique sépare échelles et codes
    (format affine 2 bits de MLX) pour les seules places demandées (noyaux.experts_affines, une passe).
  - Long prompt : deux zones tampon de 512 places (une par couche, en alternance). lancer_couche(l, zone) lit EN FOND
    tous les experts de la couche l absents du cache pendant que la puce calcule la couche précédente ;
    places_couche(l, zone) donne ensuite la place de chacun des 512 experts (cache ou zone tampon). Ces lectures
    n'évincent rien du cache : les experts « chauds » de la génération restent en place.

Précaution : MLX calcule de façon paresseuse. Une place ne doit pas être réécrite tant qu'un calcul qui la lit n'a
pas été évalué ; le modèle évalue chaque couche (mx.eval) avant de charger les experts de la suivante, et une même
demande n'évince jamais un expert qu'elle utilise.
"""
from __future__ import annotations

import fcntl
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from . import noyaux
from .gguf import Gguf

F_NOCACHE = 48            # macOS : ne pas garder ces lectures dans le cache de fichiers (la RAM sert à l'arène)
PROJECTIONS = ("gate", "up", "down")
CONTOURNER_CACHE_SYSTEME = True   # F_NOCACHE sur le fichier des experts


ALIGNEMENT = 256          # chaque matrice d'une place commence à un multiple de 256 octets (lectures alignées du GPU)


def _aligner(n: int) -> int:
    return -(-n // ALIGNEMENT) * ALIGNEMENT


class ExpertsEnCache:
    def __init__(self, modele: Gguf, budget_gio: float = 12.0, fils: int = 16, zones: int = 2,
                 nb_couches: int | None = None):
        """budget_gio : taille totale de l'arène (cache + zones tampon du prompt). nb_couches : couches de la passe
        avant (les couches en plus, comme la couche MTP « blk.48 » de CYBER-FROST, sont ignorées)."""
        self.modele = modele
        # Format et taille de chaque matrice d'expert, lus dans l'en-tête : (couche, proj) → (fd, offset, octets/expert)
        self._fds: dict = {}
        self._debut: dict[tuple[int, str], tuple[int, int, int]] = {}
        formats: dict[int, list[str]] = {}
        tailles = {proj: 0 for proj in PROJECTIONS}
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
            if tt.fichier not in self._fds:
                fd = os.open(tt.fichier, os.O_RDONLY)
                if CONTOURNER_CACHE_SYSTEME:
                    fcntl.fcntl(fd, F_NOCACHE, 1)
                self._fds[tt.fichier] = fd
            par_expert = tt.nb_octets // tt.dims[2]
            self._debut[(l, proj)] = (self._fds[tt.fichier], tt.offset, par_expert)
            formats.setdefault(l, ["", "", ""])[PROJECTIONS.index(proj)] = tt.nom_type
            tailles[proj] = max(tailles[proj], par_expert)
        if dims is None:
            raise ValueError("aucune matrice d'experts (ffn_gate_exps) dans ce modèle")
        self.entree, self.largeur, self.nombre = dims                          # 2560, 640, 512
        # Une place = [gate | up | down], chaque matrice dans son format GGUF, alignée sur 256 octets. La taille d'une
        # place est celle du plus gros expert de toutes les couches (les formats peuvent changer d'une couche à l'autre).
        debuts, pos = [], 0
        for proj in PROJECTIONS:
            debuts.append(pos)
            pos += _aligner(tailles[proj])
        self.taille = pos                                                      # Flash-Next 1 382 400 ; CYBER-FROST 1 996 800
        self.dispositions = {
            l: noyaux.Disposition(tuple(f), tuple(debuts), self.taille, self.entree, self.largeur)
            for l, f in formats.items()}
        for l, f in formats.items():
            if "" in f:
                raise ValueError(f"couche {l} : il manque une des matrices d'experts gate/up/down")
        self.k = int(modele.meta.get(f"{modele.meta.get('general.architecture', '')}.expert_used_count", 10))

        total = int(budget_gio * 2**30) // self.taille
        self.zones = zones if total >= 2 * zones * self.nombre else 0          # pas de zone tampon si l'arène est petite
        self.places = max(16, total - self.zones * self.nombre)                # places du cache (LRU)
        self.debut_zones = self.places
        self.arene = mx.zeros((self.places + self.zones * self.nombre, self.taille), dtype=mx.uint8)
        mx.eval(self.arene)
        self._vue = np.array(self.arene, copy=False)                           # même mémoire, modifiable par le CPU
        self._places: OrderedDict[tuple[int, int], int] = OrderedDict()        # (couche, expert) → place, du plus ancien au plus récent
        self._libres = list(range(self.places - 1, -1, -1))
        self.rendre_zones()                                                    # hors long prompt : places du cache
        self._fils = ThreadPoolExecutor(fils, thread_name_prefix="experts")

        self._verrou = threading.Lock()
        self.trouves = self.lus = 0
        self.usage = np.zeros((1 + max(l for l, _ in self._debut), self.nombre), dtype=np.int64)  # demandes par expert
        self._en_fond: dict[int, tuple[int, dict]] = {}                       # zone → (couche, {expert: lectures})

    def _lire(self, travail: tuple[int, int, int, int]) -> None:
        place, l, e, k = travail
        fd, debut, taille = self._debut[(l, PROJECTIONS[k])]
        a = self.dispositions[l].debuts[k]
        cible = memoryview(self._vue[place, a : a + taille])
        lu = os.preadv(fd, [cible], debut + e * taille)
        if lu != taille:
            raise OSError(f"lecture incomplète de l'expert {e} de la couche {l} ({lu} octets)")

    def _place_libre(self, proteges) -> int:
        """Une place à réutiliser : libre, sinon celle du plus ancien expert qui n'est pas protégé."""
        if self._libres:
            return self._libres.pop()
        for ancien in self._places:
            if ancien not in proteges:
                return self._places.pop(ancien)
        raise RuntimeError("cache d'experts trop petit : aucune place libérable")

    def places_de(self, l: int, ids: list[int]) -> list[int]:
        """Les places des experts demandés, après avoir lu sur le SSD ceux qui manquent."""
        with self._verrou:
            places, travaux = [], []
            demandes = {(l, e) for e in ids}
            self.usage[l, ids] += 1
            for e in ids:
                cle = (l, e)
                place = self._places.get(cle)
                if place is not None:
                    self._places.move_to_end(cle)
                    self.trouves += 1
                else:
                    place = self._place_libre(demandes)
                    self._places[cle] = place
                    travaux += [(place, l, e, k) for k in range(3)]
                    self.lus += 1
                places.append(place)
            if travaux:
                list(self._fils.map(self._lire, travaux))
            return places

    def charger(self, l: int, ids: list[int]) -> dict[str, tuple[mx.array, mx.array, mx.array]]:
        """Même résultat que Experts.charger : {"gate"|"up"|"down": (codes, échelles, biais)} dans l'ordre de `ids`.
        Experts Q2_0 seulement (format affine 2 bits de MLX) ; les autres formats passent par noyaux.moe_experts."""
        return noyaux.experts_affines(self.arene, mx.array(np.asarray(self.places_de(l, ids), dtype=np.int32)),
                                      self.dispositions[l])

    # ---------- long prompt : couche entière, lue en fond dans une zone tampon

    def liberer_zones(self) -> None:
        """Avant un long prompt : les zones tampon, prêtées au cache pendant la génération, lui sont reprises (les
        experts qui y étaient sont oubliés). Aucun calcul en cours ne doit lire l'arène."""
        debut = self.debut_zones
        for cle in [c for c, place in self._places.items() if place >= debut]:
            del self._places[cle]
        self._libres = [place for place in self._libres if place < debut]

    def rendre_zones(self) -> None:
        """Après un long prompt (et au départ) : les zones tampon servent de places de cache en plus (+1 024)."""
        debut = self.debut_zones
        deja = set(self._libres) | set(self._places.values())
        self._libres += [p for p in range(debut + self.zones * self.nombre - 1, debut - 1, -1) if p not in deja]

    def lancer_couche(self, l: int, zone: int) -> None:
        """Lance (sans attendre) la lecture des experts de la couche l absents du cache, vers la zone `zone`.
        La zone ne doit plus être lue par un calcul en cours (le modèle évalue chaque couche avant d'y revenir)."""
        debut = self.debut_zones + zone * self.nombre
        lectures = {}
        for e in range(self.nombre):
            if (l, e) not in self._places:
                lectures[e] = [self._fils.submit(self._lire, (debut + e, l, e, k)) for k in range(3)]
        self._en_fond[zone] = (l, lectures)

    def places_couche(self, l: int, zone: int) -> np.ndarray:
        """Place des 512 experts de la couche l (int32) : celle du cache s'il y est, sinon celle de la zone tampon
        (on attend alors sa lecture, lancée par lancer_couche ou faite ici si elle manque)."""
        couche, lectures = self._en_fond.pop(zone, (None, {}))
        if couche != l:
            lectures = {}
        debut = self.debut_zones + zone * self.nombre
        sortie = np.empty(self.nombre, dtype=np.int32)
        for e in range(self.nombre):
            place = self._places.get((l, e))
            if place is not None:
                sortie[e] = place
                self.trouves += 1
                continue
            for f in lectures.get(e) or [self._fils.submit(self._lire, (debut + e, l, e, k)) for k in range(3)]:
                f.result()
            sortie[e] = debut + e
            self.lus += 1
        return sortie

    def adopter(self, l: int, zone: int, experts) -> None:
        """Copie dans le cache (par le processeur, ~0,1 ms par expert) les experts de la couche l pris dans la zone
        tampon : ceux des derniers jetons du prompt, qui serviront aux premiers mots de la réponse. À n'appeler
        qu'une fois les calculs qui lisent la zone et le cache évalués."""
        debut = self.debut_zones + zone * self.nombre
        for e in experts:
            cle = (l, int(e))
            if cle in self._places:
                self._places.move_to_end(cle)
                continue
            place = self._place_libre(())
            np.copyto(self._vue[place], self._vue[debut + int(e)])
            self._places[cle] = place

    # ---------- préchauffage (profil d'utilisation des experts)

    def prechauffer(self, usage: np.ndarray) -> int:
        """Remplit les places libres avec les experts les plus demandés d'après `usage` (couches × experts, par exemple
        relevé par outils/profil.py --calibrer) ; les plus demandés entrent en dernier dans le LRU (évincés en
        dernier). Lecture parallèle sur le SSD (~6,7 Go/s). Rend le nombre d'experts lus."""
        libres = len(self._libres)
        if libres == 0 or usage.shape != self.usage.shape:            # profil d'un autre modèle : ignoré
            return 0
        rang = np.argsort(-usage.reshape(-1), kind="stable")
        choisis = [divmod(int(i), self.nombre) for i in rang if usage.reshape(-1)[i] > 0]
        choisis = [c for c in choisis if c not in self._places][:libres]
        travaux = []
        for l, e in reversed(choisis):                                         # du moins au plus demandé
            place = self._libres.pop()
            self._places[(l, e)] = place
            travaux += [(place, l, e, k) for k in range(3)]
        list(self._fils.map(self._lire, travaux))
        return len(choisis)

    def stats(self) -> dict:
        total = self.trouves + self.lus
        return {"places": self.places, "occupees": len(self._places), "trouves": self.trouves, "lus": self.lus,
                "taux": self.trouves / total if total else 0.0}

    def fermer(self) -> None:
        self._fils.shutdown()
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
