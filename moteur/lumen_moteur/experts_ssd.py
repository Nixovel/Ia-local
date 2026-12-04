# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Experts lus sur le SSD pour les architectures écrites contre l'interface F (lot G1 ; docs/mlx-et-ssd.md, § 5 de
docs/multiplateforme.md). Sert aujourd'hui à qwen35moe (Qwen3.5-397B-A17B) ; écrit pour servir aussi à qwen3moe,
gemma4 (porte et haut fusionnés) et deepseek2 : rien n'y dépend de l'architecture, seulement des tenseurs d'experts.

  ExpertsSSD(F, gguf, couches, budget_octets, projections=PROJECTIONS, …)
      Un cache des experts du fichier dans UNE arène de F (F.arene), lue directement par le calcul : les experts
      manquants sont lus sur le SSD directement dans la mémoire de l'arène (es.Lecteur : sur Mac, os.preadv +
      F_NOCACHE), par plusieurs fils, sans copie.
  ex.poids(l)            les Poids de F (F.poids_arene) de la classe de la couche l, un par projection, de forme
                         (places, sorties, entrées) : F.moe / F.lin_id les lisent avec ids = PLACES (pas des numéros
                         d'experts)
  ex.demander(l, ids)    places des experts `ids` de la couche l (même forme que ids), épinglées ; les absents sont
                         lus en urgence, sans attendre : Demande.attendre() attend leurs lectures, Demande.prets dit
                         lesquels l'étaient déjà (calculables tout de suite pendant que les autres se lisent)
  ex.places(l, ids)      demander(l, ids) puis attendre()
  ex.anticiper(l, ids, n)  lecture anticipée (priorité basse) d'au plus n experts absents, dans des places à part :
                         ils n'entrent dans le LRU que si une demande les prend
  ex.liberer()           les calculs qui lisaient les places épinglées sont finis (après un point d'attente de F) :
                         les places redeviennent remplaçables
  ex.capacite(l)         experts distincts qu'une demande de la couche l peut épingler à la fois (au-delà :
                         CapaciteDepassee ; l'architecture découpe alors sa demande en groupes)
  ex.prechauffer(usage), ex.redimensionner(budget), ex.stats(), ex.fermer()

Rangement.
  - Une CLASSE regroupe les couches dont les experts ont les mêmes formats et les mêmes tailles (Qwen3.5-397B : 56
    couches à bas IQ2_S, 4 couches à bas IQ3_S). Chaque classe a ses places, une région de l'arène par projection
    (alignée sur 16 Kio) : la place p de la projection k est à regions[k] + p × octets[k], exactement à la taille d'une
    matrice d'expert du GGUF. Le Poids d'une projection est donc la région vue comme (places, sorties, entrées), dans
    le format du fichier : les noyaux lisent les octets GGUF tels quels.
  - Remplacement : le moins récemment utilisé (LRU) de la classe (politique « mixte » : le moins demandé parmi les
    CANDIDATS plus anciens) ; un expert épinglé (demandé depuis le dernier liberer) ou en cours de lecture n'est jamais
    remplacé. Les experts lus par anticipation et jamais demandés partent
    les premiers (avant tout le LRU).
  - Budget partagé entre classes au prorata des octets de leurs experts (chaque couche a autant de places), avec un
    plancher de MIN_PLACES par classe.

Lectures.
  - Un réservoir de `fils` fils (16 par défaut : le SSD de ce Mac sature dès 4) ; deux files : urgente (demandes) et
    de fond (anticipations). Un fil prend toujours l'urgente d'abord ; une anticipation qu'une demande attend est
    reprise dans la file urgente.
  - Une lecture par matrice (3 par expert : gate, up, down sont dans trois tenseurs du GGUF). mode_lecture="decoupe" :
    la partie alignée sur 16 Kio d'une matrice est lue à part de ses deux bouts (F_NOCACHE ne garde alors aucune page
    de la partie alignée dans le cache de fichiers de macOS ; docs/mlx-et-ssd.md § 3.1).
  - La mémoire de l'arène est écrite par le processeur (vue NumPy sans copie : F-mlx, numpy ; adresse de la zone :
    F-ggml) ; sinon par F.ecrire depuis un tampon.

Précaution : les backends paresseux (MLX, ggml) lisent l'arène au moment du calcul. Une place épinglée n'est jamais
réécrite ; l'architecture appelle liberer() seulement après un point d'attente qui garantit que les calculs lancés
avant sont finis (sur MLX : vers_numpy du routeur de la couche suivante, la file de la puce étant dans l'ordre).
"""
from __future__ import annotations

import ctypes
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .es.lecteur import Lecteur

PROJECTIONS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
ALIGNEMENT = 16384           # régions de l'arène et lectures « découpées » : la page de macOS sur puce Apple
MIN_PLACES = 32              # places au moins par classe (une demande de génération en épingle k ≤ 10)
FILS = 16
MAX_ANTICIPES = 64           # experts anticipés et pas encore demandés, au plus, par classe
GRANDE_ARENE = (1 << 31) - 1  # au-delà, les régions font un nombre entier de lignes de 16 Kio (F-mlx, AreneMlx)
POLITIQUES = ("lru", "mixte")
CANDIDATS = 8                # politique « mixte » : le moins demandé parmi les 8 plus anciens du LRU
GIO = 1 << 30


class CapaciteDepassee(RuntimeError):
    """Une demande épinglerait plus d'experts qu'il n'y a de places remplaçables dans la classe."""


def _haut(n: int, a: int) -> int:
    return -(-n // a) * a


@dataclass(frozen=True)
class Matrice:
    """Une projection des experts d'une couche, dans le GGUF : (sorties, entrées) d'un expert, format, octets par
    expert, fichier et décalage absolu de l'expert 0."""
    nom_type: str
    forme: tuple[int, int]
    octets: int
    fichier: Path
    debut: int


class _Entree:
    """Un expert en mémoire : sa place, les lectures qui restent, et l'événement de fin de lecture."""

    __slots__ = ("cle", "place", "restantes", "pret", "erreur", "travaux")

    def __init__(self, cle: tuple[int, int], place: int):
        self.cle, self.place = cle, place
        self.restantes = 0
        self.pret = threading.Event()
        self.pret.set()
        self.erreur: BaseException | None = None
        self.travaux: list = []


class _Travail:
    """Une lecture : `taille` octets du lecteur à `decalage`, vers destination (vue NumPy uint8 de l'arène)."""

    __slots__ = ("entree", "lecteur", "decalage", "taille", "destination", "pris", "classe")

    def __init__(self, entree, lecteur, decalage, taille, destination, classe):
        self.entree, self.lecteur, self.decalage, self.taille = entree, lecteur, decalage, taille
        self.destination, self.classe = destination, classe
        self.pris = False


@dataclass
class Classe:
    """Les places d'une famille de couches aux experts de mêmes formats et tailles."""
    numero: int
    formats: tuple[str, ...]
    formes: tuple[tuple[int, int], ...]
    octets: tuple[int, ...]
    couches: list[int]
    places: int = 0
    regions: tuple[int, ...] = ()
    poids: tuple = ()
    lru: OrderedDict = field(default_factory=OrderedDict)          # (couche, expert) → _Entree, du plus ancien
    anticipes: OrderedDict = field(default_factory=OrderedDict)    # lus d'avance, pas encore demandés
    libres: list = field(default_factory=list)
    epingles: set = field(default_factory=set)                     # places
    en_vol: set = field(default_factory=set)                       # places en cours de lecture

    @property
    def taille(self) -> int:
        """Octets d'une place (toutes projections)."""
        return sum(self.octets)

    def remplacables(self) -> int:
        bloquees = len(self.epingles) + len(self.en_vol) - len(self.epingles & self.en_vol)
        return len(self.libres) + len(self.lru) + len(self.anticipes) - bloquees


class Demande:
    """Places d'une demande (np.int32, forme des ids) ; prets[i] vrai si l'expert i était déjà en mémoire."""

    def __init__(self, places: np.ndarray, prets: np.ndarray, attente: list, cache: "ExpertsSSD"):
        self.places, self.prets, self._attente, self._cache = places, prets, attente, cache

    def attendre(self) -> np.ndarray:
        t0 = time.perf_counter()
        for e in self._attente:
            e.pret.wait()
            if e.erreur is not None:
                raise e.erreur
        self._cache.attente_s += time.perf_counter() - t0
        self._attente = []
        return self.places


class _Reservoir:
    """Fils de lecture à deux files (urgente, de fond)."""

    def __init__(self, fils: int, fin, fond_max: int | None = None):
        self._cond = threading.Condition()
        self._urgent: deque = deque()
        self._fond: deque = deque()
        self._stop = False
        self._fin = fin
        # lectures de fond en cours au plus : les autres fils restent libres pour une demande urgente (le SSD sature
        # dès 4 fils : la moitié des 16 suffit à l'occuper)
        self.fond_max = max(1, fils // 2) if fond_max is None else max(1, int(fond_max))
        self._fond_en_cours = 0
        self._fils = [threading.Thread(target=self._boucle, name=f"experts-ssd-{i}", daemon=True) for i in range(fils)]
        for t in self._fils:
            t.start()

    def soumettre(self, travaux: list, urgent: bool) -> None:
        if not travaux:
            return
        with self._cond:
            (self._urgent if urgent else self._fond).extend(travaux)
            self._cond.notify(len(travaux))

    def promouvoir(self, travaux: list) -> None:
        """Des lectures de fond qu'une demande attend passent dans la file urgente (celles déjà prises sont sautées)."""
        with self._cond:
            libres = [t for t in travaux if not t.pris]
            if libres:
                self._urgent.extend(libres)
                self._cond.notify(len(libres))

    def _boucle(self) -> None:
        while True:
            with self._cond:
                while True:
                    if self._stop:
                        return
                    de_fond = False
                    if self._urgent:
                        t = self._urgent.popleft()
                    elif self._fond and self._fond_en_cours < self.fond_max:
                        t, de_fond = self._fond.popleft(), True
                    else:
                        t = None
                    if t is None:
                        self._cond.wait()
                    elif not t.pris:
                        t.pris = True
                        self._fond_en_cours += de_fond
                        break
            erreur = None
            try:
                t.lecteur.lire(t.decalage, t.taille, t.destination)
            except BaseException as e:                     # remontée à qui attend l'expert
                erreur = e
            if de_fond:
                with self._cond:
                    self._fond_en_cours -= 1
                    self._cond.notify()
            self._fin(t, erreur)

    def fermer(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        for t in self._fils:
            t.join()


def _vue_arene(arene) -> np.ndarray | None:
    """La mémoire de l'arène vue comme np.uint8 modifiable, sans copie (F-mlx : vue ; numpy : tab ; F-ggml : adresse
    de son stockage), ou None (repli : F.ecrire)."""
    for nom in ("vue", "tab"):
        v = getattr(arene, nom, None)
        if isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.flags.writeable:
            return v.reshape(-1)
    adresse = getattr(getattr(arene, "stockage", None), "adresse", None)
    if adresse:
        return np.ctypeslib.as_array((ctypes.c_uint8 * int(arene.octets)).from_address(int(adresse)))
    return None


def matrices_experts(gguf, couches: Sequence[int], projections: Sequence[str] = PROJECTIONS) -> dict:
    """{couche: (Matrice, …)} pour chaque projection, lue dans l'en-tête ; ValueError en français si un tenseur
    manque ou n'a pas la forme [entrées, sorties, experts]."""
    sortie = {}
    for l in couches:
        mats = []
        for proj in projections:
            nom = f"blk.{l}.{proj}.weight"
            t = gguf.tenseurs.get(nom)
            if t is None:
                raise ValueError(f"experts : tenseur {nom} absent")
            if len(t.dims) != 3:
                raise ValueError(f"experts : {nom} de dimensions {t.dims}, [entrées, sorties, experts] attendu")
            entrees, sorties, n = (int(d) for d in t.dims)
            mats.append(Matrice(t.nom_type, (sorties, entrees), t.nb_octets // n, Path(t.fichier), int(t.offset)))
        sortie[l] = tuple(mats)
    return sortie


class ExpertsSSD:
    """Voir l'en-tête du module."""

    def __init__(self, F, gguf, couches: Sequence[int], budget_octets: int, *, projections=PROJECTIONS,
                 fils: int = FILS, sans_cache: bool = True, mode_lecture: str = "exact", profil=None,
                 max_anticipes: int = MAX_ANTICIPES, ou: str = "cpu", min_places: int = MIN_PLACES,
                 politique: str = "lru"):
        if mode_lecture not in ("exact", "decoupe"):
            raise ValueError(f"mode_lecture {mode_lecture!r} (exact ou decoupe)")
        if politique not in POLITIQUES:
            raise ValueError(f"politique {politique!r} ({', '.join(POLITIQUES)})")
        self.politique = politique
        self.F = F
        self.couches = [int(l) for l in couches]
        self.projections = tuple(projections)
        self.mode_lecture = mode_lecture
        self.max_anticipes = int(max_anticipes)
        self.min_places = max(1, int(min_places))
        self.ou = ou
        mats = matrices_experts(gguf, self.couches, self.projections)
        self.matrices = mats
        nombres = {int(gguf.tenseurs[f"blk.{l}.{self.projections[0]}.weight"].dims[2]) for l in self.couches}
        if len(nombres) != 1:
            raise ValueError(f"experts : nombre d'experts différent selon la couche ({sorted(nombres)})")
        self.nombre = nombres.pop()
        self._lecteurs: dict[Path, Lecteur] = {}
        for ms in mats.values():
            for m in ms:
                if m.fichier not in self._lecteurs:
                    self._lecteurs[m.fichier] = Lecteur(m.fichier, sans_cache=sans_cache)
        # Classes : couches aux mêmes (formats, formes, octets)
        par_cle: dict[tuple, list[int]] = {}
        for l in self.couches:
            cle = tuple((m.nom_type, m.forme, m.octets) for m in mats[l])
            par_cle.setdefault(cle, []).append(l)
        self.classes = [Classe(i, tuple(f for f, _, _ in cle), tuple(fo for _, fo, _ in cle),
                               tuple(o for _, _, o in cle), c)
                        for i, (cle, c) in enumerate(sorted(par_cle.items(), key=lambda kv: kv[1][0]))]
        self._classe_de = {l: c for c in self.classes for l in c.couches}
        self._verrou = threading.Lock()
        self.usage = np.zeros((1 + max(self.couches), self.nombre), dtype=np.int64)
        self.trouves = self.lus = self.anticipes_lus = self.anticipes_utiles = self.anticipes_perdus = 0
        self.anticipes_annules = 0
        self.octets_lus = 0
        self.attente_s = 0.0
        self._fils = fils
        self._reservoir = _Reservoir(fils, self._fin_travail)
        self.arene = None
        self._vue = None
        try:
            self._construire(int(budget_octets))
        except BaseException:                     # arène refusée (MemoryError) : fils et fichiers rendus
            self._reservoir.fermer()
            for lec in self._lecteurs.values():
                lec.fermer()
            raise
        if profil is not None:
            self.prechauffer(profil)

    # ---------- construction

    def _parts(self, octets: int) -> list[int]:
        """Places de chaque classe : au prorata des octets de leurs experts (autant de places par couche), au moins
        min_places chacune."""
        poids = [len(c.couches) * c.taille for c in self.classes]
        total = sum(poids)
        mini = self.min_places
        places = [max(mini, int(octets * p / total) // c.taille) for c, p in zip(self.classes, poids)]
        # l'alignement des régions coûte au plus ALIGNEMENT octets par région : on retire une place si ça déborde
        while sum(self._octets_classe(c, n) for c, n in zip(self.classes, places)) > max(octets, 0) and any(
                n > mini for n in places):
            i = max(range(len(places)), key=lambda j: places[j] * self.classes[j].taille)
            places[i] -= 1
        if sum(self._octets_classe(c, n) for c, n in zip(self.classes, places)) >= GRANDE_ARENE:
            # grande arène (F-mlx : tableau à lignes de 16 Kio) : chaque région, un nombre entier de lignes
            places = [max(_haut(mini, self._pas(c)), n // self._pas(c) * self._pas(c))
                      for c, n in zip(self.classes, places)]
        return places

    @staticmethod
    def _pas(c: Classe) -> int:
        """Nombre de places dont chaque région de la classe fait un multiple de ALIGNEMENT octets."""
        pas = 1
        for o in c.octets:
            pas = math.lcm(pas, ALIGNEMENT // math.gcd(o, ALIGNEMENT))
        return pas

    @staticmethod
    def _octets_classe(c: Classe, places: int) -> int:
        return sum(_haut(places * o, ALIGNEMENT) for o in c.octets)

    def _construire(self, budget: int) -> None:
        F = self.F
        places = self._parts(budget)
        pos = 0
        for c, n in zip(self.classes, places):
            regions = []
            for o in c.octets:
                regions.append(pos)
                pos += _haut(n * o, ALIGNEMENT)
            c.places, c.regions = n, tuple(regions)
            c.lru, c.anticipes, c.epingles, c.en_vol = OrderedDict(), OrderedDict(), set(), set()
            c.libres = list(range(n - 1, -1, -1))
        self.budget_octets = budget
        self.octets_arene = max(pos, 1)
        self.arene = F.arene(self.octets_arene, self.ou)
        self._vue = _vue_arene(self.arene)
        for c in self.classes:
            c.poids = tuple(F.poids_arene(self.arene, r, f, (c.places,) + fo,
                                          nom=f"experts[classe {c.numero}].{self.projections[k]}")
                            for k, (r, f, fo) in enumerate(zip(c.regions, c.formats, c.formes)))
        self._ou: dict[tuple[int, int], Classe] = {}

    # ---------- accès

    def classe(self, l: int) -> Classe:
        return self._classe_de[l]

    def poids(self, l: int) -> tuple:
        """Les Poids (places, sorties, entrées) de chaque projection pour la couche l (ids = places)."""
        return self._classe_de[l].poids

    def capacite(self, l: int) -> int:
        """Experts distincts qu'une demande de la couche l peut épingler en plus de ceux déjà épinglés."""
        with self._verrou:
            return self._classe_de[l].remplacables()

    def en_memoire(self, l: int, e: int) -> bool:
        c = self._classe_de[l]
        ent = c.lru.get((l, e)) or c.anticipes.get((l, e))
        return ent is not None and not ent.restantes

    def ordre(self, l: int | None = None) -> list[tuple[int, int]]:
        """Experts du LRU (toutes classes, ou celle de l), du moins au plus récemment utilisé (tests)."""
        cs = self.classes if l is None else [self._classe_de[l]]
        return [cle for c in cs for cle in c.lru]

    # ---------- places

    def _prendre_place(self, c: Classe, anticipation: bool = False, lru: bool = True) -> int | None:
        """Une place remplaçable de la classe : libre, sinon la plus ancienne anticipation inutilisée, sinon (si
        `lru`) le plus ancien expert du LRU ; jamais épinglée ni en cours de lecture. Pour une anticipation : None
        s'il n'y en a pas (une demande lève CapaciteDepassee)."""
        if c.libres:
            return c.libres.pop()
        for cle, ent in c.anticipes.items():
            if ent.place not in c.epingles and not ent.restantes:
                del c.anticipes[cle]
                del self._ou[cle]
                self.anticipes_perdus += 1
                return ent.place
        if lru:
            if self.politique == "mixte":
                # parmi les CANDIDATS plus anciens remplaçables, le moins demandé depuis le chargement (usage)
                vieux = []
                for cle, ent in c.lru.items():
                    if ent.place not in c.epingles and not ent.restantes:
                        vieux.append(cle)
                        if len(vieux) >= CANDIDATS:
                            break
                if vieux:
                    cle = min(vieux, key=lambda k: self.usage[k[0], k[1]])
                    place = c.lru.pop(cle).place
                    del self._ou[cle]
                    return place
            for cle, ent in c.lru.items():
                if ent.place not in c.epingles and not ent.restantes:
                    del c.lru[cle]
                    del self._ou[cle]
                    return ent.place
        if anticipation:
            return None
        raise CapaciteDepassee(f"classe {c.numero} : aucune place remplaçable ({c.places} places, "
                               f"{len(c.epingles)} épinglées)")

    def _travaux(self, c: Classe, ent: _Entree) -> list:
        l, e = ent.cle
        travaux = []
        for k, m in enumerate(self.matrices[l]):
            debut = m.debut + e * m.octets
            dest = c.regions[k] + ent.place * m.octets
            for d, t in self._morceaux(debut, m.octets):
                travaux.append(_Travail(ent, self._lecteurs[m.fichier], d, t,
                                        self._destination(dest + (d - debut), t), c))
        ent.restantes = len(travaux)
        ent.pret.clear()
        ent.travaux = travaux
        c.en_vol.add(ent.place)
        return travaux

    def _morceaux(self, debut: int, taille: int) -> list[tuple[int, int]]:
        if self.mode_lecture == "exact":
            return [(debut, taille)]
        a, b = _haut(debut, ALIGNEMENT), (debut + taille) // ALIGNEMENT * ALIGNEMENT
        if b <= a:
            return [(debut, taille)]
        return [(d, t) for d, t in ((debut, a - debut), (a, b - a), (b, debut + taille - b)) if t > 0]

    def _destination(self, decalage: int, taille: int):
        if self._vue is not None:
            return self._vue[decalage : decalage + taille]
        return _Tampon(self.F, self.arene, decalage, taille)

    def _fin_travail(self, t: _Travail, erreur: BaseException | None) -> None:
        if erreur is None and isinstance(t.destination, _Tampon):
            try:
                t.destination.vider()
            except BaseException as e:
                erreur = e
        with self._verrou:
            ent = t.entree
            if erreur is not None and ent.erreur is None:
                ent.erreur = erreur
            ent.restantes -= 1
            self.octets_lus += t.taille
            if ent.restantes == 0:
                ent.travaux = []
                t.classe.en_vol.discard(ent.place)
                if ent.erreur is not None:          # expert illisible : retiré du cache, sa place rendue
                    c = t.classe
                    for d in (c.lru, c.anticipes):
                        if d.get(ent.cle) is ent:
                            del d[ent.cle]
                            self._ou.pop(ent.cle, None)
                            c.libres.append(ent.place)
                ent.pret.set()

    def demander(self, l: int, ids, chauds=None) -> Demande:
        """Voir l'en-tête du module. ids : entiers (n'importe quelle forme) ; les places rendues ont sa forme.
        chauds : None, tous les experts demandés deviennent les plus récents du LRU ; sinon les numéros qui le
        deviennent, les autres passant du côté ancien (lecture d'un prompt : seuls les experts de ses derniers jetons
        sont « adoptés », ceux du reste du prompt partent les premiers et n'évincent pas ceux de la génération)."""
        I = np.asarray(ids, dtype=np.int64)
        c = self._classe_de[l]
        plats = I.reshape(-1)
        if plats.size and (plats.min() < 0 or plats.max() >= self.nombre):
            raise ValueError(f"experts : numéro hors de [0, {self.nombre})")
        uniques = list(dict.fromkeys(int(e) for e in plats))
        chauds = None if chauds is None else {int(e) for e in np.asarray(chauds).reshape(-1)}
        travaux, attente, promus = [], [], []
        place_de: dict[int, int] = {}
        pret_de: dict[int, bool] = {}
        with self._verrou:
            absents = [e for e in uniques if (l, e) not in self._ou]
            presents_libres = 0                   # présents, remplaçables, et que cette demande va épingler
            for e in uniques:
                if (l, e) in self._ou:
                    ent = self._entree(c, (l, e))
                    presents_libres += ent.place not in c.epingles and not ent.restantes
            if len(absents) > c.remplacables() - presents_libres:
                raise CapaciteDepassee(f"couche {l} : {len(uniques)} experts demandés, {c.remplacables()} places "
                                       f"remplaçables dans la classe {c.numero} ({c.places} places)")
            np.add.at(self.usage[l], np.asarray(uniques, dtype=np.int64), 1)
            for e in uniques:
                cle = (l, e)
                ent = c.lru.get(cle)
                if ent is not None:
                    c.lru.move_to_end(cle)
                    self.trouves += 1
                else:
                    ent = c.anticipes.pop(cle, None)
                    if ent is not None:
                        c.lru[cle] = ent
                        self.anticipes_utiles += 1
                        self.trouves += 1
                        if ent.restantes:
                            promus += ent.travaux
                    else:
                        place = self._prendre_place(c)
                        ent = _Entree(cle, place)
                        c.lru[cle] = ent
                        self._ou[cle] = c
                        travaux += self._travaux(c, ent)
                        self.lus += 1
                if chauds is not None and e not in chauds:
                    c.lru.move_to_end(cle, last=False)
                c.epingles.add(ent.place)
                if ent.restantes:
                    attente.append(ent)
                place_de[e] = ent.place
                pret_de[e] = not ent.restantes
            self._annuler_anticipations(l)
        self._reservoir.promouvoir(promus)
        self._reservoir.soumettre(travaux, urgent=True)
        places = np.fromiter((place_de[int(e)] for e in plats), dtype=np.int32, count=plats.size).reshape(I.shape)
        prets = np.fromiter((pret_de[int(e)] for e in plats), dtype=bool, count=plats.size).reshape(I.shape)
        return Demande(places, prets, attente, self)

    @staticmethod
    def _entree(c: Classe, cle) -> _Entree:
        return c.lru.get(cle) or c.anticipes[cle]

    def places(self, l: int, ids, chauds=None) -> np.ndarray:
        return self.demander(l, ids, chauds).attendre()

    def _annuler_anticipations(self, l: int) -> None:
        """Sous le verrou : les anticipations des couches ≤ l qu'aucun fil n'a commencé à lire sont abandonnées (la
        demande de la couche l est passée : les lire prendrait le SSD aux suivantes) ; leurs places sont rendues."""
        with self._reservoir._cond:
            for c in self.classes:
                for cle, ent in list(c.anticipes.items()):
                    if cle[0] > l or not ent.restantes or any(t.pris for t in ent.travaux):
                        continue
                    for t in ent.travaux:
                        t.pris = True
                    ent.travaux, ent.restantes = [], 0
                    ent.pret.set()
                    c.en_vol.discard(ent.place)
                    del c.anticipes[cle]
                    del self._ou[cle]
                    c.libres.append(ent.place)
                    self.anticipes_annules += 1

    def anticiper(self, l: int, ids, n: int, evincer: bool = True, maximum: int | None = None) -> int:
        """Lecture de fond d'au plus n experts absents parmi `ids` (dans l'ordre : le plus probable d'abord), dans des
        places hors du LRU. evincer=False : seulement dans des places libres ou d'anciennes anticipations. maximum :
        anticipations en attente au plus dans la classe (défaut max_anticipes ; une couche entière pour un long
        prompt). Rend le nombre de lectures lancées."""
        if n <= 0 or l not in self._classe_de:
            return 0
        plafond = self.max_anticipes if maximum is None else int(maximum)
        c = self._classe_de[l]
        travaux, lancees = [], 0
        with self._verrou:
            for e in (int(v) for v in np.asarray(ids).reshape(-1)):
                if lancees >= n:
                    break
                cle = (l, e)
                if cle in self._ou or not 0 <= e < self.nombre:
                    continue
                if len(c.anticipes) >= plafond:
                    vieux = next((k for k, v in c.anticipes.items() if not v.restantes and v.place not in c.epingles),
                                 None)
                    if vieux is None:
                        break
                    c.libres.append(c.anticipes.pop(vieux).place)
                    del self._ou[vieux]
                    self.anticipes_perdus += 1
                place = self._prendre_place(c, anticipation=True, lru=evincer)
                if place is None:
                    break
                ent = _Entree(cle, place)
                c.anticipes[cle] = ent
                self._ou[cle] = c
                travaux += self._travaux(c, ent)
                lancees += 1
                self.anticipes_lus += 1
        self._reservoir.soumettre(travaux, urgent=False)
        return lancees

    def liberer(self) -> None:
        """Plus aucun calcul en vol ne lit les places épinglées (voir l'en-tête) : elles redeviennent remplaçables."""
        with self._verrou:
            for c in self.classes:
                c.epingles.clear()

    def attendre_tout(self) -> None:
        """Attend la fin de toutes les lectures lancées (anticipations comprises)."""
        with self._verrou:
            ents = [e for c in self.classes for d in (c.lru, c.anticipes) for e in d.values() if e.restantes]
        for e in ents:
            e.pret.wait()

    # ---------- préchauffage, taille

    def prechauffer(self, usage, attendre: bool = True) -> int:
        """Remplit les places libres avec les experts les plus demandés d'après `usage` (couches × experts), les plus
        demandés évincés en dernier. Rend le nombre d'experts lus."""
        usage = np.asarray(usage)
        if usage.ndim != 2 or usage.shape[1] != self.nombre:
            return 0
        n = 0
        travaux = []
        with self._verrou:
            for c in self.classes:
                couches = [l for l in c.couches if l < usage.shape[0]]
                if not couches or not c.libres:
                    continue
                sous = usage[couches]
                rang = np.argsort(-sous.reshape(-1), kind="stable")
                choix = [(couches[i // self.nombre], int(i % self.nombre)) for i in rang
                         if sous.reshape(-1)[i] > 0][: len(c.libres)]
                for cle in reversed(choix):
                    if cle in self._ou:
                        continue
                    ent = _Entree(cle, c.libres.pop())
                    c.lru[cle] = ent
                    self._ou[cle] = c
                    travaux += self._travaux(c, ent)
                    n += 1
        self._reservoir.soumettre(travaux, urgent=True)
        if attendre:
            self.attendre_tout()
        return n

    def redimensionner(self, budget_octets: int) -> dict:
        """Nouvelle arène de `budget_octets` (l'ancienne rendue d'abord : jamais les deux en mémoire) ; les experts les
        plus récemment utilisés y sont relus autant qu'il en tient. Aucun calcul ne doit lire l'arène pendant l'appel ;
        les Poids rendus par poids() avant l'appel ne servent plus."""
        t0 = time.perf_counter()
        self.attendre_tout()
        with self._verrou:
            chauds = {c.numero: list(c.lru) for c in self.classes}
            avant = sum(len(v) for v in chauds.values())
            for c in self.classes:
                c.poids = ()
            self.arene = self._vue = None
        vider = getattr(self.F, "noyau", None)
        if callable(vider):
            self.F.noyau("vider_memoire", lambda: None)()
        self._construire(int(budget_octets))
        travaux, gardes = [], 0
        with self._verrou:
            for c in self.classes:
                garder = chauds[c.numero][-len(c.libres):] if c.libres else []
                for cle in garder:
                    ent = _Entree(cle, c.libres.pop())
                    c.lru[cle] = ent
                    self._ou[cle] = c
                    travaux += self._travaux(c, ent)
                gardes += len(garder)
        self._reservoir.soumettre(travaux, urgent=True)
        self.attendre_tout()
        return {"experts_avant": avant, "experts_gardes": gardes, "places": sum(c.places for c in self.classes),
                "octets": self.octets_arene, "duree_s": round(time.perf_counter() - t0, 3)}

    def vider(self) -> None:
        """Oublie tous les experts (cache froid, mesures) ; aucune lecture ni calcul ne doit être en cours."""
        self.attendre_tout()
        with self._verrou:
            for c in self.classes:
                c.lru, c.anticipes, c.epingles, c.en_vol = OrderedDict(), OrderedDict(), set(), set()
                c.libres = list(range(c.places - 1, -1, -1))
            self._ou.clear()

    # ---------- état

    def stats(self) -> dict:
        total = self.trouves + self.lus
        return {"places": sum(c.places for c in self.classes), "occupees": len(self._ou),
                "octets_arene": self.octets_arene, "trouves": self.trouves, "lus": self.lus,
                "taux": self.trouves / total if total else 0.0, "anticipes_lus": self.anticipes_lus,
                "anticipes_annules": self.anticipes_annules,
                "anticipes_utiles": self.anticipes_utiles, "anticipes_perdus": self.anticipes_perdus,
                "octets_lus": self.octets_lus, "attente_s": round(self.attente_s, 4),
                "classes": [{"couches": len(c.couches), "places": c.places, "formats": list(c.formats),
                             "octets_place": c.taille} for c in self.classes]}

    def remettre_compteurs(self) -> None:
        self.trouves = self.lus = self.anticipes_lus = self.anticipes_utiles = self.anticipes_perdus = 0
        self.anticipes_annules = 0
        self.octets_lus, self.attente_s = 0, 0.0

    def fermer(self) -> None:
        try:
            self.attendre_tout()
        finally:
            self._reservoir.fermer()
            for lec in self._lecteurs.values():
                lec.fermer()
            self._lecteurs.clear()
            for c in self.classes:
                c.poids = ()
            self.arene = self._vue = None


class _Tampon:
    """Destination d'une lecture quand l'arène n'a pas de vue modifiable : un tampon, puis F.ecrire."""

    def __init__(self, F, arene, decalage: int, taille: int):
        self.F, self.arene, self.decalage = F, arene, decalage
        self.tab = np.empty(taille, dtype=np.uint8)

    def __buffer__(self, flags):                     # Python ≥ 3.12 : Lecteur.lire écrit dans self.tab
        return memoryview(self.tab)

    def vider(self) -> None:
        self.F.ecrire(self.arene, self.decalage, self.tab)


def budget_par_defaut(octets_denses: int, memoire: str, ram: int | None = None) -> int:
    """Octets de l'arène des experts sur ce Mac (mémoire unifiée), selon le réglage : « rapide » vise ≈ 65 % de la RAM
    pour tout le modèle (placement.PARTS_RAM_RAPIDE de macOS ; au-delà, macOS échange), « econome » ≈ 12 Gio au plus.
    On retire la partie dense et une marge (caches KV, états, tampons de calcul, instantanés)."""
    if ram is None:
        try:
            import os
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            ram = 32 * GIO
    total = 0.65 * ram if memoire == "rapide" else min(12 * GIO, 0.5 * ram)
    marge = 2.5 * GIO if memoire == "rapide" else 1.5 * GIO
    return int(max(1 * GIO, total - octets_denses - marge))


__all__ = ["ALIGNEMENT", "CapaciteDepassee", "Classe", "Demande", "ExpertsSSD", "Matrice", "PROJECTIONS",
           "budget_par_defaut", "matrices_experts"]
