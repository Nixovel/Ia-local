# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Experts de qwen4exp calculés tout entiers par la carte : les plus demandés dans sa mémoire, tous les autres en RAM
ÉPINGLÉE, que la carte lit elle-même à travers le PCIe. Un jeton de génération est alors UN graphe de la carte, sans
morceau du processeur, sans rappel Python et sans lecture du SSD.

Pourquoi (Qwen4-35B-A3B UD-Q4_K_XL, RTX 5080, PCIe 5.0 x16, Ryzen 7 9800X3D, 13/12/2026). Avec ExpertsCarte et ExpertsRam
(qwen4exp_f.py), un jeton prenait 37 ms : 10 de calcul sur la carte, et ≈ 18 perdues dans les 40 allers-retours entre la
carte et le processeur (un par couche), avant même de compter les experts. Or la carte lit la RAM épinglée à 50-58 Go/s
quand elle recopie des lignes entières (get_rows), autant qu'une copie DMA ; 13 à 25 Go/s seulement si le produit
(mul_mat_id) la lit directement. Un expert absent de la carte (≈ 2 Mio) coûte donc ≈ 40 µs.

Rangement.
  - Une FICHE : les trois matrices d'un expert (gate, up, down) à la suite, octets du GGUF tels quels, complétées à un
    pas multiple de la taille de leurs blocs. Une CLASSE : les couches dont les fiches ont le même format.
  - Chaque classe a une arène sur la carte et des arènes en RAM épinglée (au plus MORCEAU_EPINGLE chacune), toutes
    alignées sur le même pas. Une fiche a donc un NUMÉRO DE PLACE unique, où qu'elle soit : (son adresse − début de
    l'arène de la carte) / pas, de 0 à n − 1 sur la carte, ailleurs en RAM. Chaque expert est rangé une seule fois, d'un
    côté ou de l'autre ; une place de RAM par classe reste libre (échanges).
  - Dans le graphe : numéros d'experts du routeur → places (table de la couche, sur la carte) → fiches recopiées dans un
    tampon de calcul (F.lire_fiches) → F.moe. Le même graphe sert où que soient les experts.

Arène adaptative : entre deux jetons, adapter() échange les experts de la carte les moins demandés contre ceux de la RAM
qui le sont le plus, TOUTES COUCHES d'une classe confondues, puis réécrit la table (même adresse : graphes rejoués
inchangés).

Long prompt, couche par couche : charger_relais(l) recopie les fiches de toute la couche dans un tampon fixe de la carte (le
relais), dans l'ordre des experts ; les produits par lots de ggml-cuda (MMQ) y lisent des numéros d'experts.

Condition : toute la RAM qu'il faut doit être là (besoin()) ; sinon, l'appelant garde ExpertsCarte et ExpertsRam.
"""
from __future__ import annotations

import ctypes
import math
import time
from typing import Sequence

import numpy as np

from ..experts_ssd import matrices_experts

GIO = 1 << 30
MORCEAU_EPINGLE = 512 << 20           # octets au plus par arène épinglée : Windows en accorde en tout ≈ la moitié de la
                                      # RAM, à partager avec les autres programmes de la carte (14,5 Gio sur 31,1 le
                                      # 13/12/2026) ; de petits morceaux vont au plus près de cette limite
LOT_LECTURE = 64                      # fiches lues ensemble sur le SSD vers la carte
EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def _haut(n: int, a: int) -> int:
    return -(-n // a) * a


COLONNES = 512                        # MATRIX_ROW_PADDING de ggml-cuda : ses noyaux par lots lisent la dernière ligne d'une
                                      # matrice jusqu'à ce multiple de colonnes, donc au-delà de la matrice


class _Classe:
    """Les couches dont les fiches ont le même format ; un expert y est numéroté rang de la couche × nombre + e."""

    def __init__(self, couches: list[int], matrices: tuple, nombre: int, octets_bloc):
        self.couches, self.nombre = couches, nombre
        self.rang = {l: i for i, l in enumerate(couches)}
        self.total = len(couches) * nombre
        self.matrices, d = [], 0                                # (format, (sorties, entrées), décalage dans la fiche)
        for mat in matrices:
            self.matrices.append((mat.nom_type, mat.forme, d))
            d += mat.octets
            if mat.forme[1] % COLONNES:                         # de quoi lire au-delà de la dernière ligne (bourrer)
                ligne = mat.octets // mat.forme[0]
                d = _haut(d + -(-ligne * (COLONNES - mat.forme[1] % COLONNES) // mat.forme[1]), 16)
        # pas : multiple de la taille des blocs de chaque format (ggml compte les pas en blocs) et de 16 (copies par
        # mots de 16 octets de get_rows, et l'alignement qu'ont les blocs dans le fichier)
        self.pas = _haut(d, math.lcm(16, *(octets_bloc(mat.nom_type) for mat in matrices)))
        fins = [d + mat.octets for (_, _, d), mat in zip(self.matrices, matrices)]
        debuts = [d for _, _, d in self.matrices[1:]] + [self.pas]
        self.deborde = any(mat.forme[1] % COLONNES for mat in matrices)      # copies de génération : dans le relais
        self.vides = [(a, b - a) for a, b in zip(fins, debuts) if b > a]     # octets d'une fiche hors de ses matrices
        self.n_carte = 0
        self.arene = self.source = self.table = None
        self.epinglees: list = []
        self.place = np.zeros(self.total, np.int32)             # expert → place
        self.sur = np.zeros(self.total, bool)                   # expert → sur la carte ?
        self.occupants = np.zeros(0, np.int64)                  # place de la carte → expert
        self.libre = 0                                          # la place de RAM inoccupée

    def adresse(self, place: int) -> int:
        return self.arene.stockage.adresse + int(place) * self.pas

    def bourrer(self, adresse: int) -> None:
        """Met à zéro les vides de la fiche de RAM à cette adresse. La carte les multiplie par des zéros : des restes d'une
        autre fiche, lus comme un facteur infini, donneraient un résultat invalide."""
        for d, octets in self.vides:
            ctypes.memset(int(adresse) + d, 0, octets)


class ExpertsDirects:
    """Voir l'en-tête du module. F : F-ggml avec une carte ; budget : octets de la carte (relais compris) ; score
    (couches, nombre) : demandes attendues de chaque expert (None : toutes égales) ; fiches_relais : places du relais
    (None : une couche entière, ce que demande charger_relais)."""

    def __init__(self, F, gguf, couches: Sequence[int], budget: int, score=None, journal=print,
                 fiches_relais: int | None = None):
        self.F = F
        self.couches = [int(l) for l in couches]
        self.matrices = matrices_experts(gguf, self.couches)
        self.nombre = int(gguf.tenseurs[f"blk.{self.couches[0]}.{EXPERTS[0]}.weight"].dims[2])
        self.journal = journal
        self.echanges = self.octets_echanges = 0
        self.part_usage = 0.0
        self.relais = None
        groupes: dict[tuple, list[int]] = {}
        for l in self.couches:
            groupes.setdefault(tuple((m.nom_type, m.forme, m.octets) for m in self.matrices[l]), []).append(l)
        octets_bloc = lambda nom: F.m.blocs[_code(nom)][1]  # noqa: E731
        self.classes = [_Classe(ls, self.matrices[ls[0]], self.nombre, octets_bloc) for ls in groupes.values()]
        self.classe = {l: c for c in self.classes for l in c.couches}
        self.fiches_relais = min(self.nombre, int(fiches_relais or self.nombre))
        self.octets_relais = self.fiches_relais * max(c.pas for c in self.classes)
        self.score = np.ones((max(self.couches) + 1, self.nombre)) if score is None else np.asarray(score, np.float64)
        self._repartir(int(budget) - self.octets_relais)

    # ---------- répartition

    def _repartir(self, budget: int) -> None:
        """Les experts de la carte : les mieux notés par octet, toutes classes confondues, dans le budget."""
        notes, pas, cl = [], [], []
        for i, c in enumerate(self.classes):
            notes.append(self.score[c.couches].reshape(-1) / c.pas)
            pas.append(np.full(c.total, c.pas, np.int64))
            cl.append(np.full(c.total, i))
        notes, pas, cl = np.concatenate(notes), np.concatenate(pas), np.concatenate(cl)
        ordre = np.argsort(-notes, kind="stable")
        pris = ordre[np.cumsum(pas[ordre]) <= max(0, budget)]
        garde = np.zeros(len(notes), bool)
        garde[pris] = True
        a = 0
        for c in self.classes:
            c.sur = garde[a:a + c.total].copy()
            if not c.sur.any():                                  # au moins une place : le début de la table
                c.sur[int(np.argmax(notes[a:a + c.total]))] = True
            c.n_carte = int(c.sur.sum())
            a += c.total

    def besoin(self) -> int:
        """Octets de RAM épinglée qu'il faut (alignements compris)."""
        s = 0
        for c in self.classes:
            n = c.total - c.n_carte + 1
            s += n * c.pas + -(-n // self._par_morceau(c)) * c.pas
        return s

    @property
    def octets_arene(self) -> int:
        return sum(c.n_carte * c.pas for c in self.classes)

    @staticmethod
    def _par_morceau(c: _Classe) -> int:
        return max(1, (MORCEAU_EPINGLE - c.pas) // c.pas)

    # ---------- chargement

    def charger(self) -> None:
        """Réserve la mémoire des deux côtés et lit tous les experts sur le SSD (lecture directe). MemoryError si la
        carte ou le système refuse : tout est alors rendu."""
        from ..es.lecteur import Lecteur
        t0 = time.perf_counter()
        F = self.F
        lecteurs: dict = {}

        def lecteur(mat):
            if mat.fichier not in lecteurs:
                lecteurs[mat.fichier] = Lecteur(mat.fichier, sans_cache=True)
            return lecteurs[mat.fichier]

        try:
            for c in self.classes:
                c.arene = F.arene(c.n_carte * c.pas, "carte")
            self.relais = F.arene(self.octets_relais, "carte")
            for c in self.classes:
                self._epingler(c)
                c.source = F.table_fiches(c.arene, c.pas, c.n_carte)
            transit = F.arene(LOT_LECTURE * max(c.pas for c in self.classes), "hote_epingle")
            for c in self.classes:
                ids = np.flatnonzero(c.sur)
                c.occupants = ids.copy()
                c.place[ids] = np.arange(len(ids), dtype=np.int32)
                for a in range(0, len(ids), LOT_LECTURE):
                    lot = ids[a:a + LOT_LECTURE]
                    self._lire(c, lot, [transit.stockage.adresse + i * c.pas for i in range(len(lot))], lecteur)
                    c.arene.stockage.ecrire(a * c.pas, transit.stockage.vue_hote(0, len(lot) * c.pas))
                hors = np.flatnonzero(~c.sur)
                for a in range(0, len(hors), 4 * LOT_LECTURE):
                    lot = hors[a:a + 4 * LOT_LECTURE]
                    self._lire(c, lot, [c.adresse(p) for p in c.place[lot]], lecteur)
                c.table = F.entree_carte(c.place.reshape(-1, 1))
            del transit
        except BaseException:
            self.fermer()
            raise
        finally:
            for lec in lecteurs.values():
                lec.fermer()
        total = self.score[self.couches].sum()
        self.part_usage = float(sum(self.score[c.couches].reshape(-1)[c.sur].sum() for c in self.classes) / max(total, 1e-9))
        n = sum(c.n_carte for c in self.classes)
        self.journal(f"experts lus par la carte : {n} sur {self.nombre * len(self.couches)} dans sa mémoire "
                     f"({self.octets_arene / GIO:.2f} Gio), les autres en RAM épinglée ({self.besoin() / GIO:.2f} Gio) ; "
                     f"lus en {time.perf_counter() - t0:.1f} s")

    def _epingler(self, c: _Classe) -> None:
        """Les places de RAM de la classe : une par expert hors de la carte, et une libre."""
        n, base = c.total - c.n_carte + 1, c.arene.stockage.adresse
        places = []
        while n:
            k = min(n, self._par_morceau(c))
            S = self.F.arene((k + 1) * c.pas, "hote_epingle")
            c.epinglees.append(S)
            premiere = -(-(S.stockage.adresse - base) // c.pas)
            places.extend(range(premiere, premiere + k))
            n -= k
        if max(abs(places[0]), abs(places[-1])) >= 1 << 31:
            raise MemoryError("RAM épinglée trop loin de la mémoire de la carte pour un numéro de place sur 32 bits")
        hors = np.flatnonzero(~c.sur)
        c.place[hors] = np.asarray(places[:len(hors)], np.int32)
        c.libre = places[len(hors)]

    def _lire(self, c: _Classe, experts, adresses, lecteur) -> None:
        """Les fiches `experts` (numéros dans la classe) lues sur le SSD à ces adresses (RAM)."""
        futurs = []
        for x, adresse in zip(experts, adresses):
            c.bourrer(adresse)
            l, e = c.couches[int(x) // self.nombre], int(x) % self.nombre
            for mat, (_, _, d) in zip(self.matrices[l], c.matrices):
                vue = np.ctypeslib.as_array((ctypes.c_uint8 * mat.octets).from_address(int(adresse) + d))
                futurs.append(lecteur(mat).soumettre(mat.debut + e * mat.octets, mat.octets, vue))
        erreur = None
        for f in futurs:                                         # toutes finies avant de rendre la mémoire
            try:
                f.result()
            except BaseException as e:                           # noqa: BLE001
                erreur = erreur or e
        if erreur is not None:
            raise erreur

    # ---------- calcul

    def poids(self, l: int, ids) -> tuple:
        """Les poids des experts ids (n,) i32 de la couche l, recopiés dans le graphe (F.lire_fiches) : pour F.moe avec
        ids = rang dans `ids`."""
        F, c = self.F, self.classe[l]
        a = c.rang[l] * self.nombre
        places = F.reshape(F.get_rows(F.vue(c.table, 0, a, a + self.nombre), ids), (F.forme(ids)[0],))
        vers = self.relais if c.deborde and F.forme(places)[0] <= self.fiches_relais else None
        return F.lire_fiches(c.source, places, c.matrices, vers=vers)

    def charger_relais(self, l: int) -> tuple:
        """Tous les experts de la couche l recopiés dans le relais, sans attendre ; rend leurs poids (ids = numéros
        d'experts), valables jusqu'au charger_relais suivant."""
        F, c = self.F, self.classe[l]
        a = c.rang[l] * self.nombre
        F.copier_fiches(c.source, F.reshape(F.vue(c.table, 0, a, a + self.nombre), (self.nombre,)), self.relais)
        return F.poids_fiches(self.relais, 0, c.pas, self.nombre, c.matrices)

    # ---------- arène adaptative

    def adapter(self, score: np.ndarray, maximum: int, seuil: float) -> int:
        """Les au plus `maximum` échanges qui rapportent le plus, chacun d'un gain de plus de `seuil` (score[l, e] :
        demandes de l'expert par jeton). Aucun calcul ne doit être en cours. Rend le nombre d'échanges."""
        propositions = []
        for i, c in enumerate(self.classes):
            s = score[c.couches].reshape(-1)
            dedans, dehors = s[c.occupants], np.where(c.sur, -np.inf, s)
            k = min(maximum, c.n_carte, c.total - c.n_carte)
            if k <= 0:
                continue
            sortants = np.argpartition(dedans, k - 1)[:k]
            sortants = sortants[np.argsort(dedans[sortants], kind="stable")]
            entrants = np.argpartition(-dehors, k - 1)[:k]
            entrants = entrants[np.argsort(-dehors[entrants], kind="stable")]
            gains = dehors[entrants] - dedans[sortants]
            propositions += [(float(g), i, int(p), int(x)) for g, p, x in zip(gains, sortants, entrants) if g > seuil]
        propositions.sort(key=lambda g: -g[0])
        propositions = propositions[:maximum]
        for i, c in enumerate(self.classes):
            echanges = []
            for _, j, p, x in propositions:
                if j != i:
                    continue
                v, q = int(c.occupants[p]), int(c.place[x])
                echanges.append((p, c.adresse(c.libre), c.adresse(q)))
                c.place[v], c.sur[v] = c.libre, False
                c.place[x], c.sur[x] = p, True
                c.occupants[p], c.libre = x, q
            if echanges:
                self.F.echanger_fiches(c.arene, c.pas, echanges)
                self.F.ecrire_tenseur(c.table, c.place.reshape(-1, 1))
                self.echanges += len(echanges)
                self.octets_echanges += 2 * len(echanges) * c.pas
        return len(propositions)

    def sur_carte(self) -> np.ndarray:
        """(couches, nombre) booléens : l'expert est-il dans la mémoire de la carte ?"""
        s = np.zeros((max(self.couches) + 1, self.nombre), bool)
        for c in self.classes:
            s[c.couches] = c.sur.reshape(len(c.couches), self.nombre)
        return s

    def stats(self) -> dict:
        """Pour /props du serveur (mêmes clés qu'ExpertsCarte.stats)."""
        return {"places_carte": sum(c.n_carte for c in self.classes), "experts": self.nombre * len(self.couches),
                "octets_arene": self.octets_arene, "octets_relais": self.octets_relais,
                "part_usage_profil": round(self.part_usage, 3), "echanges": self.echanges,
                "octets_echanges": self.octets_echanges, "processeur": "aucun : RAM épinglée lue par la carte",
                "ram": {"mode": "RAM épinglée", "octets_arene": self.besoin()}}

    def fermer(self) -> None:
        """Rend la mémoire (aucun graphe ne doit plus la lire : l'appelant a libéré ses graphes rejoués)."""
        self.F.synchroniser()
        for c in self.classes:
            c.arene = c.source = c.table = None
            c.epinglees = []
        self.relais = None


def _code(nom_type: str) -> int:
    from ..calcul.ggml.graphe import CODES_GGUF
    return CODES_GGUF[nom_type]


__all__ = ["ExpertsDirects"]
