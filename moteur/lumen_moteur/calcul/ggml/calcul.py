# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
CalculGgml : l'interface F (calcul/interface.py) réalisée avec ggml, sur le processeur (lot C2). Le moteur de graphes
(paresse, matérialisation, fil de calcul, graphes rejoués) est dans graphe.py ; ici, chaque opération vérifie ses
entrées comme numpy_ref (une assertion de ggml arrêterait le processus) puis crée son nœud : une petite fonction qui
construira les tenseurs ggml au moment du calcul.

Traduction des formes : forme NumPy (…, ne1, ne0) ↔ ne de ggml retournés ; ggml_permute prend la permutation
inverse, retournée (voir _perm). Les poids gardent leur format GGUF, en mmap direct : aucun octet copié (sauf Q8_1,
réécrit en Q8_0, et une adresse mal alignée) pour get_rows et dense. Pour mul_mat, une matrice d'un format que
ggml sait entrelacer sur ce processeur est copiée au chargement dans le tampon « CPU_REPACK » de ggml
(graphe.Moteur.rearranger, PoidsGgml.produit ; F.poids le fait dès le chargement, sauf pour les tables de lignes) :
lecture des prompts ≈ 2 fois plus rapide, et mêmes valeurs bit à bit que l'ancien chemin (lin complète le lot jusqu'à
LIGNES_GEMM lignes : voir lin). Les experts empilés (mul_mat_id) restent en mmap. LUMEN_GGML_REARRANGER=0, ou
CalculGgml(rearranger=False), garde tout en mmap.

Écarts connus avec numpy_ref (tous mesurés par tests/test_parite.py et tests/test_calcul_ggml.py)
  - lin, lin_id, moe : ggml convertit les activations dans le « vec_dot_type » du format des poids avant le produit
    (Q8_0 ou Q8_1 pour Q4_0…IQ4_NL, Q8_K pour les K-quants et les i-quants, F16 pour F16, BF16 pour BF16) : un écart
    relatif de l'ordre de 1e-2 en 8 bits, comme llama.cpp et Ollama. type_activations(format) le dit.
  - attention : ggml convertit q au type des clés (f16 pour un cache f16, Q8_0 pour un cache q8_0) ; accumulation
    en f32. Sans masque additif : ggml_flash_attn_ext (masque de visibilité en f16, exact : 0 ou −inf, calculé dans
    le graphe à partir des positions, ce qui permet de rejouer le graphe) ; avec masque additif (biais réels), la voie
    lente mul_mat + soft_max_ext (masque f32, sans arrondi).
  - gelu (approximation tanh) : composée d'opérations exactes en f32 (ggml_gelu passe par une table f16 au
    processeur, à 1e-3 près).
  - top_k : ordre stable exact (égalités : plus petit indice d'abord) jusqu'à 4 096 valeurs par ligne, par un double
    tri sur des clés entières ; au-delà, ggml_argsort (std::sort, ordre des égalités non garanti).
  - argmax : ggml_argmax rend le DERNIER indice d'un maximum ; F-ggml le cherche dans la ligne retournée.
  - delta_a_porte : ggml demande Dk = Dv ; sinon, q, k, v et l'état sont complétés de zéros jusqu'à max(Dk, Dv)
    (même résultat exactement). « entrelacé » : têtes q, k répétées d'abord (ggml ne fait que « tuilé »). L'état
    rendu est contigu (Hv, Dk, Dv), comme le veut F : une transposition à l'entrée et une à la sortie (ggml le range
    (Hv, Dv, Dk)) ; avec etat_natif (et Dk = Dv), l'état reste rangé comme ggml le veut, sans aucune transposition.
  - reshape d'un cache q8_0 en têtes plus petites qu'un bloc de 32 (jouets à D = 16) : ggml ne sait pas en faire une
    vue ; F-ggml rend les valeurs déquantifiées (f32, exactes). Les vrais modèles (D = 64, 128, 256) ont la vue.
  - convertir : q8_0 → f32 directement (vue de lignes d'un cache, pour l'agrandir), q8_0 → f16 et i32 ↔ f16 / bf16
    en passant par f32.

Ajouts à l'interface F faits par ce lot (calcul/interface.py) : rejouable(fonction) et type_activations(format) ;
par le lot P4 : rappel_hote (un calcul du Python dans le graphe : nœud ggml_custom_4d calculé par le processeur, dans le
fil de calcul ; voir _rappel_ggml). Propre à F-ggml : ecrire_tenseur (une table lue par un graphe rejoué, réécrite sur
place entre deux calculs).
"""
from __future__ import annotations

import ctypes
import functools
import inspect
import math
import mmap
import os
import platform
import struct
import sys
import threading
import weakref
from typing import Sequence

import numpy as np

from ...quants import DECODEURS, decoder
from ..interface import (APPARIEMENTS_GDN, EMPLACEMENTS, MODES_ROPE, Arene, InterfaceCalcul, Poids,
                         octets_attendus)
from . import _lib as L
from .carte import repartir
from .graphe import (CODES_GGUF, NOMS_F, TYPES_F, Construction, Moteur, Noeud, Rejouable, Stockage, Tenseur,
                     budget_rearrangement, rendre_pages, retirer_pages)

F32, F16, BF16, I32, Q8_0 = (L.GGML_TYPE_F32, L.GGML_TYPE_F16, L.GGML_TYPE_BF16, L.GGML_TYPE_I32, L.GGML_TYPE_Q8_0)
_NP = {F32: np.float32, F16: np.float16, I32: np.int32}
_RACINE_2_PI = math.sqrt(2.0 / math.pi)
TOPK_EXACT_MAX = 4096                 # n² < 2^24 : clés entières exactes en f32
NOMS_GGUF = {code: nom for nom, code in CODES_GGUF.items()}
EPINGLE_MAX = 4 << 30                 # octets d'une arène épinglée au plus (ggml_backend_cuda_host_buffer_type)
LIGNES_GEMM = 4                       # repack.cpp : lignes d'activations par passe de son noyau gemm (voir lin)
MODES_GGML = {"normal": L.GGML_ROPE_TYPE_NORMAL, "neox": L.GGML_ROPE_TYPE_NEOX, "multi": L.GGML_ROPE_TYPE_MROPE,
              "multi_entrelace": L.GGML_ROPE_TYPE_IMROPE, "vision": L.GGML_ROPE_TYPE_VISION}


class PoidsGgml(Poids):
    """Un tenseur GGUF dans son format stocké, sur un Stockage (mmap du fichier, arène ou copie alignée). noeud : ces
    octets tels quels (get_rows, dense, et les produits si le poids n'est pas réarrangé). produit : la copie
    réarrangée pour mul_mat (Moteur.rearranger), faite au chargement ou au premier produit ; None : pas encore
    essayé, False : pas réarrangé (format, forme, experts empilés, budget, arène, LUMEN_GGML_REARRANGER=0)."""

    def __init__(self, nom_type: str, forme, nom: str, noeud: Noeud, rearrangeable: bool = False):
        super().__init__(nom_type, forme, nom)
        self.noeud = noeud
        self.produit: Noeud | None | bool = None if rearrangeable else False
        self.hybride = False            # copie pour les lots du prompt, octets tels quels pour les jetons seuls
        self.pas_libre = False          # experts à un pas plus grand que leur taille (fiches) : lus tels quels par lin_id

    @classmethod
    def de_noeud(cls, noeud: Noeud, nom_type: str, forme, nom: str = "") -> "PoidsGgml":
        return cls(nom_type, forme, nom, noeud)


class AreneGgml(Arene):
    def __init__(self, octets: int, ou: str, stockage: Stockage):
        super().__init__(octets, ou)
        self.stockage = stockage


# ---------------------------------------------------------------------------------------------------------------
# Outils de construction (appelés au moment du calcul, avec la Construction b)

def _perm(axes: Sequence[int], nd: int) -> list[int]:
    """Permutation NumPy (np.transpose) → arguments de ggml_permute (l'axe ne k de a va à la place p_k)."""
    p = [0, 1, 2, 3]
    for i, src in enumerate(axes):
        p[nd - 1 - src] = nd - 1 - i
    return p


def _f32(b, t: int) -> int:
    return t if L.tenseur(t).type == F32 else b.G.ggml_cast(b.ctx, t, F32)


def _cont(b, t: int) -> int:
    """t contigu ET rangé (nb0 ≤ nb1). ggml_is_contiguous ignore les axes de taille 1 : une transposée dont un axe
    vaut 1 (ne [1, n], nb [4n, 4]) lui paraît contiguë, mais ggml_mul_mat s'arrête alors sur
    GGML_ASSERT(!ggml_is_transposed(a)). Tout opérande de ggml_mul_mat / _mul_mat_id passe par ici."""
    G = b.G
    if G.ggml_is_contiguous(t) and not G.ggml_is_transposed(t):
        return t
    return G.ggml_cont(b.ctx, t)


def _cf(b, t: int) -> int:
    """Contigu et f32."""
    return _cont(b, _f32(b, t))


def _remettre(b, t: int, ne: tuple) -> int:
    """t (contigu) remis à la forme ne (4 axes)."""
    s = L.tenseur(t)
    if tuple(s.ne) == tuple(ne):
        return t
    return b.G.ggml_reshape_4d(b.ctx, _cont(b, t), ne[0], ne[1], ne[2], ne[3])


def _ne(forme) -> tuple:
    return tuple(int(d) for d in reversed(tuple(forme))) + (1,) * (4 - len(forme))


def _prod(xs) -> int:
    p = 1
    for x in xs:
        p *= int(x)
    return p


def _table_de_lignes(nom: str) -> bool:
    """Tables lues ligne par ligne (get_rows) : table des mots, plongements par couche (PLE), positions, types de
    jetons. Pas réarrangées au chargement ; une table liée à la sortie (plongements liés) l'est à son premier produit."""
    return "embd" in nom or "per_layer" in nom or nom.startswith(("token_types", "position"))


class CalculGgml(InterfaceCalcul):
    """Interface F sur ggml : processeur, ou (puce="cuda", lot P3) processeur et carte NVIDIA, les dernières couches
    sur la carte (carte.py). Opérations décrites dans calcul/interface.py ; écarts dans l'en-tête."""

    nom = "ggml-cpu"
    puce = "cpu"
    exact = False

    def __init__(self, puce: str = "cpu", fils: int | None = None, rearranger: bool = True, **_options):
        from .. import CalculIndisponible
        if puce not in ("cpu", "cuda"):
            raise CalculIndisponible(f"F-ggml sur « {puce} » : pas dans ce lot (Vulkan : lot P2 ; Metal : jamais sans "
                                     f"créneau puce)")
        if not L.disponible():
            raise CalculIndisponible(f"F-ggml (processeur) : {L.raison()}")
        # Carte : si elle manque (module, pilote, aucune carte), le moteur reste sur le processeur (Moteur.raison_carte)
        self.m = Moteur(fils, carte=puce if puce != "cpu" else None)
        self.G = self.m.G
        self.sur_carte = self.m.be_carte is not None
        self.repartition = None                             # carte.Repartition, au premier poids d'un modèle
        self.choix_carte = None                             # placement.ChoixCarte (plan, tête MTP), avec elle
        self._mtp_voulu = "non"                             # tête MTP voulue par l'architecture (preparer_placement)
        self._masques: dict = {}
        self._vdt: dict[str, str] = {}
        # Poids réarrangés pour les noyaux du processeur (Moteur.rearranger) : LUMEN_GGML_REARRANGER=0 les coupe. Avec
        # une carte, coupés sauf LUMEN_GGML_REARRANGER=1 : la copie coûte de la RAM, et un poids réarrangé ne part
        # jamais sur la carte (la lecture des prompts y va avec une copie du poids, voir graphe.py).
        self.rearranger_actif = bool(rearranger) and self.m.type_rearrange is not None
        if self.sur_carte and os.environ.get("LUMEN_GGML_REARRANGER", "").strip().lower() not in (
                "1", "oui", "vrai", "true", "yes"):
            self.rearranger_actif = False
        self._arrondis: dict[int, bool] = {}                # format → réarrangé arrondit comme l'ancien chemin
        self.memoire = "rapide"

    def carte(self) -> dict:
        """Où en est la carte : nom, raison si elle manque, répartition des couches, plan (planificateur), mémoire
        libre et occupée."""
        libre, totale = self.m.memoire_carte()
        choix = self.choix_carte
        return {"actif": self.sur_carte, "nom": self.m.nom_carte, "raison": self.m.raison_carte,
                "repartition": self.repartition.vers_dict() if self.repartition else None,
                "explication": choix.plan.explication if choix else (self.repartition.explication()
                                                                      if self.repartition else ""),
                "mtp": choix.mtp if choix else None, "raison_mtp": choix.raison_mtp if choix else "",
                "candidats": choix.candidats if choix else None,
                "octets_arene": self.m.arene_carte.octets if self.m.arene_carte else 0,
                "libre": libre, "totale": totale}

    @property
    def plan(self):
        """Le placement.Plan de la carte (planificateur, lot P3), ou None : /props le donne (« lumen_plan »)."""
        return self.choix_carte.plan if self.choix_carte is not None else None

    def preparer_placement(self, gguf, *, mtp: str = "non") -> None:
        """Avant les poids d'un modèle (lot P3) : ce que le planificateur doit savoir de lui. mtp : « non » (pas de
        tête MTP, ou coupée), « auto » (chargée si le plan juge qu'elle paie sur la carte), « oui » (gardée ; sur la
        carte si elle y tient). Avec une carte, la répartition se fait ici (sinon au premier poids, tête MTP exclue) ;
        choix_carte.mtp dit ensuite où va la tête (« carte », « processeur » ou « non »)."""
        if mtp not in ("non", "auto", "oui"):
            raise ValueError(f"mtp = « {mtp} » : non, auto ou oui")
        self._mtp_voulu = mtp
        if self.sur_carte and self.repartition is None and any(n.startswith("blk.") for n in gguf.tenseurs):
            self._repartir(gguf)

    # ---------- réglages

    @property
    def fils(self) -> int:
        return self.m.fils

    @property
    def fils_lecture(self) -> int:
        return self.m.fils_lecture

    def regler_fils(self, n: int, lecture: int | None = None) -> int:
        """Nombre de fils de calcul du processeur pour la génération (défaut : LUMEN_GGML_FILS, sinon les cœurs
        performants) et pour la lecture des prompts (`lecture` ; défaut : LUMEN_GGML_FILS_LECTURE, sinon tous les
        cœurs physiques, voir graphe.fils_lecture_par_defaut)."""
        return self.m.regler_fils(n, lecture)

    def regler_memoire(self, memoire: str) -> None:
        """Mode de mémoire du moteur (« rapide » ou « econome », __main__.py --memoire), avant le chargement des poids.
        econome : le réarrangement reste (mêmes octets en RAM que le mmap d'un modèle dense, qui lit tous ses poids à
        chaque mot, et lecture des prompts ≈ 2 fois plus rapide ; mesures dans graphe.py), mais borné par le budget
        econome du planificateur (graphe.budget_rearrangement) : au-delà, les poids restent en mmap, que le système
        peut reprendre."""
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"mémoire « {memoire} » : rapide ou econome")
        self.memoire = self.m.memoire = memoire
        if self.m.budget_rearrange is not None or self.m.octets_rearranges:
            self.m.budget_rearrange = budget_rearrangement(memoire)

    def rearrangement(self) -> dict:
        """Où en est le réarrangement des poids : actif ou non, octets copiés en RAM (dont « hybrides » : les pages du
        fichier restent aussi en RAM, pour les jetons de génération), budget, formats vérifiés."""
        return {"actif": self.rearranger_actif, "octets": self.m.octets_rearranges,
                "octets_hybrides": self.m.octets_hybrides, "budget": self.m.budget_rearrange,
                "tampon": "CPU_REPACK" if self.m.type_rearrange else None,
                "arrondi_identique": {NOMS_GGUF.get(c, c): v for c, v in self._arrondis.items()}}

    def type_activations(self, nom_type: str) -> str:
        """Type dans lequel ggml convertit les activations avant un produit par des poids `nom_type` : "f32", "f16",
        "bf16" ou "q8" (Q8_0, Q8_1, Q8_K : 8 bits)."""
        if nom_type not in self._vdt:
            code = 8 if nom_type == "Q8_1" else CODES_GGUF[nom_type]
            tc = L.ggml_type_traits_cpu.from_address(self.G.ggml_get_type_traits_cpu(code))
            vdt = int(tc.vec_dot_type)
            self._vdt[nom_type] = {F32: "f32", F16: "f16", BF16: "bf16"}.get(vdt, "q8")
        return self._vdt[nom_type]

    def synchroniser(self) -> None:
        self.m.synchroniser()

    # ---------- outils

    @staticmethod
    def _n(x) -> Noeud:
        if isinstance(x, Tenseur):
            return x.noeud
        if isinstance(x, PoidsGgml):
            return x.noeud
        if isinstance(x, Poids):
            raise TypeError(f"{x!r} n'est pas un Poids de F-ggml")
        raise TypeError(f"F-ggml : tenseur attendu, reçu {type(x).__name__} (passer par F.entree)")

    @staticmethod
    def _tenseur(x) -> Noeud:
        if isinstance(x, Poids):
            raise TypeError(f"{x!r} est un Poids : passer par F.dense ou une opération qui lit les poids")
        if not isinstance(x, Tenseur):
            raise TypeError(f"F-ggml : tenseur attendu, reçu {type(x).__name__} (passer par F.entree)")
        return x.noeud

    def _flottant(self, x) -> Noeud:
        n = self._tenseur(x)
        if n.type not in (F32, F16, BF16, Q8_0):
            raise TypeError(f"tenseur flottant attendu, reçu {NOMS_F.get(n.type, n.type)}")
        return n

    def _entiers(self, x, nom: str) -> Noeud:
        n = self._tenseur(x)
        if n.type != I32:
            raise TypeError(f"{nom} : indices i32 attendus, reçu {NOMS_F.get(n.type, n.type)}")
        return n

    def _hote(self, n: Noeud) -> np.ndarray | None:
        """Valeurs d'un petit tenseur déjà calculé (pour vérifier des indices), sans attendre un calcul en cours."""
        if n.stockage is None or (n.stockage.ecrivain is not None and not n.stockage.ecrivain.fait.is_set()):
            return None
        if _prod(n.forme) > 1 << 16:
            return None
        return self._lire(n)

    def _nouveau(self, type_, forme, op, srcs, **kw) -> Tenseur:
        return self.m.noeud(type_, forme, op, [self._n(s) if not isinstance(s, Noeud) else s for s in srcs], **kw)

    @staticmethod
    def _axe(axe: int, nd: int) -> int:
        if not -nd <= axe < nd:
            raise ValueError(f"axe {axe} hors des {nd} axes")
        return axe % nd

    # ================================================================================================ données

    def entree(self, a, type=None):
        a = np.asarray(a)
        if type is None:
            type = "f16" if a.dtype == np.float16 else "i32" if a.dtype.kind in "iub" else "f32"
        if type == "i32" and a.dtype.kind in "iub" and a.size:
            if a.min() < -(1 << 31) or a.max() >= 1 << 31:
                raise ValueError("entree : entiers hors de l'intervalle de l'int32")
        if a.ndim > 4:
            raise ValueError(f"entree : {a.ndim} axes (F-ggml en prend 4 au plus)")
        with np.errstate(over="ignore", invalid="ignore"):
            if type == "f32":
                v, code = np.ascontiguousarray(a, dtype=np.float32), F32
            elif type == "f16":
                v, code = np.ascontiguousarray(a, dtype=np.float16), F16
            elif type == "i32":
                v, code = np.ascontiguousarray(np.trunc(a) if a.dtype.kind == "f" else a, dtype=np.int32), I32
            elif type == "bf16":
                v, code = _vers_bf16(np.asarray(a, dtype=np.float32)), BF16
            else:
                raise ValueError(f"type {type!r} inconnu (f32, f16, bf16, i32)")
        S = self.m.allouer(max(v.nbytes, 1))
        if v.nbytes:
            ctypes.memmove(S.adresse, v.ctypes.data, v.nbytes)
        return self.m.feuille(code, v.shape, S)

    def zeros(self, forme, type="f32"):
        if type not in ("f32", "f16", "bf16", "i32"):
            raise ValueError(f"zeros : type {type!r} non pris en charge (cache q8_0 : cache_kv)")
        forme = tuple(int(d) for d in forme)
        code = TYPES_F[type]
        S = self.m.allouer(max(self.m.octets(code, _ne(forme)), 1), zero=True)
        return self.m.feuille(code, forme, S)

    def vers_numpy(self, x):
        if isinstance(x, Poids):
            raise TypeError("vers_numpy : un Poids se lit par F.dense")
        n = self._tenseur(x)
        if n.stockage is None:
            self.m.calculer([n], attendre=True)             # refusé pendant le traçage d'une fonction rejouable
        else:
            n.stockage.attendre()
        return self._lire(n)

    def _lire(self, n: Noeud) -> np.ndarray:
        S, nd = n.stockage, len(n.forme)
        etendue = self.m.etendue(n)
        brut = S.lire(n.decalage, etendue)                 # vue en RAM, copie depuis la carte
        if n.type == Q8_0:
            largeur = n.forme[-1]
            ligne = largeur // 32 * 34
            pas = tuple(reversed(n.nb[1:nd])) + (1,)
            lignes = np.ndarray(n.forme[:-1] + (ligne,), np.uint8, buffer=brut, strides=pas)
            return decoder("Q8_0", np.ascontiguousarray(lignes)).reshape(n.forme)
        dt = np.uint16 if n.type == BF16 else _NP.get(n.type)
        if dt is None:
            raise TypeError(f"vers_numpy : type ggml {n.type} non lisible")
        a = np.array(np.ndarray(n.forme, dt, buffer=brut, strides=tuple(reversed(n.nb[:nd]))), copy=True)
        if n.type == BF16:
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a

    def forme(self, x):
        if isinstance(x, Poids):
            return x.forme
        return self._tenseur(x).forme

    def type_de(self, x):
        if isinstance(x, Poids):
            return x.nom_type
        n = self._tenseur(x)
        if n.type not in NOMS_F:
            raise TypeError(f"type ggml {n.type} hors de l'interface F")
        return NOMS_F[n.type]

    def convertir(self, x, type):
        n = self._tenseur(x)
        if type not in ("f32", "f16", "bf16", "i32"):
            raise ValueError(f"type {type!r} inconnu (f32, f16, bf16, i32)")
        dst = TYPES_F[type]
        if n.type == dst:
            return self.copier(x)
        if ((n.type == I32) != (dst == I32) or n.type == Q8_0) and F32 not in (n.type, dst):
            return self.convertir(self.convertir(x, "f32"), type)       # i32 ↔ f16/bf16, q8_0 → f16 : par f32
        if n.type == Q8_0 and n.nb[0] != self.m.blocs[Q8_0][1]:
            raise ValueError("convertir : vue d'un cache q8_0 sans lignes contiguës")

        def op(b, t, dst=dst):
            return b.G.ggml_cast(b.ctx, t, dst)

        return self._nouveau(dst, n.forme, op, [n], copie=True, cout=2)

    def copier(self, x, ou=None):
        """ou : « ram » ou « carte » ; None : là où est x."""
        n = self._tenseur(x)

        def op(b, t):
            return b.G.ggml_cont(b.ctx, t)

        copie = self._nouveau(n.type, n.forme, op, [n], copie=True, cout=2)
        if ou is not None and self.sur_carte:
            copie.noeud.puce = 1 if ou == "carte" else 0
        return copie

    # ================================================================================================ poids

    def poids_octets(self, octets, nom_type, forme, *, nom="", ou=None, _au_chargement=False):
        if ou is not None and ou not in EMPLACEMENTS:
            raise ValueError(f"emplacement {ou!r} inconnu ({', '.join(EMPLACEMENTS)})")
        if nom_type not in DECODEURS or nom_type not in CODES_GGUF:
            raise ValueError(f"format {nom_type} : pas de décodeur dans quants.py")
        forme = tuple(int(d) for d in forme)
        if len(forme) > 4 or _prod(forme) == 0:
            raise ValueError(f"poids {nom or nom_type} : forme {forme} (1 à 4 axes, non vide)")
        brut = octets.reshape(-1).view(np.uint8) if isinstance(octets, np.ndarray) else np.frombuffer(octets,
                                                                                                  np.uint8)
        attendu = octets_attendus(nom_type, forme)
        if brut.size != attendu:
            raise ValueError(f"{nom or nom_type} : {brut.size} octets pour la forme {forme}, {attendu} attendus")
        code = CODES_GGUF[nom_type]
        rearrangeable = False
        if nom_type == "Q8_1":                          # format d'activations de ggml : réécrit sans perte en Q8_0
            b = brut.reshape(-1, 36)
            q8 = np.ascontiguousarray(np.concatenate([b[:, 0:2], b[:, 4:36]], axis=1))
            S = self.m.allouer(q8.nbytes)
            ctypes.memmove(S.adresse, q8.ctypes.data, q8.nbytes)
            code = Q8_0
        elif brut.ctypes.data % 32:                     # ggml veut des tampons alignés sur 32 octets
            S = self.m.allouer(brut.nbytes)
            ctypes.memmove(S.adresse, brut.ctypes.data, brut.nbytes)
        else:                                           # mmap direct : aucune copie
            S = self.m.externe(brut.nbytes, brut.ctypes.data, brut)
            rearrangeable = True                        # copie réarrangée au premier produit (voir _pour_produit)
            self.m.marquer_poids(S)                     # carte : l'ordonnanceur calcule là où est le poids
        ne = _ne(forme)
        n = Noeud(code, forme, ne, self.m.nb_contigu(code, ne))
        n.materialiser(S, 0)
        n.poids = True
        p = PoidsGgml(nom_type, forme, nom, n, rearrangeable=rearrangeable)
        # projection du fichier (gguf.octets) : ses pages pourront être rendues au système une fois réarrangées
        p.projection = isinstance(octets, memoryview) and isinstance(getattr(octets, "obj", None), mmap.mmap)
        if _au_chargement and rearrangeable and self.rearranger_actif and not _table_de_lignes(nom):
            self._pour_produit(p)                       # au chargement plutôt qu'au premier mot (≈ 4 Go/s)
        return p

    def poids(self, gguf, nom, *, dense=False, ou=None):
        """Comme InterfaceCalcul.poids ; un Poids (dense=False) qui n'est pas une table de lignes est réarrangé dès
        le chargement (voir _pour_produit), un poids décodé (dense=True) jamais. Avec une carte : au premier poids
        d'un modèle, répartition des couches (carte.py) ; un poids d'une couche de la carte y est copié (décodé en f32
        s'il est dense), les autres restent en mmap."""
        t = gguf.tenseurs[nom]
        if self.sur_carte and self.repartition is None and any(n.startswith("blk.") for n in gguf.tenseurs):
            self._repartir(gguf)
        if self.repartition is not None and nom in self.repartition.noms:
            r = self._poids_carte(gguf.octets(nom), t.nom_type, tuple(reversed(t.dims)), nom, dense)
            if r is not None:
                return r
        p = self.poids_octets(gguf.octets(nom), t.nom_type, tuple(reversed(t.dims)), nom=nom, ou=ou,
                              _au_chargement=not dense)
        return self.dense(p) if dense else p

    def poids_joints(self, gguf, noms):
        """Plusieurs matrices qui lisent la même entrée, rangées sur la carte les unes sous les autres comme une seule
        (sorties ajoutées) : un produit au lieu de plusieurs, mêmes valeurs ligne par ligne. None si elles ne sont pas
        toutes sur la carte, du même format et de même entrée : l'appelant les charge alors une par une."""
        ts = [gguf.tenseurs.get(nom) for nom in noms]
        if not self.sur_carte or len(ts) < 2 or any(t is None for t in ts):
            return None
        if self.repartition is None and any(n.startswith("blk.") for n in gguf.tenseurs):
            self._repartir(gguf)
        formes = [tuple(reversed(t.dims)) if len(t.dims) == 2 else (1, *t.dims) for t in ts]
        if (self.repartition is None or any(nom not in self.repartition.noms for nom in noms)
                or len({t.nom_type for t in ts}) > 1 or any(len(f) != 2 or f[1] != formes[0][1] for f in formes)):
            return None
        octets = np.concatenate([np.frombuffer(gguf.octets(nom), np.uint8) for nom in noms])
        return self._poids_carte(octets, ts[0].nom_type, (sum(f[0] for f in formes), formes[0][1]), " + ".join(noms),
                                 False)

    # ---------- carte graphique (lot P3)

    def _repartir(self, gguf) -> None:
        """Couches de ce modèle sur la carte (lot P3) : le planificateur (placement.planifier_carte) choisit, d'après
        la mémoire libre réelle de la carte, le budget DXGI sous Windows et les débits du micro-banc (processeur mesuré
        une fois par machine), le nombre de couches, la tête de sortie et la place de la tête MTP ; carte.repartir range
        les tenseurs. Puis l'arène de leurs poids. LUMEN_GGML_PLANIFICATEUR=0 : carte.repartir seul (sans banc ni tête
        MTP sur la carte), comme avant."""
        m = self.m
        libre, totale = m.memoire_carte()

        def octets_carte(t) -> int:
            code = CODES_GGUF.get(t.nom_type)
            if code is None or code >= L.GGML_TYPE_COUNT:
                return int(t.nb_octets)
            ne = tuple(int(d) for d in t.dims) + (1,) * (4 - len(t.dims))
            return m.octets_sur_carte(code, ne)

        exclus = getattr(self, "hors_carte", None)           # lot P4 : tenseurs que l'architecture place elle-même
        self.choix_carte = None
        if os.environ.get("LUMEN_GGML_PLANIFICATEUR", "").strip().lower() in ("0", "non", "faux", "false", "no"):
            r = repartir(gguf.tenseurs, gguf.meta, libre, totale, octets_carte, m.nom_carte, exclus=exclus)
        else:
            from ...placement import ETA, budget_dxgi, memoire_nvml, planifier_carte, processeur_mesure
            from .banc import MicroBancGgml
            try:
                processeur = processeur_mesure(MicroBancGgml(F=self))
            except Exception as e:                           # noqa: BLE001 (le plan se fait alors sans mesure)
                sys.stderr.write(f"[lumen] micro-banc du processeur impossible ({type(e).__name__} : {e})\n")
                processeur = None
            nom = str(gguf.meta.get("general.name") or "")
            dxgi = budget_dxgi(m.nom_carte)
            nvml = memoire_nvml(m.nom_carte)
            self.choix_carte = planifier_carte(gguf.tenseurs, gguf.meta, libre, totale, octets_carte,
                                               nom_carte=m.nom_carte, mtp=self._mtp_voulu, exclus=exclus,
                                               processeur=processeur, dxgi=dxgi, nom_modele=nom)
            r = self.choix_carte.repartition
            lots = getattr(processeur, "lots", None)
            sys.stderr.write(f"[lumen] carte : {libre / 2**30:.2f} Gio libres d'après CUDA"
                             + (f", {nvml[0] / 2**30:.2f} d'après NVML" if nvml else "")
                             + (f", budget DXGI {dxgi[0] / 2**30:.2f} Gio dont {dxgi[1] / 2**30:.2f} pris par ce "
                                f"processus" if dxgi else "")
                             + (f" ; micro-banc du processeur {processeur.bande_passante * ETA / 1e9:.0f} Go/s, petits lots "
                                f"{lots}" if processeur is not None else "") + "\n")
        if r.noms:
            try:                                             # + alignement et bourrage de chaque place (AreneCarte)
                m.arene_carte.reserver(r.octets + len(r.noms) * 1536)
            except MemoryError as e:                         # la carte s'est remplie entre-temps : tout en RAM
                sys.stderr.write(f"[lumen] {e} : calcul sur le processeur seul\n")
                r = repartir(gguf.tenseurs, gguf.meta, libre, totale, octets_carte, m.nom_carte,
                             {**os.environ, "LUMEN_GGML_COUCHES_CARTE": "0", "LUMEN_GGML_SORTIE_CARTE": "0"},
                             exclus=exclus)
                self.choix_carte = None
        self.repartition = r
        choix = self.choix_carte
        sys.stderr.write(f"[lumen] {choix.plan.explication if choix else r.explication()}\n")

    def _poids_carte(self, octets, nom_type: str, forme: tuple, nom: str, dense: bool):
        """Un poids copié dans l'arène de la carte : PoidsGgml (format GGUF tel quel), ou tenseur f32 si dense. None
        si le format ne s'y prête pas (Q8_1) ou si la carte est pleine : le poids reste alors en RAM."""
        if nom_type not in DECODEURS or nom_type not in CODES_GGUF or nom_type == "Q8_1":
            return None
        brut = octets.reshape(-1).view(np.uint8) if isinstance(octets, np.ndarray) else np.frombuffer(octets, np.uint8)
        if brut.size != octets_attendus(nom_type, forme):
            raise ValueError(f"{nom} : {brut.size} octets pour la forme {forme}")
        m, code, ne = self.m, CODES_GGUF[nom_type], _ne(forme)
        if dense:                                           # décodé en f32 (normes, biais…), comme dense()
            if code == F32:
                valeurs = np.ascontiguousarray(brut).view(np.float32)
            else:
                f = L.vers_flottants(self.G, code)
                valeurs = np.empty(_prod(forme), np.float32)
                tampon = np.ascontiguousarray(brut)
                f(tampon.ctypes.data, valeurs.ctypes.data, valeurs.size)
            code, place, donnees = F32, valeurs.nbytes, valeurs
        else:
            place, donnees = m.octets_sur_carte(code, ne), brut
        try:
            tampon, adresse = m.arene_carte.place(place)
        except MemoryError as e:
            sys.stderr.write(f"[lumen] {nom} : {e} ; ce poids reste en RAM\n")
            return None
        S = Stockage(m.reserve_carte, place, externe=m.arene_carte, dans=(tampon, adresse))
        S.ecrire(0, donnees)
        if isinstance(octets, memoryview) and isinstance(getattr(octets, "obj", None), mmap.mmap):
            retirer_pages(brut.ctypes.data, brut.nbytes)    # copié sur la carte : ses pages quittent la RAM du processus
        n = Noeud(code, forme, ne, m.nb_contigu(code, ne))
        n.materialiser(S, 0)
        n.poids = True
        if dense:
            return Tenseur(n)
        return PoidsGgml(nom_type, forme, nom, n)

    def _pour_produit(self, p: PoidsGgml) -> Noeud:
        """Le nœud que mul_mat lit pour un lot de jetons et le poids p : sa copie réarrangée (faite ici au premier
        produit, Moteur.rearranger), sinon ses octets tels quels. Deux façons de garder l'arrondi de l'ancien chemin
        pour les lots de moins de LIGNES_GEMM lignes (jetons de génération), que lin applique :
          hybride   (mode rapide, si la copie ET les pages du fichier tiennent dans la mémoire : 2 × le poids) : ces
                    petits lots lisent les octets tels quels (l'ancien chemin lui-même), les lots du prompt la copie ;
                    la génération va aussi vite qu'avant, le prompt ≈ 2 fois plus vite ;
          complété  (sinon, et toujours en econome : 1 × le poids, les pages du fichier rendues au système) : tous les
                    lots lisent la copie, complétés jusqu'à LIGNES_GEMM lignes ; la génération y perd (≈ 25 à 35 %,
                    le noyau gemm calcule 4 lignes pour une)."""
        if p.produit is None:
            r = None
            if self.rearranger_actif and len(p.forme) == 2 and self.m.sonde_rearrangement(p.noeud.type, p.noeud.ne):
                identique = self._arrondi_identique(p.noeud.type)
                if identique is None:                   # pas vérifiable pendant un traçage : on réessaiera
                    return p.noeud
                if identique:
                    octets = self.m.octets(p.noeud.type, p.noeud.ne)
                    hybride = self.memoire == "rapide" and self.m.place_hybride(octets)
                    r = self.m.rearranger(p.noeud)
                    p.hybride = r is not None and hybride
                    if hybride and r is None:
                        self.m.octets_hybrides -= octets
            p.produit = r if r is not None else False
            if r is not None and not p.hybride and getattr(p, "projection", False):
                rendre_pages(p.noeud.stockage.adresse + p.noeud.decalage, self.m.octets(p.noeud.type, p.noeud.ne))
        return p.produit if p.produit is not False else p.noeud

    def _arrondi_identique(self, code: int) -> bool | None:
        """
        Le produit réarrangé de ce format arrondit-il EXACTEMENT comme l'ancien chemin (mul_mat sur les octets tels
        quels), sur CE processeur ? Vérifié une fois par format, au premier poids : une petite matrice (16 × 512,
        quantifiée par from_float_ref de ggml), lin pour 1, 2, 3 et 5 lignes (lots complétés jusqu'à LIGNES_GEMM),
        comparé bit à bit. Sinon le format reste en mmap : la justesse passe avant la vitesse.
        Mesuré sur Apple M5 : Q4_K et Q6_K identiques ; Q4_0 et Q8_0 non (l'ancien chemin y calcule les lignes par
        paires avec i8mm, la dernière d'un lot impair seule, et la copie réarrangée ne reproduit que les paires),
        IQ4_NL et Q5_K non plus. Sur x86 (Ryzen 7 9800X3D, AVX2 et AVX-512, MSVC comme clang) : AUCUN (Q4_0, Q4_K,
        IQ4_NL, Q2_K, MXFP4 : ≈ 2e-7 d'écart relatif, gemv comme gemm), donc rien n'est réarrangé ; en génération la
        copie n'irait d'ailleurs pas plus vite (Q4_K, un jeton : 59 Go/s des deux côtés, le plafond de la mémoire).
        None pendant le traçage d'une fonction rejouable (aucun calcul permis) : à refaire.
        """
        if code in self._arrondis:
            return self._arrondis[code]
        if self.m.trace_courante:
            return None
        ok = False
        try:
            t = L.traits(self.G, code)
            nom_type = next((n for n, c in CODES_GGUF.items() if c == code), None)
            if t.from_float_ref and nom_type in DECODEURS:
                lignes, entrees = 16, 512
                r = np.random.default_rng(20261128)
                w = (r.standard_normal((lignes, entrees)) * 0.05).astype(np.float32)
                n = self.m.octets(code, (entrees, lignes, 1, 1))
                tableau = np.empty(n + 64, np.uint8)
                debut = (-tableau.ctypes.data) % 64
                brut = tableau[debut:debut + n]
                L.RAPPELS["ggml_from_float_t"](t.from_float_ref)(w.ctypes.data, brut.ctypes.data, w.size)
                ref = self.poids_octets(brut, nom_type, (lignes, entrees))
                ref.produit = False
                copie = self.m.rearranger(ref.noeud)
                if copie is not None:
                    self.m.octets_rearranges -= n                      # copie d'essai : hors du compte
                    essai = PoidsGgml(nom_type, (lignes, entrees), "", ref.noeud)
                    essai.produit = copie
                    ok = True
                    for T in (1, 2, 3, 5):
                        x = (r.standard_normal((T, entrees)) * np.exp(r.standard_normal(entrees))).astype(np.float32)
                        a = self.vers_numpy(self.lin(self.entree(x), essai))
                        b = self.vers_numpy(self.lin(self.entree(x), ref))
                        if not np.array_equal(a, b):
                            ok = False
                            break
        except Exception:                                   # noqa: BLE001 (doute : pas de réarrangement)
            ok = False
        self._arrondis[code] = ok
        return ok

    def dense(self, p):
        if isinstance(p, PoidsGgml):
            n = p.noeud
            n.stockage.attendre()
            brut = n.stockage.lire(n.decalage, self.m.octets(n.type, n.ne))     # vue en RAM, copie de la carte
            if n.type == F32:
                v = brut.view(np.float32).copy()
            else:
                f = L.vers_flottants(self.G, n.type)
                v = np.empty(_prod(p.forme), np.float32)
                f(brut.ctypes.data, v.ctypes.data, v.size)
            return self.entree(v.reshape(p.forme), "f32")
        n = self._tenseur(p)
        return self.convertir(p, "f32") if n.type != F32 else self.copier(p)

    # ================================================================================================ produits

    def _poids_ou_tenseur(self, w, lignes: int = LIGNES_GEMM) -> tuple[Noeud, tuple]:
        """Opérande « poids » de lin et lin_id (mul_mat, mul_mat_id) : la copie réarrangée d'un Poids s'il en a une,
        sauf pour un petit lot (moins de LIGNES_GEMM lignes) d'un poids hybride : ses octets tels quels."""
        if isinstance(w, PoidsGgml):
            self.m.puce_courante = w.noeud.puce             # carte : la couche en cours (caches KV, voir cache_kv)
            n = self._pour_produit(w)
            if lignes < LIGNES_GEMM and getattr(w, "hybride", False):
                return w.noeud, w.forme
            return n, w.forme
        n = self._flottant(w)
        if not self.m.est_contigu(n):
            n = self._n(self.contigu(w))
        return n, n.forme

    def lin(self, x, w, biais=None):
        X = self._flottant(x)
        W, fw = self._poids_ou_tenseur(w, _prod(X.forme[:-1]))
        if len(fw) != 2 or not X.forme or X.forme[-1] != fw[1]:
            raise ValueError(f"lin : x {X.forme} et W {fw} (sorties, entrées) incompatibles")
        sorties, entrees = fw
        lignes = _prod(X.forme[:-1])
        forme = X.forme[:-1] + (sorties,)
        srcs = [X, W]
        if biais is not None:
            B = self._flottant(biais)
            if B.forme != (sorties,):
                raise ValueError(f"lin : biais {B.forme}, attendu ({sorties},)")
            srcs.append(B)
        ne = _ne(forme)
        # Poids réarrangé : lot complété de lignes nulles jusqu'à un multiple de LIGNES_GEMM, pour que TOUTES ses
        # lignes passent par le noyau gemm de repack.cpp, qui arrondit exactement comme l'ancien chemin (mul_mat sur
        # les octets tels quels) ; son noyau gemv (les lignes restantes, et tout jeton de génération) arrondit
        # autrement (≈ 1e-7 en relatif, que la quantification 8 bits des activations amplifie jusqu'à changer un mot
        # sur une quasi-égalité). Les lignes ajoutées ne changent rien aux autres : chaque ligne est calculée seule.
        complement = (-lignes) % LIGNES_GEMM if W.stockage is not None and W.stockage.extra else 0

        def op(b, tx, tw, tb=None):
            G = b.G
            x2 = G.ggml_reshape_2d(b.ctx, _cf(b, tx), entrees, lignes)
            if complement:
                cle = ("zeros", entrees, complement)
                if cle not in b.memo:
                    b.memo[cle] = b.constante(np.zeros((complement, entrees), np.float32))
                x2 = G.ggml_concat(b.ctx, x2, b.memo[cle], 1)
            y = G.ggml_mul_mat(b.ctx, _cont(b, tw), x2)        # Poids : inchangé ; tenseur transposé : copié
            if complement:
                y = G.ggml_view_2d(b.ctx, y, sorties, lignes, L.tenseur(y).nb[1], 0)    # les `lignes` premières
            if tb is not None:
                y = G.ggml_add(b.ctx, y, _cf(b, tb))
            return _remettre(b, y, ne)

        return self._nouveau(F32, forme, op, srcs, cout=12 if complement else 8)

    def lin_id(self, x, w, ids):
        X, I = self._flottant(x), self._entiers(ids, "lin_id")
        W, fw = self._poids_ou_tenseur(w)
        if len(X.forme) != 3 or len(I.forme) != 2 or len(fw) != 3 or X.forme[0] != I.forme[0]:
            raise ValueError(f"lin_id : x {X.forme}, w {fw}, ids {I.forme} incompatibles")
        T, n, entrees = X.forme
        k = I.forme[1]
        E, sorties, entrees_w = fw
        if n not in (1, k) or entrees != entrees_w:
            raise ValueError(f"lin_id : x {X.forme} pour w {fw} et {k} choix par ligne")
        h = self._hote(I)
        if h is not None and h.size and (h.min() < 0 or h.max() >= E):
            raise ValueError(f"lin_id : identifiant hors de [0, {E})")

        pas_libre = getattr(w, "pas_libre", False)          # fiches : ggml-cuda suit le pas nb2, rien à recopier

        def op(b, tx, tw, ti):
            return b.G.ggml_mul_mat_id(b.ctx, tw if pas_libre else _cont(b, tw), _cf(b, tx), _cont(b, ti))

        return self._nouveau(F32, (T, k, sorties), op, [X, W, I], cout=6)

    def matmul(self, a, b, transposer_b=False):
        A, B = self._flottant(a), self._flottant(b)
        fa, fb = A.forme, B.forme
        if len(fa) < 2 or len(fb) < 2:
            raise ValueError(f"matmul : {fa} et {fb} incompatibles")
        m_, k_ = fa[-2], fa[-1]
        n_, kb = (fb[-2], fb[-1]) if transposer_b else (fb[-1], fb[-2])
        if k_ != kb:
            raise ValueError(f"matmul : {fa} et {fb} incompatibles")
        la, lb = fa[:-2], fb[:-2]
        nl = max(len(la), len(lb))
        if nl > 2:
            raise ValueError("matmul : au plus 2 axes de lot (4 axes en tout)")
        la, lb = (1,) * (nl - len(la)) + la, (1,) * (nl - len(lb)) + lb
        lot = []
        for x, y in zip(la, lb):
            if x != y and 1 not in (x, y):
                raise ValueError(f"matmul : axes de lot {fa[:-2]} et {fb[:-2]} incompatibles")
            lot.append(max(x, y))
        lot = tuple(lot)
        forme = lot + (m_, n_)
        ne_a = (k_, m_) + tuple(reversed(lot)) + (1,) * (2 - nl)          # a répété sur les lots où il vaut 1
        rep_a = tuple(reversed(la)) != tuple(reversed(lot))
        ne_sortie = _ne(forme)

        def op(bb, ta, tb):
            G, ctx = bb.G, bb.ctx
            ta = _cf(bb, ta)
            if rep_a:
                ta = G.ggml_repeat_4d(ctx, ta, *ne_a)
            tb = _f32(bb, tb)
            if not transposer_b:
                tb = G.ggml_transpose(ctx, tb)
            tb = _cont(bb, tb)
            return _remettre(bb, G.ggml_mul_mat(ctx, tb, ta), ne_sortie)

        return self._nouveau(F32, forme, op, [A, B], cout=8)

    # ================================================================================================ élément par élément

    def _deux(self, a, b):
        A = self._tenseur(a)
        if isinstance(b, (int, float)) and not isinstance(b, bool):
            return A, float(b)
        B = self._tenseur(b)
        try:
            forme = np.broadcast_shapes(A.forme, B.forme)
        except ValueError:
            raise ValueError(f"formes {A.forme} et {B.forme} incompatibles") from None
        if forme != A.forme:
            raise ValueError(f"b {B.forme} ne se diffuse pas vers a {A.forme} sans l'agrandir (règle de ggml)")
        return A, B

    def _binaire(self, a, b, nom: str):
        A, B = self._deux(a, b)
        if isinstance(B, float):
            s = B

            def op(bb, ta):
                G, ctx, t = bb.G, bb.ctx, _cf(bb, ta)
                if nom == "add":
                    return G.ggml_scale_bias(ctx, t, 1.0, s)
                if nom == "sub":
                    return G.ggml_scale_bias(ctx, t, 1.0, -s)
                if nom == "mul":
                    return G.ggml_scale(ctx, t, s)
                return G.ggml_div(ctx, t, bb.constante(np.array([s], np.float32)))

            return self._nouveau(F32, A.forme, op, [A], cout=4)
        fn = {"add": "ggml_add", "sub": "ggml_sub", "mul": "ggml_mul", "div": "ggml_div"}[nom]

        def op(bb, ta, tb):
            return getattr(bb.G, fn)(bb.ctx, _cf(bb, ta), _cf(bb, tb))

        return self._nouveau(F32, A.forme, op, [A, B], cout=6)

    def add(self, a, b):
        return self._binaire(a, b, "add")

    def sub(self, a, b):
        return self._binaire(a, b, "sub")

    def mul(self, a, b):
        return self._binaire(a, b, "mul")

    def div(self, a, b):
        return self._binaire(a, b, "div")

    def scale(self, x, s):
        X = self._tenseur(x)
        s = float(s)

        def op(b, t):
            return b.G.ggml_scale(b.ctx, _cf(b, t), s)

        return self._nouveau(F32, X.forme, op, [X], cout=3)

    def _unaire(self, x, fn: str):
        X = self._tenseur(x)

        def op(b, t):
            return getattr(b.G, fn)(b.ctx, _cf(b, t))

        return self._nouveau(F32, X.forme, op, [X], cout=3)

    def sqrt(self, x):
        return self._unaire(x, "ggml_sqrt")

    def exp(self, x):
        return self._unaire(x, "ggml_exp")

    def tanh(self, x):
        return self._unaire(x, "ggml_tanh")

    def sigmoid(self, x):
        return self._unaire(x, "ggml_sigmoid")

    def softplus(self, x):
        return self._unaire(x, "ggml_softplus")

    def silu(self, x):
        return self._unaire(x, "ggml_silu")

    def relu(self, x):
        return self._unaire(x, "ggml_relu")

    @staticmethod
    def _gelu_tanh(b, t: int) -> int:
        """x·σ(2c(x + 0,044715·x³)) = 0,5·x·(1 + tanh(c(x + 0,044715·x³))), c = √(2/π), en f32 exact (ggml_gelu
        passe par une table f16 au processeur)."""
        G, ctx = b.G, b.ctx
        u = G.ggml_scale_bias(ctx, G.ggml_sqr(ctx, t), 0.044715, 1.0)
        u = G.ggml_scale(ctx, G.ggml_mul(ctx, t, u), 2.0 * _RACINE_2_PI)
        return G.ggml_mul(ctx, t, G.ggml_sigmoid(ctx, u))

    def gelu(self, x, approx="tanh"):
        if approx not in ("tanh", "erf"):
            raise ValueError(f"gelu : approx {approx!r} inconnue (tanh, erf)")
        if approx == "erf":
            return self._unaire(x, "ggml_gelu_erf")
        X = self._tenseur(x)

        def op(b, t):
            return self._gelu_tanh(b, _cf(b, t))

        return self._nouveau(F32, X.forme, op, [X], cout=10)

    def swiglu(self, porte, haut):
        P, H = self._tenseur(porte), self._tenseur(haut)
        if P.forme != H.forme:
            raise ValueError(f"swiglu : formes {P.forme} et {H.forme} différentes")

        def op(b, tp, th):
            return b.G.ggml_swiglu_split(b.ctx, _cf(b, tp), _cf(b, th))

        return self._nouveau(F32, P.forme, op, [P, H], cout=6)

    def geglu(self, porte, haut, approx="tanh"):
        P, H = self._tenseur(porte), self._tenseur(haut)
        if P.forme != H.forme:
            raise ValueError(f"geglu : formes {P.forme} et {H.forme} différentes")
        if approx not in ("tanh", "erf"):
            raise ValueError(f"geglu : approx {approx!r} inconnue (tanh, erf)")

        def op(b, tp, th):
            tp, th = _cf(b, tp), _cf(b, th)
            if approx == "erf":
                return b.G.ggml_geglu_erf_split(b.ctx, tp, th)
            return b.G.ggml_mul(b.ctx, self._gelu_tanh(b, tp), th)

        return self._nouveau(F32, P.forme, op, [P, H], cout=12)

    # ================================================================================================ réductions

    def _dernier_axe(self, X: Noeud, axe: int):
        """(forme du résultat sans l'axe, permutation qui met l'axe en dernier ou None, n, lignes)."""
        nd = len(X.forme)
        if nd == 0:
            raise ValueError("réduction d'un scalaire")
        axe = self._axe(axe, nd)
        reste = X.forme[:axe] + X.forme[axe + 1:]
        perm = None if axe == nd - 1 else [i for i in range(nd) if i != axe] + [axe]
        return reste, perm, X.forme[axe], _prod(reste)

    def _reduction(self, x, axe, fn):
        X = self._tenseur(x)
        reste, perm, n, R = self._dernier_axe(X, axe)
        nd = len(X.forme)
        ne_r = _ne(reste)

        def op(b, t):
            G = b.G
            t = _f32(b, t)
            if perm is not None:
                t = G.ggml_permute(b.ctx, t, *_perm(perm, nd))
            t = _cont(b, t)
            if fn == "max":
                return _remettre(b, self._max_lignes(b, G.ggml_reshape_2d(b.ctx, t, n, R), n, R, valeur=True), ne_r)
            return _remettre(b, getattr(G, fn)(b.ctx, t), ne_r)

        return self._nouveau(F32, reste, op, [X], cout=24)

    def sum(self, x, axe=-1):
        return self._reduction(x, axe, "ggml_sum_rows")

    def mean(self, x, axe=-1):
        return self._reduction(x, axe, "ggml_mean")

    def max(self, x, axe=-1):
        return self._reduction(x, axe, "max")

    @staticmethod
    def _max_lignes(b, t2: int, n: int, R: int, valeur: bool) -> int:
        """Sur t2 [n, R] (f32 contigu) : la valeur max de chaque ligne (valeur=True, [1, 1, R]) ou l'indice du PREMIER
        maximum (i32 [R]). ggml_argmax rend le dernier : on le cherche dans la ligne retournée."""
        G, ctx = b.G, b.ctx
        inv = G.ggml_scale_bias(ctx, G.ggml_arange(ctx, 0.0, float(n), 1.0), -1.0, float(n - 1))   # n − 1 … 0
        # (ggml_arange veut start < stop : pas de pas négatif)
        inv = G.ggml_repeat_4d(ctx, G.ggml_reshape_2d(ctx, inv, n, 1), n, R, 1, 1)
        inv = G.ggml_cast(ctx, inv, I32)
        ret = G.ggml_get_rows(ctx, G.ggml_reshape_3d(ctx, t2, 1, n, R), inv)    # [1, n, R]
        ret = G.ggml_reshape_2d(ctx, ret, n, R)
        j = G.ggml_argmax(ctx, ret)                                            # dernier maximum de la ligne retournée
        if valeur:
            return G.ggml_get_rows(ctx, G.ggml_reshape_3d(ctx, ret, 1, n, R), G.ggml_reshape_2d(ctx, j, 1, R))
        jf = G.ggml_scale_bias(ctx, G.ggml_cast(ctx, j, F32), -1.0, float(n - 1))
        return G.ggml_cast(ctx, jf, I32)

    def softmax(self, x, axe=-1):
        X = self._tenseur(x)
        nd = len(X.forme)
        axe = self._axe(axe, nd)
        perm = None if axe == nd - 1 else [i for i in range(nd) if i != axe] + [axe]
        inverse = None if perm is None else list(np.argsort(perm))

        def op(b, t):
            G = b.G
            t = _f32(b, t)
            if perm is not None:
                t = G.ggml_permute(b.ctx, t, *_perm(perm, nd))
            y = G.ggml_soft_max(b.ctx, _cont(b, t))
            if inverse is not None:
                y = G.ggml_cont(b.ctx, G.ggml_permute(b.ctx, y, *_perm(inverse, nd)))
            return y

        return self._nouveau(F32, X.forme, op, [X], cout=8)

    # ================================================================================================ normes

    def _gain(self, X: Noeud, poids, nom: str) -> Noeud | None:
        """Gain ou biais d'une norme : se diffuse vers x sans l'agrandir (règle de ggml)."""
        if poids is None:
            return None
        W = self._tenseur(poids)
        try:
            forme = np.broadcast_shapes(X.forme, W.forme)
        except ValueError:
            raise ValueError(f"{nom} : formes {X.forme} et {W.forme} incompatibles") from None
        if forme != X.forme:
            raise ValueError(f"{nom} : gain {W.forme} ne se diffuse pas vers x {X.forme} sans l'agrandir")
        return W

    def rms_norm(self, x, poids=None, *, eps=1e-6, plus_un=False):
        X = self._flottant(x)
        W = self._gain(X, poids, "rms_norm")
        eps = float(eps)

        def op(b, t, tw=None):
            G = b.G
            y = G.ggml_rms_norm(b.ctx, _cf(b, t), eps)
            if tw is not None:
                tw = _cf(b, tw)
                if plus_un:
                    tw = G.ggml_scale_bias(b.ctx, tw, 1.0, 1.0)
                y = G.ggml_mul(b.ctx, y, tw)
            return y

        return self._nouveau(F32, X.forme, op, [X] + ([W] if W is not None else []), cout=6)

    def layer_norm(self, x, poids=None, biais=None, *, eps=1e-5):
        X = self._flottant(x)
        W = self._gain(X, poids, "layer_norm")
        B = self._gain(X, biais, "layer_norm")
        eps = float(eps)
        srcs = [X] + ([W] if W is not None else []) + ([B] if B is not None else [])

        def op(b, t, *autres):
            G = b.G
            autres = list(autres)
            y = G.ggml_norm(b.ctx, _cf(b, t), eps)
            if W is not None:
                y = G.ggml_mul(b.ctx, y, _cf(b, autres.pop(0)))
            if B is not None:
                y = G.ggml_add(b.ctx, y, _cf(b, autres.pop(0)))
            return y

        return self._nouveau(F32, X.forme, op, srcs, cout=8)

    def l2_norm(self, x, *, eps=1e-6, eps_dans_racine=True):
        X = self._flottant(x)
        eps = float(eps)

        def op(b, t):
            G, ctx = b.G, b.ctx
            t = _cf(b, t)
            if not eps_dans_racine:
                return G.ggml_l2_norm(ctx, t, eps)
            # x / √(Σx² + ε) = (x / √(moyenne(x²) + ε/n)) / √n : deux opérations au lieu de cinq, que ggml-cuda
            # calcule en un seul noyau (rms_norm puis scale)
            return G.ggml_scale(ctx, G.ggml_rms_norm(ctx, t, eps / n), n ** -0.5)

        n = X.forme[-1]
        return self._nouveau(F32, X.forme, op, [X], cout=8)

    # ================================================================================================ forme

    def reshape(self, x, forme):
        X = self._tenseur(x)
        forme = [int(d) for d in forme]
        if forme.count(-1) > 1:
            raise ValueError("reshape : un seul −1")
        total = _prod(X.forme)
        if -1 in forme:
            connu = _prod(d for d in forme if d != -1)
            if connu == 0 or total % connu:
                raise ValueError(f"reshape : {X.forme} → {tuple(forme)} impossible")
            forme[forme.index(-1)] = total // connu
        forme = tuple(forme)
        if _prod(forme) != total:
            raise ValueError(f"reshape : {X.forme} → {forme} (nombre d'éléments différent)")
        if not self.m.est_contigu(X):
            raise ValueError("reshape : tenseur non contigu (passer par contigu d'abord, comme pour ggml_reshape)")
        blck = self.m.blocs[X.type][0]
        if blck > 1 and (not forme or forme[-1] % blck):
            # cache q8_0 découpé en têtes plus petites qu'un bloc de 32 (modèles jouets : D = 16) : ggml ne sait pas
            # en faire une vue ; on rend ses valeurs déquantifiées (f32, exactes), en lecture seule en pratique
            if X.type != Q8_0 or X.forme[-1] % blck:
                raise ValueError(f"reshape : la dernière dimension d'un tenseur {NOMS_F.get(X.type)} doit rester "
                                 f"un multiple de {blck}")
            return self.reshape(self.convertir(x, "f32"), forme)
        if len(forme) > 4:
            raise ValueError("reshape : 4 axes au plus")
        return self.m.vue(X, forme, self.m.nb_contigu(X.type, _ne(forme)), 0)

    def permute(self, x, axes):
        X = self._tenseur(x)
        nd = len(X.forme)
        axes = tuple(int(a) for a in axes)
        if len(axes) != nd or sorted(a % nd for a in axes) != list(range(nd)):
            raise ValueError(f"permute : {axes} n'est pas une permutation des {nd} axes")
        axes = tuple(a % nd for a in axes)
        if self.m.blocs[X.type][0] > 1 and axes[-1] != nd - 1:
            raise ValueError("permute : le dernier axe d'un tenseur quantifié reste le dernier")
        forme = tuple(X.forme[a] for a in axes)
        nb = list(X.nb)
        for i, src in enumerate(axes):
            nb[nd - 1 - i] = X.nb[nd - 1 - src]
        return self.m.vue(X, forme, tuple(nb), 0)

    def vue(self, x, axe, debut, fin):
        X = self._tenseur(x)
        nd = len(X.forme)
        axe = self._axe(axe, nd)
        debut, fin = int(debut), int(fin)
        if not 0 <= debut <= fin <= X.forme[axe]:
            raise ValueError(f"vue : [{debut}, {fin}) hors de l'axe {axe} de taille {X.forme[axe]}")
        j = nd - 1 - axe
        blck = self.m.blocs[X.type][0]
        if j == 0 and blck > 1:
            if debut % blck or fin % blck:
                raise ValueError(f"vue : tranche du dernier axe d'un tenseur quantifié hors des blocs de {blck}")
            decalage = debut // blck * X.nb[0]
        else:
            decalage = debut * X.nb[j]
        forme = X.forme[:axe] + (fin - debut,) + X.forme[axe + 1:]
        return self.m.vue(X, forme, X.nb, decalage)

    def concat(self, tenseurs, axe=0):
        noeuds = [self._tenseur(t) for t in tenseurs]
        if not noeuds:
            raise ValueError("concat : aucun tenseur")
        types = {n.type for n in noeuds}
        if len(types) != 1 or Q8_0 in types:
            raise ValueError(f"concat : types {sorted(NOMS_F.get(t, t) for t in types)} (un seul type, hors q8_0)")
        nd = len(noeuds[0].forme)
        axe = self._axe(axe, nd)
        for n in noeuds:
            if len(n.forme) != nd or n.forme[:axe] + n.forme[axe + 1:] != noeuds[0].forme[:axe] + noeuds[0].forme[axe + 1:]:
                raise ValueError(f"concat : formes {[m.forme for m in noeuds]} incompatibles le long de l'axe {axe}")
        forme = noeuds[0].forme[:axe] + (sum(n.forme[axe] for n in noeuds),) + noeuds[0].forme[axe + 1:]
        dim = nd - 1 - axe
        if len(noeuds) == 1:
            return self.copier(tenseurs[0])

        def op(b, *ts):
            G = b.G
            r = _cont(b, ts[0])
            for t in ts[1:]:
                r = G.ggml_concat(b.ctx, r, _cont(b, t), dim)
            return r

        return self._nouveau(noeuds[0].type, forme, op, noeuds, cout=3 * len(noeuds))

    def repeat(self, x, n, axe, *, entrelace=False):
        X = self._tenseur(x)
        if X.type == Q8_0:
            raise ValueError("repeat : pas pour un cache q8_0")
        nd = len(X.forme)
        axe = self._axe(axe, nd)
        n = int(n)
        if n < 1:
            raise ValueError("repeat : n ≥ 1")
        P, s, R = _prod(X.forme[:axe]), X.forme[axe], _prod(X.forme[axe + 1:])
        forme = X.forme[:axe] + (s * n,) + X.forme[axe + 1:]
        ne_f = _ne(forme)

        def op(b, t):
            G, ctx = b.G, b.ctx
            t = _cont(b, t)
            if entrelace:          # (P, s, 1, R) → (P, s, n, R)
                t = G.ggml_reshape_4d(ctx, t, R, 1, s, P)
                t = G.ggml_repeat_4d(ctx, t, R, n, s, P)
            else:                  # (P, 1, s·R) → (P, n, s·R)
                t = G.ggml_reshape_3d(ctx, t, s * R, 1, P)
                t = G.ggml_repeat_4d(ctx, t, s * R, n, P, 1)
            return G.ggml_reshape_4d(ctx, t, *ne_f)

        return self._nouveau(X.type, forme, op, [X], cout=6)

    def contigu(self, x):
        X = self._tenseur(x)

        def op(b, t):
            return b.G.ggml_cont(b.ctx, t)

        return self._nouveau(X.type, X.forme, op, [X], copie=True, cout=2)

    # ================================================================================================ indexation

    def _ids_plats(self, ids, nom: str) -> tuple[Noeud, int]:
        I = self._entiers(ids, nom)
        n = _prod(I.forme)
        if len(I.forme) != 1:
            I = self._n(self.reshape(ids if self.m.est_contigu(I) else self.contigu(ids), (n,)))
        return I, n

    def get_rows(self, table, ids):
        I, n = self._ids_plats(ids, "get_rows")
        h = self._hote(I)
        if isinstance(table, Poids):
            T = self._n(table)
            if len(table.forme) != 2:
                raise ValueError(f"get_rows : table {table.forme}, 2 dimensions attendues")
            if h is not None and h.size and (h.min() < 0 or h.max() >= table.forme[0]):
                raise ValueError(f"get_rows : identifiant hors de [0, {table.forme[0]})")
            largeur = table.forme[1]

            def op(b, tt, ti):
                return b.G.ggml_get_rows(b.ctx, tt, ti)

            return self._nouveau(F32, (n, largeur), op, [T, I], cout=2)
        T = self._tenseur(table)
        if len(T.forme) < 2 or (h is not None and h.size and (h.min() < 0 or h.max() >= T.forme[-2])):
            raise ValueError(f"get_rows : table {T.forme} ou identifiants hors limites")
        lots = T.forme[:-2]
        forme = lots + (n, T.forme[-1])
        ne_t = T.ne
        type_sortie = I32 if T.type == I32 else F32

        def op(b, tt, ti):
            G, ctx = b.G, b.ctx
            if T.type == Q8_0 and not G.ggml_is_contiguous(tt):
                pass                                          # vue de lignes d'un cache : lignes contiguës
            elif not G.ggml_is_contiguous(tt):
                tt = G.ggml_cont(ctx, tt)
            if ne_t[2] * ne_t[3] > 1:
                ti = G.ggml_repeat_4d(ctx, G.ggml_reshape_3d(ctx, ti, n, 1, 1), n, ne_t[2], ne_t[3], 1)
            return G.ggml_get_rows(ctx, tt, ti)

        return self._nouveau(type_sortie, forme, op, [T, I], cout=6)

    def set_rows(self, dest, ids, valeurs):
        D = self._tenseur(dest)
        I, n = self._ids_plats(ids, "set_rows")
        V = self._flottant(valeurs)
        if D.type not in (F32, F16, BF16, Q8_0) or len(D.forme) < 2:
            raise ValueError(f"set_rows : destination {D.forme} de type {NOMS_F.get(D.type)}")
        attendu = D.forme[:-2] + (n, D.forme[-1])
        if V.forme != attendu:
            raise ValueError(f"set_rows : valeurs {V.forme}, attendu {attendu}")
        h = self._hote(I)
        if h is not None and h.size and (h.min() < 0 or h.max() >= D.forme[-2] or np.unique(h).size != h.size):
            raise ValueError("set_rows : identifiants hors limites ou répétés")
        S = D.stockage
        if S is not None and S.cache:
            # Carte : un cache KV en RAM qu'une couche de la carte remplit passe sur la carte à sa première écriture
            # (la plupart des architectures créent les caches de toutes les couches d'un coup, avant de lire les
            # poids : cache_kv ne sait pas alors à quelle couche ils iront). Une fois, contenu compris.
            if (self.sur_carte and not S.puce and V.puce and S.cache == 1
                    and not (D.type == Q8_0 and D.forme[-1] % 512)):
                self.m.synchroniser()
                S.vers_carte(self.m.reserve_carte)
            S.cache = 2

        def op(b, td, ti, tv):
            return b.G.ggml_set_rows(b.ctx, td, _cf(b, tv), _cont(b, ti))

        return self._nouveau(D.type, D.forme, op, [D, I, V], nb=D.nb, effet=True, cout=4)

    def top_k(self, x, k):
        X = self._tenseur(x)
        if not X.forme:
            raise ValueError("top_k : tenseur vide")
        n = X.forme[-1]
        k = int(k)
        if not 0 < k <= n:
            raise ValueError(f"top_k : k = {k} pour {n} valeurs")
        R = _prod(X.forme[:-1])
        forme = X.forme[:-1] + (k,)
        ne_f = _ne(forme)

        def op(b, t):
            G, ctx = b.G, b.ctx
            t2 = G.ggml_reshape_2d(ctx, _cf(b, t), n, R)
            p = G.ggml_argsort(ctx, t2, L.GGML_SORT_ORDER_DESC)               # i32 [n, R], égalités en désordre
            if 1 < n <= TOPK_EXACT_MAX:
                s = G.ggml_get_rows(ctx, G.ggml_reshape_3d(ctx, t2, 1, n, R), p)  # valeurs triées [1, n, R]
                s = G.ggml_reshape_2d(ctx, s, n, R)
                nb1 = 4 * n
                avant = G.ggml_view_2d(ctx, s, n - 1, R, nb1, 0)
                apres = G.ggml_view_2d(ctx, s, n - 1, R, nb1, 4)
                nouveau = G.ggml_step(ctx, G.ggml_sub(ctx, avant, apres))     # 1 au début d'une série d'égaux
                un = G.ggml_repeat_4d(ctx, G.ggml_arange(ctx, 1.0, 2.0, 1.0), 1, R, 1, 1)
                serie = G.ggml_cumsum(ctx, G.ggml_concat(ctx, un, nouveau, 0))     # numéro de série, exact
                cle = G.ggml_add(ctx, G.ggml_scale(ctx, serie, float(n)), G.ggml_cast(ctx, p, F32))
                q = G.ggml_argsort(ctx, cle, L.GGML_SORT_ORDER_ASC)           # clés distinctes : ordre exact
                p = G.ggml_reshape_2d(ctx, G.ggml_get_rows(ctx, G.ggml_reshape_3d(ctx, p, 1, n, R), q), n, R)
            p = G.ggml_view_2d(ctx, p, k, R, 4 * n, 0)
            return G.ggml_reshape_4d(ctx, G.ggml_cont(ctx, p), *ne_f)

        return self._nouveau(I32, forme, op, [X], cout=32)

    def argmax(self, x):
        X = self._tenseur(x)
        if not X.forme:
            raise ValueError("argmax : tenseur vide")
        n, R = X.forme[-1], _prod(X.forme[:-1])
        forme = X.forme[:-1]
        ne_f = _ne(forme)

        def op(b, t):
            t2 = b.G.ggml_reshape_2d(b.ctx, _cf(b, t), n, R)
            return _remettre(b, self._max_lignes(b, t2, n, R, valeur=False), ne_f)

        return self._nouveau(I32, forme, op, [X], cout=24)

    def gather(self, x, ids):
        X, I = self._tenseur(x), self._entiers(ids, "gather")
        if not X.forme or I.forme[:-1] != X.forme[:-1]:
            raise ValueError(f"gather : x {X.forme} et ids {I.forme} incompatibles")
        h = self._hote(I)
        n = X.forme[-1]
        if h is not None and h.size and (h.min() < 0 or h.max() >= n):
            raise ValueError(f"gather : identifiant hors de [0, {n})")
        k, R = I.forme[-1], _prod(X.forme[:-1])
        forme = I.forme
        ne_f = _ne(forme)

        def op(b, t, ti):
            G, ctx = b.G, b.ctx
            x3 = G.ggml_reshape_3d(ctx, _cf(b, t), 1, n, R)
            i2 = G.ggml_reshape_2d(ctx, _cont(b, ti), k, R)
            return G.ggml_reshape_4d(ctx, G.ggml_get_rows(ctx, x3, i2), *ne_f)

        return self._nouveau(F32, forme, op, [X, I], cout=6)

    # ================================================================================================ positions

    def rope(self, x, pos, *, dims, mode="normal", base=10000.0, echelle=1.0, sections=None, facteurs=None):
        if mode not in MODES_ROPE:
            raise ValueError(f"rope : mode {mode!r} inconnu ({', '.join(MODES_ROPE)})")
        X, P = self._flottant(x), self._entiers(pos, "rope")
        if len(X.forme) != 3:
            raise ValueError(f"rope : x {X.forme}, attendu (T, têtes, D)")
        T, _, D = X.forme
        dims = int(dims)
        if dims <= 0 or dims % 2:
            raise ValueError(f"rope : dims = {dims} (pair et positif)")
        if mode in ("normal", "neox"):
            if P.forme != (T,):
                raise ValueError(f"rope {mode} : pos {P.forme}, attendu ({T},)")
            if dims > D:
                raise ValueError(f"rope : dims = {dims} > D = {D}")
            paires = dims // 2
        else:
            if P.forme != (4, T):
                raise ValueError(f"rope {mode} : pos {P.forme}, attendu (4, {T})")
            if sections is None or len(sections) != 4 or min(sections) < 0 or sum(sections) == 0:
                raise ValueError(f"rope {mode} : sections {sections} (4 entiers ≥ 0, de somme > 0)")
            if mode == "vision":
                if 2 * dims != D:
                    raise ValueError(f"rope vision : D = {D}, il faut D = 2·dims = {2 * dims} (comme ggml)")
                paires = dims
            else:
                if dims > D:
                    raise ValueError(f"rope : dims = {dims} > D = {D}")
                paires = dims // 2
        srcs = [X, P]
        if facteurs is not None:
            Ff = self._flottant(facteurs)
            if _prod(Ff.forme) < paires:
                raise ValueError(f"rope : {_prod(Ff.forme)} facteurs pour {paires} paires")
            srcs.append(Ff)
        code = MODES_GGML[mode]
        base, echelle = float(base), float(echelle)
        sec = tuple(int(s) for s in sections) if sections is not None else None

        def op(b, tx, tp, tf=None):
            G, ctx = b.G, b.ctx
            tx = _cf(b, tx)
            tp = _cont(b, tp)
            if tf is not None:
                tf = _cf(b, tf)
                if G.ggml_n_dims(tf) > 1:
                    tf = G.ggml_reshape_1d(ctx, tf, G.ggml_nelements(tf))
            if sec is None:
                return G.ggml_rope_ext(ctx, tx, tp, tf, dims, code, 0, base, echelle, 0.0, 1.0, 0.0, 0.0)
            tp = G.ggml_reshape_1d(ctx, tp, 4 * T)
            s = (ctypes.c_int * 4)(*sec)
            b.memo.setdefault("sections", []).append(s)
            return G.ggml_rope_multi(ctx, tx, tp, tf, dims, s, code, 0, base, echelle, 0.0, 1.0, 0.0, 0.0)

        return self._nouveau(F32, X.forme, op, srcs, cout=6)

    # ================================================================================================ attention

    def _visibilite(self, Tq: int, Tk: int, causale: bool, fenetre, pos_q: Noeud | None, pos_k: Noeud | None,
                    type_: int) -> Noeud | None:
        """Masque de visibilité (Tq, Tk) : 0 ou −inf, calculé DANS le graphe à partir des positions (aucune donnée de
        l'hôte : un graphe rejoué le recalcule à chaque appel), partagé entre les couches qui ont les mêmes positions."""
        if not causale and fenetre is None:
            return None
        cle = (id(pos_q) if pos_q is not None else None, id(pos_k) if pos_k is not None else None, Tq, Tk, causale,
               fenetre, type_, self.m.trace_courante)
        ref = self._masques.get(cle)
        n = ref() if ref is not None else None
        if n is not None:
            return n
        srcs = [s for s in (pos_q, pos_k) if s is not None]
        W = None if fenetre is None else float(fenetre)

        def op(b, *ts):
            G, ctx = b.G, b.ctx
            ts = list(ts)
            pq = G.ggml_cast(ctx, _cont(b, ts.pop(0)), F32) if pos_q is not None else \
                G.ggml_arange(ctx, float(Tk - Tq), float(Tk), 1.0)
            pk = G.ggml_cast(ctx, _cont(b, ts.pop(0)), F32) if pos_k is not None else \
                G.ggml_arange(ctx, 0.0, float(Tk), 1.0)
            pq = G.ggml_repeat_4d(ctx, G.ggml_reshape_2d(ctx, pq, 1, Tq), Tk, Tq, 1, 1)
            d = G.ggml_sub(ctx, pq, G.ggml_reshape_2d(ctx, pk, Tk, 1))          # pos_q[i] − pos_k[j], [Tk, Tq]
            vis = None
            if causale:
                vis = G.ggml_clamp(ctx, G.ggml_scale_bias(ctx, d, 1.0, 1.0), 0.0, 1.0)
            if W is not None:
                w = G.ggml_clamp(ctx, G.ggml_scale_bias(ctx, d, -1.0, W), 0.0, 1.0)
                vis = w if vis is None else G.ggml_mul(ctx, vis, w)
            m = G.ggml_log(ctx, vis)                                           # log(1) = 0, log(0) = −inf
            return G.ggml_cast(ctx, m, type_) if type_ != F32 else m

        t = self._nouveau(type_, (Tq, Tk), op, srcs, cout=20)
        n = t.noeud
        import weakref
        self._masques[cle] = weakref.ref(n)
        if len(self._masques) > 256:
            for c in [c for c, r in self._masques.items() if r() is None]:
                del self._masques[c]
        return n

    def attention(self, q, k, v, *, echelle, causale=True, fenetre=None, puits=None, softcap=None, masque=None,
                  pos_q=None, pos_k=None):
        Q, K, V = self._flottant(q), self._flottant(k), self._flottant(v)
        if (len(Q.forme) != 3 or len(K.forme) != 3 or len(V.forme) != 3 or K.forme[:2] != V.forme[:2]
                or Q.forme[2] != K.forme[2]):
            raise ValueError(f"attention : q {Q.forme}, k {K.forme}, v {V.forme} incompatibles")
        Tq, Hq, D = Q.forme
        Tk, Hkv, _ = K.forme
        Dv = V.forme[2]
        if Hq % Hkv:
            raise ValueError(f"attention : {Hq} têtes q pour {Hkv} têtes kv")
        if fenetre is not None and not causale:
            raise ValueError("attention : la fenêtre glissante demande le masque causal")
        if pos_q is None and Tq > Tk:
            raise ValueError("attention : plus de requêtes que de clés, donner pos_q")
        PQ = self._entiers(pos_q, "pos_q") if pos_q is not None else None
        PK = self._entiers(pos_k, "pos_k") if pos_k is not None else None
        if (PQ is not None and _prod(PQ.forme) != Tq) or (PK is not None and _prod(PK.forme) != Tk):
            raise ValueError("attention : pos_q ou pos_k de mauvaise longueur")
        Pu = None
        if puits is not None:
            Pu = self._flottant(puits)
            if _prod(Pu.forme) != Hq:
                raise ValueError(f"attention : puits {Pu.forme}, attendu ({Hq},)")
        M = None
        if masque is not None:
            M = self._flottant(masque)
            if M.forme not in ((Tq, Tk), (Hq, Tq, Tk)):
                raise ValueError(f"attention : masque {M.forme}, attendu ({Tq}, {Tk}) ou ({Hq}, {Tq}, {Tk})")
        for n_ in (Q, K, V):
            if n_.nb[0] != self.m.blocs[n_.type][1]:
                raise ValueError("attention : q, k, v doivent avoir des lignes contiguës (passer par contigu)")
        echelle = float(echelle)
        cap = float(softcap) if softcap else 0.0
        # Carte : une attention que la carte calculera mais que son flash-attention ne sait pas faire (têtes de 512
        # des couches globales de Gemma 4) prend la voie lente, que la carte sait faire ; sinon l'ordonnanceur la
        # renvoyait au processeur avec tout le cache, à chaque jeton.
        lente_carte = (M is None and self.sur_carte and max(Q.puce, K.puce, V.puce) == 1
                       and not self._fa_sur_carte(Hq, Hkv, D, Dv, K.type, V.type, Pu is not None))
        if M is None and not lente_carte:
            vis = self._visibilite(Tq, Tk, causale, fenetre, PQ, PK, F16)
            srcs = [Q, K, V] + ([vis] if vis is not None else []) + ([Pu] if Pu is not None else [])

            def op(b, tq, tk, tv, *autres):
                G, ctx = b.G, b.ctx
                autres = list(autres)
                tm = autres.pop(0) if vis is not None else None
                tp = autres.pop(0) if Pu is not None else None
                tq = G.ggml_permute(ctx, _f32(b, tq), 0, 2, 1, 3)              # [D, Tq, Hq]
                tk = G.ggml_permute(ctx, tk, 0, 2, 1, 3)                       # [D, Tk, Hkv]
                tv = G.ggml_permute(ctx, tv, 0, 2, 1, 3)                       # [Dv, Tk, Hkv]
                o = G.ggml_flash_attn_ext(ctx, tq, tk, tv, tm, echelle, 0.0, cap)
                if tp is not None:
                    G.ggml_flash_attn_ext_add_sinks(o, _cf(b, tp))
                return o                                                       # [Dv, Hq, Tq] : (Tq, Hq, Dv)

            return self._nouveau(F32, (Tq, Hq, Dv), op, srcs, cout=8)
        # voie lente : masque additif réel (f32), mul_mat + soft_max_ext
        vis = self._visibilite(Tq, Tk, causale, fenetre, PQ, PK, F32)
        srcs = [Q, K, V] + ([M] if M is not None else []) + ([vis] if vis is not None else []) + \
            ([Pu] if Pu is not None else [])
        type_k, type_v = K.type, V.type

        def op(b, tq, tk, tv, *autres):
            G, ctx = b.G, b.ctx
            autres = list(autres)
            tmasque = autres.pop(0) if M is not None else None
            tvis = autres.pop(0) if vis is not None else None
            tp = autres.pop(0) if Pu is not None else None
            if type_k not in (F32, F16):
                tk = G.ggml_cast(ctx, _cont(b, tk), F32)
            if type_v not in (F32, F16):
                tv = G.ggml_cast(ctx, _cont(b, tv), F32)
            tq = G.ggml_cont(ctx, G.ggml_permute(ctx, _f32(b, tq), 0, 2, 1, 3))   # [D, Tq, Hq]
            tk = G.ggml_permute(ctx, tk, 0, 2, 1, 3)                              # [D, Tk, Hkv]
            if G.ggml_is_transposed(tk):                                          # D = 1 : mul_mat s'arrêterait
                tk = G.ggml_cont(ctx, tk)
            kq = G.ggml_mul_mat(ctx, tk, tq)                                      # [Tk, Tq, Hq]
            kq = G.ggml_scale(ctx, kq, echelle)
            if cap:
                kq = G.ggml_scale(ctx, G.ggml_tanh(ctx, G.ggml_scale(ctx, kq, 1.0 / cap)), cap)
            if tmasque is not None:
                kq = G.ggml_add(ctx, kq, _cf(b, tmasque))
            if tvis is not None:
                kq = G.ggml_add(ctx, kq, tvis)
            p = G.ggml_soft_max_ext(ctx, kq, None, 1.0, 0.0)
            if tp is not None:
                G.ggml_soft_max_add_sinks(p, _cf(b, tp))
            vt = G.ggml_cont(ctx, G.ggml_permute(ctx, tv, 1, 2, 0, 3))           # [Tk, Dv, Hkv]
            o = G.ggml_mul_mat(ctx, vt, p)                                        # [Dv, Tq, Hq]
            return G.ggml_cont(ctx, G.ggml_permute(ctx, o, 0, 2, 1, 3))           # [Dv, Hq, Tq]

        return self._nouveau(F32, (Tq, Hq, Dv), op, srcs, cout=24)

    def _fa_sur_carte(self, Hq: int, Hkv: int, D: int, Dv: int, type_k: int, type_v: int, puits: bool) -> bool:
        """La carte sait-elle faire ggml_flash_attn_ext pour ces têtes et ces types ? Demandé une fois à ggml-cuda
        (ggml_backend_supports_op sur un petit nœud : têtes, GQA, types du cache), puis gardé."""
        cle = (Hq, Hkv, D, Dv, type_k, type_v, puits)
        cache = self.__dict__.setdefault("_fa_carte", {})
        if cle not in cache:
            G = self.G
            ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() * 8 + 4096, mem_buffer=None,
                                                 no_alloc=True))
            try:
                q = G.ggml_new_tensor_4d(ctx, F32, D, 1, Hq, 1)
                k = G.ggml_new_tensor_4d(ctx, type_k, D, 256, Hkv, 1)
                v = G.ggml_new_tensor_4d(ctx, type_v, Dv, 256, Hkv, 1)
                m = G.ggml_new_tensor_4d(ctx, F16, 256, 1, 1, 1)
                o = G.ggml_flash_attn_ext(ctx, q, k, v, m, 1.0, 0.0, 0.0)
                if puits:
                    G.ggml_flash_attn_ext_add_sinks(o, G.ggml_new_tensor_1d(ctx, F32, Hq))
                cache[cle] = bool(G.ggml_backend_supports_op(self.m.be_carte, o))
            finally:
                G.ggml_free(ctx)
        return cache[cle]

    # ================================================================================================ récurrences

    def conv1d_causale(self, x, etat, w):
        X, E, W = self._flottant(x), self._flottant(etat), self._flottant(w)
        if (len(X.forme) != 2 or len(W.forme) != 2 or W.forme[0] != X.forme[1]
                or E.forme != (W.forme[1] - 1, X.forme[1])):
            raise ValueError(f"conv1d_causale : x {X.forme}, etat {E.forme}, w {W.forme} incompatibles")
        T, C = X.forme
        K = W.forme[1]
        x32 = x if X.type == F32 else self.convertir(x, "f32")
        e32 = etat if E.type == F32 else self.convertir(etat, "f32")
        Xc = self.concat([e32, x32], 0)                                        # (K − 1 + T, C)

        def op(b, tx, tw):
            G, ctx = b.G, b.ctx
            sx = G.ggml_cont(ctx, G.ggml_transpose(ctx, tx))                   # [K − 1 + T, C]
            sx = G.ggml_reshape_3d(ctx, sx, K - 1 + T, C, 1)
            return G.ggml_ssm_conv(ctx, sx, _cf(b, tw))      # [C, T, 1] ; sans reshape : ggml-cuda la fusionne à silu

        y = self._nouveau(F32, (T, C), op, [self._n(Xc), W], cout=6)
        return y, self.vue(Xc, 0, T, T + K - 1)

    def delta_a_porte(self, q, k, v, g, beta, etat, *, echelle=1.0, appariement="tuile", etat_natif=False):
        if appariement not in APPARIEMENTS_GDN:
            raise ValueError(f"delta_a_porte : appariement {appariement!r} inconnu ({', '.join(APPARIEMENTS_GDN)})")
        Q, K, V, Gt, B, S = (self._flottant(a) for a in (q, k, v, g, beta, etat))
        if len(Q.forme) != 3 or len(V.forme) != 3:
            raise ValueError(f"delta_a_porte : q {Q.forme}, v {V.forme} : 3 axes attendus")
        T, Hk, Dk = Q.forme
        Hv, Dv = V.forme[1], V.forme[2]
        if (K.forme != Q.forme or V.forme[0] != T or Hv % Hk or B.forme != (T, Hv) or S.forme != (Hv, Dk, Dv)
                or Gt.forme not in ((T, Hv), (T, Hv, Dk))):
            raise ValueError(f"delta_a_porte : q {Q.forme}, k {K.forme}, v {V.forme}, g {Gt.forme}, beta {B.forme}, "
                             f"etat {S.forme} incompatibles")
        par_canal = len(Gt.forme) == 3
        if appariement == "entrelace" and Hv != Hk:
            q = self.repeat(q, Hv // Hk, 1, entrelace=True)
            k = self.repeat(k, Hv // Hk, 1, entrelace=True)
            Hk = Hv
        P = max(Dk, Dv)

        def completer(t, axe, taille, forme):
            if taille >= P:
                return t
            f = list(forme)
            f[axe] = P - taille
            return self.concat([t, self.zeros(tuple(f))], axe)

        # état natif (Dk = Dv) : rangé comme ggml le veut, Sᵀ, d'un appel à l'autre ; ni transposition à l'entrée, ni
        # à la sortie (deux copies de 3 Mo par couche GDN et par jeton pour le 27B, ≈ 0,3 ms chacune au processeur)
        natif = bool(etat_natif) and Dk == Dv
        q = completer(self._en_f32(q), 2, Dk, (T, Hk, Dk))
        k = completer(self._en_f32(k), 2, Dk, (T, Hk, Dk))
        v = completer(self._en_f32(v), 2, Dv, (T, Hv, Dv))
        if natif:
            e = self._contigu_si(self._en_f32(etat))                           # déjà Sᵀ : (Hv, Dv, Dk)
        else:
            e = completer(self._en_f32(etat), 1, Dk, (Hv, Dk, Dv))
            e = completer(e, 2, Dv, (Hv, P, Dv))
        facteur = float(np.float32(float(echelle) * math.sqrt(P)))             # ggml multiplie la sortie par 1/√P
        if facteur != 1.0:
            q = self.scale(q, facteur)
        if not natif:
            e = self.contigu(self.permute(e, (0, 2, 1)))                       # ggml range Sᵀ : (Hv, Dv, Dk)
        if par_canal:
            g3 = completer(self._en_f32(g), 2, Dk, (T, Hv, Dk))
        else:
            g3 = self.reshape(self._contigu_si(self._en_f32(g)), (T, Hv, 1))
        b3 = self.reshape(self._contigu_si(self._en_f32(beta)), (T, Hv, 1))

        def op(b, tq, tk, tv, tg, tb, ts):
            G, ctx = b.G, b.ctx
            return G.ggml_gated_delta_net_ext(ctx, _cont(b, tq), _cont(b, tk), _cont(b, tv), _cont(b, tg),
                                              _cont(b, tb), _cont(b, ts), None, None, None, None, False)

        res = self._nouveau(F32, (T + P, Hv * P), op, [q, k, v, g3, b3, e], cout=10)
        o = self.reshape(self.vue(res, 0, 0, T), (T, Hv, P))
        if Dv < P:
            o = self.contigu(self.vue(o, 2, 0, Dv))
        if natif:                                                              # Sᵀ tel que ggml le rend (vue)
            return o, self.reshape(self.vue(res, 0, T, T + P), (Hv, P, P))
        s = self.permute(self.reshape(self.vue(res, 0, T, T + P), (Hv, P, P)), (0, 2, 1))   # (Hv, Dk, Dv)
        if Dk < P:
            s = self.vue(s, 1, 0, Dk)
        if Dv < P:
            s = self.vue(s, 2, 0, Dv)
        return o, self.contigu(s)

    def _en_f32(self, x):
        return x if self._n(x).type == F32 else self.convertir(x, "f32")

    def _contigu_si(self, x):
        return x if self.m.est_contigu(self._n(x)) else self.contigu(x)

    # ================================================================================================ extensions

    def noyau(self, nom, repli):
        """Les opérations que ggml-cuda calcule en un seul noyau (voir interface.py). Sur la carte, un jeton coûte
        surtout le nombre de noyaux lancés (≈ 2,5 µs chacun). Sans carte, les versions génériques restent."""
        if nom == "ranger":
            return self._contigu_si
        if not self.sur_carte or not hasattr(self.G, "ggml_dsv4_hc_pre_gated"):
            return repli
        fonction = {"routeur_softmax": self._routeur_softmax, "hc_lire": self._hc_lire,
                    "hc_ecrire": self._hc_ecrire}.get(nom)
        return repli if fonction is None else functools.partial(fonction, repli)

    def _routeur_softmax(self, repli, F, logits, k):
        """(ids, poids) d'un routeur softmax renormalisé : la suite softmax, argsort, get_rows, somme, clamp, div que
        ggml-cuda reconnaît (ggml_cuda_topk_moe_fusion) et calcule en un noyau. À égalité, le plus petit indice."""
        X = self._flottant(logits)
        if len(X.forme) != 2 or not 0 < k <= X.forme[1]:
            return repli(F, logits, k)
        T, n = X.forme
        k = int(k)

        def choisir(b, t):
            G, ctx = b.G, b.ctx
            p = G.ggml_soft_max(ctx, _cf(b, t))
            p3 = G.ggml_reshape_3d(ctx, p, 1, n, T)
            i = G.ggml_view_2d(ctx, G.ggml_argsort(ctx, p, L.GGML_SORT_ORDER_DESC), k, T, 4 * n, 0)
            w = G.ggml_reshape_2d(ctx, G.ggml_get_rows(ctx, p3, i), k, T)
            s = G.ggml_clamp(ctx, G.ggml_sum_rows(ctx, w), 1e-12, math.inf)
            b.annexes[i] = G.ggml_reshape_3d(ctx, G.ggml_div(ctx, w, s), 1, k, T)
            return i

        def peser(b, t, ti):
            G, ctx = b.G, b.ctx
            w = b.annexes.get(ti)
            if w is None:                                    # ids déjà calculés par un autre graphe
                p3 = G.ggml_reshape_3d(ctx, G.ggml_soft_max(ctx, _cf(b, t)), 1, n, T)
                w = G.ggml_reshape_2d(ctx, G.ggml_get_rows(ctx, p3, _cont(b, ti)), k, T)
                w = G.ggml_div(ctx, w, G.ggml_clamp(ctx, G.ggml_sum_rows(ctx, w), 1e-12, math.inf))
                w = G.ggml_reshape_3d(ctx, w, 1, k, T)
            return w

        ids = self._nouveau(I32, (T, k), choisir, [X], cout=12, nb=(4, 4 * n, 4 * n * T, 4 * n * T))
        w = self._nouveau(F32, (T, k, 1), peser, [X, self._n(ids)], cout=8, groupe=True)
        return self._contigu_si(ids), self.reshape(w, (T, k))

    def _hc_lire(self, repli, F, portes, flux):
        """Moyenne des flux (T, HC, D) pondérés par σ(portes)."""
        P, X = self._flottant(portes), self._flottant(flux)
        if len(X.forme) != 3 or P.forme != X.forme:
            return repli(F, portes, flux)
        T, hc, D = X.forme
        return self._nouveau(F32, (T, D), lambda b, tp, tx: b.G.ggml_dsv4_hc_pre_gated(b.ctx, _cf(b, tx), _cf(b, tp),
                                                                                    1.0 / hc), [P, X], cout=4)

    def _hc_ecrire(self, repli, F, flux, porte, y):
        """flux (T, HC, D) + 2σ(porte / HC) · y. L'ordre des sources compte : la porte en dernier, pour que ggml-cuda
        trouve scale, sigmoid, scale et l'écriture à la suite et les fusionne."""
        X, P, Y = self._flottant(flux), self._flottant(porte), self._flottant(y)
        if len(X.forme) != 3 or P.forme != X.forme[:2] or Y.forme != (X.forme[0], X.forme[2]):
            return repli(F, flux, porte, y)
        hc = X.forme[1]

        def op(b, ty, tx, tp):
            G, ctx = b.G, b.ctx
            g = G.ggml_scale(ctx, G.ggml_sigmoid(ctx, G.ggml_scale(ctx, _cf(b, tp), 1.0 / hc)), 2.0)
            return G.ggml_dsv4_hc_post(ctx, _cf(b, ty), _cf(b, tx), g, None)

        return self._nouveau(F32, X.forme, op, [Y, X, P], cout=8)

    def somme_ponderee(self, y, poids):
        Y, W = self._flottant(y), self._flottant(poids)
        if not self.sur_carte or len(Y.forme) != 3 or not hasattr(self.G, "ggml_dsv4_hc_pre"):
            return super().somme_ponderee(y, poids)
        T, _, D = Y.forme
        return self._nouveau(F32, (T, D), lambda b, ty, tw: b.G.ggml_dsv4_hc_pre(b.ctx, _cf(b, ty), _cf(b, tw)),
                             [Y, W], cout=4)

    # ================================================================================================ synchronisation, mémoire

    def calculer(self, *tenseurs):
        self.m.calculer([self._tenseur(t) for t in tenseurs], attendre=True)

    def calculer_async(self, *tenseurs):
        self.m.calculer([self._tenseur(t) for t in tenseurs], attendre=False)

    def arene(self, octets, ou="cpu"):
        if ou not in EMPLACEMENTS:
            raise ValueError(f"emplacement {ou!r} inconnu ({', '.join(EMPLACEMENTS)})")
        octets = int(octets)
        if ou == "carte" and self.sur_carte:
            return AreneGgml(octets, ou, self._arene_carte(max(octets, 1)))
        if ou == "hote_epingle" and self.sur_carte:
            return AreneGgml(octets, ou, self._arene_epinglee(max(octets, 1)))
        return AreneGgml(octets, ou, self._arene_hote(max(octets, 1)))

    def _arene_epinglee(self, octets: int) -> Stockage:
        """Une arène en RAM épinglée (type de tampon « hôte » de la carte : cudaMallocHost), que les noyaux de la carte
        lisent à la même adresse que le processeur, à travers le PCIe. Au plus EPINGLE_MAX octets par arène (au-delà, le
        pilote de Windows refuse souvent). MemoryError si le système refuse : ggml rendrait alors, sans le dire, de la
        RAM ordinaire, que la carte ne sait pas lire."""
        G, m = self.G, self.m
        if octets > EPINGLE_MAX:
            raise ValueError(f"arène épinglée de {octets / 2**30:.2f} Gio : au plus {EPINGLE_MAX >> 30} Gio d'un tenant")
        type_tampon = G.ggml_backend_dev_host_buffer_type(m.dev_carte)
        if not type_tampon:
            raise MemoryError("la carte n'a pas de RAM épinglée")
        S = Stockage(m.reserve, octets, type_tampon=type_tampon)
        if G.ggml_backend_buffer_get_type(S.tampon) != type_tampon:
            raise MemoryError(f"RAM épinglée : {octets / 2**30:.2f} Gio refusés par le système")
        m.marquer_poids(S)
        return S

    def _arene_hote(self, octets: int) -> Stockage:
        """Lot P4 : une arène en RAM, dans une mémoire à elle (np.zeros : pages du système mises à zéro à la première
        écriture, rien à effacer), jamais prise dans la réserve de blocs (rendue au système à la mort du Stockage) et,
        avec une carte, marquée « poids » : un produit qui y lit des experts se calcule sur le processeur, sans que
        l'ordonnanceur recopie l'arène vers la carte."""
        try:
            memoire = np.zeros(octets + 64, np.uint8)
        except MemoryError as e:
            raise MemoryError(f"arène de {octets / 2**30:.2f} Gio en RAM refusée par le système") from e
        adresse = (memoire.ctypes.data + 63) // 64 * 64
        S = self.m.externe(octets, adresse, memoire)
        if not S.tampon:
            raise MemoryError(f"ggml : tampon de {octets} octets refusé")
        self.m.marquer_poids(S)
        return S

    def _arene_carte(self, octets: int) -> Stockage:
        """Lot P4 : une arène sur la carte, dans un tampon à elle (rendu à la mort du Stockage), marquée « poids » : une
        opération qui y lit (mul_mat_id des experts) se calcule sur la carte. Refusée (MemoryError) si elle laissait
        moins que la place libre de garde de la ReserveCarte (sous Windows, le pilote déborderait sans erreur)."""
        m, G = self.m, self.G
        libre, _ = m.memoire_carte()
        garde = m.reserve_carte.libre_min
        if libre - octets < garde:
            raise MemoryError(f"carte : arène de {octets / 2**30:.2f} Gio pour {libre / 2**30:.2f} Gio libres "
                              f"(garde de {garde >> 20} Mio)")
        tampon = G.ggml_backend_buft_alloc_buffer(m.buft_carte, octets)
        if not tampon:
            raise MemoryError(f"carte : arène de {octets / 2**30:.2f} Gio refusée")
        G.ggml_backend_buffer_set_usage(tampon, L.GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        G.ggml_backend_buffer_clear(tampon, 0)
        return Stockage(m.reserve_carte, octets, dans=(tampon, int(G.ggml_backend_buffer_get_base(tampon))))

    def entree_carte(self, a, type=None):
        """Lot P4 : comme entree, mais rangé sur la carte s'il y en a une (tables constantes lues à chaque jeton par
        des opérations de la carte : sans cela, l'ordonnanceur les calculerait sur le processeur, avec des copies)."""
        t = self.entree(a, type)
        if not self.sur_carte:
            return t
        n = self._tenseur(t)
        octets = max(self.m.octets(n.type, n.ne), 1)
        S = self.m.allouer(octets, puce=1)
        if S.puce:
            S.ecrire(0, n.stockage.vue_hote(0, octets))
        else:                                               # carte pleine : la copie en RAM fait l'affaire
            return t
        return self.m.feuille(n.type, n.forme, S)

    def ecrire(self, arene, decalage, donnees):
        brut = donnees.reshape(-1).view(np.uint8) if isinstance(donnees, np.ndarray) else np.frombuffer(donnees,
                                                                                                     np.uint8)
        decalage = int(decalage)
        if decalage < 0 or decalage + brut.size > arene.octets:
            raise ValueError(f"ecrire : [{decalage}, {decalage + brut.size}) hors de l'arène de {arene.octets} octets")
        brut = np.ascontiguousarray(brut)
        if arene.stockage.puce:                     # arène de la carte : l'appelant garantit qu'aucun calcul en cours ne
            arene.stockage.ecrire(decalage, brut)   # lit ces octets (places épinglées, ou chargement)
            return
        self.m.synchroniser()                       # un calcul en cours peut lire cette arène
        ctypes.memmove(arene.stockage.adresse + decalage, brut.ctypes.data, brut.size)

    def poids_arene(self, arene, decalage, nom_type, forme, *, nom=""):
        forme = tuple(int(d) for d in forme)
        taille = octets_attendus(nom_type, forme)
        decalage = int(decalage)
        if decalage < 0 or decalage + taille > arene.octets:
            raise ValueError(f"poids_arene : [{decalage}, {decalage + taille}) hors de l'arène de {arene.octets} "
                             f"octets")
        if nom_type not in DECODEURS or nom_type not in CODES_GGUF:
            raise ValueError(f"format {nom_type} : pas de décodeur dans quants.py")
        if nom_type == "Q8_1":
            raise ValueError("poids_arene : Q8_1 n'est pas calculable par ggml (le réécrire en Q8_0 avant)")
        code = CODES_GGUF[nom_type]
        ne = _ne(forme)
        n = Noeud(code, forme, ne, self.m.nb_contigu(code, ne))
        n.materialiser(arene.stockage, decalage)
        return PoidsGgml(nom_type, forme, nom, n)

    # ---------- fiches : les matrices d'un expert (gate, up, down) à la suite, d'un pas fixe

    def poids_fiches(self, arene, decalage, pas, nombre, matrices) -> tuple:
        """Des Poids (nombre, sorties, entrées) sur `nombre` fiches de `pas` octets rangées dans l'arène à partir de
        `decalage` ; matrices : [(nom_type, (sorties, entrées), décalage dans la fiche)]. Pour lin_id et moe."""
        sortie = []
        for nom_type, (sorties, entrees), d in matrices:
            code, ne, nb = self._forme_fiches(nom_type, sorties, entrees, nombre, pas)
            n = Noeud(code, (nombre, sorties, entrees), ne, nb)
            n.materialiser(arene.stockage, int(decalage) + d)
            p = PoidsGgml(nom_type, n.forme, "fiches", n)
            p.pas_libre = True
            sortie.append(p)
        return tuple(sortie)

    def _forme_fiches(self, nom_type, sorties: int, entrees: int, nombre: int, pas: int) -> tuple:
        code = CODES_GGUF[nom_type]
        ne = (int(entrees), int(sorties), int(nombre), 1)
        nb = self.m.nb_contigu(code, ne)
        if pas < nb[2] or pas % nb[0]:
            raise ValueError(f"fiches : pas de {pas} octets pour une matrice {nom_type} de {nb[2]} octets")
        return code, ne, (nb[0], nb[1], int(pas), int(pas) * int(nombre))

    def table_fiches(self, arene, pas: int, nombre: int) -> PoidsGgml:
        """Les fiches de l'arène vues comme une table f32 (nombre, pas / 4) : la source de lire_fiches."""
        if pas % 16:
            raise ValueError(f"fiches : pas de {pas} octets, un multiple de 16 est attendu")
        return self.poids_arene(arene, 0, "F32", (int(nombre), int(pas) // 4), nom="fiches")

    def lire_fiches(self, table: PoidsGgml, places, matrices, apres=None, vers=None) -> tuple:
        """Les fiches `places` (n,) i32 copiées par la carte dans un tampon de calcul, rendues en Poids (n, sorties,
        entrées) pour moe (ids = rang dans `places`). Une place est un numéro de fiche compté depuis le début de la
        table, dans la table OU AILLEURS : l'adresse lue est début + place × pas. Une fiche en RAM épinglée (arène
        « hote_epingle ») alignée sur ce pas a donc elle aussi son numéro, souvent négatif, et la carte la lit à travers
        le PCIe. L'appelant répond de ces numéros : ils ne sont pas vérifiés (la carte lirait hors de toute mémoire).
        apres : un tenseur à calculer d'abord et à garder jusque-là (celui qu'un arrêt lit pour remplir `places`).
        vers : arène de la carte où faire la copie, au lieu d'un tampon du graphe (ggml-cuda refuse, dans un tel tampon,
        des fiches dont une matrice a ses colonnes hors d'un multiple de 512) ; la copie suivante l'écrase, l'appelant
        répond donc de leur ordre."""
        P = self._entiers(places, "lire_fiches")
        n, mots = P.forme[0], table.forme[1]
        if vers is not None and 4 * n * mots > vers.octets:
            raise ValueError(f"lire_fiches : {n} fiches de {4 * mots} octets pour une arène de {vers.octets}")

        def copie(b, tt, ti, *avant):
            t = b.G.ggml_get_rows(b.ctx, tt, ti)
            if vers is not None and (b.G.ggml_backend_tensor_alloc(vers.stockage.tampon, t, vers.stockage.adresse)
                                     != L.GGML_STATUS_SUCCESS):
                raise RuntimeError("lire_fiches : destination refusée par ggml")
            if avant:                       # une source de plus, que get_rows ignore : elle dit l'ordre et la durée de vie
                L.tenseur(t).src[2] = avant[0]
            return t

        srcs = [table.noeud, P] + ([] if apres is None else [self._n(apres)])
        lues = self._n(self._nouveau(F32, (n, mots), copie, srcs, cout=2))
        sortie = []
        for nom_type, (sorties, entrees), d in matrices:
            code, ne, nb = self._forme_fiches(nom_type, sorties, entrees, n, 4 * mots)

            def vue(b, t, code=code, ne=ne, nb=nb, d=d):
                # ggml n'a pas de vue d'un autre type : une vue f32 d'une valeur au bon décalage, dont on écrit ensuite
                # le type, la forme et les pas (tous ses octets sont dans la copie)
                v = b.G.ggml_view_1d(b.ctx, t, 1, d)
                s = L.tenseur(v)
                s.type = code
                for i in range(4):
                    s.ne[i], s.nb[i] = ne[i], nb[i]
                return v

            v = self._n(self.m.noeud(code, (n, sorties, entrees), vue, [lues], nb=nb, cout=2))
            p = PoidsGgml(nom_type, v.forme, "fiches lues", v)
            p.pas_libre = True
            sortie.append(p)
        return tuple(sortie)

    def copier_fiches(self, table: PoidsGgml, places, arene, premiere: int = 0) -> None:
        """Les fiches `places` (n,) i32 (tenseur déjà calculé ; voir lire_fiches) copiées à la suite dans `arene` (carte),
        à partir de sa fiche `premiere`, par la carte, sans attendre : les calculs lancés ensuite les y lisent (file dans
        l'ordre)."""
        m, G = self.m, self.G
        P = self._entiers(places, "copier_fiches")
        n, mots = P.forme[0], table.forme[1]
        debut = 4 * mots * int(premiere)
        if P.stockage is None or premiere < 0 or debut + 4 * n * mots > arene.octets:
            raise ValueError(f"copier_fiches : {n} fiches de {4 * mots} octets pour une arène de {arene.octets}")
        b = Construction(m, 8)
        try:
            t = G.ggml_get_rows(b.ctx, b.de(table.noeud), b.de(P))
            if (G.ggml_backend_tensor_alloc(arene.stockage.tampon, t, arene.stockage.adresse + debut)
                    != L.GGML_STATUS_SUCCESS):
                raise RuntimeError("copier_fiches : destination refusée par ggml")
            b.racines.append(t)
            gf = b.graphe()
            b.verifier(gf)
        except BaseException:
            G.ggml_free(b.ctx)
            raise
        ctx = b.ctx

        def faire():
            try:
                m._calculer_graphe(gf)
            finally:
                G.ggml_free(ctx)

        travail = m.soumettre(faire, [b.garde, table, P, arene], "fiches")
        arene.stockage.ecrivain = travail

    def echanger_fiches(self, arene, pas: int, echanges) -> None:
        """Entre deux calculs : pour chaque (place, sortante, entrante) de `echanges`, la fiche `place` de l'arène de la
        carte est copiée à l'adresse `sortante`, puis remplacée par celle de l'adresse `entrante` (RAM épinglée : copies
        directes)."""
        m, G = self.m, self.G
        m.synchroniser()
        ctx = G.ggml_init(L.ggml_init_params(mem_size=(G.ggml_tensor_overhead() + 64) * (len(echanges) + 1),
                                             mem_buffer=None, no_alloc=True))
        try:
            for place, sortante, entrante in echanges:
                t = arene.stockage._tenseur_octets(ctx, int(place) * pas, pas)
                G.ggml_backend_tensor_get(t, int(sortante), 0, pas)
                G.ggml_backend_tensor_set(t, int(entrante), 0, pas)
        finally:
            G.ggml_free(ctx)

    def cache_kv(self, capacite, largeur, type="f16"):
        capacite, largeur = int(capacite), int(largeur)
        if type == "q8_0" and largeur % 32:
            raise ValueError(f"cache_kv q8_0 : largeur {largeur} non multiple de 32")
        if type not in ("f16", "f32", "q8_0"):
            raise ValueError(f"cache_kv : type {type!r} (f16, f32 ou q8_0)")
        code = TYPES_F[type]
        # Carte : le cache va sur la puce de la couche en cours (le dernier poids lu par le Python). Pas un cache
        # q8_0 dont les lignes ne font pas un multiple de 512 valeurs : init_tensor de ggml-cuda remettrait à zéro le
        # « bourrage » d'une vue de ses premières lignes, c'est-à-dire les lignes suivantes.
        puce = self.m.puce_courante if self.sur_carte else 0
        if code == Q8_0 and largeur % 512:
            puce = 0
        S = self.m.allouer(max(self.m.octets(code, (largeur, capacite, 1, 1)), 1), zero=True, puce=puce)
        S.cache = 1                                         # vierge : peut encore passer sur la carte (set_rows)
        return self.m.feuille(code, (capacite, largeur), S)

    # ================================================================================================ graphes rejoués

    def rejouable(self, fonction):
        return Rejouable(self.m, fonction)

    # ================================================================================================ DeepSeek V4.1
    # Opérations de architectures/deepseek41.py que ggml calcule d'un trait, sur le processeur comme sur la carte.

    def hc_combiner(self, mixes, echelle, base, eps: float, tours: int):
        """Matrices de mélange des copies du flux (hyper-connexions) : mixes (T, (2 + hc)·hc), echelle (3,), base
        ((2 + hc)·hc,) → (T, source, destination), softmax puis `tours` normalisations lignes et colonnes (Sinkhorn)."""
        M, E, B = self._flottant(mixes), self._flottant(echelle), self._flottant(base)
        if len(M.forme) != 2 or M.forme[1] != 24 or _prod(E.forme) != 3 or _prod(B.forme) != 24:
            raise ValueError(f"hc_combiner : {M.forme}, {E.forme}, {B.forme} (quatre copies attendues)")

        def op(b, tm, te, tb):
            return b.G.ggml_dsv4_hc_comb(b.ctx, _cf(b, tm), _cf(b, te), _cf(b, tb), float(eps), int(tours))

        return self._nouveau(F32, (M.forme[0], 4, 4), op, [M, E, B], cout=4)

    def hc_etendre(self, y, flux, post, comb=None):
        """Sortie d'un sous-bloc versée dans les copies : post[t, c] · y[t] + Σ_j comb[t, j, c] · flux[t, j] (sans comb :
        flux[t, c]). y (T, D), flux (T, hc, D), post (T, hc) → (T, hc, D)."""
        Y, X, P = self._flottant(y), self._flottant(flux), self._flottant(post)
        if len(X.forme) != 3 or P.forme != X.forme[:2] or Y.forme != (X.forme[0], X.forme[2]):
            raise ValueError(f"hc_etendre : y {Y.forme}, flux {X.forme}, post {P.forme}")
        srcs = [Y, X, P] + ([] if comb is None else [self._flottant(comb)])

        def op(b, ty, tx, tp, tc=None):
            return b.G.ggml_dsv4_hc_post(b.ctx, _cf(b, ty), _cf(b, tx), _cf(b, tp), None if tc is None else _cf(b, tc))

        return self._nouveau(F32, X.forme, op, srcs, cout=8)

    def indexeur_eclair(self, q, k, poids, masque):
        """Notes d'un indexeur « lightning » : q (T, H, D), k (n, D) f16, poids (T, H), masque (T, n) f16 additif →
        (T, n) : Σ_h relu(q_h · k_j) · poids_h + masque."""
        Q, K, W, M = self._flottant(q), self._flottant(k), self._flottant(poids), self._flottant(masque)
        T, H, D = Q.forme
        n = K.forme[0]
        if K.forme != (n, D) or W.forme != (T, H) or M.forme != (T, n) or M.type != F16 or K.type != F16:
            raise ValueError(f"indexeur_eclair : q {Q.forme}, k {K.forme}, poids {W.forme}, masque {M.forme} (k et masque f16)")

        def op(b, tq, tk, tw, tm):
            G, ctx = b.G, b.ctx
            return G.ggml_lightning_indexer(ctx, _cf(b, tq), G.ggml_reshape_3d(ctx, _cont(b, tk), D, 1, n), _cf(b, tw),
                                            _cont(b, tm))

        return self._nouveau(F32, (T, n), op, [Q, K, W, M], cout=6)

    def masque_blocs(self, masque, choix, notes, blocs):
        """masque (T, n) gardé aux seules cases des blocs choisis, −inf ailleurs : choix (T, m) i32 numéros de blocs, notes
        (T, nb) f32 (un bloc noté −inf ne compte pas), blocs (nb, cases) i32 : les cases de chaque bloc."""
        M, C, N, B = self._flottant(masque), self._entiers(choix, "masque_blocs"), self._flottant(notes), \
            self._entiers(blocs, "masque_blocs")

        def op(b, tm, tc, tn, tb):
            return b.G.ggml_top_k_mask(b.ctx, _cont(b, tm), _cont(b, tc), _cf(b, tn), _cont(b, tb), None)

        return self._nouveau(M.type, M.forme, op, [M, C, N, B], cout=6)

    def swiglu_borne(self, porte, haut, borne: float):
        """silu(min(porte, borne)) · haut borné des deux côtés : les experts de DeepSeek V4.1."""
        P, H = self._flottant(porte), self._flottant(haut)
        if P.forme != H.forme:
            raise ValueError(f"swiglu_borne : formes {P.forme} et {H.forme} différentes")
        return self._nouveau(F32, P.forme, lambda b, tp, th: b.G.ggml_swiglu_clamp(b.ctx, _cf(b, tp), _cf(b, th),
                                                                                float(borne)), [P, H], cout=4)

    def meilleurs(self, x, k: int):
        """Les indices (…, k) i32 des k plus grandes valeurs du dernier axe, dans un ordre quelconque (top_k les trie)."""
        X = self._flottant(x)
        n, k = X.forme[-1], int(k)
        if not 0 < k <= n:
            raise ValueError(f"meilleurs : k = {k} pour {n} valeurs")
        return self._nouveau(I32, X.forme[:-1] + (k,), lambda b, t: b.G.ggml_top_k(b.ctx, _cf(b, t), k), [X], cout=6)

    def racine_signee(self, x, mini: float):
        """signe(x) · √max(|x|, mini)."""
        X = self._flottant(x)

        def op(b, t):
            G, ctx = b.G, b.ctx
            t = _cf(b, t)
            r = G.ggml_sqrt(ctx, G.ggml_clamp(ctx, G.ggml_abs(ctx, t), float(mini), math.inf))
            return G.ggml_mul(ctx, r, G.ggml_scale_bias(ctx, G.ggml_step(ctx, t), 2.0, -1.0))

        return self._nouveau(F32, X.forme, op, [X], cout=12)

    def decaler(self, x, s: float, biais: float):
        """s · x + biais."""
        X = self._flottant(x)
        return self._nouveau(F32, X.forme, lambda b, t: b.G.ggml_scale_bias(b.ctx, _cf(b, t), float(s), float(biais)), [X],
                             cout=3)

    def masque_portee(self, ids, portee):
        """Masque additif f32 de la forme de ids (T, k) : 0 si ids < portee[t], −inf sinon. portee (T, 1) f32."""
        I, P = self._entiers(ids, "masque_portee"), self._flottant(portee)

        def op(b, ti, tp):
            G, ctx = b.G, b.ctx
            ecart = G.ggml_sub(ctx, G.ggml_cast(ctx, _cont(b, ti), F32), _cf(b, tp))             # < 0 : atteignable
            return G.ggml_log(ctx, G.ggml_step(ctx, G.ggml_scale(ctx, ecart, -1.0)))

        return self._nouveau(F32, I.forme, op, [I, P], cout=12)

    # ============================================================================================ extensions (lot P4)

    def ecrire_tenseur(self, x, valeurs) -> None:
        """Réécrit sur place les valeurs d'un tenseur matérialisé et contigu (table de correspondance lue par des
        graphes rejoués : même adresse, donc mêmes CUDA graphs, nouveau contenu). Attend d'abord les calculs lancés."""
        n = self._tenseur(x)
        if n.stockage is None or not self.m.est_contigu(n) or n.type not in _NP:
            raise ValueError("ecrire_tenseur : tenseur matérialisé, contigu, f32, f16 ou i32 attendu")
        v = np.ascontiguousarray(valeurs, dtype=_NP[n.type])
        if v.size != _prod(n.forme):
            raise ValueError(f"ecrire_tenseur : {v.size} valeurs pour un tenseur {n.forme}")
        self.m.synchroniser()
        n.stockage.ecrire(n.decalage, v.reshape(-1).view(np.uint8))

    def ranges_sur_carte(self, tenseurs) -> bool:
        """Ces tenseurs sont-ils tous dans la mémoire de la carte ? Ceux qui restent à calculer sont lancés : leur place
        n'est connue qu'alors."""
        ts = [self._tenseur(x) for x in tenseurs]
        differes = [t for t in ts if t.stockage is None]
        if differes:
            self.m.calculer(differes, attendre=False)
        return all(t.stockage is not None and t.stockage.puce for t in ts)

    def monter_sur_carte(self, tenseurs) -> bool:
        """Déplace dans la mémoire de la carte ceux qui n'y sont pas (mêmes tenseurs, même contenu). Faux si l'un n'y tient
        pas. Les adresses changent : aucun graphe rejoué ne doit plus les lire à l'ancienne."""
        if self.ranges_sur_carte(tenseurs):
            return True
        self.m.synchroniser()
        for S in {id(S): S for S in (self._tenseur(x).stockage for x in tenseurs)}.values():
            if not S.puce and not S.vers_carte(self.m.reserve_carte):
                return False
        return True

    def arret(self, tenseurs, fonction) -> None:
        """Dans une fonction rejouable, avec une carte : le calcul s'arrête une fois `tenseurs` calculés, donne le premier
        (i32 ou f32, contigu) à `fonction` en tableau NumPy, et reprend quand elle rend la main (graphe.Etapes). Ce que
        la fonction prépare (une boîte, des fiches) se lit dans la suite du graphe."""
        self.m.arret([self._tenseur(t) for t in tenseurs], fonction)

    def boite(self, lignes: int, colonnes: int) -> "Boite":
        return Boite(self, int(lignes), int(colonnes))

    def rappel_hote(self, fonction, entrees, forme, type="i32"):
        """Voir calcul/interface.py : un nœud ggml_custom_4d (une seule tâche), que seul le processeur sait calculer :
        l'ordonnanceur le range dans un morceau du processeur et y copie ses entrées. Il appelle _rappel_ggml, qui
        retrouve `fonction` (référence faible) et les formes par la clé passée en userdata."""
        if type not in ("i32", "f32"):
            raise ValueError(f"rappel_hote : type {type!r} (i32 ou f32)")
        E = [self._tenseur(e) for e in entrees]
        if not 1 <= len(E) <= 10:
            raise ValueError(f"rappel_hote : de 1 à 10 entrées ({len(E)})")
        for n in E:
            if n.type not in (I32, F32):
                raise TypeError(f"rappel_hote : entrées i32 ou f32 (reçu {NOMS_F.get(n.type, n.type)})")
        forme = tuple(int(d) for d in forme)
        if not 1 <= len(forme) <= 4 or min(forme) < 1:
            raise ValueError(f"rappel_hote : forme de sortie {forme}")
        code = I32 if type == "i32" else F32
        cle = _cle_rappel(fonction, tuple((n.forme, n.type) for n in E), forme, code)
        ne = _ne(forme)

        def op(b, *ts, ne=ne, cle=cle, code=code):
            args = (ctypes.c_void_p * len(ts))(*[_cont(b, t) for t in ts])
            return b.G.ggml_custom_4d(b.ctx, code, ne[0], ne[1], ne[2], ne[3], args, len(ts), _TRAMPOLINE_ADRESSE, 1,
                                      cle)

        return self._nouveau(code, forme, op, E, cout=2 + 2 * len(E))


class Boite:
    """Une table i32 (lignes, colonnes) sur la carte, que la fonction d'un arrêt (F.arret) remplit ligne par ligne sans
    attendre : la copie prend sa place dans la file de la carte, avant les calculs lancés ensuite. `tenseur` la lit."""

    def __init__(self, F, lignes: int, colonnes: int):
        self.m, self.forme = F.m, (lignes, colonnes)
        self.tenseur = F.entree_carte(np.zeros((lignes, colonnes), np.int32))
        S = F._tenseur(self.tenseur).stockage
        if not S.puce:
            raise MemoryError("carte : plus de place pour une boîte")
        G = self.m.G
        self._ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() + 256, mem_buffer=None,
                                                   no_alloc=True))
        self._fin = weakref.finalize(self, G.ggml_free, self._ctx)
        self._t = G.ggml_new_tensor_1d(self._ctx, I32, lignes * colonnes)
        if G.ggml_backend_tensor_alloc(S.tampon, self._t, S.adresse) != L.GGML_STATUS_SUCCESS:
            raise RuntimeError("boîte refusée par ggml")

    def ecrire(self, ligne: int, valeurs: np.ndarray) -> None:
        """valeurs : i32 (colonnes,) contigu. Depuis le fil de calcul seulement (fonction d'un arrêt)."""
        n = 4 * self.forme[1]
        if valeurs.dtype != np.int32 or valeurs.nbytes != n or not 0 <= ligne < self.forme[0]:
            raise ValueError(f"boîte : {self.forme[1]} valeurs i32 attendues pour une ligne de 0 à {self.forme[0] - 1}")
        self.m.G.ggml_backend_tensor_set_async(self.m.be_carte, self._t, valeurs.ctypes.data, ligne * n, n)


# ---------------------------------------------------------------------------------------------------------------
# Rappels hôte (F.rappel_hote) : nœuds ggml_custom_4d qui appellent le Python

_RAPPELS: dict[int, tuple] = {}       # clé (userdata) → (référence faible, formes et types des entrées, forme, type)
_CLES: dict[tuple, int] = {}          # (id de la fonction, formes…) → clé
_VERROU_RAPPELS = threading.Lock()
_NP_CODES = {I32: np.int32, F32: np.float32}
erreurs_rappels = 0                   # rappels qui ont levé une erreur (sortie mise à zéro), tous moteurs confondus


def _cle_rappel(fonction, entrees: tuple, forme: tuple, code: int) -> int:
    """La clé (entier > 0, passée à ggml en userdata) d'une fonction et des formes de ses entrées et de sa sortie : la
    même d'un graphe à l'autre (la table reste petite). Les entrées dont la fonction est morte sont retirées."""
    ref = weakref.WeakMethod(fonction) if inspect.ismethod(fonction) else weakref.ref(fonction)
    with _VERROU_RAPPELS:
        for k in [k for k, v in _RAPPELS.items() if v[0]() is None]:
            del _RAPPELS[k]
        for c in [c for c, k in _CLES.items() if k not in _RAPPELS]:
            del _CLES[c]
        sig = (id(fonction), entrees, forme, code)
        cle = _CLES.get(sig)
        if cle is None or _RAPPELS[cle][0]() is not fonction:
            cle = max(_RAPPELS, default=0) + 1
            _CLES[sig] = cle
            _RAPPELS[cle] = (ref, entrees, forme, code)
        return cle


def _tableau(adresse: int, forme: tuple, code: int) -> np.ndarray:
    dtype = _NP_CODES[code]
    n = _prod(forme)
    brut = (ctypes.c_uint8 * (n * np.dtype(dtype).itemsize)).from_address(adresse)
    return np.frombuffer(brut, dtype=dtype, count=n).reshape(forme)


def _rappel_ggml(dst, ith, nth, userdata) -> None:
    """Appelé par le processeur de ggml, GIL repris par ctypes. ggml appelle la fonction d'un nœud ggml_custom_4d
    depuis CHACUN de ses fils (ith = 0 … nth − 1, quel que soit n_tasks) : seul le fil 0, celui qui lance le calcul (le
    fil de calcul du moteur), fait le travail. Ne lève jamais : une erreur met la sortie à zéro (des indices valides
    pour la suite du graphe) et se note dans fonction.erreur."""
    global erreurs_rappels
    if ith:
        return
    sortie = None
    fonction = None
    try:
        s = L.tenseur(dst)
        info = _RAPPELS.get(int(userdata or 0))
        if info is None:
            raise RuntimeError("rappel hôte inconnu (fonction disparue ?)")
        ref, entrees, forme, code = info
        if s.type != code or tuple(s.ne) != _ne(forme):
            raise RuntimeError("rappel hôte : sortie inattendue")
        sortie = _tableau(int(s.data), forme, code)
        fonction = ref()
        if fonction is None:
            raise RuntimeError("rappel hôte : la fonction n'existe plus")
        valeurs = []
        for i, (f, c) in enumerate(entrees):
            v = _tableau(int(L.tenseur(s.src[i]).data), f, c)
            v.flags.writeable = False
            valeurs.append(v)
        fonction(sortie, *valeurs)
    except BaseException as e:                       # noqa: BLE001 (rien ne doit remonter dans ggml)
        erreurs_rappels += 1
        try:
            if sortie is not None:
                sortie[...] = 0
            else:
                s = L.tenseur(dst)
                ctypes.memset(int(s.data), 0, 4 * _prod(s.ne))
            if fonction is not None and hasattr(fonction, "erreur"):
                fonction.erreur = e
            else:
                sys.stderr.write(f"[lumen] rappel hôte : {e}\n")
        except BaseException:                        # noqa: BLE001
            pass


def _filtre_natif(cible: int):
    """Quelques octets de code machine x86-64 qui ne passent au rappel Python que l'appel du fil 0 : les autres fils de
    ggml reviennent tout de suite, sans entrer dans Python. Sans eux, chaque fil créait son état de fil Python et
    attendait le GIL : ≈ 0,4 ms par nœud avec 8 fils, contre ≈ 0,03 ms ainsi (mesuré le 04/12/2026, Ryzen 7 9800X3D).
        test ith, ith ; jne fin ; mov rax, cible ; jmp rax ; fin: ret
    ith est le 2e argument : edx (Windows x64), esi (System V). (adresse, mémoire gardée) ; None ailleurs (ARM…) ou si
    le système refuse une page exécutable : le rappel Python filtre alors lui-même (if ith: return)."""
    if ctypes.sizeof(ctypes.c_void_p) != 8 or platform.machine().lower() not in ("amd64", "x86_64", "x64"):
        return None
    test = bytes.fromhex("85d2" if os.name == "nt" else "85f6")
    code = test + bytes.fromhex("750c48b8") + struct.pack("<Q", cible) + bytes.fromhex("ffe0c3")
    try:
        if os.name == "nt":
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.VirtualAlloc.restype = ctypes.c_void_p
            k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
            k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
                                         ctypes.POINTER(ctypes.c_uint32)]
            k.FlushInstructionCache.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            k.GetCurrentProcess.restype = ctypes.c_void_p
            adresse = k.VirtualAlloc(None, 4096, 0x3000, 0x04)            # MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE
            if not adresse:
                return None
            ctypes.memmove(adresse, code, len(code))
            ancien = ctypes.c_uint32()
            if not k.VirtualProtect(adresse, 4096, 0x20, ctypes.byref(ancien)):   # PAGE_EXECUTE_READ
                return None
            k.FlushInstructionCache(k.GetCurrentProcess(), adresse, len(code))
            return adresse, None
        page = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        page.write(code)
        ancre = ctypes.c_char.from_buffer(page)
        adresse = ctypes.addressof(ancre)
        return adresse, (page, ancre)
    except (OSError, ValueError, AttributeError):
        return None


_TRAMPOLINE = L.RAPPELS["ggml_custom_op_t"](_rappel_ggml)          # gardé vivant tout le processus
# Filtre natif (17 octets de code machine écrits en mémoire, ≈ 0,4 ms gagnée par appel) : coupé par défaut, car plus
# difficile à relire et susceptible d'alerter un antivirus ; LUMEN_GGML_FILTRE_NATIF=1 l'active.
_FILTRE = None if os.environ.get("LUMEN_GGML_FILTRE_NATIF", "").strip() != "1" else _filtre_natif(
    ctypes.cast(_TRAMPOLINE, ctypes.c_void_p).value)
_TRAMPOLINE_ADRESSE = _FILTRE[0] if _FILTRE else ctypes.cast(_TRAMPOLINE, ctypes.c_void_p).value


def _vers_bf16(a: np.ndarray) -> np.ndarray:
    """float32 → motifs bf16 (uint16), arrondi au plus proche, égalité au pair ; NaN gardé (silencieux)."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    arrondi = ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16).astype(np.uint16)
    nan = ((u >> 16) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(np.isnan(a), nan, arrondi).astype(np.uint16)


__all__ = ["AreneGgml", "CalculGgml", "PoidsGgml"]
