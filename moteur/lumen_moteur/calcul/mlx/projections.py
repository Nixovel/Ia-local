# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-mlx : les poids GGUF et les produits qui les lisent (lin, lin_id, moe, get_rows, dense). Le reste de l'interface F
est dans calcul.py.

Un PoidsMlx garde TOUJOURS une vue NumPy sur les octets GGUF, sans copie : dense et get_rows en décodent les valeurs par
quants.decoder, donc bit à bit celles de ggml. Sur la puce, un tenseur quantifié du fichier est LU directement dans un
mx.array (lire_fichier, depuis_fichier : calcul.poids), dont la vue NumPy est cette vue : les octets n'existent qu'une
fois en mémoire (avant : pages du fichier projeté + copie MLX, ~2 fois le modèle). Ailleurs (poids_octets, tests,
mlx-cpu), une vue sur les octets donnés. La représentation de calcul est préparée au premier produit, pas au chargement.

Représentations de calcul (choix de `_preparer`)
  sur la puce (mlx)          matrice (sorties, entrées)                 experts (E, sorties, entrées)
    Q4_K, Q4_0, Q8_0, Q6_K,  blocs GGUF tels quels ; génération : GEMV   blocs GGUF tels quels (noyaux Metal)
    Q5_0, Q5_K (FORMATS_V2)  de noyaux_gpu (gemv1, gemv1_porte_haut,
                             lin_groupe) ; 2 à NT_PAQUETS jetons : GEMV
                             de noyaux.py par paquets ; prompt : affine
                             float16 (_prompt_f16)
    Q2_0, Q4_1, Q5_1         affine exact (échelles float32) sous
                             AFFINE_PUCE_MAX poids, blocs GGUF au-delà
    Q3_K, Q2_K, IQ*, BF16,   blocs GGUF tels quels : GEMV de noyaux.py   idem
    F16, F32                 (poids.Lineaire) jusqu'à NT_PAQUETS jetons,
                             puis matrice float16 déquantifiée le temps
                             du calcul (_prompt_f16)
    Q8_1 (sans noyau)        matrice float32 (décodage NumPy)           experts float32, mx.gather_mm
  sur le processeur (mlx-cpu, sans noyaux Metal : le même code que les roues mlx-cpu de Linux et Windows)
    formats à affine exact   affine de MLX (Q3_K et Q5_K compris)       affine, mx.gather_qmm
    autres                   matrice décodée par NumPy, float32 ou      experts décodés, mx.gather_mm (ou
                             float16 au-delà de DENSE_F16_MIN poids     les seuls experts choisis)
  zone d'arène (poids_arene) : octets qui changent → blocs GGUF lus à chaque calcul sur la puce ; décodés par NumPy à
  chaque calcul sur le processeur (rien n'est gardé).

Lecture d'un prompt sur la puce (plus de NT_PAQUETS jetons) : produits float16 de MLX, les plus rapides de la puce
(15 TFLOPS sur le M5). Activations ramenées par ligne à |x| < 1 par une puissance de deux et passées en float16 en un
noyau (noyaux_gpu.echelle_f16 ; la dernière conversion est reprise par les projections de la même entrée : q, k, v),
poids convertis À CHAQUE PASSE des blocs GGUF au format affine float16 de MLX (noyaux_gpu.vers_affine16 : Q4_0, Q4_1,
Q5_0, Q5_1, Q8_0 exacts ; Q4_K, Q5_K à échelles arrondies en float16) pour mx.quantized_matmul, ou déquantifiés en
float16 (Q6_K, IQ…). Porte et haut d'un FFN : les deux produits, puis noyaux_gpu.porte_haut16 rend directement l'entrée
float16 du produit suivant (porte_haut). Précision : celle du float16 de ggml-metal pour les prompts (kernel_mul_mm).

Experts sur la puce (lin_id, moe ; extensions moe_porte_haut et moe_situ de calcul.py)
  un jeton                   noyaux_gpu.moe1 (parts v2 : porte et haut + activation, puis bas + somme pondérée) ;
  2 à NT_MAX jetons          noyaux_gpu.moe_natif (morceaux de 16 poids) ou GEMV par expert (lin_id) ;
  lecture du prompt          moe_prompt : paires (jeton, expert) triées UNE fois, experts choisis convertis au format
                             affine float16 (masque fait sur la puce), mx.gather_qmm pour porte-haut puis bas sur les
                             mêmes paires triées, somme pondérée par jeton en un noyau (combiner_experts) ; lin_id
                             seul : même conversion, puis gather_qmm (ou gather_mm en float16).
Précision : activations et sommes en float32 partout en génération ; les lectures de prompt et les sdpa en float16
(documenté dans calcul.py) ; les écarts restent dans les tolérances de tests/test_parite.py et tests/test_calcul_mlx.py.
"""
from __future__ import annotations

from typing import Sequence

import mlx.core as mx
import numpy as np

from ...quants import AFFINES, DECODEURS, decoder, vers_affine
from ..interface import ACTIVATIONS_MOE, Arene, Poids, octets_attendus

f32 = mx.float32
SEUIL_TRI = 64                       # paires (jeton, expert) à partir desquelles on trie par expert (blocs/moe.py)
AFFINE_EXACT = ("Q2_0",) + tuple(AFFINES)            # quants.vers_affine : Q8_0, Q4_K, Q5_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1
AFFINE_PUCE = ("Q2_0", "Q8_0", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1")   # affine exact sur la puce (hors FORMATS_V2)…
# … pour les matrices de moins de AFFINE_PUCE_MAX poids. Au-delà, les blocs GGUF tels quels : mesuré sur le M5
# (27/11/2026, produits enchaînés), notre GEMV y est 15 à 30 % plus rapide que quantized_matmul à T = 1 et 2
# (Q4_K, Q8_0, Q4_0, Q5_0 ; 3 584 × 3 584 à 152 064 × 3 584), et la matrice garde la taille du GGUF (Q4_K : 4,5 bits
# par poids au lieu de 6 en affine à échelles float32). Plus petites (projections k et v de 512 × 3 584 ou
# 1 024 × 4 096) : l'affine reste devant. Mettre AFFINE_PUCE_MAX très grand pour revenir à l'affine partout.
AFFINE_PUCE_MAX = 1 << 23
NT_BLOCS_AFFINE = 4          # ces formats en blocs : GEMV jusqu'à 4 jetons (au-delà, l'affine y était 1,2 à 4 fois
                             # plus rapide que notre GEMV), puis matrice float16 déquantifiée (_prompt_f16)
# Blocs GGUF lus tels quels, de NT_BLOCS_AFFINE (ou NT_MAX) à NT_PAQUETS jetons : GEMV par paquets de NT_MAX jetons au
# lieu de la matrice déquantifiée, dont le coût fixe (toutes les matrices réécrites en float16 à chaque passe) domine
# les petites passes. Créneau puce du 27/11/2026, toutes les matrices de Qwen2.5-Coder 7B (Q4_K et Q6_K) : 5 jetons
# 74 ms au lieu de 224, 8 jetons 130 au lieu de 238, 16 jetons 243 au lieu de 294 ; 24 jetons : 366 contre 299 (la
# déquantification redevient meilleure). Ce sont les petites passes de la reprise d'une conversation (le générateur
# coupe le prompt aux frontières de message) et la fin d'un long prompt.
NT_PAQUETS = 16


class PoidsMlx(Poids):
    """
    Un tenseur GGUF pour F-mlx. brut : vue np.uint8 sur ses octets (sans copie). variable : octets d'une arène, qui
    changent (ecrire) : rien n'est gardé décodé. vue_mx : les mêmes octets en mx.array uint8 (zone d'une arène),
    lue par les noyaux Metal ; pour un poids du fichier, la copie MLX des octets est faite à la préparation.
    """

    def __init__(self, brut: np.ndarray, nom_type: str, forme: Sequence[int], nom: str = "", *,
                 variable: bool = False, vue_mx: mx.array | None = None):
        super().__init__(nom_type, forme, nom)
        self.brut, self.variable, self.vue_mx = brut, variable, vue_mx
        self.prep: tuple | None = None                     # (sorte, …) : voir _preparer
        self.lineaire = None                               # poids.Lineaire (matrice, sur la puce)

    @property
    def lignes(self) -> int:
        n = 1
        for d in self.forme[:-1]:
            n *= d
        return n

    def valeurs(self) -> np.ndarray:
        """Toutes les valeurs décodées (quants.decoder), float32 de forme self.forme."""
        return decoder(self.nom_type, self.brut).reshape(self.forme)

    def lignes_de(self, ids: np.ndarray) -> np.ndarray:
        """Lignes ids du tenseur vu comme (lignes, largeur), décodées seules → (n, largeur) float32."""
        table = self.brut.reshape(self.lignes, -1)
        return decoder(self.nom_type, np.ascontiguousarray(table[ids])).reshape(len(ids), self.forme[-1])

    def octets_mx(self) -> mx.array:
        """Les octets en mx.array uint8 (lignes, octets par ligne), pour les noyaux Metal."""
        if self.vue_mx is not None:
            return self.vue_mx.reshape(self.lignes, -1)
        return mx.array(self.brut.reshape(self.lignes, -1))


LIGNE_ARENE = 16384      # arène de plus de 2 Gio : lignes de 16 Kio (une dimension MLX ne dépasse pas 2³¹ − 1)


class AreneMlx(Arene):
    """Arène F-mlx : un mx.array uint8 évalué, et une vue NumPy modifiable sur la même mémoire (mémoire unifiée) ;
    ecrire passe par la vue, les poids pris dessus (poids_arene) sont des tranches de l'mx.array, donc sans copie.
    Au-delà de 2 Gio (lot G1 : experts lus sur le SSD, 14 Gio et plus), le tableau MLX a deux dimensions (lignes de
    LIGNE_ARENE octets) : un poids pris dessus doit alors commencer et finir sur une ligne."""

    def __init__(self, octets: int, ou: str):
        super().__init__(octets, ou)
        n = max(int(octets), 1)
        if n < (1 << 31) - 1:
            self.ligne = 0
            self.tab = mx.zeros((n,), dtype=mx.uint8)
        else:
            self.ligne = LIGNE_ARENE
            self.tab = mx.zeros((-(-n // LIGNE_ARENE), LIGNE_ARENE), dtype=mx.uint8)
        mx.eval(self.tab)
        self.vue = np.array(self.tab, copy=False).reshape(-1)


# ---------------------------------------------------------------------------------------------------------------
# Préparation

def _affine(p: PoidsMlx) -> tuple:
    """Format affine de MLX, sans perte, échelles et biais en float32 (activations float32) ; experts : axes remis."""
    codes, ech, biais, bits, groupe = vers_affine(p.nom_type, p.brut, p.lignes, p.forme[-1])
    if ech.dtype != f32:                                    # Q2_0 : d et −d en float16, exacts en float32
        ech, biais = ech.astype(f32), biais.astype(f32)
    tete = p.forme[:-1]
    return ("affine", codes.reshape(*tete, -1), ech.reshape(*tete, -1), biais.reshape(*tete, -1), bits, groupe)


def _dense32(p: PoidsMlx) -> tuple:
    return ("dense", mx.array(p.valeurs()))


DENSE_F16_MIN = 1 << 20      # processeur : au-delà de ce nombre de poids, valeurs décodées gardées en float16


def _dense_processeur(p: PoidsMlx) -> tuple:
    """Formats sans affine exact sur le processeur (Q6_K, Q2_K, IQ…) : valeurs de quants.decoder, en float32 pour
    les petits tenseurs, en float16 au-delà de DENSE_F16_MIN poids (décodées par paquets de lignes) : 2 octets par
    poids au lieu de 4 (un 8B en Q6_K : 16 Go au lieu de 32), écart ~3e-4 sur un produit. MLX recalcule en float32."""
    n = p.lignes * p.forme[-1]
    if n < DENSE_F16_MIN:
        return _dense32(p)
    if p.nom_type in ("F16", "BF16"):                      # exacts tels quels : relus sans décodage
        brut = p.brut.view(np.float16) if p.nom_type == "F16" else p.brut.view(np.uint16)
        a = mx.array(brut.reshape(p.forme))
        return ("dense", a if p.nom_type == "F16" else a.view(mx.bfloat16))
    table = p.brut.reshape(p.lignes, -1)
    valeurs = np.empty((p.lignes, p.forme[-1]), np.float16)
    pas = max(1, (1 << 22) // p.forme[-1])
    for a in range(0, p.lignes, pas):
        b = min(p.lignes, a + pas)
        valeurs[a:b] = decoder(p.nom_type, np.ascontiguousarray(table[a:b])).reshape(b - a, -1)
    return ("dense", mx.array(valeurs.reshape(p.forme)))


def _preparer(p: PoidsMlx, puce: bool) -> tuple:
    """Représentation de calcul de p, gardée (sauf zone d'arène sur le processeur : décodée à chaque fois)."""
    if p.prep is not None:
        return p.prep
    matrice = len(p.forme) == 2
    if puce:
        from ... import noyaux
        from . import noyaux_gpu
        if p.nom_type not in noyaux.FORMATS_GPU:
            prep = _dense32(p) if not p.variable else ("variable",)
        elif p.variable or not matrice:
            prep = ("natif", p.octets_mx())
        elif (p.nom_type in AFFINE_PUCE and p.lignes * p.forme[-1] < AFFINE_PUCE_MAX
              and p.nom_type not in noyaux_gpu.FORMATS_V2):
            prep = _affine(p)
        else:                                               # F32 compris : GEMV exact en génération
            prep = ("natif", p.octets_mx())
        if matrice and prep[0] != "variable":
            from ...poids import Lineaire
            sorties, entrees = p.forme
            if prep[0] == "affine":
                _, codes, ech, biais, bits, groupe = prep
                p.lineaire = Lineaire(affine=(codes, ech, biais), forme=(sorties, entrees), bits=bits, groupe=groupe)
            elif prep[0] == "natif":
                p.lineaire = Lineaire(brut=prep[1], nom_type=p.nom_type, forme=(sorties, entrees))
    elif p.variable:
        prep = ("variable",)
    elif p.nom_type in AFFINE_EXACT:
        prep = _affine(p)
    else:
        prep = _dense_processeur(p)
    if prep[0] != "variable":
        p.prep = prep
        if puce:
            # Calculée tout de suite (hors d'une trace, où mx.eval est interdit) : un tableau paresseux garderait le flux
            # MLX du fil qui l'a créé, et un jeton rejoué dans un autre fil (une requête du serveur) ne pourrait pas le
            # calculer (« There is no Stream(gpu, n) in current thread »).
            from .rejeu import EN_TRACE
            if not EN_TRACE[0]:
                mx.eval(*[a for a in prep[1:] if isinstance(a, mx.array)])
    return prep


def _tf32(x: mx.array) -> mx.array:
    """x avec 10 bits de mantisse (13 bits bas mis à zéro) : exactement représentable en TF32."""
    return (x.view(mx.uint32) & 0xFFFFE000).view(f32)


def produit32(a: mx.array, b: mx.array, puce: bool) -> mx.array:
    """a @ b en float32. Sur la puce du M5, MLX calcule les matmul float32 en TF32 (MLX_ENABLE_TF32, activé par
    défaut : écart relatif ~1e-3 dès quelques lignes) ; on y découpe chaque facteur en une partie TF32 exacte et un
    reste : a·b ≈ aₕ·bₕ + aₕ·(b − bₕ) + (a − aₕ)·bₕ, écart ~1e-6, pour trois produits. Sert aux produits par des
    tenseurs (matmul, lin et lin_id sans Poids) et à l'attention float32 explicite, pas aux poids GGUF."""
    if not puce:
        return a @ b
    ah, bh = _tf32(a), _tf32(b)
    return ah @ bh + (ah @ (b - bh) + (a - ah) @ bh)


def _dense_maintenant(p: PoidsMlx) -> mx.array:
    """Valeurs float32 actuelles (zone d'arène : relues dans la vue NumPy)."""
    return mx.array(p.valeurs())


# ---------------------------------------------------------------------------------------------------------------
# Produits

def lin(x: mx.array, w, biais, puce: bool) -> mx.array:
    """y = x · Wᵀ (+ biais) → float32 ; x (…, entrées)."""
    origine = x
    x = x.astype(f32)
    if isinstance(w, PoidsMlx):
        if len(w.forme) != 2 or x.shape[-1] != w.forme[1]:
            raise ValueError(f"lin : x {tuple(x.shape)} et W {w.forme} (sorties, entrées) incompatibles")
        prep = _preparer(w, puce)
        T = x.size // max(x.shape[-1], 1)
        if prep[0] == "natif" and T == 1 and v2_possible(w):
            from . import noyaux_gpu
            y = noyaux_gpu.gemv1(w.nom_type, x.reshape(1, -1), [prep[1]], [w.forme[0]], w.forme[1],
                                 None if biais is None else [biais])
            return y.reshape(*x.shape[:-1], w.forme[0])
        if prep[0] == "natif" and T > 1 and v2_possible(w):
            from . import noyaux_multi                      # lot M1 : 2 à NT_MULTI jetons, chaque ligne = gemv1
            if T <= noyaux_multi.NT_MULTI:
                y = noyaux_multi.gemvn(w.nom_type, x.reshape(T, -1), [prep[1]], [w.forme[0]], w.forme[1])
                y = y if biais is None else y + biais.astype(f32)
                return y.reshape(*x.shape[:-1], w.forme[0])
        if (IQ4XS_LIGNES and prep[0] == "natif" and w.nom_type == "IQ4_XS" and 1 < T and x.shape[-1] % 256 == 0
                and w.forme[1] == x.shape[-1]):
            from . import noyaux_multi                      # lot O3a : 2 à NT_MULTI jetons, chaque ligne = noyaux.gemv
            if T <= noyaux_multi.NT_MULTI:
                y = noyaux_multi.gemv_iq4xs(x.reshape(T, -1), prep[1], w.forme[0], w.forme[1])
                y = y if biais is None else y + biais.astype(f32)
                return y.reshape(*x.shape[:-1], w.forme[0])
        if prep[0] == "natif" and T > (NT_BLOCS_AFFINE if w.nom_type in AFFINE_PUCE else _nt_max()):
            # « natif » : sur la puce seulement
            if T <= NT_PAQUETS and w.lineaire is not None:
                n = _nt_max()
                x2 = x.reshape(T, x.shape[-1])
                y = mx.concatenate([w.lineaire(x2[a : a + n]) for a in range(0, T, n)], axis=0)
                y = y.reshape(*x.shape[:-1], w.forme[0])
            else:
                y = _prompt_f16(x, w, prep[1], origine)
        elif prep[0] == "affine" and puce and T > NT_PAQUETS and x.shape[-1] % 4 == 0:
            y = _prompt_affine(x, prep, w.forme[0], origine)
        elif w.lineaire is not None:
            y = w.lineaire(x)
        elif prep[0] == "affine":
            _, codes, ech, b, bits, groupe = prep
            y = mx.quantized_matmul(x, codes, ech, b, transpose=True, group_size=groupe, bits=bits)
        elif prep[0] == "dense":
            y = produit32(x, prep[1].T, puce)
        else:                                                    # zone d'arène sur le processeur
            y = produit32(x, _dense_maintenant(w).T, puce)
    else:
        if w.ndim != 2 or x.shape[-1] != w.shape[1]:
            raise ValueError(f"lin : x {tuple(x.shape)} et W {tuple(w.shape)} (sorties, entrées) incompatibles")
        y = produit32(x, w.astype(f32).T, puce)
    y = y.astype(f32)
    if biais is not None:
        y = y + biais.astype(f32)
    return y


IQ4XS_LIGNES = True          # lot O3a : IQ4_XS de 2 à 5 jetons par noyaux_multi.gemv_iq4xs (RL lignes par groupe SIMD)


def lignes_puce(w: PoidsMlx, ids: mx.array) -> mx.array:
    """get_rows d'un Poids sans rien lire sur l'hôte (jeton rejoué : les identifiants sont un tenseur de la puce) :
    lignes `ids` des octets du tenseur (mx.take), décodées par noyaux.dequantifier (valeurs float32 de ggml, bit à bit
    celles de quants.decoder) ; F32, F16 et BF16 relus tels quels → (n, largeur) float32."""
    from ... import noyaux
    from .rejeu import NonRejouable
    largeur = w.forme[-1]
    i = ids.reshape(-1).astype(mx.int32)
    if w.nom_type in ("F32", "F16", "BF16"):
        dt = {"F32": mx.float32, "F16": mx.float16, "BF16": mx.bfloat16}[w.nom_type]
        return mx.take(w.octets_mx().view(dt).reshape(w.lignes, largeur), i, axis=0).astype(f32)
    if w.nom_type not in noyaux.FORMATS_GPU or largeur % 16:
        raise NonRejouable(f"get_rows : format {w.nom_type} (largeur {largeur}) sans déquantification sur la puce")
    # Les octets calculés (vue_mx, ou une copie faite une fois) : la remise en forme se fait dans la trace, sans garder de
    # tableau paresseux d'un fil à l'autre.
    octets = w.vue_mx if w.vue_mx is not None else getattr(w, "_octets_puce", None)
    if octets is None:
        octets = w._octets_puce = mx.array(w.brut)
    lignes = mx.take(octets.reshape(w.lignes, -1), i, axis=0)
    return noyaux.dequantifier(w.nom_type, lignes, int(i.shape[0]), largeur, f32)


def _nt_max() -> int:
    from ... import noyaux
    return noyaux.NT_MAX


def v2_possible(w) -> bool:
    """Matrice sur la puce lisible par les GEMV de génération de noyaux_gpu (gemv1, gemv1_porte_haut)."""
    from . import noyaux_gpu
    return (isinstance(w, PoidsMlx) and len(w.forme) == 2 and w.nom_type in noyaux_gpu.FORMATS_V2
            and w.prep is not None and w.prep[0] == "natif" and w.forme[1] % 32 == 0)


def lin_groupe(x: mx.array, poids: Sequence, biais: Sequence, repli) -> list:
    """Plusieurs projections de la même entrée (q, k, v) : en génération (un jeton), celles de même format lisible par
    noyaux_gpu.gemv1 sont lues dans un seul lancement (jusqu'à 3) ; les autres, et tout le reste, par repli."""
    from . import noyaux_gpu
    for w in poids:
        if isinstance(w, PoidsMlx):
            _preparer(w, True)
    T = x.size // max(x.shape[-1], 1)
    if T != 1:
        from . import noyaux_multi                          # lot M1 : 2 à NT_MULTI jetons, chaque ligne = gemv1
        if T > noyaux_multi.NT_MULTI:
            return repli(x, poids, biais)
    sorties: list = [None] * len(poids)
    par_format: dict = {}
    for i, w in enumerate(poids):
        if v2_possible(w) and w.forme[1] == x.shape[-1]:
            par_format.setdefault(w.nom_type, []).append(i)
    for fmt, indices in par_format.items():
        bs = [biais[i] for i in indices]
        if any(b is None for b in bs) and not all(b is None for b in bs):
            continue
        for a in range(0, len(indices), 3):
            lot = indices[a : a + 3]
            ws = [poids[i] for i in lot]
            tailles = [w.forme[0] for w in ws]
            if T == 1:
                y = noyaux_gpu.gemv1(fmt, x.reshape(1, -1).astype(f32), [w.prep[1] for w in ws], tailles,
                                     x.shape[-1], None if bs[0] is None else [biais[i].astype(f32) for i in lot])
            else:
                y = noyaux_multi.gemvn(fmt, x.reshape(T, -1).astype(f32), [w.prep[1] for w in ws], tailles,
                                       x.shape[-1])
                if bs[0] is not None:
                    y = y + mx.concatenate([biais[i].astype(f32) for i in lot])
            debut = 0
            for i, n in zip(lot, tailles):
                sorties[i] = y[:, debut : debut + n].reshape(*x.shape[:-1], n)
                debut += n
    reste = [i for i, s in enumerate(sorties) if s is None]
    if reste:
        autres = repli(x, [poids[i] for i in reste], [biais[i] for i in reste])
        for i, s in zip(reste, autres):
            sorties[i] = s
    return sorties


NORME_FUSIONNEE = True       # norme_lin_groupe et norme_porte_haut : RMSNorm calculée dans le GEMV d'un jeton (lot O2)


def norme_lin_groupe(x: mx.array, wn, eps: float, poids: Sequence, biais: Sequence, repli) -> list:
    """lin(rms_norm(x, wn, eps), poids[i], biais[i]) pour chaque i : en génération (un jeton), un lancement par format
    (noyaux_gpu.gemv1_norme : la norme est calculée dans le GEMV) ; sinon repli(x, wn, eps, poids, biais)."""
    from . import noyaux_gpu
    for w in poids:
        if isinstance(w, PoidsMlx):
            _preparer(w, True)
    T = x.size // max(x.shape[-1], 1)
    K = x.shape[-1]
    if (not NORME_FUSIONNEE or T != 1 or not isinstance(wn, mx.array) or tuple(wn.shape) != (K,)
            or not all(v2_possible(w) and w.forme[1] == K and noyaux_gpu.norme_possible(w.nom_type, K) for w in poids)):
        return repli(x, wn, eps, poids, biais)
    if any(b is None for b in biais) and not all(b is None for b in biais):
        return repli(x, wn, eps, poids, biais)
    sorties: list = [None] * len(poids)
    par_format: dict = {}
    for i, w in enumerate(poids):
        par_format.setdefault(w.nom_type, []).append(i)
    for fmt, indices in par_format.items():
        for a in range(0, len(indices), 3):
            lot = indices[a : a + 3]
            tailles = [poids[i].forme[0] for i in lot]
            y = noyaux_gpu.gemv1_norme(fmt, x.reshape(1, K).astype(f32), wn, eps, [poids[i].prep[1] for i in lot],
                                       tailles, K, None if biais[lot[0]] is None else [biais[i] for i in lot])
            debut = 0
            for i, n in zip(lot, tailles):
                sorties[i] = y[:, debut : debut + n].reshape(*x.shape[:-1], n)
                debut += n
    return sorties


def norme_porte_haut(x: mx.array, wn, eps: float, porte, haut, activation: str, repli):
    """act(porte·n) ⊙ (haut·n), n = rms_norm(x, wn, eps) : en génération, un seul noyau qui calcule aussi la norme
    (noyaux_gpu.gemv1_porte_haut_norme) ; sinon repli(x, wn, eps, porte, haut, activation)."""
    from . import noyaux_gpu
    for w in (porte, haut):
        if isinstance(w, PoidsMlx):
            _preparer(w, True)
    T = x.size // max(x.shape[-1], 1)
    K = x.shape[-1]
    if (NORME_FUSIONNEE and T == 1 and isinstance(wn, mx.array) and tuple(wn.shape) == (K,) and v2_possible(porte)
            and v2_possible(haut)
            and porte.nom_type == haut.nom_type and porte.forme == haut.forme and porte.forme[1] == K
            and noyaux_gpu.norme_possible(porte.nom_type, K)):
        h = noyaux_gpu.gemv1_porte_haut_norme(porte.nom_type, x.reshape(1, K).astype(f32), wn, eps, porte.prep[1],
                                              haut.prep[1], porte.forme[0], K, activation)
        return h.reshape(*x.shape[:-1], porte.forme[0])
    return repli(x, wn, eps, porte, haut, activation)


PORTE_HAUT_MIXTE = True      # lot O3a : porte et haut de formats différents (ou IQ4_XS) en un noyau, 1 à 5 jetons


def _mixte_possible(porte, haut, colonnes: int) -> bool:
    """Porte et haut lisibles par noyaux_multi.porte_haut_mixte, et pas déjà par gemv1_porte_haut (même format v2)."""
    from . import noyaux_multi
    if not all(isinstance(w, PoidsMlx) and len(w.forme) == 2 and w.prep is not None and w.prep[0] == "natif"
               for w in (porte, haut)):
        return False
    if porte.forme != haut.forme or porte.forme[1] != colonnes:
        return False
    if porte.nom_type == haut.nom_type and v2_possible(porte):
        return False
    return noyaux_multi.mixte_possible(porte.nom_type, haut.nom_type, colonnes)


def porte_haut(x: mx.array, porte, haut, activation: str, repli):
    """act(porte·x) ⊙ (haut·x) : en génération (un jeton), un seul noyau (noyaux_gpu.gemv1_porte_haut) si porte et
    haut sont de même format lisible par ce noyau ; sinon repli."""
    from . import noyaux_gpu
    for w in (porte, haut):
        if isinstance(w, PoidsMlx):
            _preparer(w, True)
    T = x.size // max(x.shape[-1], 1)
    if (T == 1 and v2_possible(porte) and v2_possible(haut) and porte.nom_type == haut.nom_type
            and porte.forme == haut.forme and porte.forme[1] == x.shape[-1]):
        h = noyaux_gpu.gemv1_porte_haut(porte.nom_type, x.reshape(1, -1).astype(f32), porte.prep[1], haut.prep[1],
                                        porte.forme[0], porte.forme[1], activation)
        return h.reshape(*x.shape[:-1], porte.forme[0])
    if (T > 1 and v2_possible(porte) and v2_possible(haut) and porte.nom_type == haut.nom_type
            and porte.forme == haut.forme and porte.forme[1] == x.shape[-1]):
        from . import noyaux_multi                          # lot M1 : 2 à NT_MULTI jetons, chaque ligne = gemv1
        if T <= noyaux_multi.NT_MULTI:
            h = noyaux_multi.gemvn_porte_haut(porte.nom_type, x.reshape(T, -1).astype(f32), porte.prep[1],
                                              haut.prep[1], porte.forme[0], porte.forme[1], activation)
            return h.reshape(*x.shape[:-1], porte.forme[0])
    if PORTE_HAUT_MIXTE and 1 <= T and _mixte_possible(porte, haut, x.shape[-1]):
        # Lot O3a : porte et haut de formats différents (ou IQ4_XS), 1 à NT_MULTI jetons : un seul noyau jusqu'à
        # MIXTE_T_MAX jetons ; au-delà, chacun son meilleur noyau, puis act(g)·u par la même expression
        from . import noyaux_multi
        if T <= noyaux_multi.MIXTE_T_MAX:
            h = noyaux_multi.porte_haut_mixte(porte.nom_type, haut.nom_type, x.reshape(T, -1).astype(f32),
                                              porte.prep[1], haut.prep[1], porte.forme[0], porte.forme[1], activation)
            return h.reshape(*x.shape[:-1], porte.forme[0])
        if T <= noyaux_multi.NT_MULTI:
            x2 = x.reshape(T, -1).astype(f32)
            h = noyaux_multi.activation_produit(lin(x2, porte, None, True), lin(x2, haut, None, True), activation)
            return h.reshape(*x.shape[:-1], porte.forme[0])
    if (T > NT_PAQUETS and all(isinstance(w, PoidsMlx) and w.prep is not None and w.prep[0] == "natif"
                               and len(w.forme) == 2 for w in (porte, haut))
            and porte.forme == haut.forme and porte.forme[1] == x.shape[-1] and x.shape[-1] % 4 == 0
            and porte.forme[0] % 4 == 0):
        # Lecture d'un prompt : les deux produits float16, puis porte_haut16 rend directement l'entrée float16 du
        # produit suivant ; elle est gardée comme conversion de h (_DERNIERE_ECHELLE) : lin(h, bas) la reprend. h
        # lui-même (float32 exact) n'est calculé que si un autre calcul le lit.
        sorties, entrees = porte.forme
        x2 = x.reshape(-1, entrees)
        x16, s = _activations16(x2, x)
        g16, u16 = _produit16(x16, porte, porte.prep[1]), _produit16(x16, haut, haut.prep[1])
        h16, sh = noyaux_gpu.porte_haut16(g16, u16, s, activation)
        h = _act_exacte(activation)(g16, u16, s).reshape(*x.shape[:-1], sorties)
        d = _DERNIERE_ECHELLE
        d[0], d[1], d[2] = h, h16, sh
        return h
    return repli(x, porte, haut, activation)


# Activations d'un prompt en float16 (noyaux_gpu.echelle_f16) : la dernière conversion est gardée, car les projections
# d'une couche lisent souvent la même entrée (q, k et v ; porte et haut ; porte et haut des experts). L'entrée est
# comparée par identité (un mx.array ne change pas) et gardée en référence : pas de confusion possible.
_DERNIERE_ECHELLE: list = [None, None, None]


def _activations16(x2: mx.array, origine=None) -> tuple[mx.array, mx.array]:
    """(x2 / s en float16, s) pour x2 (lignes, K) float32 ; origine : le tableau reçu par lin ou lin_id (avant les
    remises en forme), pour reconnaître une entrée déjà convertie."""
    from . import noyaux_gpu
    cle = x2 if origine is None else origine
    d = _DERNIERE_ECHELLE
    if d[0] is cle and d[1].shape == x2.shape:
        return d[1], d[2]
    x16, s = noyaux_gpu.echelle_f16(x2)
    d[0], d[1], d[2] = cle, x16, s
    return x16, s


def _oublier_activations() -> None:
    _DERNIERE_ECHELLE[0] = _DERNIERE_ECHELLE[1] = _DERNIERE_ECHELLE[2] = None


def _remettre(y16: mx.array, s: mx.array) -> mx.array:
    return y16.astype(f32) * s


_remettre_fusionne = mx.compile(_remettre, shapeless=True)


def _poids16(w: PoidsMlx, brut: mx.array, masque: mx.array | None = None, par_matrice: int = 0):
    """Poids d'un produit de prompt en float16 : ("affine", codes, échelles, biais, bits) pour les formats de
    noyaux_gpu.AFFINES16 (groupes de 32), sinon ("dense", W float16) déquantifiée par noyaux.dequantifier."""
    from ... import noyaux
    from . import noyaux_gpu
    lignes, entrees = w.lignes, w.forme[-1]
    if w.nom_type in noyaux_gpu.AFFINES16 and entrees % 32 == 0:
        return ("affine",) + noyaux_gpu.vers_affine16(w.nom_type, brut.reshape(lignes, -1), lignes, entrees, masque,
                                                      par_matrice)
    return ("dense", noyaux.dequantifier(w.nom_type, brut.reshape(lignes, -1), lignes, entrees, mx.float16))


def _produit16(x16: mx.array, w: PoidsMlx, brut: mx.array) -> mx.array:
    """x16 (T, entrées) float16 par les poids de w (blocs GGUF) en float16 (_poids16) → (T, sorties) float16."""
    p = _poids16(w, brut)
    if p[0] == "affine":
        _, codes, ech, bia, bits = p
        return mx.quantized_matmul(x16, codes, ech, bia, transpose=True, group_size=32, bits=bits)
    return x16 @ p[1].T


def _act_exacte(nom: str):
    """h = act(g·s) ⊙ (u·s) en float32, fusionné par mx.compile : la sortie de porte_haut en lecture de prompt,
    calculée seulement si un autre calcul que le produit suivant la lit."""
    if nom not in _ACTS_EXACTES:
        def f(g, u, s):
            return activation(nom, g.astype(f32) * s) * (u.astype(f32) * s)
        _ACTS_EXACTES[nom] = mx.compile(f, shapeless=True)
    return _ACTS_EXACTES[nom]


_ACTS_EXACTES: dict = {}


def _prompt_f16(x: mx.array, w: PoidsMlx, brut: mx.array, origine=None) -> mx.array:
    """Lecture d'un prompt, blocs GGUF (puce) : activations en float16 ramenées à |x| < 1 par ligne (puissance de deux,
    noyaux_gpu.echelle_f16 : pas de débordement), poids au format affine de MLX en float16 (Q4_K, Q4_0, Q8_0… :
    mx.quantized_matmul) ou déquantifiés en float16 (Q6_K, IQ… : produit float16), facteur remis en float32 après le
    produit. Mesuré sur le M5 (27/11/2026, 18 944 × 3 584, 1 024 jetons) : Q4_K 13,6 ms avant (déquantification
    float16 + cinq passes MLX sur les activations) ; le produit float16 seul en prend 9,5."""
    sorties, entrees = w.forme
    x16, s = _activations16(x.reshape(-1, entrees), origine)
    return _remettre_fusionne(_produit16(x16, w, brut), s).reshape(*x.shape[:-1], sorties)


def _prompt_affine(x: mx.array, prep: tuple, sorties: int, origine=None) -> mx.array:
    """Lecture d'un prompt, matrice gardée en affine exact (échelles float32, petites matrices) : le même produit en
    float16 (échelles et biais arrondis en float16 le temps du calcul ; float32 : 8,9 TFLOPS au lieu de 15)."""
    _, codes, ech, b, bits, groupe = prep
    entrees = x.shape[-1]
    x16, s = _activations16(x.reshape(-1, entrees), origine)
    y16 = mx.quantized_matmul(x16, codes, ech.astype(mx.float16), b.astype(mx.float16), transpose=True,
                              group_size=groupe, bits=bits)
    return _remettre_fusionne(y16, s).reshape(*x.shape[:-1], sorties)


def _trier(x4: mx.array, ids: mx.array, n: int):
    """Paires (jeton, choix) triées par expert : x (T·k, 1, entrées), ids triés, ordre inverse (blocs/moe.py)."""
    T, k = ids.shape
    plats = ids.reshape(-1)
    ordre = mx.argsort(plats)
    inverse = mx.argsort(ordre)
    lignes = x4.reshape(T * n, 1, x4.shape[-1])
    return lignes[ordre // k if n == 1 else ordre], plats[ordre], inverse


def _gather(x4: mx.array, ids: mx.array, n: int, produit) -> mx.array:
    """produit(x, rhs_indices=…, sorted_indices=…) sur x4 (T, n, 1, entrées) et ids (T, k), avec tri par expert
    au-delà de SEUIL_TRI paires → (T, k, sorties) float32."""
    T, k = ids.shape
    if T * k >= SEUIL_TRI:
        xs, tries, inverse = _trier(x4, ids, n)
        y = produit(xs, rhs_indices=tries, sorted_indices=True)            # (T·k, 1, sorties)
        return y[inverse].reshape(T, k, -1).astype(f32)
    return produit(x4, rhs_indices=ids).reshape(T, k, -1).astype(f32)


def lin_id(x: mx.array, w, ids: mx.array, puce: bool) -> mx.array:
    """y[t, r] = W[ids[t, r]] · x[t, r si n = k, sinon 0] → (T, k, sorties) float32."""
    origine = x
    x = x.astype(f32)
    if x.ndim != 3 or ids.ndim != 2 or x.shape[0] != ids.shape[0]:
        raise ValueError(f"lin_id : x {tuple(x.shape)}, ids {tuple(ids.shape)} incompatibles")
    T, n, entrees = x.shape
    k = ids.shape[1]
    forme_w = w.forme if isinstance(w, PoidsMlx) else tuple(w.shape)
    if len(forme_w) != 3 or n not in (1, k) or entrees != forme_w[2]:
        raise ValueError(f"lin_id : x {tuple(x.shape)} pour w {forme_w} et {k} choix par ligne")
    ids = ids.astype(mx.uint32)
    x4 = x.reshape(T, n, 1, entrees)
    if not isinstance(w, PoidsMlx):
        Wt = mx.swapaxes(w.astype(f32), -1, -2)
        return _gather(x4, ids, n, lambda a, **o: mx.gather_mm(a, Wt, **o))
    prep = _preparer(w, puce)
    if prep[0] == "affine":
        _, codes, ech, b, bits, groupe = prep
        return _gather(x4, ids, n, lambda a, **o: mx.gather_qmm(a, codes, ech, b, transpose=True, group_size=groupe,
                                                               bits=bits, **o))
    if prep[0] == "natif":
        from ... import noyaux
        from . import noyaux_gpu
        E, sorties, _ = w.forme
        if T <= noyaux.NT_MAX:
            y = noyaux_gpu.gemv_experts(w.nom_type, x.reshape(T * n, entrees), prep[1], ids.astype(mx.int32),
                                        sorties, entrees, n == 1)
            return y.reshape(T, k, sorties)
        # Lecture du prompt : activations en float16 ramenées à |x| < 1 par ligne (aucun débordement, même avec les
        # grandes activations de Gemma), facteur remis en float32 après le produit ; experts au format affine float16
        # (mx.gather_qmm, paires triées par expert), SEULS ceux que le routage a choisis étant convertis (masque fait
        # sur la puce, sans attendre les ids) ; formats sans affine : experts déquantifiés en float16, gather_mm.
        x16, s = _activations16(x.reshape(T * n, entrees), origine)
        x16 = x16.reshape(T, n, 1, entrees)
        if w.nom_type in noyaux_gpu.AFFINES16 and entrees % 32 == 0:
            masque = mx.zeros((E,), dtype=mx.uint32).at[ids.reshape(-1)].add(mx.array(1, dtype=mx.uint32))
            _, codes, ech, bia, bits = _poids16(w, prep[1], masque, sorties)
            codes, ech, bia = (a.reshape(E, sorties, -1) for a in (codes, ech, bia))
            y = _gather(x16, ids, n, lambda a, **o: mx.gather_qmm(a, codes, ech, bia, transpose=True, group_size=32,
                                                                   bits=bits, **o))
        else:
            W = noyaux.dequantifier(w.nom_type, prep[1], E * sorties, entrees, mx.float16).reshape(E, sorties, entrees)
            Wt = mx.swapaxes(W, -1, -2)
            y = _gather(x16, ids, n, lambda a, **o: mx.gather_mm(a, Wt, **o))
        return y * s.reshape(T, n, 1)
    W = prep[1] if prep[0] == "dense" else _dense_maintenant(w)
    if W.dtype in (mx.float16, mx.bfloat16) and T * k <= forme_w[0]:
        # experts float16 (processeur) : seulement les experts choisis, recopiés en float32 (pas tout le tenseur)
        Ws = mx.take(W, ids.reshape(-1), axis=0).astype(f32)                       # (T·k, sorties, entrées)
        xr = mx.broadcast_to(x4, (T, k, 1, entrees)) if n == 1 else x4
        return (xr.reshape(T * k, 1, entrees) @ mx.swapaxes(Ws, -1, -2)).reshape(T, k, -1)
    Wt = mx.swapaxes(W, -1, -2)
    return _gather(x4, ids, n, lambda a, **o: mx.gather_mm(a, Wt, **o))


def _gather16(xs: mx.array, w: PoidsMlx, masque: mx.array, tries: mx.array) -> mx.array:
    """xs (P, 1, entrées) float16, paires triées par expert (tries) → (P, 1, sorties) float16 : experts au format
    affine float16 (seulement ceux du masque) et mx.gather_qmm, ou déquantifiés en float16 et mx.gather_mm."""
    from ... import noyaux
    from . import noyaux_gpu
    E, sorties, entrees = w.forme
    if w.nom_type in noyaux_gpu.AFFINES16 and entrees % 32 == 0:
        _, codes, ech, bia, bits = _poids16(w, w.prep[1], masque, sorties)
        codes, ech, bia = (a.reshape(E, sorties, -1) for a in (codes, ech, bia))
        return mx.gather_qmm(xs, codes, ech, bia, transpose=True, group_size=32, bits=bits, rhs_indices=tries,
                             sorted_indices=True)
    W = noyaux.dequantifier(w.nom_type, w.prep[1], E * sorties, entrees, mx.float16).reshape(E, sorties, entrees)
    return mx.gather_mm(xs, mx.swapaxes(W, -1, -2), rhs_indices=tries, sorted_indices=True)


def moe_prompt_possible(porte, haut, bas, D: int, fusionnes: bool) -> bool:
    ws = (porte, bas) if fusionnes else (porte, haut, bas)
    if not all(isinstance(w, PoidsMlx) and len(w.forme) == 3 for w in ws):
        return False
    if any(_preparer(w, True)[0] != "natif" for w in ws):
        return False
    E, F2, D_ = porte.forme
    F = F2 // 2 if fusionnes else F2
    return D_ == D and bas.forme == (E, D, F) and D % 4 == 0 and F % 4 == 0 and (fusionnes or haut.forme == porte.forme)


def moe_prompt(x: mx.array, porte, haut, bas, ids: mx.array, poids: mx.array, activation_: str,
               fusionnes: bool = False, situ: tuple[float, float] | None = None) -> mx.array:
    """Experts routés en lecture de prompt sur la puce (T > NT_MAX), contrat de moe (fusionnes : porte et haut dans
    `porte`, (E, 2F, D), la porte d'abord ; haut ignoré). Les paires (jeton, expert) sont triées UNE fois ; porte et
    haut (gather_qmm), puis activation et mise en float16 pour le bas en un noyau (porte_haut16), bas (gather_qmm) sur
    les mêmes paires triées, et somme pondérée par jeton en un noyau (combiner_experts) : rien n'est remis dans l'ordre
    ni écrit en float32 entre les deux produits. Seuls les experts choisis sont convertis (masque fait sur la puce).
    Mesuré sur le M5 (27/11/2026, Gemma 4 26B, couche 0, 2 300 jetons) : un lin_id porte-haut 37,5 ms, dont 13 de
    gather_qmm ; le reste était tris, remises en ordre et passes float32 sur (T·k, …)."""
    from . import noyaux_gpu
    T, D = x.shape
    k = ids.shape[1]
    E = porte.forme[0]
    plats = ids.reshape(-1).astype(mx.uint32)
    ordre = mx.argsort(plats)
    tries = plats[ordre]
    inverse = mx.argsort(ordre)
    jetons = ordre // k
    masque = mx.zeros((E,), dtype=mx.uint32).at[plats].add(mx.array(1, dtype=mx.uint32))
    x16, s = _activations16(x, x)
    xs = x16[jetons][:, None, :]                                                     # (T·k, 1, D) triées
    if fusionnes:
        gu = _gather16(xs, porte, masque, tries).reshape(T * k, -1)                 # (T·k, 2F)
        h16, sh = noyaux_gpu.porte_haut16(gu, None, s[jetons], activation_, situ)
    else:
        g = _gather16(xs, porte, masque, tries).reshape(T * k, -1)
        u = _gather16(xs, haut, masque, tries).reshape(T * k, -1)
        h16, sh = noyaux_gpu.porte_haut16(g, u, s[jetons], activation_, situ)
    y16 = _gather16(h16[:, None, :], bas, masque, tries).reshape(T * k, D)
    return noyaux_gpu.combiner_experts(y16, sh, poids, inverse)


def activation(nom: str, z: mx.array) -> mx.array:
    if nom == "silu":
        return z * mx.sigmoid(z)
    if nom == "gelu":
        return 0.5 * z * (1.0 + mx.tanh(0.7978845608028654 * (z + 0.044715 * (z * z * z))))
    if nom == "gelu_erf":
        return 0.5 * z * (1.0 + mx.erf(z * 0.7071067811865476))
    raise ValueError(f"activation {nom!r} inconnue ({', '.join(ACTIVATIONS_MOE)})")


def moe(x: mx.array, experts, ids: mx.array, poids: mx.array, activation_: str, puce: bool) -> mx.array:
    """Experts routés : y[t] = Σ_r poids[t, r] · down_e(act(gate_e · x_t) ⊙ up_e · x_t) → (T, D) float32."""
    if activation_ not in ACTIVATIONS_MOE:
        raise ValueError(f"activation {activation_!r} inconnue ({', '.join(ACTIVATIONS_MOE)})")
    gate, up, down = experts
    x = x.astype(f32)
    T, D = x.shape
    k = ids.shape[1]
    fg = gate.forme if isinstance(gate, PoidsMlx) else tuple(gate.shape)
    fu = up.forme if isinstance(up, PoidsMlx) else tuple(up.shape)
    fd = down.forme if isinstance(down, PoidsMlx) else tuple(down.shape)
    if len(fg) != 3 or fu != fg or fd != (fg[0], fg[2], fg[1]) or fg[2] != D or tuple(ids.shape) != tuple(poids.shape):
        raise ValueError(f"moe : x {tuple(x.shape)}, gate {fg}, up {fu}, down {fd}, ids {tuple(ids.shape)}, "
                         f"poids {tuple(poids.shape)}")
    if puce and all(isinstance(p, PoidsMlx) for p in experts):
        from ... import noyaux
        preps = [_preparer(p, True) for p in experts]
        if T <= noyaux.NT_MAX and all(p[0] == "natif" for p in preps):
            from . import noyaux_gpu
            return noyaux_gpu.moe_natif(x, preps[0][1], preps[1][1], preps[2][1],
                                        (gate.nom_type, up.nom_type, down.nom_type), ids.astype(mx.int32),
                                        poids.astype(f32), D, fg[1], activation_)
        if T > noyaux.NT_MAX and moe_prompt_possible(gate, up, down, D, False):
            return moe_prompt(x, gate, up, down, ids, poids.astype(f32), activation_)
    x3 = x.reshape(T, 1, D)
    g = lin_id(x3, gate, ids, puce)                                       # (T, k, F)
    u = lin_id(x3, up, ids, puce)
    h = activation(activation_, g) * u
    y = lin_id(h, down, ids, puce)                                        # (T, k, D)
    return (y * poids.astype(f32).reshape(T, k, 1)).sum(axis=1)


# ---------------------------------------------------------------------------------------------------------------
# Construction

def depuis_octets(octets, nom_type: str, forme: Sequence[int], nom: str = "") -> PoidsMlx:
    if nom_type not in DECODEURS:
        raise ValueError(f"format {nom_type} : pas de décodeur dans quants.py")
    brut = octets.reshape(-1).view(np.uint8) if isinstance(octets, np.ndarray) else np.frombuffer(octets, np.uint8)
    attendu = octets_attendus(nom_type, forme)
    if brut.size != attendu:
        raise ValueError(f"{nom or nom_type} : {brut.size} octets pour la forme {tuple(forme)}, {attendu} attendus")
    return PoidsMlx(brut, nom_type, forme, nom)


LECTURE_DIRECTE_MIN = 1 << 16      # octets : en dessous (normes, petits vecteurs), la projection du fichier suffit


def lire_fichier(chemin, decalage: int, taille: int) -> mx.array:
    """Les `taille` octets du fichier à partir de `decalage`, lus DANS un mx.array uint8 (mémoire unifiée : vue NumPy
    modifiable sur sa mémoire, comme les arènes) : une seule copie en mémoire, celle que lisent les noyaux. Lecture
    sans cache de fichiers (F_NOCACHE) : les pages lues ne restent pas en plus dans le cache du système."""
    import fcntl
    import os
    tab = mx.zeros((max(int(taille), 1),), dtype=mx.uint8)
    mx.eval(tab)
    vue = memoryview(np.array(tab, copy=False)).cast("B")
    fd = os.open(chemin, os.O_RDONLY)
    try:
        if hasattr(fcntl, "F_NOCACHE"):
            try:
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            except OSError:
                pass
        lu = 0
        while lu < taille:
            n = os.preadv(fd, [vue[lu : min(taille, lu + (1 << 30))]], decalage + lu)
            if n <= 0:
                raise ValueError(f"{chemin} : fichier tronqué ({lu} octets lus sur {taille} à partir de {decalage})")
            lu += n
    finally:
        os.close(fd)
    return tab


def depuis_fichier(chemin, decalage: int, taille: int, nom_type: str, forme: Sequence[int], nom: str = "") -> PoidsMlx:
    """Un Poids dont les octets sont lus du fichier dans la mémoire MLX (lire_fichier) : brut est une vue NumPy sur ce
    mx.array (dense, get_rows), vue_mx le mx.array lui-même (noyaux, sans copie à la préparation)."""
    if nom_type not in DECODEURS:
        raise ValueError(f"format {nom_type} : pas de décodeur dans quants.py")
    attendu = octets_attendus(nom_type, forme)
    if taille != attendu:
        raise ValueError(f"{nom or nom_type} : {taille} octets pour la forme {tuple(forme)}, {attendu} attendus")
    tab = lire_fichier(chemin, decalage, taille)
    return PoidsMlx(np.array(tab, copy=False), nom_type, forme, nom, vue_mx=tab)


def depuis_arene(arene: AreneMlx, decalage: int, nom_type: str, forme: Sequence[int], nom: str = "") -> PoidsMlx:
    taille = octets_attendus(nom_type, forme)
    if decalage < 0 or decalage + taille > arene.octets:
        raise ValueError(f"poids_arene : [{decalage}, {decalage + taille}) hors de l'arène de {arene.octets} octets")
    if nom_type not in DECODEURS:
        raise ValueError(f"format {nom_type} : pas de décodeur dans quants.py")
    R = getattr(arene, "ligne", 0)
    if not R:
        vue_mx = arene.tab[decalage : decalage + taille]
    elif decalage % R or taille % R:
        raise ValueError(f"poids_arene : arène de plus de 2 Gio : décalage ({decalage}) et taille ({taille}) doivent "
                         f"être des multiples de {R} octets")
    else:
        vue_mx = arene.tab[decalage // R : (decalage + taille) // R]
    # Calculée tout de suite (une vue sur l'arène, sans copie) : une tranche paresseuse garderait le flux MLX du fil qui
    # l'a créée, et le fil d'une requête du serveur ne pourrait pas la calculer (« There is no Stream(gpu, n) in current
    # thread »)
    from .rejeu import EN_TRACE
    if not EN_TRACE[0]:
        mx.eval(vue_mx)
    return PoidsMlx(arene.vue[decalage : decalage + taille], nom_type, forme, nom, variable=True, vue_mx=vue_mx)
