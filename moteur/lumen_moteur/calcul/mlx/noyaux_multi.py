# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-mlx, sur la puce : produits et attention des PETITES passes (2 à NT_MULTI jetons), calculés ligne par ligne
EXACTEMENT comme ceux d'un jeton (noyaux_gpu.gemv1, gemv1_porte_haut, attention1). Lot M1 de docs/multiplateforme.md :
la vérification d'un brouillon MTP lit n + 1 jetons en une passe ; pour que la sortie soit identique avec et sans MTP,
chaque ligne de cette passe doit donner, au bit près, ce qu'aurait donné la passe d'un jeton. Et pour que le MTP
rapporte, les poids ne doivent être lus qu'UNE fois pour les n + 1 jetons (passe limitée par la lecture des poids).

  gemvn(type, x, [W…], sorties, colonnes)        x (T, K) → (T, Σ sorties) : le corps de gemv1 (mêmes « parts » de
                                                 blocs, mêmes chargeurs, même ordre des sommes par fil, même
                                                 simd_sum), répété pour les T lignes de x avec les mêmes octets de
                                                 poids ; jusqu'à 3 matrices de même format et de même entrée
  gemvn_porte_haut(type, x, porte, haut, …)      le corps de gemv1_porte_haut, T lignes : act(porte·x) ⊙ (haut·x)
  attention_lignes(q, k, v, echelle)             q (T, H, D), cache (n, Hkv, D) float16 : attention1 pour chaque ligne
                                                 t, sur les n − T + t + 1 premières clés (masque causal aligné en bas)

Les chargeurs de formats (_PARTS_V2, _ENTETE_V2) et l'activation (_ACTIVATIONS) sont LUS dans noyaux_gpu, jamais
copiés : un changement là-bas s'applique ici aussi. Le corps des boucles, lui, doit rester celui de gemv1 :
tests/test_mtp_puce.py compare les deux au bit près, pour chaque format (créneau puce).
Pas de biais dans le noyau : y + b ensuite est la même addition float32 que celle de gemv1 (s += b).
"""
from __future__ import annotations

import mlx.core as mx

from . import noyaux_gpu as G

NT_MULTI = 5                 # jetons au plus (MTP : 1 + 4 jetons de brouillon)

# Corps de gemv1 (noyaux_gpu._SOURCE_GEMV1), T lignes de x : acc[t][r] reçoit, dans le même ordre, les mêmes produit()
# que l'acc[r] de gemv1 pour la ligne t.
_SOURCE_GEMVN = """
    const uint fil = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    uint m = 0, l0 = g * RL;
    if (NM > 1 && g >= G0) {
        m = 1; l0 = (g - G0) * RL;
        if (NM > 2 && g >= G0 + G1) { m = 2; l0 = (g - G0 - G1) * RL; }
    }
    const uint Sm = m == 0 ? S0 : (m == 1 ? S1 : S2);
    if (l0 >= Sm) return;
    device const uchar* W = m == 0 ? w0 : (m == 1 ? w1 : w2);
    constexpr uint NB = K / POIDS_B, RB = NB * OCTETS_B;
    float acc[NT][RL];
    for (int t = 0; t < NT; t++)
        for (int r = 0; r < RL; r++) acc[t][r] = 0.0f;
    for (uint u = fil; u < NB * PARTS; u += 32) {
        const uint b = u / PARTS, p = u % PARTS;
        for (int t = 0; t < NT; t++) {
            Morceau mo;
            charger_x(x + t * K, b, p, mo);
            for (int r = 0; r < RL; r++)
                if (l0 + r < Sm) acc[t][r] += produit(W + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
        }
    }
    const uint base = m == 0 ? 0u : (m == 1 ? S0 : S0 + S1);
    constexpr uint ST = S0 + S1 + S2;
    for (int t = 0; t < NT; t++)
        for (int r = 0; r < RL; r++) {
            const float s = simd_sum(acc[t][r]);
            if (fil == 0 && l0 + r < Sm) y[t * ST + base + l0 + r] = s;
        }
"""

# Corps de gemv1_porte_haut (noyaux_gpu._SOURCE_PORTE_HAUT1), T lignes de x.
_SOURCE_PORTE_HAUTN = """
    const uint fil = thread_index_in_simdgroup;
    const uint l0 = (threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup) * RL;
    if (l0 >= S0) return;
    constexpr uint NB = K / POIDS_B, RB = NB * OCTETS_B;
    float ag[NT][RL], au[NT][RL];
    for (int t = 0; t < NT; t++)
        for (int r = 0; r < RL; r++) { ag[t][r] = 0.0f; au[t][r] = 0.0f; }
    for (uint u = fil; u < NB * PARTS; u += 32) {
        const uint b = u / PARTS, p = u % PARTS;
        for (int t = 0; t < NT; t++) {
            Morceau mo;
            charger_x(x + t * K, b, p, mo);
            for (int r = 0; r < RL; r++)
                if (l0 + r < S0) {
                    ag[t][r] += produit(wg + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
                    au[t][r] += produit(wu + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
                }
        }
    }
    for (int t = 0; t < NT; t++)
        for (int r = 0; r < RL; r++) {
            const float g = simd_sum(ag[t][r]), v = simd_sum(au[t][r]);
            if (fil == 0 && l0 + r < S0) h[t * S0 + l0 + r] = activation_lm(g, ACT) * v;
        }
"""

_NOYAUX: dict = {}


def possible(nom_type: str, T: int) -> bool:
    return nom_type in G.FORMATS_V2 and 1 < T <= NT_MULTI


def gemvn(nom_type: str, x: mx.array, poids: list[mx.array], sorties: list[int], colonnes: int) -> mx.array:
    """x (T, colonnes) float32, 2 ≤ T ≤ NT_MULTI ; poids : 1 à 3 matrices (sorties_i, octets par ligne) uint8 au format
    `nom_type` (FORMATS_V2) → (T, Σ sorties) float32, ligne t = gemv1(x[t]) au bit près."""
    cle = ("gemvn", nom_type)
    if cle not in _NOYAUX:
        _NOYAUX[cle] = mx.fast.metal_kernel(
            name=f"lumen_f_gemvn_{nom_type.lower()}", input_names=["x", "w0", "w1", "w2"], output_names=["y"],
            header=G._ENTETE_V2 + G._PARTS_V2[nom_type], source=_SOURCE_GEMVN)
    T = x.shape[0]
    nm = len(poids)
    rl = G._reglage_v2(colonnes)
    groupes = [-(-s // rl) for s in sorties]
    ws = list(poids) + [poids[0]] * (3 - nm)
    ss = list(sorties) + [0] * (3 - nm)
    gs = groupes + [0] * (3 - nm)
    total = sum(groupes)
    return _NOYAUX[cle](
        inputs=[x.astype(mx.float32)] + ws,
        template=[("NT", T), ("K", colonnes), ("RL", rl), ("NSG", G.NSG_V2), ("NM", nm), ("S0", ss[0]), ("S1", ss[1]),
                  ("S2", ss[2]), ("G0", gs[0]), ("G1", gs[1])],
        grid=(32, -(-total // G.NSG_V2) * G.NSG_V2, 1), threadgroup=(32, G.NSG_V2, 1),
        output_shapes=[(T, sum(sorties))], output_dtypes=[mx.float32])[0]


def gemvn_porte_haut(nom_type: str, x: mx.array, porte: mx.array, haut: mx.array, sorties: int, colonnes: int,
                     activation: str) -> mx.array:
    """x (T, colonnes) float32 → h (T, sorties) = act(porte·x) ⊙ (haut·x), ligne t = gemv1_porte_haut(x[t])."""
    cle = ("porte_hautn", nom_type)
    if cle not in _NOYAUX:
        _NOYAUX[cle] = mx.fast.metal_kernel(
            name=f"lumen_f_porte_hautn_{nom_type.lower()}", input_names=["x", "wg", "wu"], output_names=["h"],
            header=G._ENTETE_V2 + G._PARTS_V2[nom_type] + G._ACTIVATIONS, source=_SOURCE_PORTE_HAUTN)
    T = x.shape[0]
    rl = G._reglage_v2(colonnes)
    groupes = -(-sorties // rl)
    return _NOYAUX[cle](
        inputs=[x.astype(mx.float32), porte, haut],
        template=[("NT", T), ("K", colonnes), ("RL", rl), ("NSG", G.NSG_V2), ("S0", sorties),
                  ("ACT", G._CODES_ACT[activation])],
        grid=(32, -(-groupes // G.NSG_V2) * G.NSG_V2, 1), threadgroup=(32, G.NSG_V2, 1),
        output_shapes=[(T, sorties)], output_dtypes=[mx.float32])[0]


def attention_lignes(q: mx.array, k: mx.array, v: mx.array, echelle: float) -> mx.array:
    """q (T, H, D) float32 ; k (n, Hkv, D) et v (n, Hkv, Dv) float16 (lignes du cache), T ≤ n → (T, H, Dv) float32 :
    la requête t lit les n − T + t + 1 premières clés (causal, aligné en bas), par attention1, comme un jeton seul."""
    T, n = q.shape[0], k.shape[0]
    lignes = [G.attention1(q[t : t + 1], k[: n - T + t + 1], v[: n - T + t + 1], echelle) for t in range(T)]
    return mx.concatenate(lignes, axis=0)


__all__ = ["NT_MULTI", "attention_lignes", "gemvn", "gemvn_porte_haut", "possible"]
