# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Noyaux Metal de F-mlx, sur la puce seulement (jamais importé en mlx-cpu). Ceux de noyaux.py servent au chemin qwen4exp
(Flash-Next) et n'y sont pas modifiés : on n'en reprend que les « chargeurs » de formats (noyaux._entete), en lecture.

Génération (un jeton)
  gemv1(type, x, [W…], …)        GEMV à « parts » (un fil lit un bout de bloc d'un coup et l'utilise en entier : Q4_K,
                                 Q5_K, Q6_K, Q4_0, Q5_0, Q8_0), jusqu'à 3 matrices de même entrée en un lancement,
                                 biais (ou somme résiduelle) ajouté dans le noyau ;
  gemv1_porte_haut(…)            porte, haut et activation d'un FFN en un noyau ;
  moe1(…)                        experts choisis : porte-haut + activation (silu, gelu, gelu_erf, situ), puis bas et
                                 somme pondérée ;
  attention1(q, k, v, …)         attention d'une requête sur le cache float16 rangé (positions, têtes kv · D), toutes
                                 les têtes d'un groupe GQA ensemble, deux passes (blocs de clés, puis combinaison).
  gemv_experts, moe_natif        lin_id et moe de 2 à NT_MAX jetons : corps des noyaux de noyaux.py, sur trois tenseurs
                                 d'experts séparés (ceux du GGUF, ou des zones d'arènes).
Lecture d'un prompt
  echelle_f16(x)                 activations en float16, ramenées par ligne à |x| < 1 (puissance de deux) ;
  vers_affine16(type, W, …)      blocs GGUF → format affine float16 de MLX (mx.quantized_matmul, mx.gather_qmm) ;
  porte_haut16(g, u, s, act)     activation entre deux produits float16, sortie prête pour le produit suivant ;
  combiner_experts(…)            somme pondérée par jeton des sorties d'experts rangées par expert.
Récurrences (qwen35)
  delta(…), gdn_coeur(…)         règle delta à porte et cœur d'une couche GDN : noyaux de blocs/gdn.py rendus génériques
                                 (têtes, Dk multiple de 32, Dv de 8, appariement des têtes au choix).
"""
from __future__ import annotations

import mlx.core as mx

from ... import noyaux

# ---------------------------------------------------------------------------------------------------------------
# Lecture d'un prompt : activations en float16 et poids au format affine de MLX, pour les produits float16 de MLX
# (mx.quantized_matmul, mx.gather_qmm), les plus rapides de la puce. Mesuré sur le M5 (27/11/2026, 1 024 × 3 584 par
# 18 944 × 3 584) : 15,2 TFLOPS en 4 bits à échelles float16, autant que le produit float16 (15,4), contre 8,9 dès que
# les échelles sont en float32 (calcul en float32) ; gather_qmm trié 7,7 TFLOPS contre 4,4 pour gather_mm en float16.
#
#   echelle_f16(x)               (T, K) float32 → (x / s en float16, s (T, 1) float32), s = 2^e la puissance de deux
#                                telle que max|x_t| / s ∈ [0,5 ; 1) : rien ne déborde du float16, et x / s garde la
#                                mantisse de x (division exacte). Une lecture de la ligne pour le maximum, une pour
#                                l'écriture, dans le même noyau (au lieu de cinq passes MLX : abs, max, division…).
#   vers_affine16(type, w, …)    blocs GGUF → (codes uint32, échelles float16, biais float16, bits) au format affine de
#                                MLX, groupes de 32 poids, un fil par groupe ; experts : seulement ceux d'un masque.
#                                Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 : exact (d et −8·d, −16·d, −128·d, m sont des float16).
#                                Q4_K, Q5_K : échelle d·sc et biais −dmin·m arrondis en float16 (écart relatif ≤ 2⁻¹¹,
#                                celui d'un poids déquantifié en float16 : ggml-metal lit ces matrices en float16 pour
#                                les prompts, kernel_mul_mm).

_ENTETE_AFFINE16 = """
inline uint quartets_bas(uint v) {         // quartets bas des 4 octets de v → 16 bits, quartet j aux bits 4j … 4j + 3
    uint t = v & 0x0F0F0F0Fu;
    t = (t | (t >> 4)) & 0x00FF00FFu;
    return (t | (t >> 8)) & 0x0000FFFFu;
}
inline uint mot_aligne2(device const uchar* p) {   // 4 octets alignés sur 2 → uint petit-boutiste
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}
inline void echelle_k(device const uchar* q, uint s, thread float& sc, thread float& mn) {   // Q4_K, Q5_K
    if (s < 4) { sc = float(q[s] & 63u); mn = float(q[s + 4] & 63u); }
    else {
        sc = float((q[s + 4] & 0xFu) | ((q[s - 4] >> 6) << 4));
        mn = float((q[s + 4] >> 4) | ((q[s] >> 6) << 4));
    }
}
// 32 codes de 5 bits → 5 mots (flux de bits petit-boutiste : le code i occupe les bits 5i … 5i + 4)
inline void empaqueter5(thread const uint* c, thread uint* m) {
    for (int w = 0; w < 5; w++) m[w] = 0u;
    for (int i = 0; i < 32; i++) {
        const uint pos = 5u * uint(i), w = pos >> 5, o = pos & 31u;
        m[w] |= c[i] << o;
        if (o > 27u) m[w + 1] |= c[i] >> (32u - o);
    }
}
"""

# Pour chaque format : OCTETS_BLOC, GROUPES_BLOC (groupes de 32 par bloc), BITS, et groupe(W, g, m, a, b) qui écrit les
# BITS mots du groupe g d'une ligne et (a, b) tels que poids = a·code + b.
_GROUPES16 = {
    "Q4_0": """
constant constexpr uint OCTETS_BLOC = 18, GROUPES_BLOC = 1, BITS = 4;
inline void groupe(device const uchar* W, uint g, thread uint* m, thread float& a, thread float& b) {
    device const uchar* bl = W + g * 18;
    const float d = float(*(device const half*)bl);
    a = d; b = -8.0f * d;
    uint v[4];
    for (int i = 0; i < 4; i++) v[i] = mot_aligne2(bl + 2 + 4 * i);
    m[0] = quartets_bas(v[0]) | (quartets_bas(v[1]) << 16);  m[1] = quartets_bas(v[2]) | (quartets_bas(v[3]) << 16);
    m[2] = quartets_bas(v[0] >> 4) | (quartets_bas(v[1] >> 4) << 16);
    m[3] = quartets_bas(v[2] >> 4) | (quartets_bas(v[3] >> 4) << 16);
}
""",
    "Q4_1": """
constant constexpr uint OCTETS_BLOC = 20, GROUPES_BLOC = 1, BITS = 4;
inline void groupe(device const uchar* W, uint g, thread uint* m, thread float& a, thread float& b) {
    device const uchar* bl = W + g * 20;
    a = float(*(device const half*)bl); b = float(*(device const half*)(bl + 2));
    device const uint* v = (device const uint*)(bl + 4);                   // aligné sur 4 octets
    m[0] = quartets_bas(v[0]) | (quartets_bas(v[1]) << 16);  m[1] = quartets_bas(v[2]) | (quartets_bas(v[3]) << 16);
    m[2] = quartets_bas(v[0] >> 4) | (quartets_bas(v[1] >> 4) << 16);
    m[3] = quartets_bas(v[2] >> 4) | (quartets_bas(v[3] >> 4) << 16);
}
""",
    "Q8_0": """
constant constexpr uint OCTETS_BLOC = 34, GROUPES_BLOC = 1, BITS = 8;
inline void groupe(device const uchar* W, uint g, thread uint* m, thread float& a, thread float& b) {
    device const uchar* bl = W + g * 34;
    const float d = float(*(device const half*)bl);
    a = d; b = -128.0f * d;                                                 // code = q + 128 (q int8)
    for (int i = 0; i < 8; i++) m[i] = mot_aligne2(bl + 2 + 4 * i) ^ 0x80808080u;
}
""",
    "Q5_0": """
constant constexpr uint OCTETS_BLOC = 22, GROUPES_BLOC = 1, BITS = 5;
inline void groupe(device const uchar* W, uint g, thread uint* m, thread float& a, thread float& b) {
    device const uchar* bl = W + g * 22;
    const float d = float(*(device const half*)bl);
    a = d; b = -16.0f * d;
    const uint qh = mot_aligne2(bl + 2);
    uint c[32];
    for (int i = 0; i < 16; i++) {
        const uint o = bl[6 + i];
        c[i] = (o & 0xFu) | (((qh >> i) & 1u) << 4);
        c[16 + i] = (o >> 4) | (((qh >> (16 + i)) & 1u) << 4);
    }
    empaqueter5(c, m);
}
""",
    "Q5_1": """
constant constexpr uint OCTETS_BLOC = 24, GROUPES_BLOC = 1, BITS = 5;
inline void groupe(device const uchar* W, uint g, thread uint* m, thread float& a, thread float& b) {
    device const uchar* bl = W + g * 24;
    a = float(*(device const half*)bl); b = float(*(device const half*)(bl + 2));
    const uint qh = *(device const uint*)(bl + 4);
    uint c[32];
    for (int i = 0; i < 16; i++) {
        const uint o = bl[8 + i];
        c[i] = (o & 0xFu) | (((qh >> i) & 1u) << 4);
        c[16 + i] = (o >> 4) | (((qh >> (16 + i)) & 1u) << 4);
    }
    empaqueter5(c, m);
}
""",
    # Q4_K : groupe j = g % 8 du bloc g / 8 = sous-bloc j : quartets bas (j pair) ou hauts (j impair) de
    # qs[32·(j / 2) …+32] ; poids = d·sc_j·q − dmin·m_j.
    "Q4_K": """
constant constexpr uint OCTETS_BLOC = 144, GROUPES_BLOC = 8, BITS = 4;
inline void groupe(device const uchar* W, uint g, thread uint* m, thread float& a, thread float& b) {
    device const uchar* bl = W + (g >> 3) * 144;
    const uint j = g & 7u, dec = 4u * (j & 1u);
    float sc, mn;
    echelle_k(bl + 4, j, sc, mn);
    a = float(*(device const half*)bl) * sc;
    b = -(float(*(device const half*)(bl + 2)) * mn);
    device const uint* v = (device const uint*)(bl + 16 + 32 * (j >> 1));   // aligné sur 16 octets
    for (int w = 0; w < 4; w++)
        m[w] = quartets_bas(v[2 * w] >> dec) | (quartets_bas(v[2 * w + 1] >> dec) << 16);
}
""",
    # Q5_K : comme Q4_K, plus 16 si le bit j de qh[i] est mis (qh : 32 octets, un bit par sous-bloc).
    "Q5_K": """
constant constexpr uint OCTETS_BLOC = 176, GROUPES_BLOC = 8, BITS = 5;
inline void groupe(device const uchar* W, uint g, thread uint* m, thread float& a, thread float& b) {
    device const uchar* bl = W + (g >> 3) * 176;
    const uint j = g & 7u, dec = 4u * (j & 1u);
    float sc, mn;
    echelle_k(bl + 4, j, sc, mn);
    a = float(*(device const half*)bl) * sc;
    b = -(float(*(device const half*)(bl + 2)) * mn);
    device const uchar* qh = bl + 16;
    device const uchar* qs = bl + 48 + 32 * (j >> 1);
    uint c[32];
    for (int i = 0; i < 32; i++) c[i] = ((uint(qs[i]) >> dec) & 0xFu) | (((uint(qh[i]) >> j) & 1u) << 4);
    empaqueter5(c, m);
}
""",
}
AFFINES16 = tuple(_GROUPES16)

_SOURCE_AFFINE16 = """
    const uint g = thread_position_in_grid.x;               // groupe de 32 poids dans la ligne
    const uint ligne = thread_position_in_grid.y;           // toutes les matrices empilées (expert · S + ligne)
    if (g >= K / 32) return;
    if (MASQUE && masque[ligne / S] == 0u) return;           // expert que personne n'a choisi : rien à écrire
    constexpr uint RB = K / 32 / GROUPES_BLOC * OCTETS_BLOC;
    uint m[BITS];
    float a, b;
    groupe(w + size_t(ligne) * RB, g, m, a, b);
    device uint* c = codes + size_t(ligne) * (K / 32 * BITS) + g * BITS;
    for (uint i = 0; i < BITS; i++) c[i] = m[i];
    ech[size_t(ligne) * (K / 32) + g] = half(a);
    bia[size_t(ligne) * (K / 32) + g] = half(b);
"""

_AFFINE16: dict = {}


def vers_affine16(nom_type: str, w: mx.array, lignes: int, colonnes: int, masque: mx.array | None = None,
                  par_matrice: int = 0) -> tuple[mx.array, mx.array, mx.array, int]:
    """w (lignes, octets par ligne) uint8 au format `nom_type` (AFFINES16) → (codes (lignes, colonnes·bits/32)
    uint32, échelles et biais (lignes, colonnes / 32) float16, bits), groupes de 32. masque (E,) uint32 et
    par_matrice = lignes par expert : les lignes des experts à 0 ne sont pas écrites (valeurs quelconques)."""
    if nom_type not in _AFFINE16:
        _AFFINE16[nom_type] = mx.fast.metal_kernel(
            name=f"lumen_f_affine16_{nom_type.lower()}", input_names=["w", "masque"],
            output_names=["codes", "ech", "bia"], header=_ENTETE_AFFINE16 + _GROUPES16[nom_type],
            source=_SOURCE_AFFINE16)
    bits = {"Q8_0": 8, "Q5_0": 5, "Q5_1": 5, "Q5_K": 5}.get(nom_type, 4)
    groupes = colonnes // 32
    m = masque if masque is not None else mx.zeros((1,), dtype=mx.uint32)
    tx = min(64, groupes)
    codes, ech, bia = _AFFINE16[nom_type](
        inputs=[w, m], template=[("K", colonnes), ("S", max(1, par_matrice)), ("MASQUE", int(masque is not None))],
        grid=(groupes, lignes, 1), threadgroup=(tx, max(1, 256 // tx), 1),
        output_shapes=[(lignes, groupes * bits), (lignes, groupes), (lignes, groupes)],
        output_dtypes=[mx.uint32, mx.float16, mx.float16])
    return codes, ech, bia, bits


_SOURCE_ECHELLE16 = """
    const uint t = thread_position_in_grid.y;
    const uint i0 = thread_position_in_threadgroup.x, nf = threads_per_threadgroup.x;
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    device const float4* xr = (device const float4*)(x + size_t(t) * K);
    float m = 0.0f;
    for (uint i = i0; i < K / 4; i += nf) {
        const float4 v = metal::fabs(xr[i]);
        m = metal::max(m, metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w)));
    }
    threadgroup float parts[32];
    m = simd_max(m);
    if (fil == 0) parts[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = fil < (nf + 31) / 32 ? parts[fil] : 0.0f;
        v = simd_max(v);
        if (fil == 0) parts[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = parts[0];
    float s = 1.0f;
    if (m > 0.0f && metal::isfinite(m)) {                    // s = 2^e, m / s ∈ [0,5 ; 1) : division exacte
        int e;
        metal::frexp(m, e);
        s = metal::ldexp(1.0f, e);
    }
    const float inv = 1.0f / s;
    device half4* yr = (device half4*)(y + size_t(t) * K);
    for (uint i = i0; i < K / 4; i += nf) yr[i] = half4(xr[i] * inv);
    if (i0 == 0) echelles[t] = s;
"""

_ECHELLE16 = mx.fast.metal_kernel(name="lumen_f_echelle16", input_names=["x"], output_names=["y", "echelles"],
                                  source=_SOURCE_ECHELLE16)


def echelle_f16(x: mx.array) -> tuple[mx.array, mx.array]:
    """x (T, K) float32, K multiple de 4 → (x / s en float16 (T, K), s (T, 1) float32), s puissance de deux."""
    T, K = x.shape
    nf = 256 if K >= 2048 else (128 if K >= 512 else 32)
    y, s = _ECHELLE16(inputs=[x.astype(mx.float32)], template=[("K", K)], grid=(nf, T, 1), threadgroup=(nf, 1, 1),
                      output_shapes=[(T, K), (T, 1)], output_dtypes=[mx.float16, mx.float32])
    return y, s


# ---------------------------------------------------------------------------------------------------------------
# GEMV par expert (lin_id, génération). Grille (32, LIGNES, T·NK).

_SOURCE_GEMV_EXPERTS = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;                // paire (jeton, rang) = t·NK + rang
    if (ligne >= LIGNES) return;
    const uint rx = N1 ? e / NK : e;
    constexpr uint RB = K / POIDS_W * OCTETS_W;
    device const uchar* W = w + (size_t(ids[e]) * LIGNES + ligne) * RB;
    device const float4* xx = (device const float4*)(x + size_t(rx) * K);
    float acc = 0.0f;
    for (uint c = fil; c < K / 16; c += 32) {
        float q[16], a, b;
        charge_W(W, c, q, a, b);
        acc += produit16(q, a, b, xx[4 * c], xx[4 * c + 1], xx[4 * c + 2], xx[4 * c + 3]);
    }
    acc = simd_sum(acc);
    if (fil == 0) y[size_t(e) * LIGNES + ligne] = acc;
"""

_GEMV_EXPERTS: dict = {}


def gemv_experts(nom_type: str, x: mx.array, w: mx.array, ids: mx.array, lignes: int, colonnes: int,
                 n1: bool) -> mx.array:
    """x (T, colonnes) si n1, sinon (T·k, colonnes), float32 ; w (E·lignes, octets par ligne) uint8 au format
    `nom_type` ; ids (T, k) int32 → (T·k, lignes) float32."""
    if nom_type not in _GEMV_EXPERTS:
        _GEMV_EXPERTS[nom_type] = mx.fast.metal_kernel(
            name=f"lumen_f_gemv_experts_{nom_type.lower()}", input_names=["x", "w", "ids"], output_names=["y"],
            header=noyaux._entete((nom_type, "_W")) + noyaux._PRODUIT16, source=_SOURCE_GEMV_EXPERTS)
    T, k = ids.shape
    return _GEMV_EXPERTS[nom_type](
        inputs=[x.astype(mx.float32), w, ids.reshape(-1)],
        template=[("NK", k), ("N1", int(n1)), ("K", colonnes), ("LIGNES", lignes)],
        grid=(32, lignes, T * k), threadgroup=(32, 8, 1), output_shapes=[(T * k, lignes)],
        output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# MoE fusionné (génération) sur trois tenseurs d'experts. Corps de _SOURCE_GU_GEN et _SOURCE_DOWN_GEN (noyaux.py).

_ACTIVATIONS = """
inline float erfc_lm(float x) {           // erfc, erreur relative < 1,2e-7 (Numerical Recipes, erfcc)
    const float z = metal::fabs(x);
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float r = t * metal::exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f
                    + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f
                    + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? r : 2.0f - r;
}
inline float activation_lm(float g, int act) {
    if (act == 0) return g / (1.0f + metal::exp(-g));                                         // silu
    if (act == 1) return 0.5f * g * (1.0f + metal::precise::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
    return 0.5f * g * (2.0f - erfc_lm(g * 0.7071067811865476f));                               // gelu exacte
}
// act(porte, haut) : activation de la porte fois le haut ; act = 3 : « situ » d'Inkling 2,
// β·tanh(g/β)·σ(g) · βl·tanh(u/βl) (βl ≤ 0 : u tel quel), β et βl passés par leurs bits (gabarits entiers).
inline float act_ph(float g, float u, int act, int bits_b, int bits_bl) {
    if (act == 3) {
        const float b = as_type<float>(uint(bits_b)), bl = as_type<float>(uint(bits_bl));
        const float a = b * metal::precise::tanh(g / b) / (1.0f + metal::exp(-g));
        return a * (bl > 0.0f ? bl * metal::precise::tanh(u / bl) : u);
    }
    return activation_lm(g, act) * u;
}
"""

_SOURCE_GU_3 = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;               // paire (jeton, rang) = t·NK + rang
    const uint t = e / NK;
    device const uchar* Wg = wg + (size_t(ids[e]) * LG + ligne) * (D / POIDS_G * OCTETS_G);
    device const uchar* Wu = wu + (size_t(ids[e]) * LG + DU + ligne) * (D / POIDS_U * OCTETS_U);
    device const float4* xx = (device const float4*)(x + t * D);
    float ag = 0.0f, au = 0.0f;
    for (uint c = fil; c < D / 16; c += 32) {
        const float4 v0 = xx[4 * c], v1 = xx[4 * c + 1], v2 = xx[4 * c + 2], v3 = xx[4 * c + 3];
        float q[16], a, b;
        charge_G(Wg, c, q, a, b);
        ag += produit16(q, a, b, v0, v1, v2, v3);
        charge_U(Wu, c, q, a, b);
        au += produit16(q, a, b, v0, v1, v2, v3);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (fil == 0) h[e * F + ligne] = activation_lm(ag, ACT) * au;
"""

_SOURCE_DOWN_3 = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    const uint t = thread_position_in_grid.z;
    constexpr uint QL = F / 16;
    float acc = 0.0f;
    for (uint i = fil; i < NK * QL; i += 32) {
        const uint rang = i / QL, c = i % QL;
        const uint e = t * NK + rang;
        device const uchar* W = wd + (size_t(ids[e]) * D + ligne) * (F / POIDS_D * OCTETS_D);
        device const float4* hh = (device const float4*)(h + e * F + 16 * c);
        float q[16], a, b;
        charge_D(W, c, q, a, b);
        acc += poids[e] * produit16(q, a, b, hh[0], hh[1], hh[2], hh[3]);
    }
    acc = simd_sum(acc);
    if (fil == 0) y[t * D + ligne] = acc;
"""

_MOE: dict = {}
_CODES_ACT = {"silu": 0, "gelu": 1, "gelu_erf": 2, "situ": 3}


def _gabarit_situ(situ: tuple[float, float] | None) -> list:
    """(β, βl) de l'activation situ en gabarits entiers (bits float32) ; (0, 0) pour les autres activations."""
    import struct
    if situ is None:
        return [("SITU_B", 0), ("SITU_BL", 0)]
    b, bl = (struct.unpack("<i", struct.pack("<f", float(v)))[0] for v in situ)
    return [("SITU_B", b), ("SITU_BL", bl)]


def _noyaux_moe(formats: tuple[str, str, str]):
    if formats not in _MOE:
        g, u, d = formats
        entete = noyaux._entete((g, "_G"), (u, "_U"), (d, "_D")) + noyaux._PRODUIT16
        nom = "_".join(f.lower() for f in formats)
        gu = mx.fast.metal_kernel(name=f"lumen_f_moe_gu_{nom}", input_names=["x", "wg", "wu", "ids"],
                                  output_names=["h"], header=entete + _ACTIVATIONS, source=_SOURCE_GU_3)
        down = mx.fast.metal_kernel(name=f"lumen_f_moe_down_{nom}", input_names=["h", "wd", "ids", "poids"],
                                    output_names=["y"], header=entete, source=_SOURCE_DOWN_3)
        _MOE[formats] = (gu, down)
    return _MOE[formats]


def moe_natif(x: mx.array, wg: mx.array, wu: mx.array, wd: mx.array, formats: tuple[str, str, str], ids: mx.array,
              poids: mx.array, D: int, F: int, activation: str, fusionnes: bool = False) -> mx.array:
    """x (T, D) float32 ; wg, wu (E·F, …) et wd (E·D, …) uint8 aux formats `formats` ; ids (T, k) int32 ; poids
    (T, k) float32 → (T, D) float32 = Σ_r poids · down(act(gate·x) ⊙ up·x). fusionnes : porte et haut dans le même
    tenseur (E, 2·F, D), la porte en premier (Gemma 4, ffn_gate_up_exps) ; wg et wu sont alors ce tenseur."""
    T, k = ids.shape
    if T == 1 and moe1_possible(formats, D, F):                       # un jeton : noyaux à parts v2 (moe1)
        return moe1(x, wg, wu, wd, formats, ids, poids, D, F, activation, fusionnes)
    gu, down = _noyaux_moe(formats)
    plats = ids.reshape(-1)
    gabarit = [("NK", k), ("D", D), ("F", F), ("ACT", _CODES_ACT[activation]), ("LG", 2 * F if fusionnes else F),
               ("DU", F if fusionnes else 0)]
    h = gu(inputs=[x.astype(mx.float32), wg, wu, plats], template=gabarit, grid=(32, F, T * k),
           threadgroup=(32, 8, 1), output_shapes=[(T * k, F)], output_dtypes=[mx.float32])[0]
    return down(inputs=[h, wd, plats, poids.reshape(-1).astype(mx.float32)], template=gabarit[:3],
                grid=(32, D, T), threadgroup=(32, 8, 1), output_shapes=[(T, D)], output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# Règle delta à porte : _SOURCE_DELTA de blocs/gdn.py, dimensions en paramètres. Grille (4·DV, HV) : DV / 8 groupes
# SIMD par tête v ; dans un groupe, le fil `lane` a part = lane / 4 (8 parts de DK / 8 lignes dk) et c0 = lane % 4,
# et tient S[dk, dv] pour ses lignes et dv ∈ {8·sg + c0, 8·sg + 4 + c0}.

_SOURCE_DELTA = """
    constexpr int E = DK / 8;             // lignes dk par fil
    constexpr int R = 2;                  // colonnes dv par fil
    constexpr int NC = 4;                 // colonnes voisines par passe (32 fils / 8 parts)
    const uint gx = thread_position_in_grid.x;
    const uint j = thread_position_in_grid.y;            // tête v
    const uint sg = gx / 32, lane = gx % 32;
    const uint part = lane / NC, c0 = lane % NC;
    const uint kh = ENTRELACE ? j / (HV / HK) : j % HK;  // tête k appariée
    const int nT = T;
    int dv[R];
    for (int r = 0; r < R; r++) dv[r] = sg * NC * R + r * NC + c0;
    float s[R][E];
    const device float* Sj = S + j * (DK * DV) + part * E * DV;
    for (int e = 0; e < E; e++)
        for (int r = 0; r < R; r++) s[r][e] = Sj[e * DV + dv[r]];
    for (int t = 0; t < nT; t++) {
        const device float4* kt = (const device float4*)(k + (t * HK + kh) * DK + part * E);
        const device float4* qt = (const device float4*)(q + (t * HK + kh) * DK + part * E);
        const float g = gam[t * HV + j], b = bet[t * HV + j], kqs = kq[t * HK + kh];
        float kk[E];
        float ak[R], aq[R];
        for (int r = 0; r < R; r++) { ak[r] = 0.0f; aq[r] = 0.0f; }
        for (int e4 = 0; e4 < E / 4; e4++) {
            const float4 k4 = kt[e4], q4 = qt[e4];
            kk[4 * e4] = k4.x; kk[4 * e4 + 1] = k4.y; kk[4 * e4 + 2] = k4.z; kk[4 * e4 + 3] = k4.w;
            for (int r = 0; r < R; r++) {
                ak[r] = fma(s[r][4 * e4], k4.x, ak[r]);     aq[r] = fma(s[r][4 * e4], q4.x, aq[r]);
                ak[r] = fma(s[r][4 * e4 + 1], k4.y, ak[r]); aq[r] = fma(s[r][4 * e4 + 1], q4.y, aq[r]);
                ak[r] = fma(s[r][4 * e4 + 2], k4.z, ak[r]); aq[r] = fma(s[r][4 * e4 + 2], q4.z, aq[r]);
                ak[r] = fma(s[r][4 * e4 + 3], k4.w, ak[r]); aq[r] = fma(s[r][4 * e4 + 3], q4.w, aq[r]);
            }
        }
        for (uint m = NC; m < 32; m <<= 1)
            for (int r = 0; r < R; r++) { ak[r] += simd_shuffle_xor(ak[r], m); aq[r] += simd_shuffle_xor(aq[r], m); }
        for (int r = 0; r < R; r++) {
            const float err = v[(t * HV + j) * DV + dv[r]] - g * ak[r];          // v − (γS)ᵀk
            if (part == (uint)r) o[(t * HV + j) * DV + dv[r]] = g * aq[r] + b * kqs * err;   // S_nouveauᵀ q
            const float be = b * err;
            for (int e = 0; e < E; e++) s[r][e] = fma(kk[e], be, g * s[r][e]);  // γS + k (β err)ᵀ
        }
    }
    device float* Sn = S_out + j * (DK * DV) + part * E * DV;
    for (int e = 0; e < E; e++)
        for (int r = 0; r < R; r++) Sn[e * DV + dv[r]] = s[r][e];
"""

_DELTA = mx.fast.metal_kernel(name="lumen_f_gdn_delta", input_names=["q", "k", "v", "gam", "bet", "kq", "S", "T"],
                              output_names=["o", "S_out"], source=_SOURCE_DELTA)


def delta_possible(Hk: int, Hv: int, Dk: int, Dv: int) -> bool:
    """Dimensions que le noyau sait traiter (sinon : repli générique)."""
    return Dk % 32 == 0 and Dv % 8 == 0 and Hv % Hk == 0


def delta(q: mx.array, k: mx.array, v: mx.array, gam: mx.array, bet: mx.array, kq: mx.array, S: mx.array,
          appariement: str) -> tuple[mx.array, mx.array]:
    """q (T, Hk, Dk) déjà multiplié par l'échelle, k (T, Hk, Dk), v (T, Hv, Dv), γ = e^g (T, Hv), β (T, Hv),
    k·q (T, Hk), S (Hv, Dk, Dv), tout en float32 → (o (T, Hv, Dv), nouvel état (Hv, Dk, Dv))."""
    T, Hk, Dk = q.shape
    Hv, Dv = v.shape[1], v.shape[2]
    nT = mx.array(T, dtype=mx.int32)
    return _DELTA(
        inputs=[q, k, v, gam, bet, kq, S, nT],
        template=[("HK", Hk), ("HV", Hv), ("DK", Dk), ("DV", Dv), ("ENTRELACE", int(appariement == "entrelace"))],
        output_shapes=[(T, Hv, Dv), (Hv, Dk, Dv)], output_dtypes=[mx.float32, mx.float32],
        grid=(4 * Dv, Hv, 1), threadgroup=(min(64, 4 * Dv), 1, 1))


# ---------------------------------------------------------------------------------------------------------------
# Cœur fusionné d'une couche GDN (F.noyau("gdn_qwen35"), contrat de architectures/qwen35.gdn_generique) : les noyaux
# _PREP et _SORTIE de blocs/gdn.py, têtes de 128 (Dk = Dv = 128, 4 prises de convolution), nombre de têtes et de
# canaux en paramètres (27B : 16 / 48 / 10 240 comme Flash-Next ; 9B : 16 / 32 / 8 192), porte de sortie sigmoïde ou
# SiLU, gain ssm_norm commun (Dv,) ou par tête (Hv, Dv). La récurrence est le noyau delta ci-dessus.

_ENTETE_PREP = """
inline float silu_lm(float u) { return u / (1.0f + metal::exp(-u)); }
inline float sigmoide_lm(float u) { return 1.0f / (1.0f + metal::exp(-u)); }
inline float log1p_lm(float w) {
    const float u = 1.0f + w;
    return (u == 1.0f) ? w : metal::log(u) * (w / (u - 1.0f));
}
inline float softplus_lm(float u) { return u > 20.0f ? u : log1p_lm(metal::exp(u)); }
inline float4 conv_silu_lm(const device float* qkv, const device float* etat, const device float* w, uint c, int t,
                           uint C) {
    float4 acc = 0.0f;
    for (int i = 0; i < 4; i++) {
        const int src = t - 3 + i;
        const device float* ligne = src >= 0 ? qkv + src * C : etat + (3 + src) * C;
        const float4 xv = *(const device float4*)(ligne + c);
        const float4 wv = float4(w[c * 4 + i], w[c * 4 + 4 + i], w[c * 4 + 8 + i], w[c * 4 + 12 + i]);
        acc = metal::fma(wv, xv, acc);
    }
    return float4(silu_lm(acc.x), silu_lm(acc.y), silu_lm(acc.z), silu_lm(acc.w));
}
inline void etat_conv_lm(const device float* qkv, const device float* etat, device float* sortie, uint c, int t,
                         int nT, uint C) {
    for (int r = 0; r < 3; r++) {
        const int src = nT - 3 + r;
        if (src >= 0) {
            if (t == src) *(device float4*)(sortie + r * C + c) = *(const device float4*)(qkv + src * C + c);
        } else if (t == 0) {
            *(device float4*)(sortie + r * C + c) = *(const device float4*)(etat + (3 + src) * C + c);
        }
    }
}
"""

_SOURCE_PREP = """
    const uint lane = thread_position_in_grid.x;
    const uint y = thread_position_in_grid.y;
    const int t = thread_position_in_grid.z;
    const int nT = T;
    constexpr uint C = 2 * HK * 128 + HV * 128;
    if (y < HK) {
        const uint cq = y * 128 + lane * 4, ck = HK * 128 + cq;
        float4 qv = conv_silu_lm(qkv, conv, wconv, cq, t, C);
        float4 kv = conv_silu_lm(qkv, conv, wconv, ck, t, C);
        const float nq = 1.0f / metal::precise::sqrt(simd_sum(metal::dot(qv, qv)) + EPS_L2);
        const float nk = 1.0f / metal::precise::sqrt(simd_sum(metal::dot(kv, kv)) + EPS_L2);
        qv *= nq * 0.088388347648318440f;
        kv *= nk;
        const float kq = simd_sum(metal::dot(qv, kv));
        *(device float4*)(q_out + t * (HK * 128) + cq) = qv;
        *(device float4*)(k_out + t * (HK * 128) + cq) = kv;
        if (lane == 0) kq_out[t * HK + y] = kq;
        etat_conv_lm(qkv, conv, conv_out, cq, t, nT, C);
        etat_conv_lm(qkv, conv, conv_out, ck, t, nT, C);
    } else {
        const uint j = y - HK, cv = 2 * HK * 128 + j * 128 + lane * 4;
        *(device float4*)(v_out + t * (HV * 128) + j * 128 + lane * 4) = conv_silu_lm(qkv, conv, wconv, cv, t, C);
        etat_conv_lm(qkv, conv, conv_out, cv, t, nT, C);
        if (lane == 0) {
            gam_out[t * HV + j] = metal::exp(ssm_a[j] * softplus_lm(alpha[t * HV + j] + dt_bias[j]));
            bet_out[t * HV + j] = sigmoide_lm(beta[t * HV + j]);
        }
    }
"""

_SOURCE_SORTIE = """
    const uint lane = thread_position_in_grid.x, j = thread_position_in_grid.y, t = thread_position_in_grid.z;
    const uint i = t * (HV * 128) + j * 128 + lane * 4;
    const float4 ov = *(const device float4*)(o + i);
    const float inv = 1.0f / metal::precise::sqrt(simd_sum(metal::dot(ov, ov)) / 128.0f + EPS_NORME);
    const float4 zv = *(const device float4*)(z + i);
    const float4 wv = *(const device float4*)(w + (PAR_TETE ? j * 128 : 0) + lane * 4);
    const float4 porte = 1.0f / (1.0f + metal::exp(-zv));
    *(device float4*)(y + i) = ov * inv * wv * (SILU ? zv * porte : porte);
"""

_GDN_COEUR: dict = {}


def _noyaux_gdn(eps_l2: float, eps_norme: float):
    cle = (float(eps_l2), float(eps_norme))
    if cle not in _GDN_COEUR:
        prep = mx.fast.metal_kernel(
            name=f"lumen_f_gdn_prep_{len(_GDN_COEUR)}",
            input_names=["qkv", "conv", "wconv", "alpha", "beta", "ssm_a", "dt_bias", "T"],
            output_names=["q_out", "k_out", "v_out", "kq_out", "gam_out", "bet_out", "conv_out"],
            header=_ENTETE_PREP, source=_SOURCE_PREP.replace("EPS_L2", f"{float(eps_l2):.9e}f"))
        sortie = mx.fast.metal_kernel(
            name=f"lumen_f_gdn_sortie_{len(_GDN_COEUR)}", input_names=["o", "z", "w"], output_names=["y"],
            source=_SOURCE_SORTIE.replace("EPS_NORME", f"{float(eps_norme):.9e}f"))
        _GDN_COEUR[cle] = (prep, sortie)
    return _GDN_COEUR[cle]


def gdn_coeur_possible(Hk: int, Hv: int, Dk: int, Dv: int, prises: int, C: int) -> bool:
    return Dk == 128 and Dv == 128 and prises == 4 and Hv % Hk == 0 and C == 2 * Hk * 128 + Hv * 128


def gdn_coeur(qkv, z, a, b, conv, S, wconv, ssm_a, dt_bias, ssm_norm, *, Hk: int, Hv: int, eps_l2: float,
              eps_norme: float, appariement: str, porte: str):
    """Étapes 2 à 6 d'une couche GDN (architectures/qwen35.py) : qkv (T, C), z (T, Hv·128), a et b (T, Hv), conv
    (3, C), S (Hv, 128, 128), wconv (C, 4), ssm_a et dt_bias (Hv,), ssm_norm (128,) ou (Hv, 128), tout en float32
    → (y (T, Hv·128), nouvel état conv, nouvel état S)."""
    T = qkv.shape[0]
    C = 2 * Hk * 128 + Hv * 128
    prep, sortie = _noyaux_gdn(eps_l2, eps_norme)
    nT = mx.array(T, dtype=mx.int32)
    q, k, v, kq, gam, bet, conv_n = prep(
        inputs=[qkv, conv, wconv, a, b, ssm_a, dt_bias, nT], template=[("HK", Hk), ("HV", Hv)],
        output_shapes=[(T, Hk, 128), (T, Hk, 128), (T, Hv, 128), (T, Hk), (T, Hv), (T, Hv), (3, C)],
        output_dtypes=[mx.float32] * 7, grid=(32, Hk + Hv, T), threadgroup=(32, 8, 1))
    o, S_n = delta(q, k, v, gam, bet, kq, S, appariement)
    y = sortie(inputs=[o, z, ssm_norm], template=[("HV", Hv), ("PAR_TETE", int(ssm_norm.ndim == 2)),
                                                  ("SILU", int(porte == "silu"))],
               output_shapes=[(T, Hv * 128)], output_dtypes=[mx.float32], grid=(32, Hv, T),
               threadgroup=(32, 8, 1))[0]
    return y, conv_n, S_n


# ---------------------------------------------------------------------------------------------------------------
# GEMV de génération (un jeton) sur les blocs GGUF, réglés pour la puce : gemv1 et gemv1_porte_haut.
#
# Ceux de noyaux.py (que qwen4exp garde) découpent chaque ligne en morceaux de 16 poids lus un à un ; en Q4_K, deux
# fils voisins relisent les mêmes 16 octets (quartets bas, puis hauts) et chacun relit les échelles. Ici, un fil prend
# une « part » de bloc lue d'un coup et en utilise tout : Q4_K, 8 fils par bloc de 256, chacun 16 octets alignés (uint4)
# = 32 poids de deux sous-blocs ; Q4_0 et Q8_0, 2 fils par bloc de 32 (8 ou 16 octets). x est chargé une fois par
# part (float4) et sert aux RL lignes du groupe SIMD ; quartets décodés par vecteurs de 4 (float4, dot), réduction
# simd_sum. Plusieurs matrices de même format et de même entrée (q, k, v) sont lues dans le MÊME lancement (sortie
# concaténée) ; porte et haut d'un FFN aussi, avec l'activation : h = act(porte·x) ⊙ (haut·x) en un noyau.
# Mesuré sur le M5 (27/11/2026, Qwen2.5-Coder 7B, 8 copies enchaînées, OrbStack actif à côté) : Q4_K 18 944 × 3 584
# 110,7 → 119 Go/s, 3 584 × 18 944 102 → 114,7 ; Q4_0 3 584 × 18 944 107 → 113,9 (plafond de lecture mesuré pour ces
# tailles : 117 à 121 Go/s).

_PARTS_V2 = {
    "Q4_K": """
constant constexpr uint OCTETS_B = 144, POIDS_B = 256, PARTS = 8;
struct Morceau { float4 a[4]; float4 c[4]; float sa, sc; };
inline void charger_x(device const float* x, uint b, uint p, thread Morceau& m) {
    device const float4* xl = (device const float4*)(x + b * 256 + 64 * (p >> 1) + 16 * (p & 1u));
    float4 sa = 0.0f, sc = 0.0f;
    for (int i = 0; i < 4; i++) { m.a[i] = xl[i]; m.c[i] = xl[8 + i]; sa += m.a[i]; sc += m.c[i]; }
    m.sa = sa.x + sa.y + sa.z + sa.w; m.sc = sc.x + sc.y + sc.z + sc.w;
}
inline float produit(device const uchar* bl, uint p, thread const Morceau& m) {
    const uint jj = p >> 1;
    const uint4 q = *(device const uint4*)(bl + 16 + 32 * jj + 16 * (p & 1u));        // aligné sur 16 octets
    const half2 dd = *(device const half2*)bl;
    float sc0, m0, sc1, m1;
    echelle_k(bl + 4, 2 * jj, sc0, m0);
    echelle_k(bl + 4, 2 * jj + 1, sc1, m1);
    const uint qq[4] = {q.x, q.y, q.z, q.w};
    float lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < 4; k++) {
        const uint4 v = uint4(qq[k], qq[k] >> 8, qq[k] >> 16, qq[k] >> 24);
        lo += metal::dot(float4(v & 0xFu), m.a[k]);
        hi += metal::dot(float4((v >> 4) & 0xFu), m.c[k]);
    }
    return float(dd.x) * (sc0 * lo + sc1 * hi) - float(dd.y) * (m0 * m.sa + m1 * m.sc);
}
""",
    "Q4_0": """
constant constexpr uint OCTETS_B = 18, POIDS_B = 32, PARTS = 2;
struct Morceau { float4 a[2]; float4 c[2]; float s; };
inline void charger_x(device const float* x, uint b, uint p, thread Morceau& m) {
    device const float4* xl = (device const float4*)(x + b * 32 + 8 * p);
    m.a[0] = xl[0]; m.a[1] = xl[1]; m.c[0] = xl[4]; m.c[1] = xl[5];
    const float4 s = m.a[0] + m.a[1] + m.c[0] + m.c[1];
    m.s = s.x + s.y + s.z + s.w;
}
inline float produit(device const uchar* bl, uint p, thread const Morceau& m) {
    device const ushort* qs = (device const ushort*)(bl + 2 + 8 * p);                  // aligné sur 2 octets
    const uint w0 = uint(qs[0]) | (uint(qs[1]) << 16), w1 = uint(qs[2]) | (uint(qs[3]) << 16);
    const uint4 v0 = uint4(w0, w0 >> 8, w0 >> 16, w0 >> 24), v1 = uint4(w1, w1 >> 8, w1 >> 16, w1 >> 24);
    const float s = metal::dot(float4(v0 & 0xFu), m.a[0]) + metal::dot(float4(v1 & 0xFu), m.a[1])
                  + metal::dot(float4((v0 >> 4) & 0xFu), m.c[0]) + metal::dot(float4((v1 >> 4) & 0xFu), m.c[1]);
    return float(*(device const half*)bl) * (s - 8.0f * m.s);
}
""",
    "Q8_0": """
constant constexpr uint OCTETS_B = 34, POIDS_B = 32, PARTS = 2;
struct Morceau { float4 a[4]; };
inline void charger_x(device const float* x, uint b, uint p, thread Morceau& m) {
    device const float4* xl = (device const float4*)(x + b * 32 + 16 * p);
    for (int i = 0; i < 4; i++) m.a[i] = xl[i];
}
inline float produit(device const uchar* bl, uint p, thread const Morceau& m) {
    device const ushort* qs = (device const ushort*)(bl + 2 + 16 * p);                 // aligné sur 2 octets
    float s = 0.0f;
    for (int k = 0; k < 4; k++) {
        const uint w = uint(qs[2 * k]) | (uint(qs[2 * k + 1]) << 16);
        const int4 v = int4(char(w & 0xFFu), char((w >> 8) & 0xFFu), char((w >> 16) & 0xFFu), char(w >> 24));
        s += metal::dot(float4(v), m.a[k]);
    }
    return float(*(device const half*)bl) * s;
}
""",
    # Q6_K : bloc de 256 = ql[128] | qh[64] | échelles[16] (int8) | d (half), aligné sur 2 octets seulement. Part p
    # (16 par bloc) : moitié n = p / 8, l = 4·(p % 8) … +3 ; ses 16 poids sont 128n + 32j + l (j = 0 à 3) : quartets
    # bas (j = 0, 1) ou hauts (j = 2, 3) de ql[64n + 32·(j % 2) + l], 2 bits (2j) de qh[32n + l] ; échelle
    # sc[8n + 2j + l / 16] ; poids = d·sc·(q − 32).
    "Q6_K": """
constant constexpr uint OCTETS_B = 210, POIDS_B = 256, PARTS = 16;
struct Morceau { float4 a[4]; float s[4]; };
inline void charger_x(device const float* x, uint b, uint p, thread Morceau& m) {
    device const float* xb = x + b * 256 + 128 * (p >> 3) + 4 * (p & 7u);
    for (int j = 0; j < 4; j++) {
        m.a[j] = *(device const float4*)(xb + 32 * j);
        m.s[j] = m.a[j].x + m.a[j].y + m.a[j].z + m.a[j].w;
    }
}
inline uint u32_2(device const uchar* p) {
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}
inline float produit(device const uchar* bl, uint p, thread const Morceau& m) {
    const uint n = p >> 3, l = 4 * (p & 7u);
    const uint wa = u32_2(bl + 64 * n + l), wb = u32_2(bl + 64 * n + 32 + l), wh = u32_2(bl + 128 + 32 * n + l);
    const uint4 va = uint4(wa, wa >> 8, wa >> 16, wa >> 24), vb = uint4(wb, wb >> 8, wb >> 16, wb >> 24);
    const uint4 vh = uint4(wh, wh >> 8, wh >> 16, wh >> 24);
    device const char* sc = (device const char*)(bl + 192 + 8 * n + (l >> 4));
    const float4 q0 = float4((va & 0xFu) | ((vh & 3u) << 4)), q1 = float4((vb & 0xFu) | (((vh >> 2) & 3u) << 4));
    const float4 q2 = float4(((va >> 4) & 0xFu) | (((vh >> 4) & 3u) << 4));
    const float4 q3 = float4(((vb >> 4) & 0xFu) | (((vh >> 6) & 3u) << 4));
    const float s = float(sc[0]) * (metal::dot(q0, m.a[0]) - 32.0f * m.s[0])
                  + float(sc[2]) * (metal::dot(q1, m.a[1]) - 32.0f * m.s[1])
                  + float(sc[4]) * (metal::dot(q2, m.a[2]) - 32.0f * m.s[2])
                  + float(sc[6]) * (metal::dot(q3, m.a[3]) - 32.0f * m.s[3]);
    return float(*(device const half*)(bl + 208)) * s;
}
""",
    # Q5_0 : comme Q4_0, plus le 5e bit du poids j (bit j de qh, 32 bits à +2) ; poids = d·q − 16·d.
    "Q5_0": """
constant constexpr uint OCTETS_B = 22, POIDS_B = 32, PARTS = 2;
struct Morceau { float4 a[2]; float4 c[2]; float s; };
inline void charger_x(device const float* x, uint b, uint p, thread Morceau& m) {
    device const float4* xl = (device const float4*)(x + b * 32 + 8 * p);
    m.a[0] = xl[0]; m.a[1] = xl[1]; m.c[0] = xl[4]; m.c[1] = xl[5];
    const float4 s = m.a[0] + m.a[1] + m.c[0] + m.c[1];
    m.s = s.x + s.y + s.z + s.w;
}
inline float produit(device const uchar* bl, uint p, thread const Morceau& m) {
    device const ushort* q = (device const ushort*)bl;                                  // aligné sur 2 octets
    const uint qh = uint(q[1]) | (uint(q[2]) << 16);
    const uint w0 = uint(q[3 + 4 * p]) | (uint(q[4 + 4 * p]) << 16), w1 = uint(q[5 + 4 * p]) | (uint(q[6 + 4 * p]) << 16);
    const uint bb = qh >> (8 * p), bh = qh >> (16 + 8 * p);
    const uint4 i4 = uint4(0, 1, 2, 3);
    const uint4 v0 = uint4(w0, w0 >> 8, w0 >> 16, w0 >> 24), v1 = uint4(w1, w1 >> 8, w1 >> 16, w1 >> 24);
    const uint4 b4 = uint4(bb), h4 = uint4(bh);
    const float s = metal::dot(float4((v0 & 0xFu) | (((b4 >> i4) & 1u) << 4)), m.a[0])
                  + metal::dot(float4((v1 & 0xFu) | (((b4 >> (i4 + 4)) & 1u) << 4)), m.a[1])
                  + metal::dot(float4(((v0 >> 4) & 0xFu) | (((h4 >> i4) & 1u) << 4)), m.c[0])
                  + metal::dot(float4(((v1 >> 4) & 0xFu) | (((h4 >> (i4 + 4)) & 1u) << 4)), m.c[1]);
    return float(*(device const half*)bl) * (s - 16.0f * m.s);
}
""",
    # Q5_K : comme Q4_K, plus 16 si le bit 2·jj (quartets bas) ou 2·jj + 1 (hauts) de qh[16h + i] est mis.
    "Q5_K": """
constant constexpr uint OCTETS_B = 176, POIDS_B = 256, PARTS = 8;
struct Morceau { float4 a[4]; float4 c[4]; float sa, sc; };
inline void charger_x(device const float* x, uint b, uint p, thread Morceau& m) {
    device const float4* xl = (device const float4*)(x + b * 256 + 64 * (p >> 1) + 16 * (p & 1u));
    float4 sa = 0.0f, sc = 0.0f;
    for (int i = 0; i < 4; i++) { m.a[i] = xl[i]; m.c[i] = xl[8 + i]; sa += m.a[i]; sc += m.c[i]; }
    m.sa = sa.x + sa.y + sa.z + sa.w; m.sc = sc.x + sc.y + sc.z + sc.w;
}
inline float produit(device const uchar* bl, uint p, thread const Morceau& m) {
    const uint jj = p >> 1, h = p & 1u;
    const uint4 q = *(device const uint4*)(bl + 48 + 32 * jj + 16 * h);                // alignés sur 16 octets
    const uint4 qh = *(device const uint4*)(bl + 16 + 16 * h);
    const half2 dd = *(device const half2*)bl;
    float sc0, m0, sc1, m1;
    echelle_k(bl + 4, 2 * jj, sc0, m0);
    echelle_k(bl + 4, 2 * jj + 1, sc1, m1);
    const uint qq[4] = {q.x, q.y, q.z, q.w}, hh[4] = {qh.x, qh.y, qh.z, qh.w};
    float lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < 4; k++) {
        const uint4 v = uint4(qq[k], qq[k] >> 8, qq[k] >> 16, qq[k] >> 24);
        const uint4 vh = uint4(hh[k], hh[k] >> 8, hh[k] >> 16, hh[k] >> 24);
        lo += metal::dot(float4((v & 0xFu) | (((vh >> (2 * jj)) & 1u) << 4)), m.a[k]);
        hi += metal::dot(float4(((v >> 4) & 0xFu) | (((vh >> (2 * jj + 1)) & 1u) << 4)), m.c[k]);
    }
    return float(dd.x) * (sc0 * lo + sc1 * hi) - float(dd.y) * (m0 * m.sa + m1 * m.sc);
}
""",
}
FORMATS_V2 = tuple(_PARTS_V2)

_ENTETE_V2 = """
inline void echelle_k(device const uchar* q, uint s, thread float& sc, thread float& mn) {
    if (s < 4) { sc = float(q[s] & 63u); mn = float(q[s + 4] & 63u); }
    else {
        sc = float((q[s + 4] & 0xFu) | ((q[s - 4] >> 6) << 4));
        mn = float((q[s + 4] >> 4) | ((q[s] >> 6) << 4));
    }
}
"""

# Jusqu'à trois matrices (sorties S0, S1, S2 ; G0, G1 groupes SIMD de RL lignes pour les deux premières), biais
# facultatifs ; y = [W0·x + b0 | W1·x + b1 | W2·x + b2].
_SOURCE_GEMV1 = """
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
    float acc[RL];
    for (int r = 0; r < RL; r++) acc[r] = 0.0f;
    for (uint u = fil; u < NB * PARTS; u += 32) {
        const uint b = u / PARTS, p = u % PARTS;
        Morceau mo;
        charger_x(x, b, p, mo);
        for (int r = 0; r < RL; r++)
            if (l0 + r < Sm) acc[r] += produit(W + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
    }
    const uint base = m == 0 ? 0u : (m == 1 ? S0 : S0 + S1);
    for (int r = 0; r < RL; r++) {
        float s = simd_sum(acc[r]);
        if (fil == 0 && l0 + r < Sm) {
            if (BIAIS) s += m == 0 ? b0[l0 + r] : (m == 1 ? b1[l0 + r] : b2[l0 + r]);   // (espaces d'adresses
            y[base + l0 + r] = s;                                                   //  différents : pas de pointeur commun)
        }
    }
"""

_SOURCE_PORTE_HAUT1 = """
    const uint fil = thread_index_in_simdgroup;
    const uint l0 = (threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup) * RL;
    if (l0 >= S0) return;
    constexpr uint NB = K / POIDS_B, RB = NB * OCTETS_B;
    float ag[RL], au[RL];
    for (int r = 0; r < RL; r++) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint u = fil; u < NB * PARTS; u += 32) {
        const uint b = u / PARTS, p = u % PARTS;
        Morceau mo;
        charger_x(x, b, p, mo);
        for (int r = 0; r < RL; r++)
            if (l0 + r < S0) {
                ag[r] += produit(wg + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
                au[r] += produit(wu + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
            }
    }
    for (int r = 0; r < RL; r++) {
        const float g = simd_sum(ag[r]), v = simd_sum(au[r]);
        if (fil == 0 && l0 + r < S0) h[l0 + r] = activation_lm(g, ACT) * v;
    }
"""

_GEMV1: dict = {}
NSG_V2 = 4
_VIDE: list = []


def _vide() -> mx.array:
    """Un float32 nul, calculé une fois : la place des biais absents. Un mx.zeros neuf à chaque appel était un
    lancement de plus (remplissage) à chaque projection sans biais, soit 2 ou 3 par couche en génération."""
    if not _VIDE:
        v = mx.zeros((1,), dtype=mx.float32)
        mx.eval(v)
        _VIDE.append(v)
    return _VIDE[0]


def _reglage_v2(colonnes: int) -> int:
    """Lignes par groupe SIMD : 2 pour les lignes courtes, 4 au-delà de 8 192 poids (mesuré, voir plus haut)."""
    return 4 if colonnes >= 8192 else 2


def gemv1(nom_type: str, x: mx.array, poids: list[mx.array], sorties: list[int], colonnes: int,
          biais: list[mx.array | None] | None = None) -> mx.array:
    """x (1, colonnes) float32 ; poids : 1 à 3 matrices (sorties_i, octets par ligne) uint8 au format `nom_type`
    (FORMATS_V2), de même largeur ; biais : None ou un vecteur float32 (sorties_i,) par matrice (tous ou aucun)
    → (1, Σ sorties) float32, les sorties des matrices bout à bout."""
    cle = ("gemv1", nom_type)
    if cle not in _GEMV1:
        _GEMV1[cle] = mx.fast.metal_kernel(
            name=f"lumen_f_gemv1_{nom_type.lower()}", input_names=["x", "w0", "w1", "w2", "b0", "b1", "b2"],
            output_names=["y"], header=_ENTETE_V2 + _PARTS_V2[nom_type], source=_SOURCE_GEMV1)
    nm = len(poids)
    rl = _reglage_v2(colonnes)
    groupes = [-(-s // rl) for s in sorties]
    ws = list(poids) + [poids[0]] * (3 - nm)
    avec_biais = biais is not None and all(b is not None for b in biais)
    vide = _vide()
    bs = ([b.astype(mx.float32) for b in biais] if avec_biais else []) + [vide] * (3 - (nm if avec_biais else 0))
    ss = list(sorties) + [0] * (3 - nm)
    gs = groupes + [0] * (3 - nm)
    total = sum(groupes)
    return _GEMV1[cle](
        inputs=[x.astype(mx.float32)] + ws + bs,
        template=[("K", colonnes), ("RL", rl), ("NSG", NSG_V2), ("NM", nm), ("S0", ss[0]), ("S1", ss[1]), ("S2", ss[2]),
                  ("G0", gs[0]), ("G1", gs[1]), ("BIAIS", int(avec_biais))],
        grid=(32, -(-total // NSG_V2) * NSG_V2, 1), threadgroup=(32, NSG_V2, 1), output_shapes=[(1, sum(sorties))],
        output_dtypes=[mx.float32])[0]


def gemv1_porte_haut(nom_type: str, x: mx.array, porte: mx.array, haut: mx.array, sorties: int, colonnes: int,
                     activation: str) -> mx.array:
    """x (1, colonnes) float32 ; porte et haut (sorties, octets par ligne) uint8 au format `nom_type` (FORMATS_V2)
    → h (1, sorties) = act(porte·x) ⊙ (haut·x), act : silu, gelu (tanh) ou gelu_erf."""
    cle = ("porte_haut1", nom_type)
    if cle not in _GEMV1:
        _GEMV1[cle] = mx.fast.metal_kernel(
            name=f"lumen_f_porte_haut1_{nom_type.lower()}", input_names=["x", "wg", "wu"], output_names=["h"],
            header=_ENTETE_V2 + _PARTS_V2[nom_type] + _ACTIVATIONS, source=_SOURCE_PORTE_HAUT1)
    rl = _reglage_v2(colonnes)
    groupes = -(-sorties // rl)
    return _GEMV1[cle](
        inputs=[x.astype(mx.float32), porte, haut],
        template=[("K", colonnes), ("RL", rl), ("NSG", NSG_V2), ("S0", sorties), ("ACT", _CODES_ACT[activation])],
        grid=(32, -(-groupes // NSG_V2) * NSG_V2, 1), threadgroup=(32, NSG_V2, 1), output_shapes=[(1, sorties)],
        output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# Experts en génération (un jeton, NK experts choisis) avec les parts v2 : moe1.
#   porte-haut : groupe SIMD = RL lignes d'un expert choisi, porte et haut lues avec le même x (une part chargée
#                sert aux 2·RL lignes) → h (NK, F) = act(porte·x) ⊙ (haut·x) ;
#   bas        : groupe SIMD = RL lignes de sortie, somme pondérée sur les NK experts (h de chacun) → y (1, D).
# Les noyaux MoE de noyaux.py (un groupe SIMD par ligne, morceaux de 16 poids) restent ceux de 2 à NT_MAX jetons.

_SOURCE_MOE1_GU = """
    const uint fil = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    const uint e = g / GPR;                                   // rang de l'expert choisi
    if (e >= NK) return;
    const uint l0 = (g % GPR) * RL;
    constexpr uint NB = D / POIDS_B, RB = NB * OCTETS_B;
    const size_t ex = size_t(ids[e]);
    device const uchar* Wg = wg + (ex * LG + l0) * RB;
    device const uchar* Wu = wu + (ex * LG + DU + l0) * RB;
    float ag[RL], au[RL];
    for (int r = 0; r < RL; r++) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint u = fil; u < NB * PARTS; u += 32) {
        const uint b = u / PARTS, p = u % PARTS;
        Morceau mo;
        charger_x(x, b, p, mo);
        for (int r = 0; r < RL; r++)
            if (l0 + r < F) {
                ag[r] += produit(Wg + r * RB + b * OCTETS_B, p, mo);
                au[r] += produit(Wu + r * RB + b * OCTETS_B, p, mo);
            }
    }
    for (int r = 0; r < RL; r++) {
        const float a = simd_sum(ag[r]), v = simd_sum(au[r]);
        if (fil == 0 && l0 + r < F) h[e * F + l0 + r] = act_ph(a, v, ACT, SITU_B, SITU_BL);
    }
"""

_SOURCE_MOE1_BAS = """
    const uint fil = thread_index_in_simdgroup;
    const uint l0 = (threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup) * RL;
    if (l0 >= D) return;
    constexpr uint NB = F / POIDS_B, RB = NB * OCTETS_B, U = NB * PARTS;
    float acc[RL];
    for (int r = 0; r < RL; r++) acc[r] = 0.0f;
    for (uint u = fil; u < NK * U; u += 32) {
        const uint e = u / U, v = u % U, b = v / PARTS, p = v % PARTS;
        Morceau mo;
        charger_x(h + e * F, b, p, mo);
        const float we = poids[e];
        device const uchar* W = wd + (size_t(ids[e]) * D + l0) * RB + b * OCTETS_B;
        for (int r = 0; r < RL; r++)
            if (l0 + r < D) acc[r] += we * produit(W + r * RB, p, mo);
    }
    for (int r = 0; r < RL; r++) {
        const float s = simd_sum(acc[r]);
        if (fil == 0 && l0 + r < D) y[l0 + r] = s;
    }
"""


MOE1_RL_GU, MOE1_RL_BAS = 2, 0         # lignes par groupe SIMD (porte-haut ; bas : 0 = _reglage_v2)


def moe1_possible(formats: tuple[str, str, str], D: int, F: int) -> bool:
    g, u, d = formats
    return g == u and g in FORMATS_V2 and d in FORMATS_V2 and D % 256 == 0 and F % 32 == 0 and (
        d not in ("Q4_K", "Q5_K", "Q6_K") or F % 256 == 0) and (g not in ("Q4_K", "Q5_K", "Q6_K") or D % 256 == 0)


def moe1(x: mx.array, wg: mx.array, wu: mx.array, wd: mx.array, formats: tuple[str, str, str], ids: mx.array,
         poids: mx.array, D: int, F: int, activation: str, fusionnes: bool = False,
         situ: tuple[float, float] | None = None) -> mx.array:
    """moe_natif pour UN jeton (ids, poids (1, k)) avec les parts v2 : même contrat (moe1_possible(formats, D, F))."""
    g, _, d = formats
    k = ids.shape[1]
    cles = (("moe1_gu", g), ("moe1_bas", d))
    if cles[0] not in _GEMV1:
        _GEMV1[cles[0]] = mx.fast.metal_kernel(
            name=f"lumen_f_moe1_gu_{g.lower()}", input_names=["x", "wg", "wu", "ids"], output_names=["h"],
            header=_ENTETE_V2 + _PARTS_V2[g] + _ACTIVATIONS, source=_SOURCE_MOE1_GU)
    if cles[1] not in _GEMV1:
        _GEMV1[cles[1]] = mx.fast.metal_kernel(
            name=f"lumen_f_moe1_bas_{d.lower()}", input_names=["h", "wd", "ids", "poids"], output_names=["y"],
            header=_ENTETE_V2 + _PARTS_V2[d], source=_SOURCE_MOE1_BAS)
    plats = ids.reshape(-1).astype(mx.int32)
    rl = MOE1_RL_GU
    gpr = -(-F // rl)
    groupes = gpr * k
    h = _GEMV1[cles[0]](
        inputs=[x.astype(mx.float32), wg, wu, plats],
        template=[("D", D), ("F", F), ("RL", rl), ("NSG", NSG_V2), ("NK", k), ("GPR", gpr),
                  ("LG", 2 * F if fusionnes else F), ("DU", F if fusionnes else 0), ("ACT", _CODES_ACT[activation])]
                 + _gabarit_situ(situ),
        grid=(32, -(-groupes // NSG_V2) * NSG_V2, 1), threadgroup=(32, NSG_V2, 1), output_shapes=[(k, F)],
        output_dtypes=[mx.float32])[0]
    rl_b = MOE1_RL_BAS or _reglage_v2(F * k)
    groupes_b = -(-D // rl_b)
    return _GEMV1[cles[1]](
        inputs=[h, wd, plats, poids.reshape(-1).astype(mx.float32)],
        template=[("D", D), ("F", F), ("RL", rl_b), ("NSG", NSG_V2), ("NK", k)],
        grid=(32, -(-groupes_b // NSG_V2) * NSG_V2, 1), threadgroup=(32, NSG_V2, 1), output_shapes=[(1, D)],
        output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# Lecture d'un prompt : porte, haut et activation (FFN) entre deux produits float16, en un noyau : porte_haut16.
# g et u (T, F) float16 sont les sorties des produits (x / s)·Wᵀ ; h = act(g·s) ⊙ (u·s) est calculé en float32, puis
# rendu directement sous la forme qu'attend le produit suivant (bas) : h / s_h en float16 et s_h (puissance de deux,
# comme echelle_f16). Au lieu de deux remises en float32 (T × F × 4 octets écrits chacune), de l'activation et de la
# mise à l'échelle de h : ~4 fois moins d'octets lus et écrits (Qwen2.5-Coder 7B, 1 024 jetons : ≈ 1,7 ms par couche
# au lieu de ≈ 5,8).

_SOURCE_PORTE_HAUT16 = """
    const uint t = thread_position_in_grid.y;
    const uint i0 = thread_position_in_threadgroup.x, nf = threads_per_threadgroup.x;
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    device const half4* gr = (device const half4*)(g + size_t(t) * (FUSION ? 2 * F : F));
    device const half4* ur = (device const half4*)(FUSION ? g + size_t(t) * 2 * F + F : u + size_t(t) * F);
    const float st = s[t];
    float m = 0.0f;
    for (uint i = i0; i < F / 4; i += nf) {
        const float4 a = float4(gr[i]) * st, b = float4(ur[i]) * st;
        const float4 hv = float4(act_ph(a.x, b.x, ACT, SITU_B, SITU_BL), act_ph(a.y, b.y, ACT, SITU_B, SITU_BL),
                                 act_ph(a.z, b.z, ACT, SITU_B, SITU_BL), act_ph(a.w, b.w, ACT, SITU_B, SITU_BL));
        const float4 v = metal::fabs(hv);
        m = metal::max(m, metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w)));
    }
    threadgroup float parts[32];
    m = simd_max(m);
    if (fil == 0) parts[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = fil < (nf + 31) / 32 ? parts[fil] : 0.0f;
        v = simd_max(v);
        if (fil == 0) parts[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = parts[0];
    float sh = 1.0f;
    if (m > 0.0f && metal::isfinite(m)) {
        int e;
        metal::frexp(m, e);
        sh = metal::ldexp(1.0f, e);
    }
    const float inv = 1.0f / sh;
    device half4* hr = (device half4*)(h + size_t(t) * F);
    for (uint i = i0; i < F / 4; i += nf) {
        const float4 a = float4(gr[i]) * st, b = float4(ur[i]) * st;
        const float4 hv = float4(act_ph(a.x, b.x, ACT, SITU_B, SITU_BL), act_ph(a.y, b.y, ACT, SITU_B, SITU_BL),
                                 act_ph(a.z, b.z, ACT, SITU_B, SITU_BL), act_ph(a.w, b.w, ACT, SITU_B, SITU_BL));
        hr[i] = half4(hv * inv);
    }
    if (i0 == 0) sh_out[t] = sh;
"""

_PORTE_HAUT16: dict = {}


def porte_haut16(g: mx.array, u: mx.array | None, s: mx.array, activation: str,
                 situ: tuple[float, float] | None = None) -> tuple[mx.array, mx.array]:
    """g, u (T, F) float16 (F multiple de 4), s (T, 1) float32 → (act(g·s) ⊙ (u·s) / s_h en float16, s_h (T, 1)).
    u None : g (T, 2F) porte la porte puis le haut sur chaque ligne (experts à porte et haut fusionnés)."""
    if "k" not in _PORTE_HAUT16:
        _PORTE_HAUT16["k"] = mx.fast.metal_kernel(
            name="lumen_f_porte_haut16", input_names=["g", "u", "s"], output_names=["h", "sh_out"],
            header=_ACTIVATIONS, source=_SOURCE_PORTE_HAUT16)
    T, F = g.shape
    if u is None:
        F //= 2
    nf = 256 if F >= 2048 else (128 if F >= 512 else 32)
    return _PORTE_HAUT16["k"](inputs=[g, g if u is None else u, s],
                              template=[("F", F), ("ACT", _CODES_ACT[activation]), ("FUSION", int(u is None))]
                              + _gabarit_situ(situ),
                              grid=(nf, T, 1), threadgroup=(nf, 1, 1), output_shapes=[(T, F), (T, 1)],
                              output_dtypes=[mx.float16, mx.float32])


# Experts en lecture de prompt : somme pondérée par jeton des sorties du bas, rangées par expert (paires triées),
# en un noyau : y[t] = Σ_r poids[t, r] · s[p] · bas16[p], p = inverse[t·k + r] (place de la paire dans le tri).
_SOURCE_COMBINER = """
    const uint d4 = thread_position_in_grid.x, t = thread_position_in_grid.y;
    if (d4 >= D / 4) return;
    float4 acc = 0.0f;
    for (uint r = 0; r < NK; r++) {
        const uint p = inverse[t * NK + r];
        const float w = poids[t * NK + r] * s[p];
        acc += w * float4(((device const half4*)(y + size_t(p) * D))[d4]);
    }
    ((device float4*)(sortie + size_t(t) * D))[d4] = acc;
"""


def combiner_experts(y16: mx.array, s: mx.array, poids: mx.array, inverse: mx.array) -> mx.array:
    """y16 (T·k, D) float16 en ordre trié, s (T·k, 1) float32 (facteur de chaque ligne), poids (T, k) float32,
    inverse (T·k,) : place de la paire (t, r) dans le tri → (T, D) float32."""
    if "combiner" not in _PORTE_HAUT16:
        _PORTE_HAUT16["combiner"] = mx.fast.metal_kernel(
            name="lumen_f_combiner_experts", input_names=["y", "s", "poids", "inverse"], output_names=["sortie"],
            source=_SOURCE_COMBINER)
    T, k = poids.shape
    D = y16.shape[-1]
    return _PORTE_HAUT16["combiner"](
        inputs=[y16, s, poids.astype(mx.float32), inverse.astype(mx.uint32)], template=[("D", D), ("NK", k)],
        grid=(D // 4, T, 1), threadgroup=(min(256, D // 4), 1, 1), output_shapes=[(T, D)],
        output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# Attention d'une requête (génération) sur un cache float16 rangé (positions, têtes kv · D) : attention1.
# mx.fast.scaled_dot_product_attention traite chaque tête de requête à part et relit K et V pour chacune (GQA : 7 fois
# pour Qwen2.5 7B) : ≈ 107 µs par couche à 2 300 clés sur le M5 (≈ 44 Go/s), 3 ms par jeton sur 28 couches. Ici, deux
# passes (« flash-decoding ») :
#   1. groupe = (tête kv, bloc de BK clés, lot de GS têtes de requête du groupe GQA) ; dans un groupe SIMD, chaque fil
#      prend une clé (ligne K lue en entier, puis produits avec les GS requêtes), softmax en ligne par tranches de 32
#      clés, puis chaque fil accumule DV/32 composantes de la sortie (lignes V lues par tout le groupe SIMD) ; les
#      groupes SIMD du groupe se combinent en mémoire partagée → (max, somme, sortie partielle) par tête et par bloc ;
#   2. combinaison des blocs par tête de requête → (H, DV) float32.
# Visibilité : clé j visible si pk_j ≤ pq et (pas de fenêtre ou pq − pk_j < W) ; pk_j = j, ou les positions données
# (cache circulaire de Gemma 4) ; pq = position de la requête (n − 1 par défaut).

_SOURCE_ATTENTION1_P1 = """
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint blk = threadgroup_position_in_grid.y;
    const uint hk = threadgroup_position_in_grid.z / NLOTS, lot = threadgroup_position_in_grid.z % NLOTS;
    // Cache linéaire et position de requête donnée (jeton rejoué, cache de capacité fixe) : les clés au-delà de pq
    // sont cachées par la causalité ; la boucle s'arrête donc à pq + 1 (rien n'est lu au-delà).
    const int pq = PQ_DONNEE ? posq[0] : nv[0] - 1;
    const int n = (PQ_DONNEE && !POSK) ? metal::min(nv[0], pq + 1) : nv[0];
    const float ech = ECHELLE;
    constexpr uint G = H / HKV, DPF = DV / 32;
    const uint h0 = hk * G + lot * GS;                       // première tête de requête du lot
    const int debut = int(blk * BK);
    float m[GS], l[GS], o[GS][DPF];
    for (int g = 0; g < GS; g++) { m[g] = -INFINITY; l[g] = 0.0f; for (uint d = 0; d < DPF; d++) o[g][d] = 0.0f; }
    for (int c = debut + int(sg) * 32; c < min(n, debut + int(BK)); c += int(NSG) * 32) {
        const int j = c + int(fil);
        float s[GS];
        bool visible = j < n;
        if (visible) {
            const int pk = POSK ? posk[j] : j;
            visible = pk <= pq && (W == 0 || pq - pk < W);
        }
        for (int g = 0; g < GS; g++) s[g] = 0.0f;
        if (visible) {
            device const half4* kr = (device const half4*)(k + (size_t(j) * HKV + hk) * D);
            for (uint d4 = 0; d4 < D / 4; d4++) {
                const float4 kv = float4(kr[d4]);
                for (int g = 0; g < GS; g++)
                    s[g] += metal::dot(kv, *(device const float4*)(q + (h0 + g) * D + 4 * d4));
            }
        }
        for (int g = 0; g < GS; g++) {
            const float sc = visible ? s[g] * ech : -INFINITY;
            const float mc = simd_max(sc);
            const float mn = metal::max(m[g], mc);
            if (mn == -INFINITY) { s[g] = 0.0f; continue; }        // rien de visible encore
            const float a = metal::exp(m[g] - mn);
            const float p = visible ? metal::exp(sc - mn) : 0.0f;
            l[g] = l[g] * a + simd_sum(p);
            m[g] = mn;
            for (uint d = 0; d < DPF; d++) o[g][d] *= a;
            s[g] = p;
        }
        const int nc = min(32, n - c);
        for (int t = 0; t < nc; t++) {
            device const half* vr = v + (size_t(c + t) * HKV + hk) * DV + fil * DPF;
            float vv[DPF];
            for (uint d = 0; d < DPF; d++) vv[d] = float(vr[d]);
            for (int g = 0; g < GS; g++) {
                const float p = simd_shuffle(s[g], ushort(t));
                for (uint d = 0; d < DPF; d++) o[g][d] = metal::fma(p, vv[d], o[g][d]);
            }
        }
    }
    // combinaison des groupes SIMD du groupe (mémoire partagée), puis écriture du bloc
    threadgroup float tm[NSG][GS], tl[NSG][GS];
    threadgroup float to[NSG][GS][DV];
    for (int g = 0; g < GS; g++) {
        if (fil == 0) { tm[sg][g] = m[g]; tl[sg][g] = l[g]; }
        for (uint d = 0; d < DPF; d++) to[sg][g][fil * DPF + d] = o[g][d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint nb = threadgroups_per_grid.y;
        for (int g = 0; g < GS; g++) {
            float M = -INFINITY;
            for (uint i = 0; i < NSG; i++) M = metal::max(M, tm[i][g]);
            float L = 0.0f, od[DPF];
            for (uint d = 0; d < DPF; d++) od[d] = 0.0f;
            for (uint i = 0; i < NSG; i++) {
                const float a = M == -INFINITY ? 0.0f : metal::exp(tm[i][g] - M);
                L += tl[i][g] * a;
                for (uint d = 0; d < DPF; d++) od[d] += to[i][g][fil * DPF + d] * a;
            }
            device float* dst = parts + ((h0 + g) * nb + blk) * (DV + 2);
            for (uint d = 0; d < DPF; d++) dst[fil * DPF + d] = od[d];
            if (fil == 0) { dst[DV] = M; dst[DV + 1] = L; }
        }
    }
"""

_SOURCE_ATTENTION1_P2 = """
    const uint d = thread_position_in_grid.x, h = thread_position_in_grid.y;
    if (d >= DV) return;
    const uint nb = uint((nv[0] + BK - 1) / BK);                   // blocs de la première passe (pas des parts)
    const uint nu = BORNE ? uint((metal::min(nv[0], posq[0] + 1) + BK - 1) / BK) : nb;   // blocs qui ont des clés
    float M = -INFINITY;
    for (uint b = 0; b < nu; b++) M = metal::max(M, parts[(h * nb + b) * (DV + 2) + DV]);
    float L = 0.0f, acc = 0.0f;
    if (M != -INFINITY)
        for (uint b = 0; b < nu; b++) {
            device const float* p = parts + (h * nb + b) * (DV + 2);
            const float a = metal::exp(p[DV] - M);
            L += p[DV + 1] * a;
            acc += p[d] * a;
        }
    y[h * DV + d] = L > 0.0f ? acc / L : 0.0f;
"""

_ATTENTION1: dict = {}


def attention1_possible(H: int, Hkv: int, D: int, Dv: int) -> bool:
    return H % Hkv == 0 and D % 32 == 0 and Dv % 32 == 0 and D <= 512 and Dv <= 512


def attention1(q: mx.array, k: mx.array, v: mx.array, echelle: float, fenetre: int | None = None,
               pos_q: mx.array | None = None, pos_k: mx.array | None = None) -> mx.array:
    """q (1, H, D) float32 ; k (n, Hkv, D) et v (n, Hkv, Dv) float16 (lignes du cache) ; pos_q (1,) int32 (défaut :
    n − 1) ; pos_k (n,) int32 (défaut : j) → (1, H, Dv) float32, attention causale (et fenêtre glissante)."""
    _, H, D = q.shape
    n, Hkv, _ = k.shape
    Dv = v.shape[2]
    G = H // Hkv
    nsg, bk = ATT1_LONG if n > 1024 else ATT1_COURT
    gs = G
    while gs > 1 and (gs * Dv // 32 > 64 or nsg * gs * Dv * 4 > 24576 or G % gs):
        gs -= 1                                     # registres (GS·DV/32 ≤ 64) et mémoire partagée (≤ 24 Ko)
    nlots = G // gs
    nb = max(1, -(-n // bk))
    # Rien n'est calculé sur la puce pour préparer l'appel (un petit calcul de plus, mx.concatenate par exemple,
    # était un lancement de plus dans la chaîne d'un jeton) : le nombre de clés est un tableau feuille, l'échelle
    # une constante de la source (une par modèle).
    p1 = _noyau_attention1_p1(float(echelle))
    if "p2" not in _ATTENTION1:
        _ATTENTION1["p2"] = mx.fast.metal_kernel(name="lumen_f_attention1_p2", input_names=["parts", "nv", "posq"],
                                                 output_names=["y"], source=_SOURCE_ATTENTION1_P2)
    p2 = _ATTENTION1["p2"]
    nv = mx.array([n], dtype=mx.int32)
    posq = pos_q.reshape(-1) if pos_q is not None else nv
    posk = pos_k.reshape(-1) if pos_k is not None else nv
    parts = p1(inputs=[q, k, v, nv, posq, posk],
               template=[("H", H), ("HKV", Hkv), ("D", D), ("DV", Dv), ("GS", gs), ("NLOTS", nlots), ("NSG", nsg),
                         ("BK", bk), ("W", int(fenetre or 0)), ("POSK", int(pos_k is not None)),
                         ("PQ_DONNEE", int(pos_q is not None))],
               grid=(32 * nsg, nb, Hkv * nlots), threadgroup=(32 * nsg, 1, 1),
               output_shapes=[(H * nb * (Dv + 2),)], output_dtypes=[mx.float32])[0]
    tx = min(Dv, 256)
    borne = int(pos_q is not None and pos_k is None)
    return p2(inputs=[parts, nv, posq], template=[("DV", Dv), ("BK", bk), ("BORNE", borne)], grid=(Dv, H, 1),
              threadgroup=(tx, 1, 1), output_shapes=[(1, H, Dv)], output_dtypes=[mx.float32])[0]


# (groupes SIMD, clés par groupe) : mesuré dans Qwen2.5-Coder 7B (27/11/2026, A/B entrelacé, par jeton) : à 2 300
# clés, 4 × 128 : 43,6 ms (sdpa 45,1 ; 2 × 64 : 43,9) ; à 400 clés, 2 × 64 : 41,1 ms (sdpa 41,8 ; 4 × 128 : 41,5).
ATT1_LONG, ATT1_COURT = (4, 128), (2, 64)


def _noyau_attention1_p1(echelle: float):
    cle = ("p1", float(echelle))
    if cle not in _ATTENTION1:
        _ATTENTION1[cle] = mx.fast.metal_kernel(
            name="lumen_f_attention1_p1", input_names=["q", "k", "v", "nv", "posq", "posk"], output_names=["parts"],
            source=_SOURCE_ATTENTION1_P1.replace("ECHELLE", f"{float(echelle):.9e}f"))
    return _ATTENTION1[cle]


# ---------------------------------------------------------------------------------------------------------------
# Génération : RoPE de q et k, et k, v prêts pour le cache, en un noyau : rope_qkv1.
# Pour un jeton, F.rope (transpositions, mx.fast.rope) deux fois puis la conversion de k et v au type du cache faisaient
# 4 à 6 lancements par couche ; ici un seul. cos et sin des angles p·θ_i viennent du processeur (float64 arrondis en
# float32 : exacts, comme la table de F.rope pour les positions quelconques). Modes « neox » (paires (i, i + dims/2))
# et « normal » (paires adjacentes) ; composantes au-delà de dims recopiées.
# Jeton rejoué (F.rejouable : la position est un tenseur de la puce) : ANGLES, les angles sont calculés dans le noyau à
# partir de la position et de θ_i = θh + θl (deux float32, θ_i calculé en float64 sur le processeur). p·θh est pris
# en double-float (le produit arrondi, plus son erreur exacte par fma), puis cos et sin de la partie haute corrigés au
# second ordre par la partie basse : le même résultat que l'angle float64 arrondi, à l'ulp près (tests/test_calcul_mlx).

_SOURCE_ROPE_QKV1 = """
    const uint d = thread_position_in_grid.x, h = thread_position_in_grid.y;
    if (h < H + HKV) {
        if (d >= D) return;
        device const float* src = h < H ? q + h * D : k + (h - H) * D;
        float v_;
        if (d < DIMS) {
            uint j; float a, b, sg;
            if (NEOX) { j = d % (DIMS / 2); a = src[d]; b = d < DIMS / 2 ? src[d + DIMS / 2] : src[d - DIMS / 2];
                        sg = d < DIMS / 2 ? -1.0f : 1.0f; }
            else { j = d / 2; a = src[d]; b = (d & 1u) ? src[d - 1] : src[d + 1]; sg = (d & 1u) ? 1.0f : -1.0f; }
            float c_, s_;
            if (ANGLES) {
                const float p = float(pos[0]), th = cs[j];
                const float ph = p * th;
                const float pe = metal::fma(p, th, -ph) + p * sn[j];          // reste exact du produit + partie basse
                const float c0 = metal::precise::cos(ph), s0 = metal::precise::sin(ph);
                const float r = 1.0f - 0.5f * pe * pe;
                c_ = c0 * r - s0 * pe;
                s_ = s0 * r + c0 * pe;
            } else {
                c_ = cs[j]; s_ = sn[j];
            }
            v_ = a * c_ + sg * b * s_;
        } else {
            v_ = src[d];
        }
        if (h < H) q_out[h * D + d] = v_;
        else k_out[(h - H) * D + d] = OUT(v_);
    } else {
        const uint i = (h - H - HKV) * D + d;
        if (d < D && i < HKV * DV) v_out[i] = OUT(v[i]);
    }
"""

_ROPE_QKV1: dict = {}


def rope_qkv1(q: mx.array, k: mx.array, v: mx.array, cos: mx.array, sin: mx.array, H: int, Hkv: int, D: int,
              Dv: int, dims: int, neox: bool, dtype_cache=mx.float16,
              pos: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
    """q (1, H·D), k (1, Hkv·D), v (1, Hkv·Dv) float32 ; cos, sin (dims / 2,) float32 → (q tourné (1, H, D) float32,
    k tourné (1, Hkv·D) et v (1, Hkv·Dv) au type du cache). pos (1,) int32 donné : cos et sin sont alors θh et θl
    (θ_i = θh + θl), et les angles pos·θ_i sont calculés dans le noyau (ANGLES, voir plus haut)."""
    if "k" not in _ROPE_QKV1:
        _ROPE_QKV1["k"] = mx.fast.metal_kernel(
            name="lumen_f_rope_qkv1", input_names=["q", "k", "v", "cs", "sn", "pos"],
            output_names=["q_out", "k_out", "v_out"], source=_SOURCE_ROPE_QKV1)
    lignes_v = -(-(Hkv * Dv) // D)
    angles = pos is not None
    return tuple(_ROPE_QKV1["k"](
        inputs=[q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), cos, sin,
                pos.reshape(-1).astype(mx.int32) if angles else cos],
        template=[("H", H), ("HKV", Hkv), ("D", D), ("DV", Dv), ("DIMS", dims), ("NEOX", int(neox)),
                  ("OUT", dtype_cache), ("ANGLES", int(angles))],
        grid=(D, H + Hkv + lignes_v, 1), threadgroup=(min(D, 128), 1, 1),
        output_shapes=[(1, H, D), (1, Hkv * D), (1, Hkv * Dv)], output_dtypes=[mx.float32, dtype_cache, dtype_cache]))

