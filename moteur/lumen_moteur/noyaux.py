# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Noyaux Metal maison (mx.fast.metal_kernel) pour la génération mot à mot.

  moe_q2(x, arene, places, poids) -> y
      Experts routés d'une couche, calculés DIRECTEMENT sur les blocs Q2_0 de l'arène du cache d'experts (aucune
      copie, aucune conversion) : x (T, 2560) float32 ; arene (places, 1 382 400) uint8 ; places (T, k) int32 =
      place de chaque expert choisi ; poids (T, k) float32 = poids du routeur. Rend (T, 2560) float32 =
      Σ_k poids·D_e(silu(G_e·x) ⊙ U_e·x). Deux noyaux : gate + up + SwiGLU, puis down + somme pondérée.

Format Q2_0 (docs/formats.md) : blocs de 64 poids = d (half) + 16 octets de codes 2 bits (poids j : octet 2 + j/4,
bits 2·(j % 4)) ; w = (code − 1)·d. Une place = [gate 640 × 2560 | up 640 × 2560 | down 2560 × 640], lignes de
40 blocs (720 o) pour gate/up et de 10 blocs (180 o) pour down.

Calcul : un groupe SIMD (32 fils) par ligne de sortie ; chaque fil traite des quarts de bloc (16 poids = 4 octets de
codes) et accumule d·(Σ c_j·x_j − Σ x_j) en float32 ; réduction par simd_sum. Activations et sommes en float32.

  gemv(type, x, w, lignes, colonnes) -> y           projection dense lue dans son format GGUF (IQ4_XS, Q3_K, Q5_K,
                                                    BF16, i-quants IQ1/IQ2/IQ3 ; Q8_0 et Q4_K existent mais l'affine
                                                    de MLX est plus rapide)
  dequantifier(type, w, lignes, colonnes, dtype)    matrice entière (lecture du prompt), valeurs exactes de ggml
  experts_affines(arene, places)                    experts de l'arène → affine 2 bits de MLX (lecture du prompt)

  moe_experts(x, arene, places, poids, disp)        experts de N'IMPORTE QUEL format de FORMATS_GPU (Q2_K, Q4_0…),
                                                    un format par projection, lus dans l'arène (génération)
  experts_dequantifies(arene, places, disp)         experts de l'arène → float16 (lecture d'un long prompt)

Chaque format est décrit par un « chargeur » Metal (_CHARGES_SRC) : 16 poids consécutifs d'une ligne → 16 codes et
(a, b) tels que poids = a·code + b. Le même chargeur sert aux GEMV, aux déquantifications et aux noyaux MoE. 23
formats, dont les i-quants IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS et IQ3_S (grilles de ggml en mémoire constante,
seulement dans les noyaux qui en ont besoin : _entete).
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

D, F = 2560, 640                    # dimension cachée, largeur d'un expert
MAT = F * D // 64 * 18              # 460 800 octets par matrice d'expert
PLACE = 3 * MAT                     # 1 382 400 octets par expert

_ENTETE = """
// 16 poids d'un quart de bloc Q2_0 : Σ code_j·x_j (codes 2 bits, petit-boutiste) et Σ x_j
inline void quart_q2(uint c, thread const float4* xv, thread float& s1, thread float& s0) {
    float a = 0.0f, b = 0.0f;
    for (int i = 0; i < 4; i++) {
        const float4 v = xv[i];
        const uint o = c >> (8 * i);
        a += float(o & 3u) * v.x + float((o >> 2) & 3u) * v.y + float((o >> 4) & 3u) * v.z + float((o >> 6) & 3u) * v.w;
        b += v.x + v.y + v.z + v.w;
    }
    s1 = a; s0 = b;
}
inline uint codes_q2(device const uchar* bloc, uint quart) {
    device const ushort* p = (device const ushort*)(bloc + 2 + 4 * quart);   // aligné sur 2 octets
    return uint(p[0]) | (uint(p[1]) << 16);
}
"""

# gate + up + SwiGLU : grille (32, F, T·NK) ; h[e, ligne] = silu(G·x)·(U·x)
_SOURCE_GU = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;               // paire (jeton, rang) = t·NK + rang
    const uint t = e / NK;
    const size_t base = size_t(places[e]) * PLACE + size_t(ligne) * (D / 64 * 18);
    device const uchar* Wg = arene + base;
    device const uchar* Wu = arene + base + MAT;
    device const float4* xx = (device const float4*)(x + t * D);
    float ag = 0.0f, au = 0.0f;
    for (uint q = fil; q < D / 16; q += 32) {
        float4 xv[4] = {xx[4 * q], xx[4 * q + 1], xx[4 * q + 2], xx[4 * q + 3]};
        device const uchar* bg = Wg + (q >> 2) * 18;
        device const uchar* bu = Wu + (q >> 2) * 18;
        float sg, su, s0;
        quart_q2(codes_q2(bg, q & 3u), xv, sg, s0);
        quart_q2(codes_q2(bu, q & 3u), xv, su, s0);
        ag += float(*(device const half*)bg) * (sg - s0);
        au += float(*(device const half*)bu) * (su - s0);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (fil == 0) h[e * F + ligne] = (ag / (1.0f + metal::exp(-ag))) * au;
"""

# down + somme pondérée des NK experts : grille (32, D, T) ; y[t, ligne] = Σ_rang poids·(D_e·h)
_SOURCE_DOWN = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    const uint t = thread_position_in_grid.z;
    constexpr uint QL = F / 16;                              // quarts de bloc par ligne (40)
    float acc = 0.0f;
    for (uint i = fil; i < NK * QL; i += 32) {
        const uint rang = i / QL, q = i % QL;
        const uint e = t * NK + rang;
        device const uchar* b = arene + size_t(places[e]) * PLACE + DEBUT_D + size_t(ligne) * (F / 64 * 18)
                                + (q >> 2) * 18;
        device const float4* hh = (device const float4*)(h + e * F + q * 16);
        float4 hv[4] = {hh[0], hh[1], hh[2], hh[3]};
        float s1, s0;
        quart_q2(codes_q2(b, q & 3u), hv, s1, s0);
        acc += poids[e] * float(*(device const half*)b) * (s1 - s0);
    }
    acc = simd_sum(acc);
    if (fil == 0) y[t * D + ligne] = acc;
"""

_GU = mx.fast.metal_kernel(name="lumen_moe_q2_gu", input_names=["x", "arene", "places"], output_names=["h"],
                           header=_ENTETE, source=_SOURCE_GU)
_DOWN = mx.fast.metal_kernel(name="lumen_moe_q2_down", input_names=["h", "arene", "places", "poids"],
                             output_names=["y"], header=_ENTETE, source=_SOURCE_DOWN)


def moe_q2(x: mx.array, arene: mx.array, places: mx.array, poids: mx.array, disp: "Disposition | None" = None) -> mx.array:
    """x (T, D) float32, arene (P, place) uint8, places (T, k) int32, poids (T, k) float32 → (T, D) float32.
    disp : rangement d'une place (par défaut celui de Flash-Next : 3 matrices Q2_0 de 460 800 octets à la suite)."""
    T, k = places.shape
    d, f = (D, F) if disp is None else (disp.D, disp.F)
    mat, place, debut_d = (MAT, PLACE, 2 * MAT) if disp is None else (disp.debuts[1], disp.place, disp.debuts[2])
    gabarit = [("NK", k), ("D", d), ("F", f), ("MAT", mat), ("PLACE", place), ("DEBUT_D", debut_d)]
    h = _GU(inputs=[x.astype(mx.float32), arene, places.reshape(-1)], template=gabarit,
            grid=(32, f, T * k), threadgroup=(32, 8, 1), output_shapes=[(T * k, f)], output_dtypes=[mx.float32])[0]
    return _DOWN(inputs=[h, arene, places.reshape(-1), poids.reshape(-1).astype(mx.float32)], template=gabarit,
                 grid=(32, d, T), threadgroup=(32, 8, 1), output_shapes=[(T, d)], output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# Projections denses lues DIRECTEMENT dans leur format GGUF (IQ4_XS, Q3_K) : 3,8 et 2,5 fois moins d'octets lus par
# jeton qu'en float16 ou en affine 8 bits. y[t, ligne] = Σ_i W[ligne, i]·x[t, i], pour NT jetons (NT petit).
# Un groupe SIMD par ligne ; chaque fil traite des morceaux de 16 poids ; accumulation float32, réduction simd_sum.

_ENTETE_DENSE = """
constant float TABLE_IQ4[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
                                1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f};
inline uint u16x2(device const uchar* p) {        // 4 octets alignés sur 2 → uint petit-boutiste
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}
"""

# IQ4_XS : bloc de 256 poids = d (half) | scales_h (u16) | scales_l[4] | qs[128]. Morceau c (16 poids) : bloc c/16,
# sous-bloc ib = (c/2) % 8, moitié mo = c % 2 → octets qs[16·ib + 8·mo …+8] : quartets bas = poids 32·ib + 8·mo + i,
# quartets hauts = poids 32·ib + 16 + 8·mo + i.
_SOURCE_IQ4XS = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    constexpr uint NB = K / 256;
    threadgroup float table[16];
    const uint tid = thread_index_in_threadgroup;
    if (tid < 16) table[tid] = TABLE_IQ4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ligne >= LIGNES) return;
    device const uchar* W = w + size_t(ligne) * (NB * 136);
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (uint c = fil; c < NB * 16; c += 32) {
        const uint sb = c >> 4, ib = (c >> 1) & 7u, mo = c & 1u;
        device const uchar* bl = W + sb * 136;
        const float d = float(*(device const half*)bl);
        const uint sh = uint(*(device const ushort*)(bl + 2));
        const uint ls = ((uint(bl[4 + (ib >> 1)]) >> (4 * (ib & 1u))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(int(ls) - 32);
        const uint2 qq = *(device const uint2*)(bl + 8 + ib * 16 + mo * 8);
        float wb[8], wh[8];
        for (int i = 0; i < 4; i++) {
            const uint o0 = (qq.x >> (8 * i)) & 0xFFu, o1 = (qq.y >> (8 * i)) & 0xFFu;
            wb[i] = table[o0 & 0xFu]; wh[i] = table[o0 >> 4];
            wb[4 + i] = table[o1 & 0xFu]; wh[4 + i] = table[o1 >> 4];
        }
        const uint i0 = sb * 256 + ib * 32 + mo * 8;
        for (int t = 0; t < NT; t++) {
            device const float4* xb = (device const float4*)(x + t * K + i0);
            device const float4* xh = (device const float4*)(x + t * K + i0 + 16);
            const float4 b0 = xb[0], b1 = xb[1], h0 = xh[0], h1 = xh[1];
            const float s = wb[0] * b0.x + wb[1] * b0.y + wb[2] * b0.z + wb[3] * b0.w
                          + wb[4] * b1.x + wb[5] * b1.y + wb[6] * b1.z + wb[7] * b1.w
                          + wh[0] * h0.x + wh[1] * h0.y + wh[2] * h0.z + wh[3] * h0.w
                          + wh[4] * h1.x + wh[5] * h1.y + wh[6] * h1.z + wh[7] * h1.w;
            acc[t] += dl * s;
        }
    }
    for (int t = 0; t < NT; t++) {
        const float s = simd_sum(acc[t]);
        if (fil == 0) y[t * LIGNES + ligne] = s;
    }
"""

# Q3_K : bloc de 256 poids = hmask[32] | qs[64] | scales[12] | d (half). Morceau c (16 poids) : bloc c/16, moitié
# n = (c/8) % 2, positions p = 4·(c % 8) … +3 dans la moitié ; pour chaque passe j (0 à 3), poids 128n + 32j + p + i,
# code bas = (qs[32n + p + i] >> 2j) & 3, bit haut = bit 4n + j de hmask[p + i] (inversé : q = bas − (bit ? 0 : 4)),
# sous-bloc s = 8n + 2j + p/16 ; w = d·(échelle_s − 32)·q.
_SOURCE_Q3K = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    constexpr uint NB = K / 256;
    if (ligne >= LIGNES) return;
    device const uchar* W = w + size_t(ligne) * (NB * 110);
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (uint c = fil; c < NB * 16; c += 32) {
        const uint sb = c >> 4, n = (c >> 3) & 1u, p = 4 * (c & 7u), hh = p >> 4;
        device const uchar* bl = W + sb * 110;
        const float d = float(*(device const half*)(bl + 108));
        const uint qs = u16x2(bl + 32 + 32 * n + p);
        const uint hm = u16x2(bl + p);
        device const uchar* sc = bl + 96;
        const uint i0 = sb * 256 + 128 * n + p;
        for (uint j = 0; j < 4; j++) {
            const uint s = 8 * n + 2 * j + hh;
            const uint bas = (s < 8) ? (uint(sc[s]) & 0xFu) : (uint(sc[s - 8]) >> 4);
            const uint haut = (uint(sc[8 + (s & 3u)]) >> (2 * (s >> 2))) & 3u;
            const float dj = d * float(int(bas | (haut << 4)) - 32);
            float q[4];
            for (int i = 0; i < 4; i++) {
                const int lo = int((qs >> (8 * i + 2 * j)) & 3u);
                const int bit = int((hm >> (8 * i + 4 * n + j)) & 1u);
                q[i] = float(lo - (bit ? 0 : 4));
            }
            for (int t = 0; t < NT; t++) {
                const float4 xv = *(device const float4*)(x + t * K + i0 + 32 * j);
                acc[t] += dj * (q[0] * xv.x + q[1] * xv.y + q[2] * xv.z + q[3] * xv.w);
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        const float s = simd_sum(acc[t]);
        if (fil == 0) y[t * LIGNES + ligne] = s;
    }
"""

# Formats à morceaux de 16 poids CONSÉCUTIFS : pour chaque format, une fonction charge@(W, c, q, a, b) donne les 16
# codes q du morceau c d'une ligne (poids 16·c … 16·c + 15) et (a, b) tels que poids_i = a·q_i + b ; le corps commun
# accumule a·Σ q_i·x_i + b·Σ x_i. « @ » est remplacé par un suffixe (_W pour une matrice, _G/_U/_D pour les trois
# projections d'un expert), ce qui permet de mettre plusieurs formats dans le même noyau. Les constantes OCTETS@ et
# POIDS@ donnent la taille d'un bloc en octets et en poids. Tous les formats courants de ggml y sont, i-quants compris
# (IQ1/IQ2/IQ3 : grilles de grilles_iq.py en mémoire constante, voir _CHARGES_IQ).
# Alignement : les blocs de 18, 22, 110 et 210 octets ne sont alignés que sur 2 octets → lectures par ushort ou octet.

_ENTETE_FORMATS = """
constant float TABLE_IQ4[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
                                1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f};
inline uint u16x2(device const uchar* p) {        // 4 octets alignés sur 2 → uint petit-boutiste
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}
// Échelles et minimums 6 bits des Q4_K / Q5_K (12 octets → 8 paires), sous-bloc s.
inline void echelle_k4(device const uchar* q, uint s, thread float& sc, thread float& mn) {
    if (s < 4) { sc = float(q[s] & 63u); mn = float(q[s + 4] & 63u); }
    else {
        sc = float((q[s + 4] & 0xFu) | ((q[s - 4] >> 6) << 4));
        mn = float((q[s + 4] >> 4) | ((q[s] >> 6) << 4));
    }
}
// ksigns_iq2xs de ggml (IQ2_XXS, IQ2_XS, IQ3_XXS) : 7 bits de signes → 8, le 8e rendant la parité paire.
inline uint signes8(uint s7) { return s7 | ((popcount(s7) & 1u) << 7); }
"""

_CHARGES_SRC = {
    # Q8_0 : bloc de 32 = d (half) | 32 × int8 ; morceau c = moitié c % 2 du bloc c / 2 ; w = d·q.
    "Q8_0": """
constant constexpr uint OCTETS@ = 34, POIDS@ = 32;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 1) * 34;
    a = float(*(device const half*)bl); b = 0.0f;
    device const ushort* v = (device const ushort*)(bl + 2 + 16 * (c & 1u));
    for (int i = 0; i < 8; i++) {
        const ushort u = v[i];
        q[2 * i] = float(char(u & 0xFFu)); q[2 * i + 1] = float(char(u >> 8));
    }
}
""",
    # Q4_K : bloc de 256 = d | dmin (half) | échelles[12] | qs[128]. Morceau r = c % 16 : groupe jj = r / 4 de 64 poids ;
    # r % 4 < 2 → quartets bas de qs[32·jj + 16·(r % 2) + i] (sous-bloc 2·jj), sinon quartets hauts (sous-bloc
    # 2·jj + 1) ; w = d·sc·q − dmin·m.
    "Q4_K": """
constant constexpr uint OCTETS@ = 144, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 144;
    const uint r = c & 15u, jj = r >> 2, haut = (r >> 1) & 1u, h = r & 1u;
    float sc, mn;
    echelle_k4(bl + 4, 2 * jj + haut, sc, mn);
    a = float(*(device const half*)bl) * sc;
    b = -(float(*(device const half*)(bl + 2)) * mn);
    const uint4 v = *(device const uint4*)(bl + 16 + 32 * jj + 16 * h);        // aligné sur 16 octets
    const uint mots[4] = {v.x, v.y, v.z, v.w};
    const uint dec = 4 * haut;
    for (int i = 0; i < 16; i++) q[i] = float((mots[i >> 2] >> (8 * (i & 3) + dec)) & 0xFu);
}
""",
    # Q5_K : bloc de 256 = d | dmin | échelles[12] | qh[32] | qs[128] ; comme Q4_K, plus 16 si le bit 2·jj + haut de
    # qh[16·(r % 2) + i] est mis.
    "Q5_K": """
constant constexpr uint OCTETS@ = 176, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 176;
    const uint r = c & 15u, jj = r >> 2, haut = (r >> 1) & 1u, h = r & 1u;
    float sc, mn;
    echelle_k4(bl + 4, 2 * jj + haut, sc, mn);
    a = float(*(device const half*)bl) * sc;
    b = -(float(*(device const half*)(bl + 2)) * mn);
    device const uchar* v = bl + 48 + 32 * jj + 16 * h;
    device const uchar* vh = bl + 16 + 16 * h;
    const uint bit = 2 * jj + haut;
    for (int i = 0; i < 16; i++)
        q[i] = float((haut ? (v[i] >> 4) : (v[i] & 0xFu)) + (((vh[i] >> bit) & 1u) << 4));
}
""",
    # BF16 : 16 valeurs consécutives (bits << 16 = float32 exact).
    "BF16": """
constant constexpr uint OCTETS@ = 32, POIDS@ = 16;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const ushort* v = (device const ushort*)(W + 32 * c);
    a = 1.0f; b = 0.0f;
    for (int i = 0; i < 16; i++) q[i] = as_type<float>(uint(v[i]) << 16);
}
""",
    "F16": """
constant constexpr uint OCTETS@ = 32, POIDS@ = 16;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const half* v = (device const half*)(W + 32 * c);
    a = 1.0f; b = 0.0f;
    for (int i = 0; i < 16; i++) q[i] = float(v[i]);
}
""",
    "F32": """
constant constexpr uint OCTETS@ = 64, POIDS@ = 16;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const float* v = (device const float*)(W + 64 * c);
    a = 1.0f; b = 0.0f;
    for (int i = 0; i < 16; i++) q[i] = v[i];
}
""",
    # Q2_0 : bloc de 64 = d (half) | 16 octets de codes 2 bits ; morceau = quart c % 4 du bloc c / 4 ; w = d·q − d.
    "Q2_0": """
constant constexpr uint OCTETS@ = 18, POIDS@ = 64;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 2) * 18;
    const float d = float(*(device const half*)bl);
    a = d; b = -d;
    const uint m = u16x2(bl + 2 + 4 * (c & 3u));
    for (int i = 0; i < 16; i++) q[i] = float((m >> (2 * i)) & 3u);
}
""",
    # Q4_0 : bloc de 32 = d (half) | qs[16] ; moitié h = c % 2 : quartets bas (poids 0 à 15) ou hauts (16 à 31) ;
    # w = d·q − 8·d.
    "Q4_0": """
constant constexpr uint OCTETS@ = 18, POIDS@ = 32;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 1) * 18;
    const float d = float(*(device const half*)bl);
    a = d; b = -8.0f * d;
    const uint dec = 4 * (c & 1u);
    device const ushort* v = (device const ushort*)(bl + 2);
    for (int i = 0; i < 8; i++) {
        const uint u = v[i];
        q[2 * i] = float((u >> dec) & 0xFu); q[2 * i + 1] = float((u >> (8 + dec)) & 0xFu);
    }
}
""",
    # Q4_1 : bloc de 32 = d | m (half) | qs[16] ; w = d·q + m.
    "Q4_1": """
constant constexpr uint OCTETS@ = 20, POIDS@ = 32;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 1) * 20;
    a = float(*(device const half*)bl); b = float(*(device const half*)(bl + 2));
    const uint dec = 4 * (c & 1u);
    device const ushort* v = (device const ushort*)(bl + 4);
    for (int i = 0; i < 8; i++) {
        const uint u = v[i];
        q[2 * i] = float((u >> dec) & 0xFu); q[2 * i + 1] = float((u >> (8 + dec)) & 0xFu);
    }
}
""",
    # Q5_0 : bloc de 32 = d (half) | qh (32 bits) | qs[16] ; 5e bit du poids j = bit j de qh ; w = d·q − 16·d.
    "Q5_0": """
constant constexpr uint OCTETS@ = 22, POIDS@ = 32;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 1) * 22;
    const float d = float(*(device const half*)bl);
    a = d; b = -16.0f * d;
    const uint h = c & 1u, dec = 4 * h;
    const uint qh = u16x2(bl + 2) >> (16 * h);
    device const ushort* v = (device const ushort*)(bl + 6);
    for (int i = 0; i < 8; i++) {
        const uint u = v[i];
        q[2 * i] = float(((u >> dec) & 0xFu) | (((qh >> (2 * i)) & 1u) << 4));
        q[2 * i + 1] = float(((u >> (8 + dec)) & 0xFu) | (((qh >> (2 * i + 1)) & 1u) << 4));
    }
}
""",
    # Q5_1 : bloc de 32 = d | m (half) | qh (32 bits) | qs[16] ; w = d·q + m.
    "Q5_1": """
constant constexpr uint OCTETS@ = 24, POIDS@ = 32;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 1) * 24;
    a = float(*(device const half*)bl); b = float(*(device const half*)(bl + 2));
    const uint h = c & 1u, dec = 4 * h;
    const uint qh = u16x2(bl + 4) >> (16 * h);
    device const ushort* v = (device const ushort*)(bl + 8);
    for (int i = 0; i < 8; i++) {
        const uint u = v[i];
        q[2 * i] = float(((u >> dec) & 0xFu) | (((qh >> (2 * i)) & 1u) << 4));
        q[2 * i + 1] = float(((u >> (8 + dec)) & 0xFu) | (((qh >> (2 * i + 1)) & 1u) << 4));
    }
}
""",
    # IQ4_NL : bloc de 32 = d (half) | qs[16] ; w = d·T[quartet] (quartets bas = poids 0 à 15, hauts = 16 à 31).
    "IQ4_NL": """
constant constexpr uint OCTETS@ = 18, POIDS@ = 32;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 1) * 18;
    a = float(*(device const half*)bl); b = 0.0f;
    const uint dec = 4 * (c & 1u);
    device const ushort* v = (device const ushort*)(bl + 2);
    for (int i = 0; i < 8; i++) {
        const uint u = v[i];
        q[2 * i] = TABLE_IQ4[(u >> dec) & 0xFu]; q[2 * i + 1] = TABLE_IQ4[(u >> (8 + dec)) & 0xFu];
    }
}
""",
    # IQ4_XS : bloc de 256 = d (half) | scales_h (u16) | scales_l[4] | qs[128] ; morceau r = c % 16 : sous-bloc
    # ib = r / 2, moitié r % 2 ; w = d·(ls − 32)·T[quartet de qs[16·ib + i]].
    "IQ4_XS": """
constant constexpr uint OCTETS@ = 136, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 136;
    const uint r = c & 15u, ib = r >> 1, dec = 4 * (r & 1u);
    const uint sh = uint(*(device const ushort*)(bl + 2));
    const uint ls = ((uint(bl[4 + (ib >> 1)]) >> (4 * (ib & 1u))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
    a = float(*(device const half*)bl) * float(int(ls) - 32); b = 0.0f;
    device const uint* v = (device const uint*)(bl + 8 + 16 * ib);                // aligné sur 8 octets
    for (int k = 0; k < 4; k++) {
        const uint u = v[k];
        for (int i = 0; i < 4; i++) q[4 * k + i] = TABLE_IQ4[(u >> (8 * i + dec)) & 0xFu];
    }
}
""",
    # Q2_K : bloc de 256 = scales[16] | qs[64] | d | dmin (half). Morceau = sous-bloc s = c % 16 = 8n + 2j + h :
    # q = (qs[32n + 16h + i] >> 2j) & 3 ; w = d·(scales[s] & 15)·q − dmin·(scales[s] >> 4).
    "Q2_K": """
constant constexpr uint OCTETS@ = 84, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 84;
    const uint s = c & 15u, n = s >> 3, j = (s >> 1) & 3u, h = s & 1u;
    const uint sc = bl[s];
    a = float(*(device const half*)(bl + 80)) * float(sc & 0xFu);
    b = -(float(*(device const half*)(bl + 82)) * float(sc >> 4));
    device const uint* v = (device const uint*)(bl + 16 + 32 * n + 16 * h);       // aligné sur 4 octets
    const uint dec = 2 * j;
    for (int k = 0; k < 4; k++) {
        const uint u = v[k] >> dec;
        q[4 * k] = float(u & 3u); q[4 * k + 1] = float((u >> 8) & 3u);
        q[4 * k + 2] = float((u >> 16) & 3u); q[4 * k + 3] = float((u >> 24) & 3u);
    }
}
""",
    # Q3_K : bloc de 256 = hmask[32] | qs[64] | scales[12] | d (half). Morceau = sous-bloc s = c % 16 = 8n + 2j + h :
    # bas = (qs[32n + 16h + i] >> 2j) & 3, bit haut = bit 4n + j de hmask[16h + i] (inversé) ; w = d·(éch_s − 32)·q.
    "Q3_K": """
constant constexpr uint OCTETS@ = 110, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 110;
    const uint s = c & 15u, n = s >> 3, j = (s >> 1) & 3u, h = s & 1u;
    device const uchar* sc = bl + 96;
    const uint bas = (s < 8) ? (uint(sc[s]) & 0xFu) : (uint(sc[s - 8]) >> 4);
    const uint haut = (uint(sc[8 + (s & 3u)]) >> (2 * (s >> 2))) & 3u;
    a = float(*(device const half*)(bl + 108)) * float(int(bas | (haut << 4)) - 32); b = 0.0f;
    device const uchar* qs = bl + 32 + 32 * n + 16 * h;
    device const uchar* hm = bl + 16 * h;
    const uint bit = 4 * n + j;
    for (int i = 0; i < 16; i++)
        q[i] = float(int((uint(qs[i]) >> (2 * j)) & 3u) - (((uint(hm[i]) >> bit) & 1u) ? 0 : 4));
}
""",
    # Q6_K : bloc de 256 = ql[128] | qh[64] | scales[16] (int8) | d (half). Morceau = sous-bloc s = c % 16 :
    # moitié n = s / 8, k = (s % 8) / 2, l = 16·(s % 2) + i : bas = (ql[64n + l + 32·(k % 2)] >> 4·(k / 2)) & 15,
    # haut = (qh[32n + l] >> 2k) & 3 ; w = d·scales[s]·((bas | haut << 4) − 32).
    "Q6_K": """
constant constexpr uint OCTETS@ = 210, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 210;
    const uint s = c & 15u, n = s >> 3, k = (s & 7u) >> 1, l0 = 16 * (s & 1u);
    a = float(*(device const half*)(bl + 208)) * float(char(bl[192 + s])); b = 0.0f;
    device const uchar* ql = bl + 64 * n + l0 + 32 * (k & 1u);
    device const uchar* qh = bl + 128 + 32 * n + l0;
    const uint dl = 4 * (k >> 1), dh = 2 * k;
    for (int i = 0; i < 16; i++)
        q[i] = float(int(((uint(ql[i]) >> dl) & 0xFu) | (((uint(qh[i]) >> dh) & 3u) << 4)) - 32);
}
""",
}
# i-quants (docs/formats.md, annexe C) : super-blocs de 256 poids ; un morceau r = c % 16 de 16 poids lit 2 entrées de
# grille de 8 valeurs (IQ1, IQ2) ou 4 entrées de 4 valeurs (IQ3), 16 bits de signes et une échelle. Les grilles sont des
# tables constantes (_table_metal) : IQ2 → uint2 (les 8 octets de l'entrée), IQ3 → uint (4 octets), IQ1 → ushort
# (2 bits par coordonnée, valeur = code − 1). q reçoit ± la valeur de la grille, a l'échelle, b = 0 : a·q est le
# float32 de ggml au bit près (IQ1 : q = grille + décalage ±1/8, exact). Lectures par ushort (blocs de taille paire).
_CHARGES_IQ = {
    # IQ2_XXS : bloc de 66 = d (half) | 8 × [4 indices (octets) | u32 : 4 × 7 bits de signes, échelle 4 bits en haut].
    # Morceau r : groupe ib = r / 2, entrées 2·(r % 2) et +1 ; w = d·(0,5 + s)·0,25·(± grille).
    "IQ2_XXS": """
constant constexpr uint OCTETS@ = 66, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 66;
    const uint r = c & 15u, h = r & 1u;
    device const uchar* gr = bl + 2 + 8 * (r >> 1);
    const uint aux = u16x2(gr + 4);
    a = float(*(device const half*)bl) * (0.5f + float(aux >> 28)) * 0.25f; b = 0.0f;
    const uint idx = uint(*(device const ushort*)(gr + 2 * h));
    for (int e = 0; e < 2; e++) {
        const uint2 g = GRILLE_IQ2XXS[(idx >> (8 * e)) & 0xFFu];
        const uint sg = signes8((aux >> (14 * h + 7 * e)) & 0x7Fu);
        for (int i = 0; i < 8; i++) {
            const float v = float(((i < 4 ? g.x : g.y) >> (8 * (i & 3))) & 0xFFu);
            q[8 * e + i] = ((sg >> i) & 1u) ? -v : v;
        }
    }
}
""",
    # IQ2_XS : bloc de 74 = d | 32 × u16 (9 bits d'indice, 7 bits de signes) | échelles[8] (deux de 4 bits par octet).
    # Morceau r : entrées 2r et 2r + 1, échelle = quartet r % 2 de échelles[r / 2].
    "IQ2_XS": """
constant constexpr uint OCTETS@ = 74, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 74;
    const uint r = c & 15u;
    const uint s = (uint(bl[66 + (r >> 1)]) >> (4 * (r & 1u))) & 0xFu;
    a = float(*(device const half*)bl) * (0.5f + float(s)) * 0.25f; b = 0.0f;
    const uint qq = u16x2(bl + 2 + 4 * r);
    for (int e = 0; e < 2; e++) {
        const uint m = (qq >> (16 * e)) & 0xFFFFu;
        const uint2 g = GRILLE_IQ2XS[m & 511u];
        const uint sg = signes8(m >> 9);
        for (int i = 0; i < 8; i++) {
            const float v = float(((i < 4 ? g.x : g.y) >> (8 * (i & 3))) & 0xFFu);
            q[8 * e + i] = ((sg >> i) & 1u) ? -v : v;
        }
    }
}
""",
    # IQ2_S : bloc de 82 = d | qs[32] (8 bits bas des indices) | signes[32] | qh[8] (2 bits hauts × 4) | échelles[8].
    # Morceau r : entrées 2r et 2r + 1, bits hauts (qh[r / 2] >> 4·(r % 2)) par paires, octets de signes 2r et 2r + 1.
    "IQ2_S": """
constant constexpr uint OCTETS@ = 82, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 82;
    const uint r = c & 15u;
    const uint s = (uint(bl[74 + (r >> 1)]) >> (4 * (r & 1u))) & 0xFu;
    a = float(*(device const half*)bl) * (0.5f + float(s)) * 0.25f; b = 0.0f;
    const uint idx = uint(*(device const ushort*)(bl + 2 + 2 * r));
    const uint sgs = uint(*(device const ushort*)(bl + 34 + 2 * r));
    const uint hauts = uint(bl[66 + (r >> 1)]) >> (4 * (r & 1u));
    for (int e = 0; e < 2; e++) {
        const uint2 g = GRILLE_IQ2S[((idx >> (8 * e)) & 0xFFu) | (((hauts >> (2 * e)) & 3u) << 8)];
        const uint sg = sgs >> (8 * e);
        for (int i = 0; i < 8; i++) {
            const float v = float(((i < 4 ? g.x : g.y) >> (8 * (i & 3))) & 0xFFu);
            q[8 * e + i] = ((sg >> i) & 1u) ? -v : v;
        }
    }
}
""",
    # IQ3_XXS : bloc de 98 = d | 64 indices (octets) | 8 × u32 (4 × 7 bits de signes, échelle 4 bits en haut).
    # Morceau r : indices 4r … 4r + 3, mot r / 2, signes des paquets de 8 numéros 2·(r % 2) et +1 ;
    # w = d·(0,5 + s)·0,5·(± grille).
    "IQ3_XXS": """
constant constexpr uint OCTETS@ = 98, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 98;
    const uint r = c & 15u;
    const uint aux = u16x2(bl + 66 + 4 * (r >> 1));
    a = float(*(device const half*)bl) * (0.5f + float(aux >> 28)) * 0.5f; b = 0.0f;
    const uint idx = u16x2(bl + 2 + 4 * r);
    const uint s14 = aux >> (14 * (r & 1u));
    const uint sg = signes8(s14 & 0x7Fu) | (signes8((s14 >> 7) & 0x7Fu) << 8);
    for (int k = 0; k < 4; k++) {
        const uint g = GRILLE_IQ3XXS[(idx >> (8 * k)) & 0xFFu];
        for (int i = 0; i < 4; i++) {
            const float v = float((g >> (8 * i)) & 0xFFu);
            q[4 * k + i] = ((sg >> (4 * k + i)) & 1u) ? -v : v;
        }
    }
}
""",
    # IQ3_S : bloc de 110 = d | qs[64] | qh[8] (9e bit des indices) | signes[32] | échelles[4] (deux de 4 bits par octet).
    # Morceau r : indices qs[4r …] avec les bits 4·(r % 2) … de qh[r / 2], signes[2r], signes[2r + 1], échelle = quartet
    # (r / 2) % 2 de échelles[r / 4] ; w = d·(1 + 2s)·(± grille).
    "IQ3_S": """
constant constexpr uint OCTETS@ = 110, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 110;
    const uint r = c & 15u;
    const uint s = (uint(bl[106 + (r >> 2)]) >> (4 * ((r >> 1) & 1u))) & 0xFu;
    a = float(*(device const half*)bl) * float(1 + 2 * s); b = 0.0f;
    const uint idx = u16x2(bl + 2 + 4 * r);
    const uint hauts = uint(bl[66 + (r >> 1)]) >> (4 * (r & 1u));
    const uint sg = uint(*(device const ushort*)(bl + 74 + 2 * r));
    for (int k = 0; k < 4; k++) {
        const uint g = GRILLE_IQ3S[((idx >> (8 * k)) & 0xFFu) | (((hauts >> k) & 1u) << 8)];
        for (int i = 0; i < 4; i++) {
            const float v = float((g >> (8 * i)) & 0xFFu);
            q[4 * k + i] = ((sg >> (4 * k + i)) & 1u) ? -v : v;
        }
    }
}
""",
    # IQ1_S : bloc de 50 = d | qs[32] (8 bits bas) | 8 × u16 (4 × 3 bits hauts, échelle 3 bits, bit 15 = signe du
    # décalage). Morceau r : groupe ib = r / 2, entrées 2·(r % 2) et +1 ; w = d·(2s + 1)·(grille ± 1/8).
    "IQ1_S": """
constant constexpr uint OCTETS@ = 50, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 50;
    const uint r = c & 15u, ib = r >> 1, h = r & 1u;
    const uint qh = uint(*(device const ushort*)(bl + 34 + 2 * ib));
    a = float(*(device const half*)bl) * float(2 * ((qh >> 12) & 7u) + 1); b = 0.0f;
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint idx = uint(*(device const ushort*)(bl + 2 + 4 * ib + 2 * h));
    for (int e = 0; e < 2; e++) {
        const uint l = 2 * h + e;
        const uint g = GRILLE_IQ1S[((idx >> (8 * e)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8)];
        for (int i = 0; i < 8; i++) q[8 * e + i] = float(int((g >> (2 * i)) & 3u) - 1) + delta;
    }
}
""",
    # IQ1_M : bloc de 56 = qs[32] | qh[16] (par entrée : 3 bits hauts + signe du décalage) | 4 × u16 d'échelles de
    # 3 bits, dont les 4 bits hauts forment d (half). Morceau r : entrées 2r et 2r + 1, échelle (sc[r / 4] >> 3·(r % 4)) & 7.
    "IQ1_M": """
constant constexpr uint OCTETS@ = 56, POIDS@ = 256;
inline void charge@(device const uchar* W, uint c, thread float* q, thread float& a, thread float& b) {
    device const uchar* bl = W + (c >> 4) * 56;
    const uint r = c & 15u;
    device const ushort* sc = (device const ushort*)(bl + 48);
    const ushort bits_d = ushort((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0u) | ((sc[2] >> 4) & 0xF00u) | (sc[3] & 0xF000u));
    a = float(as_type<half>(bits_d)) * float(2 * ((uint(sc[r >> 2]) >> (3 * (r & 3u))) & 7u) + 1); b = 0.0f;
    const uint idx = uint(*(device const ushort*)(bl + 2 * r));
    const uint qh = uint(bl[32 + r]);
    for (int e = 0; e < 2; e++) {
        const uint n = (qh >> (4 * e)) & 0xFu;
        const uint g = GRILLE_IQ1S[((idx >> (8 * e)) & 0xFFu) | ((n & 7u) << 8)];
        const float delta = (n & 8u) ? -0.125f : 0.125f;
        for (int i = 0; i < 8; i++) q[8 * e + i] = float(int((g >> (2 * i)) & 3u) - 1) + delta;
    }
}
""",
}
_CHARGES_SRC.update(_CHARGES_IQ)
_GRILLE_DU_FORMAT = {"IQ2_XXS": "iq2xxs", "IQ2_XS": "iq2xs", "IQ2_S": "iq2s", "IQ3_XXS": "iq3xxs", "IQ3_S": "iq3s",
                     "IQ1_S": "iq1s", "IQ1_M": "iq1s"}
FORMATS_GPU = tuple(_CHARGES_SRC)              # formats lus directement par nos noyaux (GEMV, MoE, déquantification)


def _table_metal(nom: str) -> str:
    """Grille `nom` de grilles_iq en tableau constant Metal (GRILLE_IQ2S…) : IQ2 → uint2, IQ3 → uint, IQ1 → ushort."""
    import numpy as np

    from . import grilles_iq

    nom_c = "GRILLE_" + nom.upper()
    if nom == "iq1s":
        vals = [f"0x{int(v):04x}" for v in grilles_iq.codes(nom)]
        typ = "ushort"
    else:
        octets = grilles_iq.grille(nom).astype(np.uint8)                       # (entrées, 8 ou 4)
        mots = np.ascontiguousarray(octets).view("<u4")                          # (entrées, 2 ou 1)
        if mots.shape[1] == 2:
            vals, typ = [f"{{0x{int(a):08x}, 0x{int(b):08x}}}" for a, b in mots], "uint2"
        else:
            vals, typ = [f"0x{int(a):08x}" for a in mots[:, 0]], "uint"
    lignes = [", ".join(vals[i : i + 8]) for i in range(0, len(vals), 8)]
    return f"constant {typ} {nom_c}[{len(vals)}] = {{\n" + ",\n".join(lignes) + "\n};\n"


_TABLES_METAL: dict[str, str] = {}


def _entete(*chargeurs: tuple[str, str]) -> str:
    """En-tête d'un noyau : fonctions communes, grilles des i-quants utilisés (une fois chacune), puis un chargeur par
    (format, suffixe)."""
    grilles = sorted({_GRILLE_DU_FORMAT[f] for f, _ in chargeurs if f in _GRILLE_DU_FORMAT})
    for g in grilles:
        if g not in _TABLES_METAL:
            _TABLES_METAL[g] = _table_metal(g)
    return _ENTETE_FORMATS + "".join(_TABLES_METAL[g] for g in grilles) + "".join(_charge(f, s) for f, s in chargeurs)


def _charge(nom_type: str, suffixe: str) -> str:
    return _CHARGES_SRC[nom_type].replace("@", suffixe)


_SOURCE_CONSECUTIFS = """
    // RL lignes par groupe SIMD : x n'est lu qu'une fois pour RL lignes (plus de lectures en vol)
    const uint fil = thread_index_in_simdgroup;
    const uint l0 = thread_position_in_grid.y * RL;
    if (l0 >= LIGNES) return;
    constexpr uint RB = K / POIDS_W * OCTETS_W;
    float acc[RL][NT];
    for (int r = 0; r < RL; r++) for (int t = 0; t < NT; t++) acc[r][t] = 0.0f;
    for (uint c = fil; c < K / 16; c += 32) {
        const uint i0 = 16 * c;
        float q[RL][16], a[RL], b[RL];
        for (int r = 0; r < RL; r++)
            if (l0 + r < LIGNES) charge_W(w + size_t(l0 + r) * RB, c, q[r], a[r], b[r]);
        for (int t = 0; t < NT; t++) {
            device const float4* xv = (device const float4*)(x + t * K + i0);
            const float4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
            const float s0 = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w)
                           + (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w);
            for (int r = 0; r < RL; r++) {
                const thread float* qq = q[r];
                const float s1 = qq[0] * v0.x + qq[1] * v0.y + qq[2] * v0.z + qq[3] * v0.w
                               + qq[4] * v1.x + qq[5] * v1.y + qq[6] * v1.z + qq[7] * v1.w
                               + qq[8] * v2.x + qq[9] * v2.y + qq[10] * v2.z + qq[11] * v2.w
                               + qq[12] * v3.x + qq[13] * v3.y + qq[14] * v3.z + qq[15] * v3.w;
                acc[r][t] += a[r] * s1 + b[r] * s0;
            }
        }
    }
    for (int r = 0; r < RL; r++)
        for (int t = 0; t < NT; t++) {
            const float s = simd_sum(acc[r][t]);
            if (fil == 0 && l0 + r < LIGNES) y[t * LIGNES + l0 + r] = s;
        }
"""

_SOURCE_DEQ_CONSECUTIFS = """
    const uint c = thread_position_in_grid.x;
    const uint ligne = thread_position_in_grid.y;
    if (c >= K / 16) return;
    device const uchar* W = w + size_t(ligne) * (K / POIDS_W * OCTETS_W);
    float q[16], a, b;
    charge_W(W, c, q, a, b);
    device OUT* o = sortie + size_t(ligne) * K + 16 * c;
    for (int i = 0; i < 16; i++) o[i] = OUT(a * q[i] + b);
"""

_GEMV = {
    "IQ4_XS": mx.fast.metal_kernel(name="lumen_gemv_iq4xs", input_names=["x", "w"], output_names=["y"],
                                   header=_ENTETE_DENSE, source=_SOURCE_IQ4XS),
    "Q3_K": mx.fast.metal_kernel(name="lumen_gemv_q3k", input_names=["x", "w"], output_names=["y"],
                                 header=_ENTETE_DENSE, source=_SOURCE_Q3K),
}
for _nom in FORMATS_GPU:
    if _nom not in _GEMV:
        _GEMV[_nom] = mx.fast.metal_kernel(name=f"lumen_gemv_{_nom.lower()}", input_names=["x", "w"],
                                           output_names=["y"], header=_entete((_nom, "_W")),
                                           source=_SOURCE_CONSECUTIFS)
# Formats gardés tels quels dans le GGUF (mesuré sur le M5, une couche, T = 1) : IQ4_XS 125 µs contre 420 en float16,
# Q3_K 164 contre 246 en affine 8 bits, Q5_K (tête) 3,6 ms contre 4,8 en affine 5 bits, BF16 (routeurs) 34 µs contre
# 72 en float32. Q8_0, Q4_K et les formats à blocs de 32 (Q4_0, Q4_1, Q5_0, Q5_1) passent en affine exact : le noyau
# quantized_matmul de MLX y est plus rapide que les nôtres. Q2_K et IQ4_NL n'ont pas d'équivalent affine exact (sous-
# blocs de 16 avec minimum, table non linéaire) : lus tels quels aussi, comme les i-quants à grilles (2 à 3,4 bits par
# poids au lieu de 16 en float16 ; GEMV 6144 × 2560 : 66 à 112 µs selon le format).
# Q6_K aussi, pour les grandes matrices (Flash-Next IQ3_XXS : 23 matrices de 2560 × 6144 à 2560 × 12288, 0,44 Gio) :
# en float16 elles pesaient 1,07 Gio et se lisaient 2,4 fois plus lentement (12 d'entre elles : 1,9 ms en natif contre
# 4,6 ms en float16, 117 Go/s dans les deux cas). Les petites (2560 × 512 ou 640) restent en float16 : là, notre GEMV
# est plus lent (31 µs contre 22) et le gain de mémoire négligeable (Q6_K_NATIF_MIN poids au moins pour le natif).
TYPES_NATIFS = ("IQ4_XS", "Q3_K", "Q5_K", "Q6_K", "Q2_K", "IQ4_NL") + tuple(_CHARGES_IQ)
Q6_K_NATIF_MIN = 1 << 22
NT_MAX = 8                       # au-delà, on déquantifie la matrice (lecture du prompt)


LIGNES_PAR_GROUPE = {"Q8_0": 1, "Q4_K": 2, "Q5_K": 2, "BF16": 2}       # mesuré : le meilleur pour chaque format
SPECIALISES = ("IQ4_XS", "Q3_K")         # GEMV écrits à part (sans lignes multiples) ; les autres : corps commun


def gemv(nom_type: str, x: mx.array, w: mx.array, lignes: int, colonnes: int) -> mx.array:
    """x (T, colonnes) avec T ≤ NT_MAX ; w (lignes, octets par ligne) uint8 au format `nom_type` → (T, lignes) float32."""
    T = x.shape[0]
    rl = None if nom_type in SPECIALISES else LIGNES_PAR_GROUPE.get(nom_type, 2)
    gabarit = [("NT", T), ("K", colonnes), ("LIGNES", lignes)] + ([("RL", rl)] if rl else [])
    return _GEMV[nom_type](
        inputs=[x.astype(mx.float32), w], template=gabarit, grid=(32, -(-lignes // (rl or 1)), 1),
        threadgroup=(32, 8, 1), output_shapes=[(T, lignes)], output_dtypes=[mx.float32])[0]


# Déquantification complète (lecture du prompt) : un fil par morceau de 16 poids, même découpage que les GEMV.
_SOURCE_DEQ_IQ4XS = """
    const uint c = thread_position_in_grid.x;           // morceau dans la ligne
    const uint ligne = thread_position_in_grid.y;
    constexpr uint NB = K / 256;
    if (c >= NB * 16) return;
    device const uchar* bl = w + size_t(ligne) * (NB * 136) + (c >> 4) * 136;
    const uint ib = (c >> 1) & 7u, mo = c & 1u;
    const float d = float(*(device const half*)bl);
    const uint sh = uint(*(device const ushort*)(bl + 2));
    const uint ls = ((uint(bl[4 + (ib >> 1)]) >> (4 * (ib & 1u))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
    const float dl = d * float(int(ls) - 32);
    device OUT* o = sortie + size_t(ligne) * K + (c >> 4) * 256 + ib * 32 + mo * 8;
    for (int i = 0; i < 8; i++) {
        const uint oc = bl[8 + ib * 16 + mo * 8 + i];
        o[i] = OUT(dl * TABLE_IQ4[oc & 0xFu]);
        o[16 + i] = OUT(dl * TABLE_IQ4[oc >> 4]);
    }
"""

_SOURCE_DEQ_Q3K = """
    const uint c = thread_position_in_grid.x;
    const uint ligne = thread_position_in_grid.y;
    constexpr uint NB = K / 256;
    if (c >= NB * 16) return;
    device const uchar* bl = w + size_t(ligne) * (NB * 110) + (c >> 4) * 110;
    const uint n = (c >> 3) & 1u, p = 4 * (c & 7u), hh = p >> 4;
    const float d = float(*(device const half*)(bl + 108));
    device const uchar* sc = bl + 96;
    device OUT* o = sortie + size_t(ligne) * K + (c >> 4) * 256 + 128 * n + p;
    for (uint j = 0; j < 4; j++) {
        const uint s = 8 * n + 2 * j + hh;
        const uint bas = (s < 8) ? (uint(sc[s]) & 0xFu) : (uint(sc[s - 8]) >> 4);
        const uint haut = (uint(sc[8 + (s & 3u)]) >> (2 * (s >> 2))) & 3u;
        const float dj = d * float(int(bas | (haut << 4)) - 32);
        for (uint i = 0; i < 4; i++) {
            const int lo = int((uint(bl[32 + 32 * n + p + i]) >> (2 * j)) & 3u);
            const int bit = int((uint(bl[p + i]) >> (4 * n + j)) & 1u);
            o[32 * j + i] = OUT(dj * float(lo - (bit ? 0 : 4)));
        }
    }
"""

_DEQ = {
    "IQ4_XS": mx.fast.metal_kernel(name="lumen_deq_iq4xs", input_names=["w"], output_names=["sortie"],
                                   header=_ENTETE_DENSE, source=_SOURCE_DEQ_IQ4XS),
    "Q3_K": mx.fast.metal_kernel(name="lumen_deq_q3k", input_names=["w"], output_names=["sortie"],
                                 header=_ENTETE_DENSE, source=_SOURCE_DEQ_Q3K),
}
for _nom in FORMATS_GPU:
    if _nom not in _DEQ:
        _DEQ[_nom] = mx.fast.metal_kernel(name=f"lumen_deq_{_nom.lower()}", input_names=["w"], output_names=["sortie"],
                                          header=_entete((_nom, "_W")), source=_SOURCE_DEQ_CONSECUTIFS)


def dequantifier(nom_type: str, w: mx.array, lignes: int, colonnes: int, dtype=mx.float16) -> mx.array:
    """Matrice entière (lignes, colonnes) dans `dtype`, calculée sur la puce graphique (valeurs float32 de ggml,
    arrondies une seule fois vers `dtype`)."""
    morceaux = colonnes // 16
    return _DEQ[nom_type](inputs=[w], template=[("K", colonnes), ("OUT", dtype)],
                          grid=(morceaux, lignes, 1), threadgroup=(min(32, morceaux), 8, 1),
                          output_shapes=[(lignes, colonnes)], output_dtypes=[dtype])[0]


# ---------------------------------------------------------------------------------------------------------------
# Lecture du prompt : experts de l'arène (blocs Q2_0) → format affine 2 bits de MLX pour mx.gather_qmm, en une seule
# passe sur la puce (codes relus tels quels, échelle d, biais −d : sans perte). Un fil par bloc de 64 poids.

_SOURCE_AFFINE = """
    const uint b = thread_position_in_grid.x;              // bloc dans la matrice (0 … NBLOCS − 1)
    const uint e = thread_position_in_grid.y;              // rang de l'expert demandé
    if (b >= NBLOCS) return;
    device const uchar* bl = arene + size_t(places[e]) * PLACE + DEBUT + size_t(b) * 18;
    const half d = *(device const half*)bl;
    device const ushort* c = (device const ushort*)(bl + 2);
    device uint* o = codes + (size_t(e) * NBLOCS + b) * 4;
    for (int i = 0; i < 4; i++) o[i] = uint(c[2 * i]) | (uint(c[2 * i + 1]) << 16);
    echelles[size_t(e) * NBLOCS + b] = d;
    biais[size_t(e) * NBLOCS + b] = -d;
"""

_AFFINE = mx.fast.metal_kernel(name="lumen_q2_affine", input_names=["arene", "places"],
                               output_names=["codes", "echelles", "biais"], source=_SOURCE_AFFINE)


def experts_affines(arene: mx.array, places: mx.array, disp: "Disposition | None" = None
                    ) -> dict[str, tuple[mx.array, mx.array, mx.array]]:
    """places (n,) int32 → {"gate"|"up"|"down": (codes uint32, échelles float16, biais float16)} empilés dans l'ordre
    de `places` : gate/up (n, 640, 160), (n, 640, 40) ; down (n, 2560, 40), (n, 2560, 10). Experts Q2_0 seulement."""
    n = places.shape[0]
    d, f = (D, F) if disp is None else (disp.D, disp.F)
    place, debuts = (PLACE, (0, MAT, 2 * MAT)) if disp is None else (disp.place, disp.debuts)
    nblocs = f * d // 64                                   # 25 600 blocs par matrice
    sortie = {}
    for k, (proj, lignes, colonnes) in enumerate((("gate", f, d), ("up", f, d), ("down", d, f))):
        c, e, b = _AFFINE(inputs=[arene, places], template=[("NBLOCS", nblocs), ("PLACE", place), ("DEBUT", debuts[k])],
                          grid=(nblocs, n, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(n, nblocs * 4), (n, nblocs), (n, nblocs)],
                          output_dtypes=[mx.uint32, mx.float16, mx.float16])
        sortie[proj] = (c.reshape(n, lignes, colonnes // 16), e.reshape(n, lignes, colonnes // 64),
                        b.reshape(n, lignes, colonnes // 64))
    return sortie


# ---------------------------------------------------------------------------------------------------------------
# Experts de n'importe quel format (CYBER-FROST : gate/up en Q2_K, down en Q4_0), calculés directement dans l'arène.
# Une place de l'arène = [gate | up | down], chaque matrice dans son format GGUF, aux décalages `debuts` ; la
# disposition (formats, décalages, taille d'une place, D, F) vient de l'en-tête du fichier (cache_experts.py).

@dataclass(frozen=True)
class Disposition:
    formats: tuple[str, str, str]            # gate, up, down (noms de types GGUF)
    debuts: tuple[int, int, int]             # décalage de chaque matrice dans une place (octets)
    place: int                               # pas des numéros de place (octets) : une place commence à numéro × place
    D: int                                   # entrée de gate/up, sortie de down (2560)
    F: int                                   # largeur d'un expert (640)

    @property
    def q2_0_classique(self) -> bool:
        """Experts Q2_0 rangés à la suite (Flash-Next) : noyau moe_q2 historique, le plus rapide pour ce format."""
        mat = self.F * self.D // 64 * 18
        return self.formats == ("Q2_0",) * 3 and self.debuts == (0, mat, 2 * mat)

    @property
    def sur_puce(self) -> bool:
        """Les trois formats ont un chargeur Metal (sinon : repli sur le décodage NumPy, lent mais toujours juste)."""
        return all(f in FORMATS_GPU for f in self.formats)


_PRODUIT16 = """
// a·Σ q_i·x_i + b·Σ x_i pour 16 poids consécutifs (x en float32, 4 × float4)
inline float produit16(thread const float* q, float a, float b, float4 v0, float4 v1, float4 v2, float4 v3) {
    const float s0 = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w)
                   + (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w);
    const float s1 = q[0] * v0.x + q[1] * v0.y + q[2] * v0.z + q[3] * v0.w
                   + q[4] * v1.x + q[5] * v1.y + q[6] * v1.z + q[7] * v1.w
                   + q[8] * v2.x + q[9] * v2.y + q[10] * v2.z + q[11] * v2.w
                   + q[12] * v3.x + q[13] * v3.y + q[14] * v3.z + q[15] * v3.w;
    return a * s1 + b * s0;
}
"""

# gate + up + SwiGLU : grille (32, F, T·NK) ; un groupe SIMD par ligne de gate/up, chaque fil des morceaux de 16 poids
_SOURCE_GU_GEN = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;               // paire (jeton, rang) = t·NK + rang
    const uint t = e / NK;
    const size_t base = size_t(places[e]) * PLACE;
    device const uchar* Wg = arene + base + size_t(ligne) * (D / POIDS_G * OCTETS_G);
    device const uchar* Wu = arene + base + DEBUT_U + size_t(ligne) * (D / POIDS_U * OCTETS_U);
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
    if (fil == 0) h[e * F + ligne] = (ag / (1.0f + metal::exp(-ag))) * au;
"""

# down + somme pondérée des NK experts : grille (32, D, T) ; y[t, ligne] = Σ_rang poids·(D_e·h)
_SOURCE_DOWN_GEN = """
    const uint fil = thread_index_in_simdgroup;
    const uint ligne = thread_position_in_grid.y;
    const uint t = thread_position_in_grid.z;
    constexpr uint QL = F / 16;                              // morceaux de 16 poids par ligne (40)
    float acc = 0.0f;
    for (uint i = fil; i < NK * QL; i += 32) {
        const uint rang = i / QL, c = i % QL;
        const uint e = t * NK + rang;
        device const uchar* W = arene + size_t(places[e]) * PLACE + DEBUT_D + size_t(ligne) * (F / POIDS_D * OCTETS_D);
        device const float4* hh = (device const float4*)(h + e * F + 16 * c);
        float q[16], a, b;
        charge_D(W, c, q, a, b);
        acc += poids[e] * produit16(q, a, b, hh[0], hh[1], hh[2], hh[3]);
    }
    acc = simd_sum(acc);
    if (fil == 0) y[t * D + ligne] = acc;
"""

# Déquantification d'experts de l'arène (lecture du prompt) : grille (K/16, LIGNES, n), un fil par morceau de 16 poids
_SOURCE_DEQ_EXPERTS = """
    const uint c = thread_position_in_grid.x;
    const uint ligne = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;
    if (c >= K / 16) return;
    device const uchar* W = arene + size_t(places[e]) * PLACE + DEBUT + size_t(ligne) * (K / POIDS_W * OCTETS_W);
    float q[16], a, b;
    charge_W(W, c, q, a, b);
    device OUT* o = sortie + (size_t(e) * LIGNES + ligne) * K + 16 * c;
    for (int i = 0; i < 16; i++) o[i] = OUT(a * q[i] + b);
"""

_NOYAUX_MOE: dict = {}

# Diagnostic seulement (LUMEN_EMULER_LLAMA=1) : imite llama.cpp quand ses experts tournent sur le processeur
# (--cpu-moe), où les activations sont d'abord quantifiées sur 8 bits (Q8_K par blocs de 256 pour les poids K-quants,
# Q8_0 par blocs de 32 pour Q4_0…). Sert à vérifier que nos écarts avec llama.cpp viennent de là ; le moteur, lui,
# calcule en float32 (plus juste).
import os as _os
EMULER_LLAMA = _os.environ.get("LUMEN_EMULER_LLAMA") == "1"


def _q8_k(x: mx.array) -> mx.array:
    """Activations arrondies comme quantize_row_q8_K de ggml : par 256, q = min(127, round(−127·x/max)), x' = q/iscale."""
    T, D = x.shape
    b = x.reshape(T, D // 256, 256)
    i = mx.argmax(mx.abs(b), axis=-1, keepdims=True)
    m = mx.take_along_axis(b, i, axis=-1)                                  # valeur signée de plus grand module
    iscale = mx.where(m != 0, -127.0 / mx.where(m != 0, m, 1.0), 0.0)
    q = mx.minimum(mx.round(iscale * b), 127.0)
    return (q * mx.where(iscale != 0, 1.0 / mx.where(iscale != 0, iscale, 1.0), 0.0)).reshape(T, D)


def _q8_0(x: mx.array) -> mx.array:
    """Activations arrondies comme quantize_row_q8_0 : par 32, d = max|x|/127 rangé en float16, q = round(x/d)."""
    n, F = x.shape
    b = x.reshape(n, F // 32, 32)
    d = mx.max(mx.abs(b), axis=-1, keepdims=True) / 127.0
    inv = mx.where(d != 0, 1.0 / mx.where(d != 0, d, 1.0), 0.0)
    q = mx.round(b * inv)          # ggml : roundf (au plus loin de zéro aux demis ; MLX arrondit au pair, écart rarissime)
    return (q * d.astype(mx.float16).astype(mx.float32)).reshape(n, F)


def _noyaux_moe(formats: tuple[str, str, str]):
    """Les deux noyaux (gate+up, down) pour ce trio de formats, compilés une fois."""
    if formats not in _NOYAUX_MOE:
        g, u, d = formats
        entete = _entete((g, "_G"), (u, "_U"), (d, "_D")) + _PRODUIT16
        nom = "_".join(f.lower() for f in formats)
        gu = mx.fast.metal_kernel(name=f"lumen_moe_gu_{nom}", input_names=["x", "arene", "places"],
                                  output_names=["h"], header=entete, source=_SOURCE_GU_GEN)
        down = mx.fast.metal_kernel(name=f"lumen_moe_down_{nom}", input_names=["h", "arene", "places", "poids"],
                                    output_names=["y"], header=entete, source=_SOURCE_DOWN_GEN)
        _NOYAUX_MOE[formats] = (gu, down)
    return _NOYAUX_MOE[formats]


def moe_experts(x: mx.array, arene: mx.array, places: mx.array, poids: mx.array, disp: Disposition) -> mx.array:
    """Comme moe_q2, pour des experts de n'importe quel format de FORMATS_GPU (un format par projection) :
    x (T, D) float32, places (T, k) int32, poids (T, k) float32 → (T, D) float32."""
    if disp.q2_0_classique:
        return moe_q2(x, arene, places, poids, disp)
    T, k = places.shape
    gu, down = _noyaux_moe(disp.formats)
    gabarit = [("NK", k), ("D", disp.D), ("F", disp.F), ("PLACE", disp.place), ("DEBUT_U", disp.debuts[1]),
               ("DEBUT_D", disp.debuts[2])]
    if EMULER_LLAMA:
        x = _q8_k(x.astype(mx.float32))
    h = gu(inputs=[x.astype(mx.float32), arene, places.reshape(-1)], template=gabarit,
           grid=(32, disp.F, T * k), threadgroup=(32, 8, 1), output_shapes=[(T * k, disp.F)],
           output_dtypes=[mx.float32])[0]
    if EMULER_LLAMA:
        h = _q8_0(h)
    return down(inputs=[h, arene, places.reshape(-1), poids.reshape(-1).astype(mx.float32)], template=gabarit,
                grid=(32, disp.D, T), threadgroup=(32, 8, 1), output_shapes=[(T, disp.D)],
                output_dtypes=[mx.float32])[0]


_NOYAUX_DEQ_EXPERTS: dict = {}


def experts_dequantifies(arene: mx.array, places: mx.array, disp: Disposition, dtype=mx.float16) -> dict[str, mx.array]:
    """places (n,) int32 → {"gate", "up": (n, F, D), "down": (n, D, F)} dans `dtype`, valeurs exactes de ggml arrondies
    une fois vers `dtype` (lecture d'un long prompt : produits par mx.gather_mm)."""
    n = places.shape[0]
    sortie = {}
    for k, (proj, lignes, colonnes) in enumerate((("gate", disp.F, disp.D), ("up", disp.F, disp.D),
                                                  ("down", disp.D, disp.F))):
        fmt = disp.formats[k]
        if fmt not in _NOYAUX_DEQ_EXPERTS:
            _NOYAUX_DEQ_EXPERTS[fmt] = mx.fast.metal_kernel(
                name=f"lumen_deq_experts_{fmt.lower()}", input_names=["arene", "places"], output_names=["sortie"],
                header=_entete((fmt, "_W")), source=_SOURCE_DEQ_EXPERTS)
        morceaux = colonnes // 16
        sortie[proj] = _NOYAUX_DEQ_EXPERTS[fmt](
            inputs=[arene, places], template=[("K", colonnes), ("LIGNES", lignes), ("PLACE", disp.place),
                                              ("DEBUT", disp.debuts[k]), ("OUT", dtype)],
            grid=(morceaux, lignes, n), threadgroup=(min(32, morceaux), 8, 1),
            output_shapes=[(n, lignes, colonnes)], output_dtypes=[dtype])[0]
    return sortie


# ---------------------------------------------------------------------------------------------------------------
# Lecture du prompt : experts calculés PAR TUILES (décembre 2026, branche opti-prefill ; docs/mlx-et-ssd.md § 13).
#
# Avant : moe_experts (un groupe SIMD par ligne et par PAIRE (jeton, expert)) décodait chaque expert une fois par jeton
# qui le choisit : 500 jetons = 5 000 décodages d'experts par couche (4,5 s sur 48 couches pour Flash-Next IQ3_XXS),
# et au-delà de 5 120 paires, la déquantification de l'union en float16 (3,9 Go écrits puis relus par couche).
# Ici les paires sont triées par expert ; une « tuile » = un expert et jusqu'à BN de ses jetons. Un groupe de 128 fils
# calcule BM lignes de la tuile : à chaque pas de BK colonnes, chaque fil décode UN morceau de 16 poids (le chargeur du
# format, comme partout ailleurs) dans la mémoire du groupe, les jetons de la tuile y sont copiés, puis les 4 groupes
# SIMD multiplient par matrices 8 × 8 (simdgroup_float8x8, float32 de bout en bout). Un expert est donc décodé une fois
# par tuile au lieu d'une fois par jeton. Sommes dans un autre ordre que moe_experts : écarts de l'ordre de 1e-7.

TUILE_SORTIES = 512                      # BM × BN : 8 blocs 8 × 8 de sortie, deux par groupe SIMD (4 groupes)
TUILE_POIDS = 2048                       # BM × BK : un morceau de 16 poids par fil (128 fils) à chaque pas
TUILE_BN = (8, 16, 32)                   # jetons par tuile possibles (largeur_tuile : 8 ou 16) ; BM = 512 / BN lignes,
                                         # BK = 2048 / BM colonnes




def forme_tuile(bn: int) -> tuple[int, int]:
    """(BM, BK) pour BN jetons par tuile : BM·BN = TUILE_SORTIES, BM·BK = TUILE_POIDS."""
    bm = TUILE_SORTIES // bn
    return bm, TUILE_POIDS // bm


# Disposition commune : 8 blocs de sortie (ib, jb), ib < BM/8 lignes, jb < BN/8 jetons ; le groupe SIMD sg en a deux,
# rangés dans DEUX accumulateurs nommés (des tableaux de simdgroup_float8x8 finissaient en mémoire privée : 5 à 7 fois
# plus lent). BN = 8 : blocs (2sg, 0) et (2sg + 1, 0) ; sinon (ib, jb0) et (ib, jb0 + 1), ib = sg / (BN/16).
_TUILE_COMMUN = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.y * BM;
    const uint tuile = threadgroup_position_in_grid.z;
    const uint place = uint(tuiles[3 * tuile]);
    const uint p0 = uint(tuiles[3 * tuile + 1]);                  // première paire (triée) de la tuile
    const uint np = uint(tuiles[3 * tuile + 2]);                  // paires de la tuile (≤ BN)
    const uint ia = (BN == 8) ? 2 * sg : sg / (BN / 16);           // bloc de lignes du premier accumulateur
    const uint ib = (BN == 8) ? 2 * sg + 1 : ia;                   // … du second
    const uint ja = (BN == 8) ? 0 : 2 * (sg % (BN / 16));          // bloc de jetons du premier
    const uint jb = (BN == 8) ? 0 : ja + 1;                        // … du second
    const uint ligne = tid / (BK / 16), morceau = tid % (BK / 16);
"""

_SOURCE_TUILE_GU = _TUILE_COMMUN + """
    threadgroup TT sa_g[BM * BK];
    threadgroup TT sa_u[BM * BK];
    threadgroup TT sb[BN * BK];
    simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g1 = g0, u0 = g0, u1 = g0;
    const bool ligne_ok = r0 + ligne < F;
    device const uchar* Wg = arene + size_t(place) * PLACE + DEBUT_G + size_t(r0 + ligne) * (D / POIDS_G * OCTETS_G);
    device const uchar* Wu = arene + size_t(place) * PLACE + DEBUT_U + size_t(r0 + ligne) * (D / POIDS_U * OCTETS_U);
    threadgroup TT* dg = sa_g + 16 * morceau * BM + ligne;      // tuile rangée colonne par colonne (k, puis
    threadgroup TT* du = sa_u + 16 * morceau * BM + ligne;      // ligne) : fils voisins, bancs voisins
    for (uint k0 = 0; k0 < D; k0 += BK) {
        const uint c = k0 / 16 + morceau;
        float q[16], a, b;
        if (ligne_ok && 16 * c < D) {
            charge_G(Wg, c, q, a, b);
            for (int i = 0; i < 16; i++) dg[i * BM] = TT(a * q[i] + b);
            charge_U(Wu, c, q, a, b);
            for (int i = 0; i < 16; i++) du[i * BM] = TT(a * q[i] + b);
        } else {
            for (int i = 0; i < 16; i++) { dg[i * BM] = TT(0); du[i * BM] = TT(0); }
        }
        for (uint e = tid; e < BN * BK / 4; e += 128) {
            const uint j = e / (BK / 4), m = e % (BK / 4);
            float4 v = float4(0.0f);
            if (j < np && k0 + 4 * m < D) v = ((device const float4*)(x + size_t(jetons[p0 + j]) * D + k0))[m];
            ((threadgroup vec<TT, 4>*)sb)[e] = vec<TT, 4>(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<TT, 8, 8> ga, ua, xa, gb, ub, xb;
            simdgroup_load(ga, sa_g + kk * BM + 8 * ia, BM, ulong2(0, 0), true);
            simdgroup_load(ua, sa_u + kk * BM + 8 * ia, BM, ulong2(0, 0), true);
            simdgroup_load(xa, sb + 8 * ja * BK + kk, BK, ulong2(0, 0), true);
            if (BN == 8) {
                simdgroup_load(gb, sa_g + kk * BM + 8 * ib, BM, ulong2(0, 0), true);
                simdgroup_load(ub, sa_u + kk * BM + 8 * ib, BM, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g0, ga, xa, g0);
                simdgroup_multiply_accumulate(u0, ua, xa, u0);
                simdgroup_multiply_accumulate(g1, gb, xa, g1);
                simdgroup_multiply_accumulate(u1, ub, xa, u1);
            } else {
                simdgroup_load(xb, sb + 8 * jb * BK + kk, BK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g0, ga, xa, g0);
                simdgroup_multiply_accumulate(u0, ua, xa, u0);
                simdgroup_multiply_accumulate(g1, ga, xb, g1);
                simdgroup_multiply_accumulate(u1, ua, xb, u1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sg_ = (threadgroup float*)sa_g;              // BM·BN floats tiennent dans BM·BK TT
    threadgroup float* su_ = (threadgroup float*)sa_u;
    simdgroup_store(g0, sg_ + 8 * ia * BN + 8 * ja, BN);
    simdgroup_store(g1, sg_ + 8 * ib * BN + 8 * jb, BN);
    simdgroup_store(u0, su_ + 8 * ia * BN + 8 * ja, BN);
    simdgroup_store(u1, su_ + 8 * ib * BN + 8 * jb, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < BM * BN; e += 128) {
        const uint j = e / BM, r = e % BM;
        if (j < np && r0 + r < F) {
            const float g = sg_[r * BN + j], u = su_[r * BN + j];
            h[size_t(p0 + j) * F + r0 + r] = (g / (1.0f + metal::exp(-g))) * u;
        }
    }
"""

_SOURCE_TUILE_DOWN = _TUILE_COMMUN + """
    threadgroup TT sa[BM * BK];
    threadgroup TT sb[BN * BK];
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c1 = c0;
    const bool ligne_ok = r0 + ligne < D;
    device const uchar* W = arene + size_t(place) * PLACE + DEBUT_D + size_t(r0 + ligne) * (F / POIDS_D * OCTETS_D);
    threadgroup TT* dw = sa + 16 * morceau * BM + ligne;        // colonne par colonne (voir gate + up)
    for (uint k0 = 0; k0 < F; k0 += BK) {
        float q[16], a, b;
        if (ligne_ok && k0 + 16 * morceau < F) {
            charge_D(W, k0 / 16 + morceau, q, a, b);
            for (int i = 0; i < 16; i++) dw[i * BM] = TT(a * q[i] + b);
        } else {
            for (int i = 0; i < 16; i++) dw[i * BM] = TT(0);
        }
        for (uint e = tid; e < BN * BK / 4; e += 128) {
            const uint j = e / (BK / 4), m = e % (BK / 4);
            float4 v = float4(0.0f);
            if (j < np && k0 + 4 * m < F) v = ((device const float4*)(h + size_t(p0 + j) * F + k0))[m];
            ((threadgroup vec<TT, 4>*)sb)[e] = vec<TT, 4>(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<TT, 8, 8> wa, ha, wb, hb;
            simdgroup_load(wa, sa + kk * BM + 8 * ia, BM, ulong2(0, 0), true);
            simdgroup_load(ha, sb + 8 * ja * BK + kk, BK, ulong2(0, 0), true);
            if (BN == 8) {
                simdgroup_load(wb, sa + kk * BM + 8 * ib, BM, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, wa, ha, c0);
                simdgroup_multiply_accumulate(c1, wb, ha, c1);
            } else {
                simdgroup_load(hb, sb + 8 * jb * BK + kk, BK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, wa, ha, c0);
                simdgroup_multiply_accumulate(c1, wa, hb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sc_ = (threadgroup float*)sa;                 // BM·BN floats tiennent dans BM·BK TT
    simdgroup_store(c0, sc_ + 8 * ia * BN + 8 * ja, BN);
    simdgroup_store(c1, sc_ + 8 * ib * BN + 8 * jb, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < BM * BN; e += 128) {
        const uint j = e / BM, r = e % BM;
        if (j < np && r0 + r < D) yd[size_t(p0 + j) * D + r0 + r] = poids[p0 + j] * sc_[r * BN + j];
    }
"""

# Somme des k sorties (déjà pondérées) de chaque jeton, lues à leur rang dans l'ordre trié des paires : y[t] = Σ_r
# yd[inverse[t·k + r]] (sans recopier yd dans l'ordre des jetons : 420 Mo pour 4 096 jetons).
_SOMME_PAIRES = mx.fast.metal_kernel(name="lumen_somme_paires", input_names=["yd", "inverse"], output_names=["y"],
                                     source="""
    const uint d = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (d >= D) return;
    float s = 0.0f;
    for (uint r = 0; r < NK; r++) s += yd[size_t(inverse[t * NK + r]) * D + d];
    y[size_t(t) * D + d] = s;
""")

_NOYAUX_TUILES: dict = {}


def _noyaux_tuiles(formats: tuple[str, str, str]):
    """Les deux noyaux par tuiles (gate + up + SwiGLU, puis down pondéré) pour ce trio de formats, compilés une fois."""
    if formats not in _NOYAUX_TUILES:
        g, u, d = formats
        entete = _entete((g, "_G"), (u, "_U"), (d, "_D"))
        nom = "_".join(f.lower() for f in formats)
        gu = mx.fast.metal_kernel(name=f"lumen_tuiles_gu_{nom}", input_names=["x", "arene", "tuiles", "jetons"],
                                  output_names=["h"], header=entete, source=_SOURCE_TUILE_GU)
        down = mx.fast.metal_kernel(name=f"lumen_tuiles_down_{nom}", input_names=["h", "arene", "tuiles", "poids"],
                                    output_names=["yd"], header=entete, source=_SOURCE_TUILE_DOWN)
        _NOYAUX_TUILES[formats] = (gu, down)
    return _NOYAUX_TUILES[formats]


def tuiles_possibles(disp: Disposition) -> bool:
    """Le noyau par tuiles sait-il calculer ces experts ? (chargeurs Metal des trois formats, lignes par pas de 16 poids,
    largeurs multiples de 16)."""
    return disp.sur_puce and disp.D % 16 == 0 and disp.F % 16 == 0


def largeur_tuile(paires: int, experts: int) -> int:
    """Jetons par tuile (BN) selon le nombre moyen de jetons par expert : peu de jetons par expert (petit segment de
    prompt), des tuiles étroites (moins de calcul perdu sur des colonnes vides) ; beaucoup, des tuiles larges (chaque
    expert décodé moins de fois)."""
    moyenne = paires / max(1, experts)
    # Mesuré (M5, vraie couche de Flash-Next IQ3_XXS, 512 experts) : BN = 8 le plus rapide jusqu'à ≈ 16 jetons par
    # expert (500 jetons : 36,7 ms contre 44,9 en 16 et 88,8 en 32 ; 800 : 53,3 / 59,1 / 109), 16 au-delà (2 000 jetons,
    # 39 par expert : 104,7 contre 116,4 en 8) ; 32 jamais (moins de groupes de fils en vol : 32 Kio de mémoire chacun)
    return 8 if moyenne <= 32 else 16


def preparer_tuiles(places: "np.ndarray", poids: "np.ndarray", bn: int | None = None) -> dict:
    """Paires (jeton, expert) triées par place (stable : à place égale, ordre des jetons) et découpées en tuiles d'au plus
    BN paires d'un même expert. places, poids : (T, k). Rend les tableaux NumPy pour moe_tuiles."""
    import numpy as np

    T, k = places.shape
    plat = np.asarray(places, dtype=np.int64).reshape(-1)
    ordre = np.argsort(plat, kind="stable")
    tries = plat[ordre]
    uniques, debuts, comptes = np.unique(tries, return_index=True, return_counts=True)
    if bn is None:
        bn = largeur_tuile(plat.size, uniques.size)
    n_t = -(-comptes // bn)
    rang = np.repeat(np.arange(uniques.size), n_t)
    dans = np.arange(int(n_t.sum())) - np.repeat(np.cumsum(n_t) - n_t, n_t)            # tuile de l'expert : 0, 1…
    tuiles = np.stack([uniques[rang], debuts[rang] + dans * bn, np.minimum(bn, comptes[rang] - dans * bn)], axis=1)
    return {"bn": bn, "ordre": ordre, "tuiles": tuiles.astype(np.int32).reshape(-1), "n_tuiles": int(n_t.sum()),
            "jetons": (ordre // k).astype(np.int32), "poids": np.asarray(poids, np.float32).reshape(-1)[ordre],
            "inverse": np.argsort(ordre).astype(np.uint32), "T": T, "k": k}


def moe_tuiles(x: mx.array, arene: mx.array, places, poids, disp: Disposition, bn: int | None = None,
               demi: bool = False) -> mx.array:
    """Experts routés de T jetons (lecture du prompt), par tuiles : x (T, D) float32 ; places, poids : (T, k) NumPy (place
    de chaque expert choisi dans l'arène, poids du routeur) → (T, D) float32 = Σ_k poids·D_e(silu(G_e·x) ⊙ U_e·x),
    comme moe_experts (sommes dans un autre ordre)."""
    t = preparer_tuiles(places, poids, bn)
    T, k, bn = t["T"], t["k"], t["bn"]
    D, F = disp.D, disp.F
    gu, down = _noyaux_tuiles(disp.formats)
    bm, bk = forme_tuile(bn)
    # demi : poids et jetons des tuiles en float16 (sommes en float32). Mesuré sur une vraie couche (M5) : pas plus
    # rapide (4 096 jetons : 222 ms contre 202 en float32 ; 800 : 52 contre 52) et 4e-4 d'écart : float32 par défaut.
    gabarit = [("D", D), ("F", F), ("PLACE", disp.place), ("DEBUT_G", disp.debuts[0]), ("DEBUT_U", disp.debuts[1]),
               ("DEBUT_D", disp.debuts[2]), ("BM", bm), ("BK", bk), ("BN", bn),
               ("TT", mx.float16 if demi else mx.float32)]
    tuiles = mx.array(t["tuiles"])
    P = T * k
    h = gu(inputs=[x.astype(mx.float32), arene, tuiles, mx.array(t["jetons"])], template=gabarit,
           grid=(128, -(-F // bm) * 1, t["n_tuiles"]), threadgroup=(128, 1, 1), output_shapes=[(P, F)],
           output_dtypes=[mx.float32])[0]
    yd = down(inputs=[h, arene, tuiles, mx.array(t["poids"])], template=gabarit,
              grid=(128, -(-D // bm) * 1, t["n_tuiles"]), threadgroup=(128, 1, 1), output_shapes=[(P, D)],
              output_dtypes=[mx.float32])[0]
    return _SOMME_PAIRES(inputs=[yd, mx.array(t["inverse"])], template=[("D", D), ("NK", k)], grid=(D, T, 1),
                         threadgroup=(256, 1, 1), output_shapes=[(T, D)], output_dtypes=[mx.float32])[0]
