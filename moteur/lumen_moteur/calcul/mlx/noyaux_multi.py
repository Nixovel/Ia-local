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
  attention_lignes(q, k, v, echelle, fenetre)    q (T, H, D), cache (n, Hkv, D) float16 ou q8_0 (CacheQ8) : attention1
                                                 pour chaque ligne t, sur les n − T + t + 1 premières clés (masque
                                                 causal aligné en bas), en deux lancements (lot O3a)
  porte_haut_mixte(fg, fu, x, porte, haut, …)    lot O3a : porte et haut de formats différents (ou IQ4_XS), 1 à
                                                 MIXTE_T_MAX jetons, un noyau ; au-delà, activation_produit
  entree_porte(qg, k, v, …)                      lot O3a, qwen35 : entrée d'une couche d'attention à porte, 1 à 5 jetons

Ordres des boucles des produits (reglage, reglage_k, REGLAGES_K) : 0 à 3 (lot M1), 4 à 6 (lot O3a, Q4_K, Q5_K, Q6_K :
une part par quarts, x des jetons gardé, sommes de x précalculées, x en mémoire partagée pour l'ordre 6). Tous
donnent, ligne par ligne, les sommes de gemv1 au bit près : mêmes expressions DANS LES MÊMES INSTRUCTIONS (la puce
ne fusionne une multiplication et une addition en fma qu'à l'intérieur d'une instruction : couper ou regrouper
autrement change les arrondis ; c'est ce qui rendait fragile l'identité des premières versions).

Les chargeurs de formats (_PARTS_V2, _ENTETE_V2) et l'activation (_ACTIVATIONS) sont LUS dans noyaux_gpu, jamais
copiés : un changement là-bas s'applique ici aussi. Le corps des boucles, lui, doit rester celui de gemv1 :
tests/test_mtp_puce.py compare les deux au bit près, pour chaque format (créneau puce).
Pas de biais dans le noyau : y + b ensuite est la même addition float32 que celle de gemv1 (s += b).
"""
from __future__ import annotations

import mlx.core as mx

from . import noyaux_gpu as G

NT_MULTI = 5                 # jetons au plus (MTP : 1 + 4 jetons de brouillon)
# Ordre des boucles et lignes par groupe SIMD (n'influent pas sur le résultat, seulement sur la vitesse) : 3 = les T
# parts de x en registres puis chaque ligne de poids décodée une fois ; 2 = les parts des RL lignes décodées une fois
# puis les T x l'un après l'autre ; 1 et 0 : versions simples (mesures). Les parts de x et les décodages des formats K
# (Q4_K, Q5_K : 34 et 38 flottants par part) débordent vite des registres. Créneau puce du 28/11/2026 :
#   9B Q6_K, vérification entière (T jetons / un jeton) : ordre 3, 2 lignes : T2 1,06, T3 1,21, T4 1,56 ; ordre 2 : T5 1,80 ;
#   matrices du 27B (17 408 × 5 120 et 5 120 × 17 408), T = 2 et 3 : porte-haut Q4_K, Q5_K, ordre 2 et 1 ligne : 1,22 et
#   1,71, 0,96 et 1,29 (ordre 3 : 2,5 et 4,4) ; produits Q4_K, Q5_K : ordre 3 à T = 2 (1,1 à 1,4), ordre 2 au-delà ;
#   Q8_0 : ordre 2, 2 lignes (porte-haut T3 1,02, T4 1,13).
# ORDRE et RL_MULTI forcent un réglage (mesures).
ORDRE: int | None = None
RL_MULTI: int | None = None
NSG_K = 4                    # groupes SIMD par groupe, ordre 4
NG_K = 3                     # jetons traités ensemble dans une part, ordre 4 (au-delà, la part est relue en registres)
FLOTTANTS_X_MAX = 80
_FLOTTANTS_MORCEAU = {"Q4_K": 34, "Q5_K": 34, "Q6_K": 20, "Q4_0": 17, "Q5_0": 17, "Q8_0": 16}


# Lot O3a : réglage des ordres 4 à 6 (Q4_K, Q5_K, Q6_K) par (format, T, noyau, entrées ≥ 8 192 ?) → (ordre, lignes,
# jetons par groupe, groupes SIMD) ; absent : le réglage de reglage() (ordres 0 à 3). Rempli d'après les mesures
# (voir plus bas, et docs/multiplateforme.md, lot O3a).
REGLAGES_K: dict = {
    # (format, T, noyau, entrées ≥ 8 192) : (ordre, lignes, jetons par groupe, groupes SIMD) ; créneau puce du
    # 28/11/2026, matrices du 27B (17 408 × 5 120 et 5 120 × 17 408), temps / un jeton : bench_gemv (lot O3a)
    ("Q4_K", 2, "porte_haut", False): (4, 1, 2, 4), ("Q4_K", 3, "porte_haut", False): (6, 1, 3, 8),
    ("Q4_K", 4, "porte_haut", False): (6, 1, 2, 8), ("Q4_K", 5, "porte_haut", False): (6, 1, 2, 8),
    ("Q5_K", 2, "porte_haut", False): (4, 1, 2, 4), ("Q5_K", 3, "porte_haut", False): (6, 1, 3, 8),
    ("Q5_K", 4, "porte_haut", False): (6, 1, 2, 8), ("Q5_K", 5, "porte_haut", False): (6, 1, 3, 8),
    ("Q6_K", 2, "porte_haut", False): (4, 1, 2, 4), ("Q6_K", 4, "porte_haut", False): (4, 1, 2, 4),
    ("Q6_K", 5, "porte_haut", False): (4, 1, 3, 4),
    ("Q4_K", 3, "produit", False): (4, 2, 3, 4), ("Q4_K", 4, "produit", False): (4, 4, 2, 4),
    ("Q4_K", 5, "produit", False): (6, 2, 2, 8),
    ("Q5_K", 2, "produit", False): (4, 2, 2, 4), ("Q5_K", 3, "produit", False): (4, 2, 3, 4),
    ("Q5_K", 4, "produit", False): (4, 2, 2, 4), ("Q5_K", 5, "produit", False): (6, 2, 3, 8),
    ("Q6_K", 2, "produit", False): (4, 2, 2, 4), ("Q6_K", 3, "produit", False): (4, 2, 3, 4),
    ("Q6_K", 4, "produit", False): (4, 2, 2, 4), ("Q6_K", 5, "produit", False): (4, 2, 3, 4),
    ("Q4_K", 3, "produit", True): (6, 2, 3, 4), ("Q4_K", 4, "produit", True): (4, 4, 2, 4),
    ("Q4_K", 5, "produit", True): (6, 2, 2, 8),
    ("Q5_K", 2, "produit", True): (4, 4, 2, 4), ("Q5_K", 3, "produit", True): (6, 2, 3, 8),
    ("Q5_K", 4, "produit", True): (4, 2, 2, 4), ("Q5_K", 5, "produit", True): (6, 2, 3, 8),
    ("Q6_K", 3, "produit", True): (4, 2, 3, 4), ("Q6_K", 4, "produit", True): (4, 4, 2, 4),
    ("Q6_K", 5, "produit", True): (4, 2, 3, 4),
}
REGLAGES_K_ACTIFS = True     # False : les ordres 0 à 3 de M1 (mesures)


def reglage_k(nom_type: str, T: int, noyau: str, colonnes: int) -> tuple[int, int, int, int] | None:
    """(ordre, lignes par groupe SIMD, jetons par groupe, groupes SIMD par groupe) des ordres 4 à 6, ou None."""
    if nom_type not in FORMATS_K:
        return None
    if ORDRE is not None:
        return (ORDRE, RL_MULTI or 2, NG_K, NSG_K) if ORDRE in (4, 5, 6) else None
    return REGLAGES_K.get((nom_type, T, noyau, colonnes >= 8192)) if REGLAGES_K_ACTIFS else None


def reglage(nom_type: str, T: int, noyau: str = "produit") -> tuple[int, int]:
    """(ordre des boucles, lignes par groupe SIMD) pour T jetons de ce format ; noyau : « produit » ou « porte_haut »."""
    if ORDRE is not None:
        return ORDRE, RL_MULTI or 2
    if nom_type in ("Q4_K", "Q5_K"):
        return (2, 1) if noyau == "porte_haut" else ((3, 2) if T == 2 else (2, 2))
    if nom_type == "Q6_K":
        return (3, 2) if T * _FLOTTANTS_MORCEAU["Q6_K"] <= FLOTTANTS_X_MAX else (2, 2)
    return 2, 2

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
        if (ORDRE == 0) {
            for (int t = 0; t < NT; t++) {
                Morceau mo;
                charger_x(x + t * K, b, p, mo);
                for (int r = 0; r < RL; r++)
                    if (l0 + r < Sm) acc[t][r] += produit(W + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
            }
        } else if (ORDRE == 1) {            // une ligne de poids à la fois : mêmes octets, même décodage pour les T x
            for (int r = 0; r < RL; r++) {
                if (l0 + r >= Sm) break;
                device const uchar* bl = W + size_t(l0 + r) * RB + b * OCTETS_B;
                for (int t = 0; t < NT; t++) {
                    Morceau mo;
                    charger_x(x + t * K, b, p, mo);
                    acc[t][r] += produit(bl, p, mo);
                }
            }
        } else if (ORDRE == 3) {            // les T parts de x en registres, puis chaque ligne décodée une fois
            Morceau mo[NT];
            for (int t = 0; t < NT; t++) charger_x(x + t * K, b, p, mo[t]);
            for (int r = 0; r < RL; r++)
                if (l0 + r < Sm) {
                    Decode e;
                    decoder_part(W + size_t(l0 + r) * RB + b * OCTETS_B, p, e);
                    for (int t = 0; t < NT; t++) acc[t][r] += produit_d(e, mo[t]);
                }
        } else {                            // parts des RL lignes décodées UNE fois, puis les T x
            Decode e[RL];
            for (int r = 0; r < RL; r++)
                if (l0 + r < Sm) decoder_part(W + size_t(l0 + r) * RB + b * OCTETS_B, p, e[r]);
            for (int t = 0; t < NT; t++) {
                Morceau mo;
                charger_x(x + t * K, b, p, mo);
                for (int r = 0; r < RL; r++)
                    if (l0 + r < Sm) acc[t][r] += produit_d(e[r], mo);
            }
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
        if (ORDRE == 0) {
            for (int t = 0; t < NT; t++) {
                Morceau mo;
                charger_x(x + t * K, b, p, mo);
                for (int r = 0; r < RL; r++)
                    if (l0 + r < S0) {
                        ag[t][r] += produit(wg + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
                        au[t][r] += produit(wu + size_t(l0 + r) * RB + b * OCTETS_B, p, mo);
                    }
            }
        } else if (ORDRE == 1) {
            for (int r = 0; r < RL; r++) {
                if (l0 + r >= S0) break;
                device const uchar* bg = wg + size_t(l0 + r) * RB + b * OCTETS_B;
                device const uchar* bu = wu + size_t(l0 + r) * RB + b * OCTETS_B;
                for (int t = 0; t < NT; t++) {
                    Morceau mo;
                    charger_x(x + t * K, b, p, mo);
                    ag[t][r] += produit(bg, p, mo);
                    au[t][r] += produit(bu, p, mo);
                }
            }
        } else if (ORDRE == 3) {
            Morceau mo[NT];
            for (int t = 0; t < NT; t++) charger_x(x + t * K, b, p, mo[t]);
            for (int r = 0; r < RL; r++)
                if (l0 + r < S0) {
                    Decode eg, eu;
                    decoder_part(wg + size_t(l0 + r) * RB + b * OCTETS_B, p, eg);
                    decoder_part(wu + size_t(l0 + r) * RB + b * OCTETS_B, p, eu);
                    for (int t = 0; t < NT; t++) {
                        ag[t][r] += produit_d(eg, mo[t]);
                        au[t][r] += produit_d(eu, mo[t]);
                    }
                }
        } else {
            Decode eg[RL], eu[RL];
            for (int r = 0; r < RL; r++)
                if (l0 + r < S0) {
                    decoder_part(wg + size_t(l0 + r) * RB + b * OCTETS_B, p, eg[r]);
                    decoder_part(wu + size_t(l0 + r) * RB + b * OCTETS_B, p, eu[r]);
                }
            for (int t = 0; t < NT; t++) {
                Morceau mo;
                charger_x(x + t * K, b, p, mo);
                for (int r = 0; r < RL; r++)
                    if (l0 + r < S0) {
                        ag[t][r] += produit_d(eg[r], mo);
                        au[t][r] += produit_d(eu[r], mo);
                    }
            }
        }
    }
    for (int t = 0; t < NT; t++)
        for (int r = 0; r < RL; r++) {
            const float g = simd_sum(ag[t][r]), v = simd_sum(au[t][r]);
            if (fil == 0 && l0 + r < S0) h[t * S0 + l0 + r] = activation_lm(g, ACT) * v;
        }
"""

# Décodage d'une part de bloc (decoder_part), puis son produit par un x (produit_d) : produit() de noyaux_gpu coupé en
# deux, LES MÊMES EXPRESSIONS dans le même ordre (le décodage ne dépend pas de x : il est fait une fois pour les T x).
# Chaque format suit son produit() de noyaux_gpu._PARTS_V2 ; tests/test_mtp_puce.py les compare au bit près.
_DECODE = {
    "Q4_K": """
struct Decode { float4 l[4]; float4 h[4]; float d, dm, sc0, m0, sc1, m1; };
inline void decoder_part(device const uchar* bl, uint p, thread Decode& e) {
    const uint jj = p >> 1;
    const uint4 q = *(device const uint4*)(bl + 16 + 32 * jj + 16 * (p & 1u));
    const half2 dd = *(device const half2*)bl;
    echelle_k(bl + 4, 2 * jj, e.sc0, e.m0);
    echelle_k(bl + 4, 2 * jj + 1, e.sc1, e.m1);
    const uint qq[4] = {q.x, q.y, q.z, q.w};
    for (int k = 0; k < 4; k++) {
        const uint4 v = uint4(qq[k], qq[k] >> 8, qq[k] >> 16, qq[k] >> 24);
        e.l[k] = float4(v & 0xFu);
        e.h[k] = float4((v >> 4) & 0xFu);
    }
    e.d = float(dd.x); e.dm = float(dd.y);
}
inline float produit_d(thread const Decode& e, thread const Morceau& m) {
    float lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < 4; k++) {
        lo += metal::dot(e.l[k], m.a[k]);
        hi += metal::dot(e.h[k], m.c[k]);
    }
    return e.d * (e.sc0 * lo + e.sc1 * hi) - e.dm * (e.m0 * m.sa + e.m1 * m.sc);
}
""",
    "Q5_K": """
struct Decode { float4 l[4]; float4 h[4]; float d, dm, sc0, m0, sc1, m1; };
inline void decoder_part(device const uchar* bl, uint p, thread Decode& e) {
    const uint jj = p >> 1, h = p & 1u;
    const uint4 q = *(device const uint4*)(bl + 48 + 32 * jj + 16 * h);
    const uint4 qh = *(device const uint4*)(bl + 16 + 16 * h);
    const half2 dd = *(device const half2*)bl;
    echelle_k(bl + 4, 2 * jj, e.sc0, e.m0);
    echelle_k(bl + 4, 2 * jj + 1, e.sc1, e.m1);
    const uint qq[4] = {q.x, q.y, q.z, q.w}, hh[4] = {qh.x, qh.y, qh.z, qh.w};
    for (int k = 0; k < 4; k++) {
        const uint4 v = uint4(qq[k], qq[k] >> 8, qq[k] >> 16, qq[k] >> 24);
        const uint4 vh = uint4(hh[k], hh[k] >> 8, hh[k] >> 16, hh[k] >> 24);
        e.l[k] = float4((v & 0xFu) | (((vh >> (2 * jj)) & 1u) << 4));
        e.h[k] = float4(((v >> 4) & 0xFu) | (((vh >> (2 * jj + 1)) & 1u) << 4));
    }
    e.d = float(dd.x); e.dm = float(dd.y);
}
inline float produit_d(thread const Decode& e, thread const Morceau& m) {
    float lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < 4; k++) {
        lo += metal::dot(e.l[k], m.a[k]);
        hi += metal::dot(e.h[k], m.c[k]);
    }
    return e.d * (e.sc0 * lo + e.sc1 * hi) - e.dm * (e.m0 * m.sa + e.m1 * m.sc);
}
""",
    "Q6_K": """
struct Decode { float4 q[4]; float sc[4]; float d; };
inline void decoder_part(device const uchar* bl, uint p, thread Decode& e) {
    const uint n = p >> 3, l = 4 * (p & 7u);
    const uint wa = u32_2(bl + 64 * n + l), wb = u32_2(bl + 64 * n + 32 + l), wh = u32_2(bl + 128 + 32 * n + l);
    const uint4 va = uint4(wa, wa >> 8, wa >> 16, wa >> 24), vb = uint4(wb, wb >> 8, wb >> 16, wb >> 24);
    const uint4 vh = uint4(wh, wh >> 8, wh >> 16, wh >> 24);
    device const char* sc = (device const char*)(bl + 192 + 8 * n + (l >> 4));
    e.q[0] = float4((va & 0xFu) | ((vh & 3u) << 4));
    e.q[1] = float4((vb & 0xFu) | (((vh >> 2) & 3u) << 4));
    e.q[2] = float4(((va >> 4) & 0xFu) | (((vh >> 4) & 3u) << 4));
    e.q[3] = float4(((vb >> 4) & 0xFu) | (((vh >> 6) & 3u) << 4));
    e.sc[0] = float(sc[0]); e.sc[1] = float(sc[2]); e.sc[2] = float(sc[4]); e.sc[3] = float(sc[6]);
    e.d = float(*(device const half*)(bl + 208));
}
inline float produit_d(thread const Decode& e, thread const Morceau& m) {
    const float s = e.sc[0] * (metal::dot(e.q[0], m.a[0]) - 32.0f * m.s[0])
                  + e.sc[1] * (metal::dot(e.q[1], m.a[1]) - 32.0f * m.s[1])
                  + e.sc[2] * (metal::dot(e.q[2], m.a[2]) - 32.0f * m.s[2])
                  + e.sc[3] * (metal::dot(e.q[3], m.a[3]) - 32.0f * m.s[3]);
    return e.d * s;
}
""",
    "Q4_0": """
struct Decode { float4 w[4]; float d; };
inline void decoder_part(device const uchar* bl, uint p, thread Decode& e) {
    device const ushort* qs = (device const ushort*)(bl + 2 + 8 * p);
    const uint w0 = uint(qs[0]) | (uint(qs[1]) << 16), w1 = uint(qs[2]) | (uint(qs[3]) << 16);
    const uint4 v0 = uint4(w0, w0 >> 8, w0 >> 16, w0 >> 24), v1 = uint4(w1, w1 >> 8, w1 >> 16, w1 >> 24);
    e.w[0] = float4(v0 & 0xFu); e.w[1] = float4(v1 & 0xFu);
    e.w[2] = float4((v0 >> 4) & 0xFu); e.w[3] = float4((v1 >> 4) & 0xFu);
    e.d = float(*(device const half*)bl);
}
inline float produit_d(thread const Decode& e, thread const Morceau& m) {
    const float s = metal::dot(e.w[0], m.a[0]) + metal::dot(e.w[1], m.a[1])
                  + metal::dot(e.w[2], m.c[0]) + metal::dot(e.w[3], m.c[1]);
    return e.d * (s - 8.0f * m.s);
}
""",
    "Q5_0": """
struct Decode { float4 w[4]; float d; };
inline void decoder_part(device const uchar* bl, uint p, thread Decode& e) {
    device const ushort* q = (device const ushort*)bl;
    const uint qh = uint(q[1]) | (uint(q[2]) << 16);
    const uint w0 = uint(q[3 + 4 * p]) | (uint(q[4 + 4 * p]) << 16), w1 = uint(q[5 + 4 * p]) | (uint(q[6 + 4 * p]) << 16);
    const uint bb = qh >> (8 * p), bh = qh >> (16 + 8 * p);
    const uint4 i4 = uint4(0, 1, 2, 3);
    const uint4 v0 = uint4(w0, w0 >> 8, w0 >> 16, w0 >> 24), v1 = uint4(w1, w1 >> 8, w1 >> 16, w1 >> 24);
    const uint4 b4 = uint4(bb), h4 = uint4(bh);
    e.w[0] = float4((v0 & 0xFu) | (((b4 >> i4) & 1u) << 4));
    e.w[1] = float4((v1 & 0xFu) | (((b4 >> (i4 + 4)) & 1u) << 4));
    e.w[2] = float4(((v0 >> 4) & 0xFu) | (((h4 >> i4) & 1u) << 4));
    e.w[3] = float4(((v1 >> 4) & 0xFu) | (((h4 >> (i4 + 4)) & 1u) << 4));
    e.d = float(*(device const half*)bl);
}
inline float produit_d(thread const Decode& e, thread const Morceau& m) {
    const float s = metal::dot(e.w[0], m.a[0]) + metal::dot(e.w[1], m.a[1])
                  + metal::dot(e.w[2], m.c[0]) + metal::dot(e.w[3], m.c[1]);
    return e.d * (s - 16.0f * m.s);
}
""",
    "Q8_0": """
struct Decode { float4 w[4]; float d; };
inline void decoder_part(device const uchar* bl, uint p, thread Decode& e) {
    device const ushort* qs = (device const ushort*)(bl + 2 + 16 * p);
    for (int k = 0; k < 4; k++) {
        const uint w = uint(qs[2 * k]) | (uint(qs[2 * k + 1]) << 16);
        const int4 v = int4(char(w & 0xFFu), char((w >> 8) & 0xFFu), char((w >> 16) & 0xFFu), char(w >> 24));
        e.w[k] = float4(v);
    }
    e.d = float(*(device const half*)bl);
}
inline float produit_d(thread const Decode& e, thread const Morceau& m) {
    float s = 0.0f;
    for (int k = 0; k < 4; k++) s += metal::dot(e.w[k], m.a[k]);
    return e.d * s;
}
""",
}

# ---------------------------------------------------------------------------------------------------------------
# Ordre 4, « k par k » (lot O3a) : Q4_K, Q5_K et Q6_K. Une part de bloc se fait par quarts (Q4_K, Q5_K : le mot k du
# uint4, 8 poids ; Q6_K : le vecteur j, 4 poids) : chaque quart des RL lignes est décodé une fois, puis lu par les T x
# (un float4 ou deux par x) ; sommes partielles par (ligne, jeton). Peu de registres (pas de part entière de x ni de
# ligne décodée en entier), donc beaucoup de groupes SIMD en vol. Les sommes de x d'une part (sa, sc de charger_x en
# Q4_K et Q5_K) ne dépendent pas de la ligne : calculées UNE fois par x dans un petit noyau (_SOURCE_SOMMES_K). Les
# MÊMES EXPRESSIONS que produit() dans les mêmes instructions (la puce ne fusionne en fma qu'à l'intérieur d'une
# instruction : un découpage différent changerait les arrondis), d'où l'identité au bit près avec gemv1
# (tests/test_mtp_puce.py). En mode porte-haut, les RL lignes de la porte et les RL du haut sont lues ensemble.

_SOURCE_SOMMES_K = """
    const uint u = thread_position_in_grid.x, t = thread_position_in_grid.y;
    if (u >= NP) return;
    const uint b = u / 8, p = u % 8;
    device const float4* xl = (device const float4*)(x + t * K + b * 256 + 64 * (p >> 1) + 16 * (p & 1u));
    float4 sa = 0.0f, sc = 0.0f;
    for (int i = 0; i < 4; i++) { sa += xl[i]; sc += xl[8 + i]; }
    s[(t * NP + u) * 2] = sa.x + sa.y + sa.z + sa.w;
    s[(t * NP + u) * 2 + 1] = sc.x + sc.y + sc.z + sc.w;
"""

_MOTS_K = {
    "Q4_K": """
#define CHARGER_LIGNE(bl, jj, h1, q, qh) q = *(device const uint4*)(bl + 16 + 32 * jj + 16 * h1);
#define MOT_LO(q, qh, k, jj) float4(uint4(q[k], q[k] >> 8, q[k] >> 16, q[k] >> 24) & 0xFu)
#define MOT_HI(q, qh, k, jj) float4((uint4(q[k], q[k] >> 8, q[k] >> 16, q[k] >> 24) >> 4) & 0xFu)
""",
    "Q5_K": """
#define CHARGER_LIGNE(bl, jj, h1, q, qh) q = *(device const uint4*)(bl + 48 + 32 * jj + 16 * h1); \\
    qh = *(device const uint4*)(bl + 16 + 16 * h1);
#define MOT_LO(q, qh, k, jj) float4((uint4(q[k], q[k] >> 8, q[k] >> 16, q[k] >> 24) & 0xFu) \\
    | (((uint4(qh[k], qh[k] >> 8, qh[k] >> 16, qh[k] >> 24) >> (2 * jj)) & 1u) << 4))
#define MOT_HI(q, qh, k, jj) float4(((uint4(q[k], q[k] >> 8, q[k] >> 16, q[k] >> 24) >> 4) & 0xFu) \\
    | (((uint4(qh[k], qh[k] >> 8, qh[k] >> 16, qh[k] >> 24) >> (2 * jj + 1)) & 1u) << 4))
""",
}

# Choix des lignes : mode « produit » (1 à 3 matrices, comme gemvn) ou « porte_haut » (RL de la porte puis RL du haut)
_LIGNES_K = """
    const uint fil = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    uint m = 0, l0 = g * RL;
    if (!PH && NM > 1 && g >= G0) {
        m = 1; l0 = (g - G0) * RL;
        if (NM > 2 && g >= G0 + G1) { m = 2; l0 = (g - G0 - G1) * RL; }
    }
    const uint Sm = m == 0 ? S0 : (m == 1 ? S1 : S2);
    if (l0 >= Sm) return;
    device const uchar* W = m == 0 ? w0 : (m == 1 ? w1 : w2);
    constexpr int LG = PH ? 2 * RL : RL;            // lignes lues par le groupe SIMD
    device const uchar* ligne[LG];
    for (int i = 0; i < LG; i++) {
        const uint li = metal::min(l0 + uint(PH ? i % RL : i), Sm - 1u);
        ligne[i] = (PH && i >= RL ? w1 : W) + size_t(li) * RB;
    }
"""

_FIN_K = """
    if (PH) {
        for (int t = 0; t < NT; t++)
            for (int r = 0; r < RL; r++) {
                const float g_ = simd_sum(acc[t][r]), v_ = simd_sum(acc[t][RL + r]);
                if (fil == 0 && l0 + r < Sm) y[t * S0 + l0 + r] = activation_lm(g_, ACT) * v_;
            }
    } else {
        const uint base = m == 0 ? 0u : (m == 1 ? S0 : S0 + S1);
        constexpr uint ST = S0 + S1 + S2;
        for (int t = 0; t < NT; t++)
            for (int r = 0; r < RL; r++) {
                const float s_ = simd_sum(acc[t][r]);
                if (fil == 0 && l0 + r < Sm) y[t * ST + base + l0 + r] = s_;
            }
    }
"""

_SOURCE_GEMVK = """
    constexpr uint NB = K / 256, RB = NB * OCTETS_K, NP = NB * 8;
""" + _LIGNES_K + """
    float acc[NT][LG];
    for (int t = 0; t < NT; t++) for (int i = 0; i < LG; i++) acc[t][i] = 0.0f;
    for (uint u = fil; u < NP; u += 32) {
        const uint b = u / 8, p = u % 8, jj = p >> 1, h1 = p & 1u;
        uint4 q[LG], qh[LG];
        float d[LG], dm[LG], s0[LG], m0[LG], s1[LG], m1[LG];
        for (int i = 0; i < LG; i++) {
            device const uchar* bl = ligne[i] + b * OCTETS_K;
            CHARGER_LIGNE(bl, jj, h1, q[i], qh[i])
            const half2 dd = *(device const half2*)bl;
            echelle_k(bl + 4, 2 * jj, s0[i], m0[i]);
            echelle_k(bl + 4, 2 * jj + 1, s1[i], m1[i]);
            d[i] = float(dd.x); dm[i] = float(dd.y);
        }
        for (int g0 = 0; g0 < NT; g0 += NG) {           // jetons par groupes de NG (registres bornés)
            float lo[NG][LG], hi[NG][LG];
            for (int tt = 0; tt < NG; tt++) for (int i = 0; i < LG; i++) { lo[tt][i] = 0.0f; hi[tt][i] = 0.0f; }
            for (int k = 0; k < 4; k++) {
                float4 L[LG], Hh[LG];
                for (int i = 0; i < LG; i++) { L[i] = MOT_LO(q[i], qh[i], k, jj); Hh[i] = MOT_HI(q[i], qh[i], k, jj); }
                for (int tt = 0; tt < NG; tt++) {
                    const int t = g0 + tt;
                    if (t >= NT) break;
                    device const float4* xl = (device const float4*)(x + t * K + b * 256 + 64 * jj + 16 * h1);
                    const float4 a = xl[k], c = xl[8 + k];
                    for (int i = 0; i < LG; i++) {
                        lo[tt][i] += metal::dot(L[i], a);
                        hi[tt][i] += metal::dot(Hh[i], c);
                    }
                }
            }
            for (int tt = 0; tt < NG; tt++) {
                const int t = g0 + tt;
                if (t >= NT) break;
                const float sa = ss[(t * NP + u) * 2], sc = ss[(t * NP + u) * 2 + 1];
                for (int i = 0; i < LG; i++) {
                    const float pr = d[i] * (s0[i] * lo[tt][i] + s1[i] * hi[tt][i]) - dm[i] * (m0[i] * sa + m1[i] * sc);
                    acc[t][i] += pr;
                }
            }
        }
    }
""" + _FIN_K

# Ordre 5 (lot O3a) : comme l'ordre 4, mais x est gardé pour les NG jetons d'un groupe et les RL lignes passent l'une
# après l'autre, leur mot k lu juste avant (4 octets), leurs échelles à la fin de la part : x n'est lu qu'une fois pour
# RL lignes (la lecture de x dans le cache de la puce, et non celle des poids, borne les passes de 3 à 5 jetons), avec
# peu de registres. Mêmes expressions que produit(), dans les mêmes instructions.
_MOTS_K5 = {
    "Q4_K": """
#define CHARGER_MOT(bl, jj, h1, k, w, wh) w = *(device const uint*)(bl + 16 + 32 * jj + 16 * h1 + 4 * k);
#define MOT5_LO(w, wh, jj) float4(uint4(w, w >> 8, w >> 16, w >> 24) & 0xFu)
#define MOT5_HI(w, wh, jj) float4((uint4(w, w >> 8, w >> 16, w >> 24) >> 4) & 0xFu)
""",
    "Q5_K": """
#define CHARGER_MOT(bl, jj, h1, k, w, wh) w = *(device const uint*)(bl + 48 + 32 * jj + 16 * h1 + 4 * k); \\
    wh = *(device const uint*)(bl + 16 + 16 * h1 + 4 * k);
#define MOT5_LO(w, wh, jj) float4((uint4(w, w >> 8, w >> 16, w >> 24) & 0xFu) \\
    | (((uint4(wh, wh >> 8, wh >> 16, wh >> 24) >> (2 * jj)) & 1u) << 4))
#define MOT5_HI(w, wh, jj) float4(((uint4(w, w >> 8, w >> 16, w >> 24) >> 4) & 0xFu) \\
    | (((uint4(wh, wh >> 8, wh >> 16, wh >> 24) >> (2 * jj + 1)) & 1u) << 4))
""",
}

_SOURCE_GEMVK5 = """
    constexpr uint NB = K / 256, RB = NB * OCTETS_K, NP = NB * 8;
""" + _LIGNES_K + """
    float acc[NT][LG];
    for (int t = 0; t < NT; t++) for (int i = 0; i < LG; i++) acc[t][i] = 0.0f;
    for (uint u = fil; u < NP; u += 32) {
        const uint b = u / 8, p = u % 8, jj = p >> 1, h1 = p & 1u;
        for (int g0 = 0; g0 < NT; g0 += NG) {
            float lo[NG][LG], hi[NG][LG];
            for (int tt = 0; tt < NG; tt++) for (int i = 0; i < LG; i++) { lo[tt][i] = 0.0f; hi[tt][i] = 0.0f; }
            for (int k = 0; k < 4; k++) {
                float4 xa[NG], xc[NG];
                for (int tt = 0; tt < NG; tt++) {
                    const int t = metal::min(g0 + tt, NT - 1);
                    device const float4* xl = (device const float4*)(x + t * K + b * 256 + 64 * jj + 16 * h1);
                    xa[tt] = xl[k]; xc[tt] = xl[8 + k];
                }
                for (int i = 0; i < LG; i++) {
                    device const uchar* bl = ligne[i] + b * OCTETS_K;
                    uint w = 0, wh = 0;
                    CHARGER_MOT(bl, jj, h1, k, w, wh)
                    const float4 L = MOT5_LO(w, wh, jj), Hh = MOT5_HI(w, wh, jj);
                    for (int tt = 0; tt < NG; tt++) {
                        lo[tt][i] += metal::dot(L, xa[tt]);
                        hi[tt][i] += metal::dot(Hh, xc[tt]);
                    }
                }
            }
            for (int i = 0; i < LG; i++) {
                device const uchar* bl = ligne[i] + b * OCTETS_K;
                const half2 dd = *(device const half2*)bl;
                float s0, m0, s1, m1;
                echelle_k(bl + 4, 2 * jj, s0, m0);
                echelle_k(bl + 4, 2 * jj + 1, s1, m1);
                const float d = float(dd.x), dm = float(dd.y);
                for (int tt = 0; tt < NG; tt++) {
                    const int t = g0 + tt;
                    if (t >= NT) break;
                    const float sa = ss[(t * NP + u) * 2], sc = ss[(t * NP + u) * 2 + 1];
                    const float pr = d * (s0 * lo[tt][i] + s1 * hi[tt][i]) - dm * (m0 * sa + m1 * sc);
                    acc[t][i] += pr;
                }
            }
        }
    }
""" + _FIN_K

# Ordre 6 (lot O3a, essai) : l'ordre 4, avec les tranches de x (32 parts : 1 024 poids en Q4_K et Q5_K) copiées une
# fois par groupe dans la mémoire partagée pour les T jetons, puis lues par ses NSG groupes SIMD.
_SOURCE_GEMVK6 = """
    constexpr uint NB = K / 256, RB = NB * OCTETS_K, NP = NB * 8, NC = (NP + 31) / 32;
    threadgroup float4 xs[NT * 256];
    const uint fil = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup, tid = sgi * 32 + fil;
    const uint g = threadgroup_position_in_grid.y * NSG + sgi;
    uint m = 0, l0 = g * RL;
    if (!PH && NM > 1 && g >= G0) {
        m = 1; l0 = (g - G0) * RL;
        if (NM > 2 && g >= G0 + G1) { m = 2; l0 = (g - G0 - G1) * RL; }
    }
    const uint Sm = m == 0 ? S0 : (m == 1 ? S1 : S2);
    const bool actif = l0 < Sm;
    device const uchar* W = m == 0 ? w0 : (m == 1 ? w1 : w2);
    constexpr int LG = PH ? 2 * RL : RL;
    device const uchar* ligne[LG];
    for (int i = 0; i < LG; i++) {
        const uint li = metal::min(l0 + uint(PH ? i % RL : i), (actif ? Sm : 1u) - 1u);
        ligne[i] = (PH && i >= RL ? w1 : W) + size_t(li) * RB;
    }
    float acc[NT][LG];
    for (int t = 0; t < NT; t++) for (int i = 0; i < LG; i++) acc[t][i] = 0.0f;
    for (uint ch = 0; ch < NC; ch++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < NT * 256; e += NSG * 32) {
            const uint t = e / 256, j = e % 256;
            const uint i4 = ch * 256 + j;
            xs[e] = i4 < K / 4 ? ((device const float4*)(x + t * K))[i4] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint u = ch * 32 + fil;
        if (!actif || u >= NP) continue;
        const uint b = u / 8, p = u % 8, jj = p >> 1, h1 = p & 1u, bl4 = (b % 4) * 64;
        uint4 q[LG], qh[LG];
        float d[LG], dm[LG], s0[LG], m0[LG], s1[LG], m1[LG];
        for (int i = 0; i < LG; i++) {
            device const uchar* bl = ligne[i] + b * OCTETS_K;
            CHARGER_LIGNE(bl, jj, h1, q[i], qh[i])
            const half2 dd = *(device const half2*)bl;
            echelle_k(bl + 4, 2 * jj, s0[i], m0[i]);
            echelle_k(bl + 4, 2 * jj + 1, s1[i], m1[i]);
            d[i] = float(dd.x); dm[i] = float(dd.y);
        }
        for (int g0 = 0; g0 < NT; g0 += NG) {
            float lo[NG][LG], hi[NG][LG];
            for (int tt = 0; tt < NG; tt++) for (int i = 0; i < LG; i++) { lo[tt][i] = 0.0f; hi[tt][i] = 0.0f; }
            for (int k = 0; k < 4; k++) {
                float4 L[LG], Hh[LG];
                for (int i = 0; i < LG; i++) { L[i] = MOT_LO(q[i], qh[i], k, jj); Hh[i] = MOT_HI(q[i], qh[i], k, jj); }
                for (int tt = 0; tt < NG; tt++) {
                    const int t = metal::min(g0 + tt, NT - 1);
                    threadgroup const float4* xl = xs + t * 256 + bl4 + 16 * jj + 4 * h1;
                    const float4 a = xl[k], c = xl[8 + k];
                    for (int i = 0; i < LG; i++) {
                        lo[tt][i] += metal::dot(L[i], a);
                        hi[tt][i] += metal::dot(Hh[i], c);
                    }
                }
            }
            for (int tt = 0; tt < NG; tt++) {
                const int t = g0 + tt;
                if (t >= NT) break;
                const float sa = ss[(t * NP + u) * 2], sc = ss[(t * NP + u) * 2 + 1];
                for (int i = 0; i < LG; i++) {
                    const float pr = d[i] * (s0[i] * lo[tt][i] + s1[i] * hi[tt][i]) - dm[i] * (m0[i] * sa + m1[i] * sc);
                    acc[t][i] += pr;
                }
            }
        }
    }
    if (!actif) return;
""" + _FIN_K

# Q6_K « j par j » : part p (16 poids) = 4 float4 a_j de x (pas de 32), s_j = somme de a_j (comme charger_x) ;
# X_j = q_j·a_j − 32·s_j, puis la somme de produit() en une instruction : sc0·X0 + sc2·X1 + sc4·X2 + sc6·X3.
_SOURCE_GEMV6 = """
    constexpr uint NB = K / 256, RB = NB * 210, NP = NB * 16;
""" + _LIGNES_K + """
    float acc[NT][LG];
    for (int t = 0; t < NT; t++) for (int i = 0; i < LG; i++) acc[t][i] = 0.0f;
    for (uint u = fil; u < NP; u += 32) {
        const uint b = u / 16, p = u % 16;
        const uint n = p >> 3, l = 4 * (p & 7u);
        uint wa[LG], wb[LG], wh[LG];
        float sc[LG][4], d[LG];
        for (int i = 0; i < LG; i++) {
            device const uchar* bl = ligne[i] + b * 210;
            wa[i] = u32_2(bl + 64 * n + l); wb[i] = u32_2(bl + 64 * n + 32 + l); wh[i] = u32_2(bl + 128 + 32 * n + l);
            device const char* scp = (device const char*)(bl + 192 + 8 * n + (l >> 4));
            sc[i][0] = float(scp[0]); sc[i][1] = float(scp[2]); sc[i][2] = float(scp[4]); sc[i][3] = float(scp[6]);
            d[i] = float(*(device const half*)(bl + 208));
        }
        for (int g0 = 0; g0 < NT; g0 += NG) {           // jetons par groupes de NG (registres bornés)
            float X[NG][LG][4];
            for (int j = 0; j < 4; j++) {
                float4 qj[LG];
                for (int i = 0; i < LG; i++) {
                    const uint4 va = uint4(wa[i], wa[i] >> 8, wa[i] >> 16, wa[i] >> 24);
                    const uint4 vb = uint4(wb[i], wb[i] >> 8, wb[i] >> 16, wb[i] >> 24);
                    const uint4 vh = uint4(wh[i], wh[i] >> 8, wh[i] >> 16, wh[i] >> 24);
                    qj[i] = j == 0 ? float4((va & 0xFu) | ((vh & 3u) << 4))
                          : j == 1 ? float4((vb & 0xFu) | (((vh >> 2) & 3u) << 4))
                          : j == 2 ? float4(((va >> 4) & 0xFu) | (((vh >> 4) & 3u) << 4))
                          : float4(((vb >> 4) & 0xFu) | (((vh >> 6) & 3u) << 4));
                }
                for (int tt = 0; tt < NG; tt++) {
                    const int t = g0 + tt;
                    if (t >= NT) break;
                    const float4 a = *(device const float4*)(x + t * K + b * 256 + 128 * n + l + 32 * j);
                    const float sj = a.x + a.y + a.z + a.w;
                    for (int i = 0; i < LG; i++) X[tt][i][j] = metal::dot(qj[i], a) - 32.0f * sj;
                }
            }
            for (int tt = 0; tt < NG; tt++) {
                const int t = g0 + tt;
                if (t >= NT) break;
                for (int i = 0; i < LG; i++) {
                    const float s_ = sc[i][0] * X[tt][i][0] + sc[i][1] * X[tt][i][1] + sc[i][2] * X[tt][i][2]
                                   + sc[i][3] * X[tt][i][3];
                    const float pr = d[i] * s_;
                    acc[t][i] += pr;
                }
            }
        }
    }
""" + _FIN_K

FORMATS_K = ("Q4_K", "Q5_K", "Q6_K")
_OCTETS_K = {"Q4_K": 144, "Q5_K": 176}


def _sommes_k(x: mx.array, K: int) -> mx.array:
    if "sommes_k" not in _NOYAUX:
        _NOYAUX["sommes_k"] = mx.fast.metal_kernel(name="lumen_f_sommes_k", input_names=["x"], output_names=["s"],
                                                   source=_SOURCE_SOMMES_K)
    T = x.shape[0]
    NP = K // 256 * 8
    return _NOYAUX["sommes_k"](inputs=[x], template=[("K", K), ("NP", NP)], grid=(-(-NP // 32) * 32, T, 1),
                               threadgroup=(32, 1, 1), output_shapes=[(T * NP * 2,)], output_dtypes=[mx.float32])[0]


def _gemv_k(nom_type: str, x: mx.array, ws: list, sorties: list[int], colonnes: int, rl: int, nsg: int,
            activation: str | None = None, ordre: int = 4, ng: int | None = None) -> mx.array:
    """Ordre 4 (voir plus haut) : produit de 1 à 3 matrices, ou porte-haut (activation donnée, ws = [porte, haut])."""
    T = x.shape[0]
    ph = activation is not None
    cle = ("k", nom_type, ordre)
    if cle not in _NOYAUX:
        if ordre == 6 and nom_type != "Q6_K":
            entete = (G._ENTETE_V2 + f"constant constexpr uint OCTETS_K = {_OCTETS_K[nom_type]};\n"
                      + _MOTS_K[nom_type])
            source, entrees = _SOURCE_GEMVK6, ["x", "w0", "w1", "w2", "ss"]
        elif ordre == 5 and nom_type != "Q6_K":
            entete = (G._ENTETE_V2 + f"constant constexpr uint OCTETS_K = {_OCTETS_K[nom_type]};\n"
                      + _MOTS_K5[nom_type])
            source, entrees = _SOURCE_GEMVK5, ["x", "w0", "w1", "w2", "ss"]
        elif nom_type == "Q6_K":
            entete = ("inline uint u32_2(device const uchar* p) { device const ushort* s = (device const ushort*)p; "
                      "return uint(s[0]) | (uint(s[1]) << 16); }\n")
            source, entrees = _SOURCE_GEMV6, ["x", "w0", "w1", "w2"]
        else:
            entete = (G._ENTETE_V2 + f"constant constexpr uint OCTETS_K = {_OCTETS_K[nom_type]};\n"
                      + _MOTS_K[nom_type])
            source, entrees = _SOURCE_GEMVK, ["x", "w0", "w1", "w2", "ss"]
        _NOYAUX[cle] = mx.fast.metal_kernel(name=f"lumen_f_gemvk{ordre}_{nom_type.lower()}", input_names=entrees,
                                            output_names=["y"], header=entete + G._ACTIVATIONS, source=source)
    nm = 2 if ph else len(ws)
    rangs = [-(-s // rl) for s in sorties]
    w3 = list(ws) + [ws[0]] * (3 - len(ws))
    if ph:
        ss, gs, total, sortie = [sorties[0], sorties[0], 0], [rangs[0], 0], rangs[0], sorties[0]
    else:
        ss = list(sorties) + [0] * (3 - nm)
        gs = rangs + [0] * (3 - nm)
        total, sortie = sum(rangs), sum(sorties)
    entrees = [x.astype(mx.float32)] + w3 + ([] if nom_type == "Q6_K" else [_sommes_k(x.astype(mx.float32), colonnes)])
    return _NOYAUX[cle](
        inputs=entrees,
        template=[("NT", T), ("NG", min(T, ng or NG_K)), ("K", colonnes), ("RL", rl), ("NSG", nsg), ("NM", nm), ("S0", ss[0]),
                  ("S1", ss[1]), ("S2", ss[2]), ("G0", gs[0]), ("G1", gs[1]), ("PH", int(ph)),
                  ("ACT", G._CODES_ACT[activation] if ph else 0)],
        grid=(32, -(-total // nsg) * nsg, 1), threadgroup=(32, nsg, 1), output_shapes=[(T, sortie)],
        output_dtypes=[mx.float32])[0]


_NOYAUX: dict = {}


def possible(nom_type: str, T: int) -> bool:
    return nom_type in G.FORMATS_V2 and 1 < T <= NT_MULTI


def gemvn(nom_type: str, x: mx.array, poids: list[mx.array], sorties: list[int], colonnes: int) -> mx.array:
    """x (T, colonnes) float32, 2 ≤ T ≤ NT_MULTI ; poids : 1 à 3 matrices (sorties_i, octets par ligne) uint8 au format
    `nom_type` (FORMATS_V2) → (T, Σ sorties) float32, ligne t = gemv1(x[t]) au bit près."""
    T = x.shape[0]
    rk = reglage_k(nom_type, T, "produit", colonnes)
    if rk is not None:
        return _gemv_k(nom_type, x, list(poids), list(sorties), colonnes, rk[1], rk[3], None, rk[0], rk[2])
    ordre, rl = reglage(nom_type, T)
    cle = ("gemvn", nom_type, ordre)
    if cle not in _NOYAUX:
        _NOYAUX[cle] = mx.fast.metal_kernel(
            name=f"lumen_f_gemvn{ordre}_{nom_type.lower()}", input_names=["x", "w0", "w1", "w2"], output_names=["y"],
            header=G._ENTETE_V2 + G._PARTS_V2[nom_type] + _DECODE[nom_type], source=_SOURCE_GEMVN)
    nm = len(poids)
    groupes = [-(-s // rl) for s in sorties]
    ws = list(poids) + [poids[0]] * (3 - nm)
    ss = list(sorties) + [0] * (3 - nm)
    gs = groupes + [0] * (3 - nm)
    total = sum(groupes)
    return _NOYAUX[cle](
        inputs=[x.astype(mx.float32)] + ws,
        template=[("NT", T), ("K", colonnes), ("RL", rl), ("NSG", G.NSG_V2), ("NM", nm), ("S0", ss[0]), ("S1", ss[1]),
                  ("S2", ss[2]), ("G0", gs[0]), ("G1", gs[1]), ("ORDRE", ordre)],
        grid=(32, -(-total // G.NSG_V2) * G.NSG_V2, 1), threadgroup=(32, G.NSG_V2, 1),
        output_shapes=[(T, sum(sorties))], output_dtypes=[mx.float32])[0]


def gemvn_porte_haut(nom_type: str, x: mx.array, porte: mx.array, haut: mx.array, sorties: int, colonnes: int,
                     activation: str) -> mx.array:
    """x (T, colonnes) float32 → h (T, sorties) = act(porte·x) ⊙ (haut·x), ligne t = gemv1_porte_haut(x[t])."""
    T = x.shape[0]
    rk = reglage_k(nom_type, T, "porte_haut", colonnes)
    if rk is not None:
        return _gemv_k(nom_type, x, [porte, haut], [sorties], colonnes, rk[1], rk[3], activation, rk[0], rk[2])
    ordre, rl = reglage(nom_type, T, "porte_haut")
    cle = ("porte_hautn", nom_type, ordre)
    if cle not in _NOYAUX:
        _NOYAUX[cle] = mx.fast.metal_kernel(
            name=f"lumen_f_porte_hautn{ordre}_{nom_type.lower()}", input_names=["x", "wg", "wu"], output_names=["h"],
            header=G._ENTETE_V2 + G._PARTS_V2[nom_type] + _DECODE[nom_type] + G._ACTIVATIONS,
            source=_SOURCE_PORTE_HAUTN)
    groupes = -(-sorties // rl)
    return _NOYAUX[cle](
        inputs=[x.astype(mx.float32), porte, haut],
        template=[("NT", T), ("K", colonnes), ("RL", rl), ("NSG", G.NSG_V2), ("S0", sorties),
                  ("ACT", G._CODES_ACT[activation]), ("ORDRE", ordre)],
        grid=(32, -(-groupes // G.NSG_V2) * G.NSG_V2, 1), threadgroup=(32, G.NSG_V2, 1),
        output_shapes=[(T, sorties)], output_dtypes=[mx.float32])[0]


# Attention des T lignes en DEUX lancements au lieu de 2·T (lot O3a) : les deux passes d'attention1, dont la source est
# reprise telle quelle (transformée ici, jamais recopiée), avec la ligne t en plus dans la grille. Chaque groupe fait
# exactement le travail du groupe d'attention1 pour la ligne t (n_t = n − T + t + 1 clés, mêmes blocs, mêmes
# tranches, même combinaison) : sommes identiques au bit près (tests/test_mtp_puce.py). Les blocs au-delà de n_t
# sortent tout de suite (jamais relus). Les lignes lisent les mêmes clés : la ligne t + 1 les trouve dans le cache de
# la puce. Mesuré (créneau puce du 28/11/2026, 27B, 2 300 clés) : voir FUSION_LIGNES.
FUSION_LIGNES = True
_ATT_LIGNES: dict = {}


def _remplacer(source: str, avant: str, apres: str) -> str:
    if avant not in source:
        raise RuntimeError(f"attention_lignes : « {avant[:60]} » absent de la source d'attention1")
    return source.replace(avant, apres)


def _sources_lignes(echelle: float, q8: bool = False) -> tuple[str, str]:
    p1 = G._SOURCE_ATTENTION1_P1.replace("ECHELLE", f"{float(echelle):.9e}f")
    if q8:
        p1 = G.source_q8(p1)
    p1 = _remplacer(p1, "const uint hk = threadgroup_position_in_grid.z / NLOTS, lot = threadgroup_position_in_grid.z % NLOTS;",
                    "const uint rangee = threadgroup_position_in_grid.z / (HKV * NLOTS);\n"
                    "    const uint hk = (threadgroup_position_in_grid.z % (HKV * NLOTS)) / NLOTS, "
                    "lot = threadgroup_position_in_grid.z % NLOTS;\n"
                    "    device const float* q = q_lignes + rangee * (H * D);\n"
                    "    device float* parts = parts_lignes + rangee * (H * threadgroups_per_grid.y * (DV + 2));")
    p1 = _remplacer(p1, "nv[0]", "(nv[0] - int(NT) + 1 + int(rangee))")
    p1 = _remplacer(p1, "const int debut = int(blk * BK);", "const int debut = int(blk * BK);\n    if (debut >= n) return;")
    p2 = _remplacer(G._SOURCE_ATTENTION1_P2, "const uint d = thread_position_in_grid.x, h = thread_position_in_grid.y;",
                    "const uint d = thread_position_in_grid.x, rangee = thread_position_in_grid.y / H, "
                    "h = thread_position_in_grid.y % H;\n    device const float* parts = parts_lignes + rangee * (H * NBL * (DV + 2));")
    p2 = _remplacer(p2, "nv[0]", "(nv[0] - int(NT) + 1 + int(rangee))")
    p2 = _remplacer(p2, "(h * nb + b)", "(h * NBL + b)")
    p2 = _remplacer(p2, "y[h * DV + d]", "y[(rangee * H + h) * DV + d]")
    return p1, p2


def attention_lignes(q: mx.array, k: mx.array, v: mx.array, echelle: float, fenetre: int | None = None) -> mx.array:
    """q (T, H, D) float32 ; k (n, Hkv, D) et v (n, Hkv, Dv) float16 (lignes du cache), T ≤ n → (T, H, Dv) float32 :
    la requête t lit les n − T + t + 1 premières clés (causal, aligné en bas ; fenêtre glissante facultative), par
    attention1, comme un jeton seul."""
    T, H, D = q.shape
    q8 = isinstance(k, G.CacheQ8)
    n, Hkv, _ = k.forme if q8 else k.shape
    Dv = (v.forme if q8 else v.shape)[2]
    configs = {G.config_attention1(n - T + t + 1, H, Hkv, Dv) for t in range(T)}
    if not FUSION_LIGNES or len(configs) != 1:
        def premieres(c, m):                       # les m premières lignes du cache
            return G.CacheQ8(c.q, c.d, c.debut, (m,) + tuple(c.forme[1:])) if q8 else c[:m]
        lignes = [G.attention1(q[t : t + 1], premieres(k, n - T + t + 1), premieres(v, n - T + t + 1), echelle,
                               fenetre) for t in range(T)]
        return mx.concatenate(lignes, axis=0)
    nsg, bk, gs, nlots = configs.pop()
    nb = max(1, -(-n // bk))
    cle = ("lignes", float(echelle), q8)
    if cle not in _ATT_LIGNES:
        s1, s2 = _sources_lignes(echelle, q8)
        entrees = ["q_lignes"] + (G.ENTREES_Q8[1:5] if q8 else ["k", "v"]) + ["nv", "posq", "posk"]
        _ATT_LIGNES[cle] = (
            mx.fast.metal_kernel(name="lumen_f_attention_lignes_p1" + ("_q8" if q8 else ""), input_names=entrees,
                                 output_names=["parts_lignes"], source=s1),
            mx.fast.metal_kernel(name="lumen_f_attention_lignes_p2", input_names=["parts_lignes", "nv", "posq"],
                                 output_names=["y"], source=s2))
    p1, p2 = _ATT_LIGNES[cle]
    nv = mx.array([n], dtype=mx.int32)
    parts = p1(inputs=[q.astype(mx.float32)] + ([k.q, k.d, v.q, v.d] if q8 else [k, v]) + [nv, nv, nv],
               template=[("NT", T), ("H", H), ("HKV", Hkv), ("D", D), ("DV", Dv), ("GS", gs), ("NLOTS", nlots),
                         ("NSG", nsg), ("BK", bk), ("W", int(fenetre or 0)), ("POSK", 0), ("PQ_DONNEE", 0),
                         ("COOP", int(G.ATT1_COOP)),
                         ("VB", int(G.ATT1_VB)), ("KG", G.groupes_cles_attention1(gs, Dv))]
                        + ([("DEBK", k.debut), ("DEBV", v.debut)] if q8 else []),
               grid=(32 * nsg, nb, Hkv * nlots * T), threadgroup=(32 * nsg, 1, 1),
               output_shapes=[(T * H * nb * (Dv + 2),)], output_dtypes=[mx.float32])[0]
    return p2(inputs=[parts, nv, nv], template=[("NT", T), ("H", H), ("DV", Dv), ("BK", bk), ("NBL", nb), ("BORNE", 0)],
              grid=(Dv, H * T, 1), threadgroup=(min(Dv, 256), 1, 1), output_shapes=[(T, H, Dv)],
              output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# Porte et haut de formats DIFFÉRENTS (lot O3a) : act(porte·x) ⊙ (haut·x) en UN lancement, pour 1 à NT_MULTI jetons,
# au lieu de deux GEMV et d'un produit (Qwen3.8 27B UD-Q4_K_XL : 41 couches sur 64, par exemple porte IQ4_XS et haut
# Q5_K). Un groupe SIMD par ligne : la boucle de la porte, puis celle du haut, chacune dans son format :
#   formats v2 (FORMATS_V2)  parts de noyaux_gpu (_PARTS_V2, décodage d'une part une fois puis les T x : _DECODE) ;
#   IQ4_XS                   morceaux de 16 poids de noyaux.py (table en mémoire partagée), décodés une fois.
# Le même code sert à T = 1 et à T > 1 (gabarit NT) : chaque ligne de T jetons est, au bit près, le jeton seul.

FORMATS_MIXTE = tuple(G.FORMATS_V2) + ("IQ4_XS",)
# Au-delà de MIXTE_T_MAX jetons, porte et haut sont lus chacun par son meilleur noyau (gemvn, noyaux.gemv), puis
# act(g)·u par activation_produit, la même expression que dans le noyau mixte : mêmes sommes par ligne (gemv1 ou
# noyaux.gemv au bit près), donc mêmes valeurs. Créneau puce du 28/11/2026 (17 408 × 5 120) : le noyau mixte coûte 1,05
# fois un jeton à T = 2, mais 1,5 à 1,8 à T = 3 et 3,8 à 4 à T = 5 (une ligne par groupe SIMD, parts entières).
MIXTE_T_MAX = 2

_SOURCE_ACT_PRODUIT = """
    const uint i = thread_position_in_grid.x;
    if (i < N) h[i] = activation_lm(g[i], ACT) * u[i];
"""


def activation_produit(g: mx.array, u: mx.array, activation: str) -> mx.array:
    """h = act(g) ⊙ u, act de noyaux_gpu._ACTIVATIONS (celle des noyaux porte-haut), g et u float32 de même forme."""
    if "act_produit" not in _NOYAUX:
        _NOYAUX["act_produit"] = mx.fast.metal_kernel(name="lumen_f_act_produit", input_names=["g", "u"],
                                                      output_names=["h"], header=G._ACTIVATIONS,
                                                      source=_SOURCE_ACT_PRODUIT)
    n = g.size
    return _NOYAUX["act_produit"](inputs=[g.astype(mx.float32), u.astype(mx.float32)],
                                  template=[("N", n), ("ACT", G._CODES_ACT[activation])], grid=(-(-n // 256) * 256, 1, 1),
                                  threadgroup=(256, 1, 1), output_shapes=[g.shape], output_dtypes=[mx.float32])[0]
_NOMS_PARTS = ("Morceau", "charger_x", "produit", "OCTETS_B", "POIDS_B", "PARTS", "u32_2", "Decode", "decoder_part",
               "produit_d", "T_IQ4")

_TABLE_MIXTE = """
constant float TABLE_IQ4_MIXTE[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
                                      1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f};
"""

_IQ4XS_MIXTE = """
constant constexpr uint POIDS_B_@ = 256, OCTETS_B_@ = 136;
template <int NT_, uint K_>
inline void lignes_@(device const uchar* W, device const float* x, uint fil, threadgroup const float* table,
                     thread float* acc) {
    constexpr uint NB = K_ / 256;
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
        for (int t = 0; t < NT_; t++) {
            device const float4* xb = (device const float4*)(x + t * K_ + i0);
            device const float4* xh = (device const float4*)(x + t * K_ + i0 + 16);
            const float4 b0 = xb[0], b1 = xb[1], h0 = xh[0], h1 = xh[1];
            const float s = wb[0] * b0.x + wb[1] * b0.y + wb[2] * b0.z + wb[3] * b0.w
                          + wb[4] * b1.x + wb[5] * b1.y + wb[6] * b1.z + wb[7] * b1.w
                          + wh[0] * h0.x + wh[1] * h0.y + wh[2] * h0.z + wh[3] * h0.w
                          + wh[4] * h1.x + wh[5] * h1.y + wh[6] * h1.z + wh[7] * h1.w;
            acc[t] += dl * s;
        }
    }
}
"""

_V2_MIXTE = """
template <int NT_, uint K_>
inline void lignes_@(device const uchar* W, device const float* x, uint fil, threadgroup const float* table,
                     thread float* acc) {
    constexpr uint NB = K_ / POIDS_B_@;
    for (uint u = fil; u < NB * PARTS_@; u += 32) {
        const uint b = u / PARTS_@, p = u % PARTS_@;
        Decode_@ e;
        decoder_part_@(W + b * OCTETS_B_@, p, e);
        for (int t = 0; t < NT_; t++) {
            Morceau_@ mo;
            charger_x_@(x + t * K_, b, p, mo);
            acc[t] += produit_d_@(e, mo);
        }
    }
}
"""

_SOURCE_PORTE_HAUT_MIXTE = """
    const uint fil = thread_index_in_simdgroup;
    threadgroup float table[16];
    if (TABLE) {
        const uint tid = thread_index_in_threadgroup;
        if (tid < 16) table[tid] = TABLE_IQ4_MIXTE[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint l0 = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    if (l0 >= S0) return;
    float ag[NT], au[NT];
    for (int t = 0; t < NT; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    lignes_g<NT, K>(wg + size_t(l0) * ((K / POIDS_B_g) * OCTETS_B_g), x, fil, table, ag);
    lignes_u<NT, K>(wu + size_t(l0) * ((K / POIDS_B_u) * OCTETS_B_u), x, fil, table, au);
    for (int t = 0; t < NT; t++) {
        const float g = simd_sum(ag[t]), v = simd_sum(au[t]);
        if (fil == 0) h[t * S0 + l0] = activation_lm(g, ACT) * v;
    }
"""


def _renommer(source: str, suffixe: str) -> str:
    import re
    for nom in _NOMS_PARTS:
        source = re.sub(rf"\b{nom}\b", f"{nom}_{suffixe}", source)
    return source


def _fournisseur(nom_type: str, suffixe: str) -> str:
    if nom_type == "IQ4_XS":
        return _IQ4XS_MIXTE.replace("@", suffixe)
    return _renommer(G._PARTS_V2[nom_type] + _DECODE[nom_type], suffixe) + _V2_MIXTE.replace("@", suffixe)


def mixte_possible(porte, haut, colonnes: int) -> bool:
    """porte_haut_mixte sait-il lire ces deux matrices (formats, largeur) ?"""
    return (porte in FORMATS_MIXTE and haut in FORMATS_MIXTE and colonnes % 256 == 0)


NSG_MIXTE = 4


def porte_haut_mixte(fmt_porte: str, fmt_haut: str, x: mx.array, porte: mx.array, haut: mx.array, sorties: int,
                     colonnes: int, activation: str) -> mx.array:
    """x (T, colonnes) float32, 1 ≤ T ≤ NT_MULTI ; porte et haut (sorties, octets par ligne) uint8 dans leurs formats
    → h (T, sorties) = act(porte·x) ⊙ (haut·x)."""
    T = x.shape[0]
    cle = ("mixte", fmt_porte, fmt_haut)
    if cle not in _NOYAUX:
        table = "IQ4_XS" in (fmt_porte, fmt_haut)
        entete = (G._ENTETE_V2 + G._ACTIVATIONS + _TABLE_MIXTE + _fournisseur(fmt_porte, "g")
                  + _fournisseur(fmt_haut, "u"))
        _NOYAUX[cle] = (mx.fast.metal_kernel(
            name=f"lumen_f_porte_haut_mixte_{fmt_porte.lower()}_{fmt_haut.lower()}", input_names=["x", "wg", "wu"],
            output_names=["h"], header=entete, source=_SOURCE_PORTE_HAUT_MIXTE), int(table))
    noyau, table = _NOYAUX[cle]
    return noyau(
        inputs=[x.astype(mx.float32), porte, haut],
        template=[("NT", T), ("K", colonnes), ("NSG", NSG_MIXTE), ("S0", sorties), ("ACT", G._CODES_ACT[activation]),
                  ("TABLE", table)],
        grid=(32, -(-sorties // NSG_MIXTE) * NSG_MIXTE, 1), threadgroup=(32, NSG_MIXTE, 1),
        output_shapes=[(T, sorties)], output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# IQ4_XS, 2 à NT_MULTI jetons (lot O3a) : le GEMV de noyaux.py (_SOURCE_IQ4XS : morceaux de 16 poids, table en mémoire
# partagée, mêmes expressions et mêmes instructions), avec RL lignes par groupe SIMD qui partagent chaque lecture de x
# et des jetons par groupes de NG. Ligne par ligne, au bit près le GEMV de noyaux.py (celui d'un jeton).

_SOURCE_IQ4XS_LIGNES = """
    const uint fil = thread_index_in_simdgroup;
    threadgroup float table[16];
    const uint tid = thread_index_in_threadgroup;
    if (tid < 16) table[tid] = TABLE_IQ4_MIXTE[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint l0 = (threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup) * RL;
    if (l0 >= LIGNES) return;
    constexpr uint NB = K / 256;
    device const uchar* Wr[RL];
    for (int r = 0; r < RL; r++) Wr[r] = w + size_t(metal::min(l0 + uint(r), uint(LIGNES) - 1u)) * (NB * 136);
    float acc[NT][RL];
    for (int t = 0; t < NT; t++) for (int r = 0; r < RL; r++) acc[t][r] = 0.0f;
    for (uint c = fil; c < NB * 16; c += 32) {
        const uint sb = c >> 4, ib = (c >> 1) & 7u, mo = c & 1u;
        float dl[RL], wb[RL][8], wh[RL][8];
        for (int r = 0; r < RL; r++) {
            device const uchar* bl = Wr[r] + sb * 136;
            const float d = float(*(device const half*)bl);
            const uint sh = uint(*(device const ushort*)(bl + 2));
            const uint ls = ((uint(bl[4 + (ib >> 1)]) >> (4 * (ib & 1u))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
            dl[r] = d * float(int(ls) - 32);
            const uint2 qq = *(device const uint2*)(bl + 8 + ib * 16 + mo * 8);
            for (int i = 0; i < 4; i++) {
                const uint o0 = (qq.x >> (8 * i)) & 0xFFu, o1 = (qq.y >> (8 * i)) & 0xFFu;
                wb[r][i] = table[o0 & 0xFu]; wh[r][i] = table[o0 >> 4];
                wb[r][4 + i] = table[o1 & 0xFu]; wh[r][4 + i] = table[o1 >> 4];
            }
        }
        const uint i0 = sb * 256 + ib * 32 + mo * 8;
        for (int t = 0; t < NT; t++) {
            device const float4* xb = (device const float4*)(x + t * K + i0);
            device const float4* xh = (device const float4*)(x + t * K + i0 + 16);
            const float4 b0 = xb[0], b1 = xb[1], h0 = xh[0], h1 = xh[1];
            for (int r = 0; r < RL; r++) {
                const float s = wb[r][0] * b0.x + wb[r][1] * b0.y + wb[r][2] * b0.z + wb[r][3] * b0.w
                              + wb[r][4] * b1.x + wb[r][5] * b1.y + wb[r][6] * b1.z + wb[r][7] * b1.w
                              + wh[r][0] * h0.x + wh[r][1] * h0.y + wh[r][2] * h0.z + wh[r][3] * h0.w
                              + wh[r][4] * h1.x + wh[r][5] * h1.y + wh[r][6] * h1.z + wh[r][7] * h1.w;
                acc[t][r] += dl[r] * s;
            }
        }
    }
    for (int t = 0; t < NT; t++)
        for (int r = 0; r < RL; r++) {
            const float s = simd_sum(acc[t][r]);
            if (fil == 0 && l0 + r < LIGNES) y[t * LIGNES + l0 + r] = s;
        }
"""

RL_IQ4XS = 2
NSG_IQ4XS = 8


def gemv_iq4xs(x: mx.array, w: mx.array, lignes: int, colonnes: int, rl: int | None = None) -> mx.array:
    """x (T, colonnes) float32, w (lignes, octets) IQ4_XS → (T, lignes) : chaque ligne = noyaux.gemv au bit près."""
    T = x.shape[0]
    rl = rl or RL_IQ4XS
    if "iq4xs" not in _NOYAUX:
        _NOYAUX["iq4xs"] = mx.fast.metal_kernel(name="lumen_f_gemv_iq4xs_lignes", input_names=["x", "w"],
                                                output_names=["y"], header=_TABLE_MIXTE, source=_SOURCE_IQ4XS_LIGNES)
    groupes = -(-lignes // rl)
    return _NOYAUX["iq4xs"](
        inputs=[x.astype(mx.float32), w], template=[("NT", T), ("K", colonnes), ("LIGNES", lignes), ("RL", rl),
                                                     ("NSG", NSG_IQ4XS)],
        grid=(32, -(-groupes // NSG_IQ4XS) * NSG_IQ4XS, 1), threadgroup=(32, NSG_IQ4XS, 1),
        output_shapes=[(T, lignes)], output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------------------------------------------------------
# qwen35, entrée d'une couche d'attention à porte (lot O3a), 1 à NT_MULTI jetons, en UN lancement au lieu de 8 à 10 :
# découpe [q | porte] de chaque tête, RMSNorm de q et de k par tête (gains attn_q_norm, attn_k_norm), RoPE neox des
# `dims` premières composantes (texte : t = h = w = position), σ(porte), k et v au type du cache. Un groupe SIMD par
# ligne (tête q, tête k, ou D valeurs de v) ; angles p·θ_i comme rope_qkv1 (θ_i = θh + θl, produit en double flottant).
# Le même noyau sert à T = 1 et aux passes de vérification : chaque ligne y est calculée comme un jeton seul.

_SOURCE_ENTREE_PORTE = """
    const uint fil = thread_index_in_simdgroup;
    const uint y = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    constexpr uint E = D / 32, NP = DIMS / 2;
    constexpr uint VR = (HKV * DV + D - 1) / D;
    if (y >= NT * (H + HKV + VR)) return;
    if (y >= NT * (H + HKV)) {                               // v : recopie au type du cache
        const uint r = y - NT * (H + HKV), t = r / VR, c = (r % VR) * D;
        /*Q8*/{
            float vv[E];
            for (uint e = 0; e < E; e++) {
                const uint i = c + fil * E + e;
                vv[e] = i < HKV * DV ? v[t * (HKV * DV) + i] : 0.0f;
            }
            quantifier_q8<E>(vv, fil, t * (HKV * DV) + c + fil * E, c + fil * E < HKV * DV, v_out, v_d);
            return;
        }/*FINQ8*/
        for (uint e = 0; e < E; e++) {
            const uint i = c + fil * E + e;
            if (i < HKV * DV) v_out[t * (HKV * DV) + i] = OUT(v[t * (HKV * DV) + i]);
        }
        return;
    }
    const bool est_q = y < NT * H;
    const uint t = est_q ? y / H : (y - NT * H) / HKV, h = est_q ? y % H : (y - NT * H) % HKV;
    device const float* src = est_q ? qg + t * (H * 2 * D) + h * (2 * D) : k + t * (HKV * D) + h * D;
    device const float* w = est_q ? wq : wk;
    float xv[E];
    float ss = 0.0f;
    for (uint e = 0; e < E; e++) { xv[e] = src[fil * E + e]; ss += xv[e] * xv[e]; }
    ss = simd_sum(ss);
    const float inv = metal::rsqrt(ss / float(D) + EPS);
    for (uint e = 0; e < E; e++) xv[e] = xv[e] * inv * w[fil * E + e];
    // RoPE neox partielle : paire (i, i + NP), i < NP ; la moitié de la paire est chez le fil ± NP / E
    const float p = float(pos[t]);
    const uint d0 = fil * E;
    const uint autre = d0 < DIMS ? (d0 < NP ? fil + NP / E : fil - NP / E) : fil;
    float sortie[E];
    for (uint e = 0; e < E; e++) {
        const float b = simd_shuffle(xv[e], ushort(autre));
        const uint d = d0 + e;
        if (d < DIMS) {
            const uint j = d % NP;
            const float th = th_h[j];
            const float ph = p * th;
            const float pe = metal::fma(p, th, -ph) + p * th_l[j];
            const float c0 = metal::precise::cos(ph), s0 = metal::precise::sin(ph);
            const float r = 1.0f - 0.5f * pe * pe;
            const float c_ = c0 * r - s0 * pe, s_ = s0 * r + c0 * pe;
            sortie[e] = d < NP ? xv[e] * c_ - b * s_ : b * s_ + xv[e] * c_;
        } else {
            sortie[e] = xv[e];
        }
    }
    if (est_q) {
        for (uint e = 0; e < E; e++) {
            q_out[(t * H + h) * D + d0 + e] = sortie[e];
            const float g = src[D + d0 + e];
            porte_out[(t * H + h) * D + d0 + e] = 1.0f / (1.0f + metal::exp(-g));
        }
    } else {
        /*Q8*/quantifier_q8<E>(sortie, fil, (t * HKV + h) * D + d0, true, k_out, k_d);
        return;/*FINQ8*/
        for (uint e = 0; e < E; e++) k_out[(t * HKV + h) * D + d0 + e] = OUT(sortie[e]);
    }
"""

# Quantification q8_0 de ggml (comme calcul._quantifier_q8_0) des E valeurs d'un fil, blocs de 32 = 32 / E fils voisins :
# d = max|x| / 127 (gardé en float16), q = arrondi(x / d), moitié loin de zéro.
_ENTETE_ENTREE_Q8 = """
template <uint E_>
inline void quantifier_q8(thread float* x, uint fil, uint i0, bool ecrire, device int8_t* q, device half* d) {
    float m = 0.0f;
    for (uint e = 0; e < E_; e++) m = metal::max(m, metal::fabs(x[e]));
    for (uint s = 1; s < 32 / E_; s <<= 1) m = metal::max(m, simd_shuffle_xor(m, ushort(s)));
    const float dd = m / 127.0f;
    const float inv = dd != 0.0f ? 1.0f / dd : 0.0f;
    if (!ecrire) return;
    for (uint e = 0; e < E_; e++) {
        const float u = x[e] * inv;
        q[i0 + e] = int8_t(metal::sign(u) * metal::floor(metal::fabs(u) + 0.5f));
    }
    if (i0 % 32 == 0) d[i0 / 32] = half(dd);
}
"""

NSG_ENTREE = 8


def entree_porte_possible(H: int, Hkv: int, D: int, Dv: int, dims: int) -> bool:
    E = D // 32
    return D % 32 == 0 and dims % 2 == 0 and 0 < dims <= D and (dims // 2) % E == 0 and Dv > 0


def entree_porte(qg: mx.array, k: mx.array, v: mx.array, wq: mx.array, wk: mx.array, pos: mx.array, th_h: mx.array,
                 th_l: mx.array, *, H: int, Hkv: int, D: int, Dv: int, dims: int, eps: float, dtype_cache,
                 q8: bool = False):
    """qg (T, H·2D), k (T, Hkv·D), v (T, Hkv·Dv) float32 ; pos (T,) int32 ; θ_i = th_h + th_l (dims / 2,)
    → (q (T, H, D) float32 normé et tourné, σ(porte) (T, H·D) float32, k (T, Hkv·D) et v (T, Hkv·Dv) au type du
    cache)."""
    T = qg.shape[0]
    cle = ("entree_porte", float(eps), q8)
    if cle not in _NOYAUX:
        import re
        source = _SOURCE_ENTREE_PORTE.replace("EPS", f"{float(eps):.9e}f")
        source = re.sub(r"/\*Q8\*/|/\*FINQ8\*/", "", source) if q8 else re.sub(r"/\*Q8\*/.*?/\*FINQ8\*/", "",
                                                                                     source, flags=re.S)
        _NOYAUX[cle] = mx.fast.metal_kernel(
            name="lumen_f_entree_porte" + ("_q8" if q8 else ""),
            input_names=["qg", "k", "v", "wq", "wk", "pos", "th_h", "th_l"],
            output_names=["q_out", "porte_out", "k_out", "v_out"] + (["k_d", "v_d"] if q8 else []),
            header=_ENTETE_ENTREE_Q8 if q8 else "", source=source)
    lignes = T * (H + Hkv + -(-(Hkv * Dv) // D))
    sorties = [(T, H, D), (T, H * D), (T, Hkv * D), (T, Hkv * Dv)]
    types = [mx.float32, mx.float32] + ([mx.int8, mx.int8] if q8 else [dtype_cache, dtype_cache])
    if q8:
        sorties += [(T * Hkv * D // 32,), (T * Hkv * Dv // 32,)]
        types += [mx.float16, mx.float16]
    return tuple(_NOYAUX[cle](
        inputs=[qg.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), wq.astype(mx.float32),
                wk.astype(mx.float32), pos.astype(mx.int32), th_h, th_l],
        template=[("NT", T), ("H", H), ("HKV", Hkv), ("D", D), ("DV", Dv), ("DIMS", dims), ("NSG", NSG_ENTREE),
                  ("OUT", mx.float32 if q8 else dtype_cache)],
        grid=(32, -(-lignes // NSG_ENTREE) * NSG_ENTREE, 1), threadgroup=(32, NSG_ENTREE, 1),
        output_shapes=sorties, output_dtypes=types))


__all__ = ["FORMATS_MIXTE", "NT_MULTI", "activation_produit", "attention_lignes", "entree_porte", "entree_porte_possible",
           "gemv_iq4xs", "gemvn",
           "gemvn_porte_haut", "mixte_possible", "porte_haut_mixte", "possible"]


# ---------------------------------------------------------------------------------------------------------------
# Brouillon MTP : le mot le plus probable de la tête de sortie, sans la lire en entier (F.noyau("argmax_tete")).
# La tête (248 320 × 4 096 en Q6_K pour le 9B : 834 Mo) coûtait 80 % d'une étape de brouillon. Une copie grossière
# (affine 2 bits de MLX, groupes de 64 : 318 Mo, faite une fois sur la puce en 0,1 s) donne les K_CANDIDATS meilleurs
# mots ; leurs lignes EXACTES (blocs GGUF) sont relues par gemv1, et le meilleur des K est rendu. Créneau puce du
# 28/11/2026, 352 états de la tête du 9B pendant de vrais brouillons : le mot de la tête exacte est parmi les 32 premiers
# de la copie 2 bits dans 100 % des cas (16 premiers : 99,4 %). Un brouillon ne change jamais la sortie (le modèle le
# vérifie) : une approximation ne coûte au pire qu'un jeton refusé.

K_CANDIDATS = 32
BITS_GROSSIERS = 2
GROUPE_GROSSIER = 64


def tete_grossiere(nom_type: str, brut: mx.array, lignes: int, colonnes: int) -> tuple:
    """Copie affine (codes, échelles, biais) de la matrice en blocs GGUF `brut` (lignes, octets par ligne)."""
    from ... import noyaux
    parts = []
    for a in range(0, lignes, 16384):
        b = min(lignes, a + 16384)
        w16 = noyaux.dequantifier(nom_type, brut[a:b], b - a, colonnes, mx.float16)
        parts.append(mx.quantize(w16, group_size=GROUPE_GROSSIER, bits=BITS_GROSSIERS))
        mx.eval(*parts[-1])
    copie = tuple(mx.concatenate([p[i] for p in parts], axis=0) for i in range(3))
    mx.eval(*copie)
    return copie


def argmax_tete(h: mx.array, nom_type: str, brut: mx.array, grossiere: tuple, lignes: int, colonnes: int) -> mx.array:
    """h (1, colonnes) float32 → (1,) int32 : le meilleur des K_CANDIDATS mots de la copie grossière, recalculés
    exactement (gemv1 sur leurs lignes GGUF). Rien n'est lu sur l'hôte."""
    codes, ech, biais = grossiere
    z = mx.quantized_matmul(h.astype(mx.float16), codes, ech, biais, transpose=True, group_size=GROUPE_GROSSIER,
                            bits=BITS_GROSSIERS).reshape(-1)
    k = min(K_CANDIDATS, lignes)
    candidats = mx.argpartition(-z.astype(mx.float32), kth=k - 1)[:k].astype(mx.int32)
    exacts = G.gemv1(nom_type, h.reshape(1, -1).astype(mx.float32), [mx.take(brut, candidats, axis=0)], [k], colonnes)
    return mx.take(candidats, mx.argmax(exacts.reshape(-1)).reshape(1))
