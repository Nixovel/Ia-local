# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Bloc Gated DeltaNet de Qwen3.8-Flash-Next (36 couches : toutes sauf 3, 7, 11, …, 47) : docs/attention.md §4.

  EtatGDN.nouveau()      état d'une couche pour une séquence (zéros)
  gdn(x, p, etat)        x (T, 2560) float32 → (T, 2560) float32 ; met à jour etat (réassigne etat.conv et etat.S)

Pour chaque jeton (poids du GGUF tels quels, têtes v dans l'ordre « tuilé » du fichier) :
  1. qkv = attn_qkv·x (10240), z = attn_gate·x (48 × 128), b = ssm_beta·x (48), a = ssm_alpha·x (48).
  2. Convolution causale en profondeur, 4 prises (ssm_conv1d, w[c, 3] = jeton courant), sur [3 entrées brutes
     précédentes ; qkv], puis SiLU. L'état de convolution garde les 3 dernières entrées BRUTES (avant SiLU).
  3. Découpe q (16 × 128) | k (16 × 128) | v (48 × 128) ; normes L2 par tête, epsilon dans la racine :
     u / sqrt(Σu² + 1e-6) ; q multiplié une seule fois par 1/√128.
  4. β = sigmoid(b) ; γ = exp(ssm_a · softplus(a + ssm_dt.bias)) (ssm_a contient déjà −exp(A_log)).
  5. Règle delta, tête v j ↔ tête k j % 16 (et non j // 3) :
       S_j ← γ S_j ;  S_j ← S_j + β k (v − S_jᵀ k)ᵀ ;  o_j = S_jᵀ q   (lecture APRÈS la mise à jour).
  6. RMSNorm de chaque tête de 128 (eps 1e-6) × ssm_norm × sigmoid(z) (porte SIGMOÏDE), puis ssm_out.
Les portes, normes et la récurrence sont en float32 ; seules les projections passent par Lineaire (float16 ou Q2_0).

Disposition de l'état : etat.S[j, dk, dv] (S_j ∈ R^{d_k × d_v}, comme docs/attention.md §4.4) ;
etat.conv[r, c] = entrée brute du canal c, r = 0 la plus ancienne, r = 2 la plus récente.

Calcul : trois noyaux Metal maison (mx.fast.metal_kernel) entre les projections, pour toute valeur de T :
  _PREP    conv + SiLU + normes L2 + portes, un groupe SIMD par (jeton, tête), plus le nouvel état de convolution ;
  _DELTA   la récurrence, séquentielle sur les T jetons, l'état gardé en registres du début à la fin de l'appel :
           chaque fil tient 16 lignes dk × 2 colonnes dv d'une tête ; 8 fils se partagent une colonne et réduisent
           leurs produits scalaires par simd_shuffle_xor. Il calcule Sᵀk et Sᵀq sur l'ancien état puis en déduit
           la lecture sur l'état mis à jour : o = γ·Sᵀq + β·(k·q)·err, avec err = v − γ·Sᵀk (même résultat que
           l'ordre de la spécification, un seul passage sur l'état par jeton) ;
  _SORTIE  RMSNorm par tête × ssm_norm × sigmoid(z).
Temps mesurés sur le M5 (couche 0, 2026-11-26) : récurrence 47 µs pour T = 1 (lire et réécrire l'état, 6,3 Mo,
≈ 134 Go/s) et 6,2 ms pour T = 2048 (≈ 57 % du débit FMA float32 mesuré du GPU) ; les trois noyaux ensemble 65 µs
et 8,5 ms. Pas de forme par morceaux : elle ne fait pas moins de calcul (le terme L·d² domine), et le matmul
« float32 » de MLX sur ce Mac n'est pas en float32 dès 4 lignes (écart relatif ~8e-4 contre float64, mesuré ;
exact en GEMV à 1 ligne), ce qui ne convient pas à la récurrence.

Les tableaux MLX ne sont jamais modifiés sur place : gdn() remplace etat.conv et etat.S par de nouveaux tableaux.
EtatGDN.copie() partage donc les tableaux sans rien recopier (instantané gratuit, par exemple avant une vérification
de brouillon) ; il ne faut simplement pas écrire dedans avec a[…] = ….
"""
from __future__ import annotations

import mlx.core as mx

# Dimensions du bloc (docs/attention.md §4.1)
D = 2560                       # entrée et sortie
TETES_K, DIM_K = 16, 128       # têtes q/k (Flash-Next ; Qwen4-35B-A3B : 16 aussi)
TETES_V, DIM_V = 48, 128       # têtes v (Flash-Next : 3 par tête k, appariement j % 16 ; Qwen4-35B-A3B : 32)
CANAUX = 2 * TETES_K * DIM_K + TETES_V * DIM_V   # 10240 canaux de convolution : q | k | v
# Décembre 2026 : les noyaux reçoivent le nombre de têtes (TK, TV) de la couche (lu dans la forme de ses poids, têtes)
# ci-dessous) ; les dimensions par tête (128) restent figées : diagnostic du catalogue.


def tetes(p: dict) -> tuple[int, int]:
    """(têtes k, têtes v) d'une couche GDN, d'après ses poids : ssm_a (une valeur par tête v) et la convolution
    (2·TK·128 + TV·128 canaux)."""
    tv = int(p["ssm_a"].shape[0])
    canaux = int(p["ssm_conv1d"].shape[0])
    return (canaux - tv * DIM_V) // (2 * DIM_K), tv
PRISES = 4                     # noyau de la convolution


class EtatGDN:
    """État d'une couche GDN pour une séquence (taille fixe, indépendante du contexte : ≈ 3,1 Mo)."""

    __slots__ = ("conv", "S")

    def __init__(self, conv: mx.array, S: mx.array):
        self.conv = conv       # (3, 10240) float32 : les 3 dernières entrées BRUTES (avant SiLU) de la convolution
        self.S = S             # (48, 128, 128) float32 : S[j, dk, dv]

    @staticmethod
    def nouveau(tk: int = TETES_K, tv: int = TETES_V) -> "EtatGDN":
        return EtatGDN(mx.zeros((PRISES - 1, 2 * tk * DIM_K + tv * DIM_V), dtype=mx.float32),
                       mx.zeros((tv, DIM_K, DIM_V), dtype=mx.float32))

    def copie(self) -> "EtatGDN":
        # Les tableaux MLX sont des valeurs : gdn() n'écrit jamais dedans, il les remplace (voir l'en-tête du module).
        return EtatGDN(self.conv, self.S)


# ---------------------------------------------------------------------------------------------------------------
# Noyau 1 : convolution + SiLU + normes L2 + portes. Grille (32, 64, T) : y < 16 → tête k/q y (q et k de la même
# tête dans le même groupe SIMD, pour calculer aussi k·q) ; y ≥ 16 → tête v y − 16 et ses deux portes.
# Chaque fil traite 4 canaux consécutifs.

_ENTETE_PREP = """
inline float silu_lm(float u) { return u / (1.0f + metal::exp(-u)); }
inline float sigmoide_lm(float u) { return 1.0f / (1.0f + metal::exp(-u)); }
// log(1 + w) précis pour w petit (astuce de Kahan : Metal n'a pas de log1p)
inline float log1p_lm(float w) {
    const float u = 1.0f + w;
    return (u == 1.0f) ? w : metal::log(u) * (w / (u - 1.0f));
}
// softplus(u) = log(1 + exp(u)), et u lui-même au-delà de 20 (seuil de PyTorch et de ggml)
inline float softplus_lm(float u) { return u > 20.0f ? u : log1p_lm(metal::exp(u)); }

// Convolution causale de 4 prises pour les canaux c..c+3 au jeton t, puis SiLU. Les lignes d'indice < 0 viennent
// de l'état (3 entrées brutes précédentes, la plus ancienne en premier) ; w[c, 3] multiplie le jeton courant.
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

// Nouvel état de convolution, canaux c..c+3 : les 3 dernières lignes BRUTES de [état ; qkv]. Chaque ligne est
// écrite par un seul jeton (celui qui la lit), ou par le jeton 0 quand elle vient encore de l'ancien état (T < 3).
inline void etat_conv_lm(const device float* qkv, const device float* etat, device float* sortie, uint c, int t, int nT,
                        uint C) {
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
    constexpr uint C = 2 * TK * 128 + TV * 128;          // canaux de la convolution : q | k | v
    if (y < TK) {
        const uint cq = y * 128 + lane * 4, ck = TK * 128 + cq;
        float4 qv = conv_silu_lm(qkv, conv, wconv, cq, t, C);
        float4 kv = conv_silu_lm(qkv, conv, wconv, ck, t, C);
        // normes L2 par tête de 128, epsilon dans la racine ; 1/√128 appliqué à q, une seule fois
        const float nq = 1.0f / metal::precise::sqrt(simd_sum(metal::dot(qv, qv)) + 1e-6f);
        const float nk = 1.0f / metal::precise::sqrt(simd_sum(metal::dot(kv, kv)) + 1e-6f);
        qv *= nq * 0.088388347648318440f;
        kv *= nk;
        const float kq = simd_sum(metal::dot(qv, kv));
        *(device float4*)(q_out + t * (TK * 128) + cq) = qv;
        *(device float4*)(k_out + t * (TK * 128) + cq) = kv;
        if (lane == 0) kq_out[t * TK + y] = kq;
        etat_conv_lm(qkv, conv, conv_out, cq, t, nT, C);
        etat_conv_lm(qkv, conv, conv_out, ck, t, nT, C);
    } else {
        const uint j = y - TK, cv = 2 * TK * 128 + j * 128 + lane * 4;
        *(device float4*)(v_out + t * (TV * 128) + j * 128 + lane * 4) = conv_silu_lm(qkv, conv, wconv, cv, t, C);
        etat_conv_lm(qkv, conv, conv_out, cv, t, nT, C);
        if (lane == 0) {
            // ssm_a < 0 déjà (−exp(A_log)) : γ = exp(g) ∈ ]0, 1]
            gam_out[t * TV + j] = metal::exp(ssm_a[j] * softplus_lm(alpha[t * TV + j] + dt_bias[j]));
            bet_out[t * TV + j] = sigmoide_lm(beta[t * TV + j]);
        }
    }
"""

# ---------------------------------------------------------------------------------------------------------------
# Noyau 2 : la règle delta, séquentielle sur T. Grille (512, 48) : 16 groupes SIMD par tête v.
# Dans un groupe SIMD, le fil `lane` a part = lane / 4 (8 parts de 16 lignes dk) et c0 = lane % 4 ; il tient
# S[dk, dv] pour dk ∈ [16·part, 16·part + 16) et dv ∈ {8·sg + c0, 8·sg + 4 + c0}. Les 8 fils d'une colonne
# additionnent leurs produits partiels par simd_shuffle_xor (masques 4, 8, 16). Par jeton et par élément de l'état :
# deux FMA (Sᵀk, Sᵀq sur l'ancien état), puis S ← fma(k, β·err, γ·S).

_SOURCE_DELTA = """
    constexpr int E = 16;                 // lignes dk par fil
    constexpr int R = 2;                  // colonnes dv par fil
    constexpr int NC = 4;                 // colonnes voisines par passe (32 fils / 8 parts)
    const uint gx = thread_position_in_grid.x;
    const uint j = thread_position_in_grid.y;            // tête v (ordre du GGUF)
    const uint sg = gx / 32, lane = gx % 32;
    const uint part = lane / NC, c0 = lane % NC;
    const uint kh = j % TK;                              // tête k appariée : j % TK (ordre « tuilé »), PAS j / 3
    const int nT = T;
    int dv[R];
    for (int r = 0; r < R; r++) dv[r] = sg * NC * R + r * NC + c0;
    float s[R][E];
    const device float* Sj = S + j * 16384 + part * E * 128;
    for (int e = 0; e < E; e++)
        for (int r = 0; r < R; r++) s[r][e] = Sj[e * 128 + dv[r]];
    for (int t = 0; t < nT; t++) {
        const device float4* kt = (const device float4*)(k + (t * TK + kh) * 128 + part * E);
        const device float4* qt = (const device float4*)(q + (t * TK + kh) * 128 + part * E);
        const float g = gam[t * TV + j], b = bet[t * TV + j], kqs = kq[t * TK + kh];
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
            const float err = v[(t * TV + j) * 128 + dv[r]] - g * ak[r];          // v − (γS)ᵀk
            if (part == (uint)r) o[(t * TV + j) * 128 + dv[r]] = g * aq[r] + b * kqs * err;   // S_nouveauᵀ q
            const float be = b * err;
            for (int e = 0; e < E; e++) s[r][e] = fma(kk[e], be, g * s[r][e]);  // γS + k (β err)ᵀ
        }
    }
    device float* Sn = S_out + j * 16384 + part * E * 128;
    for (int e = 0; e < E; e++)
        for (int r = 0; r < R; r++) Sn[e * 128 + dv[r]] = s[r][e];
"""

# ---------------------------------------------------------------------------------------------------------------
# Noyau 3 : RMSNorm de chaque tête de 128 (eps 1e-6) × ssm_norm × sigmoid(z). Grille (32, 48, T).

_SOURCE_SORTIE = """
    const uint lane = thread_position_in_grid.x, j = thread_position_in_grid.y, t = thread_position_in_grid.z;
    const uint i = t * (TV * 128) + j * 128 + lane * 4;
    const float4 ov = *(const device float4*)(o + i);
    const float inv = 1.0f / metal::precise::sqrt(simd_sum(metal::dot(ov, ov)) / 128.0f + 1e-6f);
    const float4 zv = *(const device float4*)(z + i);
    const float4 wv = *(const device float4*)(w + lane * 4);
    *(device float4*)(y + i) = ov * inv * wv * (1.0f / (1.0f + metal::exp(-zv)));
"""

# Créés une fois au chargement du module (la compilation Metal a lieu au premier appel, puis reste en cache).
_PREP = mx.fast.metal_kernel(
    name="lumen_gdn_prep",
    input_names=["qkv", "conv", "wconv", "alpha", "beta", "ssm_a", "dt_bias", "T"],
    output_names=["q_out", "k_out", "v_out", "kq_out", "gam_out", "bet_out", "conv_out"],
    header=_ENTETE_PREP, source=_SOURCE_PREP)
_DELTA = mx.fast.metal_kernel(
    name="lumen_gdn_delta",
    input_names=["q", "k", "v", "gam", "bet", "kq", "S", "T"],
    output_names=["o", "S_out"], source=_SOURCE_DELTA)
_SORTIE = mx.fast.metal_kernel(
    name="lumen_gdn_sortie", input_names=["o", "z", "w"], output_names=["y"], source=_SOURCE_SORTIE)


def _pretraiter(qkv: mx.array, a: mx.array, b: mx.array, p: dict, conv: mx.array, nT: mx.array):
    """→ q (T, 16, 128) normée × 1/√128, k (T, 16, 128) normée, v (T, 48, 128), k·q (T, 16), γ (T, 48), β (T, 48),
    nouvel état de convolution (3, 10240)."""
    T = qkv.shape[0]
    tk, tv = tetes(p)
    return _PREP(
        inputs=[qkv, conv, p["ssm_conv1d"], a, b, p["ssm_a"], p["ssm_dt.bias"], nT],
        template=[("TK", tk), ("TV", tv)],
        output_shapes=[(T, tk, DIM_K), (T, tk, DIM_K), (T, tv, DIM_V), (T, tk),
                       (T, tv), (T, tv), (PRISES - 1, 2 * tk * DIM_K + tv * DIM_V)],
        output_dtypes=[mx.float32] * 7,
        grid=(32, tk + tv, T), threadgroup=(32, 8, 1))


def _delta(q: mx.array, k: mx.array, v: mx.array, gam: mx.array, bet: mx.array, kq: mx.array, S: mx.array,
           nT: mx.array) -> tuple[mx.array, mx.array]:
    """Règle delta sur T jetons → (o (T, 48, 128), nouvel état S (48, 128, 128))."""
    T, tk = q.shape[0], q.shape[1]
    tv = v.shape[1]
    return _DELTA(
        inputs=[q, k, v, gam, bet, kq, S, nT], template=[("TK", tk), ("TV", tv)],
        output_shapes=[(T, tv, DIM_V), (tv, DIM_K, DIM_V)], output_dtypes=[mx.float32, mx.float32],
        grid=(512, tv, 1), threadgroup=(64, 1, 1))


def gdn(x: mx.array, p: dict, etat: EtatGDN, garde: list | None = None) -> mx.array:
    """x : (T, 2560) float32 ; p = Poids(modele).couche(l) pour une couche GDN (clés : "attn_qkv", "attn_gate",
    "ssm_alpha", "ssm_beta", "ssm_out" → Lineaire ; "ssm_a", "ssm_dt.bias", "ssm_norm" → mx.array float32 ;
    "ssm_conv1d" → mx.array float32 (10240, 4), w[c, k], k = 3 = jeton courant). Met à jour etat (réassigne
    etat.conv et etat.S) et renvoie (T, 2560) float32.
    garde : vérification d'un brouillon MTP (modele.Modele.verifier) : on y ajoute (etat, état d'avant, qkv, a, b, p),
    de quoi revenir ensuite à l'état après les n premiers jetons (reprendre)."""
    x = x.astype(mx.float32)
    T = x.shape[0]
    if T == 0:
        return mx.zeros((0, D), dtype=mx.float32)
    nT = mx.array(T, dtype=mx.int32)
    # 1. Projections (Lineaire rend le type de x : float32)
    qkv = p["attn_qkv"](x)                                   # (T, 10240)
    z = p["attn_gate"](x)                                    # (T, 6144)
    b = p["ssm_beta"](x)                                     # (T, 48)
    a = p["ssm_alpha"](x)                                    # (T, 48)
    if garde is not None:
        garde.append((etat, etat.conv, etat.S, qkv, a, b, p))
    # 2 à 4. Convolution, SiLU, normes, portes
    q, k, v, kq, gam, bet, conv = _pretraiter(qkv, a, b, p, etat.conv, nT)
    # 5. Récurrence
    o, S = _delta(q, k, v, gam, bet, kq, etat.S, nT)
    # 6. Norme, porte sigmoïde, projection de sortie
    tv = o.shape[1]
    y = _SORTIE(inputs=[o, z, p["ssm_norm"]], template=[("TV", tv)], output_shapes=[(T, tv * DIM_V)],
                output_dtypes=[mx.float32], grid=(32, tv, T), threadgroup=(32, 8, 1))[0]
    etat.conv, etat.S = conv, S
    return p["ssm_out"](y)


def reprendre(garde: tuple, n: int) -> None:
    """Après une vérification (gdn(…, garde=…) sur T jetons) : l'état de la couche revient à celui qu'aurait donné la
    lecture des n premiers jetons seulement (1 ≤ n ≤ T) ; mêmes noyaux, recalculés à partir de l'état d'avant et des
    projections des n premiers jetons (la récurrence de _DELTA va jeton après jeton : même résultat au bit près)."""
    etat, conv0, S0, qkv, a, b, p = garde
    T = qkv.shape[0]
    if n >= T:
        return
    nT = mx.array(n, dtype=mx.int32)
    q, k, v, kq, gam, bet, conv = _pretraiter(qkv[:n], a[:n], b[:n], p, conv0, nT)
    _, S = _delta(q, k, v, gam, bet, kq, S0, nT)
    etat.conv, etat.S = conv, S
