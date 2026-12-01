# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Noyaux fusionnés du lot O3b (F-mlx, sur la puce seulement) : la génération de Gemma 4 et d'Inkling 2 passait surtout
son temps en LANCEMENTS. Sur le M5, chaque petite opération dépendante coûte ≈ 4 µs à la puce, quelle que soit sa
taille (mesuré le 28/11/2026 : 1 000 rms_norm enchaînées sur 2 816 valeurs, 4,1 ms) ; une couche de Gemma 4 26B en
faisait ≈ 42 en génération, une visite de couche d'Inkling 2 plus de 90. Ici, les opérations élémentaires d'une même
étape sont faites en un noyau.

Branchement : calcul.CalculMlx.noyau appelle extension(F, nom, repli) pour les noms qu'il ne sert pas lui-même ; la
fonction rend None pour tout nom inconnu (le repli reste pris). Rien n'est compilé à l'import : chaque noyau Metal est
compilé à son premier appel, puis gardé.

Contrats (le repli, écrit avec les opérations de F, est dans l'architecture qui demande le noyau) :
  gemma4_qkv(q, k, v, qn, kn, eps, pos, pos_np, rope, type_cache, *, H, Hkv, D, Dv)
        q (T, H·D), k (T, Hkv·D), v (T, Hkv·Dv) ou None (couche globale : v = k brut) → (rope(rms(q)·qn) (T, H, D)
        float32, rope(rms(k)·kn) (T, Hkv·D), rms(v) (T, Hkv·Dv)), k et v au type du cache (float16 pour un cache
        « f16 », sinon float32). RoPE neox ; cos et sin des angles p·θ_i calculés en float64 sur le processeur.
  gemma4_apres_attention(y, x, wa, poids, eps)
        r = x + rms(y)·wa, puis rms(r)·w pour chaque w de poids (1 à 3) → [r, n_0, …].
  gemma4_fin(r, yd, ye, p1, p2, pf, echelle, wn, eps)
        y = rms(yd)·p1 + rms(ye)·p2 (ye None : y = yd), x = (r + rms(y)·pf)·echelle, h = rms(x)·wn (wn None : pas de
        h) → (x, h).
  routeur_topk(logits, k, mode, vecteur, echelle)
        « softmax » (Gemma 4) : p = softmax(logits), ids = k plus grands p (égalité : plus petit indice),
        w = (p·vecteur)[ids] / Σ p[ids] (vecteur None : 1) ;
        « sigmoide » (Inkling 2) : p = σ(logits), ids = k plus grands p + vecteur (biais, ou None),
        w = p[ids] / (Σ p[ids] + 1e-20) · echelle  → (ids (T, k) int32, w (T, k) float32).
Chaque noyau traite T lignes indépendantes (une par groupe) de la même façon : une passe de 2 à 5 jetons (MTP) y
calcule chaque ligne au bit près comme un jeton seul.

Précision : tout en float32 ; normes x·(1/√(moyenne(x²) + ε))·w comme mx.fast.rms_norm (sommes dans un autre ordre :
~1e-7 relatif) ; exponentielles « precise ».
"""
from __future__ import annotations

import functools

import mlx.core as mx
import numpy as np

f32, f16 = mx.float32, mx.float16
LIGNES_MAX = 8                      # lignes (jetons) au plus par appel : génération et petites passes (MTP)

_NOYAUX: dict = {}                  # noyaux Metal compilés, par clé


def _noyau(cle, **kw):
    """Le noyau Metal de cette clé, compilé au premier appel (mx.fast.metal_kernel) ; les arguments appelables
    (source, en-tête : chaînes longues à fabriquer) ne sont évalués qu'à ce premier appel."""
    k = _NOYAUX.get(cle)
    if k is None:
        k = _NOYAUX[cle] = mx.fast.metal_kernel(**{n: (v() if callable(v) else v) for n, v in kw.items()})
    return k


def _eps(source: str, eps: float) -> str:
    return source.replace("EPS", f"{float(eps):.9e}f")


def _fils(E: int) -> int:
    """Fils d'un groupe qui parcourt une ligne de E valeurs (multiple de 32, au plus 1 024)."""
    return 1024 if E >= 2048 else (512 if E >= 1024 else 256)


def _ok(*xs) -> bool:
    return all(isinstance(x, mx.array) for x in xs)


_SOMME = """
// somme d'un nombre par fil sur tout le groupe (au plus 32 groupes SIMD) ; red : 32 floats de mémoire partagée
inline float somme_groupe(float v, threadgroup float* red, uint fil, uint sg, uint nsg) {
    v = simd_sum(v);
    if (fil == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < nsg; i++) t += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
"""

# ---------------------------------------------------------------------------------------------------------------
# Gemma 4 : q, k et v après leurs projections. Un groupe de D fils par tête : têtes de q [0, H), de k [H, H + Hkv),
# de v [H + Hkv, H + 2·Hkv) ; ligne t = groupe z. Norme de la tête (gain qn ou kn ; v sans gain), puis RoPE neox
# des DIMS premières composantes (q et k), écriture au type du cache (OUT) pour k et v.

_SOURCE_G4_QKV = """
    const uint d = thread_position_in_threadgroup.x;
    const uint h = threadgroup_position_in_grid.y, t = threadgroup_position_in_grid.z;
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    constexpr uint NSG = D / 32, MOITIE = DIMS / 2;
    threadgroup float red[32];
    threadgroup float nv[D];
    float val;
    if (h < H) val = q[t * (H * D) + h * D + d];
    else if (h < H + HKV) val = k[t * (HKV * D) + (h - H) * D + d];
    else val = V_DE_K ? k[t * (HKV * D) + (h - H - HKV) * D + d] : v[t * (HKV * D) + (h - H - HKV) * D + d];
    const float tot = somme_groupe(val * val, red, fil, sg, NSG);
    const float inv = metal::precise::rsqrt(tot / float(D) + EPS);
    float n = val * inv;
    if (h >= H + HKV) { v_out[t * (HKV * D) + (h - H - HKV) * D + d] = OUT(n); return; }   // tout le groupe
    n = (h < H ? qn[d] : kn[d]) * n;
    nv[d] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = n;
    if (d < DIMS) {
        const uint j = d % MOITIE;
        const float c = cs[t * MOITIE + j], s = sn[t * MOITIE + j];
        r = d < MOITIE ? n * c - nv[d + MOITIE] * s : n * c + nv[d - MOITIE] * s;
    }
    if (h < H) q_out[t * (H * D) + h * D + d] = r;
    else k_out[t * (HKV * D) + (h - H) * D + d] = OUT(r);
"""

_THETAS: dict = {}
_ANGLES: dict = {}


def _theta(dims: int, base: float, facteurs) -> np.ndarray:
    """θ_i = base^(−2i/dims) / facteur_i (float64), comme la table de F.rope."""
    cle = (int(dims), float(base), id(facteurs))
    th = _THETAS.get(cle)
    if th is None:
        n = dims // 2
        th = float(base) ** (-2.0 * np.arange(n) / dims)
        if facteurs is not None:
            ff = np.array(facteurs.astype(f32) if isinstance(facteurs, mx.array) else facteurs, np.float64).reshape(-1)
            th = th / ff[:n]
        _THETAS[cle] = (th, facteurs)          # garde facteurs : son id reste le sien
        return th
    return th[0]


def cos_sin(pos_np: np.ndarray, dims: int, base: float, facteurs=None) -> tuple[mx.array, mx.array]:
    """cos et sin (T, dims / 2) float32 des angles p·θ_i, calculés en float64 ; ceux des dernières positions vus
    sont gardés (les couches d'un même jeton les partagent)."""
    p = np.asarray(pos_np, np.int64).reshape(-1)
    cle = (int(dims), float(base), id(facteurs), p.tobytes())
    cs = _ANGLES.get(cle)
    if cs is None:
        if len(_ANGLES) > 16:
            _ANGLES.clear()
        angle = p.astype(np.float64)[:, None] * _theta(dims, base, facteurs)[None, :]
        cs = _ANGLES[cle] = (mx.array(np.cos(angle).astype(np.float32)), mx.array(np.sin(angle).astype(np.float32)))
    return cs


def gemma4_qkv(F, repli, q, k, v, qn, kn, eps, pos, pos_np, rope, type_cache, *, H, Hkv, D, Dv):
    T = int(np.asarray(pos_np).size) if pos_np is not None else 0
    dims = int(rope.get("dims", D))
    if (pos_np is None or not 0 < T <= LIGNES_MAX or rope.get("mode", "normal") != "neox" or D % 32 or D > 1024
            or Dv != D or dims > D or dims % 2 or float(rope.get("echelle", 1.0)) != 1.0
            or rope.get("sections") is not None or not _ok(q, k, qn, kn) or (v is not None and not _ok(v))
            or tuple(qn.shape) != (D,) or tuple(kn.shape) != (D,)):
        return repli(q, k, v, qn, kn, eps, pos, pos_np, rope, type_cache, H=H, Hkv=Hkv, D=D, Dv=Dv)
    out = f16 if type_cache == "f16" else f32
    cle = ("g4_qkv", float(eps))
    noyau = _noyau(cle, name="lumen_o3b_g4_qkv", input_names=["q", "k", "v", "qn", "kn", "cs", "sn"],
                   output_names=["q_out", "k_out", "v_out"], header=lambda: _SOMME, source=lambda: _eps(_SOURCE_G4_QKV, eps))
    with mx.stream(F.appareil):
        cs, sn = cos_sin(pos_np, dims, rope.get("base", 10000.0), rope.get("facteurs"))
        kk = k.astype(f32)
        qo, ko, vo = noyau(
            inputs=[q.astype(f32), kk, kk if v is None else v.astype(f32), qn.astype(f32), kn.astype(f32), cs, sn],
            template=[("H", H), ("HKV", Hkv), ("D", D), ("DIMS", dims), ("V_DE_K", int(v is None)), ("OUT", out)],
            grid=(D, H + 2 * Hkv, T), threadgroup=(D, 1, 1),
            output_shapes=[(T, H, D), (T, Hkv * D), (T, Hkv * D)], output_dtypes=[f32, out, out])
    return qo, ko, vo


# ---------------------------------------------------------------------------------------------------------------
# Gemma 4 : après la projection de sortie de l'attention, r = x + rms(y)·wa et les entrées normées du FFN dense, du
# routeur et des experts (un groupe par ligne).

_SOURCE_G4_APRES = """
    const uint t = threadgroup_position_in_grid.y;
    const uint i0 = thread_position_in_threadgroup.x, nt = threads_per_threadgroup.x;
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, nsg = (nt + 31) / 32;
    threadgroup float red[32];
    device const float* yr = y + t * E;
    device const float* xr = x + t * E;
    float ss = 0.0f;
    for (uint i = i0; i < E; i += nt) { const float a = yr[i]; ss += a * a; }
    const float inv = metal::precise::rsqrt(somme_groupe(ss, red, fil, sg, nsg) / float(E) + EPS);
    float s2 = 0.0f;
    for (uint i = i0; i < E; i += nt) {
        const float a = xr[i] + wa[i] * (yr[i] * inv);
        r[t * E + i] = a;
        s2 += a * a;
    }
    const float inv2 = metal::precise::rsqrt(somme_groupe(s2, red, fil, sg, nsg) / float(E) + EPS);
    for (uint i = i0; i < E; i += nt) {
        const float b = r[t * E + i] * inv2;               // relu par le fil qui l'a écrite
        SORTIES
    }
"""


def gemma4_apres_attention(F, repli, y, x, wa, poids, eps):
    poids = list(poids)
    if not (_ok(y, x, wa, *poids) and 1 <= len(poids) <= 3 and y.ndim == 2 and tuple(x.shape) == tuple(y.shape)
            and 0 < y.shape[0] <= LIGNES_MAX and all(tuple(w.shape) == (y.shape[1],) for w in [wa] + poids)):
        return repli(y, x, wa, poids, eps)
    T, E = y.shape
    nw = len(poids)
    sorties = ["r"] + [f"o{i}" for i in range(nw)]
    noyau = _noyau(("g4_apres", nw, float(eps)), name=f"lumen_o3b_g4_apres{nw}",
                   input_names=["y", "x", "wa", "w0", "w1", "w2"], output_names=sorties, header=lambda: _SOMME,
                   source=lambda: _eps(_SOURCE_G4_APRES, eps).replace(
                       "SORTIES", " ".join(f"o{i}[t * E + i] = w{i}[i] * b;" for i in range(nw))))
    ws = [w.astype(f32) for w in poids] + [poids[0].astype(f32)] * (3 - nw)
    nf = _fils(E)
    with mx.stream(F.appareil):
        return list(noyau(inputs=[y.astype(f32), x.astype(f32), wa.astype(f32)] + ws,
                          template=[("E", E), ("NW", nw)], grid=(nf, T, 1), threadgroup=(nf, 1, 1),
                          output_shapes=[(T, E)] * (nw + 1), output_dtypes=[f32] * (nw + 1)))


# ---------------------------------------------------------------------------------------------------------------
# Gemma 4 : fin d'une couche (normes des sorties du FFN dense et des experts, résidu, échelle de la couche) et entrée
# normée de la couche suivante (ou de la tête).

_SOURCE_G4_FIN = """
    const uint t = threadgroup_position_in_grid.y;
    const uint i0 = thread_position_in_threadgroup.x, nt = threads_per_threadgroup.x;
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, nsg = (nt + 31) / 32;
    threadgroup float red[32];
    device const float* rr = r + t * E;
    device const float* dr = yd + t * E;
    device const float* er = ye + t * E;
    float sd = 0.0f, se = 0.0f;
    for (uint i = i0; i < E; i += nt) {
        const float a = dr[i];
        sd += a * a;
        if (MOE) { const float b = er[i]; se += b * b; }
    }
    float invd = 1.0f, inve = 1.0f;
    if (MOE) {
        invd = metal::precise::rsqrt(somme_groupe(sd, red, fil, sg, nsg) / float(E) + EPS);
        inve = metal::precise::rsqrt(somme_groupe(se, red, fil, sg, nsg) / float(E) + EPS);
    }
    float sy = 0.0f;
    for (uint i = i0; i < E; i += nt) {
        const float yv = MOE ? p1[i] * (dr[i] * invd) + p2[i] * (er[i] * inve) : dr[i];
        sy += yv * yv;
    }
    const float invy = metal::precise::rsqrt(somme_groupe(sy, red, fil, sg, nsg) / float(E) + EPS);
    const float ech = echelle[0];
    float sx = 0.0f;
    for (uint i = i0; i < E; i += nt) {
        const float yv = MOE ? p1[i] * (dr[i] * invd) + p2[i] * (er[i] * inve) : dr[i];
        float xv = rr[i] + pf[i] * (yv * invy);
        if (ECHELLE) xv = xv * ech;
        xo[t * E + i] = xv;
        sx += xv * xv;
    }
    SUITE_CODE
"""

_SUITE_G4 = """
    const float invx = metal::precise::rsqrt(somme_groupe(sx, red, fil, sg, nsg) / float(E) + EPS);
    for (uint i = i0; i < E; i += nt) ho[t * E + i] = wn[i] * (xo[t * E + i] * invx);"""

_ECHELLES: dict = {}


def _entier0() -> mx.array:
    a = _ECHELLES.get("i0")
    if a is None:
        a = _ECHELLES["i0"] = mx.array([0], dtype=mx.int32)
        mx.eval(a)
    return a


def _scalaire(v: float) -> mx.array:
    a = _ECHELLES.get(float(v))
    if a is None:
        a = _ECHELLES[float(v)] = mx.array([float(v)], dtype=f32)
        mx.eval(a)
    return a


def gemma4_fin(F, repli, r, yd, ye, p1, p2, pf, echelle, wn, eps):
    moe = ye is not None
    if not (_ok(r, yd, pf) and r.ndim == 2 and tuple(yd.shape) == tuple(r.shape) and 0 < r.shape[0] <= LIGNES_MAX
            and (not moe or (_ok(ye, p1, p2) and tuple(ye.shape) == tuple(r.shape)))
            and (wn is None or _ok(wn))):
        return repli(r, yd, ye, p1, p2, pf, echelle, wn, eps)
    T, E = r.shape
    suite = wn is not None
    noyau = _noyau(("g4_fin", moe, suite, float(eps)), name="lumen_o3b_g4_fin",
                   input_names=["r", "yd", "ye", "p1", "p2", "pf", "echelle", "wn"],
                   output_names=["xo", "ho"] if suite else ["xo"], header=lambda: _SOMME,
                   source=lambda: _eps(_SOURCE_G4_FIN.replace("SUITE_CODE", _SUITE_G4 if suite else ""), eps))
    pf32 = pf.astype(f32)
    with mx.stream(F.appareil):
        sortie = noyau(
            inputs=[r.astype(f32), yd.astype(f32), (ye if moe else yd).astype(f32), (p1 if moe else pf32).astype(f32),
                    (p2 if moe else pf32).astype(f32), pf32, _scalaire(echelle), (wn if suite else pf32).astype(f32)],
            template=[("E", E), ("MOE", int(moe)), ("ECHELLE", int(float(echelle) != 1.0))],
            grid=(_fils(E), T, 1), threadgroup=(_fils(E), 1, 1), output_shapes=[(T, E)] * (2 if suite else 1),
            output_dtypes=[f32] * (2 if suite else 1))
    return (sortie[0], sortie[1] if suite else None)


# ---------------------------------------------------------------------------------------------------------------
# Routeur des experts : probabilités, k meilleurs et poids, un groupe SIMD par ligne (N/32 valeurs par fil).

_SOURCE_TOPK = """
    const uint t = threadgroup_position_in_grid.y;
    const uint fil = thread_index_in_simdgroup;
    constexpr uint NPF = N / 32;
    float p[NPF], sel[NPF];
    if (MODE == 0) {
        float m = -INFINITY;
        for (uint j = 0; j < NPF; j++) { p[j] = logits[t * N + j * 32 + fil]; m = metal::max(m, p[j]); }
        m = simd_max(m);
        float s = 0.0f;
        for (uint j = 0; j < NPF; j++) { p[j] = metal::precise::exp(p[j] - m); s += p[j]; }
        s = simd_sum(s);
        for (uint j = 0; j < NPF; j++) { p[j] = p[j] / s; sel[j] = p[j]; }
    } else {
        for (uint j = 0; j < NPF; j++) {
            p[j] = 1.0f / (1.0f + metal::precise::exp(-logits[t * N + j * 32 + fil]));
            sel[j] = VECTEUR ? p[j] + vecteur[j * 32 + fil] : p[j];
        }
    }
    float pk[K];
    uint ik[K];
    float somme = 0.0f;
    for (uint r = 0; r < K; r++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint j = 0; j < NPF; j++) if (sel[j] > bv) { bv = sel[j]; bi = j * 32 + fil; }   // égalité : plus petit
        const float mv = simd_max(bv);
        const uint mi = simd_min(bv == mv ? bi : 0xFFFFFFFFu);
        const uint jm = mi / 32, fm = mi % 32;
        float mien = 0.0f;
        for (uint j = 0; j < NPF; j++) if (j == jm) { mien = p[j]; if (fil == fm) sel[j] = -INFINITY; }
        pk[r] = simd_shuffle(mien, ushort(fm));
        ik[r] = mi;
        somme += pk[r];
    }
    if (fil < K) {
        uint i = 0;
        float pv = 0.0f;
        for (uint r = 0; r < K; r++) if (r == fil) { i = ik[r]; pv = pk[r]; }
        ids[t * K + fil] = int(i);
        if (MODE == 0) w[t * K + fil] = (VECTEUR ? pv * vecteur[i] : pv) / somme;
        else w[t * K + fil] = pv / (somme + 1e-20f) * ECHELLE;
    }
"""


def routeur_topk(F, repli, logits, k, mode, vecteur, echelle):
    if not (_ok(logits) and logits.ndim == 2 and mode in ("softmax", "sigmoide") and 0 < logits.shape[0] <= LIGNES_MAX
            and logits.shape[1] % 32 == 0 and logits.shape[1] <= 1024 and 0 < k <= min(32, logits.shape[1])
            and (vecteur is None or (_ok(vecteur) and tuple(vecteur.shape) == (logits.shape[1],)))):
        return repli(logits, k, mode, vecteur, echelle)
    T, N = logits.shape
    src = _SOURCE_TOPK.replace("ECHELLE", f"{float(echelle):.9e}f")
    noyau = _noyau(("topk", float(echelle)), name="lumen_o3b_routeur_topk", input_names=["logits", "vecteur"],
                   output_names=["ids", "w"], source=src)
    with mx.stream(F.appareil):
        ids, w = noyau(inputs=[logits.astype(f32), logits if vecteur is None else vecteur.astype(f32)],
                       template=[("N", N), ("K", int(k)), ("MODE", 0 if mode == "softmax" else 1),
                                 ("VECTEUR", int(vecteur is not None))],
                       grid=(32, T, 1), threadgroup=(32, 1, 1), output_shapes=[(T, k), (T, k)],
                       output_dtypes=[mx.int32, f32])
    return ids, w


# ---------------------------------------------------------------------------------------------------------------
# Gemma 4 à experts : FFN dense et experts choisis lus dans les MÊMES lancements (un jeton). Porte et haut du FFN dense
# avec porte et haut des experts (même format dans le GGUF : Q4_K), puis bas du FFN dense avec bas des experts (même
# format dans chaque couche : Q8_0 ou Q5_0). Chaque ligne y est calculée par le code de gemv1_porte_haut, gemv1 et moe1
# (une ligne par groupe SIMD, mêmes parts, même ordre) : résultats identiques au bit près aux lancements séparés.

_SOURCE_G4_HAUT = """
    const uint fil = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    constexpr uint NB = D / POIDS_B, RB = NB * OCTETS_B;
    device const float* x;
    device const uchar* Wg;
    device const uchar* Wu;
    if (gsg < FD) {
        x = hf; Wg = wg + size_t(gsg) * RB; Wu = wu + size_t(gsg) * RB;
    } else {
        const uint e = (gsg - FD) / FE, l = (gsg - FD) % FE;
        if (e >= NK) return;
        const size_t ex = size_t(ids[e]);
        x = he; Wg = wge + (ex * 2 * FE + l) * RB; Wu = wge + (ex * 2 * FE + FE + l) * RB;
    }
    float ag = 0.0f, au = 0.0f;
    for (uint u = fil; u < NB * PARTS; u += 32) {
        const uint b = u / PARTS, p = u % PARTS;
        Morceau mo;
        charger_x(x, b, p, mo);
        ag += produit(Wg + b * OCTETS_B, p, mo);
        au += produit(Wu + b * OCTETS_B, p, mo);
    }
    const float a = simd_sum(ag), v = simd_sum(au);
    if (fil == 0) {
        if (gsg < FD) h_dense[gsg] = activation_lm(a, ACT) * v;
        else h_exps[gsg - FD] = act_ph(a, v, ACT, 0, 0);
    }
"""

_SOURCE_G4_BAS = """
    const uint fil = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    if (gsg < E) {
        constexpr uint NB = FD / POIDS_B, RB = NB * OCTETS_B;
        device const uchar* W = wd + size_t(gsg) * RB;
        float acc = 0.0f;
        for (uint u = fil; u < NB * PARTS; u += 32) {
            const uint b = u / PARTS, p = u % PARTS;
            Morceau mo;
            charger_x(h_dense, b, p, mo);
            acc += produit(W + b * OCTETS_B, p, mo);
        }
        const float s = simd_sum(acc);
        if (fil == 0) yd[gsg] = s;
    } else {
        const uint l = gsg - E;
        if (l >= E) return;
        constexpr uint NB = FE / POIDS_B, RB = NB * OCTETS_B, U = NB * PARTS;
        float acc = 0.0f;
        for (uint u = fil; u < NK * U; u += 32) {
            const uint e = u / U, v = u % U, b = v / PARTS, p = v % PARTS;
            Morceau mo;
            charger_x(h_exps + e * FE, b, p, mo);
            const float we = poids[e];
            acc += we * produit(wbe + (size_t(ids[e]) * E + l) * RB + b * OCTETS_B, p, mo);
        }
        const float s = simd_sum(acc);
        if (fil == 0) ye[l] = s;
    }
"""


def gemma4_ffn(F, repli, hf, porte, haut, bas, he, porte_haut_exps, bas_exps, ids, poids):
    """Contrat : (lin(gelu(lin(hf, porte)) ⊙ lin(hf, haut), bas), experts(he, porte_haut_exps, bas_exps, ids, poids))
    → (yd (1, E), ye (1, E))."""
    from . import noyaux_gpu as G
    pp, ph, pb, pe, pbe = (_v2(w) for w in (porte, haut, bas, porte_haut_exps, bas_exps))
    ok = (all(p is not None for p in (pp, ph, pb, pe, pbe)) and _ok(hf, he, ids, poids) and hf.ndim == 2
          and hf.shape[0] == 1 and tuple(he.shape) == tuple(hf.shape) and ids.ndim == 2 and ids.shape[0] == 1
          and len(porte_haut_exps.forme) == 3)
    if ok:
        E = hf.shape[1]
        Fd = porte.forme[0]
        N, F2, E2 = porte_haut_exps.forme
        Fe = F2 // 2
        ok = (pp[0] == ph[0] == pe[0] and pb[0] == pbe[0] and E2 == E and porte.forme == haut.forme == (Fd, E)
              and bas.forme == (E, Fd) and bas_exps.forme == (N, E, Fe) and not F2 % 2
              and G.moe1_possible((pe[0], pe[0], pbe[0]), E, Fe)
              and Fd % _POIDS_BLOC[pb[0]] == 0 and E % _POIDS_BLOC[pp[0]] == 0)
    if not ok:
        return repli(hf, porte, haut, bas, he, porte_haut_exps, bas_exps, ids, poids)
    k = ids.shape[1]
    fg, fd = pp[0], pb[0]
    kh = _noyau(("g4_haut", fg), name=f"lumen_o3b_g4_haut_{fg.lower()}",
                input_names=["hf", "wg", "wu", "he", "wge", "ids"], output_names=["h_dense", "h_exps"],
                header=lambda: G._ENTETE_V2 + G._PARTS_V2[fg] + G._ACTIVATIONS, source=lambda: _SOURCE_G4_HAUT)
    kb = _noyau(("g4_bas", fd), name=f"lumen_o3b_g4_bas_{fd.lower()}",
                input_names=["h_dense", "wd", "h_exps", "wbe", "ids", "poids"], output_names=["yd", "ye"],
                header=lambda: G._ENTETE_V2 + G._PARTS_V2[fd], source=lambda: _SOURCE_G4_BAS)
    nsg = G.NSG_V2
    plats = ids.reshape(-1).astype(mx.int32)
    with mx.stream(F.appareil):
        hd, hx = kh(inputs=[hf.astype(f32), pp[1], ph[1], he.astype(f32), pe[1], plats],
                    template=[("D", E), ("FD", Fd), ("FE", Fe), ("NK", k), ("NSG", nsg),
                              ("ACT", G._CODES_ACT["gelu"])],
                    grid=(32, -(-(Fd + k * Fe) // nsg) * nsg, 1), threadgroup=(32, nsg, 1),
                    output_shapes=[(1, Fd), (k, Fe)], output_dtypes=[f32, f32])
        yd, ye = kb(inputs=[hd, pb[1], hx, pbe[1], plats, poids.reshape(-1).astype(f32)],
                    template=[("E", E), ("FD", Fd), ("FE", Fe), ("NK", k), ("NSG", nsg)],
                    grid=(32, -(-(2 * E) // nsg) * nsg, 1), threadgroup=(32, nsg, 1),
                    output_shapes=[(1, E), (1, E)], output_dtypes=[f32, f32])
    return yd, ye


# ===============================================================================================================
# Inkling 2, un jeton (architectures/inkling2.py, _couche_fusion). Les GEMV lisent les blocs GGUF avec les « parts »
# v2 de noyaux_gpu (même code, même ordre des sommes que gemv1 et moe1 à une ligne par groupe SIMD).

_POIDS_BLOC = {"Q4_K": 256, "Q5_K": 256, "Q6_K": 256, "Q4_0": 32, "Q5_0": 32, "Q8_0": 32}


def _parts(fmt: str, partagees: bool = False) -> str:
    from . import noyaux_gpu as G
    return G._ENTETE_V2 + (G._parts_partagees(fmt) if partagees else G._PARTS_V2[fmt])


def _v2(w):
    """(format, octets (lignes, octets par ligne)) d'un Poids que lisent les parts v2, sinon None."""
    from . import noyaux_gpu as G
    from . import projections as P
    if not isinstance(w, P.PoidsMlx) or w.nom_type not in G.FORMATS_V2:
        return None
    prep = P._preparer(w, True)
    return (w.nom_type, prep[1]) if prep[0] == "natif" else None


def _f(v: float) -> str:
    return f"{float(v):.9e}f"


def _sigmoide_metal(x: str) -> str:
    """σ(x) comme mx.sigmoid (MLX : 1 / (1 + e^|x|), puis 1 − y pour x ≥ 0)."""
    return f"(({x}) < 0.0f ? 1.0f / (1.0f + metal::precise::exp(metal::abs({x}))) : " \
           f"1.0f - 1.0f / (1.0f + metal::precise::exp(metal::abs({x}))))"


# ---------- mélange en profondeur (requêtes de résidu)

def _source_melange(E: int, NS: int, NQ: int, NN: int, eps_m: float, eps: float) -> str:
    NS1 = NS + 1
    charge = " ".join(f"sv[{s}] = b{s}[t * E + i];" for s in range(NS)) + f" sv[{NS}] = xr[i] * invx;"
    normes = ""
    if NN:
        ecrit = " ".join(f"n{q}[t * E + i] = w{q}[i] * (m_out[(t * NQ + {q}) * E + i] * invn[{q}]);" for q in range(NN))
        normes = f"""
    float invn[NQ];
    for (uint q = 0; q < NQ; q++)
        invn[q] = metal::precise::rsqrt(somme_groupe(mm[q], red, fil, sg, nsg) / float(E) + {_f(eps)});
    for (uint i = i0; i < E; i += nt) {{ {ecrit} }}"""
    return f"""
    const uint t = threadgroup_position_in_grid.y;
    const uint i0 = thread_position_in_threadgroup.x, nt = threads_per_threadgroup.x;
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, nsg = (nt + 31) / 32;
    constexpr uint E = {E}, NS1 = {NS1}, NQ = {NQ}, NK = NQ * NS1;
    threadgroup float red[32];
    threadgroup float red2[32 * NK];
    threadgroup float sc[NK];
    device const float* xr = x + t * E;
    float ss = 0.0f;
    for (uint i = i0; i < E; i += nt) {{ const float a = xr[i]; ss += a * a; }}
    const float invx = metal::precise::rsqrt(somme_groupe(ss, red, fil, sg, nsg) / float(E) + {_f(eps_m)});
    float acc[NK];
    for (uint k = 0; k < NK; k++) acc[k] = 0.0f;
    for (uint i = i0; i < E; i += nt) {{
        float sv[NS1];
        {charge}
        rx[t * E + i] = sv[NS1 - 1];
        for (uint q = 0; q < NQ; q++) {{
            const float qv = qs[q * E + i];
            for (uint s = 0; s < NS1; s++) acc[q * NS1 + s] += qv * sv[s];
        }}
    }}
    for (uint k = 0; k < NK; k++) {{ const float v = simd_sum(acc[k]); if (fil == 0) red2[sg * NK + k] = v; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i0 < NK) {{ float v = 0.0f; for (uint g = 0; g < nsg; g++) v += red2[g * NK + i0]; sc[i0] = v * {_f(E ** -0.5)}; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p[NK];
    for (uint q = 0; q < NQ; q++) {{
        float m = -INFINITY;
        for (uint s = 0; s < NS1; s++) m = metal::max(m, sc[q * NS1 + s]);
        float z = 0.0f;
        for (uint s = 0; s < NS1; s++) {{ p[q * NS1 + s] = metal::precise::exp(sc[q * NS1 + s] - m); z += p[q * NS1 + s]; }}
        for (uint s = 0; s < NS1; s++) p[q * NS1 + s] = p[q * NS1 + s] / z;
    }}
    float mm[NQ];
    for (uint q = 0; q < NQ; q++) mm[q] = 0.0f;
    for (uint i = i0; i < E; i += nt) {{
        float sv[NS1];
        {charge}
        for (uint q = 0; q < NQ; q++) {{
            float a = 0.0f;
            for (uint s = 0; s < NS1; s++) a += p[q * NS1 + s] * sv[s];
            m_out[(t * NQ + q) * E + i] = a;
            mm[q] += a * a;
        }}
    }}{normes}
"""


def inkling2_melange(F, repli, blocs, x, requetes, normes, eps_m, eps):
    blocs = list(blocs)
    nq = requetes.shape[1] if isinstance(requetes, mx.array) and requetes.ndim == 3 else 0
    if not (_ok(x, requetes, *blocs) and x.ndim == 2 and x.shape[0] == 1 and 0 < nq <= 4 and len(blocs) <= 8
            and tuple(requetes.shape) == (1, nq, x.shape[1]) and all(tuple(b.shape) == tuple(x.shape) for b in blocs)
            and (normes is None or (len(normes) == nq and _ok(*normes)))):
        return repli(blocs, x, requetes, normes, eps_m, eps)
    E = x.shape[1]
    ns, nn = len(blocs), 0 if normes is None else nq
    entrees = ["x", "qs"] + [f"w{i}" for i in range(nn)] + [f"b{i}" for i in range(ns)]
    sorties = ["m_out", "rx"] + [f"n{i}" for i in range(nn)]
    noyau = _noyau(("melange", E, ns, nq, nn, float(eps_m), float(eps)), name=f"lumen_o3b_melange_{ns}_{nq}_{nn}",
                   input_names=entrees, output_names=sorties, header=lambda: _SOMME,
                   source=lambda: _source_melange(E, ns, nq, nn, eps_m, eps))
    nf = _fils(E)
    with mx.stream(F.appareil):
        r = noyau(inputs=[x.astype(f32), requetes.astype(f32)] + [w.astype(f32) for w in (normes or [])]
                  + [b.astype(f32) for b in blocs], grid=(nf, 1, 1), threadgroup=(nf, 1, 1),
                  output_shapes=[(1, nq, E), (1, E)] + [(1, E)] * nn, output_dtypes=[f32] * (2 + nn))
    return r[0], r[1], (list(r[2:]) if nn else None)


# ---------- contrôleurs de boucle (tours ≥ 2)

def _source_ctrl_bas(fmt: str, E: int, R: int, lignes: list[int], eps_m: float) -> str:
    L = list(lignes) + [lignes[0]] * (3 - len(lignes))
    return f"""
    const uint fil = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
    const uint tid = sgi * 32 + fil;
    constexpr uint E = {E}, K = 2 * E, R = {R}, NSG = 8, GPR = (R + NSG - 1) / NSG;
    const uint tg = threadgroup_position_in_grid.y;
    const uint j = tg / GPR, ligne = (tg % GPR) * NSG + sgi;
    device const float* e = j == 0 ? e0 : (j == 1 ? e1 : e2);
    device const float* mg = msg + (j == 0 ? {L[0]}u : (j == 1 ? {L[1]}u : {L[2]}u)) * E;
    threadgroup float xs[K];
    threadgroup float red[32];
    float se = 0.0f, sm = 0.0f;
    for (uint i = tid; i < E; i += NSG * 32) {{ const float a = e[i], b = mg[i]; se += a * a; sm += b * b; }}
    const float ie = metal::precise::rsqrt(somme_groupe(se, red, fil, sgi, NSG) / float(E) + {_f(eps_m)});
    const float im = metal::precise::rsqrt(somme_groupe(sm, red, fil, sgi, NSG) / float(E) + {_f(eps_m)});
    for (uint i = tid; i < E; i += NSG * 32) {{ xs[i] = e[i] * ie; xs[E + i] = mg[i] * im; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ligne >= R) return;
    constexpr uint NB = K / POIDS_B, RB = NB * OCTETS_B;
    device const uchar* W = (j == 0 ? d0 : (j == 1 ? d1 : d2)) + size_t(ligne) * RB;
    float acc = 0.0f;
    for (uint u = fil; u < NB * PARTS; u += 32) {{
        const uint b = u / PARTS, p = u % PARTS;
        Morceau mo;
        charger_x(xs, b, p, mo);
        acc += produit(W + b * OCTETS_B, p, mo);
    }}
    const float s = simd_sum(acc);
    if (fil == 0) porte[j * R + ligne] = s;
"""


def _source_ctrl_haut(E: int, R: int, NJ: int, lignes: list[int], npr: int) -> str:
    L = list(lignes) + [lignes[0]] * (3 - len(lignes))
    ecrit = " else ".join(f"if (j == {i}) o{i}[i] = v;" for i in range(NJ))
    return f"""
    constexpr uint E = {E}, R = {R}, NJ = {NJ}, NPR = {npr}, NB = R / POIDS_B, RB = NB * OCTETS_B;
    const uint gid = thread_position_in_grid.x;
    const uint lig = metal::min(gid / NPR, NJ * E - 1), u = gid % NPR;
    const uint j = lig / E, i = lig % E;
    device const uchar* Wf = (j == 0 ? f0 : (j == 1 ? f1 : f2)) + size_t(i) * RB;
    device const uchar* Wg = (j == 0 ? g0 : (j == 1 ? g1 : g2)) + size_t(i) * RB;
    const uint b = u / PARTS, p = u % PARTS;
    Morceau mo;
    charger_x(porte + j * R, b, p, mo);
    float af = produit(Wf + b * OCTETS_B, p, mo), ag = produit(Wg + b * OCTETS_B, p, mo);
    for (uint o = 1; o < NPR; o <<= 1) {{ af += simd_shuffle_xor(af, ushort(o)); ag += simd_shuffle_xor(ag, ushort(o)); }}
    if (u == 0 && gid / NPR < NJ * E) {{
        device const float* e = j == 0 ? e0 : (j == 1 ? e1 : e2);
        device const float* mg = msg + (j == 0 ? {L[0]}u : (j == 1 ? {L[1]}u : {L[2]}u)) * E;
        const float ev = e[i];
        const float v = (ev - metal::precise::tanh(af) * ev) + metal::precise::tanh(ag) * mg[i];
        {ecrit}
    }}
"""


def inkling2_controle(F, repli, m, lignes_m, messages, lignes_msg, controles, eps_m):
    """Contrat : [controle(ligne(m, a), ligne(messages, b), ctrl)] (architectures/inkling2.py, _controler)."""
    nj = len(controles)
    ok = (_ok(m, messages) and m.ndim == 3 and m.shape[0] == 1 and messages.ndim == 3 and messages.shape[0] == 1
          and 0 < nj <= 3 and len(lignes_m) == nj and len(lignes_msg) == nj)
    if ok:
        E = m.shape[2]
        bas = [_v2(c["down"]) for c in controles]
        hauts = [(_v2(c["forget"]), _v2(c["gain"])) for c in controles]
        R = controles[0]["down"].forme[0]
        fb = bas[0][0] if bas[0] else None
        fh = hauts[0][0][0] if hauts[0][0] else None
        ok = (fb is not None and fh is not None and all(b is not None and b[0] == fb for b in bas)
              and all(f is not None and g is not None and f[0] == fh and g[0] == fh for f, g in hauts)
              and all(c["down"].forme == (R, 2 * E) and c["forget"].forme == (E, R) and c["gain"].forme == (E, R)
                      for c in controles)
              and (2 * E) % _POIDS_BLOC[fb] == 0 and _POIDS_BLOC[fh] == 32 and R % 32 == 0)
    if not ok:
        return repli(m, lignes_m, messages, lignes_msg, controles, eps_m)
    from . import noyaux_gpu as G
    parts_h = int(G._PARTS_V2[fh].split("PARTS = ")[1].split(";")[0])
    npr = (R // 32) * parts_h
    if npr not in (1, 2, 4, 8, 16, 32):
        return repli(m, lignes_m, messages, lignes_msg, controles, eps_m)
    E = m.shape[2]
    nq = m.shape[1]
    # entrées : les lignes de m (vues sans copie : m est contigu, ligne a = décalage a·E)
    es = [m.reshape(nq, E)[a] for a in lignes_m]
    es3 = es + [es[0]] * (3 - nj)
    lignes = [int(b) for b in lignes_msg]
    kb = _noyau(("ctrl_bas", fb, E, R, tuple(lignes), float(eps_m)), name=f"lumen_o3b_ctrl_bas_{fb.lower()}",
                input_names=["e0", "e1", "e2", "msg", "d0", "d1", "d2"], output_names=["porte"],
                header=lambda: _SOMME + _parts(fb, partagees=True), source=lambda: _source_ctrl_bas(fb, E, R, lignes, eps_m))
    kh = _noyau(("ctrl_haut", fh, E, R, nj, tuple(lignes), npr), name=f"lumen_o3b_ctrl_haut_{fh.lower()}",
                input_names=["porte", "e0", "e1", "e2", "msg", "f0", "f1", "f2", "g0", "g1", "g2"],
                output_names=[f"o{i}" for i in range(nj)], header=lambda: _parts(fh),
                source=lambda: _source_ctrl_haut(E, R, nj, lignes, npr))
    ds = [b[1] for b in bas] + [bas[0][1]] * (3 - nj)
    fs = [h[0][1] for h in hauts] + [hauts[0][0][1]] * (3 - nj)
    gs = [h[1][1] for h in hauts] + [hauts[0][1][1]] * (3 - nj)
    msg = messages.astype(f32)
    with mx.stream(F.appareil):
        porte = kb(inputs=es3 + [msg] + ds, grid=(32 * 8, nj * (-(-R // 8)), 1), threadgroup=(32 * 8, 1, 1),
                   output_shapes=[(nj, R)], output_dtypes=[f32])[0]
        total = nj * E * npr
        sorties = kh(inputs=[porte] + es3 + [msg] + fs + gs, grid=(-(-total // 256) * 256, 1, 1),
                     threadgroup=(256, 1, 1), output_shapes=[(1, E)] * nj, output_dtypes=[f32] * nj)
    return list(sorties)


# ---------- projections d'une même couche, en un lancement (jusqu'à 8 matrices, 3 entrées)

def _source_projections(fmt: str, S: list[int], X: list[int], K: int, norme: bool, nsg: int, eps: float) -> tuple:
    nm = len(S)
    groupes = [-(-s // nsg) for s in S]
    debuts = [sum(groupes[:i]) for i in range(nm)]
    sorties = [sum(S[:i]) for i in range(nm)]
    tab = lambda v: "{" + ", ".join(f"{int(a)}u" for a in v) + "}"   # noqa: E731
    entete = (f"constant uint CS_[{nm}] = {tab(debuts)}; constant uint SS_[{nm}] = {tab(S)};\n"
              f"constant uint OS_[{nm}] = {tab(sorties)}; constant uint XS_[{nm}] = {tab(X)};\n")
    choix_w = " ".join(f"if (m == {i}) W = w{i};" for i in range(1, nm))
    prologue = ""
    src_x = "xm"
    if norme:
        src_x = "xs"
        prologue = f"""
    threadgroup float xs[K];
    threadgroup float red[32];
    const uint tid = sgi * 32 + fil;
    float ss = 0.0f;
    for (uint i = tid; i < K; i += NSG * 32) {{ const float a = xm[i]; ss += a * a; }}
    const float inv = metal::precise::rsqrt(somme_groupe(ss, red, fil, sgi, NSG) / float(K) + {_f(eps)});
    device const float* wn = xi == 0 ? n0 : (xi == 1 ? n1 : n2);
    for (uint i = tid; i < K; i += NSG * 32) xs[i] = wn[i] * (xm[i] * inv);
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
    source = f"""
    constexpr uint K = {K}, NSG = {nsg}, NM = {nm};
    const uint fil = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
    const uint tg = threadgroup_position_in_grid.y;
    uint m = 0;
    for (uint i = 1; i < NM; i++) if (tg >= CS_[i]) m = i;
    const uint ligne = (tg - CS_[m]) * NSG + sgi;
    const uint xi = XS_[m];
    device const float* xm = xi == 0 ? x0 : (xi == 1 ? x1 : x2);{prologue}
    if (ligne >= SS_[m]) return;
    constexpr uint NB = K / POIDS_B, RB = NB * OCTETS_B;
    device const uchar* W = w0;
    {choix_w}
    W += size_t(ligne) * RB;
    float acc = 0.0f;
    for (uint u = fil; u < NB * PARTS; u += 32) {{
        const uint b = u / PARTS, p = u % PARTS;
        Morceau mo;
        charger_x({src_x}, b, p, mo);
        acc += produit(W + b * OCTETS_B, p, mo);
    }}
    const float s = simd_sum(acc);
    if (fil == 0) y[OS_[m] + ligne] = s;
"""
    return entete, source, sum(groupes)


def inkling2_projections(F, repli, entrees, normes, poids, sources, eps):
    entrees, poids, sources = list(entrees), list(poids), list(sources)
    preps = [_v2(w) for w in poids]
    ok = (_ok(*entrees) and 0 < len(entrees) <= 3 and 0 < len(poids) <= 8 and len(sources) == len(poids)
          and all(p is not None for p in preps) and all(e.ndim == 2 and e.shape[0] == 1 for e in entrees))
    if ok:
        K = entrees[0].shape[1]
        fmt = preps[0][0]
        ok = (all(p[0] == fmt for p in preps) and all(len(w.forme) == 2 and w.forme[1] == K for w in poids)
              and all(e.shape[1] == K for e in entrees) and K % _POIDS_BLOC[fmt] == 0
              and (normes is None or (len(normes) == len(entrees) and _ok(*normes) and K <= 8000)))
    if not ok:
        return repli(entrees, normes, poids, sources, eps)
    S = [w.forme[0] for w in poids]
    norme = normes is not None
    nsg = 8 if norme else 4
    cle = ("projections", fmt, tuple(S), tuple(sources), K, norme, float(eps))
    k = _NOYAUX.get(cle)
    if k is None:
        entete, source, _ = _source_projections(fmt, S, sources, K, norme, nsg, eps)
        k = _noyau(cle, name=f"lumen_o3b_projections_{fmt.lower()}",
                   input_names=["x0", "x1", "x2", "n0", "n1", "n2"] + [f"w{i}" for i in range(len(poids))],
                   output_names=["y"], header=lambda: _SOMME + _parts(fmt, partagees=norme) + entete, source=source)
    groupes = sum(-(-s // nsg) for s in S)
    xs = [e.astype(f32) for e in entrees] + [entrees[0].astype(f32)] * (3 - len(entrees))
    ns = ([w.astype(f32) for w in normes] + [normes[0].astype(f32)] * (3 - len(normes))) if norme else xs[:1] * 3
    with mx.stream(F.appareil):
        y = k(inputs=xs + ns + [p[1] for p in preps], grid=(32 * nsg, groupes, 1), threadgroup=(32 * nsg, 1, 1),
              output_shapes=[(1, sum(S))], output_dtypes=[f32])[0]
    sorties, debut = [], 0
    for s in S:
        sorties.append(y[:, debut : debut + s])
        debut += s
    return sorties


# ---------- q, k, v et table de biais d'une couche, après les projections

def _source_qkv_inkling(H, Hkv, D, R, N, KC, prises, tau, qk_clip, rel_clip, eps, sc) -> str:
    C = Hkv * D
    return f"""
    constexpr uint H = {H}, HKV = {Hkv}, D = {D}, R = {R}, N = {N}, KC = {KC}, C = {C};
    const uint d = thread_position_in_threadgroup.x, u = threadgroup_position_in_grid.y;
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float red[32];
    threadgroup float rs[R];
    const float ta = {"tau[0]" if tau else "1.0f"};
    if (u < H) {{
        const float x = yq[u * D + d] * qclip[u * D + d];
        const float n = metal::sqrt(somme_groupe(x * x, red, fil, sg, D / 32));
        float v = x / metal::max(n, {_f(qk_clip)}) * {_f(qk_clip)};
        {"v = v * ta;" if tau else ""}
        q_out[u * D + d] = v;
    }} else if (u < H + 2 * HKV) {{
        const bool est_k = u < H + HKV;
        const uint hh = est_k ? u - H : u - H - HKV;
        const uint c = hh * D + d;
        device const float* y = est_k ? yk : yv;
        device const float* w = est_k ? wk : wv;
        device const float* s = est_k ? sk : sv;
        const float yc = y[c];
        float z = w[c * KC] * s[c];
        for (uint j = 1; j < KC; j++) z = z + w[c * KC + j] * (j < KC - 1 ? s[j * C + c] : yc);
        {"device const float* pr = est_k ? pk : pv;" if prises else ""}
        {"for (uint lag = 0; lag < KC; lag++) { const uint ix = KC - 1 - lag; z = z + (ix < KC - 1 ? s[ix * C + c] : yc) * pr[hh * KC + lag]; }" if prises else ""}
        const float kv = (yc + z) * {_f(sc)};
        device float* ns = est_k ? sk_out : sv_out;
        for (uint j = 0; j + 2 < KC; j++) ns[j * C + c] = s[(j + 1) * C + c];
        ns[(KC - 2) * C + c] = yc;
        const float t2 = somme_groupe(kv * kv, red, fil, sg, D / 32);
        if (est_k) k_out[c] = OUT(kv / metal::max(metal::sqrt(t2), {_f(qk_clip)}) * {_f(qk_clip)});
        else v_out[c] = OUT(kv * metal::precise::rsqrt(t2 / float(D) + {_f(eps)}));
    }} else {{
        const uint h = u - H - 2 * HKV;
        const float x = d < R ? yr[h * R + d] * rclip[h * R + d] : 0.0f;
        const float n = metal::sqrt(somme_groupe(x * x, red, fil, sg, D / 32));
        if (d < R) {{ float v = x / metal::max(n, {_f(rel_clip)}) * {_f(rel_clip)}; {"v = v * ta;" if tau else ""} rs[d] = v; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float pu = ysink[h];
        for (uint i = d; i < N; i += D) {{
            float a = 0.0f;
            for (uint r = 0; r < R; r++) a += rs[r] * trel[i * R + r];
            table[h * N + i] = a - pu;
        }}
    }}
"""


def inkling2_qkv(F, repli, yq, yk, yv, yr, ysink, pk, pv, qclip, rclip, wk, wv, etat_k, etat_v, tau, table_rel, *,
                 H, Hkv, D, R, Kc, qk_clip, rel_clip, eps, type_cache):
    prises = pk is not None
    ok = (_ok(yq, yk, yv, yr, ysink, qclip, rclip, wk, wv, etat_k, etat_v, table_rel)
          and (not prises or _ok(pk, pv)) and (tau is None or _ok(tau)) and yq.shape[0] == 1
          and D % 32 == 0 and D <= 1024 and R <= D and Kc >= 2 and table_rel.ndim == 2 and table_rel.shape[1] == R)
    if not ok:
        return repli(yq, yk, yv, yr, ysink, pk, pv, qclip, rclip, wk, wv, etat_k, etat_v, tau, table_rel, H=H, Hkv=Hkv,
                     D=D, R=R, Kc=Kc, qk_clip=qk_clip, rel_clip=rel_clip, eps=eps, type_cache=type_cache)
    out = f16 if type_cache == "f16" else f32
    N = table_rel.shape[0]
    C = Hkv * D
    sc = 1.0 / np.sqrt(Kc * (2 if prises else 1) + 1)
    cle = ("qkv_ink", H, Hkv, D, R, N, Kc, prises, tau is not None, float(qk_clip), float(rel_clip), float(eps))
    k = _noyau(cle, name="lumen_o3b_qkv_inkling",
               input_names=["yq", "yk", "yv", "yr", "ysink", "pk", "pv", "qclip", "rclip", "wk", "wv", "sk", "sv",
                            "tau", "trel"],
               output_names=["q_out", "k_out", "v_out", "table", "sk_out", "sv_out"], header=lambda: _SOMME,
               source=lambda: _source_qkv_inkling(H, Hkv, D, R, N, Kc, prises, tau is not None, qk_clip, rel_clip, eps, sc))
    c32 = lambda a: a.astype(f32)   # noqa: E731
    with mx.stream(F.appareil):
        r = k(inputs=[c32(yq), c32(yk), c32(yv), c32(yr), c32(ysink), c32(pk if prises else yq),
                      c32(pv if prises else yq), c32(qclip), c32(rclip), c32(wk), c32(wv), c32(etat_k), c32(etat_v),
                      c32(tau if tau is not None else yq), c32(table_rel)],
              template=[("OUT", out)], grid=(D, 2 * H + 2 * Hkv, 1), threadgroup=(D, 1, 1),
              output_shapes=[(1, H, D), (1, C), (1, C), (1, H, N), (Kc - 1, C), (Kc - 1, C)],
              output_dtypes=[f32, out, out, f32, f32, f32])
    return tuple(r)


# ---------- attention d'une requête à biais indexé (contrat de architectures/inkling2_ops.attention_biais_indexe)

_SOURCE_ABI_P1 = """
    const uint fil = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint blk = threadgroup_position_in_grid.y, hk = threadgroup_position_in_grid.z;
    const int n = nv[0];
    const int pq = PQ_DONNEE ? posq[0] : n - 1;
    constexpr uint G = H / HKV, DPF = D / 32, DQ = D / 8;
    const uint h0 = hk * G;
    const uint tx = fil / 8, ty = fil % 8;
    float qr[G][DQ];
    for (uint g = 0; g < G; g++) for (uint i = 0; i < DQ; i++) qr[g][i] = q[(h0 + g) * D + ty * DQ + i];
    float m[G], l[G], o[G][DPF];
    for (uint g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.0f; for (uint i = 0; i < DPF; i++) o[g][i] = 0.0f; }
    const int debut = int(blk * BK);
    for (int c = debut + int(sg) * 32; c < metal::min(n, debut + int(BK)); c += int(NSG) * 32) {
        const int j = c + int(fil);
        bool vis = j < n;
        if (vis) {
            const int pk = POSK ? posk[j] : j;
            if (CAUSALE) vis = pk <= pq;
            if (W > 0) vis = vis && pq - pk < W;
        }
        if (!simd_any(vis)) continue;
        float s[G];
        for (uint g = 0; g < G; g++) s[g] = 0.0f;
        for (uint cc = 0; cc < 8; cc++) {
            const int jj = c + int(4 * cc + tx);
            float part[G];
            for (uint g = 0; g < G; g++) part[g] = 0.0f;
            if (jj < n) {
                device const half* kr = k + (size_t(jj) * HKV + hk) * D + ty * DQ;
                for (uint i = 0; i < DQ; i += 4) {
                    const float4 kv = float4(*(device const half4*)(kr + i));
                    for (uint g = 0; g < G; g++) part[g] += metal::dot(kv, float4(qr[g][i], qr[g][i + 1], qr[g][i + 2], qr[g][i + 3]));
                }
            }
            for (uint g = 0; g < G; g++) {
                float t = part[g];
                t += simd_shuffle_xor(t, ushort(1));
                t += simd_shuffle_xor(t, ushort(2));
                t += simd_shuffle_xor(t, ushort(4));
                const float u = simd_shuffle(t, ushort(8 * (fil % 4)));
                if (fil / 4 == cc) s[g] = u;
            }
        }
        const int ix = vis ? indices[j] : 0;
        for (uint g = 0; g < G; g++) {
            const float sc = vis ? s[g] * ECH + table[(h0 + g) * NT + ix] : -INFINITY;
            const float mc = simd_max(sc);
            const float mn = metal::max(m[g], mc);
            if (mn == -INFINITY) { s[g] = 0.0f; continue; }
            const float a = metal::exp(m[g] - mn);
            const float p = vis ? metal::exp(sc - mn) : 0.0f;
            l[g] = l[g] * a + simd_sum(p);
            m[g] = mn;
            for (uint i = 0; i < DPF; i++) o[g][i] *= a;
            s[g] = p;
        }
        const int nc = metal::min(32, n - c);
        for (int t = 0; t < nc; t++) {
            device const half* vr = v + (size_t(c + t) * HKV + hk) * D + fil * DPF;
            float vv[DPF];
            for (uint i = 0; i < DPF; i++) vv[i] = float(vr[i]);
            for (uint g = 0; g < G; g++) {
                const float p = simd_shuffle(s[g], ushort(t));
                for (uint i = 0; i < DPF; i++) o[g][i] = metal::fma(p, vv[i], o[g][i]);
            }
        }
    }
    threadgroup float tm[NSG][G], tl[NSG][G];
    threadgroup float to[NSG][G][D];
    for (uint g = 0; g < G; g++) {
        if (fil == 0) { tm[sg][g] = m[g]; tl[sg][g] = l[g]; }
        for (uint i = 0; i < DPF; i++) to[sg][g][fil * DPF + i] = o[g][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint nb = threadgroups_per_grid.y;
        for (uint g = 0; g < G; g++) {
            float M = -INFINITY;
            for (uint i = 0; i < NSG; i++) M = metal::max(M, tm[i][g]);
            float L = 0.0f, od[DPF];
            for (uint i = 0; i < DPF; i++) od[i] = 0.0f;
            for (uint i = 0; i < NSG; i++) {
                const float a = M == -INFINITY ? 0.0f : metal::exp(tm[i][g] - M);
                L += tl[i][g] * a;
                for (uint e = 0; e < DPF; e++) od[e] += to[i][g][fil * DPF + e] * a;
            }
            device float* dst = parts + ((h0 + g) * nb + blk) * (D + 2);
            for (uint i = 0; i < DPF; i++) dst[fil * DPF + i] = od[i];
            if (fil == 0) { dst[D] = M; dst[D + 1] = L; }
        }
    }
"""

_SOURCE_ABI_P2 = """
    const uint d = thread_position_in_grid.x, h = thread_position_in_grid.y;
    const uint nb = uint((nv[0] + BK - 1) / BK);
    float M = -INFINITY;
    for (uint b = 0; b < nb; b++) M = metal::max(M, parts[(h * nb + b) * (D + 2) + D]);
    if (PUITS) M = metal::max(M, puits[h]);
    float L = 0.0f, acc = 0.0f;
    if (M != -INFINITY) {
        for (uint b = 0; b < nb; b++) {
            device const float* p = parts + (h * nb + b) * (D + 2);
            const float a = p[D] == -INFINITY ? 0.0f : metal::exp(p[D] - M);
            L += p[D + 1] * a;
            acc += p[d] * a;
        }
        if (PUITS) L += metal::exp(puits[h] - M);
    }
    y[h * D + d] = L > 0.0f ? acc / L : 0.0f;
"""


def attention_biais_indexe(F, repli, q, k, v, table, indices, *, echelle, causale=True, fenetre=None, puits=None,
                           pos_q=None, pos_k=None):
    def _repli():
        return repli(F, q, k, v, table, indices, echelle=echelle, causale=causale, fenetre=fenetre, puits=puits,
                     pos_q=pos_q, pos_k=pos_k)
    if (PROMPT_MASQUE and _ok(q, k, v, table, indices) and q.ndim == 3 and q.shape[0] > 1 and k.ndim == 3
            and k.dtype == f16 and v.dtype == f16 and tuple(k.shape) == tuple(v.shape) and k.shape[2] == q.shape[2]
            and table.ndim == 3 and table.shape[:2] == q.shape[:2] and tuple(indices.shape) == (q.shape[0], k.shape[0])
            and (puits is None or (_ok(puits) and puits.size == q.shape[1])) and (pos_q is None or _ok(pos_q))
            and (pos_k is None or (_ok(pos_k) and pos_k.size == k.shape[0])) and (fenetre is None or causale)
            and q.shape[1] * q.shape[0] * k.shape[0] <= MASQUE_MAX and q.shape[1] % k.shape[1] == 0):
        return _attention_biais_prompt(F, q, k, v, table, indices, echelle, causale, fenetre, puits, pos_q, pos_k)
    if not (_ok(q, k, v, table, indices) and q.ndim == 3 and k.ndim == 3 and v.ndim == 3 and q.shape[0] == 1
            and k.dtype == f16 and v.dtype == f16 and tuple(v.shape) == tuple(k.shape) and k.shape[2] == q.shape[2]
            and table.ndim == 3 and table.shape[:2] == q.shape[:2] and tuple(indices.shape) == (1, k.shape[0])
            and (puits is None or (_ok(puits) and puits.size == q.shape[1])) and (pos_q is None or _ok(pos_q))
            and (pos_k is None or (_ok(pos_k) and pos_k.size == k.shape[0])) and (fenetre is None or causale)):
        return _repli()
    _, H, D = q.shape
    n, Hkv, _ = k.shape
    G = H // Hkv if Hkv and H % Hkv == 0 else 0
    if not (G and D % 32 == 0 and D <= 256 and G * D // 8 <= 128 and n > 0):
        return _repli()
    NT = table.shape[2]
    nsg, bk = (4, 128) if n > 1024 else (2, 64)
    nb = -(-n // bk)
    p1 = _noyau(("abi_p1", float(echelle)), name="lumen_o3b_attention_biais_p1",
                input_names=["q", "k", "v", "table", "indices", "nv", "posq", "posk"], output_names=["parts"],
                source=lambda: _SOURCE_ABI_P1.replace("ECH", _f(echelle)))
    p2 = _noyau(("abi_p2",), name="lumen_o3b_attention_biais_p2", input_names=["parts", "nv", "puits"],
                output_names=["y"], source=lambda: _SOURCE_ABI_P2)
    with mx.stream(F.appareil):
        nv = mx.array([n], dtype=mx.int32)
        pq = nv if pos_q is None else pos_q.reshape(-1).astype(mx.int32)
        pk = nv if pos_k is None else pos_k.reshape(-1).astype(mx.int32)
        parts = p1(inputs=[q.astype(f32), k, v, table.astype(f32), indices.reshape(-1).astype(mx.int32), nv, pq, pk],
                   template=[("H", H), ("HKV", Hkv), ("D", D), ("NT", NT), ("NSG", nsg), ("BK", bk),
                             ("W", int(fenetre or 0)), ("CAUSALE", int(bool(causale))), ("POSK", int(pos_k is not None)),
                             ("PQ_DONNEE", int(pos_q is not None))],
                   grid=(32 * nsg, nb, Hkv), threadgroup=(32 * nsg, 1, 1), output_shapes=[(H * nb * (D + 2),)],
                   output_dtypes=[f32])[0]
        return p2(inputs=[parts, nv, _scalaire(0.0) if puits is None else puits.reshape(-1).astype(f32)],
                  template=[("D", D), ("BK", bk), ("PUITS", int(puits is not None))], grid=(D, H, 1),
                  threadgroup=(D, 1, 1), output_shapes=[(1, H, D)], output_dtypes=[f32])[0]


# Lecture d'un prompt (plus d'une requête) : le repli fabriquait le masque (Hq, Tq, Tk) en float32 par une permutation,
# une répétition des indices et un gather, puis F.attention le remettait à -inf hors de la visibilité, cherchait les
# lignes vides et le convertissait en float16 : ≈ 10 passes sur 4·Hq·Tq·Tk octets (Inkling 2, morceau de 512 jetons à
# 2 300 clés : 113 Mo chacune, par couche). Ici, un noyau écrit directement le masque float16 final (visibilité
# comprise), un autre les lignes sans clé visible, puis le même sdpa de MLX : mêmes valeurs float16 du masque, donc le
# même résultat que le repli, pour ≈ 6 fois moins d'octets.
PROMPT_MASQUE = True
MASQUE_MAX = 1 << 26                # valeurs du masque au plus (128 Mo en float16)

_SOURCE_MASQUE_BIAIS = """
    const uint j = thread_position_in_grid.x, i = thread_position_in_grid.y;
    if (j >= TK) return;
    const int pq = PQ_DONNEE ? posq[i] : int(TK - TQ + i);
    const int pk = POSK ? posk[j] : int(j);
    bool vis = true;
    if (CAUSALE) vis = pk <= pq;
    if (W > 0) vis = vis && pq - pk < W;
    const int ix = indices[size_t(i) * TK + j];
    for (uint h = 0; h < H; h++)
        masque[(size_t(h) * TQ + i) * TK + j] = vis ? half(table[(size_t(i) * H + h) * NT + ix]) : half(-INFINITY);
"""

_SOURCE_VIDES = """
    const uint fil = thread_index_in_simdgroup, i = threadgroup_position_in_grid.y;
    const int pq = PQ_DONNEE ? posq[i] : int(TK - TQ + i);
    bool vu = false;
    for (uint j = fil; j < TK; j += 32) {
        const int pk = POSK ? posk[j] : int(j);
        bool vis = true;
        if (CAUSALE) vis = pk <= pq;
        if (W > 0) vis = vis && pq - pk < W;
        vu = vu || vis;
    }
    vu = simd_any(vu);
    if (fil == 0) vide[i] = vu ? 0.0f : 1.0f;
"""


def _attention_biais_prompt(F, q, k, v, table, indices, echelle, causale, fenetre, puits, pos_q, pos_k):
    Tq, H, D = q.shape
    Tk = k.shape[0]
    NT = table.shape[2]
    gab = [("TQ", Tq), ("TK", Tk), ("H", H), ("NT", NT), ("W", int(fenetre or 0)), ("CAUSALE", int(bool(causale))),
           ("POSK", int(pos_k is not None)), ("PQ_DONNEE", int(pos_q is not None))]
    km = _noyau(("masque_biais",), name="lumen_o3b_masque_biais",
                input_names=["table", "indices", "posq", "posk"], output_names=["masque"],
                source=lambda: _SOURCE_MASQUE_BIAIS)
    kv = _noyau(("vides",), name="lumen_o3b_lignes_vides", input_names=["posq", "posk"], output_names=["vide"],
                source=lambda: _SOURCE_VIDES)
    with mx.stream(F.appareil):
        factice = _entier0()
        pq = factice if pos_q is None else pos_q.reshape(-1).astype(mx.int32)
        pk = factice if pos_k is None else pos_k.reshape(-1).astype(mx.int32)
        tx = min(256, -(-Tk // 32) * 32)
        masque = km(inputs=[table.astype(f32), indices.astype(mx.int32), pq, pk], template=gab,
                    grid=(-(-Tk // tx) * tx, Tq, 1), threadgroup=(tx, 1, 1), output_shapes=[(1, H, Tq, Tk)],
                    output_dtypes=[f16])[0]
        vide = kv(inputs=[pq, pk], template=gab, grid=(32, Tq, 1), threadgroup=(32, 1, 1), output_shapes=[(Tq,)],
                  output_dtypes=[f32])[0]
        opts = {} if puits is None else {"sinks": puits.reshape(-1).astype(f16)}
        o = mx.fast.scaled_dot_product_attention(
            mx.transpose(q.astype(f16), (1, 0, 2))[None], mx.transpose(k, (1, 0, 2))[None],
            mx.transpose(v, (1, 0, 2))[None], scale=float(echelle), mask=masque, **opts)
        o = mx.transpose(o[0], (1, 0, 2)).astype(f32)
        return mx.where((vide > 0)[:, None, None], 0.0, o)


# ---------- sortie de l'attention : porte σ, projection, convolution courte et résidu

def _source_sortie(E: int, K: int, KC: int, residu: bool, sc: float) -> str:
    sig = _sigmoide_metal("gv")
    return f"""
    constexpr uint E = {E}, K = {K}, KC = {KC}, NSG = 8;
    const uint fil = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup, tid = sgi * 32 + fil;
    const uint ligne = threadgroup_position_in_grid.y * NSG + sgi;
    threadgroup float xs[K];
    for (uint i = tid; i < K; i += NSG * 32) {{ const float gv = g[i]; xs[i] = o[i] * {sig}; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ligne >= E) return;
    constexpr uint NB = K / POIDS_B, RB = NB * OCTETS_B;
    device const uchar* W = w + size_t(ligne) * RB;
    float acc = 0.0f;
    for (uint u = fil; u < NB * PARTS; u += 32) {{
        const uint b = u / PARTS, p = u % PARTS;
        Morceau mo;
        charger_x(xs, b, p, mo);
        acc += produit(W + b * OCTETS_B, p, mo);
    }}
    const float y = simd_sum(acc);
    if (fil == 0) {{
        float z = cw[ligne * KC] * s[ligne];
        for (uint j = 1; j < KC; j++) z = z + cw[ligne * KC + j] * (j < KC - 1 ? s[j * E + ligne] : y);
        float a = (y + z) * {_f(sc)};
        {"a = res[ligne] + a;" if residu else ""}
        a_out[ligne] = a;
        for (uint j = 0; j + 2 < KC; j++) ns[j * E + ligne] = s[(j + 1) * E + ligne];
        ns[(KC - 2) * E + ligne] = y;
    }}
"""


def inkling2_sortie(F, repli, o, porte, w, conv_w, etat, residu, Kc):
    """Contrat : a = conv(lin(o ⊙ σ(porte), w), conv_w, état) (+ residu) → (a (1, E), nouvel état (Kc − 1, E))."""
    p = _v2(w)
    ok = (p is not None and _ok(o, porte, conv_w, etat) and (residu is None or _ok(residu)) and Kc >= 2
          and o.size == porte.size and len(w.forme) == 2 and w.forme[1] == o.size and o.size <= 8000
          and o.size % _POIDS_BLOC[p[0]] == 0 and (o.ndim == 2 and o.shape[0] == 1 or o.ndim == 3 and o.shape[0] == 1))
    if not ok:
        return repli(o, porte, w, conv_w, etat, residu, Kc)
    E, K = w.forme
    fmt = p[0]
    sc = 1.0 / np.sqrt(Kc + 1)
    k = _noyau(("sortie", fmt, E, K, Kc, residu is not None), name=f"lumen_o3b_sortie_conv_{fmt.lower()}",
               input_names=["o", "g", "w", "cw", "s", "res"], output_names=["a_out", "ns"],
               header=lambda: _parts(fmt, partagees=True), source=lambda: _source_sortie(E, K, Kc, residu is not None, sc))
    with mx.stream(F.appareil):
        a, ns = k(inputs=[o.astype(f32), porte.astype(f32), p[1], conv_w.astype(f32), etat.astype(f32),
                          (residu if residu is not None else conv_w).astype(f32)],
                  grid=(32 * 8, -(-E // 8), 1), threadgroup=(32 * 8, 1, 1),
                  output_shapes=[(1, E), (Kc - 1, E)], output_dtypes=[f32, f32])
    return a, ns


# ---------- experts (situ) puis convolution courte de leur sortie et résidu

def _source_moe_bas_conv(D: int, F_: int, NK: int, KC: int, sc: float) -> str:
    return f"""
    constexpr uint D = {D}, F = {F_}, NK = {NK}, KC = {KC}, NSG = 4;
    const uint fil = thread_index_in_simdgroup;
    const uint l = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
    if (l >= D) return;
    constexpr uint NB = F / POIDS_B, RB = NB * OCTETS_B, U = NB * PARTS;
    float acc = 0.0f;
    for (uint u = fil; u < NK * U; u += 32) {{
        const uint e = u / U, v = u % U, b = v / PARTS, p = v % PARTS;
        Morceau mo;
        charger_x(h + e * F, b, p, mo);
        const float we = poids[e];
        acc += we * produit(wd + (size_t(ids[e]) * D + l) * RB + b * OCTETS_B, p, mo);
    }}
    const float y = simd_sum(acc);
    if (fil == 0) {{
        float z = cw[l * KC] * s[l];
        for (uint j = 1; j < KC; j++) z = z + cw[l * KC + j] * (j < KC - 1 ? s[j * D + l] : y);
        x_out[l] = res[l] + (y + z) * {_f(sc)};
        for (uint j = 0; j + 2 < KC; j++) ns[j * D + l] = s[(j + 1) * D + l];
        ns[(KC - 2) * D + l] = y;
    }}
"""


def inkling2_experts_conv(F, repli, f, porte_haut, bas, ids, poids, beta, beta_l, conv_w, etat, residu, Kc):
    """Contrat : x = residu + conv(moe_situ(f, …), conv_w, état) → (x (1, E), nouvel état (Kc − 1, E))."""
    from . import noyaux_gpu as G
    ph, b = _v2(porte_haut), _v2(bas)
    ok = (ph is not None and b is not None and _ok(f, ids, poids, conv_w, etat, residu) and f.ndim == 2
          and f.shape[0] == 1 and len(porte_haut.forme) == 3 and Kc >= 2)
    if ok:
        N, F2, D = porte_haut.forme
        Fe = F2 // 2
        ok = (D == f.shape[1] and not F2 % 2 and bas.forme == (N, D, Fe)
              and G.moe1_possible((ph[0], ph[0], b[0]), D, Fe))
    if not ok:
        return repli(f, porte_haut, bas, ids, poids, beta, beta_l, conv_w, etat, residu, Kc)
    k = ids.shape[1]
    g, d = ph[0], b[0]
    gu = _noyau(("moe1_gu", g), name=f"lumen_o3b_moe1_gu_{g.lower()}", input_names=["x", "wg", "wu", "ids"],
                output_names=["h"], header=lambda: G._ENTETE_V2 + G._PARTS_V2[g] + G._ACTIVATIONS, source=G._SOURCE_MOE1_GU)
    sc = 1.0 / np.sqrt(Kc + 1)
    kb = _noyau(("moe_bas_conv", d, D, Fe, k, Kc), name=f"lumen_o3b_moe_bas_conv_{d.lower()}",
                input_names=["h", "wd", "ids", "poids", "cw", "s", "res"], output_names=["x_out", "ns"],
                header=lambda: _parts(d), source=lambda: _source_moe_bas_conv(D, Fe, k, Kc, sc))
    plats = ids.reshape(-1).astype(mx.int32)
    gpr = Fe
    with mx.stream(F.appareil):
        h = gu(inputs=[f.astype(f32), ph[1], ph[1], plats],
               template=[("D", D), ("F", Fe), ("RL", 1), ("NSG", G.NSG_V2), ("NK", k), ("GPR", gpr), ("LG", 2 * Fe),
                         ("DU", Fe), ("ACT", G._CODES_ACT["situ"])] + G._gabarit_situ((float(beta), float(beta_l))),
               grid=(32, -(-(gpr * k) // G.NSG_V2) * G.NSG_V2, 1), threadgroup=(32, G.NSG_V2, 1),
               output_shapes=[(k, Fe)], output_dtypes=[f32])[0]
        x, ns = kb(inputs=[h, b[1], plats, poids.reshape(-1).astype(f32), conv_w.astype(f32), etat.astype(f32),
                           residu.astype(f32)],
                   grid=(32, -(-D // 4) * 4, 1), threadgroup=(32, 4, 1), output_shapes=[(1, D), (Kc - 1, D)],
                   output_dtypes=[f32, f32])
    return x, ns


# ---------------------------------------------------------------------------------------------------------------

_EXTENSIONS = {
    "gemma4_qkv": gemma4_qkv,
    "gemma4_apres_attention": gemma4_apres_attention,
    "gemma4_fin": gemma4_fin,
    "gemma4_ffn": gemma4_ffn,
    "routeur_topk": routeur_topk,
    "attention_biais_indexe": attention_biais_indexe,
    "inkling2_melange": inkling2_melange,
    "inkling2_controle": inkling2_controle,
    "inkling2_projections": inkling2_projections,
    "inkling2_qkv": inkling2_qkv,
    "inkling2_sortie": inkling2_sortie,
    "inkling2_experts_conv": inkling2_experts_conv,
}


ETEINTS: set = set()                # noms coupés (essais A/B) : le repli est alors pris


def extension(F, nom: str, repli):
    """Le noyau fusionné `nom` pour l'instance F (sur la puce), ou None si ce nom n'est pas d'ici (ou coupé)."""
    fn = _EXTENSIONS.get(nom)
    return None if fn is None or nom in ETEINTS else functools.partial(fn, F, repli)


__all__ = ["LIGNES_MAX", "cos_sin", "extension"]
