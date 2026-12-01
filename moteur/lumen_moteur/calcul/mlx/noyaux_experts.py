# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-mlx : extensions (F.noyau) pour les experts lus sur le SSD (lot G1, experts_ssd.py et architectures/qwen35moe.py).
Chacune a un repli générique dans l'architecture ; elles ne servent que sur la puce.

  moe_places(x, poids, places_u, locaux, w)
      Experts d'une lecture de prompt (T > 8) rangés dans l'arène : y[t] = Σ_r w[t, r] · expert(places_u[locaux[t, r]])
      (x_t). Jusqu'à PAIRES_NATIF paires (jeton, choix) : les noyaux de génération (moe_natif) lisent les blocs GGUF des
      places, activations en float32 (chaque paire relit son expert : moins cher que tout déquantifier). Le repli (F.moe sur les places) déquantifierait en float16 TOUTES les places de la classe (des milliers
      d'experts : plusieurs dizaines de Gio) ; ici seules les places utilisées le sont, par groupes de GROUPE experts
      (noyau deq_places : un fil par morceau de 16 poids, les chargeurs de noyaux.py, donc les valeurs de ggml).
      Paires (jeton, choix) triées une fois par expert (sur le processeur : les choix y sont déjà), produits float16
      de MLX (gather_mm, paires triées), porte, haut et SiLU en un noyau (noyaux_gpu.porte_haut16), somme pondérée
      dans l'ordre d'origine en un noyau (noyaux_gpu.combiner_experts) : la même précision que projections.moe_prompt.
  lin_exact(x, w)
      Projection en float32 exact (routeur F32) : au plus 16 jetons, gemv_f32 (lectures float4 contiguës) ; au-delà,
      le produit float32 sans TF32 (projections.produit32), les octets F32 du poids vus sans copie dans les deux cas.
      F.lin y aurait passé activations et poids en float16 au-delà de 16 jetons.
  regler_memoire(octets, pool)
      Mémoire câblée (mx.set_wired_limit, au plus max_recommended_working_set_size) pour le modèle et son arène
      d'experts : sans elle, macOS peut sortir des pages de l'arène de la RAM et la puce les remet en place à chaque
      envoi (Flash-Next : 130 → 84 ms par jeton). Pool de tampons de MLX borné à `pool` octets.
  vider_memoire()
      mx.clear_cache() (après un changement de taille de l'arène).
"""
from __future__ import annotations

import numpy as np

import mlx.core as mx

from ... import noyaux
from . import noyaux_gpu
from . import projections as P

NOMS = ("moe_places", "lin_exact", "regler_memoire", "vider_memoire")
GROUPE = 32                 # experts déquantifiés ensemble (Qwen3.5-397B : 32 × 25 Mio en float16 ≈ 0,8 Gio)
PAIRES_NATIF = 1024         # jusqu'à ce nombre de paires (jeton, choix) : les noyaux de génération (moe_natif) sur les
                            # blocs GGUF des places, activations en float32, sans rien déquantifier
NT_EXACT_GEMV = 16          # lin_exact : jusque-là, F.lin (GEMV float32)
f32, f16 = mx.float32, mx.float16

_SOURCE_DEQ_PLACES = """
    const uint c = thread_position_in_grid.x;
    const uint ligne = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;
    if (c >= K / 16) return;
    device const uchar* W = w + (size_t(places[e]) * LIGNES + ligne) * (K / POIDS_W * OCTETS_W);
    float q[16], a, b;
    charge_W(W, c, q, a, b);
    device OUT* o = sortie + (size_t(e) * LIGNES + ligne) * K + 16 * c;
    for (int i = 0; i < 16; i++) o[i] = OUT(a * q[i] + b);
"""
_DEQ_PLACES: dict = {}


def deq_places(nom_type: str, w: mx.array, places: mx.array, lignes: int, colonnes: int, dtype=f16) -> mx.array:
    """w (P·lignes, octets par ligne) uint8 au format `nom_type` (experts empilés), places (n,) int32 → les n
    experts (n, lignes, colonnes) dans `dtype` (valeurs float32 de ggml arrondies une fois)."""
    if nom_type not in _DEQ_PLACES:
        _DEQ_PLACES[nom_type] = mx.fast.metal_kernel(
            name=f"lumen_deq_places_{nom_type.lower()}", input_names=["w", "places"], output_names=["sortie"],
            header=noyaux._entete((nom_type, "_W")), source=_SOURCE_DEQ_PLACES)
    n = int(places.shape[0])
    morceaux = colonnes // 16
    return _DEQ_PLACES[nom_type](inputs=[w, places.astype(mx.int32)],
                                 template=[("K", colonnes), ("LIGNES", lignes), ("OUT", dtype)],
                                 grid=(morceaux, lignes, n), threadgroup=(min(32, morceaux), 8, 1),
                                 output_shapes=[(n, lignes, colonnes)], output_dtypes=[dtype])[0]


def _possible(poids) -> bool:
    if len(poids) != 3 or not all(isinstance(p, P.PoidsMlx) and len(p.forme) == 3 for p in poids):
        return False
    g, u, d = poids
    return (all(p.nom_type in noyaux.FORMATS_GPU for p in poids) and g.forme == u.forme
            and d.forme == (g.forme[0], g.forme[2], g.forme[1]) and g.forme[2] % 16 == 0 and g.forme[1] % 16 == 0)


def moe_places(F, repli, x, poids, places_u, locaux, w):
    """Voir l'en-tête. x (T, D) f32, poids (gate, up, down) PoidsMlx (places, …), places_u (n,) np.int32 (places des
    experts utilisés), locaux (T, k) np.int32 dans [0, n), w (T, k) f32 → (T, D) f32."""
    if not _possible(poids):
        return repli(x, poids, places_u, locaux, w)
    gate, up, down = poids
    _, Fe, D = gate.forme
    locaux = np.asarray(locaux, dtype=np.int64)
    T, k = locaux.shape
    places_u = np.asarray(places_u, dtype=np.int32)
    if T * k <= PAIRES_NATIF:
        with mx.stream(F.appareil):
            bg, bu, bd = (P._preparer(p, True)[1] for p in poids)
            ids = mx.array(places_u[locaux].astype(np.int32))
            return noyaux_gpu.moe_natif(F._f32(x), bg, bu, bd, (gate.nom_type, up.nom_type, down.nom_type), ids,
                                        F._f32(w), D, Fe, "silu")
    n = len(places_u)
    plats = locaux.reshape(-1)
    ordre = np.argsort(plats, kind="stable")
    tries = plats[ordre]
    bornes = np.searchsorted(tries, np.arange(n + 1))
    jetons = (ordre // k).astype(np.uint32)
    inverse = np.empty_like(ordre)
    inverse[ordre] = np.arange(ordre.size)
    with mx.stream(F.appareil):
        xf = F._f32(x)
        x16, s = noyaux_gpu.echelle_f16(xf)
        bg, bu, bd = (P._preparer(p, True)[1] for p in poids)
        sorties, echelles = [], []
        for e0 in range(0, n, GROUPE):
            e1 = min(n, e0 + GROUPE)
            a, b = int(bornes[e0]), int(bornes[e1])
            if a == b:
                continue
            pl = mx.array(places_u[e0:e1])
            idx = mx.array(jetons[a:b])
            loc = mx.array((tries[a:b] - e0).astype(np.uint32))
            xs = x16[idx][:, None, :]                                               # (p, 1, D) float16, triées
            Wg = mx.swapaxes(deq_places(gate.nom_type, bg, pl, Fe, D), -1, -2)
            Wu = mx.swapaxes(deq_places(up.nom_type, bu, pl, Fe, D), -1, -2)
            g = mx.gather_mm(xs, Wg, rhs_indices=loc, sorted_indices=True).reshape(b - a, Fe)
            u = mx.gather_mm(xs, Wu, rhs_indices=loc, sorted_indices=True).reshape(b - a, Fe)
            h16, sh = noyaux_gpu.porte_haut16(g, u, s[idx], "silu")
            Wd = mx.swapaxes(deq_places(down.nom_type, bd, pl, D, Fe), -1, -2)
            y16 = mx.gather_mm(h16[:, None, :], Wd, rhs_indices=loc, sorted_indices=True).reshape(b - a, D)
            mx.eval(y16, sh)                     # un groupe à la fois : ses experts déquantifiés sont rendus
            sorties.append(y16)
            echelles.append(sh)
        y16 = sorties[0] if len(sorties) == 1 else mx.concatenate(sorties, axis=0)
        sh = echelles[0] if len(echelles) == 1 else mx.concatenate(echelles, axis=0)
        return noyaux_gpu.combiner_experts(y16, sh, F._f32(w), mx.array(inverse.astype(np.uint32)))


# GEMV float32 (routeurs F32) : un groupe SIMD par RL lignes, chaque fil lit des float4 contigus (lectures groupées),
# x lu une fois par float4 pour les RL lignes ; accumulation float32 (fma), somme par simd_sum. Même arithmétique que
# le float32 de ggml à l'ordre des sommes près.
_SOURCE_GEMV_F32 = """
    const uint fil = thread_index_in_simdgroup;
    const uint r0 = (threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup) * RL;
    if (r0 >= LIGNES) return;
    device const float4* xx = (device const float4*)x;
    float acc[RL][NT];
    for (int r = 0; r < RL; r++) for (int t = 0; t < NT; t++) acc[r][t] = 0.0f;
    for (uint c = fil; c < K / 4; c += 32) {
        float4 xv[NT];
        for (int t = 0; t < NT; t++) xv[t] = xx[t * (K / 4) + c];
        for (int r = 0; r < RL; r++) {
            if (r0 + r < LIGNES) {
                const float4 wv = ((device const float4*)(w + size_t(r0 + r) * K))[c];
                for (int t = 0; t < NT; t++) acc[r][t] = metal::fma(wv.x, xv[t].x, metal::fma(wv.y, xv[t].y,
                                                          metal::fma(wv.z, xv[t].z, metal::fma(wv.w, xv[t].w, acc[r][t]))));
            }
        }
    }
    for (int r = 0; r < RL; r++) for (int t = 0; t < NT; t++) {
        const float v = simd_sum(acc[r][t]);
        if (fil == 0 && r0 + r < LIGNES) y[t * LIGNES + r0 + r] = v;
    }
"""
_GEMV_F32: dict = {}
RL_F32, NSG_F32 = 4, 4


def gemv_f32(x: mx.array, w: mx.array, lignes: int, colonnes: int) -> mx.array:
    """x (T, colonnes) float32, T ≤ NT_EXACT_GEMV ; w (lignes, colonnes) float32 → (T, lignes) float32."""
    if "k" not in _GEMV_F32:
        _GEMV_F32["k"] = mx.fast.metal_kernel(name="lumen_gemv_f32", input_names=["x", "w"], output_names=["y"],
                                              source=_SOURCE_GEMV_F32)
    T = x.shape[0]
    groupes = -(-lignes // RL_F32)
    return _GEMV_F32["k"](inputs=[x, w], template=[("NT", T), ("K", colonnes), ("LIGNES", lignes), ("RL", RL_F32),
                                                   ("NSG", NSG_F32)],
                          grid=(32, -(-groupes // NSG_F32) * NSG_F32, 1), threadgroup=(32, NSG_F32, 1),
                          output_shapes=[(T, lignes)], output_dtypes=[f32])[0]


def lin_exact(F, repli, x, w):
    """Voir l'en-tête."""
    T = 1
    for d in F.forme(x)[:-1]:
        T *= int(d)
    if not isinstance(w, P.PoidsMlx) or w.nom_type != "F32" or len(w.forme) != 2:
        return repli(x, w)
    sorties, entrees = w.forme
    with mx.stream(F.appareil):
        brut = w.vue_mx if w.vue_mx is not None else P._preparer(w, True)[1]
        wf = brut.reshape(-1).view(f32).reshape(sorties, entrees)
        xf = F._f32(x)
        if T <= NT_EXACT_GEMV and entrees % 4 == 0 and GEMV_F32:
            y = gemv_f32(xf.reshape(T, entrees), wf, sorties, entrees)
        elif T <= NT_EXACT_GEMV:
            return repli(x, w)
        else:
            y = P.produit32(xf.reshape(-1, entrees), wf.T, True)
        return y.reshape(*xf.shape[:-1], sorties)


GEMV_F32 = True             # routeur F32 d'au plus NT_EXACT_GEMV jetons : gemv_f32 (False : F.lin, GEMV de noyaux.py)


def regler_memoire(F, repli, octets: int, pool: int) -> None:
    maxi = int(mx.device_info()["max_recommended_working_set_size"])
    mx.set_wired_limit(min(maxi, int(octets) + (1 << 30)))
    mx.set_cache_limit(int(pool))


def vider_memoire(F, repli) -> None:
    mx.clear_cache()


def extension(F, nom: str, repli):
    """La version de la puce pour `nom` (NOMS), ou None."""
    import functools
    f = {"moe_places": moe_places, "lin_exact": lin_exact, "regler_memoire": regler_memoire,
         "vider_memoire": vider_memoire}.get(nom)
    return None if f is None else functools.partial(f, F, repli)


__all__ = ["NOMS", "deq_places", "extension", "lin_exact", "moe_places"]
