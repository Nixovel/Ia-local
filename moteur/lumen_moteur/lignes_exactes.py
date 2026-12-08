# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Produits « exacts ligne par ligne » pour la vérification MTP de Flash-Next (modele.py, décembre 2026).

La vérification d'un brouillon MTP lit n + 1 jetons en UNE passe. Pour que le texte soit le même avec et sans MTP, chaque
ligne de cette passe doit donner, AU BIT PRÈS, ce qu'aurait donné la passe d'un jeton seul. Or MLX ne calcule pas une
ligne de la même façon selon qu'elle est seule ou avec d'autres : pour une ligne, matmul passe par son noyau « gemv » et
quantized_matmul par « qmv_fast » (ou « qmv ») ; dès deux lignes, par d'autres noyaux (gemm, qmv_wide), qui somment
dans un autre ordre (mesuré le 07/12/2026 : écarts de 1e-7 à 4e-3 sur les matrices de Flash-Next, hyper-connexions,
indexeur, Q8_0…). Et refaire la passe d'un jeton pour chaque ligne relirait les poids n + 1 fois (≈ 2,2 Go par ligne de
plus : 28 ms pour 2 lignes au lieu de 15 sur ces seuls produits).

Ces noyaux font les T lignes en UN lancement, chacune avec le noyau d'une ligne de MLX :

  gemv(x, W)                                  x (T, K) → (T, N) = x.astype(W.dtype) @ W.T de MLX, ligne par ligne ;
                                              W (N, K) float16, bfloat16 ou float32, contiguë
  qmv(x, codes, echelles, biais, groupe, bits)
                                              mx.quantized_matmul(x.astype(echelles.dtype), …, transpose=True) de MLX,
                                              ligne par ligne (format affine de MLX, x (T, K))
  disponible() -> str | None                  None si ces noyaux donnent bien, ICI, les nombres de MLX (auto-contrôle sur
                                              des matrices aux formes de Flash-Next, fait une fois) ; sinon la raison :
                                              le MTP est alors coupé (une autre version de MLX peut répartir autrement)

Les noyaux sont ceux de MLX : le gabarit GEMVKernel de gemv.h, qmv_fast_impl et qmv_impl de quantized.h, LUS dans les
en-têtes de la version de MLX installée (paquet mlx, dossier include/), jamais recopiés ici. Seule la grille change :
la ligne t de x est le groupe d'indice z (gemv) ou x (qmv), comme MLX le fait pour un lot. Réglages pour une ligne
(ceux de MLX 0.32, matmul.cpp et quantized.cpp, retrouvés par comparaison au bit près) :
  gemv : BM = 8 si N ≥ 4096 sinon 4 ; SM = 1, SN = 32, TM = TN = 4, BN = 1 ; si K ≤ 64 : BM = 1, SM = 8, SN = 4 ;
         sinon si K ≥ 16·N : BM = 1, BN = 8 ; TM = 1 si N < 4 ;
  qmv  : qmv_fast si K % 512 = 0 et N % 8 = 0, sinon qmv ; groupes de (32, 2) fils, N / 8 groupes par ligne.
tests/test_lignes_exactes.py compare au bit près (créneau puce : LUMEN_PARITE=mlx).
"""
from __future__ import annotations

import contextlib
import os
import threading

import mlx.core as mx

NT_EXACT = 8                 # lignes au plus (vérification MTP : 1 + 4 jetons de brouillon ; marge)

# ---------------------------------------------------------------------------------------------------------------
# Mode exact : pendant une passe de vérification (modele.Modele.verifier), les projections de 2 à NT_EXACT lignes
# (poids.Lineaire, blocs/hyper.py, l'indexeur et la porte de l'expert partagé) passent par gemv / qmv ci-dessous au lieu
# des noyaux de MLX à plusieurs lignes. Hors de ce mode (lecture d'un prompt, jeton seul), rien ne change.

_ETAT = threading.local()


def actif(lignes: int | None = None) -> bool:
    """Vrai pendant une passe exacte (et, si `lignes` est donné, pour 2 à NT_EXACT lignes)."""
    if not getattr(_ETAT, "exact", False):
        return False
    return lignes is None or 1 < int(lignes) <= NT_EXACT


@contextlib.contextmanager
def mode_exact():
    """Le temps du bloc, le fil courant calcule en mode exact (voir plus haut)."""
    avant = getattr(_ETAT, "exact", False)
    _ETAT.exact = True
    try:
        yield
    finally:
        _ETAT.exact = avant


def _dossier_entetes() -> str:
    return os.path.join(os.path.dirname(mx.__file__), "include", "mlx", "backend", "metal", "kernels")


def _lire(nom: str) -> str:
    with open(os.path.join(_dossier_entetes(), nom), encoding="utf-8") as f:
        return f.read()


_CONSTANTES = """
// Constantes passées par référence « constant » aux fonctions de MLX (in_vec_size, alpha…)
template <int V> struct LmCst { MLX_MTL_CONST int v = V; };
struct LmUn { MLX_MTL_CONST float un = 1.0f; MLX_MTL_CONST float zero = 0.0f; MLX_MTL_CONST int nul = 0; };
"""


def _entete_gemv() -> str:
    """gemv.h tel qu'installé, ses inclusions résolues : utils.h est déjà dans tout noyau maison de MLX, steel/utils.h
    (42 lignes) est mis à sa place."""
    texte = _lire("gemv.h").replace('#include "mlx/backend/metal/kernels/utils.h"', "")
    texte = texte.replace('#include "mlx/backend/metal/kernels/steel/utils.h"', _lire("steel/utils.h"))
    return texte + _CONSTANTES


def _entete_qmv() -> str:
    """quantized.h jusqu'à qmv_impl compris (la suite utilise les gabarits « steel » des produits de matrices)."""
    texte = _lire("quantized.h")
    fin = texte.index("METAL_FUNC void qmv_wide_impl(")
    return texte[: texte.rindex("template", 0, fin)] + _CONSTANTES


_SOURCE_GEMV = """
    using noyau = GEMVKernel<T, BM, BN, SM, SN, TM, TN, false>;
    threadgroup float tgp[noyau::tgp_mem_size == 0 ? 1 : noyau::tgp_mem_size];
    const uint t = threadgroup_position_in_grid.z;              // la ligne de x : un « lot » de MLX
    noyau::run(w, x + size_t(t) * K, (const device T*)nullptr, y + size_t(t) * N, LmCst<K>::v, LmCst<N>::v,
               LmCst<K>::v, LmUn::un, LmUn::zero, LmUn::nul, noyau::tgp_mem_size == 0 ? nullptr : tgp,
               threadgroup_position_in_grid, thread_position_in_threadgroup, simdgroup_index_in_threadgroup,
               thread_index_in_simdgroup);
"""

_SOURCE_QMV = """
    // threadgroup_position_in_grid.x : la ligne de x (MLX : tid.x = vecteur du lot)
    FONCTION((const device uint32_t*)w, s, b, x, y, LmCst<K>::v, LmCst<N>::v, threadgroup_position_in_grid,
             simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

_NOYAUX: dict = {}


def _noyau(genre: str):
    if genre not in _NOYAUX:
        if genre == "gemv":
            _NOYAUX[genre] = mx.fast.metal_kernel(name="lumen_gemv_lignes", input_names=["x", "w"],
                                                  output_names=["y"], header=_entete_gemv(), source=_SOURCE_GEMV)
        else:
            fonction = "qmv_fast_impl<T, G, B, false>" if genre == "qmv_fast" else "qmv_impl<T, G, B>"
            _NOYAUX[genre] = mx.fast.metal_kernel(name=f"lumen_{genre}_lignes", input_names=["x", "w", "s", "b"],
                                                  output_names=["y"], header=_entete_qmv(),
                                                  source=_SOURCE_QMV.replace("FONCTION", fonction))
    return _NOYAUX[genre]


def reglage_gemv(N: int, K: int) -> tuple[int, int, int, int, int, int]:
    """(BM, BN, SM, SN, TM, TN) du gemv de MLX pour une ligne, W (N, K) (voir l'en-tête)."""
    bm, bn, sm, sn, tm, tn = (8 if N >= 4096 else 4), 1, 1, 32, 4, 4
    if K <= 64:
        bm, sm, sn = 1, 8, 4
    elif K >= 16 * N:
        bm, bn = 1, 8
    if N < tm:
        tm = 1
    return bm, bn, sm, sn, tm, tn


def gemv(x: mx.array, W: mx.array) -> mx.array:
    """x (T, K) → (T, N) dans le type de W : chaque ligne = x[t:t+1].astype(W.dtype) @ W.T de MLX, au bit près."""
    T, K = x.shape
    N = W.shape[0]
    if W.shape[1] != K:
        raise ValueError(f"gemv : x {x.shape}, W {W.shape}")
    bm, bn, sm, sn, tm, tn = reglage_gemv(N, K)
    groupes = -(-N // (bm * sm * tm))
    gabarit = [("T", W.dtype), ("BM", bm), ("BN", bn), ("SM", sm), ("SN", sn), ("TM", tm), ("TN", tn), ("K", K),
               ("N", N)]
    return _noyau("gemv")(inputs=[mx.contiguous(x.astype(W.dtype)), W], template=gabarit,
                          grid=(32 * groupes, bn, bm * T), threadgroup=(32, bn, bm), output_shapes=[(T, N)],
                          output_dtypes=[W.dtype])[0]


def qmv(x: mx.array, codes: mx.array, echelles: mx.array, biais: mx.array, groupe: int, bits: int) -> mx.array:
    """x (T, K) → (T, N) dans le type des échelles : chaque ligne = mx.quantized_matmul(x[t:t+1], codes, échelles,
    biais, transpose=True, group_size=groupe, bits=bits) de MLX, au bit près."""
    T, K = x.shape
    N = codes.shape[0]
    genre = "qmv_fast" if K % 512 == 0 and N % 8 == 0 else "qmv"
    gabarit = [("T", echelles.dtype), ("G", int(groupe)), ("B", int(bits)), ("K", K), ("N", N)]
    return _noyau(genre)(inputs=[mx.contiguous(x.astype(echelles.dtype)), codes, echelles, biais], template=gabarit,
                         grid=(32 * T, 2 * (-(-N // 8)), 1), threadgroup=(32, 2, 1), output_shapes=[(T, N)],
                         output_dtypes=[echelles.dtype])[0]


# ---------------------------------------------------------------------------------------------------------------
# Auto-contrôle (une fois par processus) : les nombres de ces noyaux sont-ils ceux de MLX sur cette machine ?

_DISPONIBLE: list = []
# Formes de Flash-Next (hyper-connexions, indexeur, routeurs, attn_v, ple, ssm_*), et formats affines du modèle
FORMES_GEMV = ((320, 10240), (10240, 320), (4, 10240), (48, 2560), (512, 2560), (128, 2560), (10240, 2560),
               (2560, 2560), (6144, 2560))
FORMES_QMV = ((2560, 6144, 8, 32), (2560, 640, 8, 32), (640, 2560, 4, 32), (640, 2560, 8, 32), (2560, 640, 4, 32),
              (2560, 6144, 2, 64), (640, 2560, 2, 64))


def disponible() -> str | None:
    """None si gemv et qmv donnent ici les nombres de MLX (voir l'en-tête), sinon la raison."""
    if _DISPONIBLE:
        return _DISPONIBLE[0]
    raison = None
    try:
        cle = mx.random.key(20261207)
        for dtype in (mx.float16, mx.float32):
            for N, K in FORMES_GEMV:
                k1, k2, cle = mx.random.split(cle, 3)
                W = (mx.random.normal((N, K), key=k1) * 0.02).astype(dtype)
                x = mx.random.normal((3, K), key=k2)
                ref = mx.concatenate([x[t : t + 1].astype(dtype) @ W.T for t in range(3)])
                if not mx.array_equal(gemv(x, W), ref).item():
                    raise ValueError(f"gemv {N}×{K} {dtype} différent de MLX")
        for N, K, bits, groupe in FORMES_QMV:
            k1, k2, cle = mx.random.split(cle, 3)
            q = mx.quantize((mx.random.normal((N, K), key=k1) * 0.02).astype(mx.float16), group_size=groupe, bits=bits)
            x = mx.random.normal((3, K), key=k2).astype(mx.float16)
            ref = mx.concatenate([mx.quantized_matmul(x[t : t + 1], *q, transpose=True, group_size=groupe, bits=bits)
                                  for t in range(3)])
            if not mx.array_equal(qmv(x, *q, groupe, bits), ref).item():
                raise ValueError(f"qmv {N}×{K} {bits} bits différent de MLX")
    except Exception as e:                      # en-têtes absents, noyau refusé, nombres différents
        raison = f"vérification exacte indisponible avec MLX {mx.__version__} ({e})"
    _DISPONIBLE.append(raison)
    return raison


__all__ = ["NT_EXACT", "disponible", "gemv", "qmv", "reglage_gemv"]
