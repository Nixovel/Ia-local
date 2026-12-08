# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Hyper-connexions (« Gated Residual », HC = 4 flux, rang 320) : spécification dans docs/blocs.md §3.

  hc_mix(R, norme, down, up, inject=None) -> (xin, inj)
      Lecture des 4 flux du résidu R (T, 4, 2560) : xin (T, 2560) est l'entrée du sous-bloc (attention ou MoE),
      inj (T, 4) le poids de chaque flux pour le « combine » qui suit (None sans `inject` : mixeur final de la tête).
  combiner(R, inj, y) -> R
      Réécriture des flux : R_c += inj_c · y (chaque flux reçoit la même sortie, pondérée par son propre poids).
  gnorm(X, γ)
      Norme RMS groupée : chaque flux est normalisé séparément (moyenne sur 2560 valeurs, pas 10240), puis × γ_s.

Le résidu est rangé « flux à l'extérieur, D à l'intérieur » : le vecteur plat de 10240 vaut [R_0 | R_1 | R_2 | R_3], et
tous les poids de taille 10240 (normes, sortie de up, entrée de down et d'inject) suivent ce rangement.
Les normes, sigmoïdes et moyennes sont calculées en float32 ; seules les projections passent par `Lineaire`.
"""
from __future__ import annotations

import mlx.core as mx

from .. import lignes_exactes

HC = 4          # nombre de flux (qwen4exp.hyper_connection.count)
EPS = 1e-6      # qwen4exp.attention.layer_norm_rms_epsilon


def gnorm(X: mx.array, gamma: mx.array) -> mx.array:
    """
    Norme groupée : X (…, HC, D), γ (HC·D,) rangé flux par flux (le « +1 » est déjà dans le GGUF principal).
    Renvoie rms(X_s) ⊙ γ_s pour chaque flux s, en float32.
    """
    hc, d = X.shape[-2:]
    return mx.fast.rms_norm(X.astype(mx.float32), None, EPS) * gamma.astype(mx.float32).reshape(hc, d)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def hc_mix(R: mx.array, norme: mx.array, down, up, inject=None) -> tuple[mx.array, mx.array | None]:
    """
    R : (T, 4, 2560) ; norme : (10240,) ; down, up, inject : Lineaire (320×10240, 10240×320, 4×10240).
    Renvoie xin (T, 2560) float32 et inj (T, 4) float32 (ou None si inject est None).
    """
    T, hc, d = R.shape
    X = gnorm(R, norme)                                   # (T, 4, 2560)
    x = X.reshape(T, hc * d)                              # vecteur plat [X_0 | X_1 | X_2 | X_3]
    lo = _silu(down(x).astype(mx.float32) / hc)           # (T, 320) : ÷HC AVANT silu
    gt = mx.sigmoid(up(lo).astype(mx.float32)).reshape(T, hc, d)
    xin = mx.mean(gt * X, axis=1)                         # MOYENNE des flux pondérés (et non une somme)
    inj = None
    if inject is not None:
        inj = 2.0 * mx.sigmoid(inject(x).astype(mx.float32) / hc)   # ÷HC avant σ, ×2 après : centré sur 1
    return xin, inj


def combiner(R: mx.array, inj: mx.array, y: mx.array) -> mx.array:
    """R (T, 4, 2560) non normalisé, inj (T, 4), y (T, 2560) : R_c + inj_c · y pour chaque flux c."""
    return R + inj.astype(mx.float32)[:, :, None] * y.astype(mx.float32)[:, None, :]


# ---------------------------------------------------------------------------------------------------------------
# Versions compilées (mx.compile) : mêmes calculs, mais les petites opérations élément par élément sont fusionnées
# en quelques noyaux et Python ne construit plus le graphe opération par opération (≈ 20 opérations par appel,
# 97 appels par jeton). Utilisables quand down, up et inject sont des matrices simples (BF16 → float16 : cas du
# modèle) ; sinon on revient à hc_mix / combiner.

def _produit(x, W):
    """x @ Wᵀ dans le type de W (noyau « gemv » de MLX pour une ligne)."""
    return x.astype(W.dtype) @ W.T


def _produit_exact(x, W):
    """Le même produit pour 2 à NT_EXACT lignes, chacune au bit près comme seule (lignes_exactes : vérification MTP)."""
    return lignes_exactes.gemv(x, W)


def _mix_brut(R, norme, Wd, Wu, Wi=None, produit=_produit):
    T, hc, d = R.shape
    X = mx.fast.rms_norm(R.astype(mx.float32), None, EPS) * norme.astype(mx.float32).reshape(hc, d)
    x = X.reshape(T, hc * d)
    lo = _silu(produit(x, Wd).astype(mx.float32) / hc)
    gt = mx.sigmoid(produit(lo, Wu).astype(mx.float32)).reshape(T, hc, d)
    xin = mx.mean(gt * X, axis=1)
    if Wi is None:
        return xin
    return xin, 2.0 * mx.sigmoid(produit(x, Wi).astype(mx.float32) / hc)


def _combiner_brut(R, inj, y):
    return R + inj.astype(mx.float32)[:, :, None] * y.astype(mx.float32)[:, None, :]


def _combiner_mix_brut(R, inj, y, norme, Wd, Wu, Wi, produit=_produit):
    R = _combiner_brut(R, inj, y)
    xin, inj2 = _mix_brut(R, norme, Wd, Wu, Wi, produit)
    return R, xin, inj2


_mix_c = mx.compile(_mix_brut)
_mix_tete_c = mx.compile(lambda R, norme, Wd, Wu: _mix_brut(R, norme, Wd, Wu))
_combiner_c = mx.compile(_combiner_brut)
_combiner_mix_c = mx.compile(_combiner_mix_brut)
# Vérification MTP (lignes_exactes.mode_exact, 2 à NT_EXACT lignes) : les mêmes graphes compilés, seuls les produits
# passent par le noyau d'une ligne de MLX ; les opérations fusionnées autour sont les mêmes (même découpage du graphe :
# un produit, de MLX ou maison, en est toujours une frontière), donc les mêmes nombres, ligne par ligne.
_mix_exact_c = mx.compile(lambda R, norme, Wd, Wu, Wi: _mix_brut(R, norme, Wd, Wu, Wi, _produit_exact))
_mix_tete_exact_c = mx.compile(lambda R, norme, Wd, Wu: _mix_brut(R, norme, Wd, Wu, None, _produit_exact))
_combiner_mix_exact_c = mx.compile(lambda R, inj, y, norme, Wd, Wu, Wi:
                                   _combiner_mix_brut(R, inj, y, norme, Wd, Wu, Wi, _produit_exact))


def _matrices(*lins):
    W = [getattr(lin, "W", None) for lin in lins]
    return None if any(w is None for w in W) else W


# Version compilée générale : projections en matrice simple ou au format affine de MLX (Q4_0, Q5_1… de CYBER-FROST),
# un graphe compilé par combinaison de formats. Une projection lue par un noyau maison (Q2_K…) n'entre pas dans un
# graphe compilé : on revient alors à hc_mix / combiner.

def _spec(lin):
    """(forme du calcul, tableaux) d'une projection : ("W",) [W] ou ("A", bits, groupe) [codes, échelles, biais]."""
    if getattr(lin, "W", None) is not None:
        return ("W",), [lin.W]
    if getattr(lin, "affine", None) is not None and getattr(lin, "brut", None) is None:
        return ("A", lin.bits, lin.groupe), list(lin.affine)
    return None, None


def _projeter(spec, tab, x):
    if spec[0] == "W":
        return x.astype(tab[0].dtype) @ tab[0].T
    codes, ech, biais = tab
    return mx.quantized_matmul(x.astype(ech.dtype), codes, ech, biais, transpose=True, group_size=spec[2], bits=spec[1])


def _projeter_exact(spec, tab, x):
    """_projeter pour 2 à NT_EXACT lignes, chacune comme seule (lignes_exactes : vérification MTP)."""
    if spec[0] == "W":
        return lignes_exactes.gemv(x, tab[0])
    codes, ech, biais = tab
    return lignes_exactes.qmv(x, codes, ech, biais, spec[2], spec[1])


def _mix_general(R, norme, specs, tabs, projeter=_projeter):
    T, hc, d = R.shape
    X = mx.fast.rms_norm(R.astype(mx.float32), None, EPS) * norme.astype(mx.float32).reshape(hc, d)
    x = X.reshape(T, hc * d)
    lo = _silu(projeter(specs[0], tabs[0], x).astype(mx.float32) / hc)
    gt = mx.sigmoid(projeter(specs[1], tabs[1], lo).astype(mx.float32)).reshape(T, hc, d)
    xin = mx.mean(gt * X, axis=1)
    if len(specs) == 2:
        return xin
    return xin, 2.0 * mx.sigmoid(projeter(specs[2], tabs[2], x).astype(mx.float32) / hc)


_COMPILES: dict = {}


def _compile(genre: str, specs: tuple, exact: bool = False):
    """Graphe compilé pour ces formats de projections (« mix », « tete » ou « combiner_mix ») ; exact : produits ligne
    par ligne (vérification MTP, lignes_exactes), le reste du graphe identique."""
    cle = (genre, specs, exact)
    projeter = _projeter_exact if exact else _projeter
    if cle not in _COMPILES:
        tailles = [1 if s[0] == "W" else 3 for s in specs]

        def couper(plats):
            tabs, i = [], 0
            for n in tailles:
                tabs.append(plats[i : i + n])
                i += n
            return tabs

        if genre == "combiner_mix":
            def f(R, inj, y, norme, *plats):
                R = _combiner_brut(R, inj, y)
                xin, inj2 = _mix_general(R, norme, specs, couper(plats), projeter)
                return R, xin, inj2
        else:
            def f(R, norme, *plats):
                return _mix_general(R, norme, specs, couper(plats), projeter)
        _COMPILES[cle] = mx.compile(f)
    return _COMPILES[cle]


def _general(*lins):
    specs, plats = [], []
    for lin in lins:
        s, t = _spec(lin)
        if s is None:
            return None, None
        specs.append(s)
        plats += t
    return tuple(specs), plats


def hc_mix_rapide(R: mx.array, norme: mx.array, down, up, inject=None):
    """Comme hc_mix (même résultat), en version compilée quand c'est possible."""
    W = _matrices(down, up) if inject is None else _matrices(down, up, inject)
    if lignes_exactes.actif(R.shape[0]):
        if W is None:
            specs, plats = _general(down, up) if inject is None else _general(down, up, inject)
            if specs is None:
                raise ValueError("vérification exacte : hyper-connexions en matrices ou en affine seulement")
            if inject is None:
                return _compile("tete", specs, exact=True)(R, norme, *plats), None
            return _compile("mix", specs, exact=True)(R, norme, *plats)
        return (_mix_tete_exact_c(R, norme, *W), None) if inject is None else _mix_exact_c(R, norme, *W)
    if W is None:
        specs, plats = _general(down, up) if inject is None else _general(down, up, inject)
        if specs is None:
            return hc_mix(R, norme, down, up, inject)
        if inject is None:
            return _compile("tete", specs)(R, norme, *plats), None
        return _compile("mix", specs)(R, norme, *plats)
    if inject is None:
        return _mix_tete_c(R, norme, *W), None
    return _mix_c(R, norme, *W)


def combiner_rapide(R: mx.array, inj: mx.array, y: mx.array) -> mx.array:
    return _combiner_c(R, inj, y)


def combiner_mix(R: mx.array, inj: mx.array, y: mx.array, norme: mx.array, down, up, inject):
    """combiner(R, inj, y) puis hc_mix du sous-bloc suivant, en un seul graphe compilé : → (R, xin, inj)."""
    W = _matrices(down, up, inject)
    if lignes_exactes.actif(R.shape[0]):
        if W is None:
            specs, plats = _general(down, up, inject)
            if specs is None:
                raise ValueError("vérification exacte : hyper-connexions en matrices ou en affine seulement")
            return _compile("combiner_mix", specs, exact=True)(R, inj, y, norme, *plats)
        return _combiner_mix_exact_c(R, inj, y, norme, *W)
    if W is None:
        specs, plats = _general(down, up, inject)
        if specs is None:
            R = combiner(R, inj, y)
            return (R, *hc_mix(R, norme, down, up, inject))
        return _compile("combiner_mix", specs)(R, inj, y, norme, *plats)
    return _combiner_mix_c(R, inj, y, norme, *W)
