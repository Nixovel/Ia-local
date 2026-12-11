# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Bloc MoE d'une couche : 512 experts routés (10 actifs) + 1 expert partagé. Spécification : docs/blocs.md §4.

  moe(x, p, experts, l) -> y
      x : (T, 2560) float32 (le xin du hc_mix ffn) ; p = Poids.couche(l) ; experts : Experts ; y : (T, 2560) float32.
  moe_couche(x, p, poids, k) -> (y, idx)
      Même calcul pour un long prompt traité couche par couche (les 512 experts de la couche déjà prêts).
  router(x, p, k) -> (idx, w)
      Choix des experts, sur le CPU en sortie : idx (T, k) int64, w (T, k) float32.

Calcul par jeton :
  p = softmax(W_r·x) sur les 512, PUIS top-10 (égalité : indice le plus bas d'abord), w = p[idx] / Σ p[idx]
  y = Σ_k w_k·D_e(silu(G_e·x) ⊙ U_e·x)  +  σ(w_sh·x)·D_sh(silu(G_sh·x) ⊙ U_sh·x)

Génération (T ≤ noyaux.NT_MAX, experts dans un cache ExpertsEnCache) : les experts sont calculés directement dans
l'arène du cache par le noyau Q2_0 maison (noyaux.moe_q2), en float32, sans copie ni conversion.
Lecture du prompt : les experts choisis par les T jetons sont chargés une seule fois (leur union), au format affine
2 bits de MLX, puis calculés par mx.gather_qmm avec des activations float16 ; la somme pondérée et la sortie sont en
float32. Au-delà de SEUIL_TRI paires (jeton, expert), les paires sont triées par expert (sorted_indices=True) :
chaque expert est alors lu d'un seul tenant pour tous les jetons qui l'ont choisi.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from .. import lignes_exactes, noyaux

GROUPE, BITS = 64, 2          # Q2_0 = affine 2 bits, groupe 64 (docs/formats.md §2.7)
SEUIL_TRI = 64                # nombre de paires (jeton, expert) à partir duquel on trie par expert
ADOPTES = 8                   # segment de prompt : les experts de ses ADOPTES derniers jetons restent « chauds » (comme
                              # modele.ADOPTES pour la lecture couche par couche)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _projection_f32(lin, x: mx.array) -> mx.array:
    """y = x @ Wᵀ en float32 (routeur : le choix des experts ne doit pas dépendre d'un arrondi float16 de x)."""
    if getattr(lin, "W", None) is not None:
        if lignes_exactes.actif(x.shape[0]):                     # vérification MTP : chaque ligne comme seule
            return lignes_exactes.gemv(x.astype(mx.float32), lin.W.astype(mx.float32))
        return x.astype(mx.float32) @ lin.W.astype(mx.float32).T
    return lin(x.astype(mx.float32)).astype(mx.float32)


def router(x: mx.array, p: dict, k: int = 10, avant_attente=None) -> tuple[np.ndarray, np.ndarray]:
    """Softmax sur tous les experts, top-k, renormalisation. Synchronise : il faut les ids sur le CPU pour charger.
    avant_attente : fonction appelée une fois le calcul des probabilités lancé, avant de l'attendre (pour envoyer à la
    puce du travail qui ne dépend pas du choix des experts : il s'exécute pendant que le processeur fait le top-k)."""
    probs = mx.softmax(_projection_f32(p["ffn_gate_inp"], x), axis=-1)            # (T, 512) float32
    if avant_attente is not None:
        mx.async_eval(probs)
        avant_attente()
    if x.shape[0] <= 8:
        probs = np.array(probs)
        idx = np.argsort(-probs, axis=-1, kind="stable")[:, :k]                     # décroissant, égalité → plus bas
        w = np.take_along_axis(probs, idx, axis=-1)
    else:
        # Beaucoup de jetons (prompt) : les k candidats sont choisis sur la puce (argpartition), puis rangés ici par
        # probabilité décroissante et indice croissant. Résultat identique au tri complet, sauf égalité exacte à la
        # frontière du top-k (une ligne où plus de k probabilités atteignent le seuil) : ces lignes-là sont triées
        # entièrement, comme avant. 4 fois plus rapide à T = 2 300.
        cand = mx.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
        v = mx.take_along_axis(probs, cand, axis=-1)
        n_seuil = (probs >= v.min(axis=-1, keepdims=True)).sum(axis=-1)
        cand, v, n_seuil = (np.array(a) for a in (cand, v, n_seuil))
        ordre = np.lexsort((cand, -v), axis=-1)
        idx, w = np.take_along_axis(cand, ordre, axis=-1).astype(np.int64), np.take_along_axis(v, ordre, axis=-1)
        douteux = np.nonzero(n_seuil != k)[0]
        if douteux.size:
            pr = np.array(probs[mx.array(douteux)])
            idx[douteux] = np.argsort(-pr, axis=-1, kind="stable")[:, :k]
            w[douteux] = np.take_along_axis(pr, idx[douteux], axis=-1)
    return idx, (w / w.sum(axis=-1, keepdims=True)).astype(np.float32)


def _qmm(x: mx.array, poids: tuple[mx.array, mx.array, mx.array], **indices) -> mx.array:
    codes, echelles, biais = poids
    return mx.gather_qmm(x, codes, echelles, biais, transpose=True, group_size=GROUPE, bits=BITS, **indices)


def _experts(x: mx.array, poids: dict, place: np.ndarray, w: np.ndarray, rangee: bool = False) -> mx.array:
    """
    x : (T, D) ; poids : sortie de Experts.charger pour l'union ; place : (T, k) emplacement de chaque expert choisi
    dans cette union ; w : (T, k) poids du routeur. Renvoie Σ_k w_k·D_e(silu(G_e·x) ⊙ U_e·x), (T, D) float32.
    """
    T, D = x.shape
    k = place.shape[1]
    x16 = x.astype(mx.float16)
    if T * k >= SEUIL_TRI:
        plat = place.reshape(-1)
        ordre = np.argsort(plat, kind="stable")
        jetons = mx.array((ordre // k).astype(np.uint32))
        emplacements = mx.array(plat[ordre].astype(np.uint32))
        if rangee:
            # x recopié dans l'ordre des paires : les lignes consécutives d'un même expert forment une vraie
            # multiplication de matrices (6 fois plus rapide qu'avec lhs_indices, où chaque paire est calculée
            # seule : 62 → 11 ms pour gate à T = 2300). Arrondis un peu différents (autre noyau de MLX).
            xs, ind = x16[jetons][:, None, :], {}                               # (P, 1, D)
        else:
            # Paires triées par expert ; lhs_indices désigne le jeton de chaque paire (sans recopier x).
            xs, ind = x16[:, None, :], {"lhs_indices": jetons}                   # (T, 1, D)
        g = _qmm(xs, poids["gate"], rhs_indices=emplacements, sorted_indices=True, **ind)
        u = _qmm(xs, poids["up"], rhs_indices=emplacements, sorted_indices=True, **ind)
        h = (_silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(mx.float16)        # (P, 1, 640)
        yd = _qmm(h, poids["down"], rhs_indices=emplacements, sorted_indices=True)          # (P, 1, D)
        inverse = mx.array(np.argsort(ordre).astype(np.uint32))
        yd = yd.reshape(T * k, D)[inverse].reshape(T, k, D)                  # retour à l'ordre (jeton, rang)
    else:
        xs = x16[:, None, None, :]                                             # (T, 1, 1, D), diffusé sur les k
        emplacements = mx.array(place.astype(np.uint32))                      # (T, k)
        g = _qmm(xs, poids["gate"], rhs_indices=emplacements)                 # (T, k, 1, 640)
        u = _qmm(xs, poids["up"], rhs_indices=emplacements)
        h = (_silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(mx.float16)
        yd = _qmm(h, poids["down"], rhs_indices=emplacements).reshape(T, k, D)
    return mx.sum(yd.astype(mx.float32) * mx.array(w)[:, :, None], axis=1)


def moe(x: mx.array, p: dict, experts, l: int, anticipation=None, suivante: dict | None = None) -> mx.array:
    """Bloc MoE de la couche l : experts routés + expert partagé sous porte sigmoïde scalaire.
    anticipation, suivante : lecture d'avance (lecture_avance.LectureAvance, poids de la couche l + 1) : le routeur de
    l + 1 est appliqué à x en même temps que celui de l, et ses premiers choix absents du cache sont lus en fond pendant
    que la puce calcule (génération seulement ; le résultat de ce bloc ne change pas)."""
    if x.ndim != 2:
        raise ValueError(f"x doit être de forme (T, D), reçu {x.shape}")
    x = x.astype(mx.float32)
    k = getattr(experts, "k", None) or int(experts.modele.meta.get("qwen4exp.expert_used_count", 10))
    disp = getattr(experts, "dispositions", {}).get(l)
    q2_0 = disp is None or disp.q2_0_classique            # Flash-Next : chemins historiques (format affine de MLX)

    en_cache = hasattr(experts, "places_de")
    generation = x.shape[0] <= noyaux.NT_MAX and en_cache
    partage = []
    predits = []
    if generation and anticipation is not None and suivante is not None:
        predits.append(_projection_f32(suivante["ffn_gate_inp"], x))          # (T, 512) : routeur de l + 1 sur x
    if generation:
        # L'expert partagé ne dépend pas du routage : envoyé à la puce juste derrière le routeur, il est calculé
        # pendant que le processeur choisit les experts et prépare leur calcul.
        def lancer_partage():
            partage.append(_partage(x, p))
            mx.async_eval(partage[0], *predits)
    else:
        lancer_partage = None

    # Experts routés : union des choix des T jetons, chargée une seule fois.
    idx, w = router(x, p, k, lancer_partage)
    if generation and x.shape[0] == 1:
        # Un seul jeton : ses k experts sont distincts, pas besoin d'union
        places = np.asarray(experts.places_de(l, idx[0].tolist()), dtype=np.int32)[None, :]
        if predits:
            anticipation.lancer(l + 1, np.array(predits[0]))
        return _routes(x, experts, mx.array(places), mx.array(w), disp) + partage[0]
    union = np.unique(idx)                                     # triée
    place = np.searchsorted(union, idx)                        # (T, k) : emplacement dans l'union
    # Segment de prompt (plus de NT_MAX jetons, lu « à la demande » : modele.SEUIL_COUCHE) : ses experts vont au bout
    # froid du cache, sauf ceux de ses derniers jetons (ExpertsEnCache.places_de)
    froid = {} if generation or not en_cache else {"froid": True, "chauds": set(np.unique(idx[-ADOPTES:]).tolist())}
    if generation or (en_cache and not q2_0):
        # Génération (et peu de jetons d'un format autre que Q2_0) : calcul direct dans l'arène du cache, par paires
        # (jeton, expert) ; places = numéro de place de chaque expert choisi.
        places = np.asarray(experts.places_de(l, union.tolist(), **froid), dtype=np.int32)[place]
        if predits:
            anticipation.lancer(l + 1, np.array(predits[0]))
        if not generation and disp is not None and noyaux.tuiles_possibles(disp):
            # Segment de prompt : par tuiles (chaque expert décodé une fois pour ses jetons, noyaux.moe_tuiles)
            y = noyaux.moe_tuiles(x, experts.arene, places, w, disp)
        else:
            y = _routes(x, experts, mx.array(places), mx.array(w), disp)
    else:
        poids = experts.charger(l, union.tolist(), **froid)
        y = _experts(x, poids, place, w)

    return y + (partage[0] if partage else _partage(x, p))


def _routes(x, experts, places: mx.array, w: mx.array, disp) -> mx.array:
    """Experts routés calculés dans l'arène : noyau Metal du format (Q2_0, Q2_K, Q4_0…), sinon repli NumPy."""
    if disp is None or disp.q2_0_classique:
        return noyaux.moe_q2(x, experts.arene, places, w, disp)
    if disp.sur_puce:
        return noyaux.moe_experts(x, experts.arene, places, w, disp)
    return _routes_numpy(x, experts, np.array(places), np.array(w), disp)


def _routes_numpy(x, experts, places: np.ndarray, w: np.ndarray, disp) -> mx.array:
    """Repli pour un format d'experts sans chargeur Metal : chaque expert est décodé par NumPy (quants.decoder, valeurs
    exactes de ggml) puis multiplié sur la puce. Lent, mais juste pour tout format que quants.py sait lire."""
    from ..gguf import TYPES
    from ..quants import decoder

    par_nom = {v[0]: (v[1], v[2]) for v in TYPES.values()}
    T, k = places.shape
    D, F = disp.D, disp.F
    matrices = {}
    for p_ in np.unique(places):
        mats = []
        for j, (lignes, colonnes) in enumerate(((F, D), (F, D), (D, F))):
            poids_bloc, octets_bloc = par_nom[disp.formats[j]]
            # octets de la matrice j de l'expert rangé à la place p_ (places de taille variable : cache_experts.py)
            brut = experts.tranche(int(p_), disp.debuts[j], lignes * colonnes // poids_bloc * octets_bloc)
            mats.append(mx.array(decoder(disp.formats[j], brut).reshape(lignes, colonnes)))
        matrices[int(p_)] = mats
    sorties = []
    for t in range(T):
        acc = mx.zeros((D,), mx.float32)
        for r in range(k):
            G, U, Dn = matrices[int(places[t, r])]
            h = _silu(G @ x[t]) * (U @ x[t])
            acc = acc + float(w[t, r]) * (Dn @ h)
        sorties.append(acc)
    return mx.stack(sorties)


def _partage(x: mx.array, p: dict) -> mx.array:
    """Expert partagé, multiplié par σ(w_sh·x) (un scalaire par jeton)."""
    hs = _silu(p["ffn_gate_shexp"](x).astype(mx.float32)) * p["ffn_up_shexp"](x).astype(mx.float32)
    ys = p["ffn_down_shexp"](hs).astype(mx.float32)
    w_sh = p["ffn_gate_inp_shexp"].astype(mx.float32).reshape(-1)
    if lignes_exactes.actif(x.shape[0]):
        # Vérification MTP : le produit scalaire de chaque ligne comme pour un jeton seul (2 560 valeurs : négligeable)
        s = mx.concatenate([x[t : t + 1] @ w_sh for t in range(x.shape[0])])
    else:
        s = x @ w_sh
    porte = mx.sigmoid(s)                                                                    # (T,)
    return porte[:, None] * ys


def moe_couche(x: mx.array, p: dict, poids: dict, k: int = 10) -> tuple[mx.array, np.ndarray]:
    """
    Lecture d'un long prompt : `poids` contient les 512 experts de la couche au format affine, rangés par numéro
    d'expert (noyaux.experts_affines sur les places de ExpertsEnCache.places_couche). Même calcul que moe().
    Rend aussi les experts choisis (T, k), pour garder en cache ceux des derniers jetons.
    """
    x = x.astype(mx.float32)
    idx, w = router(x, p, k)
    return _experts(x, poids, idx, w, rangee=True) + _partage(x, p), idx


LOT = 64                      # experts déquantifiés ensemble (≈ 630 Mo en float16 pour CYBER-FROST)
PAIRES_MAX = 5120             # jusqu'à ce nombre de paires (jeton, expert), calcul par paires dans l'arène (noyau MoE)


def moe_couche_generique(x: mx.array, p: dict, experts, places: np.ndarray, disp, k: int = 10
                         ) -> tuple[mx.array, np.ndarray]:
    """
    Long prompt, experts d'un format autre que Q2_0 : les T jetons d'une couche passent ensemble. places : (512,) place
    de chaque expert de la couche dans l'arène (ExpertsEnCache.places_couche). Les experts choisis sont déquantifiés
    en float16 sur la puce par lots de LOT (noyaux.experts_dequantifies), puis multipliés par mx.gather_mm sur les
    paires (jeton, expert) triées par expert : chaque expert n'est déquantifié qu'une fois pour toute la couche.
    Rend aussi les experts choisis (T, k).
    """
    x = x.astype(mx.float32)
    idx, w = router(x, p, k)
    T, D = x.shape
    if disp is not None and not disp.sur_puce:            # format sans chargeur Metal : repli NumPy (lent)
        pl = places[idx].astype(np.int32)
        return _routes_numpy(x, experts, pl, w, disp) + _partage(x, p), idx
    if disp is not None and noyaux.tuiles_possibles(disp):
        # Par tuiles (décembre 2026, noyaux.moe_tuiles) : chaque expert décodé une fois pour tous ses jetons, en float32
        # (avant : une fois par jeton jusqu'à PAIRES_MAX paires, puis l'union déquantifiée en float16 : 3,9 Go écrits
        # et relus par couche ; 4,5 à 8,8 s sur 48 couches pour 500 à 1 731 jetons de Flash-Next IQ3_XXS)
        return noyaux.moe_tuiles(x, experts.arene, places[idx].astype(np.int32), w, disp) + _partage(x, p), idx
    if idx.size <= PAIRES_MAX:
        # Peu de jetons (≤ 512) : chaque paire lit son expert dans l'arène (≈ T × 20 Mo lus) ; moins cher que
        # déquantifier toute l'union (≈ 20 Mo écrits puis relus par expert), et calculé en float32.
        pl = mx.array(places[idx].astype(np.int32))
        return noyaux.moe_experts(x, experts.arene, pl, mx.array(w), disp) + _partage(x, p), idx
    plat = idx.reshape(-1)
    ordre = np.argsort(plat, kind="stable")
    tries = plat[ordre]                                   # expert de chaque paire, croissant
    jetons = (ordre // k).astype(np.uint32)
    x16 = x.astype(mx.float16)
    union = np.unique(tries)
    sorties = []
    for a in range(0, union.size, LOT):
        lot = union[a : a + LOT]
        i0, i1 = np.searchsorted(tries, lot[0], "left"), np.searchsorted(tries, lot[-1], "right")
        W = noyaux.experts_dequantifies(experts.arene, mx.array(places[lot].astype(np.int32)), disp)
        local = mx.array(np.searchsorted(lot, tries[i0:i1]).astype(np.uint32))
        xs = x16[mx.array(jetons[i0:i1])][:, None, :]                                  # (P, 1, D)
        g = mx.gather_mm(xs, W["gate"].swapaxes(-1, -2), rhs_indices=local, sorted_indices=True)
        u = mx.gather_mm(xs, W["up"].swapaxes(-1, -2), rhs_indices=local, sorted_indices=True)
        h = (_silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(mx.float16)     # (P, 1, F)
        yd = mx.gather_mm(h, W["down"].swapaxes(-1, -2), rhs_indices=local, sorted_indices=True)
        yd = yd.reshape(-1, D)
        mx.eval(yd)                                                                    # libère les matrices du lot
        sorties.append(yd)
        del W
    yd = sorties[0] if len(sorties) == 1 else mx.concatenate(sorties, axis=0)          # paires dans l'ordre trié
    inverse = mx.array(np.argsort(ordre).astype(np.uint32))
    yd = yd[inverse].reshape(T, k, D)
    y = mx.sum(yd.astype(mx.float32) * mx.array(w)[:, :, None], axis=1)
    return y + _partage(x, p), idx
