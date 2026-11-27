# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Opérations qu'Inkling 2 (architectures/inkling2.py, lot A5) PROPOSE d'ajouter à l'interface F (calcul/interface.py),
avec leur réalisation NumPy de référence et le repli écrit avec les opérations actuelles de F. Rien ici ne modifie
calcul/ : l'architecture appelle ces fonctions, qui passent par F.noyau(nom, repli) ; tant qu'aucun backend ne
fournit le noyau, c'est le repli qui calcule (mêmes résultats, aux arrondis près).

Bilan : F n'a besoin d'AUCUNE opération nouvelle pour calculer Inkling 2 juste ; tout s'écrit avec l'existant
(attention + masque additif + gather, l2_norm, conv1d_causale, lin_id, matmul…). Deux opérations sont proposées pour
la mémoire et la vitesse :

  1. attention_biais_indexe   (nécessaire en pratique pour les longs contextes)
     Attention dont le biais additif se lit dans une petite table par requête et par tête, indexée par la distance :
       s[i, h, j] = echelle · q_i·k_j + table[i, h, indices[i, j]]
     puis visibilité (causale, fenêtre), puits et softmax comme F.attention (le biais s'ajoute au même endroit que
     `masque`, après le softcap). C'est ggml_flash_attn_ext_add_indexed_bias, déjà dans la copie figée de ggml
     (moteur/ggml/include/ggml.h) : « Add table[indices[key, query], head, query] to the mask ». Le repli fabrique
     le masque dense (Hq, Tq, Tk) par F.gather, par paquets de requêtes pour borner la mémoire : 4 octets ×
     Hq × Tq × Tk, soit 1,6 Go pour 512 requêtes contre 32 768 clés à 24 têtes, d'où les paquets ; le noyau, lui,
     ne lit que la table (Tq × Hq × (N)) et les indices.
     Signature proposée pour F : attention(q, k, v, …, biais_table=None, biais_indices=None), table (Tq, Hq, N) f32,
     indices (Tq, Tk) i32 dans [0, N).

  2. situ et moe_situ   (vitesse seulement)
     Activation « situ » d'Inkling 2 (ggml : LLM_FFN_SITU de llama.cpp, écrite en opérations élémentaires) :
       situ(porte, haut) = β·tanh(porte/β) · σ(porte) · βl·tanh(haut/βl)     (β = situ_beta, βl = situ_linear_beta ;
                                                                            βl ≤ 0 : haut tel quel)
     et le bloc d'experts avec porte et haut FUSIONNÉS dans un seul tenseur (ffn_gate_up_exps : (E, 2F, D), les F
     premières lignes pour la porte, les F suivantes pour le haut), ce que F.moe ne prend pas encore (trois tenseurs
     séparés, activations silu / gelu / gelu_erf). Proposition pour F : moe(x, (porte_haut, bas), ids, poids,
     activation="situ", situ=(β, βl)) ; le repli passe par lin_id et des vues.

Ce qui reste dans l'architecture, parce que l'interface F suffit et qu'aucun backend n'y gagnerait beaucoup :
l'écrêtage L2 (l2_norm(eps = seuil, eps_dans_racine=False) · seuil, exactement ggml_l2_norm · seuil), le mélange en
profondeur des requêtes de résidu (deux matmul et un softmax), les prises dynamiques des convolutions courtes (vues,
mul, add), le plafonnement doux des logits (tanh) et la mise à l'échelle logarithmique des positions.

Chaque opération a trois formes :
  <nom>_np(…)        référence NumPy (float64), sur des np.ndarray : la spécification exécutable
  <nom>(F, …)        ce que l'architecture appelle : F.noyau("<nom>", repli)(…)
  _<nom>_repli(F, …) le repli avec les opérations actuelles de F
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

ELEMENTS_MASQUE = 1 << 24      # repli de attention_biais_indexe : au plus 16 M valeurs de masque à la fois (64 Mo)
VIDE = 1 << 30                 # position d'une case vide d'un cache circulaire : invisible (causale)


# ==================================================================================================================
# 1. Attention à biais indexé

def indices_relatifs(pos_q, pos_k, etendue: int) -> np.ndarray:
    """Indices de la table de biais relatifs (llama_kv_cache::set_input_relative_pos de llama.cpp) : la distance
    d = pos_q[i] − pos_k[j] si 0 ≤ d < etendue, sinon `etendue` (la colonne de bourrage, de biais nul). (Tq, Tk) int32."""
    d = np.asarray(pos_q, np.int64)[:, None] - np.asarray(pos_k, np.int64)[None, :]
    return np.where((d >= 0) & (d < etendue), d, etendue).astype(np.int32)


def attention_biais_indexe_np(q, k, v, table, indices, *, echelle: float, causale: bool = True,
                              fenetre: int | None = None, puits=None, pos_q=None, pos_k=None) -> np.ndarray:
    """
    Référence. q (Tq, Hq, D), k (Tk, Hkv, D), v (Tk, Hkv, Dv), table (Tq, Hq, N), indices (Tq, Tk) dans [0, N),
    puits (Hq,) ou None ; positions par défaut comme F.attention. → (Tq, Hq, Dv) float32.
      s[h, i, j] = echelle · q[i, h]·k[j, h // (Hq/Hkv)] + table[i, h, indices[i, j]]
      visible si causale : pos_k[j] ≤ pos_q[i] ; si fenetre W : pos_q[i] − pos_k[j] < W
      o[i, h] = Σ_j e^(s − m) v_j / (Σ_j e^(s − m) + e^(puits_h − m))
    """
    Q, K, Vv, B = (np.asarray(a, np.float64) for a in (q, k, v, table))
    I = np.asarray(indices, np.int64)
    Tq, Hq, _ = Q.shape
    Tk, Hkv, _ = K.shape
    pq = np.arange(Tk - Tq, Tk) if pos_q is None else np.asarray(pos_q, np.int64)
    pk = np.arange(Tk) if pos_k is None else np.asarray(pos_k, np.int64)
    kv = np.arange(Hq) // (Hq // Hkv)
    S = np.einsum("qhd,khd->hqk", Q, K[:, kv]) * echelle
    S = S + np.take_along_axis(B.transpose(1, 0, 2), np.broadcast_to(I, (Hq, Tq, Tk)), axis=-1)
    visible = np.ones((Tq, Tk), bool)
    if causale:
        visible &= pk[None, :] <= pq[:, None]
    if fenetre is not None:
        visible &= (pq[:, None] - pk[None, :]) < fenetre
    S = np.where(visible[None], S, -np.inf)
    m = S.max(axis=-1, keepdims=True)
    if puits is not None:
        P = np.asarray(puits, np.float64).reshape(Hq, 1, 1)
        m = np.maximum(m, P)
    m = np.where(np.isfinite(m), m, 0.0)
    E = np.exp(S - m)
    den = E.sum(axis=-1, keepdims=True) + (np.exp(P - m) if puits is not None else 0.0)
    O = np.einsum("hqk,khd->hqd", E, Vv[:, kv]) / np.where(den > 0, den, 1.0)
    return O.transpose(1, 0, 2).astype(np.float32)


def _attention_biais_indexe_repli(F, q, k, v, table, indices, *, echelle, causale=True, fenetre=None, puits=None,
                                  pos_q=None, pos_k=None):
    """Repli : le masque dense (Hq, Tq, Tk) = table[i, h, indices[i, j]], fabriqué par F.gather et passé à
    F.attention, par paquets de requêtes d'au plus ELEMENTS_MASQUE valeurs."""
    Tq, Hq, _ = F.forme(q)
    Tk = F.forme(k)[0]
    if pos_q is None:
        pos_q = F.entree(np.arange(Tk - Tq, Tk, dtype=np.int32))
    paquet = max(1, min(Tq, ELEMENTS_MASQUE // max(1, Hq * Tk)))
    sorties = []
    for a in range(0, Tq, paquet):
        b = min(Tq, a + paquet)
        n = b - a
        q_b, t_b, i_b, p_b = ((x if n == Tq else F.vue(x, 0, a, b)) for x in (q, table, indices, pos_q))
        t_h = F.contigu(F.permute(t_b, (1, 0, 2)))                               # (Hq, n, N)
        i_h = F.repeat(F.reshape(F.contigu(i_b), (1, n, Tk)), Hq, 0)              # (Hq, n, Tk)
        masque = F.gather(t_h, i_h)                                                # (Hq, n, Tk)
        sorties.append(F.attention(q_b if n == Tq else F.contigu(q_b), k, v, echelle=echelle, causale=causale,
                                   fenetre=fenetre, puits=puits, masque=masque, pos_q=p_b, pos_k=pos_k))
    return sorties[0] if len(sorties) == 1 else F.concat(sorties, 0)


def attention_biais_indexe(F, q, k, v, table, indices, *, echelle: float, causale: bool = True,
                           fenetre: int | None = None, puits=None, pos_q=None, pos_k=None):
    """Attention à biais indexé (voir l'en-tête et attention_biais_indexe_np). q, k, v comme F.attention ; table
    (Tq, Hq, N) f32 ; indices (Tq, Tk) i32 ; puits (Hq,) ou None. → (Tq, Hq, Dv) f32. Noyau F : « attention_biais_indexe »
    (ggml_flash_attn_ext + ggml_flash_attn_ext_add_indexed_bias)."""
    f = F.noyau("attention_biais_indexe", _attention_biais_indexe_repli)
    if f is _attention_biais_indexe_repli:
        return f(F, q, k, v, table, indices, echelle=echelle, causale=causale, fenetre=fenetre, puits=puits,
                 pos_q=pos_q, pos_k=pos_k)
    return f(q, k, v, table, indices, echelle=echelle, causale=causale, fenetre=fenetre, puits=puits, pos_q=pos_q,
             pos_k=pos_k)


# ==================================================================================================================
# 2. Activation situ et experts à porte et haut fusionnés

def situ_np(porte, haut, beta: float, beta_lineaire: float) -> np.ndarray:
    """situ(porte, haut) = β·tanh(porte/β) · σ(porte) · βl·tanh(haut/βl) (βl ≤ 0 : haut tel quel). float32."""
    g, u = np.asarray(porte, np.float64), np.asarray(haut, np.float64)
    a = beta * np.tanh(g / beta) * (0.5 * (1.0 + np.tanh(0.5 * g)))
    if beta_lineaire > 0:
        u = beta_lineaire * np.tanh(u / beta_lineaire)
    return (a * u).astype(np.float32)


def _situ_repli(F, porte, haut, beta, beta_lineaire):
    a = F.mul(F.scale(F.tanh(F.scale(porte, 1.0 / beta)), beta), F.sigmoid(porte))
    if beta_lineaire > 0:
        haut = F.scale(F.tanh(F.scale(haut, 1.0 / beta_lineaire)), beta_lineaire)
    return F.mul(a, haut)


def situ(F, porte, haut, beta: float, beta_lineaire: float):
    """Activation situ, formes égales → f32. Noyau F : « situ »."""
    f = F.noyau("situ", _situ_repli)
    return f(F, porte, haut, beta, beta_lineaire) if f is _situ_repli else f(porte, haut, beta, beta_lineaire)


def moe_situ_np(x, porte_haut, bas, ids, poids, beta: float, beta_lineaire: float) -> np.ndarray:
    """Référence. x (T, D) ; porte_haut (E, 2F, D) (porte : lignes 0…F−1, haut : F…2F−1) ; bas (E, D, F) ; ids (T, k) ;
    poids (T, k). y[t] = Σ_r poids[t, r] · bas_e · situ(porte_e · x_t, haut_e · x_t), e = ids[t, r]. float32."""
    X, GU, Dn, W = (np.asarray(a, np.float64) for a in (x, porte_haut, bas, poids))
    I = np.asarray(ids, np.int64)
    Fh = GU.shape[1] // 2
    Y = np.zeros((X.shape[0], X.shape[1]))
    for t in range(X.shape[0]):
        for r in range(I.shape[1]):
            e = I[t, r]
            gu = GU[e] @ X[t]
            Y[t] += W[t, r] * (Dn[e] @ situ_np(gu[:Fh], gu[Fh:], beta, beta_lineaire).astype(np.float64))
    return Y.astype(np.float32)


def _moe_situ_repli(F, x, porte_haut, bas, ids, poids, beta, beta_lineaire):
    T, D = F.forme(x)
    k = F.forme(ids)[1]
    Fh = F.forme(porte_haut)[1] // 2
    gu = F.lin_id(F.reshape(x, (T, 1, D)), porte_haut, ids)                      # (T, k, 2F)
    h = situ(F, F.contigu(F.vue(gu, 2, 0, Fh)), F.contigu(F.vue(gu, 2, Fh, 2 * Fh)), beta, beta_lineaire)
    y = F.lin_id(h, bas, ids)                                                      # (T, k, D)
    return F.sum(F.mul(y, F.reshape(poids, (T, k, 1))), axe=1)


def moe_situ(F, x, porte_haut, bas, ids, poids, beta: float, beta_lineaire: float):
    """Experts routés à porte et haut fusionnés, activation situ (voir moe_situ_np). Noyau F : « moe_situ »."""
    f = F.noyau("moe_situ", _moe_situ_repli)
    if f is _moe_situ_repli:
        return f(F, x, porte_haut, bas, ids, poids, beta, beta_lineaire)
    return f(x, porte_haut, bas, ids, poids, beta, beta_lineaire)


# ==================================================================================================================
# Petites aides de référence, partagées avec les tests

def ecreter_np(x, echelle, seuil: float) -> np.ndarray:
    """Écrêtage L2 d'Inkling 2 (clip de llama.cpp) : x ⊙ échelle, puis chaque vecteur du dernier axe ramené à une norme
    d'au plus `seuil` : seuil · x / max(|x|, seuil)."""
    X = np.asarray(x, np.float64)
    if echelle is not None:
        X = X * np.asarray(echelle, np.float64)
    n = np.sqrt((X * X).sum(axis=-1, keepdims=True))
    return X * (seuil / np.maximum(n, seuil))


def tau_np(positions: Sequence[int], plancher: int, alpha: float) -> np.ndarray:
    """Mise à l'échelle logarithmique des couches à attention complète : 1 + α·log(max(1, (p + 1)/plancher))."""
    p = np.asarray(positions, np.float64)
    return 1.0 + alpha * np.log(np.maximum(1.0, (p + 1.0) / plancher))


__all__ = ["ELEMENTS_MASQUE", "VIDE", "attention_biais_indexe", "attention_biais_indexe_np", "ecreter_np",
           "indices_relatifs", "moe_situ", "moe_situ_np", "situ", "situ_np", "tau_np"]
