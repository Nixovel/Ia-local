# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Bloc d'attention complète « QSA » de Qwen3.8-Flash-Next (couches 3, 7, 11, …, 47) : docs/attention.md §5.

  CacheQSA.nouveau()     caches d'une couche pour une séquence (K, V, clés brutes et clés de blocs de l'indexeur)
  qsa(x, p, cache)       x (T, 2560) float32 aux positions cache.longueur … cache.longueur + T − 1 → (T, 2560) float32

Pour chaque jeton à la position p :
  1. attn_q donne, par tête, 512 sorties consécutives [q (256) | porte (256)] ; attn_k et attn_v, 2 têtes kv de 256.
  2. RMSNorm de q et k par tête (gains attn_q_norm, attn_k_norm), puis RoPE NEOX (paires (i, i+32)) sur les 64
     premières dimensions, base 1e7, position absolue p. v n'est ni normé ni tourné.
  3. K et V vont au cache, la clé brute de l'indexeur (indexer.k_proj · x, 128, float32) aussi, dès le premier jeton.
  4. Positions vues : toutes (attention causale dense) tant que le jeton voit au plus BLOCS_MAX blocs complets de 4
     jetons, soit p ≤ 4·BLOCS_MAX + 2 = 2050. Au-delà, l'indexeur garde les BLOCS_MAX meilleurs blocs plus la queue
     incomplète (0 à 3 jetons) ; le bloc courant n'est pas forcé.
  5. Attention GQA (tête h → kv h // 12), échelle 1/16, porte sigmoïde élément par élément, puis attn_output.

Indexeur, en float32 de bout en bout (poids compris) :
  clé du bloc b = RoPE(RMSNorm(moyenne des 4 clés brutes) · indexer.k_norm, position 4b), calculée paresseusement
                  (seulement quand l'indexeur sert, pour tous les blocs complets en attente) ;
  requêtes      = RoPE(RMSNorm(indexer.q_proj · x, par tête de 128) · indexer.q_norm, position p), 4 têtes ;
  score du bloc = Σ_h ReLU(q_h · K_bloc) / √128 ; égalités départagées par indice de bloc croissant (comme Strata).

Vitesse : mx.fast.rms_norm, mx.fast.rope, mx.fast.scaled_dot_product_attention (GQA sans répéter K/V, masque
« causal » ou booléen ; morceaux de lignes bornés par ELEMENTS_SCORES, évalués un à un).
Le cache est pré-alloué par paliers de PAS jetons et écrit par tranches : rien n'est recopié
à chaque jeton. Pour un seul jeton, les 12 têtes q d'un groupe passent comme 12 requêtes de leur tête kv (K et V lus
une fois). En génération au-delà de 2050, on rassemble (mx.take) les ≤ 2051 positions retenues au lieu de parcourir
tout le cache ; en lecture de prompt, masque booléen par ligne, calculé par morceaux de lignes pour borner la mémoire
des scores. La porte de sortie est un noyau compilé (mx.compile, sans forme figée).

Images (vision de Flash-Next, docs/multiplateforme.md, lot V1 bis) : la RoPE est en fait la M-RoPE ENTRELACÉE de
Qwen3-VL (rope.dimension_sections = SECTIONS = [11, 11, 10, 0], IMROPE de ggml, recomposition_frequencies de
transformers) : la paire i tourne avec la composante i mod 3 de la position (t, h, w). Pour du texte, t = h = w : c'est
la RoPE ci-dessus. qsa(…, rope=table) reçoit alors la table (3, ≥ n) des positions (t, h, w) de TOUS les jetons de la
séquence (modele.Etat.rope, remplie avant la passe ; architectures/qwen35.positions_images) :
  - requêtes et clés de l'attention, requêtes de l'indexeur : la position 3D de chaque jeton. Une passe de texte
    (t = h = w, positions consécutives, décalées par les images d'avant) garde mx.fast.rope à sa première position ;
    une passe qui contient des jetons d'image passe par _rope_3d (angles en float64 sur l'hôte, cos et sin en float32) ;
  - clé du bloc b de l'indexeur : la position 3D de son PREMIER jeton, 4b (group_starts de Qwen4ExpTextQSAIndexer
    dans transformers) ; d'où la table complète, car ces clés sont calculées paresseusement, longtemps après.
rope=None (texte seul depuis le début de la séquence) : le calcul d'avant, inchangé.
"""
from __future__ import annotations

import math
import weakref

import mlx.core as mx
import numpy as np

from .. import lignes_exactes

# Constantes du modèle (docs/attention.md §5.2)
TETES_Q, TETES_KV, DIM_TETE = 24, 2, 256
ECHELLE = DIM_TETE ** -0.5                   # 1/16
DIMS_ROPE, BASE_ROPE = 64, 1e7
EPS = 1e-6
TETES_IDX, DIM_IDX = 4, 128
BLOC = 4                                      # jetons par bloc de l'indexeur (compress_ratios)

# Réglages (modifiables, par exemple par les tests)
BLOCS_MAX = 512                               # budget de l'indexeur : 512 blocs = 2048 jetons (indexer.top_k)
PAS = 1024                                    # palier de pré-allocation du cache, en jetons (multiple de BLOC)
DTYPE_KV = mx.float16                         # K et V en cache (docs/attention.md §5.9)
ELEMENTS_SCORES = 1 << 22                     # lignes × blocs au plus par morceau de scores (lecture de prompt) ;
                                              # avec un masque booléen et des têtes de 256, MLX calcule aussi les
                                              # scores de l'attention en entier : 24 × lignes × positions, soit
                                              # ≈ 400 M éléments (0,68 Gio mesurés) par morceau au-delà de 16 000
                                              # positions. Les morceaux sont donc évalués UN À UN (décembre 2026 : à
                                              # 100 000 jetons, les 6 à 7 morceaux d'un passage de 1 024 lignes,
                                              # évalués ensemble, dépassaient la mémoire de la puce : Metal
                                              # « Insufficient Memory », empreinte 25,5 Gio). Même découpage, mêmes
                                              # nombres qu'avant.


# Porte de sortie o · sigmoid(porte), fusionnée en un seul noyau (2,5× plus rapide à T = 2048) ; sans forme figée,
# donc sans recompilation quand T change.
_porte = mx.compile(lambda o, porte: o.astype(mx.float32) * mx.sigmoid(porte), shapeless=True)


def _rope(u: mx.array, offset: int, scale: float = 1.0) -> mx.array:
    """RoPE NEOX sur les DIMS_ROPE premières dimensions ; positions (offset + i) · scale le long de l'avant-dernier axe."""
    return mx.fast.rope(u, DIMS_ROPE, traditional=False, base=BASE_ROPE, scale=scale, offset=offset)


# M-RoPE entrelacée (images, voir l'en-tête)
SECTIONS = (11, 11, 10, 0)                    # rope.dimension_sections de Flash-Next (vérifié par architectures/qwen4exp)


def flux_des_paires(sections=SECTIONS, paires: int = DIMS_ROPE // 2) -> np.ndarray:
    """Composante de la position qui fait tourner chaque paire i (0 = t, 1 = h, 2 = w, 3 = e), règle entrelacée de
    ggml (IMROPE) et de transformers : h si i mod 3 = 1 et i < 3·s1, w si i mod 3 = 2 et i < 3·s2, t si i mod 3 = 0 et
    i < 3·s0, sinon e. Avec [11, 11, 10, 0] et 32 paires : toujours i mod 3."""
    s0, s1, s2 = (int(s) for s in tuple(sections)[:3])
    flux = [1 if i % 3 == 1 and i < 3 * s1 else 2 if i % 3 == 2 and i < 3 * s2 else 0 if i % 3 == 0 and i < 3 * s0
            else 3 for i in range(paires)]
    return np.array(flux, dtype=np.int64)


_FLUX = flux_des_paires()
_FREQUENCES = BASE_ROPE ** (-2.0 * np.arange(DIMS_ROPE // 2, dtype=np.float64) / DIMS_ROPE)   # θ_i, en float64


def _rope_3d(u: mx.array, pos: np.ndarray) -> mx.array:
    """M-RoPE entrelacée sur les DIMS_ROPE premières dimensions, même appariement NEOX (i, i + 32) que _rope : pos (3, T)
    entiers, les composantes (t, h, w) de chaque jeton, T étant l'avant-dernier axe de u ; e = 0. Rend du float32.
    Pour t = h = w, c'est _rope (aux arrondis des angles près : ici en float64 sur l'hôte)."""
    pos = np.asarray(pos, dtype=np.float64).reshape(3, -1)
    p = np.concatenate([pos, np.zeros((1, pos.shape[1]))])              # composante e : toujours 0
    angles = p[_FLUX].T * _FREQUENCES                                    # (T, 32)
    c = mx.array(np.cos(angles).astype(np.float32))
    s = mx.array(np.sin(angles).astype(np.float32))
    m = DIMS_ROPE // 2
    a, b = u[..., :m].astype(mx.float32), u[..., m:DIMS_ROPE].astype(mx.float32)
    return mx.concatenate([a * c - b * s, b * c + a * s, u[..., DIMS_ROPE:].astype(mx.float32)], axis=-1)


def debut_texte(pos: np.ndarray) -> int | None:
    """Première position si les jetons pos (3, T) sont du texte (t = h = w, positions consécutives), sinon None."""
    t = pos[0]
    if (pos[1] == t).all() and (pos[2] == t).all() and (t.size < 2 or (np.diff(t) == 1).all()):
        return int(t[0])
    return None


def _rotation(rope: np.ndarray | None, p0: int, T: int):
    """La RoPE des T jetons aux places p0 … p0 + T − 1 (tableaux (…, T, D)) : sans table, _rope à p0 ; pour une passe
    de texte, _rope à sa première position (décalée par les images d'avant) ; sinon _rope_3d (voir l'en-tête)."""
    if rope is None:
        return lambda u: _rope(u, p0)
    pos = rope[:, p0 : p0 + T]
    debut = debut_texte(pos)
    if debut is not None:
        return lambda u: _rope(u, debut)
    return lambda u: _rope_3d(u, pos)


def _agrandir(a: mx.array | None, utile: int, cap: int, axe: int, forme: tuple, dtype) -> mx.array:
    """Tableau de capacité `cap` le long de `axe` qui reprend les `utile` premières entrées de `a` (zéros ensuite)."""
    forme = list(forme)
    if a is None or utile == 0:
        forme[axe] = cap
        return mx.zeros(forme, dtype)
    forme[axe] = cap - utile
    debut = a[(slice(None),) * axe + (slice(0, utile),)]
    return mx.concatenate([debut, mx.zeros(forme, dtype)], axis=axe)


class CacheQSA:
    """
    Caches d'une couche QSA pour une séquence. Les tableaux sont pré-alloués (capacité ≥ longueur) ; seules les
    `longueur` premières positions et les `n_blocs` premières clés de blocs ont un sens.
    `longueur` (jetons déjà dans le cache = position du prochain jeton) peut être diminuée pour revenir en arrière
    (jetons MTP refusés, conversation reprise plus tôt) : les clés des blocs qui ne sont plus complets sont oubliées.
    """

    def __init__(self) -> None:
        self.n_blocs = 0                      # clés de blocs déjà calculées
        self._longueur = 0
        self.K: mx.array | None = None        # (1, 2, capacité, 256) DTYPE_KV : k normé et tourné
        self.V: mx.array | None = None        # (1, 2, capacité, 256) DTYPE_KV
        self.k_brut: mx.array | None = None   # (capacité, 128) float32 : indexer.k_proj · x, sans norme ni RoPE
        self.K_blocs: mx.array | None = None  # (capacité / 4, 128) float32 : clés de blocs (norme, RoPE à 4b)

    @property
    def longueur(self) -> int:
        return self._longueur

    @longueur.setter
    def longueur(self, n: int) -> None:
        self._longueur = n
        self.n_blocs = min(self.n_blocs, n // BLOC)

    @staticmethod
    def nouveau() -> "CacheQSA":
        return CacheQSA()

    @property
    def capacite(self) -> int:
        return 0 if self.K is None else self.K.shape[2]

    def copie(self) -> "CacheQSA":
        """Copie indépendante (branche de génération, retour arrière, cache de conversation)."""
        c = CacheQSA()
        c._longueur, c.n_blocs = self._longueur, self.n_blocs
        if self.K is not None:
            # De nouveaux objets mx.array : l'écriture par tranche de l'un (qui remplace son contenu) ne touche
            # jamais l'autre. Les données restent partagées jusqu'à la première écriture, qui copie alors.
            c.K, c.V, c.k_brut, c.K_blocs = (mx.array(a) for a in (self.K, self.V, self.k_brut, self.K_blocs))
        return c

    def _reserver(self, T: int) -> None:
        """Garantit la place pour T jetons de plus : agrandit par paliers de PAS jetons en ne recopiant que l'utile."""
        besoin = self.longueur + T
        if besoin <= self.capacite:
            return
        if PAS % BLOC:
            raise ValueError(f"PAS ({PAS}) doit être un multiple de {BLOC}")
        cap = -(-besoin // PAS) * PAS
        n = self.longueur
        self.K = _agrandir(self.K, n, cap, 2, (1, TETES_KV, 0, DIM_TETE), DTYPE_KV)
        self.V = _agrandir(self.V, n, cap, 2, (1, TETES_KV, 0, DIM_TETE), DTYPE_KV)
        self.k_brut = _agrandir(self.k_brut, n, cap, 0, (0, DIM_IDX), mx.float32)
        self.K_blocs = _agrandir(self.K_blocs, self.n_blocs, cap // BLOC, 0, (0, DIM_IDX), mx.float32)

    def _maj_cles_blocs(self, gain: mx.array, rope: np.ndarray | None = None) -> None:
        """Calcule les clés des blocs complets pas encore faites : moyenne → RMSNorm · gain → RoPE à la position de
        leur premier jeton, 4b (rope : table (3, ≥ longueur) des positions M-RoPE de la séquence, voir l'en-tête)."""
        nb, b0 = self.longueur // BLOC, self.n_blocs
        if nb <= b0:
            return
        moyenne = self.k_brut[b0 * BLOC : nb * BLOC].reshape(nb - b0, BLOC, DIM_IDX).mean(axis=1)
        cles = mx.fast.rms_norm(moyenne, gain, EPS)
        if rope is None:
            self.K_blocs[b0:nb] = _rope(cles[None], b0, scale=float(BLOC))[0]   # positions (b0 + i) · 4
        else:
            self.K_blocs[b0:nb] = _rope_3d(cles[None], rope[:, b0 * BLOC : nb * BLOC : BLOC])[0]
        self.n_blocs = nb


# Poids de l'indexeur en float32, une copie par Lineaire (BF16 dans le fichier, float16 dans Lineaire).
_POIDS_F32: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _lin_f32(lin, x: mx.array) -> mx.array:
    """y = lin(x) entièrement en float32 (l'indexeur y est sensible : la frontière du top-k). Vérification MTP
    (lignes_exactes.mode_exact) : chaque ligne comme seule (noyau d'une ligne de MLX)."""
    if getattr(lin, "W", None) is not None and lin.W.dtype == mx.float32:   # déjà en float32 (poids.EN_FLOAT32)
        W = lin.W
    else:
        W = _POIDS_F32.get(lin)
        if W is None:
            W = lin.dense()
            mx.eval(W)
            _POIDS_F32[lin] = W
    if lignes_exactes.actif(x.shape[0]):
        return lignes_exactes.gemv(x, W)
    return x @ W.T


def _requetes_indexeur(x: mx.array, p: dict, p0: int, tourner=None) -> mx.array:
    """Requêtes de l'indexeur des T jetons (positions p0 …) : (T, 4, 128) float32, normées et tournées (tourner : la
    rotation de la passe, _rotation ; None : RoPE à p0)."""
    T = x.shape[0]
    qi = mx.fast.rms_norm(_lin_f32(p["indexer.q_proj"], x).reshape(T, TETES_IDX, DIM_IDX), p["indexer.q_norm"], EPS)
    tourner = tourner if tourner is not None else (lambda u: _rope(u, p0))
    return tourner(qi.transpose(1, 0, 2)).transpose(1, 0, 2)


def _scores(qi: mx.array, K_blocs: mx.array) -> mx.array:
    """qi (R, 4, 128), K_blocs (nb, 128) → (R, nb) = Σ_h ReLU(qi_h · K_bloc) / √128 (ReLU par tête, puis somme)."""
    return mx.maximum(qi @ K_blocs.T, 0.0).sum(axis=1) / math.sqrt(DIM_IDX)


def _blocs_retenus(scores: mx.array, visibles: mx.array | None, budget: int) -> mx.array:
    """
    Masque (R, nb) des blocs retenus : les `budget` meilleurs scores parmi les blocs visibles de chaque ligne (tous
    si la ligne en voit moins), égalités départagées par indice croissant. scores ≥ 0 ; visibles : booléen ou None.
    """
    nb = scores.shape[-1]
    if nb <= budget:
        return mx.ones(scores.shape, dtype=mx.bool_) if visibles is None else visibles
    s = scores if visibles is None else mx.where(visibles, scores, -1.0)   # −1 : sous tout score visible
    seuil = -mx.partition(-s, budget - 1, axis=-1)[:, budget - 1 : budget]   # budget-ième plus grand score
    dessus = s > seuil
    egaux = s == seuil
    reste = budget - dessus.astype(mx.int32).sum(axis=-1, keepdims=True)
    retenus = dessus | (egaux & (mx.cumsum(egaux.astype(mx.int32), axis=-1) <= reste))
    return retenus if visibles is None else retenus & visibles


def _positions_generation(qi: mx.array, K_blocs: mx.array, n: int, budget: int) -> mx.array:
    """Un jeton à la position n − 1 (n // 4 > budget) : indices des 4·budget + (n % 4) positions vues."""
    nb = K_blocs.shape[0]
    retenus = _blocs_retenus(_scores(qi, K_blocs), None, budget)[0]           # exactement `budget` vrais
    blocs = mx.argpartition((~retenus).astype(mx.int32), budget - 1)[:budget].astype(mx.int32)
    pos = (blocs[:, None] * BLOC + mx.arange(BLOC, dtype=mx.int32)[None, :]).reshape(-1)
    if n > nb * BLOC:                                                          # queue incomplète, toujours vue
        pos = mx.concatenate([pos, mx.arange(nb * BLOC, n, dtype=mx.int32)])
    return pos


def _attention_un_jeton(q: mx.array, K: mx.array, V: mx.array) -> mx.array:
    """Un seul jeton : les 12 têtes q d'un groupe passent comme 12 requêtes de leur tête kv (tête h → kv h // 12).
    Même résultat, mais K et V ne sont lus qu'une fois par tête kv : 0,05 ms au lieu de 0,11 à 2 000 jetons."""
    H = q.shape[1]                                   # têtes q (Flash-Next 24, Qwen4-35B-A3B 16)
    o = mx.fast.scaled_dot_product_attention(q.reshape(1, TETES_KV, H // TETES_KV, DIM_TETE), K, V, scale=ECHELLE)
    return o.reshape(1, H, 1, DIM_TETE)


def _attention_prompt_clairsemee(q, K, V, qi, K_blocs, p0: int, budget: int, traces) -> mx.array:
    """Plusieurs jetons dont certains dépassent le budget : masque booléen (lignes × cache), par morceaux de lignes."""
    T, n, nb = q.shape[2], K.shape[2], K_blocs.shape[0]
    pos = p0 + mx.arange(T)                     # position de chaque ligne
    n_c = (pos + 1) // BLOC                     # blocs complets visibles par ligne
    colonnes, blocs = mx.arange(n), mx.arange(nb)
    pas_lignes = max(1, ELEMENTS_SCORES // nb)
    un_a_un = pas_lignes < T                    # plusieurs morceaux : chacun évalué avant le suivant (mémoire bornée)
    sorties, masques = [], []
    for r0 in range(0, T, pas_lignes):
        r1 = min(T, r0 + pas_lignes)
        visibles = blocs[None, :] < n_c[r0:r1, None]
        retenus = _blocs_retenus(_scores(qi[r0:r1], K_blocs), visibles, budget)
        masque = mx.repeat(retenus, BLOC, axis=1)                             # bloc → ses 4 jetons
        if n > nb * BLOC:
            masque = mx.concatenate([masque, mx.zeros((r1 - r0, n - nb * BLOC), dtype=mx.bool_)], axis=1)
        queue = (colonnes[None, :] >= BLOC * n_c[r0:r1, None]) & (colonnes[None, :] <= pos[r0:r1, None])
        masque = masque | queue
        if traces is not None:
            masques.append(masque)
        sorties.append(mx.fast.scaled_dot_product_attention(q[:, :, r0:r1], K, V, scale=ECHELLE, mask=masque))
        if un_a_un:
            mx.eval(sorties[-1])
    if traces is not None:
        traces.append(mx.concatenate(masques, axis=0))
    return sorties[0] if len(sorties) == 1 else mx.concatenate(sorties, axis=2)


def qsa(x: mx.array, p: dict, cache: CacheQSA, *, blocs_max: int | None = None, traces: list | None = None,
        rope: np.ndarray | None = None) -> mx.array:
    """x : (T, 2560) float32, jetons aux positions cache.longueur … cache.longueur + T − 1 ;
    p = Poids(modele).couche(l) pour l = 3, 7, …, 47 (clés : "attn_q", "attn_k", "attn_v", "attn_output",
    "indexer.q_proj", "indexer.k_proj" → Lineaire ; "attn_q_norm", "attn_k_norm", "indexer.q_norm",
    "indexer.k_norm" → mx.array float32). Met à jour le cache et renvoie (T, 2560) float32.

    blocs_max : budget de l'indexeur en blocs (BLOCS_MAX par défaut) ;
    traces    : si c'est une liste, on y ajoute le masque booléen (T, n) des positions vues par chaque jeton (tests) ;
    rope      : None (texte seul : position = place), ou la table (3, ≥ n) entière des positions M-RoPE (t, h, w) de
                la séquence, ces T jetons compris (images : voir l'en-tête).
    """
    budget = BLOCS_MAX if blocs_max is None else blocs_max
    T = x.shape[0]
    x, q, porte, p0, n, tourner = _projeter_ecrire(x, p, cache, rope)

    # 5. Positions vues et 6. attention GQA (24 têtes q sur 2 têtes kv, sans répétition)
    if lignes_exactes.actif(T):
        # Vérification MTP : chaque ligne exactement comme le jeton seul qu'elle remplace (_attention_lignes)
        o = _attention_lignes(x, q, p, cache, p0, budget, rope, tourner, traces)
    elif n // BLOC <= budget:
        # Chaque ligne voit au plus `budget` blocs complets : l'indexeur les garde tous, c'est l'attention dense.
        if T == 1:
            o = _attention_un_jeton(q, cache.K[:, :, :n], cache.V[:, :, :n])
        else:
            o = mx.fast.scaled_dot_product_attention(q, cache.K[:, :, :n], cache.V[:, :, :n], scale=ECHELLE,
                                                     mask="causal")
        if traces is not None:
            traces.append(mx.arange(n)[None, :] <= (p0 + mx.arange(T))[:, None])
    else:
        cache._maj_cles_blocs(p["indexer.k_norm"], rope)
        qi = _requetes_indexeur(x, p, p0, tourner)
        K_blocs = cache.K_blocs[: n // BLOC]
        if T == 1:
            pos = _positions_generation(qi, K_blocs, n, budget)
            o = _attention_un_jeton(q, mx.take(cache.K, pos, axis=2), mx.take(cache.V, pos, axis=2))
            if traces is not None:
                vus = mx.zeros((n,), dtype=mx.bool_)
                vus[pos] = True
                traces.append(vus[None, :])
        else:
            o = _attention_prompt_clairsemee(q, cache.K[:, :, :n], cache.V[:, :, :n], qi, K_blocs, p0, budget, traces)

    # 7. Porte de sortie sigmoïde (élément par élément), puis projection 6144 → 2560
    o = _porte(o[0].transpose(1, 0, 2), porte).reshape(T, -1)              # (T, H, 256) → (T, H·256)
    return p["attn_output"](o).astype(mx.float32)


def _projeter_ecrire(x: mx.array, p: dict, cache: CacheQSA, rope: np.ndarray | None, requetes: bool = True):
    """Étapes 1 à 4 de qsa : projections, normes, RoPE, écriture de K, V et des clés brutes au cache. Rend (x float32,
    q (1, 24, T, 256) en DTYPE_KV, porte (T, 24, 256), p0, n, rotation) ; requetes=False (cache de la tête MTP) : ni
    q ni porte (None), seulement l'écriture."""
    T = x.shape[0]
    p0 = cache.longueur
    n = p0 + T
    x = x.astype(mx.float32)
    tourner = _rotation(rope, p0, T)

    # 1. Projections ; attn_q : par tête [q (256) | porte (256)]
    q = porte = None
    if requetes:
        qg = p["attn_q"](x).reshape(T, -1, 2, DIM_TETE)                       # têtes q : la forme de attn_q
        q, porte = qg[:, :, 0, :], qg[:, :, 1, :]
    k = p["attn_k"](x).reshape(T, TETES_KV, DIM_TETE)
    v = p["attn_v"](x).reshape(T, TETES_KV, DIM_TETE)
    k_brut = _lin_f32(p["indexer.k_proj"], x)                                  # (T, 128), stockée dès le début

    # 2. RMSNorm par tête avant la RoPE ; 3. RoPE aux positions p0 … n − 1. Disposition (1, têtes, T, 256).
    if requetes:
        q = tourner(mx.fast.rms_norm(q, p["attn_q_norm"], EPS).transpose(1, 0, 2)[None])
    k = tourner(mx.fast.rms_norm(k, p["attn_k_norm"], EPS).transpose(1, 0, 2)[None])
    v = v.transpose(1, 0, 2)[None]

    # 4. Cache (écriture par tranche dans le tableau pré-alloué)
    cache._reserver(T)
    cache.K[:, :, p0:n, :] = k.astype(DTYPE_KV)
    cache.V[:, :, p0:n, :] = v.astype(DTYPE_KV)
    cache.k_brut[p0:n] = k_brut
    cache.longueur = n
    if requetes:
        q = q.astype(DTYPE_KV)
    return x, q, porte, p0, n, tourner


def ecrire_kv(x: mx.array, p: dict, cache: CacheQSA, rope: np.ndarray | None = None) -> None:
    """Les T lignes suivantes du cache (K, V, clés brutes de l'indexeur) pour les entrées x (T, 2560), sans calculer
    l'attention : lignes du cache de la tête MTP (architectures/qwen4exp_mtp.py), qui ne servent qu'à ses brouillons."""
    _projeter_ecrire(x, p, cache, rope, requetes=False)


def _attention_lignes(x, q, p, cache: CacheQSA, p0: int, budget: int, rope, tourner, traces) -> mx.array:
    """Vérification MTP (lignes_exactes.mode_exact) : l'attention des T lignes (positions p0 … p0 + T − 1), chacune
    calculée EXACTEMENT comme qsa la calcule pour un jeton seul à sa position : les mêmes noyaux, sur les mêmes
    tranches du cache (les lignes suivantes, déjà écrites, restent hors de la tranche). Les clés de blocs de l'indexeur
    sont mises à jour ligne après ligne, comme jeton après jeton (même découpage des calculs). → (1, 24, T, 256)."""
    T = q.shape[2]
    n_final = cache.longueur
    qi = None
    sorties = []
    try:
        for t in range(T):
            n = p0 + t + 1
            q1 = q[:, :, t : t + 1]
            if n // BLOC <= budget:
                sorties.append(_attention_un_jeton(q1, cache.K[:, :, :n], cache.V[:, :, :n]))
                if traces is not None:
                    traces.append(mx.arange(n_final)[None, :] < n)
                continue
            cache._longueur = n                         # l'état qu'aurait le cache après ce jeton seul
            cache._maj_cles_blocs(p["indexer.k_norm"], rope)
            if qi is None:
                qi = _requetes_indexeur(x, p, p0, tourner)                     # (T, 4, 128), ligne par ligne exacte
            pos = _positions_generation(qi[t : t + 1], cache.K_blocs[: n // BLOC], n, budget)
            sorties.append(_attention_un_jeton(q1, mx.take(cache.K, pos, axis=2), mx.take(cache.V, pos, axis=2)))
            if traces is not None:
                vus = mx.zeros((n_final,), dtype=mx.bool_)
                vus[pos] = True
                traces.append(vus[None, :])
    finally:
        cache._longueur = n_final
    if traces is not None and T > 1:
        traces[-T:] = [mx.concatenate(traces[-T:], axis=0)]
    return mx.concatenate(sorties, axis=2)
