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
« causal » ou booléen). Le cache est pré-alloué par paliers de PAS jetons et écrit par tranches : rien n'est recopié
à chaque jeton. Pour un seul jeton, les 12 têtes q d'un groupe passent comme 12 requêtes de leur tête kv (K et V lus
une fois). En génération au-delà de 2050, on rassemble (mx.take) les ≤ 2051 positions retenues au lieu de parcourir
tout le cache ; en lecture de prompt, masque booléen par ligne, calculé par morceaux de lignes pour borner la mémoire
des scores. La porte de sortie est un noyau compilé (mx.compile, sans forme figée).
"""
from __future__ import annotations

import math
import weakref

import mlx.core as mx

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
ELEMENTS_SCORES = 1 << 22                     # lignes × blocs au plus par morceau de scores (lecture de prompt)


# Porte de sortie o · sigmoid(porte), fusionnée en un seul noyau (2,5× plus rapide à T = 2048) ; sans forme figée,
# donc sans recompilation quand T change.
_porte = mx.compile(lambda o, porte: o.astype(mx.float32) * mx.sigmoid(porte), shapeless=True)


def _rope(u: mx.array, offset: int, scale: float = 1.0) -> mx.array:
    """RoPE NEOX sur les DIMS_ROPE premières dimensions ; positions (offset + i) · scale le long de l'avant-dernier axe."""
    return mx.fast.rope(u, DIMS_ROPE, traditional=False, base=BASE_ROPE, scale=scale, offset=offset)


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

    def _maj_cles_blocs(self, gain: mx.array) -> None:
        """Calcule les clés des blocs complets pas encore faites : moyenne → RMSNorm · gain → RoPE à la position 4b."""
        nb, b0 = self.longueur // BLOC, self.n_blocs
        if nb <= b0:
            return
        moyenne = self.k_brut[b0 * BLOC : nb * BLOC].reshape(nb - b0, BLOC, DIM_IDX).mean(axis=1)
        cles = mx.fast.rms_norm(moyenne, gain, EPS)
        self.K_blocs[b0:nb] = _rope(cles[None], b0, scale=float(BLOC))[0]       # positions (b0 + i) · 4
        self.n_blocs = nb


# Poids de l'indexeur en float32, une copie par Lineaire (BF16 dans le fichier, float16 dans Lineaire).
_POIDS_F32: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _lin_f32(lin, x: mx.array) -> mx.array:
    """y = lin(x) entièrement en float32 (l'indexeur y est sensible : la frontière du top-k)."""
    if getattr(lin, "W", None) is not None and lin.W.dtype == mx.float32:   # déjà en float32 (poids.EN_FLOAT32)
        return x @ lin.W.T
    W = _POIDS_F32.get(lin)
    if W is None:
        W = lin.dense()
        mx.eval(W)
        _POIDS_F32[lin] = W
    return x @ W.T


def _requetes_indexeur(x: mx.array, p: dict, p0: int) -> mx.array:
    """Requêtes de l'indexeur des T jetons (positions p0 …) : (T, 4, 128) float32, normées et tournées."""
    T = x.shape[0]
    qi = mx.fast.rms_norm(_lin_f32(p["indexer.q_proj"], x).reshape(T, TETES_IDX, DIM_IDX), p["indexer.q_norm"], EPS)
    return _rope(qi.transpose(1, 0, 2), p0).transpose(1, 0, 2)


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
    o = mx.fast.scaled_dot_product_attention(q.reshape(1, TETES_KV, TETES_Q // TETES_KV, DIM_TETE), K, V, scale=ECHELLE)
    return o.reshape(1, TETES_Q, 1, DIM_TETE)


def _attention_prompt_clairsemee(q, K, V, qi, K_blocs, p0: int, budget: int, traces) -> mx.array:
    """Plusieurs jetons dont certains dépassent le budget : masque booléen (lignes × cache), par morceaux de lignes."""
    T, n, nb = q.shape[2], K.shape[2], K_blocs.shape[0]
    pos = p0 + mx.arange(T)                     # position de chaque ligne
    n_c = (pos + 1) // BLOC                     # blocs complets visibles par ligne
    colonnes, blocs = mx.arange(n), mx.arange(nb)
    pas_lignes = max(1, ELEMENTS_SCORES // nb)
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
    if traces is not None:
        traces.append(mx.concatenate(masques, axis=0))
    return sorties[0] if len(sorties) == 1 else mx.concatenate(sorties, axis=2)


def qsa(x: mx.array, p: dict, cache: CacheQSA, *, blocs_max: int | None = None, traces: list | None = None) -> mx.array:
    """x : (T, 2560) float32, jetons aux positions cache.longueur … cache.longueur + T − 1 ;
    p = Poids(modele).couche(l) pour l = 3, 7, …, 47 (clés : "attn_q", "attn_k", "attn_v", "attn_output",
    "indexer.q_proj", "indexer.k_proj" → Lineaire ; "attn_q_norm", "attn_k_norm", "indexer.q_norm",
    "indexer.k_norm" → mx.array float32). Met à jour le cache et renvoie (T, 2560) float32.

    blocs_max : budget de l'indexeur en blocs (BLOCS_MAX par défaut) ;
    traces    : si c'est une liste, on y ajoute le masque booléen (T, n) des positions vues par chaque jeton (tests).
    """
    budget = BLOCS_MAX if blocs_max is None else blocs_max
    T = x.shape[0]
    p0 = cache.longueur
    n = p0 + T
    x = x.astype(mx.float32)

    # 1. Projections ; attn_q : par tête [q (256) | porte (256)]
    qg = p["attn_q"](x).reshape(T, TETES_Q, 2, DIM_TETE)
    q, porte = qg[:, :, 0, :], qg[:, :, 1, :]
    k = p["attn_k"](x).reshape(T, TETES_KV, DIM_TETE)
    v = p["attn_v"](x).reshape(T, TETES_KV, DIM_TETE)
    k_brut = _lin_f32(p["indexer.k_proj"], x)                                  # (T, 128), stockée dès le début

    # 2. RMSNorm par tête avant la RoPE ; 3. RoPE aux positions p0 … n − 1. Disposition (1, têtes, T, 256).
    q = _rope(mx.fast.rms_norm(q, p["attn_q_norm"], EPS).transpose(1, 0, 2)[None], p0)
    k = _rope(mx.fast.rms_norm(k, p["attn_k_norm"], EPS).transpose(1, 0, 2)[None], p0)
    v = v.transpose(1, 0, 2)[None]

    # 4. Cache (écriture par tranche dans le tableau pré-alloué)
    cache._reserver(T)
    cache.K[:, :, p0:n, :] = k.astype(DTYPE_KV)
    cache.V[:, :, p0:n, :] = v.astype(DTYPE_KV)
    cache.k_brut[p0:n] = k_brut
    cache.longueur = n
    q = q.astype(DTYPE_KV)

    # 5. Positions vues et 6. attention GQA (24 têtes q sur 2 têtes kv, sans répétition)
    if n // BLOC <= budget:
        # Chaque ligne voit au plus `budget` blocs complets : l'indexeur les garde tous, c'est l'attention dense.
        if T == 1:
            o = _attention_un_jeton(q, cache.K[:, :, :n], cache.V[:, :, :n])
        else:
            o = mx.fast.scaled_dot_product_attention(q, cache.K[:, :, :n], cache.V[:, :, :n], scale=ECHELLE,
                                                     mask="causal")
        if traces is not None:
            traces.append(mx.arange(n)[None, :] <= (p0 + mx.arange(T))[:, None])
    else:
        cache._maj_cles_blocs(p["indexer.k_norm"])
        qi = _requetes_indexeur(x, p, p0)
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
    o = _porte(o[0].transpose(1, 0, 2), porte).reshape(T, TETES_Q * DIM_TETE)       # (T, 24, 256) → (T, 6144)
    return p["attn_output"](o).astype(mx.float32)
