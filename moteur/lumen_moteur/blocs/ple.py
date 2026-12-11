# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
PLE : plongements n-gram hachés (couche 1 seulement, avant le hc_mix d'attention). Spécification : docs/blocs.md §2.2.

  lignes_ple(tok, p1, p2, meta) -> 16 indices de lignes de la table (têtes 0..7 = bigrammes, 8..15 = trigrammes)
      Hachage en entiers Python exacts ; constantes lues dans les métadonnées du GGUF (jamais recalculées).
  TablePLE(modele)
      Table per_layer_token_embd (160 valeurs = 90 octets par ligne en IQ4_NL ou Q4_0, 28,8 Go, dans le morceau 2 ou
      dans le fichier unique) : lecture ligne par ligne via modele.octets (projection en mémoire), jamais en entier.
  EtatPLE
      État par séquence : les 2 derniers ids (pour le hachage) et l'historique de la conv (9 lignes de N, à zéro au
      début, non remis à zéro par EOS). nouveau() : état neuf ; copie() : copie indépendante (retour arrière).
  ple(R, ids, p, table, etat, meta) -> R
      R_t ← R_t + G_t + C_t pour chaque position, et mise à jour de `etat`. Découper un prompt en morceaux donne le
      même résultat qu'une seule passe (l'historique est placé devant le morceau).

Calcul pour une position t (R_t : (4, 2560), e_t : concaténation des 16 lignes, 2560 valeurs) :
  k = W_K·e_t (4, 2560), v = W_V·e_t (2560,) partagé par les 4 flux
  s_c = <gnorm(k, γ_K)_c, gnorm(R_t, γ_Q)_c> / √2560
  g_c = σ(sign(s_c)·√max(|s_c|, 1e-6)),  G_t[c] = g_c·v,  N_t = gnorm(G_t, γ_C) aplati en 10240 canaux
  C_t[ch] = silu(Σ_k w[ch, k]·N_{t−(3−k)·3}[ch])   (conv en profondeur, noyau 4, dilatation 3 : taps t−9, t−6, t−3, t)
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from ..quants import decoder
from .hyper import gnorm

TABLE = "per_layer_token_embd.weight"
# Clés des métadonnées (préfixe de l'architecture qwen4exp)
_K = "qwen4exp.ple."
FILS_LECTURE = 16                  # lectures de la table en parallèle (au-delà, plus lent : mesuré à 32 et 64)
_pool: ThreadPoolExecutor | None = None


def _fils() -> ThreadPoolExecutor:
    """Fils de lecture partagés, créés à la première lecture."""
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(FILS_LECTURE, thread_name_prefix="lumen-ple")
    return _pool


def _constantes(meta) -> tuple[list[int], list[int], list[int], int, int, int]:
    """Multiplicateurs, tailles et décalages des têtes, id EOS, ordre max des n-grammes, têtes par ordre."""
    m = [int(v) for v in meta[_K + "layer_multipliers"]]
    vocab = [int(v) for v in meta[_K + "head_vocab_sizes"]]
    decal = [int(v) for v in meta[_K + "head_offsets"]]
    eos = int(meta[_K + "eos_token_id"])
    ordre = int(meta[_K + "ngram_size"])
    tetes = int(meta[_K + "heads_per_ngram"])
    if ordre != 3 or len(m) != ordre or len(vocab) != (ordre - 1) * tetes or len(decal) != len(vocab):
        raise ValueError(f"constantes PLE inattendues (ordre {ordre}, {len(m)} multiplicateurs, {len(vocab)} têtes)")
    return m, vocab, decal, eos, ordre, tetes


def lignes_ple(tok: int, p1: int | None, p2: int | None, meta) -> list[int]:
    """
    tok : jeton courant ; p1, p2 : jetons en t−1 et t−2 (None s'ils n'existent pas : début de séquence).
    meta : métadonnées du GGUF (dict ou Gguf). Renvoie les 16 indices de lignes, têtes dans l'ordre 0..15.
    Règles : un prédécesseur absent se lit comme EOS ; un EOS en t−1 ou t−2 remplace par EOS ce prédécesseur et
    tout ce qui le précède ; le jeton courant, même EOS, ne coupe pas son propre contexte.
    """
    return _hacher(tok, p1, p2, _constantes(meta))


def _hacher(tok, p1, p2, constantes) -> list[int]:
    """lignes_ple avec les constantes déjà lues (évite de relire les métadonnées à chaque jeton d'un prompt)."""
    m, vocab, decal, eos, ordre, tetes = constantes
    ctx, coupe = [int(tok)], False
    for q in (p1, p2):
        coupe = coupe or q is None or int(q) == eos
        ctx.append(eos if coupe else int(q))
    lignes = []
    for n in range(2, ordre + 1):                   # bigrammes (têtes 0..7) puis trigrammes (têtes 8..15)
        melange = 0
        for j in range(n):
            melange ^= ctx[j] * m[j]                # entiers exacts (< 2^63), jamais de flottants
        for g in range(tetes):
            h = (n - 2) * tetes + g
            lignes.append(melange % vocab[h] + decal[h])
    return lignes


class TablePLE:
    """Table n-gram per_layer_token_embd, ne = [160, 320001536], dans le format lu dans l'en-tête : IQ4_NL pour
    Flash-Next (morceau 2), Q4_0 pour CYBER-FROST (même fichier) ; une ligne = 5 blocs de 32 = 90 octets."""

    def __init__(self, modele):
        t = modele.tenseurs[TABLE]
        if len(t.dims) != 2:
            raise ValueError(f"{TABLE} : forme {t.dims}, attendu 2 dimensions")
        self.modele = modele
        self.nom_type = t.nom_type
        self.largeur, self.nb_lignes = t.dims                     # 160, 320001536
        self.par_ligne = t.nb_octets // self.nb_lignes            # 90
        if self.par_ligne * self.nb_lignes != t.nb_octets:
            raise ValueError(f"{TABLE} : les lignes ne font pas un nombre entier de blocs {t.nom_type}")

    def lire(self, indices) -> np.ndarray:
        """indices : n entiers (toute forme) → lignes décodées (…, 160) float32, dans l'ordre demandé."""
        idx = np.asarray(indices, dtype=np.int64)
        plat = idx.reshape(-1)
        if plat.size and (plat.min() < 0 or plat.max() >= self.nb_lignes):
            raise ValueError("indice de ligne PLE hors de la table")
        # Vue sans copie sur le fichier projeté : l'indexation ne lit que les lignes demandées (90 octets chacune).
        table = np.frombuffer(self.modele.octets(TABLE), dtype=np.uint8).reshape(self.nb_lignes, self.par_ligne)
        if plat.size < 8:
            brut = table[plat]
        else:
            # Lignes absentes du cache : une faute de page (≈ 80 µs sur le SSD) par ligne. Plusieurs fils en vol en
            # même temps : ≈ 11 µs par ligne avec 16 fils (mesuré sur le M5), 0,6 ms au lieu de 1,4 ms pour un jeton.
            morceaux = np.array_split(plat, min(FILS_LECTURE, plat.size // 2))
            brut = np.concatenate(list(_fils().map(table.__getitem__, morceaux)))
        del table                                                 # ne pas garder de vue sur la projection
        return decoder(self.nom_type, brut).reshape(*idx.shape, self.largeur)


class _NeufOuRemise:
    """Sur la classe, EtatPLE.nouveau() crée un état neuf ; sur une instance, etat.nouveau() la remet à zéro."""

    def __init__(self, f):
        self.f = f

    def __get__(self, obj, cls):
        return lambda *args: self.f(cls, obj, *args)


class EtatPLE:
    """
    État PLE d'une séquence.
      derniers : [id en t−1, id en t−2] du dernier jeton traité (None = absent, lu comme EOS)
      hist     : (9, 10240) float32, les 9 dernières lignes de N (la plus ancienne d'abord), à zéro au début
    """

    RETARD = 9            # (noyau − 1) × dilatation = 3 × 3
    CANAUX = 10240        # HC × D (Flash-Next ; Qwen4-35B-A3B : 8192, donné par modele.etat_neuf)

    def __init__(self, canaux: int | None = None):
        self.derniers: list[int | None] = [None, None]
        self.hist: mx.array = mx.zeros((self.RETARD, canaux or self.CANAUX), dtype=mx.float32)

    @_NeufOuRemise
    def nouveau(cls, obj=None, canaux: int | None = None) -> "EtatPLE":
        if obj is None:
            return cls(canaux)
        obj.derniers = [None, None]
        obj.hist = mx.zeros((cls.RETARD, canaux or obj.hist.shape[1]), dtype=mx.float32)
        return obj

    def copie(self) -> "EtatPLE":
        autre = EtatPLE.__new__(EtatPLE)
        autre.derniers = list(self.derniers)
        autre.hist = self.hist                # les tableaux MLX ne sont jamais modifiés en place : partage sans risque
        return autre


def _poids_conv(w: mx.array, canaux: int, noyau: int) -> mx.array:
    """
    ple_conv1d (F16, ne = [4, 10240]) → w[ch, k] de forme (10240, 4), k = 3 portant sur la position courante.
    Dans le GGUF, ne0 = 4 est la dimension contiguë : w[ch, k] est à l'offset ch·4 + k. Poids.couche le livre déjà en
    (10240, 4) ; une forme (4, 10240) ou à plat est relue depuis ce même rangement mémoire.
    """
    if w.shape == (canaux, noyau):
        return w.astype(mx.float32)
    if w.size == canaux * noyau:
        return w.reshape(canaux, noyau).astype(mx.float32)
    raise ValueError(f"ple_conv1d : forme {w.shape}, attendu ({canaux}, {noyau})")


def ple(R: mx.array, ids: list[int], p: dict, table: TablePLE, etat: EtatPLE, meta) -> mx.array:
    """
    R : (T, 4, 2560) résidu qui entre dans la couche 1 ; ids : les T jetons de ces positions ; p = Poids.couche(1).
    Renvoie R + G + C (float32) et met à jour `etat` (derniers ids, historique de la conv).
    """
    T, hc, d = R.shape
    if len(ids) != T:
        raise ValueError(f"{len(ids)} ids pour {T} positions")
    canaux = hc * d
    noyau = int(meta[_K + "conv_kernel"])                     # 4
    dilatation = int(meta[_K + "ngram_size"])                 # 3 : la dilatation est l'ordre des n-grammes
    retard = (noyau - 1) * dilatation                          # 9
    if etat.hist.shape != (retard, canaux):
        raise ValueError(f"historique PLE {etat.hist.shape}, attendu ({retard}, {canaux})")

    # 1. Indices (CPU, entiers exacts), puis 16 lectures de 90 octets par position.
    constantes = _constantes(meta)
    p1, p2 = etat.derniers
    lignes = []
    for tok in ids:
        lignes.append(_hacher(tok, p1, p2, constantes))
        p1, p2 = int(tok), p1
    e = mx.array(table.lire(lignes).reshape(T, -1))            # (T, 2560) : tête 0 en tête du vecteur

    # 2. Porte : clé propre à chaque flux, requête = le résidu, valeur partagée.
    k = p["ple_key"](e).astype(mx.float32).reshape(T, hc, d)
    v = p["ple_value"](e).astype(mx.float32)                   # (T, 2560)
    s = mx.sum(gnorm(k, p["ple_norm_key"]) * gnorm(R, p["ple_norm_query"]), axis=-1) / math.sqrt(d)   # (T, 4)
    g = mx.sigmoid(mx.sign(s) * mx.sqrt(mx.maximum(mx.abs(s), 1e-6)))                                  # racine signée
    G = g[:, :, None] * v[:, None, :]                          # (T, 4, 2560)

    # 3. Conv en profondeur sur N = gnorm(G) (10240 canaux), dilatée, avec l'historique placé devant le morceau.
    N = gnorm(G, p["ple_norm_conv"]).reshape(T, canaux)
    w = _poids_conv(p["ple_conv1d"], canaux, noyau)            # (10240, 4)
    H = mx.concatenate([etat.hist.astype(mx.float32), N], axis=0)   # (9 + T, 10240) ; H[t + 9] = N_t
    acc = w[:, 0] * H[0:T]
    for j in range(1, noyau):                                  # tap j lit N_{t − (noyau − 1 − j)·dilatation}
        acc = acc + w[:, j] * H[j * dilatation : j * dilatation + T]
    C = acc * mx.sigmoid(acc)                                  # silu

    # 4. Mise à jour de l'état, puis ajout de G (non normalisé) et de C aux 4 flux.
    # Les 9 dernières lignes de N ; pour un long passage, une COPIE (× 1 : mêmes bits) : la tranche H[T:] est une vue qui
    # garderait H entier ((9 + T) × 40 Kio) dans l'état et ses instantanés
    etat.hist = H[T:] if T <= 64 else H[T:] * 1
    etat.derniers = [p1, p2]
    return R.astype(mx.float32) + G + C.reshape(T, hc, d)
