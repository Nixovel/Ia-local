# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Interface de calcul « F » : tout ce qu'une architecture (lumen_moteur/architectures/) a le droit d'utiliser pour
calculer. Spécification : docs/multiplateforme.md § 4.2. Chaque architecture est écrite UNE fois contre F ; F a
plusieurs réalisations (« backends ») : numpy_ref (référence exacte et lente, oracle des tests), F-mlx (Mac, lot C1),
F-ggml (PC et Mac en mode processeur, lot C2). Le choix se fait dans calcul/__init__.py (LUMEN_CALCUL).

Conventions communes à toutes les opérations
  Tenseur     objet opaque propre au backend (np.ndarray pour numpy_ref, mx.array pour F-mlx, tenseur ggml…). Une
              architecture ne le lit jamais directement : elle passe par F (vers_numpy, forme, type_de).
  Formes      ordre de NumPy : le DERNIER axe est le plus rapide (contigu). C'est l'inverse de l'ordre « ne » de ggml
              et du GGUF : un tenseur GGUF de dims (ne0, ne1) a ici la forme (ne1, ne0). F-ggml retourne les axes.
  Types       "f32", "f16", "bf16", "i32", et "q8_0" pour un cache KV quantifié. Les ACTIVATIONS sont en f32 : toute
              opération de calcul rend du f32, quels que soient ses types d'entrée (comme ggml : mul_mat, get_rows et
              flash_attn_ext rendent du f32). Les opérations de forme (reshape, permute, vue, concat, repeat, contigu,
              copier) gardent le type ; seul `convertir` le change. Un backend peut calculer plus bas en interne
              (F-mlx : projections en float16) tant que tests/test_parite.py tient ses tolérances.
  Indices     "i32" : identifiants de jetons, positions, numéros d'experts.
  Paresse     MLX et ggml construisent un graphe et calculent à la demande : rien n'est garanti calculé avant
              vers_numpy ou calculer. numpy_ref calcule tout de suite.
  Diffusion   add, sub, mul, div, et les gains des normes : b se diffuse vers a selon la règle de NumPy SANS agrandir a
              (le résultat a la forme de a) ; c'est ce que sait faire ggml (ggml_can_repeat). b peut aussi être un
              nombre Python.
  Contiguïté  reshape demande un tenseur contigu (comme ggml_reshape) ; permute et vue peuvent rendre des vues non
              contiguës : passer par contigu avant reshape. Les opérations de calcul rendent des tenseurs contigus.
  Écritures   set_rows écrit dans son tenseur (cache KV) et le rend : l'ancien objet ne doit plus servir, et une vue
              du cache se prend APRÈS l'écriture. copier fait une copie indépendante (instantanés de conversation).

Opérations (une méthode chacune ; « déf. » : réalisation générique écrite ici, qu'un backend peut remplacer)
  Données       entree, zeros, vers_numpy, forme, type_de, convertir, copier
  Poids         poids (déf.), poids_octets, dense
  Produits      lin, lin_id, matmul
  Élément       add, sub, mul, div, scale, sqrt, exp, tanh, sigmoid, softplus, silu, gelu, relu, swiglu (déf.),
                geglu (déf.)
  Réductions    sum, mean, max, softmax
  Normes        rms_norm, layer_norm, l2_norm
  Forme         reshape, permute, vue, concat, repeat, contigu
  Indexation    get_rows, set_rows, top_k, argmax, gather
  Positions     rope (modes normal, neox, multi, multi_entrelace, vision)
  Attention     attention (causale, fenêtre glissante, puits, softcap, échelle, masque additif, GQA)
  Récurrences   conv1d_causale, delta_a_porte (Gated DeltaNet), avec leurs états
  MoE           moe (déf., par lin_id)
  Mémoire       calculer, calculer_async (déf.), arene, ecrire, poids_arene, cache_kv
  Rejeu         rejouable (déf.) : fonction tracée une fois puis rejouée (graphes de génération ; lot C2) ;
                type_activations (déf.) : précision des activations dans les produits (tolérances des tests)
  Extensions    noyau (déf.) : opération fusionnée propre à un backend, toujours avec un repli générique ;
                rappel_hote (déf.) : un calcul fait par le Python sur le processeur, au moment où le graphe y arrive
                (lot P4 : places des experts lus sur le SSD, décidées pendant le calcul d'un jeton)

Une classe qui réalise F dérive d'InterfaceCalcul : Python refuse de l'instancier s'il lui manque une opération.
"""
from __future__ import annotations

import abc
from typing import Any, Callable, Sequence

from ..gguf import TYPES

Tenseur = Any                 # tenseur opaque du backend (voir l'en-tête)

TYPES_TENSEURS = ("f32", "f16", "bf16", "i32", "q8_0")
MODES_ROPE = ("normal", "neox", "multi", "multi_entrelace", "vision")
EMPLACEMENTS = ("carte", "hote_epingle", "cpu")
ACTIVATIONS_MOE = ("silu", "gelu", "gelu_erf")
APPARIEMENTS_GDN = ("tuile", "entrelace")

# Format GGUF → (poids par bloc, octets par bloc), d'après la table de gguf.py
BLOCS = {nom: (poids_bloc, octets_bloc) for nom, poids_bloc, octets_bloc in TYPES.values()}


def octets_attendus(nom_type: str, forme: Sequence[int]) -> int:
    """Taille en octets d'un tenseur GGUF de format `nom_type` et de forme `forme` (ordre NumPy). Le dernier axe (ne0)
    doit contenir un nombre entier de blocs : chaque ligne commence alors sur un bloc (get_rows, lin, experts)."""
    if nom_type not in BLOCS:
        raise ValueError(f"format de poids {nom_type} inconnu")
    poids_bloc, octets_bloc = BLOCS[nom_type]
    forme = tuple(int(d) for d in forme)
    if not forme or forme[-1] % poids_bloc:
        raise ValueError(f"{nom_type} : la dernière dimension de {forme} doit être un multiple de {poids_bloc}")
    n = 1
    for d in forme:
        n *= d
    return n // poids_bloc * octets_bloc


class Poids:
    """
    Un tenseur du GGUF dans son format stocké (Q4_K, IQ2_XS, BF16…), sans décodage préalable. Accepté par lin,
    lin_id, get_rows, moe et dense. forme : ordre NumPy (…, ne1, ne0) ; une matrice de projection a la forme
    (sorties, entrées), des experts empilés la forme (experts, sorties, entrées). Chaque backend en dérive sa classe
    (octets bruts pour numpy_ref, tampon ggml, format affine de MLX…).
    """

    def __init__(self, nom_type: str, forme: Sequence[int], nom: str = ""):
        self.nom_type = nom_type
        self.forme = tuple(int(d) for d in forme)
        self.nom = nom

    def __repr__(self) -> str:
        return f"Poids({self.nom or '?'}, {self.nom_type}, {self.forme})"


class Arene:
    """Zone de mémoire d'un seul tenant (par exemple les experts lus sur le SSD) : `octets` octets, à l'emplacement
    `ou` ("carte", "hote_epingle" ou "cpu"). Chaque backend en dérive sa classe."""

    def __init__(self, octets: int, ou: str):
        self.octets, self.ou = int(octets), ou


class InterfaceCalcul(abc.ABC):
    """L'interface F. Voir l'en-tête du module pour les conventions (formes, types, diffusion, contiguïté)."""

    nom: str = "?"            # nom du backend (valeur de LUMEN_CALCUL)
    puce: str = "cpu"         # "cpu" ou "gpu" : test_parite n'utilise une puce graphique que sur demande
    exact: bool = False       # True pour la référence (numpy_ref)

    # ================================================================================================ données

    @abc.abstractmethod
    def entree(self, a, type: str | None = None) -> Tenseur:
        """Tableau NumPy (ou liste) → tenseur du backend (copie). type : "f32", "f16", "bf16" ou "i32" ; None :
        d'après a (float16 → "f16", entiers et booléens → "i32", autres flottants → "f32"). Des entiers hors de
        l'intervalle de l'int32 sont refusés."""

    @abc.abstractmethod
    def zeros(self, forme: Sequence[int], type: str = "f32") -> Tenseur:
        """Tenseur de zéros, de forme `forme` et de type "f32", "f16" ou "i32" (un cache q8_0 : cache_kv)."""

    @abc.abstractmethod
    def vers_numpy(self, x: Tenseur):
        """Tenseur → np.ndarray (copie) : float32 pour f32, bf16 et q8_0 (valeurs décodées), float16 pour f16, int32
        pour i32. Point d'attente : le calcul de x est terminé au retour (c'est là qu'on attend le routeur)."""

    @abc.abstractmethod
    def forme(self, x: Tenseur | Poids) -> tuple[int, ...]:
        """Forme de x (ordre NumPy), sans calculer x."""

    @abc.abstractmethod
    def type_de(self, x: Tenseur | Poids) -> str:
        """Type de x : "f32", "f16", "bf16", "i32" ou "q8_0" ; pour un Poids, son format GGUF ("Q4_K"…)."""

    @abc.abstractmethod
    def convertir(self, x: Tenseur, type: str) -> Tenseur:
        """Change le type de x ("f32", "f16", "bf16", "i32"). Vers f16 et bf16 : arrondi au plus proche, égalité au
        pair (IEEE) ; vers i32 : troncature vers zéro (comme un transtypage C)."""

    @abc.abstractmethod
    def copier(self, x: Tenseur) -> Tenseur:
        """Copie indépendante de x, de même type et de même forme : écrire dans l'une (set_rows) ne change pas
        l'autre. Sert aux instantanés de conversation et au retour arrière après un brouillon MTP refusé."""

    # ================================================================================================ poids

    def poids(self, gguf, nom: str, *, dense: bool = False, ou: str | None = None) -> Poids | Tenseur:
        """
        Le tenseur `nom` du GGUF ouvert `gguf` (gguf.ouvrir), chargé selon le backend : forme = dims retournées
        (ordre NumPy). dense=False : un Poids dans son format stocké (projections, plongements, experts) ;
        dense=True : ses valeurs décodées en tenseur f32 (gains des normes, biais, noyaux de convolution, ssm_a…).
        ou : emplacement souhaité ("carte", "hote_epingle", "cpu"), d'après le plan de placement ; None : défaut du
        backend. numpy_ref garde une vue sur la projection du fichier, sans copie.
        """
        t = gguf.tenseurs[nom]
        p = self.poids_octets(gguf.octets(nom), t.nom_type, tuple(reversed(t.dims)), nom=nom, ou=ou)
        return self.dense(p) if dense else p

    @abc.abstractmethod
    def poids_octets(self, octets, nom_type: str, forme: Sequence[int], *, nom: str = "",
                     ou: str | None = None) -> Poids:
        """Un Poids à partir des octets bruts d'un tenseur GGUF (memoryview, bytes ou np.uint8) de format `nom_type`
        et de forme `forme` (ordre NumPy). La taille doit valoir octets_attendus(nom_type, forme) ; le dernier axe
        doit faire un nombre entier de blocs. Le backend peut garder une vue sur `octets` : ne pas les modifier."""

    @abc.abstractmethod
    def dense(self, p: Poids | Tenseur) -> Tenseur:
        """Valeurs décodées d'un Poids, en tenseur f32 de forme p.forme : bit à bit celles de quants.decoder (donc de
        ggml). Un Tenseur passé ici est rendu en f32."""

    # ================================================================================================ produits

    @abc.abstractmethod
    def lin(self, x: Tenseur, w: Poids | Tenseur, biais: Tenseur | None = None) -> Tenseur:
        """
        Projection y = x · Wᵀ (+ biais), pour tout format GGUF (les 24 de quants.DECODEURS).
          x     : (…, entrées) f32 (ou f16)
          w     : Poids ou Tenseur de forme (sorties, entrées)
          biais : (sorties,) ou None
          → (…, sorties) f32
        Les poids quantifiés sont lus dans leur format, avec les valeurs exactes de quants.decoder ; seuls l'ordre
        des additions et la précision de l'accumulation (au moins f32, ou f16 pour x si le backend le documente)
        diffèrent d'un backend à l'autre. ggml_mul_mat (+ ggml_add), Lineaire de poids.py côté MLX.
        """

    @abc.abstractmethod
    def lin_id(self, x: Tenseur, w: Poids | Tenseur, ids: Tenseur) -> Tenseur:
        """
        Projections choisies par ligne (experts) : y[t, r] = W[ids[t, r]] · x[t, r si n = k, sinon 0].
          x   : (T, n, entrées) f32, n = 1 (le même vecteur pour les k choix) ou n = k
          w   : Poids ou Tenseur (E, sorties, entrées), tout format GGUF
          ids : (T, k) i32, dans [0, E)
          → (T, k, sorties) f32
        Les ids sont des indices du premier axe de w : numéros d'experts, ou places d'une arène (cache d'experts,
        poids_arene). ggml_mul_mat_id ; mx.gather_qmm ou nos noyaux côté MLX.
        """

    @abc.abstractmethod
    def matmul(self, a: Tenseur, b: Tenseur, transposer_b: bool = False) -> Tenseur:
        """
        Produit matriciel par lots : a (…, m, k) · b (…, k, n) → (…, m, n) f32 ; transposer_b=True : b est donné en
        (…, n, k) (a · bᵀ, sans recopier b ; c'est la forme native de ggml_mul_mat). Axes de lot : égaux, ou de
        taille 1 d'un côté (règle de NumPy).
        """

    # ================================================================================================ élément par élément

    @abc.abstractmethod
    def add(self, a: Tenseur, b: Tenseur | float) -> Tenseur:
        """a + b → f32 de la forme de a (b diffusé sans agrandir a, voir l'en-tête)."""

    @abc.abstractmethod
    def sub(self, a: Tenseur, b: Tenseur | float) -> Tenseur:
        """a − b → f32 de la forme de a (même diffusion que add)."""

    @abc.abstractmethod
    def mul(self, a: Tenseur, b: Tenseur | float) -> Tenseur:
        """a ⊙ b → f32 de la forme de a (même diffusion que add)."""

    @abc.abstractmethod
    def div(self, a: Tenseur, b: Tenseur | float) -> Tenseur:
        """a / b → f32 de la forme de a (même diffusion que add ; division IEEE : x/0 = ±inf)."""

    @abc.abstractmethod
    def scale(self, x: Tenseur, s: float) -> Tenseur:
        """s · x, s nombre Python → f32 (ggml_scale)."""

    @abc.abstractmethod
    def sqrt(self, x: Tenseur) -> Tenseur:
        """√x → f32 (x ≥ 0 ; NaN sinon, comme IEEE)."""

    @abc.abstractmethod
    def exp(self, x: Tenseur) -> Tenseur:
        """eˣ → f32."""

    @abc.abstractmethod
    def tanh(self, x: Tenseur) -> Tenseur:
        """tanh(x) → f32."""

    @abc.abstractmethod
    def sigmoid(self, x: Tenseur) -> Tenseur:
        """σ(x) = 1 / (1 + e⁻ˣ) → f32."""

    @abc.abstractmethod
    def softplus(self, x: Tenseur) -> Tenseur:
        """log(1 + eˣ) → f32. (ggml et PyTorch rendent x lui-même au-delà de 20 : écart relatif < 2e-9.)"""

    @abc.abstractmethod
    def silu(self, x: Tenseur) -> Tenseur:
        """x · σ(x) → f32."""

    @abc.abstractmethod
    def gelu(self, x: Tenseur, approx: str = "tanh") -> Tenseur:
        """GELU → f32. approx="tanh" : 0,5·x·(1 + tanh(√(2/π)·(x + 0,044715·x³))) (ggml_gelu, « gelu_pytorch_tanh »
        de Gemma) ; approx="erf" : 0,5·x·(1 + erf(x/√2)) (ggml_gelu_erf, GELU exacte)."""

    @abc.abstractmethod
    def relu(self, x: Tenseur) -> Tenseur:
        """max(x, 0) → f32."""

    def swiglu(self, porte: Tenseur, haut: Tenseur) -> Tenseur:
        """silu(porte) ⊙ haut → f32, formes égales (FFN SwiGLU de Llama et Qwen ; ggml_swiglu_split)."""
        return self.mul(self.silu(porte), haut)

    def geglu(self, porte: Tenseur, haut: Tenseur, approx: str = "tanh") -> Tenseur:
        """gelu(porte, approx) ⊙ haut → f32, formes égales (FFN de Gemma ; ggml_geglu_split)."""
        return self.mul(self.gelu(porte, approx), haut)

    # ================================================================================================ réductions

    @abc.abstractmethod
    def sum(self, x: Tenseur, axe: int = -1) -> Tenseur:
        """Somme le long de `axe`, qui disparaît de la forme → f32. (ggml ne réduit que le dernier axe : F-ggml
        permute d'abord pour un autre axe.)"""

    @abc.abstractmethod
    def mean(self, x: Tenseur, axe: int = -1) -> Tenseur:
        """Moyenne le long de `axe`, qui disparaît de la forme → f32."""

    @abc.abstractmethod
    def max(self, x: Tenseur, axe: int = -1) -> Tenseur:
        """Maximum le long de `axe`, qui disparaît de la forme → f32."""

    @abc.abstractmethod
    def softmax(self, x: Tenseur, axe: int = -1) -> Tenseur:
        """exp(x − max) / Σ exp(x − max) le long de `axe` → f32 de la forme de x. Une valeur −inf donne 0 ; une
        ligne entièrement à −inf n'a pas de sens (résultat indéfini) : ne pas en produire."""

    # ================================================================================================ normes

    @abc.abstractmethod
    def rms_norm(self, x: Tenseur, poids: Tenseur | None = None, *, eps: float = 1e-6,
                 plus_un: bool = False) -> Tenseur:
        """
        y = x / √(moyenne(x², dernier axe) + eps), puis ⊙ poids (ou ⊙ (1 + poids) si plus_un : gains de Gemma
        stockés sans le « +1 ») → f32 de la forme de x. poids se diffuse vers x : (D,), ou (H, D) pour normer
        chaque flux ou chaque tête d'un x (…, H, D) avec son propre gain. ggml_rms_norm + ggml_mul.
        """

    @abc.abstractmethod
    def layer_norm(self, x: Tenseur, poids: Tenseur | None = None, biais: Tenseur | None = None, *,
                   eps: float = 1e-5) -> Tenseur:
        """y = (x − moyenne) / √(variance + eps) ⊙ poids + biais, sur le dernier axe (variance sans correction de
        Bessel) → f32. poids et biais se diffusent vers x. ggml_norm (BERT, encodeurs de vision)."""

    @abc.abstractmethod
    def l2_norm(self, x: Tenseur, *, eps: float = 1e-6, eps_dans_racine: bool = True) -> Tenseur:
        """
        Norme L2 sur le dernier axe → f32. eps_dans_racine=True : x / √(Σx² + eps) (transformers, notre gdn.py) ;
        False : x / max(√Σx², eps) (ggml_l2_norm). Les deux ne diffèrent que pour des vecteurs presque nuls.
        """

    # ================================================================================================ forme

    @abc.abstractmethod
    def reshape(self, x: Tenseur, forme: Sequence[int]) -> Tenseur:
        """Nouvelle forme, même nombre d'éléments, ordre des éléments inchangé (ligne par ligne) ; un seul −1
        permis. x doit être contigu (sinon contigu d'abord) ; le résultat est une vue. Garde le type."""

    @abc.abstractmethod
    def permute(self, x: Tenseur, axes: Sequence[int]) -> Tenseur:
        """Permutation des axes, sémantique de np.transpose : axe i du résultat = axe axes[i] de x. Vue non contiguë
        en général. Garde le type. (ggml_permute prend la permutation inverse, retournée : F-ggml traduit.)"""

    @abc.abstractmethod
    def vue(self, x: Tenseur, axe: int, debut: int, fin: int) -> Tenseur:
        """Tranche x[…, debut:fin, …] le long de `axe`, sans copie (0 ≤ debut ≤ fin ≤ forme[axe]). Garde le type.
        Contiguë quand x l'est et que tous les axes avant `axe` sont de taille 1 (en particulier pour axe = 0 : les
        n premières positions d'un cache_kv) ; sinon passer par contigu avant reshape."""

    @abc.abstractmethod
    def concat(self, tenseurs: Sequence[Tenseur], axe: int = 0) -> Tenseur:
        """Mise bout à bout le long de `axe` ; mêmes types, mêmes formes hors de `axe`. Nouveau tenseur contigu."""

    @abc.abstractmethod
    def repeat(self, x: Tenseur, n: int, axe: int, *, entrelace: bool = False) -> Tenseur:
        """
        Répète x n fois le long de `axe` (taille × n), nouveau tenseur contigu de même type.
          entrelace=False : n copies bout à bout, [x, x, …] (np.tile, ggml_repeat) : élément i → i % taille ;
          entrelace=True  : chaque élément n fois de suite (np.repeat, repeat_interleave) : élément i → i // n.
        Exemple : 2 têtes kv [A, B] répétées 3 fois : [A, B, A, B, A, B] (tuile) ou [A, A, A, B, B, B] (entrelacé).
        """

    @abc.abstractmethod
    def contigu(self, x: Tenseur) -> Tenseur:
        """Copie contiguë de x (ggml_cont), de même type."""

    # ================================================================================================ indexation

    @abc.abstractmethod
    def get_rows(self, table: Poids | Tenseur, ids: Tenseur) -> Tenseur:
        """
        Lignes d'une table : table Poids (lignes, largeur) de tout format GGUF, ou Tenseur (…, lignes, largeur) ;
        ids (n,) i32 dans [0, lignes) → (…, n, largeur) f32. Seules les lignes demandées sont lues et décodées
        (plongements d'un vocabulaire de 248 000 jetons : jamais la table entière). ggml_get_rows.
        """

    @abc.abstractmethod
    def set_rows(self, dest: Tenseur, ids: Tenseur, valeurs: Tenseur) -> Tenseur:
        """
        Écriture de lignes (cache KV) : dest[…, ids[i], :] = valeurs[…, i, :], puis rend dest.
          dest    : (…, lignes, largeur) f32, f16 ou q8_0 (cache_kv)
          ids     : (n,) i32 distincts, dans [0, lignes)
          valeurs : (…, n, largeur) f32, converties au type de dest : f16 arrondi au plus proche ; q8_0 quantifié
                    comme ggml par blocs de 32 du dernier axe (d = max|x| / 127, q = arrondi(x / d) loin de zéro,
                    d gardé en f16, valeur relue q · d).
        Le backend peut écrire sur place : l'ancien dest ne doit plus servir, les vues se prennent après. ggml_set_rows.
        """

    @abc.abstractmethod
    def top_k(self, x: Tenseur, k: int) -> Tenseur:
        """x (…, n) → (…, k) i32 : indices des k plus grandes valeurs du dernier axe, par valeur décroissante ;
        égalité : le plus petit indice d'abord (ordre du routeur des MoE, comme Strata et transformers). ggml_top_k
        ne garantit pas cet ordre : F-ggml le rétablit."""

    @abc.abstractmethod
    def argmax(self, x: Tenseur) -> Tenseur:
        """x (…, n) → (…,) i32 : indice du maximum du dernier axe ; égalité : le plus petit indice."""

    @abc.abstractmethod
    def gather(self, x: Tenseur, ids: Tenseur) -> Tenseur:
        """x (…, n), ids (…, k) i32 dans [0, n) → (…, k) f32 : y[…, j] = x[…, ids[…, j]] (np.take_along_axis ;
        poids du routeur des experts choisis)."""

    # ================================================================================================ positions

    @abc.abstractmethod
    def rope(self, x: Tenseur, pos: Tenseur, *, dims: int, mode: str = "normal", base: float = 10000.0,
             echelle: float = 1.0, sections: Sequence[int] | None = None,
             facteurs: Tenseur | None = None) -> Tenseur:
        """
        Plongement rotatif des positions (RoPE) → f32 de la forme de x.
          x        : (T, têtes, D) f32 ou f16 (disposition « jetons d'abord », celle de ggml_rope)
          pos      : (T,) i32 pour normal et neox ; (4, T) i32 pour multi, multi_entrelace et vision, les 4
                     composantes (t, h, w, e) de chaque jeton
          dims     : dimensions qui fixent les fréquences (n_dims de ggml), paires i = 0 … P − 1
          base     : θ_i = base^(−2·e_i / dims) ; e_i = i, sauf en mode vision (ci-dessous)
          echelle  : facteur des positions (freq_scale de ggml, interpolation linéaire) ;
          facteurs : (≥ P,) f32 ou None : θ_i est divisé par facteurs[i] (freq_factors : rope de Llama 3.1, LongRoPE)
          angle de la paire i au jeton t : a = pos_c(i)[t] · echelle · θ_i ; rotation (u, v) ← (u·cos a − v·sin a,
          u·sin a + v·cos a). Les dimensions qui ne font partie d'aucune paire passent telles quelles.
        Modes (qui appariement, quelle composante c(i) de la position) :
          normal           P = dims/2, paires (2i, 2i+1) ; c = 0 (GPT-J, Llama de Meta « traditionnel ») ;
          neox             P = dims/2, paires (i, i + dims/2) ; c = 0 (Qwen, Llama du GGUF, Gemma…) ;
          multi            comme neox, mais c(i) dépend du secteur s = i mod Σsections : t si s < s0, h si
                           s < s0+s1, w si s < s0+s1+s2, sinon e (Qwen2-VL, positions 3D) ; e_i = i ;
          multi_entrelace  comme multi avec des secteurs entrelacés (Qwen3-VL, IMROPE de ggml) : h si s mod 3 = 1 et
                           s < 3·s1, w si s mod 3 = 2 et s < 3·s2, t si s mod 3 = 0 et s < 3·s0, sinon e ;
          vision           P = dims, paires (i, i + dims), donc D = 2·dims exactement (ggml l'exige) ; c(i) comme en
                           multi, et l'exposant repart de zéro au début de chaque section : e_i = s − début(c(i))
                           (encodeurs de vision Qwen2-VL : fréquences des lignes puis des colonnes).
        sections : (s0, s1, s2, s3), en nombre de paires ; obligatoire pour les trois derniers modes.
        (YaRN, ext_factor ≠ 0 de ggml, n'est pas encore dans F : à ajouter avec la première architecture qui
        en a besoin.)
        """

    # ================================================================================================ attention

    @abc.abstractmethod
    def attention(self, q: Tenseur, k: Tenseur, v: Tenseur, *, echelle: float, causale: bool = True,
                  fenetre: int | None = None, puits: Tenseur | None = None, softcap: float | None = None,
                  masque: Tenseur | None = None, pos_q: Tenseur | None = None,
                  pos_k: Tenseur | None = None) -> Tenseur:
        """
        Attention par produit scalaire, en une opération (ggml_flash_attn_ext ; mx.fast.scaled_dot_product_attention).
          q : (Tq, Hq, D) f32 ou f16 ; k : (Tk, Hkv, D) et v : (Tk, Hkv, Dv), f32, f16 ou q8_0 (vue d'un cache_kv)
          → (Tq, Hq, Dv) f32 : disposition « jetons d'abord », prête pour reshape en (Tq, Hq·Dv) puis la projection
          de sortie (pas de permutation à écrire dans l'architecture).
        GQA : Hq multiple de Hkv ; la tête q h lit la tête kv h // (Hq / Hkv) (convention de ggml et de MLX).
        Positions : pos_q (Tq,) i32, par défaut Tk − Tq … Tk − 1 (les requêtes sont les derniers jetons du cache) ;
        pos_k (Tk,) i32, par défaut 0 … Tk − 1 (à donner pour un cache circulaire de fenêtre glissante).
        Calcul, pour chaque tête h, requête i, clé j :
          s = echelle · q_i·k_j ;
          softcap c (Gemma 2, Inkling) : s ← c · tanh(s / c) ;
          masque additif (Tq, Tk) ou (Hq, Tq, Tk), f32 (0 ou −inf, ou des biais finis) : s ← s + masque ;
          visibilité : si causale, j visible seulement si pos_k[j] ≤ pos_q[i] ; si fenetre = W (fenêtre
          glissante, causale obligatoire), seulement si pos_q[i] − pos_k[j] < W (règle de llama.cpp) ; une clé
          invisible a s = −inf ;
          puits (Hq,) f32 (« attention sinks » de gpt-oss, Inkling) : un logit en plus par tête, au dénominateur
          seulement : o = Σ_j e^(s_j − m) v_j / (Σ_j e^(s_j − m) + e^(puits_h − m)), m = max(max_j s_j, puits_h) ;
          sans puits, softmax ordinaire. Une requête qui ne voit aucune clé (et sans puits) rend 0.
        Accumulation au moins en f32.
        """

    # ================================================================================================ récurrences

    @abc.abstractmethod
    def conv1d_causale(self, x: Tenseur, etat: Tenseur, w: Tenseur) -> tuple[Tenseur, Tenseur]:
        """
        Convolution causale en profondeur (un noyau par canal), une séquence : ggml_ssm_conv.
          x    : (T, C) f32, les T nouvelles entrées
          etat : (K − 1, C) f32, les K − 1 entrées BRUTES précédentes, la plus ancienne en premier (zéros au début)
          w    : (C, K) f32, w[c, K − 1] multiplie le jeton courant
          → (y (T, C) f32, nouvel état (K − 1, C) f32)
        Avec X = [etat ; x] ((K − 1 + T) lignes) : y[t, c] = Σ_k w[c, k] · X[t + k, c], et le nouvel état est
        X[T:], les K − 1 dernières lignes de X. Pas d'activation ni de biais (silu et biais à part). Découper x en
        morceaux en passant l'état donne le même résultat.
        """

    @abc.abstractmethod
    def delta_a_porte(self, q: Tenseur, k: Tenseur, v: Tenseur, g: Tenseur, beta: Tenseur, etat: Tenseur, *,
                      echelle: float = 1.0, appariement: str = "tuile",
                      etat_natif: bool = False) -> tuple[Tenseur, Tenseur]:
        """
        Règle delta à porte (Gated DeltaNet : Qwen3-Next, Qwen3.5, Flash-Next), une séquence : ggml_gated_delta_net,
        noyau gdn de blocs/gdn.py côté MLX.
          q, k : (T, Hk, Dk) f32 (normés L2 par l'architecture, avant l'appel)
          v    : (T, Hv, Dv) f32 ; Hv multiple de Hk
          g    : (T, Hv) f32, porte en logarithme (γ = e^g ∈ ]0, 1] : g = ssm_a · softplus(α + dt_bias)) ; ou
                 (T, Hv, Dk) pour une porte par canal dk (Kimi Delta Attention)
          beta : (T, Hv) f32, déjà passé par la sigmoïde
          etat : (Hv, Dk, Dv) f32, S_j ∈ R^{Dk × Dv} par tête v (zéros au début)
          → (o (T, Hv, Dv) f32, nouvel état (Hv, Dk, Dv) f32)
        Tête v j ↔ tête k κ(j) : appariement="tuile" : κ(j) = j mod Hk (ordre « tuilé » des GGUF : ggml_repeat) ;
        "entrelace" : κ(j) = j // (Hv / Hk) (repeat_interleave de transformers).
        Pour chaque jeton t et chaque tête j, avec κ = κ(j) :
          S_j ← γ_tj ⊙ S_j                         (γ scalaire, ou diag(γ) sur l'axe dk)
          S_j ← S_j + β_tj · k_tκ (v_tj − S_jᵀ k_tκ)ᵀ
          o_tj = S_jᵀ (echelle · q_tκ)             (lecture APRÈS la mise à jour)
        Tout en f32 au moins (la récurrence ne supporte pas le f16). Découper en morceaux en passant l'état donne le
        même résultat.
        etat_natif : l'état (même forme (Hv, Dk, Dv)) est rangé à la façon du backend, et donc opaque : il ne se lit
        que par delta_a_porte(…, etat_natif=True), copier, contigu ou set_rows, et part de zéros. F-ggml s'épargne
        alors deux transpositions de l'état par appel quand Dk = Dv (ggml le range Sᵀ) ; sans effet ailleurs.
        """

    # ================================================================================================ MoE

    def moe(self, x: Tenseur, experts: Sequence[Poids | Tenseur], ids: Tenseur, poids: Tenseur, *,
            activation: str = "silu") -> Tenseur:
        """
        Experts routés d'un bloc MoE, déjà choisis (le routeur reste dans l'architecture : softmax ou sigmoïde,
        top_k, renormalisation, tout dépend du modèle).
          x       : (T, D) f32
          experts : (gate, up, down) : Poids ou Tenseurs (E, F, D), (E, F, D) et (E, D, F), tout format GGUF
          ids     : (T, k) i32, indices du premier axe des experts (numéros, ou places d'une arène)
          poids   : (T, k) f32, poids de chaque choix (déjà normalisés comme le veut le modèle)
          activation : "silu" (SwiGLU), "gelu" (GeGLU tanh) ou "gelu_erf"
          → (T, D) f32 : y[t] = Σ_r poids[t, r] · down_e(act(gate_e · x_t) ⊙ up_e · x_t), e = ids[t, r]
        Réalisation générique ci-dessous par lin_id (ggml_mul_mat_id) ; F-mlx la remplace par ses noyaux.
        """
        if activation not in ACTIVATIONS_MOE:
            raise ValueError(f"activation {activation!r} inconnue ({', '.join(ACTIVATIONS_MOE)})")
        gate, up, down = experts
        T, D = self.forme(x)
        k = self.forme(ids)[1]
        x3 = self.reshape(x, (T, 1, D))
        g = self.lin_id(x3, gate, ids)                                    # (T, k, F)
        u = self.lin_id(x3, up, ids)
        if activation == "silu":
            h = self.swiglu(g, u)
        else:
            h = self.geglu(g, u, "tanh" if activation == "gelu" else "erf")
        y = self.lin_id(h, down, ids)                                     # (T, k, D)
        return self.somme_ponderee(y, poids)

    def somme_ponderee(self, y: Tenseur, poids: Tenseur) -> Tenseur:
        """Σ_r poids[t, r] · y[t, r] : y (T, k, D), poids (T, k) → (T, D)."""
        T, k, _ = self.forme(y)
        return self.sum(self.mul(y, self.reshape(poids, (T, k, 1))), axe=1)

    # ================================================================================================ synchronisation, mémoire

    @abc.abstractmethod
    def calculer(self, *tenseurs: Tenseur) -> None:
        """Calcule les tenseurs (et leur graphe) et attend la fin (mx.eval ; ggml_backend_graph_compute)."""

    def calculer_async(self, *tenseurs: Tenseur) -> None:
        """Lance le calcul sans attendre (mx.async_eval ; graphe ggml lancé dans un fil) : Python prépare la suite
        pendant que la puce calcule. Par défaut : calculer."""
        self.calculer(*tenseurs)

    @abc.abstractmethod
    def arene(self, octets: int, ou: str = "cpu") -> Arene:
        """Zone de `octets` octets d'un seul tenant, à zéro, à l'emplacement `ou` : "carte" (mémoire de la carte),
        "hote_epingle" (RAM épinglée, lisible par la carte à travers le PCIe), "cpu". Sur Mac, mémoire unifiée."""

    @abc.abstractmethod
    def ecrire(self, arene: Arene, decalage: int, donnees) -> None:
        """Copie les octets `donnees` (bytes, memoryview, np.uint8) dans l'arène à partir de `decalage`. Les Poids
        déjà pris sur cette zone (poids_arene) voient les nouvelles valeurs au calcul suivant."""

    @abc.abstractmethod
    def poids_arene(self, arene: Arene, decalage: int, nom_type: str, forme: Sequence[int], *,
                    nom: str = "") -> Poids:
        """Un Poids sans copie sur les octets de l'arène à partir de `decalage` (taille : octets_attendus) : experts
        lus sur le SSD directement dans l'arène, puis calculés par lin_id ou moe avec des ids = places."""

    @abc.abstractmethod
    def cache_kv(self, capacite: int, largeur: int, type: str = "f16") -> Tenseur:
        """
        Cache de clés ou de valeurs d'une couche, à zéro : (capacite, largeur) de type "f16", "f32" ou "q8_0"
        (largeur multiple de 32). Usage :
          K = F.cache_kv(contexte, Hkv · D)
          K = F.set_rows(K, positions, F.reshape(k, (T, Hkv · D)))        # écrit les T nouvelles clés
          kv = F.reshape(F.vue(K, 0, 0, n), (n, Hkv, D))                  # les n premières positions, pour attention
        """

    # ================================================================================================ graphes rejoués

    def rejouable(self, fonction: Callable) -> Callable:
        """
        Fonction rejouée (ajout du lot C2) : rend un appelable qui donne le même résultat que `fonction`, mais que le
        backend peut tracer UNE fois par signature, puis rejouer sans réexécuter le Python (mx.compile côté MLX,
        graphe ggml réutilisé côté F-ggml : c'est ce qui tient le coût d'un jeton de génération sous 1 ms).
          arguments : tenseurs, Poids, nombres, chaînes, None, et listes, tuples ou dictionnaires de ceux-ci ;
                      la signature est faite des formes et types des tenseurs et des valeurs des autres arguments
          sortie    : un tenseur, ou une liste, un tuple ou un dictionnaire de tenseurs (et de nombres)
        Règles, pour que le rejeu soit juste :
          - le calcul ne dépend que de la signature : toute donnée qui change d'un appel à l'autre (jetons,
            positions, longueur du contexte) entre par un argument TENSEUR. Exemple : fenêtre de cache KV de taille
            fixe, vue(cache, 0, 0, W), et attention(…, pos_q=positions) : les places pas encore écrites sont
            cachées par la causalité (pos_k > pos_q) ;
          - pas de vers_numpy, calculer ni copier d'un tenseur venu d'ailleurs dans `fonction` ; les tenseurs
            créés dedans par entree ou zeros sont des constantes figées au premier appel ;
          - set_rows sur un argument écrit dans cet argument à chaque appel (cache KV), comme un appel ordinaire ;
          - les arguments ne se chevauchent pas en mémoire (deux vues d'un même cache : passer le cache une fois).
        Les sorties sont des tenseurs neufs à chaque appel (paresseux comme les autres : vers_numpy attend).
        Par défaut (numpy_ref) : `fonction` elle-même.
        """
        return fonction

    def type_activations(self, nom_type: str) -> str:
        """Type dans lequel le backend convertit les activations avant un produit (lin, lin_id, moe) par des poids
        de format `nom_type` : "f32" (exact), "f16", "bf16" ou "q8" (8 bits par bloc : Q8_0, Q8_1, Q8_K, comme
        llama.cpp). test_parite.py en tire la tolérance de chaque format. Par défaut : "f32"."""
        return "f32"

    # ================================================================================================ extensions

    def noyau(self, nom: str, repli: Callable) -> Callable:
        """Opération fusionnée propre au backend (par exemple "gdn_qwen4exp" pour F-mlx), si elle existe ; sinon
        `repli`, la version générique écrite avec F. Les deux doivent donner le même résultat aux tolérances près
        (test_parite les compare). Par défaut : toujours le repli."""
        return repli

    def rappel_hote(self, fonction: Callable, entrees: Sequence[Tenseur], forme: Sequence[int],
                    type: str = "i32") -> Tenseur:
        """
        Un calcul fait par le Python, sur le processeur, au moment où le calcul y arrive (ajout du lot P4) :
        fonction(sortie, *valeurs) reçoit les entrées en tableaux NumPy (à lire seulement, valables pendant l'appel)
        et remplit `sortie` (forme `forme`, type "i32" ou "f32", contiguë). Rend ce tenseur.
          - F-ggml en fait un nœud du graphe (ggml_custom_4d, calculé par le processeur dans le fil de calcul) : il se
            rejoue avec le graphe (F.rejouable), et `fonction` tourne à CHAQUE calcul, entre les opérations qui
            produisent ses entrées et celles qui lisent sa sortie ;
          - `fonction` ne se sert pas de F, ne garde aucune référence aux tableaux, et ne doit pas lever d'erreur :
            sinon la sortie est mise à zéro et l'erreur notée dans fonction.erreur (si elle a cet attribut) ;
          - F-ggml ne garde qu'une référence faible à `fonction` : l'appelant la tient vivante tant qu'un graphe peut
            l'appeler.
        Par défaut (numpy_ref, F-mlx) : les entrées calculées (vers_numpy), l'appel, puis entree(sortie).
        """
        import numpy as np
        if type not in ("i32", "f32"):
            raise ValueError(f"rappel_hote : type {type!r} (i32 ou f32)")
        valeurs = [np.ascontiguousarray(self.vers_numpy(e)) for e in entrees]
        sortie = np.zeros(tuple(int(d) for d in forme), dtype=np.int32 if type == "i32" else np.float32)
        try:
            fonction(sortie, *valeurs)
        except Exception as e:                              # même contrat que F-ggml : sortie à zéro, erreur notée
            sortie[...] = 0
            if hasattr(fonction, "erreur"):
                fonction.erreur = e
        return self.entree(sortie, type)
