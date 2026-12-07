# Blocs d'attention de Qwen3.8-Flash-Next (GGUF `qwen4exp`) : spécification pour notre moteur MLX

Rédigé le 2026-11-26 pour le fichier
`/Users/arthur/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf`
(architecture GGUF `qwen4exp`, quantifié par ISTA-DASLab). Les paramètres cités viennent de `carte-du-modele.txt`.

Ce document couvre les deux mélangeurs de jetons (« token mixers ») : le **Gated DeltaNet** (GDN, 36 couches) et
l'**attention complète à sélection clairsemée QSA** (12 couches). Les hyper-connexions, la PLE, le MoE et le bloc MTP
sont hors sujet ; ils ne sont évoqués que là où ils touchent l'interface des blocs.

---

## 0. L'essentiel

| Point | Valeur exacte |
|---|---|
| Couches d'attention complète (QSA) | `il` tel que `(il + 1) % 4 == 0` : **3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47** (12 couches) |
| Couches Gated DeltaNet | toutes les autres : 0-2, 4-6, 8-10, …, 44-46 (36 couches) |
| GDN, têtes | 16 têtes q/k de 128, 48 têtes v de 128 (3 têtes v par tête k) |
| GDN, appariement v → k **dans ce GGUF** | tête v `j` ↔ tête k **`j % 16`** (ordre « tuilé »), et non `j // 3` comme HF/FLA/mlx-lm |
| GDN, porte de sortie | `RMSNorm_tête(o) * ssm_norm * sigmoid(z)` : **sigmoïde**, pas SiLU (différence avec Qwen3-Next / Qwen3.5) |
| GDN, décroissance | `g = ssm_a * softplus(alpha + ssm_dt.bias)`, `ssm_a` contient déjà `-exp(A_log)` ; `beta = sigmoid(beta_brut)` |
| Attention complète | 24 têtes q, 2 têtes kv, dim 256, GQA `kv = h // 12`, échelle `1/16`, porte de sortie `sigmoid` par élément |
| RoPE | NEOX (moitiés), **64 premières dimensions** de chaque tête (256 pour l'attention, 128 pour l'indexeur), base `1e7` ; M-RoPE entrelacée `[11,11,10,0]` qui, pour du texte seul, se réduit exactement à une RoPE ordinaire |
| `compress_ratios = 4` | **ne compresse pas le cache K/V**. C'est la taille des blocs de l'indexeur : la clé d'un bloc est la moyenne des clés d'indexeur de 4 jetons consécutifs |
| Indexeur | 4 têtes de requête × 128, une seule clé × 128 ; score d'un bloc `= Σ_h ReLU(q_h · K_bloc) / √128` ; on garde les 512 meilleurs blocs (2048 jetons) + la queue incomplète (0 à 3 jetons) |
| Ignorer l'indexeur ? | exact tant que le jeton voit au plus 512 blocs complets, c'est-à-dire **position ≤ 2050 (contexte ≤ 2051 jetons)**. Il faut quand même stocker dès le départ les clés brutes de l'indexeur |

---

## 1. Sources (URL + commit)

| Source | Commit / version | Ce qui en est tiré |
|---|---|---|
| llama.cpp, `src/models/qwen4exp.cpp` | `ggml-org/llama.cpp@09c1410642fa0395ca234571980093bc5c7f2ef5` (dernier commit du fichier : `d35dc4d9e682`, 2026-11-23) — https://github.com/ggml-org/llama.cpp/blob/09c1410642fa0395ca234571980093bc5c7f2ef5/src/models/qwen4exp.cpp | graphe de calcul : types de couches (l. 151-159), tenseurs (l. 266-289), porte sigmoïde du GDN (l. 706-716), indexeur QSA (l. 811-948), attention (l. 1010-1085), GDN (l. 1087-1217) |
| llama.cpp, `conversion/qwen4exp.py` et `conversion/qwen.py` | même commit | ce que le convertisseur fait aux poids : `-exp(A_log)`, `+1` sur les normes zéro-centrées, réordonnancement des têtes V (classe `_LinearAttentionVReorderBase`, l. 483-716 de `qwen.py`), découpe de `index_qk_proj` |
| llama.cpp, `ggml/src/ggml-cpu/ops.cpp` | même commit | noyau de référence de la règle delta (`ggml_compute_forward_gated_delta_net`, l. 11269+), `ssm_conv`, RoPE multi-sections (l. 6352-6420) ; `src/models/models.h` l. 13-18 (norme L2) ; `unary-ops.cpp` l. 80 (softplus) |
| Transformers, `models/qwen4_exp/modeling_qwen4_exp.py` (+ `modular_…`, `configuration_…`) | `huggingface/transformers@89a04c18a28832544254ba735c90aac2694cf989` — https://github.com/huggingface/transformers/tree/89a04c18a28832544254ba735c90aac2694cf989/src/transformers/models/qwen4_exp | implémentation de référence : RoPE (l. 88-151), normes (l. 154-198), règle delta par morceaux (l. 318-457) et récurrente (l. 460-533), GDN (l. 536-676), indexeur QSA (l. 724-841), attention (l. 881-965) |
| Configuration officielle | `Qwen/Qwen3.8-Flash-Next`, révision `812d96e10a0dd82b69d749e68693698cf6c36daa` — https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json | `output_gate_type: "sigmoid"`, `partial_rotary_factor: 0.25`, `mrope_interleaved: true`, `mrope_section [11,11,10]`, `rope_theta 1e7`, `rms_norm_eps 1e-6`, `indexer_*`, `mamba_ssm_dtype: float32`, `layer_types` |
| mlx-lm, `mlx_lm/models/qwen4_exp/layers.py`, `mlx_lm/layers/recurrent.py`, `mlx_lm/kernels/gated_delta.py` (et `models/qwen3_next/`) | `ml-explore/mlx-lm@6fe0ce48c90cec11f2c305830ceba461051c33b2` — https://github.com/ml-explore/mlx-lm/tree/6fe0ce48c90cec11f2c305830ceba461051c33b2/mlx_lm | une implémentation MLX **complète** de `qwen4_exp` existe déjà (à lire avant d'écrire la nôtre) ; noyau Metal de la règle delta ; astuce `normalize_qk` |
| Strata, `docs/GDN_CONTRACT.md`, `docs/QSAROWS.md`, `engine/include/strata/kernels/qsa.hpp`, `mrope.hpp` | `Niko1221/Strata@c234774038d1c9249cb33637d27b895d47b39786` | moteur qui lit ces mêmes GGUF : confirme l'appariement `vh % 16`, le plafond de 2051 cellules, la porte sigmoïde, l'ordre `[q | porte]` par tête, le GQA par division entière |
| Strata, `docs/DETAILS.md`, `docs/MAC.md` | même commit | contexte d'exploitation (état DeltaNet ≈ 118 Mo, découpage des prompts, égalités de top-k) ; rien de plus sur les maths |
| Billet https://huggingface.co/blog/moe-expert-streaming | 2026-11-18 | contexte seulement (noyaux Metal pour GDN et hyper-connexions, attention sur les blocs sélectionnés) ; aucune équation |
| Fichier GGUF local | lecture de l'en-tête et de quelques tenseurs F32 de quelques Ko, jamais du fichier entier | vérification des conventions de stockage (§2.3) |

La copie de llama.cpp vendue par ollama n'a pas été consultée : `ggml-org/llama.cpp` contient déjà l'architecture.
Aucun modèle n'a été lancé.

---

## 2. Conventions

### 2.1 Notation

- `x` : vecteur d'entrée du bloc, dimension `D = 2560`. Pour un prompt : matrice `[T, 2560]`.
- `p` : position absolue du jeton dans la séquence, **en partant de 0**.
- `W·x` : produit matrice-vecteur. Un tenseur GGUF affiché `[ne0, ne1]` (par ex. `attn_qkv [2560, 10240]`) est une
  matrice numpy de forme `(ne1, ne0) = (10240, 2560)` : `ne0` est la dimension d'entrée (la plus rapide en mémoire),
  `y = W @ x` donne 10240 sorties.
- `rmsnorm(u) = u / sqrt(mean(u²) + 1e-6)` sur le dernier axe indiqué.
- `l2norm(u) = u / sqrt(sum(u²) + 1e-6)` (epsilon **dans** la racine, ajouté à la somme et non à la moyenne).
- `softplus(u) = log(1 + exp(u))`, et `u` lui-même pour `u > 20` (seuil de PyTorch et de ggml).

### 2.2 Interface des blocs avec le reste du réseau

Ce modèle n'a **pas** de RMSNorm d'entrée propre aux blocs d'attention (pas d'`attn_norm`) : l'entrée `x` est la
sortie du mélangeur d'hyper-connexions (`hc_attn_*`), qui contient la normalisation. La sortie du bloc (vecteur de 2560)
n'est pas ajoutée directement au résidu : elle est injectée dans les 4 flux résiduels avec les poids
`2·sigmoid(inject)` (llama.cpp `build_hc_combine`). Le bloc d'attention lui-même est donc une fonction pure
`x (2560) → y (2560)` plus la mise à jour de son cache.

### 2.3 Ce que le convertisseur a déjà fait aux poids (vérifié dans le fichier)

| Tenseur GGUF | Origine HF | Transformation appliquée à la conversion | Dans notre moteur |
|---|---|---|---|
| `ssm_a` [48] | `A_log` | `-exp(A_log)` (+ réordonnancement des têtes V) | utiliser tel quel, **ne pas** refaire `-exp` |
| `ssm_dt.bias` [48] | `dt_bias` | renommé (+ réordonnancement V) | tel quel |
| `ssm_conv1d` [4, 10240] | `conv1d.weight` [10240, 1, 4] | `squeeze` (+ réordonnancement des canaux V) | tableau numpy `(10240, 4)` : `w[c, k]`, `k = 3` = jeton courant |
| `ssm_norm` [128] | `linear_attn.norm.weight` (poids ordinaire, initialisé à 1) | **aucune** (le `+1` est explicitement exclu) | multiplier |
| `attn_q_norm`, `attn_k_norm` [256] | `q_norm`, `k_norm` (zéro-centrés : HF fait `x̂ * (1 + w)`) | `+1` | multiplier directement |
| `indexer.q_norm`, `indexer.k_norm` [128] | `indexer.q_layernorm`, `k_layernorm` (zéro-centrés) | `+1` | multiplier directement |
| `indexer.q_proj` [2560, 512], `indexer.k_proj` [2560, 128] | `index_qk_proj` [640, 2560] | coupé : 512 premières lignes = q, 128 dernières = k | — |
| `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out` | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` | têtes V réordonnées (§4.3) | voir §4.3 |
| `attn_q` [2560, 12288], `attn_k`, `attn_v`, `attn_output` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | aucune | tel quel |

Contrôle fait sur le fichier (en-tête lu, puis quelques Ko par tenseur) :
`blk.0.ssm_a` ∈ [-158, -0.028] (toutes négatives, donc bien `-exp(A_log)`) ; `blk.0.ssm_norm` moyenne 0,97 ;
`blk.3.attn_q_norm` moyenne 1,28 et `attn_k_norm` 1,27 (donc `1 + w` déjà appliqué) ; `blk.3.indexer.q_norm` 0,96 et
`k_norm` 0,96 (idem) ; `blk.0.ssm_conv1d` de forme ggml `[4, 10240]` en F32.

---

## 3. Quelle couche est de quel type

Le GGUF n'a pas de clé `attention.recurrent_layers` ; llama.cpp applique donc la règle par défaut
(`qwen4exp.cpp` l. 151-159) : une couche `il` est récurrente (GDN) si `(il + 1) % full_attention_interval != 0`,
avec `full_attention_interval = 4`. Le `layer_types` de la configuration officielle donne la même liste, et le tableau
`compress_ratios` du GGUF vaut 4 exactement aux mêmes indices.

```
GDN  : 0 1 2   4 5 6   8 9 10   12 13 14   16 17 18   20 21 22   24 25 26   28 29 30   32 33 34   36 37 38   40 41 42   44 45 46
QSA  : 3 7 11 15 19 23 27 31 35 39 43 47
```

Repères annexes : la PLE (`ple.layers = [1]`, indice 0-based ; `ple_layer_ids = [2]` en 1-based côté HF) est sur la
couche 1, une couche GDN ; le bloc MTP (prédiction multi-jetons, hors sujet ici) est lui aussi une attention QSA.

---

## 4. Bloc Gated DeltaNet (36 couches)

### 4.1 Tenseurs

| Tenseur | Forme ggml | Forme numpy | Type dans ce fichier | Rôle |
|---|---|---|---|---|
| `attn_qkv.weight` | [2560, 10240] | (10240, 2560) | IQ4_XS / Q3_K / Q4_K / Q2_0 selon la couche | projection vers `q (2048) ‖ k (2048) ‖ v (6144)` |
| `attn_gate.weight` | [2560, 6144] | (6144, 2560) | Q3_K / Q4_K / IQ4_XS / Q2_0 | `z`, l'entrée de la porte de sortie (48 × 128) |
| `ssm_beta.weight` | [2560, 48] | (48, 2560) | BF16 | `beta` brut, un scalaire par tête v |
| `ssm_alpha.weight` | [2560, 48] | (48, 2560) | BF16 | `alpha` (le « dt » brut), un scalaire par tête v |
| `ssm_dt.bias` | [48] | (48,) | F32 | biais ajouté à `alpha` avant softplus |
| `ssm_a` | [48] | (48,) | F32 | `-exp(A_log)`, toujours < 0 |
| `ssm_conv1d.weight` | [4, 10240] | (10240, 4) | F32 | convolution causale en profondeur, 4 prises |
| `ssm_norm.weight` | [128] | (128,) | F32 | gain de la RMSNorm par tête, partagé par les 48 têtes |
| `ssm_out.weight` | [6144, 2560] | (2560, 6144) | Q8_0 (les 36 couches) | projection de sortie |

Dimensions : `n_k = ssm.group_count = 16`, `d_k = ssm.state_size = 128`, `n_v = ssm.time_step_rank = 48`,
`d_v = d_k = 128` (llama.cpp prend `head_v_dim = ssm_d_state`), `ssm.inner_size = 48 × 128 = 6144`,
canaux de convolution `C = 2·16·128 + 48·128 = 10240`, noyau `ssm.conv_kernel = 4`.

### 4.2 Constantes

| Constante | Valeur | Où |
|---|---|---|
| epsilon de la norme L2 de q et k | `1e-6`, ajouté à `sum(u²)` | HF `l2norm(eps=1e-6)` ; llama.cpp `build_gdn_l2_norm(eps = 1e-6)` qui vaut exactement la même chose |
| échelle de q | `1/√128` | HF multiplie q ; llama.cpp multiplie la sortie, c'est équivalent |
| epsilon de la RMSNorm de sortie | `1e-6` | `attention.layer_norm_rms_epsilon` |
| activation de la convolution | SiLU sur les 10240 canaux (v compris) | `hidden_act = silu` |
| activation de la porte de sortie | **sigmoïde** | `output_gate_type = "sigmoid"` ; llama.cpp l. 711 |
| beta | `sigmoid(beta_brut)` dans ]0, 1[ (pas de ×2) | |
| type de l'état | float32 | config `mamba_ssm_dtype: float32` |

### 4.3 Le piège principal : l'ordre des têtes V dans le GGUF

Dans les poids HF, les 48 têtes v sont rangées **par groupe** de la tête k qu'elles utilisent :
`[k0: v0 v1 v2 | k1: v3 v4 v5 | …]`, donc la tête v `j` utilise la tête k `j // 3` (HF, FLA et mlx-lm font
`repeat_interleave` / `mx.repeat`).

Le convertisseur de llama.cpp (`_LinearAttentionVReorderBase`, dont hérite la classe `Qwen4ExpTextModel`) permute ces
têtes en ordre **tuilé** pour que ggml puisse diffuser q/k par simple répétition : la tête GGUF
`j' = r·16 + g` (r ∈ {0,1,2}, g ∈ 0..15) est la tête HF `g·3 + r`, et elle utilise la tête k `g = j' % 16`.
La même permutation est appliquée de façon cohérente aux lignes v de `attn_qkv`, aux canaux v de `ssm_conv1d`,
aux lignes de `attn_gate`, `ssm_alpha`, `ssm_beta`, à `ssm_a`, à `ssm_dt.bias` et aux colonnes de `ssm_out`.
Le noyau ggml lit d'ailleurs q et k à l'indice `iv1 % neq1` (`ops.cpp`), et Strata écrit noir sur blanc
« Value head vh uses key head qh = vh % HK (NOT vh / 3) ».

Conséquence pour nous, avec les poids du GGUF tels quels :

- **répéter q et k en tuile** : `q48 = concat([q16, q16, q16], axe des têtes)` (MLX : `mx.tile` ou `mx.concatenate`),
  puis tout le reste (v, z, alpha, beta, `ssm_a`, `ssm_dt.bias`, `ssm_out`) s'utilise dans l'ordre du fichier ;
- si l'on réutilise le noyau Metal de mlx-lm (qui calcule `hk = hv / (Hv/Hk)`), lui passer q et k déjà tuilés à 48
  têtes : il fait alors `hk = hv`, ce qui est exact ;
- ne **pas** tenter de re-permuter les poids quantifiés vers l'ordre HF : les lignes se permutent sans souci, mais les
  colonnes de `ssm_out` sont un mélange de blocs (Q8_0 ici, blocs de 32, ça passerait ; un K-quant à super-blocs de 256
  ne passerait pas). Tuiler q/k coûte trois fois rien.

Pour comparer avec une implémentation HF/FLA/mlx-lm (tests), il faut un adaptateur qui remet les têtes v dans l'ordre
groupé : `hf = gguf[perm]` avec `perm[g·3 + r] = r·16 + g`.

### 4.4 Génération : un jeton (passe avant exacte)

État par couche et par séquence :
`conv_state` : `[3, 10240]` float32, les 3 dernières entrées **brutes** (avant SiLU) de la convolution, zéros au départ ;
`S` : `[48, 128, 128]` float32, une matrice `S_j ∈ R^{d_k × d_v}` par tête v, zéros au départ.

```
entrée : x ∈ R^2560 (sortie du mélangeur HC), conv_state, S

# 1. Projections (quatre matmuls indépendants sur le même x)
qkv   = W_qkv   · x            # 10240
z     = W_gate  · x            # 6144  -> [48, 128]
b     = W_beta  · x            # 48
a     = W_alpha · x            # 48

# 2. Convolution causale en profondeur, 4 prises, puis SiLU
fen        = [conv_state[0], conv_state[1], conv_state[2], qkv]      # [4, 10240], le plus ancien en premier
c          = Σ_{k=0..3} w_conv[:, k] * fen[k]                         # w_conv de forme (10240, 4)
conv_state = fen[1:4]                                                 # garder les 3 dernières entrées BRUTES
c          = silu(c)

# 3. Découpe (ordre du fichier : q | k | v)
q = c[0:2048].reshape(16, 128)
k = c[2048:4096].reshape(16, 128)
v = c[4096:10240].reshape(48, 128)

# 4. Normes de q et k, par tête
q = l2norm(q) / sqrt(128)
k = l2norm(k)

# 5. Portes scalaires, par tête v (en float32)
beta  = sigmoid(b)                                   # 48
g     = ssm_a * softplus(a + ssm_dt_bias)            # 48, toujours <= 0
gamma = exp(g)                                       # décroissance dans ]0, 1]

# 6. Règle delta à porte, pour chaque tête v j = 0..47 (ordre GGUF)
kh   = j % 16                                        # PAS j // 3, voir §4.3
S_j  = gamma_j * S_j                                 # [128 (k), 128 (v)]
err  = v_j - S_jᵀ · k_kh                             # 128 : ce que la mémoire prédit déjà est retiré
S_j  = S_j + k_kh ⊗ (beta_j * err)                   # mise à jour de rang 1
o_j  = S_jᵀ · q_kh                                   # lecture APRÈS la mise à jour

# 7. RMSNorm par tête, gain, porte sigmoïde
y_j = rmsnorm(o_j) * ssm_norm * sigmoid(z_j)         # sur les 128 valeurs de la tête j, eps 1e-6

# 8. Projection de sortie
y = W_out · concat_j(y_j)                            # 6144 -> 2560
```

Écrit en une ligne : `S_t = γ_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ`, puis `o_t = S_tᵀ q_t`.

Remarques d'ordre :

- La norme L2 est appliquée **après** la convolution et la SiLU, tête par tête (16 têtes de 128), pas sur les 2048
  valeurs d'un bloc.
- `dt_bias` est **dans** le softplus, `ssm_a` **dehors**. Pas de bornes `time_step_limit` ici.
- HF fait l'ordre « RMSNorm → × poids → × activation(porte) » ; llama.cpp idem (`build_norm` puis `ggml_mul`).
  La RMSNorm porte sur chaque tête de 128, pas sur les 6144.
- Disposition mémoire de `S` : HF utilise `[tête, d_k, d_v]` (celle de ce document), mlx-lm `[tête, d_v, d_k]`,
  llama.cpp stocke la transposée (`s_out[j*S_v + i] = S[i][j]`). Le calcul est le même, il faut juste rester cohérent.

### 4.5 Lecture d'un prompt

Les étapes 1 à 5 et 7 à 8 sont des opérations par jeton : on les fait sur la matrice `[T, ·]` d'un coup. Seule la
convolution (dépendance sur 3 jetons) et la récurrence (étape 6) demandent un traitement particulier.

**Convolution sur un prompt.** On concatène `conv_state` (3 lignes) devant les `T` lignes brutes de `qkv` : tableau
`[T + 3, 10240]` ; la sortie du jeton `t` est `Σ_k w[:, k] * fen[t + k]`. Le nouvel `conv_state` est formé des 3
dernières lignes brutes du tableau concaténé (si `T < 3`, il contient encore une partie de l'ancien état).

**Récurrence, option A (séquentielle).** Exécuter l'étape 6 pour `t = 0..T-1` dans un seul noyau. C'est ce que fait
mlx-lm pour tous ses modèles GDN (noyau Metal `gated_delta_kernel` : une grille `(32, d_v, B·H_v)`, chaque fil garde
4 éléments d'une ligne de `S` en registres et boucle sur les `T` jetons). C'est exact, simple et déjà rapide ; c'est le
point de départ recommandé. Attention : dans ce noyau, `g` est **déjà la décroissance** `exp(g)` (mlx-lm calcule
`compute_g = exp(-exp(A_log)·softplus(a + dt_bias))`), et q/k doivent être tuilés (§4.3).

**Récurrence, option B (par morceaux, « chunked », pour aller plus vite).** Forme WY / « UT transform » utilisée par
FLA et par `torch_chunk_gated_delta_rule` de HF, avec des morceaux de `L = 64` jetons. Pour une tête v, sur un morceau
de jetons `i = 1..L` (`Q, K ∈ R^{L×128}` déjà normés, Q déjà multipliée par `1/√128` ; `V ∈ R^{L×128}` ;
`β, g ∈ R^L` ; état d'entrée `S₀`) :

```
G_i      = Σ_{s ≤ i} g_s                                   (somme cumulée DANS le morceau, en log)
Δ_ij     = exp(G_i − G_j) si j ≤ i, sinon 0                 (calculer G_i − G_j d'abord, exp ensuite)
A_ij     = β_i (k_i · k_j) Δ_ij  si j < i, sinon 0          (strictement triangulaire inférieure)
T⁻¹      = (I + A)⁻¹                                        (unitriangulaire inférieure)
U        = T⁻¹ · diag(β) · V                                ([L, d_v], les « nouvelles valeurs »)
W        = T⁻¹ · diag(β ⊙ exp(G)) · K                       ([L, d_k])
V'       = U − W · S₀                                       (correction delta vis-à-vis de l'état d'entrée)
O        = diag(exp(G)) · Q · S₀  +  ((Q Kᵀ) ⊙ Δ) · V'      (sortie du morceau, [L, d_v])
S_L      = exp(G_L) · S₀  +  (diag(exp(G_L − G)) · K)ᵀ · V' (état de sortie)
```

`Δ` inclut la diagonale (Δ_ii = 1) pour `O`, mais `A` est strictement inférieure. Le dernier morceau se complète avec
des zéros (k = v = 0, β = 0, g = 0), ce qui ne modifie ni l'état ni les sorties utiles.

Pseudo-code MLX (une couche, 48 têtes en parallèle, tout en float32) :

```
def gdn_par_morceaux(q, k, v, g, beta, S, L=64):
    # q, k : [48, T, 128] (déjà tuilées, normées, q × 1/√128) ; v : [48, T, 128] ; g, beta : [48, T] ; S : [48, 128, 128]
    compléter T à un multiple de L avec des zéros
    incl   = tril(ones(L, L))          # j <= i
    strict = tril(ones(L, L), -1)      # j <  i
    pour chaque morceau c :
        Q, K, V, gc, b = tranches [48, L, ·]
        G   = cumsum(gc, axis=-1)                                   # [48, L]
        D   = G[:, :, None] - G[:, None, :]                         # [48, L, L]
        Dx  = where(incl, exp(where(incl, D, 0)), 0)                # masquer AVANT exp (sinon débordement)
        A   = b[:, :, None] * (K @ Kᵀ) * Dx * strict
        Ti  = inverse_unitriangulaire(I + A)
        U   = Ti @ (b[..., None] * V)
        W   = Ti @ ((b * exp(G))[..., None] * K)
        Vn  = U - W @ S
        O   = (Q * exp(G)[..., None]) @ S + ((Q @ Kᵀ) * Dx) @ Vn
        S   = exp(G[:, -1])[:, None, None] * S + (K * exp(G[:, -1:] - G)[..., None])ᵀ @ Vn
        sortie[c] = O
    return sortie[:T], S
```

Pour `inverse_unitriangulaire` : substitution avant (64 pas, ce que fait HF à l'export), ou, sans boucle, la formule
de doublement valable parce que `A` est nilpotente (`A⁶⁴ = 0`) :
`(I + A)⁻¹ = (I − A)(I + A²)(I + A⁴)(I + A⁸)(I + A¹⁶)(I + A³²)` — 5 élévations au carré et 5 produits de matrices 64×64.
Je ne suis pas sûr que `mx.linalg.solve_triangular` / `mx.linalg.inv` tournent sur le GPU dans notre version de MLX
(ils étaient réservés au flux CPU) : à vérifier, la formule de doublement évite la question.

Cette forme a été vérifiée numériquement (Python pur, float64, morceaux de 16, trois régimes de décroissance dont un
très rapide) contre la récurrence séquentielle : écart maximal ≈ 1e-15 sur les sorties et l'état, avec la substitution
comme avec le doublement. En float32 sur GPU, attendre des écarts d'arrondi (Strata accepte ~2e-3 relatif sur la
sortie FP16 normalisée et ~1e-4 sur l'état pour ses variantes par morceaux).

**Prompt découpé en plusieurs appels.** `S` et `conv_state` passent d'un appel à l'autre ; le découpage en morceaux de
64 est interne à un appel et ne dépend pas de l'alignement des positions.

### 4.6 État à conserver

| Élément | Taille par couche | Total 36 couches |
|---|---|---|
| `S` : 48 × 128 × 128 float32 | 3 Mio | 108 Mio |
| `conv_state` : 3 × 10240 float32 | 120 Kio | 4,2 Mio |

Soit ≈ 112 Mio (≈ 118 Mo, le chiffre que donne Strata). Taille fixe, indépendante de la longueur du contexte. Pour
reprendre une conversation, il faut sauvegarder cet état tel qu'il était après le dernier jeton conservé (on ne peut pas
« retirer » des jetons d'un état récurrent).

### 4.7 Pièges du bloc GDN

1. Appariement des têtes v → k : `j % 16` avec les poids du GGUF (§4.3). Avec `j // 3`, le modèle produit du charabia
   sans aucune erreur visible.
2. `ssm_a` est déjà négatif : ne pas refaire `-exp(·)`.
3. Porte de sortie **sigmoïde** ; la SiLU ne sert qu'après la convolution. Le code Qwen3-Next / Qwen3.5 de mlx-lm
   utilise SiLU pour la porte : ne pas le recopier tel quel.
4. `ssm_norm` n'est pas zéro-centré (pas de `1 + w`) ; les normes q/k de l'attention et de l'indexeur le sont, mais le
   `+1` est déjà dans le fichier. Dans notre code : multiplier directement par le poids lu, partout.
5. L'état de convolution contient les entrées **brutes** (avant SiLU) des 10240 canaux, v compris.
6. Le facteur `1/√128` sur q ne doit être appliqué qu'une fois (q ou sortie, pas les deux).
7. La lecture `o = Sᵀ q` se fait avec l'état **mis à jour** par le jeton courant.
8. Calculer `g`, `beta`, les normes et la récurrence en float32 ; `exp(g)` peut valoir 0 (têtes à oubli très rapide,
   `ssm_a` jusqu'à −158) : c'est normal et sans danger, à condition de ne jamais diviser par `exp(G_j)` dans la forme par
   morceaux.
9. Pour un lot avec bourrage à gauche, HF met à zéro les entrées de bourrage avant la convolution
   (`apply_mask_to_padding_states`) ; pour une séquence unique, sans objet.

---

## 5. Bloc d'attention complète « QSA » (12 couches)

### 5.1 Tenseurs

| Tenseur | Forme ggml | Forme numpy | Type dans ce fichier | Rôle |
|---|---|---|---|---|
| `attn_q.weight` | [2560, 12288] | (12288, 2560) | Q3_K / IQ4_XS / Q2_0 | requêtes **et** porte de sortie : 24 têtes × [q (256) ‖ porte (256)] |
| `attn_k.weight` | [2560, 512] | (512, 2560) | IQ4_XS, Q3_K, Q4_K, Q5_K, Q6_K selon la couche | 2 têtes kv × 256 |
| `attn_v.weight` | [2560, 512] | (512, 2560) | IQ4_XS, Q3_K, Q4_K, Q5_K, Q6_K selon la couche | 2 têtes kv × 256 |
| `attn_q_norm.weight` | [256] | (256,) | F32 | gain RMSNorm des têtes q (`1 + w` déjà appliqué) |
| `attn_k_norm.weight` | [256] | (256,) | F32 | gain RMSNorm des têtes k (idem) |
| `attn_output.weight` | [6144, 2560] | (2560, 6144) | Q8_0 | projection de sortie |
| `indexer.q_proj.weight` | [2560, 512] | (512, 2560) | BF16 | requêtes de l'indexeur, 4 têtes × 128 |
| `indexer.k_proj.weight` | [2560, 128] | (128, 2560) | BF16 | clé (unique) de l'indexeur, 128 |
| `indexer.q_norm.weight` | [128] | (128,) | F32 | gain RMSNorm des requêtes de l'indexeur (`1 + w` appliqué) |
| `indexer.k_norm.weight` | [128] | (128,) | F32 | gain RMSNorm des clés **poolées** de l'indexeur (idem) |

Il n'existe **aucun** tenseur de compression (pas de `compressor`, pas de `weights_proj` par tête d'indexeur comme chez
DeepSeek) : la mise en blocs est une simple moyenne et la pondération des têtes de l'indexeur est une constante.

### 5.2 Constantes

| Constante | Valeur |
|---|---|
| têtes q / kv | 24 / 2, groupes de 12 (`kv = h // 12`) |
| dimension de tête | 256 (q, k, v) |
| échelle de l'attention | `1/√256 = 0,0625` (pas de clé `attention.scale` dans le GGUF ; HF `scaling = head_dim^-0.5`) |
| epsilon RMSNorm (q, k, indexeur) | `1e-6` |
| RoPE | 64 dimensions tournées (`rope.dimension_count = 64` = 256 × 0,25), NEOX, base `1e7`, sections `[11, 11, 10, 0]` entrelacées |
| indexeur | 4 têtes × 128, 1 tête de clé, bloc de 4 (`compress_ratios`), budget 2048 jetons = 512 blocs (`indexer.top_k`) |
| pondération des têtes de l'indexeur | `1/√128` identique pour toutes (aucun poids appris) |

### 5.3 Génération : un jeton à la position `p`

```
entrée : x ∈ R^2560 ; caches de la couche : K_cache, V_cache [n, 2, 256] ; idx_raw [n, 128] ; idx_pool [n_blocs, 128]

# 1. Projections
qg = W_q · x  -> reshape [24, 512]
q, porte = qg[:, :256], qg[:, 256:]          # découpe PAR TÊTE : [q_h | porte_h], ni « tout q puis toute la porte »,
                                             # ni entrelacement élément par élément
k = (W_k · x).reshape(2, 256)
v = (W_v · x).reshape(2, 256)

# 2. Normes par tête (avant la RoPE ; v n'est ni normé ni tourné)
q = rmsnorm(q) * attn_q_norm                 # sur 256, eps 1e-6
k = rmsnorm(k) * attn_k_norm

# 3. RoPE sur les dimensions 0..63 de chaque tête, position p (§5.4)
q, k = rope64(q, p), rope64(k, p)

# 4. Cache
ajouter k, v au cache K/V (k déjà normé et tourné)

# 5. Indexeur : ensemble des positions visibles Sel(p) (§5.5)
Sel = selection_qsa(x, p)                    # = {0..p} tant que (p+1)//4 <= 512

# 6. Attention GQA
pour h = 0..23 :
    kv = h // 12
    s_t = (q_h · K_cache[t, kv]) / 16       pour t ∈ Sel
    w   = softmax(s)                         # sur Sel seulement
    o_h = Σ_t w_t V_cache[t, kv]

# 7. Porte de sortie (oui, il y en a une) puis projection
o = concat_h(o_h) * sigmoid(concat_h(porte_h))      # 6144, porte élément par élément
y = W_o · o                                          # 6144 -> 2560
```

C'est la « gated attention » de Qwen3-Next : la porte vient de la même projection que q et s'applique élément par
élément, après l'attention et avant `attn_output`.

### 5.4 RoPE exacte

Pour une tête `u` (256 dims pour l'attention, 128 pour l'indexeur) et une position `p`, pour `i = 0..31` :

```
θ_i   = p · 1e7^(−2i/64)            (= p · 10^(−7i/32))
u'_i      = u_i · cos θ_i − u_{i+32} · sin θ_i
u'_{i+32} = u_{i+32} · cos θ_i + u_i · sin θ_i
u'_d      = u_d                       pour d = 64..(dim−1)
```

C'est la variante « NEOX » (on fait tourner la paire `(i, i+32)`, moitiés de la tranche de 64), pas la variante
« traditionnelle » GPT-J qui fait tourner les dimensions voisines `(2i, 2i+1)`. En MLX :
`mx.fast.rope(u, 64, traditional=False, base=1e7, scale=1.0, offset=p)` sur un tableau `[..., L, dim]` (l'avant-dernier
axe est l'axe des positions).

La M-RoPE entrelacée (`LLAMA_ROPE_TYPE_IMROPE`, `rope.dimension_sections = [11, 11, 10, 0]`) prend, pour la paire `i`,
la position du flux `i % 3` (0 = temps, 1 = hauteur, 2 = largeur) ; les trois bornes (33, 33, 30) sont toujours
respectées pour `i < 32`. Pour du texte, les trois flux valent `p` : la M-RoPE est **exactement** la RoPE ci-dessus.
Elle ne diffère que pour les jetons d'image (positions 2D). Ce cas est traité depuis le lot V1 bis
(`docs/multiplateforme.md`), d'après `transformers` (`models/qwen4_exp`) :
- une image commencée à la position `r0` met son jeton (ligne, colonne) en `(r0, r0 + ligne, r0 + colonne)`, et le
  texte reprend ensuite à `r0 + max(gh, gw)` ;
- les requêtes et les clés de l'attention, comme les requêtes de l'indexeur, prennent la position 3D de leur jeton ;
- la clé d'un bloc de l'indexeur prend celle de son **premier** jeton, `4b` (`group_starts`), et non `4b` lui-même.
Côté Mac, voir `blocs/qsa.py` (`_rope_3d`, table `modele.Etat.rope`) ; côté PC, `architectures/qwen4exp_f.py`.

Précision : HF calcule `inv_freq` puis `p · inv_freq` en float32 et convertit cos/sin au type des activations (bf16) ;
llama.cpp calcule l'angle en float32 par multiplications successives. Les deux diffèrent un peu aux grandes positions ;
calculer les angles en float32 (ou mieux, une table en float64) suffit.

### 5.5 L'indexeur QSA (Qwen Sparse Attention)

Le principe ressemble au « lightning indexer » de DeepSeek (V3.2), avec trois différences : les clés sont **mises en
blocs de 4 jetons** avant le score, les têtes ne sont pas pondérées par des poids appris, et la sélection se fait par
**blocs entiers** plus la queue incomplète.

**Ce qui est stocké pour chaque jeton `t`** (dans chaque couche QSA) : sa clé brute
`k_raw[t] = W_idx_k · x_t ∈ R^128`, **sans norme ni RoPE**.

**Clé d'un bloc** `b` (jetons `4b, 4b+1, 4b+2, 4b+3`), calculée une fois quand le bloc est complet (quand `t % 4 == 3`) :

```
K_bloc[b] = rope64( rmsnorm( moyenne(k_raw[4b .. 4b+3]) ) * indexer.k_norm , position = 4b )
```

dans cet ordre : moyenne des clés brutes, puis RMSNorm, puis RoPE à la position du **premier** jeton du bloc.
Tourner les clés avant la moyenne, ou à la position du dernier jeton, donne des formes et des ordres de grandeur
plausibles mais des sélections fausses.

**Requêtes de l'indexeur** pour le jeton à la position `p` :

```
qi = (W_idx_q · x).reshape(4, 128)
qi = rmsnorm(qi) * indexer.q_norm              # par tête de 128
qi = rope64(qi, p)
```

**Score et sélection** pour le jeton `p` :

```
n_c   = (p + 1) // 4                           # blocs complets visibles (tous leurs jetons sont <= p)
score[b] = ( Σ_{h=0..3} ReLU(qi_h · K_bloc[b]) ) / √128      pour b = 0..n_c−1
           # ReLU par tête PUIS somme ; pas de softmax ; le 1/√128 ne change pas le classement
top   = les min(512, n_c) blocs de score le plus élevé
Sel(p) = ⋃_{b ∈ top} {4b, 4b+1, 4b+2, 4b+3}  ∪  {4·n_c, …, p}      # la queue : 0 à 3 jetons, toujours gardée
```

Taille maximale de `Sel(p)` : `512·4 + 3 = 2051` cellules. L'attention (§5.3 étape 6) se fait sur `Sel(p)` seulement :
les cellules non retenues ont un poids exactement nul.

Détails qui comptent :

- Les blocs sont formés dans l'ordre des jetons à partir du début de la séquence (`[0-3], [4-7], …`).
- Le jeton courant n'est pas toujours vu : si `(p + 1) % 4 == 0`, il est le dernier jeton d'un bloc complet, la queue
  est vide, et ce bloc n'est gardé que s'il fait partie du top 512. La référence HF, llama.cpp, mlx-lm et Strata font
  tous ainsi : ne pas « forcer » le bloc courant.
- Égalités de score : HF utilise `torch.topk` (ordre non spécifié), llama.cpp `ggml_top_k` (non ordonné), Strata
  départage par indice croissant. Cela ne touche que des égalités exactes, rares.
- Précision : HF calcule la moyenne en float32 puis la reconvertit en bf16 avant la norme, et les scores en float32 ;
  llama.cpp et Strata gardent tout en float32 (Strata insiste : la frontière de sélection est sensible). Faire tout
  l'indexeur en float32.

### 5.6 Que veut dire `compress_ratios = 4` ?

Le tableau `qwen4exp.attention.compress_ratios` (0 pour les couches GDN, 4 pour les couches QSA) correspond à
`indexer_compress_ratio = 4` de la configuration HF. llama.cpp le lit dans la variable `dsv4_compress_ratios`, nom
hérité de DeepSeek-V4, mais ici :

- le cache K/V de l'attention garde **tous** les jetons, en pleine résolution (aucune compression) ;
- seul l'indexeur travaille sur des « blocs compressés » : une clé moyenne pour 4 jetons. Le coût du score passe de
  `n` à `n/4` produits scalaires, et la sélection se fait par blocs contigus de 4 jetons (meilleure localité mémoire) ;
- il n'y a aucun poids de compression : la « compression » est la moyenne arithmétique.

llama.cpp exige un seul ratio pour toutes les couches QSA, supérieur à 1 et divisant le budget (2048 / 4 = 512 blocs).

### 5.7 Peut-on ignorer l'indexeur pour un contexte court ? Oui, jusqu'à 2051 jetons, exactement.

Si `n_c = (p + 1) // 4 ≤ 512`, alors `top` contient **tous** les blocs complets visibles, et
`Sel(p) = {0, …, 4·n_c − 1} ∪ {4·n_c, …, p} = {0, …, p}` : c'est l'attention causale dense, au bit près (même
softmax sur le même ensemble). La condition `(p + 1) // 4 ≤ 512` équivaut à `p + 1 ≤ 2051`, soit `p ≤ 2050`.
À `p + 1 = 2052`, il y a 513 blocs complets et la queue est vide : un bloc est écarté, la sélection commence à compter.

- mlx-lm prend la borne prudente `longueur du cache ≤ 2048` ; Strata note que la vraie borne est 2051. Les deux sont
  exactes ; 2048 est plus simple.
- **Mais il faut calculer et stocker `k_raw` dès le premier jeton**, dans les 12 couches, même quand l'indexeur ne
  sert pas encore : au moment où la conversation dépasse 2051 jetons, il faut les clés de blocs de tout le passé, et
  on ne peut pas les recalculer sans les entrées `x` de chaque couche. Le coût est minime (un produit 2560 → 128 par
  couche et par jeton). Les requêtes de l'indexeur (`W_idx_q`) et les scores peuvent, eux, être sautés.
- Les clés de blocs `K_bloc` peuvent être calculées paresseusement (toutes d'un coup au premier dépassement) ou au fil
  de l'eau ; le résultat est le même.

### 5.8 Lecture d'un prompt (prefill)

Pour un appel qui traite les positions `p0 … p0+T−1` (le prompt entier ou un morceau) :

```
1. Q, porte, K, V pour les T jetons (étapes 1-3 de §5.3, en matrices) ; ajouter K, V au cache.
2. k_raw des T jetons -> ajouter au cache de clés brutes.
   Pour chaque bloc b complété par cet appel (4b+3 dans [p0, p0+T−1]) : calculer K_bloc[b] (§5.5).
   Un bloc peut chevaucher deux appels : on pool quand il est complet, peu importe d'où viennent ses jetons.
3. Si (p0 + T) // 4 <= 512 : masque = causal ordinaire, attention dense, fin.
4. Sinon :
   qi = requêtes de l'indexeur des T jetons (norme, RoPE aux positions p0 + t)          # [T, 4, 128]
   scores[t, b] = Σ_h ReLU(qi[t, h] · K_bloc[b]) / √128                                 # [T, n_blocs]
   scores[t, b] = −∞ si b >= n_c(t) = (p0 + t + 1) // 4                                  # visibilité par ligne
   top[t] = argpartition(−scores[t], 511)[:512]      puis ÉCARTER les blocs invisibles choisis par défaut
            (une ligne qui voit moins de 512 blocs « choisit » aussi des −∞ : les filtrer)
   masque[t, s] = vrai si s est dans un bloc retenu de top[t], ou si 4·n_c(t) <= s <= p0 + t
   attention avec ce masque booléen (lignes sur tout le cache, 0 … p0+T−1)
```

Les lignes avec `n_c(t) ≤ 512` retombent automatiquement sur le masque causal. En MLX,
`mx.fast.scaled_dot_product_attention` accepte un masque booléen (vrai = garder) de forme `[B, 1, T, n]` et gère le GQA
24/2 sans répéter K/V. Pour de très longs contextes, la matrice `scores` `[T, n_blocs]` devient grosse (2048 × 65 536
float32 = 512 Mio à 262k jetons) : la traiter par sous-blocs de lignes.

### 5.9 Caches à conserver (par séquence)

| Élément | Par jeton et par couche | 12 couches |
|---|---|---|
| K et V (2 têtes × 256 × 2), float16 | 2 Kio | 24 Kio par jeton (768 Mio à 32k jetons, 6 Gio à 262k) |
| `k_raw` de l'indexeur, float32 | 512 o | 6 Kio par jeton |
| `K_bloc`, float32 (1 pour 4 jetons) | 128 o | 1,5 Kio par jeton |

### 5.10 Pièges du bloc d'attention complète

1. `attn_q` : chaque tête occupe 512 sorties consécutives, `[q (256) | porte (256)]`. Prendre les 6144 premières
   sorties comme q est faux.
2. Normes q/k **avant** la RoPE, par tête de 256 ; v n'a ni norme ni RoPE.
3. RoPE sur 64 dimensions seulement, style NEOX `(i, i+32)`, base 1e7 ; les 192 autres dimensions passent telles quelles.
4. GQA : tête q `h` → tête kv `h // 12` (et non `h % 2`).
5. Échelle `1/16`.
6. Porte de sortie : `sigmoid`, élément par élément, sur les 6144 sorties de l'attention, avant `attn_output`.
7. Indexeur : clés brutes stockées sans norme ni RoPE ; clé de bloc = moyenne → RMSNorm → RoPE à la position `4b` ;
   ReLU par tête puis somme ; pas de softmax ; la queue incomplète toujours incluse ; le bloc courant complet n'est pas
   forcé.
8. Ne pas oublier `k_raw` pendant les 2051 premiers jetons (§5.7).
9. Les positions partent de 0 au début de la séquence ; la RoPE des clés de blocs utilise la position absolue du
   premier jeton du bloc.

---

## 6. Tests de validation proposés

1. **Règle delta** : sur des tenseurs aléatoires aux vraies dimensions (48 têtes, 128 × 128), comparer la version
   séquentielle et la version par morceaux en float32 (tolérance de l'ordre de 1e-4 relatif) et l'état final.
2. **Ordre des têtes V** : sur la couche 0, avec le même `x`, calculer la sortie avec `kh = j % 16` et avec
   `kh = j // 3` ; les deux diffèrent fortement. La bonne se reconnaît au texte généré, ou mieux, en comparant aux
   tenseurs intermédiaires d'un llama.cpp récent (`llama-eval-callback` affiche `q_conv`, `attn_output`,
   `linear_attn_out`, …). À faire quand on aura le droit de lancer le modèle.
3. **QSA** : vérifier que le chemin clairsemé donne exactement le chemin dense jusqu'à 2051 jetons, puis qu'il en
   diffère à partir de 2052 ; tester une ligne dont `(p+1) % 4 == 0` (queue vide).
4. **RoPE** : vérifier que `rope(q, p) · rope(k, s)` ne dépend que de `p − s` sur les 64 premières dimensions, et que les
   192 suivantes sont inchangées.
5. **Conventions des poids** : relire `ssm_a < 0`, gains de normes autour de 1 (déjà fait, §2.3).

---

## 7. Ce qui reste incertain

- **Ordre des têtes V de ce fichier précis.** Il n'a pas été vérifié numériquement. Il est déduit du convertisseur
  officiel, qui réordonne pour `qwen4exp` depuis sa toute première version (commit
  `6c84c7d5d8833c6e0df69628f75a0f599797934e`, 2026-08-27, la classe hérite déjà de `_LinearAttentionVReorderBase`),
  du noyau ggml qui suppose l'ordre tuilé, et de Strata, qui lit les GGUF de cette famille et documente `vh % 16`.
  Le fichier porte les autres traces du convertisseur llama.cpp de cette époque : `ssm_a` négatif, normes `1 + w`,
  `conv1d` aplati, indexeur coupé en `q_proj`/`k_proj`, et `attn_qkv`/`attn_gate` encore séparés (la fusion en un seul
  tenseur n'est arrivée que le 2026-10-25, commit `2280f0fd163b`), ce qui colle avec la mise en ligne DASLab du 29
  septembre. Seul un convertisseur maison changerait la donne ; le test 2 tranche.
- **Égalités dans le top-k** de l'indexeur et **arrondis de la moyenne** (bf16 chez HF, float32 ailleurs) : peuvent
  changer un bloc sélectionné au-delà de 2051 jetons. Les implémentations de référence ne sont pas d'accord entre
  elles ; effet attendu négligeable.
- **Inversion triangulaire sur GPU avec MLX** : disponibilité de `mx.linalg.solve_triangular`/`inv` sur le GPU non
  vérifiée ; la formule de doublement (§4.5) contourne le problème.
- **Non couverts ici** : extension de contexte au-delà de 262 144 (YaRN / linéaire, que Strata propose en option), bloc
  MTP (aussi une couche QSA, avec ses tenseurs sous des noms HF dans ce GGUF), hyper-connexions, PLE, MoE. (Les
  positions M-RoPE des jetons d'image le sont au § 5.4 depuis le lot V1 bis.)
- **Précision des angles RoPE** aux très grandes positions : HF (cos/sin en bf16), llama.cpp (float32 cumulatif) et
  Strata (table float64 en option) ne donnent pas exactement les mêmes angles ; choisir float32 ou une table float64.
