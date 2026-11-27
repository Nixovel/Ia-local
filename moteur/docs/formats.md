# Formats des poids : Qwen3.8-Flash-Next GSQ-RCO Q2_0 (abliterated)

Spécification octet par octet de tous les formats présents dans les fichiers du modèle, pour écrire nos propres
décodeurs (NumPy d'abord, puis Metal). Rédigé le 2026-11-26. Tout ce qui est affirmé ici a été vérifié sur les vrais
fichiers (section 6), sans lancer aucun modèle et sans charger les gros fichiers.

## 0. L'essentiel

- **Q2_0 n'a rien d'exotique.** C'est le type 42 de ggml, dans llama.cpp officiel depuis juillet 2026 (apporté par
  PrismML pour ses modèles « Ternary Bonsai »). Un bloc = **64 poids = 18 octets** : une échelle `d` en fp16, puis
  16 octets de codes de 2 bits (4 par octet, en commençant par les bits de poids faible). Valeur = `(code − 1) × d`,
  donc la grille est `{−d, 0, +d, +2d}`. 2,25 bits par poids.
- **GSQ-RCO est une méthode, pas un format.** GSQ (Gumbel-Softmax Quantization) choisit les codes et les échelles par
  optimisation ; RCO choisit le type de chaque tenseur sous un budget de taille. Le résultat est écrit dans des formats
  GGUF standard. **Pas de rotation, pas de Hadamard, pas de table de codebook, pas de métadonnée spéciale** pour Q2_0.
- **Deux pièges observés dans ce fichier** : `d` est **négatif dans 48 % des blocs** (garder le signe, ne jamais faire
  `abs(d)`, ne jamais stocker `d` en bf16) ; le code 3 (`+2d`) sert vraiment (7 % des poids), un décodeur « ternaire »
  {−1, 0, +1} serait faux.
- Les autres formats (Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, BF16, F16, F32) sont les formats ggml standard.
  Nos décodeurs NumPy, écrits d'après `ggml-quants.c`, donnent des valeurs **identiques bit à bit** à deux références
  locales (Strata et gguf-py).
- **MLX** : un bloc Q2_0 se transpose sans aucune perte au format « affine 2 bits, groupe 64 » de MLX (les 16 octets
  de codes relus en uint32, `scales = d`, `biases = −d`). `mx.quantized_matmul` et `mx.gather_qmm` fonctionnent
  directement dessus : vérifié sur des experts réels.

## 1. Conventions communes (GGUF)

- Tout est en little-endian. GGUF version 3. Pas de clé `general.alignment`, donc alignement de 32 octets.
- Début des données = fin de l'en-tête arrondie au multiple de 32 supérieur. Les `off=` de
  `carte-du-modele.txt` sont relatifs à ce début.

| fichier | fin de l'en-tête | début des données | taille du fichier |
|---|---|---|---|
| shard 1 (`-00001-of-00002`) | 11 024 650 | **11 024 672** | 38 021 379 872 |
| shard 2 (`-00002-of-00002`) | 173 | **192** | 28 800 138 432 |
| `mtp-q2_0.gguf` | 2 942 | **2 944** | 889 017 216 |

  (L'en-tête du shard 1 pèse 11 Mo à cause du tokeniseur.)

- Forme GGUF `[ne0, ne1, ne2]` : `ne0` varie le plus vite. Pour une matrice de poids, `ne0` est la dimension
  d'entrée (la longueur d'une ligne), `ne1` le nombre de sorties (de lignes), `ne2` l'expert. Un bloc ne chevauche
  jamais deux lignes : une ligne = `ne0 / QK` blocs consécutifs (`QK` = nombre de poids par bloc).
  - octets par ligne : `row_bytes = ne0 / QK × octets_par_bloc` ;
  - ligne `r` de l'expert `e` : `début_données + off + (e × ne1 + r) × row_bytes`.
- Aucun bourrage entre tenseurs dans ces fichiers : toutes les tailles sont des multiples de 32.
- fp16 = IEEE 754 binary16 (sous-normaux compris) ; bf16 = les 16 bits de poids fort d'un float32.
- Les blocs font 18, 34, 110, 136, 144, 176 ou 210 octets. Un bloc commence à une adresse paire mais rarement
  multiple de 4 : en Metal, lire les champs multi-octets par `ushort` (ou par octet), ou réorganiser les données au
  chargement (§2.7).

### 1.1 Répartition des types dans le shard 1 (la partie qui doit tenir en mémoire)

| type | tenseurs | octets | part | rôles |
|---|---|---|---|---|
| Q2_0 | 186 | 34 039 664 640 | 89,6 % | les 144 matrices d'experts (gate, up, down × 48 couches), 21 `ffn_gate_shexp`, 13 `ffn_up_shexp`, 4 `attn_gate`, 2 `attn_q`, 1 `attn_qkv`, 1 `ple_key` |
| BF16 | 483 | 1 475 461 120 | 3,9 % | routeurs `ffn_gate_inp`, hyper-connexions `hc_*`, `ssm_alpha`/`ssm_beta`, `indexer.*_proj`, `ple_value`, `output_hc_*` |
| Q8_0 | 96 | 885 719 040 | 2,3 % | 48 `ffn_down_shexp`, 36 `ssm_out`, 12 `attn_output` |
| Q3_K | 88 | 752 153 600 | 2,0 % | `token_embd`, projections denses (attn_gate, attn_qkv, attn_q/k/v, shexp) |
| Q5_K | 9 | 444 928 000 | 1,2 % | `output.weight` (tête de sortie), quelques denses |
| IQ4_XS | 39 | 295 761 920 | 0,8 % | projections d'attention, shexp |
| Q4_K | 23 | 99 532 800 | 0,3 % | denses |
| F32 | 292 | 10 063 360 | < 0,1 % | normes, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d` |
| Q6_K | 6 | 6 988 800 | < 0,1 % | attn_v, attn_k, shexp |
| F16 | 1 | 81 920 | < 0,1 % | `blk.1.ple_conv1d` |

- Shard 2 : un seul tenseur, `per_layer_token_embd.weight`, en **IQ4_NL**, forme `[160, 320 001 536]` (la table
  n-gram, 28,8 Go, lue une ligne de 90 octets à la fois).
- `mtp-q2_0.gguf` (fabriqué par Strata, pas par ISTA) : 2 tenseurs Q2_0 (les experts de la couche MTP), 20 BF16, 9 F32.

**Différence avec le fichier original d'ISTA.** D'après le fichier d'allocation publié par ISTA
(`tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.rco-allocation.txt`, même révision que la fiche),
notre shard 1 a les mêmes 1 223 tenseurs, et 1 129 d'entre eux ont le même type. Les 94 autres sont exactement les matrices qui écrivent dans le flux résiduel, toutes ré-encodées en **Q8_0** :
les 12 `attn_output`, les 36 `ssm_out` et 46 des 48 `ffn_down_shexp` (les 2 autres étaient déjà en Q8_0 chez ISTA).
C'est la signature d'une « abliteration » (ces matrices sont modifiées puis requantifiées) ; elle explique la taille
(38 021 379 872 octets contre 37 623 740 192 pour l'original). Les experts routés gardent le type Q2_0 et la
signature de GSQ (§2.4). Conséquence : le fichier original d'ISTA contient en plus des tenseurs Q4_0, Q5_0 et
IQ4_NL dans le shard 1 (annexe A), absents du nôtre.

**Conséquence pour le moteur** : le type d'une même matrice change d'une couche à l'autre, car RCO choisit tenseur par
tenseur (par exemple `ffn_gate_shexp` est en Q2_0, Q3_K, IQ4_XS, Q4_K, Q5_K ou Q6_K selon la couche). Il faut choisir
le décodeur pour chaque tenseur d'après le type lu dans l'en-tête. Seuls les experts routés sont uniformes (Q2_0
partout). `ffn_down_shexp` (lignes de 640, pas un multiple de 256) ne peut prendre qu'un format à blocs de 32 ou 64 :
ici, Q8_0.

## 2. Q2_0 (type GGML 42)

### 2.1 D'où vient le format

- Ajouté à llama.cpp par PrismML : PR #24448 (CPU, fusionnée le 2026-07-07), #25419 (Metal, 2026-07-14), #25707
  (CUDA, 2026-07-30). Les mainteneurs ont demandé des groupes de 64 ; PrismML avait des groupes de 128 dans son fork.
  Un ancien « Q2_0 à groupes de 128 » circule donc encore : ce n'est pas celui de ce fichier (les tailles le prouvent,
  §6.1).
- ISTA DASLab réutilise ce format pour écrire les experts quantifiés par GSQ. La fiche du modèle précise que les
  fichiers sont du GGUF standard qui tourne sans modification dans llama.cpp, Ollama et LM Studio.
- Dans le dépôt GSQ, la grille 2 bits interne est `{−2, −1, 0, +1} × s`, le miroir de celle de Q2_0. On passe de
  l'une à l'autre en posant `d = −s`, ce qui explique les `d` négatifs observés (§2.4). C'est une déduction :
  l'exporteur GGUF d'ISTA n'est pas publié. Elle ne change rien au décodage.

### 2.2 Structure d'un bloc

64 poids consécutifs d'une ligne donnent 18 octets :

| octets | champ | type | contenu |
|---|---|---|---|
| 0–1 | `d` | fp16 | échelle du bloc, **signée** |
| 2–17 | `qs[16]` | 16 × uint8 | 64 codes de 2 bits |

Le code du poids `j` (0 ≤ j < 64) est dans l'octet `qs[j div 4]`, aux bits `2·(j mod 4)` et `2·(j mod 4) + 1`.
Autrement dit, l'octet `qs[k]` contient les poids `4k` (bits 0–1), `4k+1` (bits 2–3), `4k+2` (bits 4–5) et `4k+3`
(bits 6–7). Relus en entier little-endian de 16 bits, les octets `qs[2m]`, `qs[2m+1]` contiennent les poids `8m` à
`8m+7`, le poids `8m+i` aux bits `2i` et `2i+1`. En 32 bits : 16 poids par mot, le poids `16m+i` aux bits `2i`.

Rien d'autre : pas de minimum, pas de sous-échelle, pas de table, pas de bit de signe séparé.
18 octets pour 64 poids = **2,25 bits par poids**.

### 2.3 Décodage

```
valeur[j] = (code[j] − 1) × d        code ∈ {0, 1, 2, 3}  →  {−d, 0, +d, +2d}
```

Pseudo-code pour une ligne de `ne0` poids :

```
pour chaque bloc b de la ligne (ne0 / 64 blocs de 18 octets) :
    d = fp16_vers_float32(octets 0 et 1 du bloc)      # garder le signe
    pour j de 0 à 63 :
        c = (qs[j div 4] décalé à droite de 2 × (j mod 4)) ET 3
        w[64 × b + j] = float(c − 1) × d
```

Version NumPy, avec `blocs` un tableau `(n, 18)` d'uint8 :

```
d     = blocs[:, 0:2] vu comme float16, converti en float32        → (n, 1)
codes = (blocs[:, 2:, None] >> [0, 2, 4, 6]) & 3                    → (n, 16, 4), soit (n, 64) dans l'ordre j
w     = (codes − 1) × d                                             → (n, 64)
```

Remarques :

- Faire la soustraction sur l'entier, puis **une seule** multiplication en float32 (comme ggml et Strata). Le résultat
  est exact : `|c − 1| ≤ 2`, donc `(c − 1) × d` est représentable exactement en float32, et même en fp16.
- Quand `d < 0` et `c = 1`, `0 × d` donne `−0.0` au lieu de `+0.0`. Sans importance (les deux sont égaux), mais une
  comparaison bit à bit avec une autre implémentation peut le signaler.
- Le quantificateur de référence de ggml (`quantize_row_q2_0_ref`) prend `d = max|w|` et
  `code = borne(arrondi(w / d) + 1, 0, 3)` : il n'utilise jamais le code 3. Il ne sert qu'à fabriquer des fichiers de
  test ; les vrais poids viennent de GSQ.

### 2.4 Ce qu'on observe dans le vrai fichier

Mesures sur 2 670 blocs (experts des couches 0, 24 et 47, matrices gate, up et down, experts 0, 137 et 511, plus un
`ffn_gate_shexp` et le `ple_key`) :

| mesure | valeur |
|---|---|
| répartition des codes 0 / 1 / 2 / 3 (−d / 0 / +d / +2d) | 27,9 % / 41,7 % / 23,3 % / 7,1 % |
| blocs avec `d < 0` | **48,0 %** |
| blocs avec `d = 0` | 0 % |
| `abs(d)` : médiane / minimum / maximum | 1,37·10⁻² / 2,0·10⁻³ / 1,23·10⁻¹ |
| blocs où `abs(d) = max|w|` (signature du quantificateur de ggml) | 2,6 % |
| poids des experts : moyenne / écart-type | environ 10⁻⁴ / 0,0122 à 0,0127 |

Contraste : les experts de `mtp-q2_0.gguf`, quantifiés par Strata (recherche d'échelle par moindres carrés), ont 0 %
de `d` négatifs et 2,9 % de codes 3.

Conséquences pour nos noyaux :

- le signe de `d` porte de l'information : ne jamais prendre la valeur absolue, ne jamais ranger `d` dans un format
  non signé ;
- **ne jamais convertir `d` en bf16** : 7 bits de mantisse au lieu de 10, soit jusqu'à 0,4 % d'erreur sur tout le
  bloc. Garder `d` en fp16 ou en float32 ;
- l'amplitude maximale d'un bloc est `2 × abs(d)`, pas `abs(d)`.

### 2.5 Disposition des experts

| tenseur | forme GGUF | une ligne | octets par ligne | octets par expert |
|---|---|---|---|---|
| `blk.L.ffn_gate_exps.weight` | `[2560, 640, 512]` | 2560 entrées = 40 blocs | 720 | 640 × 720 = **460 800** |
| `blk.L.ffn_up_exps.weight` | `[2560, 640, 512]` | 2560 entrées = 40 blocs | 720 | 460 800 |
| `blk.L.ffn_down_exps.weight` | `[640, 2560, 512]` | 640 entrées = 10 blocs | 180 | 2560 × 180 = 460 800 |

- L'expert `e` d'une matrice occupe les octets `[off + e × 460 800, off + (e + 1) × 460 800)` : un seul morceau
  contigu.
- Les trois matrices d'un même expert ne sont **pas** voisines : gate, up et down sont trois tenseurs séparés, à
  environ 236 Mo d'écart. Lire un expert sur le SSD coûte donc trois lectures, sauf à réécrire un fichier où les
  trois matrices de chaque expert se suivent (Strata le fait sur les Mac qui lisent les experts sur le SSD, et annonce
  17 % de décodage en plus sur un M4 de 32 Go).
- Un expert dans une couche = 3 × 460 800 = 1 382 400 octets. Par jeton : 10 experts × 48 couches × 1 382 400 =
  **663,6 Mo** de poids d'experts à lire si rien n'est en cache.
- Les matrices denses en Q2_0 (shexp, attn_gate, attn_q, attn_qkv, ple_key) suivent la même règle avec `ne2 = 1`.

### 2.6 Produit matrice-vecteur rapide sur GPU

Décoder du Q2_0 ne coûte presque rien (pas de table, deux bits à extraire) : le produit matrice-vecteur est limité par
la bande passante mémoire. Le but est de ne rien faire de plus qu'une multiplication-addition par poids, et de lire
les octets à plein débit.

**Trois astuces de calcul** (les trois sont vérifiées numériquement au §6.4) :

1. *Sortir `d` et le « − 1 » du bloc.* `Σ w_j x_j = d × (Σ c_j x_j − Σ x_j)`. La somme `Σ x_j` sur un bloc (ou sur
   16 poids) ne dépend que de l'activation : on la calcule une fois par vecteur et elle sert à toutes les lignes.
2. *Séparer les deux bits* (méthode de llama.cpp Metal). `c = bas + 2 × haut`, donc
   `Σ c_j x_j = Σ (x_j des poids dont le bit bas vaut 1) + 2 × Σ (x_j des poids dont le bit haut vaut 1)` :
   uniquement des additions conditionnelles, aucune multiplication par le code.
3. *Masquer sans décaler* (méthode de Strata, et de MLX en interne). Si on laisse le code à sa place dans l'octet ou
   le mot, `mot ET (3 << 2i)` vaut `c × 4^i`. Il suffit donc d'avoir multiplié l'activation par `4^−i` à l'avance :
   une fois par jeton, on prépare `x'_j = x_j × 4^−(j mod 4)` (par octet, comme MLX) ou `x_j × 4^−(j mod 8)` (par mot
   de 16 bits, comme Strata). Ensuite, par poids : un ET, une conversion d'entier en float, une FMA. Multiplier par une
   puissance de 2 est exact en float32 ; en fp16, attention aux très petits `x` qui deviennent sous-normaux (facteur
   jusqu'à 4⁻⁷).

**Découpage du travail.** Une ligne de sortie est un produit scalaire de `ne0` éléments.

- *llama.cpp* (noyau `kernel_mul_mv_q2_0_f32`) : un groupe SIMD de 32 fils ; chaque fil prend 16 poids (un quart de
  bloc), si bien que le groupe avance de 8 blocs par tour. Chaque groupe calcule 8 lignes à la fois (le morceau de `x`
  chargé dans les registres sert aux 8 lignes), 2 groupes par threadgroup, puis réduction par `simd_sum`. Pour les MoE,
  le même noyau est appelé par `mul_mv_id` (numéro d'expert → adresse). Pour 2 à 5 jetons : `mul_mv_ext`. Pour les
  longs prompts : `mul_mm`, qui déquantifie des tuiles de 16 poids en mémoire threadgroup puis multiplie avec les
  matrices simdgroup.
- *Strata* (moteur Metal : `quant.metal`, `units.metal`, `moe.metal`) :
  - une « unité » = 16 poids consécutifs (4 octets de codes) qu'un fil décode d'un coup ; les codes sont lus par
    `ushort`, car les blocs de 18 octets ne sont alignés que sur 2 ;
  - routage (10 experts parmi 512), puis un « plan » qui **regroupe les jetons par expert** : quand plusieurs jetons
    de la fenêtre (1 à 8, pour le décodage spéculatif) choisissent le même expert, ses poids sont décodés une seule
    fois et appliqués à tous ces jetons ;
  - **gate et up fusionnés** dans le même passage (même entrée), avec écriture directe de `h = silu(g) × u` ;
  - down dans un noyau séparé, qui multiplie par le poids du routeur ; un dernier noyau additionne les 10 experts dans
    un ordre fixe, pour un résultat déterministe ;
  - tuiles choisies pour Q2_0 : pour gate/up, 32 fils par ligne, 1 ligne, 4 groupes SIMD ; pour down, 8 fils par
    ligne ;
  - variante « x brut » pour down : comme `h` vient d'être calculé, on décode directement `c − 1` au lieu de préparer
    les `x'` ;
  - chemin fp16 optionnel (produits sommés en half par 8 poids, puis en float), qui déborde si `abs(x)` dépasse
    environ 2·10⁴.
- *MLX* : voir §2.7. Son noyau 2 bits applique l'astuce 3 (x divisé par 4, 16 et 64) et ajoute `bias × Σx` à la fin.

**Recommandations pour notre moteur :**

1. D'abord, réorganiser les experts au chargement au format affine de MLX (§2.7) et appeler `mx.gather_qmm` : exact, et
   sans écrire une ligne de Metal.
2. Ensuite, pour un noyau maison : forme « masque » avec `Σx` par 16 ou 64 éléments, accumulation en float32, codes
   lus en `uint32` alignés (après réorganisation) ou en `ushort` (format GGUF brut), plusieurs lignes par groupe SIMD
   pour réutiliser `x`, gate et up fusionnés, jetons regroupés par expert.
3. Ne pas lire `qs` en `uint32` directement dans le GGUF brut : l'adresse `18k + 2` n'est multiple de 4 qu'un bloc sur
   deux.

### 2.7 Correspondance exacte avec MLX (affine, 2 bits, groupe 64)

MLX range les codes de 2 bits dans des uint32, l'élément 0 dans les bits de poids faible : c'est exactement l'ordre de
`qs`. Pour un tenseur `[ne0, ne1, ne2]` :

```
blocs  = octets du tenseur, vus comme (ne2, ne1, ne0 / 64, 18)
w_q    = blocs[..., 2:18] recopiés puis vus comme uint32     → (ne2, ne1, ne0 / 16)   aucun calcul
scales = blocs[..., 0:2] vus comme float16                    → (ne2, ne1, ne0 / 64)   en float16 ou float32
biases = −scales
y = mx.quantized_matmul(x, w_q, scales, biases, transpose=True, group_size=64, bits=2)
y = mx.gather_qmm(x, w_q, scales, biases, rhs_indices=experts, transpose=True, group_size=64, bits=2)
```

Vérifié sur des experts réels (§6.5) : `mx.dequantize` redonne exactement nos valeurs, et `quantized_matmul` comme
`gather_qmm` en float32 ont une erreur d'au plus 1,5·10⁻⁸ (relative à `Σ|w·x|`). MLX accepte des activations bf16
avec des scales en float16 ou float32 (le résultat sort en float32) : testé pour l'interface, pas pour la vitesse.

## 3. Formats ggml standard

Tous ont été vérifiés bit à bit (§6.3). `T` désigne la table d'IQ4 (§3.6).

### 3.1 Q8_0 (type 8) : 32 poids, 34 octets

| octets | champ |
|---|---|
| 0–1 | `d` (fp16) |
| 2–33 | `qs[32]` (int8 signés) |

`w[j] = qs[j] × d`.

### 3.2 Q4_K (type 12) : 256 poids, 144 octets (4,5 bits par poids)

| octets | champ |
|---|---|
| 0–1 | `d` (fp16), échelle des échelles |
| 2–3 | `dmin` (fp16), échelle des minimums |
| 4–15 | `scales[12]` : 8 échelles et 8 minimums de 6 bits, empaquetés |
| 16–143 | `qs[128]` : 256 codes de 4 bits |

8 sous-blocs de 32 poids. Échelle `sc` et minimum `m` du sous-bloc `i` (0 à 7) :

- si `i < 4` : `sc = scales[i] ET 63`, `m = scales[i + 4] ET 63` ;
- si `i ≥ 4` : `sc = (scales[i + 4] ET 0xF) OU ((scales[i − 4] >> 6) << 4)`,
  `m = (scales[i + 4] >> 4) OU ((scales[i] >> 6) << 4)`.

Ordre des poids : 4 tranches `t` (0 à 3) de 64 poids. La tranche `t` lit les 32 octets `qs[32t]` à `qs[32t + 31]` :
ses 32 premiers poids sont les **quartets bas** de ces octets (sous-bloc `2t`), les 32 suivants les **quartets hauts**
(sous-bloc `2t + 1`).

`w = d × sc × q − dmin × m`, avec `q` de 0 à 15.

### 3.3 Q5_K (type 13) : 256 poids, 176 octets (5,5 bits par poids)

| octets | champ |
|---|---|
| 0–1 | `d` (fp16) |
| 2–3 | `dmin` (fp16) |
| 4–15 | `scales[12]` (même empaquetage que Q4_K) |
| 16–47 | `qh[32]` : 5e bit de chaque poids |
| 48–175 | `qs[128]` : 4 bits bas |

Comme Q4_K, avec un 5e bit. Pour la tranche `t` et `l` de 0 à 31 : le poids « quartet bas » prend le bit `2t` de
`qh[l]`, le poids « quartet haut » le bit `2t + 1` de `qh[l]`. `q = quartet + 16 × bit` (0 à 31),
`w = d × sc × q − dmin × m`.

### 3.4 Q6_K (type 14) : 256 poids, 210 octets (6,56 bits par poids)

| octets | champ |
|---|---|
| 0–127 | `ql[128]` : 4 bits bas |
| 128–191 | `qh[64]` : 2 bits hauts |
| 192–207 | `scales[16]` (int8 signés) |
| 208–209 | `d` (fp16) |

16 sous-blocs de 16 : le poids `e` (0 à 255) utilise l'échelle `scales[e div 16]`. Deux moitiés `n` (0 et 1) de
128 poids ; la moitié `n` lit `ql` à partir de `64n` et `qh` à partir de `32n`. Pour `l` de 0 à 31 :

| poids dans la moitié | 4 bits bas | 2 bits hauts |
|---|---|---|
| `l` | `ql[l] ET 0xF` | `qh[l] ET 3` |
| `l + 32` | `ql[l + 32] ET 0xF` | `(qh[l] >> 2) ET 3` |
| `l + 64` | `ql[l] >> 4` | `(qh[l] >> 4) ET 3` |
| `l + 96` | `ql[l + 32] >> 4` | `(qh[l] >> 6) ET 3` |

`q = (bas OU (haut << 4)) − 32` (de −32 à 31), `w = d × scales[e div 16] × q`.

### 3.5 Q3_K (type 11) : 256 poids, 110 octets (3,44 bits par poids)

| octets | champ |
|---|---|
| 0–31 | `hmask[32]` : 3e bit, inversé |
| 32–95 | `qs[64]` : 2 bits bas |
| 96–107 | `scales[12]` : 16 échelles de 6 bits |
| 108–109 | `d` (fp16) |

16 sous-blocs de 16 poids. Échelle du sous-bloc `s` (0 à 15) :

- 4 bits bas : si `s < 8`, `scales[s] ET 0xF` ; sinon `scales[s − 8] >> 4` ;
- 2 bits hauts : `(scales[8 + (s mod 4)] >> (2 × (s div 4))) ET 3` ;
- `échelle_s = (bas OU (haut << 4)) − 32` (de −32 à 31).

Ordre des poids : deux moitiés `n` de 128 poids ; la moitié `n` lit `qs[32n]` à `qs[32n + 31]`. Dans une moitié,
4 passes `j` (0 à 3) lisent les bits `2j` et `2j + 1` de chaque octet ; chaque passe produit 32 poids, soit deux
sous-blocs de 16 : le premier (`h = 0`) lit `qs[32n + l]`, le second (`h = 1`) lit `qs[32n + 16 + l]`, pour `l` de 0
à 15. C'est le poids numéro `128n + 32j + 16h + l`, dans le sous-bloc `s = 8n + 2j + h`.

Bit haut : bit `4n + j` de `hmask[16h + l]`. Il est **inversé** : `q = bas − (bit ? 0 : 4)`, donc `q` va de −4 à 3.

`w = d × échelle_s × q`.

### 3.6 IQ4_NL (type 20) : 32 poids, 18 octets

Table non linéaire (`kvalues_iq4nl` de ggml) :

`T = [−127, −104, −83, −65, −49, −35, −22, −10, 1, 13, 25, 38, 53, 69, 89, 113]`

| octets | champ |
|---|---|
| 0–1 | `d` (fp16) |
| 2–17 | `qs[16]` |

Pour `j` de 0 à 15 : `w[j] = d × T[qs[j] ET 0xF]` et `w[j + 16] = d × T[qs[j] >> 4]` (quartets bas = poids 0 à 15,
quartets hauts = poids 16 à 31).

Seule la table n-gram (shard 2) l'utilise : une ligne = 160 valeurs = 5 blocs = 90 octets.

### 3.7 IQ4_XS (type 23) : 256 poids, 136 octets (4,25 bits par poids)

| octets | champ |
|---|---|
| 0–1 | `d` (fp16) |
| 2–3 | `scales_h` (uint16) : 2 bits hauts des 8 échelles |
| 4–7 | `scales_l[4]` : 4 bits bas des 8 échelles (un quartet par sous-bloc) |
| 8–135 | `qs[128]` |

8 sous-blocs de 32 poids. Pour le sous-bloc `i` :
`ls = ((scales_l[i div 2] >> (4 × (i mod 2))) ET 0xF) OU (((scales_h >> 2i) ET 3) << 4)`, puis `dl = d × (ls − 32)`.
Le sous-bloc `i` lit `qs[16i]` à `qs[16i + 15]` : le poids `32i + j` vaut `dl × T[qs[16i + j] ET 0xF]` et le poids
`32i + 16 + j` vaut `dl × T[qs[16i + j] >> 4]`, avec la même table `T` qu'IQ4_NL.

### 3.8 BF16 (type 30), F16 (type 1), F32 (type 0)

- BF16 : 2 octets ; `float32 = bits << 16` (conversion exacte).
- F16 : IEEE binary16.
- F32 : IEEE binary32.

## 4. MLX : quels formats se transposent sans perte

| format | équivalent MLX | statut |
|---|---|---|
| Q2_0 | affine, 2 bits, groupe 64 ; `scales = d`, `biases = −d` ; codes relus tels quels | **vérifié** |
| Q8_0 | affine, 8 bits, groupe 32 ; code = `qs + 128` (XOR 0x80) ; `scales = d`, `biases = −128 × d` | déduit, non testé |
| Q4_K | affine, 4 bits, groupe 32 ; `scales = d × sc`, `biases = −dmin × m` (en float32 : `d × sc` ne tient pas toujours en fp16) ; quartets à réordonner | déduit, non testé |
| Q5_K | affine, 5 bits, groupe 32 ; comme Q4_K plus le 5e bit ; ré-empaquetage complet | déduit, non testé |
| Q3_K, Q6_K | sous-blocs de 16, or MLX affine n'accepte que des groupes de 32, 64 ou 128 (vérifié) | noyau maison, ou déquantifier (petits tenseurs) |
| IQ4_XS, IQ4_NL | table non linéaire | noyau maison (table de 16 valeurs en registres), ou déquantifier |

## 5. Comment refaire les vérifications

Les scripts sont dans le répertoire temporaire de la session (il peut être effacé ; à recopier dans `tests/` si on
veut les garder) :

- `/private/tmp/claude-501/-Users-arthur--claude-spares-spare-7hlRDM/64b4ac7f-bda7-480b-8d52-9f1ab06b7266/scratchpad/verif_formats.py`
  (NumPy, venv du même dossier) : en-têtes, tailles, décodage, comparaison aux références, identités GPU ;
- `.../scratchpad/verif_mlx.py` et `.../scratchpad/verif_mlx_gather.py` (lancés avec `moteur/.venv`, MLX 0.32.5) ;
- sorties : `.../scratchpad/verif_out.txt` et `.../scratchpad/verif_mlx_out.txt`.

Ils ne lisent que l'en-tête de chaque fichier et quelques Ko de données par tenseur (169,8 Ko de données au total pour
`verif_formats.py`), avec `seek`.

## 6. Résultats des vérifications

### 6.1 Tailles calculées contre écarts d'offsets

Pour chaque tenseur, `taille = nb_éléments / QK × octets_par_bloc`, comparée à l'écart avec l'offset suivant (ou avec
la fin du fichier pour le dernier) :

| type | tenseurs (3 fichiers) | octets | concordance | bourrage |
|---|---|---|---|---|
| Q2_0 | 188 | 34 747 453 440 | 188 / 188 | 0 |
| IQ4_NL | 1 | 28 800 138 240 | 1 / 1 | 0 |
| BF16 | 503 | 1 656 509 440 | 503 / 503 | 0 |
| Q8_0 | 96 | 885 719 040 | 96 / 96 | 0 |
| Q3_K | 88 | 752 153 600 | 88 / 88 | 0 |
| Q5_K | 9 | 444 928 000 | 9 / 9 | 0 |
| IQ4_XS | 39 | 295 761 920 | 39 / 39 | 0 |
| Q4_K | 23 | 99 532 800 | 23 / 23 | 0 |
| F32 | 301 | 10 240 512 | 301 / 301 | 0 |
| Q6_K | 6 | 6 988 800 | 6 / 6 | 0 |
| F16 | 1 | 81 920 | 1 / 1 | 0 |

- Le dernier tenseur de chaque fichier se termine exactement à la fin du fichier (3 fichiers sur 3).
- Notre lecture des en-têtes concorde avec la carte pour les 1 255 tenseurs (type, forme, offset).
- Exemple Q2_0 : `blk.0.ffn_down_exps` `[640, 2560, 512]` = 838 860 800 poids / 64 × 18 = 235 929 600 octets, soit
  exactement l'écart entre son offset (746 117 120) et le suivant (982 046 720). Avec des blocs de 128 (l'ancien Q2_0
  de PrismML), on trouverait une autre taille.

### 6.2 Décodage de blocs réels de Q2_0

27 tranches d'experts (couches 0, 24 et 47 ; gate, up, down ; experts 0, 137 et 511 ; lignes 0, milieu, dernière),
plus `blk.1.ffn_gate_shexp` et `blk.1.ple_key` :

| matrice | poids décodés | moyenne | écart-type | min | max |
|---|---|---|---|---|---|
| `ffn_gate_exps` | 69 120 | −7,3·10⁻⁵ | 0,0127 | −0,054 | +0,075 |
| `ffn_up_exps` | 69 120 | +9,7·10⁻⁵ | 0,0126 | −0,061 | +0,059 |
| `ffn_down_exps` | 17 280 | +3,3·10⁻⁵ | 0,0122 | −0,049 | +0,055 |
| `ffn_gate_shexp` (couche 1) | 7 680 | −8,4·10⁻⁶ | 0,0112 | −0,123 | +0,219 |
| `ple_key` | 7 680 | −1,8·10⁻⁵ | 0,0135 | −0,050 | +0,051 |

Moyennes proches de 0 et écarts-types du même ordre que les autres projections (Q8_0 `ffn_down_shexp` : 0,0113 ;
Q4_K `attn_gate` : 0,0180 ; IQ4_XS `attn_qkv` : 0,0193) : plausible. Statistiques des codes et des échelles : §2.4.

### 6.3 Comparaison à des décodeurs de référence locaux

Références : `tools/strata_quants.py` de Strata 0.1.69 (gère Q2_0) et gguf-py livré avec Strata
(`third_party/strata-gguf-py`, llama.cpp `3cf0325`, qui connaît le type 42 mais n'a pas de décodeur Q2_0).

| format | tenseur testé | octets lus | vs strata_quants | vs gguf-py@3cf0325 |
|---|---|---|---|---|
| Q2_0 | 29 tranches (§6.2) | 48 060 | **bit à bit, 29 / 29** | sans objet (pas de décodeur) |
| Q2_0 (MTP) | `mtp.layers.0.mlp.experts.gate_up_proj` | 2 160 | bit à bit | sans objet |
| Q5_K | `output.weight` | 5 280 | bit à bit | bit à bit |
| Q3_K | `token_embd.weight` | 3 300 | bit à bit | bit à bit |
| Q4_K | `blk.0.attn_gate.weight` | 4 320 | bit à bit | bit à bit |
| Q6_K | `blk.5.ffn_up_shexp.weight` | 6 300 | bit à bit | bit à bit |
| IQ4_XS | `blk.0.attn_qkv.weight` | 4 080 | bit à bit | bit à bit |
| Q8_0 | `blk.0.ffn_down_shexp.weight`, `blk.0.ssm_out.weight` | 21 624 | bit à bit | bit à bit |
| BF16 | `blk.0.ffn_gate_inp.weight`, `blk.1.ple_value.weight` | 30 720 | bit à bit | bit à bit |
| F16 | `blk.1.ple_conv1d.weight` | 24 | bit à bit | bit à bit |
| F32 | `blk.0.hc_attn_norm.weight`, `blk.0.ssm_a` | 41 152 | bit à bit | bit à bit |
| IQ4_NL | `per_layer_token_embd.weight` (lignes 0, 1000, 160 000 000, dernière) | 360 | bit à bit | bit à bit |

Statistiques plausibles partout : par exemple le routeur BF16 a un écart-type de 0,038 (min −2,4), `ssm_a` (F32) est
entièrement négatif (de −158 à −0,028, comme attendu pour `A = −exp(…)`), `hc_attn_norm` est centré autour de 0,94.

### 6.4 Identités utilisées par les noyaux GPU (§2.6)

Sur 4 lignes réelles de trois matrices d'experts, avec un `x` aléatoire, en comparant au produit « déquantifier puis
produit scalaire » calculé en float64 :

| forme | erreur max relative à `Σ|w·x|` |
|---|---|
| lo/hi (llama.cpp), float64 | 0 (identité exacte) |
| masque + `x × 4^−j` (Strata), float64 | 0 (identité exacte) |
| lo/hi, float32 | 1,4·10⁻⁸ |
| masque, float32 | 2,1·10⁻⁸ |

### 6.5 MLX (0.32.5, `moteur/.venv`)

- Ordre d'empaquetage d'`mx.quantize` à 2 bits contrôlé : élément 0 dans les bits 0–1, 16 éléments par uint32.
- Trois matrices d'experts (gate couche 0, down couche 30, up couche 47 ; 8 lignes chacune) :
  `mx.dequantize` = notre décodeur (égalité de valeur, seul le signe des zéros diffère) avec des scales en float16
  comme en float32 ; `mx.quantized_matmul` : erreur ≤ 1,5·10⁻⁸ en float32, ≤ 2,0·10⁻⁵ en float16.
- `mx.gather_qmm` sur 3 experts empilés de `blk.10.ffn_gate_exps` et 4 jetons : erreur 8,4·10⁻⁹.

## 7. Sources

- llama.cpp, `master` au commit `09c1410642fa0395ca234571980093bc5c7f2ef5` (2026-11-26) :
  - `ggml/src/ggml-common.h` : `block_q2_0` (`QK2_0 = 64`), structures K-quants, IQ4, `kvalues_iq4nl` ;
    https://github.com/ggml-org/llama.cpp/blob/09c1410642fa0395ca234571980093bc5c7f2ef5/ggml/src/ggml-common.h
  - `ggml/src/ggml-quants.c` : `quantize_row_q2_0_ref`, `dequantize_row_q2_0`, `dequantize_row_q3_K` … `q6_K`,
    `iq4_nl`, `iq4_xs`, `q8_0`, `get_scale_min_k4` ;
  - `ggml/include/ggml.h` : `GGML_TYPE_Q2_0 = 42` ;
  - `ggml/src/ggml-metal/kernels/mul_mv.metal` (`kernel_mul_mv_q2_0_f32`, produit scalaire lo/hi),
    `kernels/dequantize.h` (`dequantize_q2_0`), `kernels/mul_mm.metal`, `kernels/mul_mv_mma.metal`,
    `ggml-metal-impl.h` (`N_R0_Q2_0 = 8`, `N_SG_Q2_0 = 2`) ;
  - `gguf-py/gguf/quants.py` (classe `Q2_0`, même formule ; lu, pas exécuté).
- PR llama.cpp : https://github.com/ggml-org/llama.cpp/pull/24448 (Q2_0 CPU, commit `bec4772f6a`, 2026-07-07),
  https://github.com/ggml-org/llama.cpp/pull/25419 (Metal, commit `14d3ba45f3`, 2026-07-14),
  https://github.com/ggml-org/llama.cpp/pull/25707 (CUDA, 2026-07-30).
- llama.cpp au commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` (2026-09-20) : gguf-py livré avec Strata
  (`~/.local/share/strata/terminal/0.1.69/third_party/strata-gguf-py`) : type 42 = (64, 18), pas de décodeur Q2_0.
- Strata Terminal 0.1.69 installé localement (`~/.local/share/strata/terminal/0.1.69`, COMMIT
  `b28ca95e3e6847f2d5e317994f253b66716deeaa`) : `tools/strata_quants.py` (décodeurs NumPy, dont `_q2_0`),
  `tools/gguf_writer.py` (quantification et déquantification Q2_0), `tools/canonical_xcheck.py` (le « − 1 » est un
  décalage de la grille), `tools/gguf_reader.py`, `tools/mtp_pack.py`, `metal/tools/metal_repack.py`.
- Strata sur GitHub, commit `c234774038d1c9249cb33637d27b895d47b39786` (2026-11-25) :
  https://github.com/Niko1221/Strata/tree/c234774038d1c9249cb33637d27b895d47b39786/engine/metal/kernels
  (`quant.metal`, `units.metal`, `moe.metal`, `moeu.metal`, `gemv.metal`) et `docs/MAC.md`.
- Fiche du modèle ISTA DASLab, révision `ed59f92082b1e93c0e96d60a8b11aab089b52f09` (2026-09-29) :
  https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF ; même révision :
  `tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.rco-allocation.txt` (type de chaque tenseur de
  l'original) et tailles des fichiers originaux via l'API Hugging Face (shard 1 : 37 623 740 192 octets ; shard 2 :
  28 800 138 432 octets, identique au nôtre).
- GSQ, commit `03fc16484c369e3127225615d5e03e8d3a6043e3` (dernier push le 2026-07-11) :
  https://github.com/IST-DASLab/GSQ (README, `src/quantization/gumbel_quantizer_2bit.py`, grille `{−2, −1, 0, 1} × s`).
- Articles cités par la fiche, non lus : GSQ arXiv 2604.18556, RCO arXiv 2605.00649.
- MLX 0.32.5 (installé dans `moteur/.venv`) : `mlx/include/mlx/backend/metal/kernels/quantized.h` (chargement de `x`
  divisé par 4, 16, 64 pour 2 bits) et documentation de `mx.quantize`.

## 8. Ce qui reste incertain

1. **Pas d'oracle indépendant du sens des poids Q2_0.** Toutes les références (C de ggml, gguf-py `master`, Strata, nos
   décodeurs) appliquent la même formule, et le seul décodeur Q2_0 qu'on a exécuté en comparaison est celui de Strata.
   La preuve que les valeurs « ont du sens » repose sur les statistiques (§6.2) et sur le fait que llama.cpp et Strata
   produisent du texte correct avec ce fichier. Le test décisif viendra à l'étape 1 du moteur : obtenir les mêmes
   premiers mots que Strata.
2. Le lien entre la grille GSQ `{−2, −1, 0, 1} × s` et `d = −s` est une déduction (l'exporteur GGUF d'ISTA n'est pas
   publié). Il n'a aucune incidence sur le décodage.
3. Ce fichier « abliterated » n'est pas dans le dépôt d'ISTA : c'est une modification faite par un tiers, que ses
   métadonnées ne décrivent pas. On sait (§1.1) que 94 matrices ont été ré-encodées en Q8_0 ; on ne sait pas si les
   octets des experts Q2_0 sont identiques à ceux d'ISTA (il faudrait comparer quelques Ko des deux fichiers ; non
   fait, car il faudrait télécharger une partie de l'original). Leur signature GSQ (48 % de `d` négatifs) laisse penser
   qu'ils n'ont pas été requantifiés.
4. `general.file_type = 41` correspond à `MOSTLY_Q2_0` dans gguf-py, alors que `ggml.h` numérote
   `GGML_FTYPE_MOSTLY_Q2_0 = 28` : ce sont deux énumérations différentes (llama contre ggml). Sans effet : seul le type
   de chaque tenseur compte.
5. Les stratégies GPU du §2.6 viennent de la lecture du code, pas de mesures faites ici. Les chiffres de vitesse cités
   viennent de la documentation de Strata.
6. Les correspondances MLX autres que Q2_0 (§4) n'ont pas été testées.
7. Aucun `d` sous-normal n'a été vu (minimum 2,0·10⁻³), mais nos décodeurs doivent faire la conversion fp16 complète.
8. Les formats de l'annexe A n'ont été vérifiés sur aucune donnée réelle (ils n'existent pas dans nos fichiers).

## Annexe A. Formats du fichier original d'ISTA absents du nôtre

Utile seulement si le moteur doit aussi lire le GGUF d'origine (ou la variante Coder). D'après `ggml-common.h` et
`ggml-quants.c` (même commit qu'au §7) ; non vérifié sur des données.

- **Q4_0** (type 2) : 32 poids, 18 octets. Octets 0–1 : `d` (fp16) ; octets 2–17 : `qs[16]`. Pour `j` de 0 à 15 :
  `w[j] = d × ((qs[j] ET 0xF) − 8)`, `w[j + 16] = d × ((qs[j] >> 4) − 8)`.
- **Q5_0** (type 6) : 32 poids, 22 octets. Octets 0–1 : `d` (fp16) ; octets 2–5 : `qh` (uint32, le bit `k` est le
  5e bit du poids `k`) ; octets 6–21 : `qs[16]`. Pour `j` de 0 à 15 :
  `w[j] = d × (((qs[j] ET 0xF) OU (bit j de qh) << 4) − 16)`,
  `w[j + 16] = d × (((qs[j] >> 4) OU (bit j + 16 de qh) << 4) − 16)`.
- **IQ4_NL** (type 20) : décrit au §3.6 ; chez ISTA, 7 `ffn_down_shexp` l'utilisent aussi.

## Annexe B. Moteur générique : CYBER-FROST 3.8 et les autres formats (ajout du 26/11/2026)

Le moteur ne suppose plus aucun format : chaque tenseur est lu d'après le type de son en-tête. Fichier visé :
`~/modeles-ia/cyber-frost-3.8/CYBER-FROST-3.8-Q2_K_S.gguf` (83 Go, un seul fichier, architecture `qwen4exp`,
`general.size_label` 512x56B, fine-tune de Qwen3.8-Flash-Next).

### B.1 Ce que contient CYBER-FROST

| type | tenseurs | rôle |
|---|---|---|
| Q2_K | 518 | experts gate/up, routeurs `ffn_gate_inp` (!), `ssm_alpha`/`ssm_beta`, attention, `ssm_out`, expert partagé gate/up, `ple_key`/`ple_value` |
| Q4_0 | 145 | experts down, `ffn_down_shexp`, `hc_ffn_down`, **la table n-gram** `per_layer_token_embd` (90 octets par ligne, comme l'IQ4_NL de Flash-Next) |
| Q5_1 | 266 | hyper-connexions `hc_*` (sauf `hc_ffn_down`), indexeur `q_proj`/`k_proj`, `output_hc_*` |
| Q4_K | 2 | `token_embd`, `output` |
| Q8_0 | 23 | la couche MTP `blk.48` (49 blocs, `nextn_predict_layers` = 1) : ignorée par la passe avant |
| F32 | 302 | normes, `ssm_a`, `ssm_conv1d`, `ple_conv1d` (F16 chez Flash-Next) |

Experts : gate/up `[2560, 640, 512]` en Q2_K (537 600 octets par expert), down `[640, 2560, 512]` en Q4_0
(921 600 octets), soit **1 996 800 octets par expert** (1 382 400 chez Flash-Next). Partie dense hors experts,
plongements et table n-gram : 1,71 Gio (3,5 Gio chez Flash-Next) ; le budget du cache d'experts monte d'autant
(15,75 Gio au lieu de 14, `modele.budget_par_defaut`).

Deux différences de comportement, qui viennent de l'en-tête et que nous reproduisons comme llama.cpp :

- `attention.compress_ratios` vaut **0 pour toutes les couches** (4 pour les couches QSA de Flash-Next). llama.cpp
  (`src/models/qwen4exp.cpp`, `qsa = … compress_ratios[il] > 0`) fait alors une attention **dense** à toute longueur :
  l'indexeur n'est pas utilisé. `Modele.budgets` donne un budget illimité à ces couches.
- Le gabarit de discussion commence par `{%- set enable_thinking = true %}` (réflexion toujours active) et ajoute un
  message système fixe : le prompt de « court » fait 135 jetons (26 chez Flash-Next).

### B.2 Formats ajoutés (`quants.py`), vérifiés bit à bit contre `strata_quants.dequantize`

| format | bloc | décodage | affine MLX exact ? |
|---|---|---|---|
| Q4_0 (2) | 32 poids, 18 o : `d` fp16, `qs[16]` | `w = (q − 8)·d`, quartets bas = poids 0–15, hauts = 16–31 | oui : 4 bits, groupe 32, échelle `d`, biais `−8d` |
| Q4_1 (3) | 32 poids, 20 o : `d`, `m`, `qs[16]` | `w = q·d + m` | oui : 4 bits, `d`, `m` |
| Q5_0 (6) | 32 poids, 22 o : `d`, `qh` (u32), `qs[16]` | `w = (q − 16)·d`, 5e bit du poids j = bit j de `qh` | oui : 5 bits, `d`, `−16d` |
| Q5_1 (7) | 32 poids, 24 o : `d`, `m`, `qh`, `qs[16]` | `w = q·d + m` | oui : 5 bits, `d`, `m` |
| Q8_1 (9) | 32 poids, 36 o : `d`, `s`, `qs[32]` int8 | `w = q·d` | (rare : non converti) |
| Q2_K (10) | 256 poids, 84 o : `scales[16]`, `qs[64]`, `d`, `dmin` | sous-bloc s = 8n + 2j + h de 16 poids consécutifs : `q = (qs[32n + 16h + l] >> 2j) & 3`, `w = d·(sc & 15)·q − dmin·(sc >> 4)` | **non** (sous-blocs de 16 avec minimum ; MLX n'a que des groupes de 32 à 128) |

Les produits « exacts » le sont parce que `d·q` tient sans arrondi en float32 (11 bits de `d` × 4 ou 5 bits de `q`) :
`d·q − 8d = (q − 8)·d` au bit près. Tests : `tests/test_formats.py` (vrais tenseurs de CYBER-FROST et blocs
aléatoires de chaque format).

### B.3 Noyaux Metal génériques (`noyaux.py`)

Un **chargeur** par format (`_CHARGES_SRC`) : 16 poids consécutifs d'une ligne → 16 codes et `(a, b)` tels que
`poids = a·code + b`. Le même chargeur sert au GEMV des projections denses, à la déquantification (lecture du prompt) et
au noyau MoE ; un noyau MoE est compilé par trio de formats (gate, up, down) rencontré. 16 formats : Q2_0, Q2_K, Q3_K,
Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, BF16, F16, F32, plus les 7 i-quants de l'annexe C
(23 en tout). Le catalogue refuse tout format que `quants.py` ne sait pas décoder (TQ1_0, TQ2_0, MXFP4…).

Choix par format pour une matrice dense (`poids.Lineaire.depuis`) : Q2_0 et les formats à équivalent affine exact
(Q8_0, Q4_K, Q4_0, Q4_1, Q5_0, Q5_1) → `mx.quantized_matmul` ; IQ4_XS, Q3_K, Q5_K, Q2_K, IQ4_NL et les i-quants
→ nos GEMV sur les blocs GGUF ; le reste → float16. Les hyper-connexions en affine (CYBER-FROST) passent par un graphe compilé
(`hyper._compile`), comme les matrices float16 de Flash-Next.

### B.4 Experts de taille variable et lecture du prompt

- `cache_experts.ExpertsEnCache` lit dans l'en-tête, pour chaque couche de la passe avant (les couches MTP en plus
  sont ignorées), le format et la taille par expert de gate, up et down ; une place de l'arène = les trois matrices à
  des décalages fixes alignés sur 256 octets (`dispositions[l]`, une `noyaux.Disposition` par couche).
- Génération et prompts de moins de 512 jetons : noyau MoE générique par paires (jeton, expert), dans l'arène, en
  float32 (CYBER-FROST, 10 experts : 0,27 ms, ≈ 74 Go/s, contre 0,21 ms pour le noyau Q2_0 de Flash-Next).
- Prompts plus longs : couche par couche comme Flash-Next, l'attention par morceaux de 1 024 jetons puis le MoE de
  4 096 jetons à la fois ; les experts choisis sont déquantifiés en float16 par lots de 64 (≈ 630 Mo) puis multipliés
  par `mx.gather_mm` sur les paires triées par expert.
- Format sans chargeur Metal : repli NumPy (`moe._routes_numpy`), juste mais lent.
- Les conversions vers l'affine de MLX se font par paquets de lignes (~4 M de poids) : en une fois, la tête Q4_K de
  CYBER-FROST laissait ~2,4 Gio de mémoire NumPy au processus.
- Diagnostic `LUMEN_EMULER_LLAMA=1` : arrondit les activations des experts comme llama.cpp sur le CPU (Q8_K par 256
  pour les K-quants, Q8_0 par 32 pour Q4_0). Il ne rapproche pas nos mots de ceux de llama.cpp (94/96 avec ou sans) :
  les deux quasi-égalités restantes relèvent du bruit de calcul.

## Annexe C. i-quants : IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (ajout du 26/11/2026)

Pour **Qwen3.8-Flash-Next IQ3_XXS** (SC117, abliterated ; téléchargé et vérifié le 26/11/2026 : 47 342 144 896 o,
SHA-256 de la source). Experts gate/up (même type dans une couche) = 9 couches IQ2_XXS, 10 IQ2_XS, 10 IQ2_S, 6 IQ3_XXS,
13 IQ3_S ; experts down = 30 couches Q2_0 et 18 IQ4_NL (lignes de 640 : pas de bloc de 256 possible) ; parties denses
de IQ3_S à Q6_K (surtout Q6_K, IQ4_XS, Q4_K), `token_embd` en IQ3_S, `output` en Q5_K, 96 petits tenseurs en Q8_0.
IQ1_S et IQ1_M sont lus aussi (facultatifs). C.1 à C.4 ont d'abord été vérifiés sur des blocs synthétiques (les i-quants
acceptent des octets quelconques) ; C.6 donne les vérifications sur le vrai fichier.

### C.1 Grilles

Chaque i-quant remplace des codes par l'indice d'un point d'une **grille** : un petit vecteur de 8 valeurs (IQ1, IQ2) ou
de 4 (IQ3). Les grilles sont des constantes du format, relevées dans `ggml/src/ggml-common.h` (llama.cpp, commit
`09c1410642fa`, §7) et rangées sous forme compacte dans `lumen_moteur/grilles_iq.py` (indice de niveau de chaque
coordonnée sur 2 ou 3 bits, 16 bits par point) ; le test les compare aux tables de Strata.

| grille | points × valeurs | valeurs possibles | formats |
|---|---|---|---|
| `iq2xxs` | 256 × 8 | 8, 25, 43 | IQ2_XXS |
| `iq2xs` | 512 × 8 | 8, 25, 43 | IQ2_XS |
| `iq2s` | 1 024 × 8 | 8, 25, 43 | IQ2_S |
| `iq3xxs` | 256 × 4 | 4, 12, 20, 28, 36, 44, 52, 62 | IQ3_XXS |
| `iq3s` | 512 × 4 | 1, 3, 5, …, 15 | IQ3_S |
| `iq1s` | 2 048 × 8 | −1, 0, +1 | IQ1_S, IQ1_M |

Signes : un bit par poids, à 1 = négatif (bit `j` d'un octet → poids `8i + j`). IQ2_XXS, IQ2_XS et IQ3_XXS n'en rangent
que 7 par groupe de 8 : le 8e complète la parité (`ksigns_iq2xs` de ggml = `i | (popcount(i) & 1) << 7`, calculé, pas
stocké).

### C.2 Blocs (256 poids chacun, little-endian)

| type (n°) | octets | contenu | décodage |
|---|---|---|---|
| IQ2_XXS (16) | 66 | `d` fp16, puis 8 groupes de 32 poids × 8 o : 4 indices (octets) et un u32 = 4 × 7 bits de signes (bits 0–27) + échelle `s` (bits 28–31) | `w = d·(0,5 + s)·0,25 × (± iq2xxs[indice])` |
| IQ2_XS (17) | 74 | `d`, 32 × u16 (bits 0–8 = indice, 9–15 = 7 signes), `scales[8]` | échelle par 16 poids : quartet bas puis haut de `scales[g/2]` ; même formule, grille `iq2xs` |
| IQ2_S (22) | 82 | `d`, `qs[32]`, `signes[32]`, `qh[8]`, `scales[8]` | point `k` : indice `qs[k] | ((qh[k/4] >> 2·(k%4)) & 3) << 8` (grille `iq2s`), signes = octet `k` ; échelle par 16 |
| IQ3_XXS (18) | 98 | `d`, 64 indices (octets), 8 × u32 (4 × 7 signes + `s`) | groupe de 32 : `w = d·(0,5 + s)·0,5 × (± iq3xxs[indice])` |
| IQ3_S (21) | 110 | `d`, `qs[64]`, `qh[8]` (9e bit), `signes[32]`, `scales[4]` | indice `qs[k] | (bit k%8 de qh[k/8]) << 8` ; groupe de 32 `g` : `w = d·(1 + 2s) × (± iq3s[indice])`, `s` = quartet `g%2` de `scales[g/2]` |
| IQ1_S (19) | 50 | `d`, `qs[32]`, 8 × u16 `qh` | groupe de 32 : `dl = d·(2·((qh >> 12) & 7) + 1)`, décalage `δ = ±1/8` (bit 15 à 1 : −) ; point `l` : indice `qs[4g + l] | ((qh >> 3l) & 7) << 8` ; `w = dl·(iq1s + δ)` |
| IQ1_M (29) | 56 | `qs[32]`, `qh[16]`, 4 × u16 d'échelles | pas de champ `d` : ses 16 bits sont les quartets hauts des 4 mots (`sc0 >> 12 | (sc1 >> 8) & 0xF0 | (sc2 >> 4) & 0xF00 | sc3 & 0xF000`) ; échelle du groupe de 16 `g` : `(sc[g/4] >> 3·(g%4)) & 7`, `dl = d·(2s + 1)` ; point `k` : quartet `k` de `qh` = 3 bits hauts de l'indice + signe de `δ` |

Ordre des opérations (pour le bit à bit) : ggml calcule l'échelle comme écrit, de gauche à droite (`d × (0,5 + s)`, puis
`× 0,25`), puis `(échelle × valeur) × ±1`. Nous appliquons le signe à la valeur de la grille avant le produit : même
float32, l'arrondi au plus proche étant symétrique. IQ1 : `grille + δ` est exact.

### C.3 Vérifications (`tests/test_formats.py`)

- Grilles et signes = tables de Strata (`strata_quant_tables`), entrée par entrée.
- Décodeurs NumPy (`quants.py`) **bit à bit** identiques à `strata_quants.dequantize` pour les 7 formats, sur 2 048
  blocs aléatoires avec des `d` ordinaires et 2 048 avec des `d` extrêmes (0, −0, sous-normaux 6·10⁻⁸ et 10⁻⁶, 6,5·10⁴,
  −1,5·10⁴) ; 8 192 + 8 192 blocs par format lors de la mise au point. Vitesse : 250 à 800 M poids/s ; décodage par
  paquets de ~4 M poids (les temporaires pèsent ~8 fois la sortie).
- Noyaux Metal : déquantification bit à bit = NumPy ; GEMV (T = 1 et 4) à ~10⁻⁷ d'une référence float64 ; noyau MoE à
  ~2·10⁻⁷ sur des arènes synthétiques (IQ3_S/IQ3_XXS/IQ4_NL, IQ2_XXS/IQ2_S/Q2_0, IQ2_XS/IQ1_M/Q2_0, IQ1_S/IQ3_S/IQ4_NL).
- Catalogue : l'en-tête de Flash-Next Q2_0 avec les types de Flash-Next IQ3_XXS est « pris en charge » ; un TQ1_0 est
  refusé avec son nom.
- Non-régression : 52 tests ; `outils/verifier.py` sur Flash-Next Q2_0 : 95/96 mots, écarts de log-prob 0,0171 /
  0,0313 / 0,0032, identiques au code d'avant (même mesure faite sur une copie de `HEAD`).

### C.4 Noyaux et vitesse (M5, MLX 0.32.5)

Un chargeur par format dans `noyaux._CHARGES_IQ` (16 poids : 2 points de 8 ou 4 points de 4, 16 bits de signes, une
échelle ; lectures par `ushort`, tous les blocs ayant une taille paire). Il sert au GEMV dense, à la déquantification
(prompt) et au noyau MoE générique, pour n'importe quel trio de formats. Les grilles sont des tableaux `constant`
(IQ2 : `uint2` = les 8 octets du point ; IQ3 : `uint` ; IQ1 : `ushort`, 2 bits par valeur), ajoutés seulement aux noyaux
qui en ont besoin (`_entete`).

Noyau MoE, une couche, 10 experts, T = 1, experts tirés au hasard parmi 800 (lus en mémoire, pas dans le cache du
GPU) ; « débit » = 48 couches enchaînées, « latence » = une attente par couche :

| gate / up / down | Mo lus par couche | débit | Go/s | latence |
|---|---|---|---|---|
| Q2_0 / Q2_0 / Q2_0, noyau historique `moe_q2` | 13,8 | 124 µs | 111 | 300 µs |
| Q2_0 × 3, noyau générique | 13,8 | 124 µs | 112 | 295 µs |
| IQ2_XXS / IQ2_XXS / Q2_0 | 13,1 | 149 µs | 88 | 315 µs |
| IQ2_XS / IQ2_XS / Q2_0 | 14,1 | 146 µs | 96 | 320 µs |
| IQ2_S / IQ2_S / Q2_0 | 15,1 | 150 µs | 101 | 323 µs |
| IQ3_XXS / IQ3_XXS / Q2_0 | 17,2 | 158 µs | 109 | 336 µs |
| IQ3_S / IQ3_S / Q2_0 | 18,7 | 166 µs | 113 | 347 µs |
| IQ2_XXS / IQ2_XXS / IQ4_NL | 17,7 | 191 µs | 92 | 371 µs |
| IQ3_S / IQ3_S / IQ4_NL | 23,3 | 211 µs | 110 | 393 µs |
| IQ1_S / IQ1_S / Q2_0 ; IQ1_M / IQ1_M / IQ4_NL | 11,0 ; 16,4 | 151 ; 199 µs | 73 ; 82 | 329 ; 374 µs |

Les IQ3 vont aussi vite que Q2_0 par octet (limite : la mémoire) ; les IQ2 et IQ1, plus compacts, sont limités par le
calcul : gate + up (32,8 M poids pour 10 experts) prennent ~100 µs quel que soit le format, soit ~330 G poids/s. Pour
le mélange de Flash-Next IQ3_XXS,
estimation : ~8,2 ms d'experts par jeton (cache chaud) contre 6,0 ms pour Flash-Next Q2_0 ; 838 Mo d'experts lus par jeton
contre 664.

Essais écartés (mesurés) : grilles copiées en mémoire threadgroup comme llama.cpp (pas de gain, ±3 %) ; conversion
vectorisée `uchar4 → float4` et signes par OU exclusif (17 % plus lent). GEMV dense 6144 × 2560 : 66 à 112 µs selon le
format (2 lignes par groupe SIMD, comme les autres formats).

### C.5 Limites

- Lecture d'un long prompt : les matrices denses en i-quant sont déquantifiées en float32 (comme Q3_K, Q5_K…), les
  experts en float16 par lots de 64.
- La place unique du cache d'experts (plus gros expert de toutes les couches : 2 329 600 o, contre 1 746 133 o en
  moyenne, soit 25 % de la mémoire du cache perdue) est remplacée par des places de taille variable (C.7).

### C.6 Sur le vrai fichier (26/11/2026)

- **Poids décodés** : 3 tenseurs de chaque format (experts : n° 0, 257 et 511 de 3 couches) décodés par `quants.py`
  et par `strata_quants.dequantize` : **identiques au bit près** pour les 15 formats du fichier. Moyennes ≈ 0
  (|moyenne| < 10⁻⁴ hors normes), écarts-types des experts 1,2 à 1,6·10⁻² comme ceux du fichier Q2_0 (1,1 à 1,5·10⁻²),
  corrélation avec les mêmes tenseurs du Q2_0 : 0,79 à 0,90 pour les experts IQ2/IQ3, 0,92 à 0,94 pour IQ4_NL, 0,95 à
  0,98 pour les down Q2_0 (quantifiés autrement), 0,97 à 1,000 pour les denses.
- **Mêmes mots que Strata** (`outils/verifier.py`, référence `mesures/strata-iq3xxs-20261126-185737.json`, Strata 0.2.22,
  moteur Metal 0.1.69) : **95/96** (31, 32, 32), écart moyen de log-prob 0,0109 / 0,0262 / 0,0018. Le seul écart est une
  quasi-égalité : mot 6 « brû » (−0,982) / « aspir » (−1,154) chez nous, « aspir » (−1,035) / « brû » (−1,088) chez
  Strata. Avant le passage des matrices Q6_K en natif (ci-dessous), le mot 0 différait aussi (94/96) : « Un » (−0,762)
  / « Le » (−0,776) chez nous, « Le » / « Un » chez Strata ; lu jeton par jeton, notre moteur choisissait déjà « Le ».
  Nos deux façons de lire un prompt diffèrent de 0,17 à 0,51 au plus sur les 50 premiers candidats, autant que pour Q2_0
  (0,17 à 0,30) : bruit de calcul. Strata lit d'ailleurs ses prompts avec une part des experts sur le processeur
  (« CPU share », écarts annoncés KL ≈ 0,004).
- **Q6_K en natif** (`noyaux.TYPES_NATIFS`) : les 42 matrices denses Q6_K de ce fichier (0,46 Gio, surtout `attn_qkv`,
  `attn_v`, `attn_k`) étaient décodées en float16 (1,12 Gio, lues 2,4 fois plus lentement) ; elles restent maintenant en
  blocs GGUF (GEMV maison, 117 Go/s ; 12 grandes matrices : 1,9 ms au lieu de 4,6) : −0,66 Gio, ~5 ms de moins par jeton,
  et le calcul exact de ggml au lieu d'un arrondi float16.
- **Corrigé en route** (vrai pour tous les modèles, vu ici) : à la fin de chaque couche d'un long prompt, `adopter`
  copiait dans le cache, depuis la zone tampon, les experts des 8 derniers jetons ; en adopter un pouvait évincer un AUTRE
  expert de la liste encore en cache, que `places_couche` n'avait donc pas lu dans la zone ; il était ensuite « adopté »
  depuis sa place vide de la zone, qui contenait l'expert d'une autre couche. Résultat : poids faux dans le cache, NaN
  et texte « !!!! » au long prompt suivant (ou dès le premier, cache froid). Avec les petites classes d'IQ3_XXS (LRU de
  quelques dizaines à quelques centaines de places), cela arrivait à chaque long prompt. Les experts adoptés sont
  désormais protégés et copiés depuis l'endroit où ils ont vraiment été lus (`tests/test_cache_variable.py`, qui
  échoue avec l'ancien code). Le générateur s'arrête aussi au premier NaN au lieu d'écrire « !!!! », et `banc.py` /
  `profil.py` refusent une mesure dont le texte est vide ou fait de « ! ».

### C.7 Places de taille variable (`cache_experts.py`)

- Une **classe** par taille d'expert : Flash-Next IQ3_XXS en a 9 (1 305 600 à 2 329 600 o) ; Flash-Next Q2_0 et
  CYBER-FROST une seule (même cache qu'avant). Chaque classe a ses places, exactement à sa taille, et son propre LRU.
- Numéro de place = décalage / `unite`, `unite` = PGCD des tailles (25 600 o pour IQ3_XXS ; une seule classe : la taille
  d'un expert, donc le numéro de place d'avant). Les noyaux n'ont pas changé : ils multiplient le numéro par
  `Disposition.place`, qui vaut désormais `unite` ; chaque couche a ses propres décalages gate/up/down.
- **Parts** : avec le profil d'usage (`profils/<modèle>.npy`), les experts les plus demandés d'abord, toutes couches
  confondues, jusqu'à remplir l'arène (à égalité, chaque couche à tour de rôle) ; sans profil, autant de places par
  couche. Le classement ne divise pas par la taille : un défaut coûte la lecture de l'expert, proportionnelle à sa taille.
- **Emprunt** : une demande de ≤ 64 jetons peut vouloir les 512 experts d'une couche à la fois (tous protégés) ; si sa
  classe n'a plus de place libérable, l'expert prend une place d'une classe plus grande. La plus grande classe garde
  pour cela au moins 512 + 16 places (cache, ou mémoire des zones tampon prêtée pendant la génération).
- Zones tampon des longs prompts : 2 × 512 places de la plus grande taille ; la couche l y range l'expert e à
  e × taille(l). Hors long prompt, leur mémoire est prêtée au cache, découpée en places de chaque classe.
- `LUMEN_PLACES_UNIFORMES=1` : une seule taille de place (la plus grande), comme avant (mesures, diagnostic).

Gain (`outils/profil.py`, IQ3_XXS, Q6_K natif, profil de préchauffage calibré sur les 12 questions de
`profil.py --calibrer`, différentes de celles des mesures ; `mesures/profil-iq3xxs-{rapide,econome}-{uniformes,variables}.json`,
textes vérifiés) :

| réglage | places (cache + zones) | long prompt 2 295 jetons, cache froid | cache chaud : réussite, experts lus par jeton | jetons/s (chaud) |
|---|---|---|---|---|
| rapide (14 Gio), place unique | 5 428 + 1 024 = 6 452 | 15,9 s (21 410 experts lus) | 84 à 90 %, 48 à 74 | 11,7 |
| rapide, places variables | 7 330 + 1 384 = 8 714 (**+35 %**) | 15,4 s (18 747) | 87 à 93 %, 34 à 54 | **12,3** (+6 %) |
| econome (6,5 Gio), place unique | 1 971 + 1 024 = 2 995 | 17,4 s (26 368) | 74 à 82 %, 89 à 123 | 9,9 |
| econome, places variables | 2 658 + 1 369 = 4 027 (**+34 %**) | 15,3 s (25 164) | 78 à 85 %, 70 à 104 | **10,6** (+7 %) |

Empreinte inchangée (rapide 20,1 Gio, pic 20,8 ; econome 12,1 Gio, pic 13,2) : les places variables remplissent la même
mémoire avec un tiers d'experts en plus. Le gain en vitesse reste modeste parce que la lecture des experts manquants
(~0,6 ms par matrice, 16 fils en parallèle) ne coûte qu'une partie du jeton : ~17 à 22 ms sur ~80 en mode rapide.

### C.8 Réglage de mémoire à chaud (`ExpertsEnCache.redimensionner`, `POST /lumen/memoire`)

Passer de « rapide » à « econome » (ou l'inverse) ne redémarre plus le moteur : la partie dense et les conversations
gardées restent en place. L'ancienne arène est rendue au système AVANT d'allouer la nouvelle (les deux ensemble
dépasseraient la mémoire : 14 + 6,5 Gio à côté de 5 Gio de partie dense et du reste de macOS), puis les experts qui y
étaient, du plus au moins récent, sont relus sur le SSD autant qu'il en tient ; une arène plus grande finit de se
remplir en fond (lots de 64, inscrits seulement une fois lus, en tête du LRU), selon l'usage relevé depuis le démarrage
et le profil. Le serveur attend la fin de la génération en cours (son verrou). Instantanés de conversation : 4 → 2 en
econome (les plus récents gardés). Mesures : voir le README du moteur.
