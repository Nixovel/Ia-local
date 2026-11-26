# Qwen3.8-Flash-Next (`qwen4exp`) : spécification des blocs hors attention

Portée : tout ce qui n'est pas un bloc d'attention. Ça comprend l'entrée (token_embd et la table n-gram « PLE »), les
hyper-connexions, le MoE, les normalisations, la tête de sortie, la couche MTP (en bref) et le gabarit de discussion. Les
blocs d'attention (Gated DeltaNet, attention complète QSA, indexeur) sont décrits ailleurs ; on les note ici `Attn_l(x)`,
une fonction de ℝ^2560 vers ℝ^2560.

Fichiers visés : `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-0000{1,2}-of-00002.gguf` et `mtp-q2_0.gguf` (dossier
`/Users/arthur/modeles-geants/flash-next-q2_0/`). La liste des tenseurs se trouve dans `docs/carte-du-modele.txt`.

Toutes les valeurs marquées **[vérifié]** ont été lues dans les GGUF locaux. On a lu l'en-tête puis quelques octets par
`seek`, sans jamais charger un fichier entier (voir § 10).

---

## 0. Conventions

| Symbole | Valeur | Origine |
|---|---|---|
| `D` | 2560 | `qwen4exp.embedding_length` |
| `HC` | 4 | `qwen4exp.hyper_connection.count` |
| `r` | 320 | `qwen4exp.hyper_connection.low_rank` |
| `HCD` | 10240 = HC·D | |
| `E`, `k` | 512 experts, 10 actifs | `expert_count`, `expert_used_count` |
| `F` | 640 | `expert_feed_forward_length` = `expert_shared_feed_forward_length` |
| `V` | 248320 | taille du vocabulaire |
| `ε` | 1e-6 | `attention.layer_norm_rms_epsilon` = 9.99999974752427e-07 |

- **Ordre des dimensions GGUF.** `ne = [a, b]` : `a` est la dimension contiguë. Pour une matrice de poids, `a` est
  l'entrée et `b` la sortie. On a donc `y = W·x`, avec `W` de forme numpy `(b, a)`. En MLX, cela s'écrit `y = x @ W.T`.
  Exemple : `hc_attn_down [10240, 320]` donne `W_down` de forme (320, 10240).
- **Résidu multi-flux.** `R ∈ ℝ^{HC×D}` est rangé « flux à l'extérieur, D à l'intérieur ». Le vecteur plat de 10240
  vaut `[R_0 | R_1 | R_2 | R_3]`. Tout poids de taille 10240 (normes, sortie de `up`, entrée de `down` et `inject`,
  `ple_key`, conv PLE) suit ce rangement : le flux `s` occupe les indices `[s·2560, (s+1)·2560)`.
- **RMSNorm.** `rms(x) = x / sqrt(mean(x²) + ε)`, calculée en float32.
- **Norme groupée.** `gnorm(X, γ)` : pour chaque flux `s` pris **séparément**, `rms(X_s) ⊙ γ_s`. La moyenne porte sur
  2560 valeurs, pas sur 10240. `γ_s = γ[s·2560:(s+1)·2560]`.
- `σ` désigne la sigmoïde, et `silu(x) = x·σ(x)`.
- Dans le GGUF principal, les `γ` des normes contiennent **déjà le « +1 »** (voir § 5.1). On calcule donc `rms(x)·γ`
  directement.

---

## 1. La passe avant en un coup d'œil

```python
# t[0..T-1] : ids de jetons ; état par séquence : 2 derniers ids (PLE), 9 lignes de conv PLE, états d'attention
x0 = dequant(token_embd, t)                 # (T, 2560)
R  = repeat(x0[:, None, :], 4, axis=1)      # (T, 4, 2560) : 4 copies identiques (passage de 1 à 4 flux)
for l in range(48):
    if l == 1:                              # ple.layers = [1] (0-based ; HF ple_layer_ids = [2], 1-based)
        R = R + PLE(R, t)                   # § 2.2, AVANT le mix HC de l'attention
    xin, inj = hc_mix(R, blk[l].hc_attn_*)  # (T, 2560), (T, 4)                         § 3
    y = Attn_l(xin)                         # GDN si (l+1) % 4 != 0, sinon attention QSA (l = 3, 7, ..., 47)
    R = R + inj[:, :, None] * y[:, None, :] # « combine » : chaque flux reçoit y pondéré par son poids
    xin, inj = hc_mix(R, blk[l].hc_ffn_*)
    y = MoE_l(xin)                          # § 4
    R = R + inj[:, :, None] * y[:, None, :]
h_mtp  = R.reshape(T, 10240)                # entrée de la couche MTP (avant le mixeur final)
x      = hc_mix_head(R, output_hc_*)        # (T, 2560) : passage de 4 à 1 flux ; c'est la « norme finale »
logits = x @ W_out.T                        # W_out = output.weight, (248320, 2560)
```

**Il n'existe ni `attn_norm`, ni `ffn_norm`, ni `post_attention_norm`, ni `output_norm`.** Les hyper-connexions les
remplacent : leur `hc_*_norm` fait la normalisation d'entrée de chaque sous-bloc.

---

## 2. Entrée

### 2.1 `token_embd`

| Tenseur | Type | ne | Remarque |
|---|---|---|---|
| `token_embd.weight` | Q3_K | [2560, 248320] | ligne `t` = 2560 valeurs = 10 blocs Q3_K de 110 o, soit 1100 o par ligne |

- Pas de facteur d'échelle (aucune multiplication par √D) et pas de BOS (`tokenizer.ggml.add_bos_token = False`).
- **Non liée** à `output.weight` : `tie_word_embeddings = false` dans le config.json HF. **[vérifié]** Le cosinus entre
  les lignes de `token_embd` et de `output` pour un même jeton vaut environ 0 (±0,01).

### 2.2 PLE : plongements n-gram hachés (module de type « Engram »)

#### Constantes (KV `qwen4exp.ple.*`)

| KV | Valeur [vérifié] | Rôle |
|---|---|---|
| `ple.layers` | `[1]` | seule couche PLE (0-based) ; c'est une couche GDN |
| `ple.ngram_size` | 3 | ordres 2 et 3 ; c'est **aussi la dilatation** de la conv |
| `ple.heads_per_ngram` | 8 | 16 têtes : 0..7 = bigrammes, 8..15 = trigrammes |
| `ple.conv_kernel` | 4 | noyau de la conv en profondeur (depthwise) |
| `ple.layer_multipliers` | `[23703573157769, 20109073645365, 8052911324071]` | `m0` jeton courant, `m1` jeton t−1, `m2` jeton t−2 |
| `ple.head_offsets` | 16 valeurs (0, 20000003, …) | somme cumulée des tailles |
| `ple.head_vocab_sizes` | 16 valeurs (20000003 … 20000171) | les 16 premiers nombres premiers ≥ 20 000 000 |
| `ple.eos_token_id` | 248044 `<|endoftext|>` | **réinitialise les n-grammes** |
| `ple.image_token_id` | 248056 `<|image_pad|>` | id à hacher aux positions d'image |
| `embedding_length_per_layer_input` | 160 | largeur d'une ligne de table (2560 / 16) |

**[vérifié]** La recette HF (splitmix64, seed 1234, vocab 248320, index PLE 0, premiers après 19 999 999) redonne
exactement ces multiplicateurs et ces tailles. Le moteur doit néanmoins **lire les valeurs du GGUF** et non les
recalculer.

#### Hachage (sur CPU, en entiers exacts)

```python
EOS = 248044                       # ple.eos_token_id (et non le 248046 <|im_end|> du tokenizer)

def ple_rows(tok, p1, p2):         # tok = jeton courant ; p1 = jeton en t-1 ; p2 = jeton en t-2 (None avant le début)
    ctx, cut = [tok], False
    for q in (p1, p2):
        cut = cut or q is None or q == EOS
        ctx.append(EOS if cut else q)
    rows = []
    for n in (2, 3):
        mix = 0
        for j in range(n):
            mix ^= ctx[j] * m[j]                     # produit < 2^63 : pas de dépassement en int64/uint64
        for g in range(8):
            h = (n - 2) * 8 + g
            rows.append(mix % vocab[h] + offset[h])  # < 320 001 446 : tient en int32
    return rows                                      # 16 indices, têtes dans l'ordre 0..15
```

Règles, identiques dans HF, llama.cpp et vLLM :

- Un prédécesseur absent (début de séquence, ou cache vide) se lit comme EOS. L'état initial vaut donc `[EOS, EOS]`.
- Si un EOS apparaît dans la fenêtre (en t−1 ou t−2), il est remplacé par EOS, ainsi que **tout ce qui le précède**.
  Exemple : avec t−1 = EOS, on a ctx = [tok, EOS, EOS].
- **Un jeton courant égal à EOS ne coupe pas son propre contexte** : ctx = [EOS, t−1, t−2]. Il ne coupe qu'à partir du
  jeton suivant.
- Seul 248044 coupe la fenêtre. `<|im_end|>` (248046) et les autres jetons spéciaux sont hachés comme des jetons
  ordinaires.
- Une position d'image (embeddings fournis sans id) est hachée avec 248056.
- L'état à garder par séquence est simple : les 2 derniers ids. En cas de retour arrière (spéculatif, KV tronqué), il
  faut le restaurer de façon cohérente.
- **Max bits** : `248319 × m0` tient sur 63 bits. Le XOR de valeurs positives reste donc < 2^63. En Python on utilise
  des `int` ; en numpy, des `int64` ou des `uint64`.

**Vecteurs de test [vérifié]**, séquence `[248045 <|im_start|>, 846 "user", 198 "\n", 248044 <|endoftext|>, 9707 ".Q"]` :

| pos | jeton | ctx | ligne tête 0 | tête 7 | tête 8 | tête 15 |
|---|---|---|---|---|---|---|
| 0 | 248045 | [248045, EOS, EOS] | 13981229 | 146384625 | 173637879 | 312970430 |
| 1 | 846 | [846, 248045, EOS] | 4908448 | 159207155 | 170314019 | 308659387 |
| 2 | 198 | [198, 846, 248045] | 4582007 | 145212418 | 163775156 | 317942745 |
| 3 | 248044 | [248044, 198, 846] | 16849591 | 158125394 | 172066454 | 306781843 |
| 4 | 9707 | [9707, EOS, EOS] | 16410909 | 152932897 | 169641436 | 300984276 |

Ligne 13981229 décodée : premières valeurs `[0.012601, -0.006392, 0.002374, -0.011871]`, norme L2 de 0,119999.

#### Lecture de la table (fichier 2)

- Unique tenseur : `per_layer_token_embd.weight`, **IQ4_NL**, ne = [160, 320001536]. **[vérifié]** `data_start` vaut
  **192 octets** et le tenseur est à l'offset 0.
- 320 001 536 correspond au total des têtes (320 001 446) arrondi au multiple de 128
  (`make_ngram_vocab_size_divisible_by`). Les lignes de remplissage ne sont jamais indexées.
- IQ4_NL : blocs de 32 valeurs codés sur 18 o (un fp16 `d`, puis 16 o d'indices 4 bits). **Une ligne = 160 valeurs =
  5 blocs = 90 o.** La ligne `r` commence à l'octet `192 + 90·r` du fichier 2. Taille totale : 320001536 × 90 =
  28 800 138 240 o.
- Décodage d'un bloc : pour `j < 16`, `v[j] = d·K[qs[j] & 15]` et `v[j+16] = d·K[qs[j] >> 4]`, avec
  `K = kvalues_iq4nl = [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`. **[vérifié]** Un décodage manuel
  donne le même résultat que `gguf.quants.dequantize(..., IQ4_NL)`.
- Plongement du jeton : `e_t = concat(ligne(tête 0), …, ligne(tête 15)) ∈ ℝ^2560`, tête 0 en tête du vecteur.
- **Aucun facteur d'échelle** n'est à appliquer. Un tenseur `per_layer_token_embd.scale` n'existe que pour les tables
  FP8, ce qui n'est pas notre cas.
- Le fichier ne doit jamais être chargé en entier. On fait 16 lectures aléatoires de 90 o par jeton, par `pread` ou
  `np.memmap`. Ces indices ne dépendent que des ids : on peut lancer les lectures dès la tokenisation, et dès
  l'échantillonnage pendant la génération, en parallèle des couches 0 et 1.

#### Le module PLE (couche 1, avant le mix HC de l'attention)

| Tenseur | Type | ne | Forme mathématique |
|---|---|---|---|
| `blk.1.ple_key.weight` | Q2_0 | [2560, 10240] | `W_K` (10240, 2560) : une clé par flux |
| `blk.1.ple_value.weight` | BF16 | [2560, 2560] | `W_V` (2560, 2560) : une valeur **partagée** par les 4 flux |
| `blk.1.ple_norm_key.weight` | F32 | [10240] | `γ_K` (+1 déjà inclus) |
| `blk.1.ple_norm_query.weight` | F32 | [10240] | `γ_Q` (+1 déjà inclus ; différent de `γ_K` [vérifié]) |
| `blk.1.ple_norm_conv.weight` | F32 | [10240] | `γ_C` (+1 déjà inclus) |
| `blk.1.ple_conv1d.weight` | F16 | [4, 10240] | `w[ch, k]` à l'offset `ch·4 + k` (k = 0..3) |

Pour chaque position `t`, avec `R_t` le résidu (4, 2560) **qui entre dans la couche 1** (sortie de la couche 0) :

```
k   = W_K · e_t                         -> (4, 2560)
v   = W_V · e_t                         -> (2560,)
kn  = gnorm(k,   γ_K)
qn  = gnorm(R_t, γ_Q)
s_c = <kn_c, qn_c> / sqrt(2560)                        c = 0..3   (sqrt(D), D = 2560)
g_c = σ( sign(s_c) · sqrt(max(|s_c|, 1e-6)) )          « racine signée » avant la sigmoïde
G_t[c] = g_c · v                        -> (4, 2560)
N_t = gnorm(G_t, γ_C)                   -> (4, 2560), aplati en 10240 canaux
C_t[ch] = silu( Σ_{k=0..3} w[ch, k] · N_{t-(3-k)·3}[ch] )    taps aux positions t-9, t-6, t-3, t ; w[ch,3] pour t
R_t <- R_t + G_t + C_t                  (les 4 flux reçoivent chacun leur G et leur C)
```

- La conv lit **N** (normalisé), mais on **ajoute G** (non normalisé).
- **Historique de la conv** : les 9 dernières lignes de N (10240 canaux chacune) par séquence, soit (K−1)·dilatation =
  3·3. L'historique vaut **zéro** au début d'une séquence et **n'est pas remis à zéro par EOS** (seul le hachage l'est).
  En préremplissage par morceaux, on place l'historique devant le morceau pour obtenir le même résultat qu'en une passe.
- La sortie `R` sert ensuite au `hc_mix` d'attention de la couche 1.
- Formule HF, pour référence : `Conv1d(groups=10240, kernel=4, dilation=3)` sur une entrée complétée par 9 zéros à
  gauche. C'est bien `out[ch,t] = Σ_k w[ch,0,k]·x[ch, t + 3k − 9]`.

---

## 3. Hyper-connexions (« Gated Residual », HC = 4, rang 320)

### 3.1 Tenseurs

| Tenseur (par couche, `attn` et `ffn`) | Type | ne | Forme |
|---|---|---|---|
| `blk.L.hc_{attn,ffn}_norm.weight` | F32 | [10240] | `γ` (+1 déjà inclus) |
| `blk.L.hc_{attn,ffn}_down.weight` | BF16 | [10240, 320] | `W_down` (320, 10240) |
| `blk.L.hc_{attn,ffn}_up.weight` | BF16 | [320, 10240] | `W_up` (10240, 320) |
| `blk.L.hc_{attn,ffn}_inject.weight` | BF16 | [10240, 4] | `W_inj` (4, 10240) |
| `output_hc_{norm,down,up}.weight` | F32 / BF16 / BF16 | idem | mixeur final, **sans** `inject` |

Noms HF correspondants : `attn_hyper_connection.{hc_norm, input_mix_weight_down, input_mix_weight_up,
block_inject_weight}`, de même pour `mlp_hyper_connection.*` et `hyper_connection_mixer.*`.

### 3.2 `hc_mix` (lecture des flux)

Pour chaque jeton, avec `R` de forme (4, 2560) :

```
X   = gnorm(R, γ)                 # (4, 2560) ; x = X aplati (10240)
lo  = silu( (W_down · x) / HC )   # (320,)   ÷4 AVANT silu
gt  = σ( W_up · lo )              # (10240,) -> (4, 2560)
xin = (1/HC) · Σ_c gt_c ⊙ X_c     # (2560,)  MOYENNE sur les flux (et non une somme)
inj = 2 · σ( (W_inj · x) / HC )   # (4,)     ÷4 avant σ, ×2 après : poids centrés sur 1
```

`xin` est l'entrée du sous-bloc (attention ou MoE). `inj` ne sert qu'au « combine » qui suit ce sous-bloc.

### 3.3 `combine` (réécriture des flux)

```
R_c <- R_c + inj_c · y        c = 0..3,   y = sortie du sous-bloc (2560,)
```

Le `R` utilisé ici est le résidu **non normalisé**. Les flux ne sont pas mélangés entre eux (combine « identité ») :
chaque flux reçoit la même sortie, pondérée par son propre poids.

### 3.4 Passages 1→4 et 4→1

- Entrée : `R = [x0, x0, x0, x0]`, soit 4 copies du plongement (HF : `hidden_states.repeat(1, 1, hc_count)`).
- Sortie : `x = hc_mix(R, output_hc_norm, output_hc_down, output_hc_up)`, en ne gardant que `xin`. Ce mixeur tient lieu
  de norme finale, puis vient `logits = W_out · x`.
- `h_mtp = R` (10240 valeurs) est pris **avant** ce mixeur final.

Ordre de grandeur : un `hc_mix` coûte environ 2×10240×320 + 4×10240 ≈ 6,6 M multiplications-additions par jeton, ce qui
reste négligeable devant le MoE. Il y a 2 `hc_mix` par couche, plus un en sortie. (La variante llama.cpp qui fusionne
`down` et `inject` en un tenseur `hc_*_down_inject` [10240, 324] n'existe pas dans notre GGUF.)

---

## 4. Bloc MoE

### 4.1 Tenseurs (couche L)

| Tenseur | Type | ne | Forme / octets |
|---|---|---|---|
| `ffn_gate_inp.weight` | BF16 | [2560, 512] | `W_r` (512, 2560) |
| `ffn_gate_exps.weight` | Q2_0 | [2560, 640, 512] | `G_e` (640, 2560) ; ligne de 720 o (40 blocs) ; expert `e` à `e·460800` o |
| `ffn_up_exps.weight` | Q2_0 | [2560, 640, 512] | `U_e` (640, 2560) ; même rangement |
| `ffn_down_exps.weight` | Q2_0 | [640, 2560, 512] | `D_e` (2560, 640) ; ligne de 180 o (10 blocs) ; expert `e` à `e·460800` o |
| `ffn_gate_shexp.weight` | variable | [2560, 640] | `G_sh` (640, 2560) : Q2_0, Q3_K, Q4_K, Q5_K, Q6_K ou IQ4_XS selon la couche |
| `ffn_up_shexp.weight` | variable | [2560, 640] | `U_sh` (640, 2560) : mêmes types possibles |
| `ffn_down_shexp.weight` | Q8_0 | [640, 2560] | `D_sh` (2560, 640) |
| `ffn_gate_inp_shexp.weight` | BF16 | [2560] | `w_sh` (2560,) : un seul scalaire par jeton |

### 4.2 Calcul (par jeton, `x = xin` de ℝ^2560)

```
logits = W_r · x                         # (512,) en float32
p      = softmax(logits)                 # softmax sur les 512, AVANT le top-k
idx    = top10(p)                        # égalité : indice le plus bas d'abord (choix de Strata ; sans effet pratique)
w      = p[idx] / sum(p[idx])            # norm_topk_prob = True ; aucun facteur d'échelle, aucun biais
y_moe  = Σ_{k<10} w_k · D_e( silu(G_e·x) ⊙ (U_e·x) ),   e = idx[k]     # SwiGLU, F = 640
y_sh   = D_sh( silu(G_sh·x) ⊙ (U_sh·x) )                               # expert partagé, F = 640
y      = y_moe + σ(w_sh · x) · y_sh                                    # porte sigmoïde scalaire
```

- llama.cpp borne `sum(p[idx])` par 2^−14 (6,1e−5) avant la division, alors que HF divise directement. La borne n'agit
  jamais : la somme des 10 plus grandes probabilités sur 512 vaut au moins 10/512 ≈ 0,02.
- Ce bloc n'a pas de groupes d'experts, pas de biais de sélection, pas de `routed_scaling_factor` et pas de bornage du
  SwiGLU. Le GGUF n'a aucune KV `expert_weights_scale` ou `swiglu_clamp`.
- L'ordre de sommation des 10 experts n'importe pas mathématiquement, mais il fixe la reproductibilité bit à bit (Strata
  somme dans l'ordre k).

---

## 5. Normalisations, tête de sortie, MTP

### 5.1 Le « +1 » des normes

Côté HF, `Qwen4ExpTextRMSNorm` vaut `rms(x) · (1 + w)`, avec `w` initialisé à 0 (style Gemma, centré en zéro). Le
convertisseur llama.cpp **ajoute 1 au moment de la conversion**. Il le fait par la règle héritée de Qwen3-Next (tout nom
qui finit par `norm.weight`, sauf `linear_attn.norm.weight`) et par une règle explicite pour `ple.norm_*` et
`indexer.{q,k}_layernorm`.

| Poids | +1 déjà dans le fichier ? | Calcul dans le moteur |
|---|---|---|
| `hc_attn_norm`, `hc_ffn_norm`, `output_hc_norm` (GGUF principal) | **oui** [vérifié : moyennes de 0,9 à 3,7] | `rms(x)·γ` (par flux) |
| `ple_norm_key/query/conv` (GGUF principal) | **oui** [vérifié : moyenne 0,89] | `rms(x)·γ` (par flux) |
| `attn_q_norm`, `attn_k_norm`, `indexer.{q,k}_norm` (pour information) | oui [vérifié : environ 1,0 à 1,3] | autre agent |
| `ssm_norm` (GDN, pour information) | sans objet : poids directs, init à 1 (RMSNormGated) | autre agent |
| **`mtp-q2_0.gguf`, tous les tenseurs F32** | **non** [vérifié : valeurs brutes, p. ex. `pre_fc_norm_embedding` a une moyenne de −0,76] | `rms(x)·(1 + w)` |

Le ε vaut 1e-6 partout : normes HC, normes PLE, normes MTP.

### 5.2 Norme finale et tête

- La norme finale est le mixeur HC final (§ 3.4), avec `output_hc_norm` comme normalisation groupée. Il n'y a pas
  d'`output_norm` séparé.
- `output.weight` est en Q5_K, ne = [2560, 248320]. Une ligne de vocabulaire = 10 blocs × 176 o = 1760 o. La tête
  n'est **pas** partagée avec `token_embd`, et n'a ni biais ni plafonnement des logits (softcap).
- Paramètres d'échantillonnage par défaut (KV `general.sampling.*` et `generation_config.json`) : température 1,0,
  top_p 0,95, top_k 20.
- Arrêt de la génération : `<|im_end|>` (248046 = `tokenizer.ggml.eos_token_id`) et `<|endoftext|>` (248044).

### 5.3 Couche MTP (`mtp-q2_0.gguf`, en bref)

C'est une couche de brouillon pour le décodage spéculatif : elle ne change pas la sortie, puisque chaque jeton proposé
est vérifié par le modèle complet. Strata a produit ce fichier depuis les tenseurs `mtp.*` du checkpoint BF16, avec
l'architecture `qwen4exp-mtp`, des **noms HF** et des normes **brutes**. Il ne contient ni embedding ni tête : on
réutilise `token_embd` et `output.weight` du modèle principal.

La cellule `i` associe deux entrées : `h = R` du tronc à la position `i` (10240 valeurs, avant `output_hc`) et le jeton
`t_{i+1}`. Elle prédit `t_{i+2}`.

```
e   = rms(token_embd[t_{i+1}]) · (1 + w_pre_fc_norm_embedding)        # (2560,)
hn  = rms_10240(h) · (1 + w_pre_fc_norm_hidden)                       # vLLM : UNE RMS sur les 10240 (voir § 9)
R'_c = fc_hidden · hn_c + fc_embedding · e         c = 0..3           # fc_* BF16 (2560, 2560) ; même fc_hidden pour chaque flux
# une couche complète au format qwen4exp :
xin, inj = hc_mix(R', attn_hyper_connection.*)  ;  y = AttnQSA(xin)   ;  R' += inj ⊗ y
xin, inj = hc_mix(R', mlp_hyper_connection.*)   ;  y = MoE(xin)       ;  R' += inj ⊗ y
h_next  = R'                                       # « h » de l'étape de brouillon suivante
logits  = output.weight · hc_mix_head(R', hyper_connection_mixer.*)
```

- Tenseurs du MoE MTP : `mlp.gate.weight` [2560, 512] est le routeur. `mlp.experts.gate_up_proj` est en Q2_0,
  ne = [2560, 1280, 512] : les lignes 0..639 donnent `gate` et les lignes 640..1279 donnent `up`.
  `mlp.experts.down_proj` est en Q2_0, ne = [640, 2560, 512]. `mlp.shared_expert.{gate,up,down}_proj` sont en BF16, et
  `mlp.shared_expert_gate.weight` [2560, 1] est la porte sigmoïde. Le routage est identique au § 4.
- L'attention MTP est une couche QSA complète (`self_attn.q_proj` [2560, 12288] avec q et porte, `k_proj`, `v_proj`,
  `o_proj`, `q_norm`, `k_norm`, `indexer.index_qk_proj` [2560, 640] qui vaut q (512) + k (128)). Ses normes F32 sont
  brutes, donc il faut appliquer `1 + w`. Le détail relève de l'autre agent.
- La couche MTP n'utilise **pas** le PLE et a son propre cache KV. Selon Strata (convention vLLM), elle tourne à la
  position RoPE `i`.
- Pour l'équivalent llama.cpp : `eh_proj = concat([fc_embedding, fc_hidden], axe entrée)` appliqué à `[enorm(e) ; hnorm(h)_c]`.

---

## 6. Gabarit de discussion (`tokenizer.chat_template`)

### 6.1 Jetons spéciaux [vérifié]

| id | jeton | | id | jeton |
|---|---|---|---|---|
| 248044 | `<|endoftext|>` (EOS du PLE, BOS et pad) | | 248068 | `<think>` |
| 248045 | `<|im_start|>` | | 248069 | `</think>` |
| 248046 | `<|im_end|>` (EOS du tokenizer) | | 248058 / 248059 | `<tool_call>` / `</tool_call>` |
| 248053 / 248054 | `<|vision_start|>` / `<|vision_end|>` | | 248066 / 248067 | `<tool_response>` / `</tool_response>` |
| 248056 | `<|image_pad|>` | | 198 / 271 | `\n` (`Ċ`) / `\n\n` (`ĊĊ`) |

Tokenizer : `gpt2` (BPE), pré-tokeniseur `qwen35`, **pas de BOS**.

### 6.2 Conversation simple **avec réflexion** (par défaut)

Le paramètre `enable_thinking` est absent ou vrai, et `reasoning_effort` vaut par défaut **`xhigh`**. **Le gabarit
injecte alors un message système même sans prompt système :**

```
<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
Bonjour<|im_end|>
<|im_start|>assistant
<think>
```

Le prompt se termine par `<think>\n`. Le modèle produit sa réflexion, puis `</think>`, puis `\n\n`, puis la réponse et
enfin `<|im_end|>`.

- Avec un prompt système `S` : `<|im_start|>system\n` + consigne + `\n\n` + S + `<|im_end|>\n`.
- `reasoning_effort="medium"` ne produit aucune consigne, donc aucun message système si `S` est absent.
  `reasoning_effort="low"` produit : « Reasoning effort is set to low. Keep your thinking brief and focused, moving
  directly to the conclusion without unnecessary elaboration. ». Le gabarit Unsloth du GGUF traduit `"high"` en
  `"xhigh"`.

### 6.3 Conversation simple **sans réflexion** (`enable_thinking=false`)

```
<|im_start|>user
Bonjour<|im_end|>
<|im_start|>assistant
<think>

</think>

```

Il n'y a aucune consigne de réflexion. Avec `S`, la conversation commence par `<|im_start|>system\nS<|im_end|>\n`. Le
prompt se termine par `<think>\n\n</think>\n\n`.

### 6.4 Tours précédents

- Message utilisateur : `<|im_start|>user\n{contenu sans espaces de bord}<|im_end|>\n`.
- Message assistant passé : `preserve_thinking` vaut vrai par défaut, ce qui donne
  `<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{contenu}<|im_end|>\n`. Sans `reasoning_content`, le bloc
  devient `<think>\n\n</think>\n\n`. Avec `preserve_thinking=false`, seuls les tours postérieurs à la dernière question
  gardent `<think>`.
- Le gabarit du GGUF porte l'étiquette « Unsloth fixes » : rôle developer, messages système fusionnés, appels d'outils.
  **[vérifié]** Pour une conversation simple, il produit la même chose que le `chat_template.jinja` officiel de
  Qwen/Qwen3.8-Flash-Next. L'officiel ajoute seulement des marqueurs `{% generation %}` et lève une erreur s'il n'y a
  aucune question utilisateur.

---

## 7. Formats de quantification utiles à ces blocs

| Type | Bloc | Octets | Décodage |
|---|---|---|---|
| **Q2_0** (id 42) | 64 valeurs | 18 (fp16 `d` + 16 o) | `q = (qs[j//4] >> 2·(j%4)) & 3` ; `v = (q − 1)·d`, soit {−d, 0, d, 2d} (ggml `dequantize_row_q2_0`) |
| **IQ4_NL** (id 20) | 32 | 18 (fp16 `d` + 16 o) | voir § 2.2 (table `kvalues_iq4nl`) |
| Q8_0 | 32 | 34 | `v = d·int8` |
| Q3_K / Q4_K / Q5_K / Q6_K / IQ4_XS | 256 | 110 / 144 / 176 / 210 / 136 | références numpy dans gguf-py `quants.py` |
| BF16 / F16 / F32 | — | 2 / 2 / 4 | — |

Q2_0 est utilisé par les experts, par `ple_key`, et par certains `ffn_*_shexp`. Le gguf-py vendu par Strata
(`third_party/strata-gguf-py/gguf/quants.py`) décode en numpy tous ces types **sauf Q2_0**, qu'il faut écrire à la main
(10 lignes). Dans le fichier 1, `data_start` vaut **11 024 672** [vérifié] : les offsets `off=` de la carte sont
relatifs à cette valeur. L'alignement par défaut est de 32, car il n'y a pas de KV `general.alignment`.

---

## 8. Pièges (liste de contrôle)

1. **Aucune norme pré-bloc séparée.** Il ne faut pas chercher `attn_norm`, `ffn_norm` ni `output_norm` : c'est le
   `hc_*_norm` qui joue ce rôle.
2. **Norme groupée par flux** (2560) pour HC, PLE et le mixeur final. Ne pas normaliser sur 10240 (seule exception
   possible : `pre_fc_norm_hidden` du MTP, voir § 9).
3. **Le « +1 » est déjà dans le GGUF principal** : on calcule `rms·γ`. **Il est absent du GGUF MTP de Strata** : on
   calcule `rms·(1+w)`.
4. **Facteur 1/HC** : `silu((W_down x)/4)` et `σ((W_inj x)/4)`. La division a lieu avant l'activation, pas après.
5. `xin` est une **moyenne** des 4 flux pondérés par `σ(W_up lo)`. `inj = 2σ(·)` est centré sur 1, et le combine
   utilise le résidu **non normalisé**.
6. **Le PLE agit avant le `hc_mix` d'attention de la couche 1** et s'ajoute aux 4 flux (`G + C`, et non `N`).
7. **Conv PLE** : dilatation **3** (= `ngram_size`, et non 1), noyau 4, taps t, t−3, t−6, t−9. Le poids `w[ch,3]` porte
   sur la position courante. L'historique est de **9** lignes de N, initialisé à zéro, en F16, rangé `[4, 10240]` en
   GGUF.
8. **Porte PLE** : `σ(sign(s)·sqrt(max(|s|, 1e-6)))`, avec `s = <kn,qn>/sqrt(2560)`. La clé est propre à chaque flux,
   la valeur est partagée.
9. **EOS du PLE = 248044 (`<|endoftext|>`)**, et non 248046 (`<|im_end|>`). `<|im_end|>` ne réinitialise **pas** les
   n-grammes. Le jeton EOS courant ne coupe pas son propre contexte.
10. **Hachage en entiers exacts sur CPU** (int64 ou uint64, ou `int` Python). Un calcul en float32 ou float64 donne
    des indices faux. `m[0]` multiplie le jeton courant. Les têtes 0..7 sont des bigrammes, les têtes 8..15 des
    trigrammes, et elles se concatènent dans cet ordre.
11. **Table PLE** : IQ4_NL, 90 o par ligne, base à 192 o du fichier 2. Elle ne doit jamais être chargée entière
    (28,8 Go).
12. **Routeur** : softmax sur les 512 **puis** top-10, puis renormalisation à une somme de 1. Ce n'est pas une
    sigmoïde, et ce n'est pas un top-k suivi d'un softmax.
13. **Expert partagé** : multiplier par `σ(w_sh·x)`, un scalaire par jeton, avant de l'ajouter.
14. **`output.weight` n'est pas lié à `token_embd`.** Il faut le lire, en Q5_K.
15. Les types des `ffn_{gate,up}_shexp` **changent d'une couche à l'autre** : le chargeur doit gérer Q2_0, Q3_K à Q6_K,
    IQ4_XS et Q8_0.
16. **Gabarit** : en mode réflexion par défaut, un message système « Reasoning effort is set to xhigh… » est inséré.
    S'en passer change les sorties.
17. **Positions d'image** : le PLE hache 248056 (`<|image_pad|>`) à ces positions.

---

## 9. Incertitudes

- **Normalisation de `pre_fc_norm_hidden` dans le MTP.** vLLM (`fused_pre_fc_norms_split`,
  `GemmaRMSNorm(hidden·hc)`) calcule **une seule RMS sur 10240**. C'est aussi le défaut de Strata, qui annonce un taux
  d'acceptation des brouillons de 0,89 / 0,86 / 0,85 aux étapes 1 à 3. llama.cpp normalise **par flux** (`nextn.hnorm`
  chargé en [n_embd, hc]), et Strata propose cette variante par `--mtp-hnorm stream`. **Recommandation : suivre vLLM
  (10240).** L'enjeu est limité, puisque seul le taux d'acceptation des brouillons en dépend, pas la sortie.
- **Position RoPE du MTP** (`i` plutôt que `i+1`) : l'information vient de la documentation de Strata et n'a pas été
  vérifiée dans le code vLLM ou llama.cpp.
- **Égalités dans le top-10** : le départage par indice le plus bas suit Strata. `torch.topk` ne garantit rien.
  L'impact est nul en pratique.
- Le modèle est « abliterated » (poids modifiés par ISTA DASLab, GSQ-RCO). L'architecture est inchangée, mais les
  sorties ne seront pas identiques à celles du checkpoint officiel.
- La précision numérique de référence n'est pas établie. HF calcule en bf16, avec les normes en fp32. Strata garde les
  activations en fp32. Il est conseillé de travailler en fp32 pour les normes, les sigmoïdes, le softmax et les sommes
  de flux.

---

## 10. Sources

Ce qui a été lu, résumé ici sans recopie :

- **llama.cpp**, `src/models/qwen4exp.cpp`, sur master
  [`09c1410642fa0395ca234571980093bc5c7f2ef5`](https://github.com/ggml-org/llama.cpp/blob/09c1410642fa0395ca234571980093bc5c7f2ef5/src/models/qwen4exp.cpp)
  (2026-11-26 ; dernière modification du fichier en `d35dc4d9e6`, 2026-11-23). Fonctions lues : `build_hc_mix`,
  `build_hc_combine`, le graphe principal, `graph_mtp`, `build_layer_ffn`, `llm_graph_input_qwen4exp_ple::set_input`
  (hachage), `build_inp_ple`, `build_ple`. On a comparé avec le commit épinglé par Strata,
  [`3cf03257f219afbe7334045ff7c6a06ac68c627d`](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/src/models/qwen4exp.cpp)
  (2026-09-20) : la sémantique est identique, seul l'endroit où le 1/HC de l'injection est appliqué a changé.
- llama.cpp, `src/llama-graph.cpp` (`build_moe_ffn`), `ggml/src/ggml-quants.c` (`dequantize_row_q2_0`,
  `dequantize_row_iq4_nl`) et `ggml/src/ggml-common.h`, sur master `09c14106…`.
- Convertisseur llama.cpp : `conversion/qwen4exp.py` (master ; et version épinglée, vendue par Strata dans
  `~/.local/share/strata/terminal/0.1.69/third_party/strata-gguf-py/converter/conversion/qwen4exp.py`),
  `conversion/qwen.py` (règle `norm.weight + 1`, remappage MTP), `gguf/constants.py` et `gguf/tensor_mapping.py`
  (noms HF ↔ GGUF).
- **Transformers**, `src/transformers/models/qwen4_exp/{modular,modeling,configuration}_qwen4_exp.py` au commit
  [`d3c4bfdc3a9f93fb869419f396833d165497e8ec`](https://github.com/huggingface/transformers/tree/d3c4bfdc3a9f93fb869419f396833d165497e8ec/src/transformers/models/qwen4_exp)
  (2026-11-26). Classes lues : `Qwen4ExpTextRMSNorm`, `Qwen4ExpTextGatedResidual`, `Qwen4ExpTextNGramEmbedding`,
  `Qwen4ExpTextPLELayer`, `Qwen4ExpTextDecoderLayer`, `Qwen4ExpTextModel.forward`, `Qwen4ExpTextTopKRouter`,
  `Qwen4ExpTextSparseMoeBlock`.
- **vLLM**, `vllm/models/qwen4_exp/nvidia/{mtp.py, hyperconnection.py, ple_layer.py, ngram_embedding.py}` et
  `vllm/kernels/triton/fused_pre_fc_norms.py` au commit
  [`e4ac319d203f3dad675d71b0b36e35e293ec291f`](https://github.com/vllm-project/vllm/tree/e4ac319d203f3dad675d71b0b36e35e293ec291f/vllm/models/qwen4_exp/nvidia).
- **Hugging Face Hub**, `Qwen/Qwen3.8-Flash-Next` : `config.json` (eos 248044, `tie_word_embeddings` à false,
  `ple_layer_ids` [2], `rms_norm_eps` 1e-6, `output_gate_type` sigmoid, `mtp_num_hidden_layers` 1),
  `generation_config.json` et `chat_template.jinja` (branche main, lus le 2026-11-26).
- **Strata**, dépôt [`Niko1221/Strata`](https://github.com/Niko1221/Strata/tree/c234774038d1c9249cb33637d27b895d47b39786)
  au commit `c234774038d1c9249cb33637d27b895d47b39786` : `engine/include/strata/core/mtp.hpp`,
  `engine/src/core/mtp.cpp` (MTP, option `--mtp-hnorm`), `docs/DETAILS.md`, `docs/MAC.md`, `docs/HOW_IT_WORKS.md`.
  S'y ajoute l'installation locale Strata Terminal 0.1.69 (commit `b28ca95e3e6847f2d5e317994f253b66716deeaa`) :
  `tools/mtp_rt.py` (+1 sur les normes MTP, rangement gate/up), et les noyaux Metal du moteur 0.1.69
  (`metal/engine-msl/ple.metal`, `metal/kernels/{hcf,glue,moe}.metal`, `metal/ggml-common.h`). Ces noyaux sont une
  réécriture indépendante qui confirme le PLE, les HC et le routage.
- Billet HF [« moe-expert-streaming »](https://huggingface.co/blog/moe-expert-streaming) (source
  `huggingface/blog/moe-expert-streaming.md`, blob `3190a13d`) : il ne donne que du contexte (tailles, streaming).
- **Vérifications locales**, par lecture de l'en-tête et de quelques octets via `seek` dans les GGUF. Elles portent sur
  les valeurs des normes (+1 présent ou non), les ids des jetons spéciaux, la non-liaison embedding/tête (cosinus de
  lignes déquantifiées), le recalcul des constantes de hachage, le décodage IQ4_NL d'une ligne et les vecteurs de test
  du § 2.2. Les scripts sont dans le bloc-notes de la session (non conservés).
