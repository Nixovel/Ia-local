# MLX et SSD : ce que permet MLX 0.32, ce que donne le SSD, et l'architecture du moteur

*Date : 26/11/2026.*

*Machine : MacBook Pro M5 (10 cœurs CPU, dont 4 « Super » et 6 efficaces), 32 Go de RAM, SSD interne Apple AP1024Z de 1 To, macOS 27.2.1. Logiciels : MLX 0.32.4 et Python 3.15.2 (`/opt/homebrew/bin/python3`). Pour les essais, un venv avec numpy 2.5.5.*

*Aucun modèle n'a été lancé. Le GGUF n'a jamais été chargé entier : environ 5 Go lus au total, en blocs.*

---

## 0. L'essentiel en 10 lignes

| Mesure | Valeur |
|---|---|
| **SSD, lectures aléatoires d'experts** | 6,6 à 6,8 Go/s dès 4 fils, soit ≈ 4 900 experts de 1,38 Mo par seconde. Avec 1 fil : 3,8 Go/s. En séquentiel : 7,0 Go/s. |
| **Lot de k experts lus en même temps** (une couche, 16 fils) | k=1 : 0,36 ms · k=2 : 0,57 ms · k=5 : 1,23 ms · k=10 : 2,3 ms · k=20 : 4,4 ms. |
| **F_NOCACHE** | Même débit, mais rien ne reste dans le cache de macOS, **à condition que l'offset dans le fichier soit aligné sur 16 Ko**. Sinon 25 % des pages y restent. Sans F_NOCACHE : 100 %. |
| **Bande passante GPU** (MLX) | ≈ 120 Go/s mesurés pour une somme ou une copie. Le M5 annonce 153 Go/s. |
| **Calcul GPU** | 14,2 TFLOPS en fp16 et 8,5 TFLOPS en `quantized_matmul` 2 bits, d'où le plancher estimé du prompt (§4). |
| **Synchronisation GPU → CPU** | ≈ 0,2 ms par `mx.eval`. Si le CPU doit connaître les experts choisis à chaque couche, cela coûte ≈ 9 ms par jeton. |
| **Noyau MoE Q2_0 maison** (`mx.fast.metal_kernel`, lit les octets GGUF tels quels) | 7,8 ms pour les 480 experts d'un jeton (85 Go/s). `mx.gather_qmm` fait 10,4 ms sur les mêmes poids reconditionnés. |
| **Chargement sans copie** | `np.array(tableau_mlx, copy=False)` donne une vue CPU modifiable sur la mémoire MLX. `os.preadv` y écrit directement depuis le SSD et le GPU voit les octets (vérifié). `mx.array(...)` copie à ≈ 52 Go/s, soit 20 ms par Gio. `mx.asarray(np, copy=False)` ne copie pas. |

**Plafond estimé en génération** (sans MTP) :

| Taux de réussite du cache | 50 % | 70 % | 80 % | 90 % | 95 % |
|---|---|---|---|---|---|
| Moteur séquentiel simple | ≈ 9 jetons/s | 12 | 13 | 16 | 18 |
| Recouvrement parfait des lectures | ≈ 20 jetons/s | 21 | 21 | 21 | 21 |

Le taux de 95 % est réaliste avec ~16 Go d'experts en RAM : strata-mlx mesure 21 défauts par jeton à 16,6 Go sur ce modèle.

**Recommandation.**
- Les experts restent dans le GGUF, sans conversion obligatoire.
- Un seul grand tableau MLX `uint8` sert de cache (≈ 16 Go, ≈ 11 000 emplacements) avec un LRU global.
- On lit par `os.preadv` + F_NOCACHE, sur des plages alignées 16 Ko, directement dans ce tableau, avec 8 à 16 fils.
- Nous écrivons nous-mêmes le noyau MoE Q2_0 et les GEMV des types denses (K-quants, IQ4). Le Gated DeltaNet est déjà fourni par MLX (`mx.fast.gated_delta_update`).

---

## 1. Le fichier et le format Q2_0 (faits vérifiés)

### Disposition dans le GGUF

- **Début de la zone de données du fichier 1 : 11 024 672 octets.** Ce chiffre se déduit de la carte (`off=`) comparée aux offsets absolus de `native_experts.txt` du pack Strata local.
- **Experts.** Pour chaque couche, trois tenseurs `ffn_{gate,up,down}_exps` de forme `[.., .., 512]`. L'expert est la dimension la plus lente, donc **chaque matrice d'un expert est contiguë : 460 800 octets**.
  - Un expert = gate + up + down = **1 382 400 octets**.
  - Ses trois morceaux sont dans trois tenseurs différents, séparés d'environ 236 Mo.
  - 48 × 512 × 1 382 400 = **33,97 Go**.
  - Tous les experts sont dans le fichier 1. Le fichier 2 ne contient que `per_layer_token_embd`, la table PLE de 28,8 Go.
  - Les offsets d'experts ne sont **pas alignés** sur la page de 16 Ko (seulement sur 32 octets) ; c'est important pour F_NOCACHE (§3.1).
- **Partie dense** du fichier 1 : 4,04 Go.
  - Lue à chaque jeton : **3,76 Go**, c'est-à-dire tout sauf `token_embd`, dont on ne lit qu'une ligne.
  - Les principaux postes : `hc_*` (hyper-connexions BF16) 1,27 Go · `ssm_*` 0,63 Go · `attn_qkv` 0,45 Go · `attn_gate` 0,25 Go · `attn_output` 0,20 Go · tête `output.weight` 0,44 Go · routeurs 0,13 Go.
- **Paramètres matriciels actifs par jeton** : 3,68 G denses + 2,36 G d'experts. La tête de 0,64 G n'est utile qu'au dernier jeton du prompt.

### Format Q2_0

Source : l'en-tête `strata-quant-common.h` et les noyaux de Strata installés localement. Le format est vérifié numériquement plus bas.

- Blocs de **64 valeurs = 18 octets** : un `half d`, puis 16 octets de codes 2 bits, soit **2,25 bits/poids**.
- La valeur `v` du bloc est dans l'octet `2 + v/4`, aux bits `2·(v%4)`.
- **Poids = (code − 1) · d**, donc les valeurs possibles sont {−d, 0, d, 2d}.
- Une ligne gate/up (2 560 entrées) fait 40 blocs = 720 octets, pour 640 lignes.
- Une ligne down (640 entrées) fait 10 blocs = 180 octets, pour 2 560 lignes.

### Pack de Strata local

`~/.local/share/strata/Strata-data/packs/q2_0/` contient :
- `dense.bin` (1,49 Go), une partie des poids denses ;
- `native_experts.txt`, qui donne, pour chaque couche, l'offset absolu de gate, up et down dans le GGUF.

**Strata lit donc les experts directement dans le GGUF, sans les recopier.**

---

## 2. Ce que MLX 0.32.4 permet

### 2.1 `mx.fast.metal_kernel` : API exacte

```python
kernel = mx.fast.metal_kernel(
    name: str,                      # nom (le nom compilé inclut aussi les types/templates)
    input_names: list[str],         # noms des paramètres d'entrée dans la signature générée
    output_names: list[str],        # noms des sorties
    source: str,                    # CORPS de la fonction Metal (la signature est générée)
    header: str = "",               # code placé avant le noyau : fonctions utilitaires, #include
    ensure_row_contiguous: bool = True,   # copie les entrées non contiguës ; False -> utiliser *_strides
    atomic_outputs: bool = False,   # sorties en `device atomic<T>*`
    compile_options: dict | None = None,  # {"math_mode": "safe" (défaut) | "relaxed" | "fast"}
)
outs = kernel(                      # arguments nommés uniquement ; renvoie une liste de mx.array
    inputs=[a, b, ...],             # mx.array (un tableau 0-d devient `const constant T&`)
    output_shapes=[(...), ...],
    output_dtypes=[mx.float32, ...],
    grid=(gx, gy, gz),              # NOMBRE TOTAL DE FILS (dispatchThreads), pas de threadgroups
    threadgroup=(tx, ty, tz),       # taille d'un threadgroup (≤ 1024 fils au total)
    template=[("T", mx.float16), ("K", 2560), ("FLAG", True)],  # dtypes, int, bool -> constantes de compilation
    init_value=None,                # ex. 0 : initialise les sorties (sinon non initialisées)
    verbose=False,                  # True : affiche le source Metal généré
    stream=None,
)
```

**Ce qui est généré automatiquement.**
- Chaque entrée devient `const device T* nom`. Une petite entrée (moins de 8 éléments) devient `const constant T* nom`, et un tableau 0-d `const constant T& nom`. Vérifié avec `verbose=True`.
- Chaque sortie devient `device T*`, ou `device atomic<T>*` avec `atomic_outputs=True`.
- `nom_shape`, `nom_strides` et `nom_ndim` sont ajoutés **seulement si le source les mentionne**.
- Les attributs Metal (`thread_position_in_grid`, `thread_position_in_threadgroup`, `threads_per_threadgroup`, `thread_index_in_simdgroup`, `simdgroup_index_in_threadgroup`, `threadgroup_position_in_grid`…) sont ajoutés dès qu'ils apparaissent dans le source.
- On peut déclarer de la mémoire `threadgroup` dans le corps, par exemple `threadgroup atomic_uint h[256];`. Vérifié.

**Limites.**
- **Les sorties sont toujours de nouveaux tampons contigus.** Un noyau ne peut pas écrire « en place » dans un tableau existant, comme notre cache d'experts. On le remplit donc côté CPU (§2.3).
- Créer le noyau compile une bibliothèque Metal : il faut le créer **une seule fois**, au chargement du module.
- Chaque nouvelle combinaison `template`/dtypes recompile le noyau (puis il est mis en cache).
- Une dimension de `threadgroup` ne doit pas dépasser la dimension de `grid` correspondante.
- Pas de gradient sans `mx.custom_function`, ce qui ne nous concerne pas.
- `mx.fast.cuda_kernel` existe aussi, mais il est hors sujet sur Mac.

**Atomiques.** Avec `atomic_outputs=True, init_value=0`, on utilise `atomic_fetch_add_explicit(&out[i], v, memory_order_relaxed)`. Il vaut mieux réduire d'abord en `threadgroup` ou avec `simd_sum`.

#### Essai 1 : addition et décodage d'octets (tourne ici)

```python
import mlx.core as mx
add_kernel = mx.fast.metal_kernel(
    name="addition", input_names=["a", "b"], output_names=["c"],
    source="""
        uint i = thread_position_in_grid.x;
        c[i] = a[i] + b[i];
    """)
def add(a, b):
    return add_kernel(inputs=[a, b], grid=(a.size, 1, 1), threadgroup=(256, 1, 1),
                      output_shapes=[a.shape], output_dtypes=[a.dtype])[0]

dec_kernel = mx.fast.metal_kernel(       # uint8 -> 4 valeurs 2 bits, poids = (code-1)*d
    name="decode_2bits", input_names=["q", "d"], output_names=["w"],
    source="""
        uint i = thread_position_in_grid.x;
        uchar byte = q[i >> 2];
        uint code = (byte >> (2 * (i & 3))) & 3;
        w[i] = (float(code) - 1.0f) * float(d[i >> 6]);
    """)
```

| Essai (16 M float32) | Temps | Débit effectif |
|---|---|---|
| Addition, noyau maison | 1,77 ms | 114 Go/s (2 lectures + 1 écriture) |
| `a + b` de MLX | 1,76 ms | 114 Go/s |
| Décodage 2 bits | identique à la référence MLX | — |

#### Essai 8 : histogramme atomique (tourne ici, résultat exact)

```python
hist_kernel = mx.fast.metal_kernel(
    name="histogramme_octets", input_names=["data"], output_names=["hist"], atomic_outputs=True,
    source="""
        threadgroup atomic_uint local_h[256];
        uint tid = thread_position_in_threadgroup.x;
        for (uint i = tid; i < 256; i += threads_per_threadgroup.x)
            atomic_store_explicit(&local_h[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint i = thread_position_in_grid.x;
        if (i < data_shape[0]) atomic_fetch_add_explicit(&local_h[data[i]], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < 256; j += threads_per_threadgroup.x) {
            uint c = atomic_load_explicit(&local_h[j], memory_order_relaxed);
            if (c) atomic_fetch_add_explicit(&hist[j], c, memory_order_relaxed);
        }
    """)
h = hist_kernel(inputs=[data], grid=(n, 1, 1), threadgroup=(1024, 1, 1),
                output_shapes=[(256,)], output_dtypes=[mx.uint32], init_value=0)[0]
```

Résultat : 64 Mo d'octets en 1,58 ms, identique à `np.bincount`.

#### Essai 3 : le vrai, un MoE Q2_0 qui lit les octets GGUF bruts

Le cache d'experts est un tableau `slab` de forme `[S, 1 382 400]` en `uint8`. Chaque emplacement contient gate | up | down d'un expert, copiés octet pour octet depuis le GGUF.

Le noyau reçoit :
- les indices d'emplacement des k experts actifs ;
- le vecteur d'entrée.

Organisation :
- un simdgroup (32 fils) par ligne de sortie ;
- chaque fil traite des quarts de bloc : 16 valeurs, soit 4 octets de codes ;
- la réduction se fait par `simd_sum`.

```python
# q2moe.py — testé, MLX 0.32.4
import mlx.core as mx
H, F, MAT = 2560, 640, 460_800        # dimension cachée, dimension d'un expert, octets d'une matrice

_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint row  = thread_position_in_grid.y;
    const uint e    = thread_position_in_grid.z;          // 0 .. NMAT*NK-1
    if (row >= ROWS) return;
    const uint mat  = e / NK;                              // 0 = gate, 1 = up (ou 0 = down)
    const uint ke   = e % NK;                              // rang de l'expert parmi les k actifs
    const size_t slot = size_t(idx[ke]);
    device const uchar* W = slab + slot * SLOT_BYTES + MAT_OFF0 + mat * MAT_BYTES + size_t(row) * RB;
    device const T* xx = x + (X_PER_EXPERT ? ke * K : 0);
    float acc = 0.0f;
    for (uint u = lane; u < K / 16; u += 32) {            // u = quart de bloc (16 valeurs = 4 octets)
        device const uchar* b = W + (u >> 2) * 18;
        const float d = float(*(device const half*)b);
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));   // aligné sur 2 octets seulement
        const uint codes = uint(p[0]) | (uint(p[1]) << 16);
        device const T* xv = xx + u * 16;
        float s1 = 0.0f, s0 = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            const float v = float(xv[j]);
            s1 += float((codes >> (2 * j)) & 3u) * v;
            s0 += v;
        }
        acc += d * (s1 - s0);                              // somme (code-1)*d*x
    }
    acc = simd_sum(acc);
    if (lane == 0) y[e * ROWS + row] = acc;
"""
q2_gemv = mx.fast.metal_kernel(name="q2_0_moe_gemv", input_names=["x", "slab", "idx"],
                               output_names=["y"], source=_SRC)

def _call(x, slab, idx, K, ROWS, nmat, mat_off0, x_per_expert):
    k = idx.size
    return q2_gemv(inputs=[x, slab, idx],
        template=[("T", x.dtype), ("K", K), ("ROWS", ROWS), ("RB", K // 64 * 18), ("NK", k),
                  ("SLOT_BYTES", slab.shape[-1]), ("MAT_OFF0", mat_off0), ("MAT_BYTES", MAT),
                  ("X_PER_EXPERT", x_per_expert)],
        grid=(32, ROWS, nmat * k), threadgroup=(32, 8, 1),
        output_shapes=[(nmat * k, ROWS)], output_dtypes=[mx.float32])[0]

def moe_q2(x, slab, idx, wts):
    """x [H] float16 ; slab [S, 3*MAT] uint8 ; idx [k] int32 (emplacements) ; wts [k] float32"""
    k = idx.size
    gu = _call(x, slab, idx, K=H, ROWS=F, nmat=2, mat_off0=0, x_per_expert=False)    # gate et up : [2k, F]
    g, u = gu[:k], gu[k:]
    h = (mx.sigmoid(g) * g * u).astype(x.dtype)                                       # SwiGLU
    dn = _call(h.reshape(-1), slab, idx, K=F, ROWS=H, nmat=1, mat_off0=2 * MAT, x_per_expert=True)
    return (wts[:, None] * dn).sum(0).astype(x.dtype)
```

**Résultats** (script `k3_moe_bench.py`).

Exactitude, sur 10 vrais experts de la couche 0 lus dans le GGUF :
- erreur relative max **3,1·10⁻⁴** contre une référence numpy en float32 ;
- l'écart vient de l'arrondi fp16 de l'activation intermédiaire.

Vitesse : un « jeton » = 48 couches × 10 experts distincts, soit 480 experts et 663 Mo de poids. C'est la vraie charge d'un jeton.

| Variante | ms / jeton | Débit de poids |
|---|---|---|
| Noyau Q2_0 maison, 1 graphe pour les 48 couches | **7,81** | 85 Go/s |
| idem, chaque couche passée à `mx.compile` | **7,41** | 90 Go/s |
| `mx.gather_qmm` 2 bits (poids reconditionnés, §2.2), 1 graphe | 10,40 | 64 Go/s |
| Noyau maison + `mx.eval` à chaque couche (cas SSD) | 16,96 | — |
| `gather_qmm` + `mx.eval` à chaque couche | 19,03 | — |

Le plancher de bande passante serait 663 Mo ÷ 120 Go/s = 5,5 ms. Le prototype en est à 1,4×.

Pistes pour s'en rapprocher :
- plusieurs lignes par simdgroup ;
- `x` en mémoire `threadgroup` ;
- SwiGLU et somme pondérée fusionnés dans le noyau down ;
- traiter 2 à 8 jetons à la fois, pour le MTP.

### 2.2 `gather_mm`, `gather_qmm`, `quantize` : peut-on décoder le Q2_0 avec MLX ?

**API (0.32.4) :**

```python
mx.gather_qmm(x, w, scales, biases=None, lhs_indices=None, rhs_indices=None, transpose=True,
              group_size=None, bits=None, mode="affine", global_scale=None, *, sorted_indices=False)
mx.gather_mm(a, b, lhs_indices=None, rhs_indices=None, *, sorted_indices=False)
mx.quantize(w, group_size=None, bits=None, mode="affine", *, global_scale=None)  # -> (wq, scales[, biases])
mx.quantized_matmul(x, w, scales, biases, transpose=True, group_size, bits, mode)
```

Modes de quantification (\* = défaut) :

| Mode | Taille de groupe | Bits | Échelle | Biais |
|---|---|---|---|---|
| affine | 32, 64\*, 128 | 1, 2, 3, 4\*, 5, 6, 8 | même type que l'entrée | oui |
| mxfp4 | 32 | 4 | e8m0 | non |
| mxfp8 | 32 | 8 | e8m0 | non |
| nvfp4 | 16 | 4 | e4m3 | non |

**Q2_0 est exactement du « affine 2 bits, groupe 64 » de MLX.**
- MLX déquantifie `w = scale·q + bias`. Q2_0 fait `w = d·code − d`, donc `scale = d` et `bias = −d`.
- MLX range l'élément i d'un `uint32` aux bits 2i, en commençant par les bits faibles. C'est le même ordre que les octets de codes de Q2_0 lus en little-endian.
- Il suffit de **désentrelacer** les blocs : séparer les 2 octets `d` des 16 octets de codes.
- Vérifié : `gather_qmm` donne la même sortie que la référence, avec une erreur de 5,7·10⁻⁴.

```python
def q2_to_affine(raw, rows, K):   # raw : octets Q2_0 d'une matrice [rows, K]
    b = np.frombuffer(raw, np.uint8).reshape(rows, K // 64, 18)
    d = b[..., :2].copy().view(np.float16).reshape(rows, K // 64)
    w = np.ascontiguousarray(b[..., 2:]).view(np.uint32).reshape(rows, K // 16)
    return w, d, -d               # (w, scales, biases)
# appel MoE façon mlx-lm : x [1,1,1,H], w empilé [S, rows, K/16], rhs_indices = emplacements [1, k]
g = mx.gather_qmm(x.reshape(1, 1, 1, H), Wg, Sg, Bg, rhs_indices=slots.reshape(1, -1),
                  transpose=True, group_size=64, bits=2, mode="affine")
```

**Verdict.**
- **Utilisable, mais pas idéal pour le décodage.**
  - Il faut une copie de désentrelacement par expert.
  - Les biais ajoutent 11 % de mémoire (51 200 octets par matrice).
  - `w` doit être un tableau `uint32` contigu, donc on ne peut pas pointer directement sur les octets GGUF.
  - C'est 33 % plus lent que notre noyau à 1 jeton (10,4 ms contre 7,8 ms).
  - strata-mlx trouve la même chose (`gather_qmm` plus lent, surtout à 4 et 8 jetons).
- **Intéressant pour le prompt**, où l'on lit des couches entières :
  - `quantized_matmul` 2 bits atteint **8,5 TFLOPS** (2 048 × 2 560 @ 2 560 × 640) ;
  - `gather_qmm(..., sorted_indices=True)` gère les jetons triés par expert, et mlx-lm trie dès que B·T·k ≥ 64.
  - Le désentrelacement d'une couche (0,71 Go) doit alors se faire **sur le GPU** avec un petit `metal_kernel`, pas en numpy.
- **Conclusion.**
  - Pour le décodage : notre propre noyau sur Q2_0 brut.
  - Pour le prompt : soit `gather_qmm` après désentrelacement GPU (version 1, rapide à écrire), soit un noyau tuilé maison (version 2 ; strata-mlx utilise `matmul2d` de Metal 4 à l'intérieur de `metal_kernel`).
- **Types denses.**
  - Q8_0 se convertit *exactement* en affine 8 bits groupe 32 : `u = q + 128`, `scale = d`, `bias = −128·d`. Q4_0 se convertit de même en affine 4 bits.
  - Les K-quants (Q3_K, Q4_K, Q5_K, Q6_K) et IQ4_XS/IQ4_NL **n'ont pas d'équivalent exact**. Il faut soit des GEMV maison (les noyaux Metal de llama.cpp, MIT, se transposent dans `metal_kernel`), soit une requantification (qui change un peu le modèle).

### 2.3 Charger des octets bruts sans copie

Essai 4 (`k4_zerocopy.py`), sur 1 Gio de données déjà en RAM :

| Méthode | Temps | Copie ? |
|---|---|---|
| `mx.array(memoryview(bytearray))` | 20,5 ms (52 Go/s) | oui |
| `mx.array(np.frombuffer(mmap))` | 20,3 ms (53 Go/s) | oui |
| `mx.asarray(np_array, copy=False)` | **0,03 ms** | **non** : mémoire partagée vérifiée, même sur un pointeur non aligné |
| `np.array(tableau_mlx, copy=False)` | vue numpy **modifiable** | non : même pointeur à chaque appel |

**Écrire depuis le SSD directement dans un tableau MLX : ça marche.**

```python
slab = mx.zeros((S, SLOT), mx.uint8) + 0      # vrai tampon (créé par le GPU), une fois pour toutes
mx.eval(slab)
view = np.array(slab, copy=False)             # vue CPU modifiable, pas de copie
os.preadv(fd, [memoryview(view[slot, :MAT])], offset)   # le SSD écrit dans la mémoire du GPU
# le prochain graphe MLX qui lit `slab` voit les nouveaux octets
```

Vérifié :
- la somme calculée par le GPU correspond aux octets lus ;
- c'est vrai aussi après **réécriture** du même emplacement ;
- c'est vrai pour un tableau créé par `mx.array(numpy)` ;
- c'est vrai pour un tableau capturé comme constante dans une fonction `mx.compile`.

strata-mlx écrit que « le GPU continue de voir les anciens octets » quand on réécrit un tableau existant. **Ce n'est pas reproduit ici avec MLX 0.32.4.**

La seule vraie règle : **ne jamais réécrire un emplacement qu'un graphe encore en vol est en train de lire**. Il faut donc épingler les emplacements utilisés par la passe en cours, et faire attention avec `mx.async_eval`.

**Mapper le GGUF et le donner au GPU : à éviter.**
- On mappe 256 Mo du fichier et on les passe à `mx.asarray(copy=False)`. L'emballage est instantané (0,03 ms).
- Mais au **premier usage par le GPU**, macOS rend résidente **toute** la zone mappée, même si l'on ne lit que 16 Mo : 16 384 pages sur 16 384, en 68,6 ms, soit ≈ 3,7 Go/s.
- Le GPU ne fait donc pas de pagination à la demande. Mapper une couche entière ou le fichier entier reviendrait à tout lire.
- En plus, `max_buffer_length` = 20,1 Go, et le fichier fait 38 Go.

### 2.4 Autres briques MLX utiles (vérifiées)

**`mx.fast.gated_delta_update(q, k, v, gamma, beta, initial_state=None, mask=None)`.**
- C'est un noyau **intégré** de Gated DeltaNet (« chunked »). On n'a pas à l'écrire.
- Formes vérifiées : q, k `[B,T,Hk,Dk]` ; v `[B,T,Hv,Dv]` ; gamma, beta `[B,T,Hv]` ; état `[B,Hv,Dv,Dk]` en float32. Il renvoie `(y [B,T,Hv,Dv], état)`.
- Le docstring annonce une forme d'état erronée.
- Avec Hk=16 et Hv=48, les têtes q/k sont répétées 3 fois, comme `mx.repeat`.
- Sémantique vérifiée contre une implémentation pas à pas : `S ← g·S ; S ← S + β·(v − S·k)·kᵀ ; y = S·q`. q/k ne sont ni normalisés ni mis à l'échelle : c'est à nous de le faire.
- Coûts mesurés :
  - 36 couches GDN chaînées à T=1 dans un graphe : **2,15 ms par jeton** (60 µs par couche) ;
  - T=2 300 : **5,1 ms par couche**, soit ≈ 0,18 s pour tout le prompt.

**Autres fonctions intégrées** : `mx.fast.rms_norm`, `mx.fast.rope`, `mx.fast.scaled_dot_product_attention`, `mx.fast.layer_norm`.

**Graphes.**
- `mx.compile` (gain de 5 % sur une couche MoE).
- `mx.async_eval` pour lancer le calcul sans attendre.
- `mx.new_thread_local_stream`.

**Mémoire.**
- `mx.set_wired_limit(octets)` : garder résident, utile pour le cache d'experts. Il doit rester sous `max_recommended_working_set_size` = 26,8 Go.
- `mx.set_cache_limit` : borner le pool de tampons recyclés. strata-mlx a vu le pool monter à 37 Go sans limite.
- `mx.set_memory_limit`, `mx.get_active_memory`, `mx.get_peak_memory`, `mx.clear_cache`, `mx.device_info()`.

**Coût fixe d'un `mx.eval` sur cette machine : ≈ 195 µs.** Avec routeur + `argpartition` + `.tolist()`, on mesure 231 µs. C'est le prix de chaque « synchronisation CPU » ; le moteur doit en faire le moins possible.

### 2.5 mlx-lm et Qwen3-Next : idées à reprendre

Lu sur `main`, commit `6fe0ce4` du 24/11/2026, licence MIT.

**Attention : les chemins ont changé.**
- `models/qwen3_next.py` → `mlx_lm/models/qwen3_next/{model,layers,config,checkpoint}.py`
- `models/gated_delta.py` → `mlx_lm/kernels/gated_delta.py`, avec la logique d'appel dans `mlx_lm/layers/recurrent.py`
- `switch_layers.py` → `mlx_lm/layers/moe.py`
- `models/cache.py` et `generate.py` n'ont pas bougé.

**Alternance des couches.** Une couche est « linéaire » (GatedDeltaNet) si `(i+1) % full_attention_interval != 0`. Avec un intervalle de 4 : 36 couches GDN et 12 couches d'attention complète (3, 7, …, 47).

**Bloc GDN.**
- Projections `in_proj_qkvz` et `in_proj_ba`, au format HF entrelacé par tête K.
- Conv1d en profondeur, K=4, sans biais. L'état conv contient les 3 dernières entrées *avant* la conv, de forme `(B, 3, conv_dim)`. Puis `silu`.
- Normalisation L2 de q et k via `rms_norm` : q est divisé par Dk et k par √Dk.
- Portes : `beta = sigmoid(b)` et `g = exp(−exp(A_log)·softplus(a + dt_bias))`, calculées en float32 sous `mx.compile(shapeless=True)`.
- État récurrent `(B,Hv,Dv,Dk)` en float32.
- Sortie : RMSNorm « gated », silu(z)·x en float32, puis `out_proj`.

**Noyau GDN de mlx-lm.**
- Une boucle séquentielle sur T, avec `T` passé en **entrée scalaire**, pas en template, pour ne pas recompiler à chaque longueur.
- La même version sert au prompt et au décodage.
- Version générique : `grid=(32, Dv, B·Hv)`, `threadgroup=(32,4,1)`, un simdgroup par ligne `dv`, l'état gardé **en registres** et écrit une seule fois à la fin.
- Version `packed` (Dk=128) : 4 fils par ligne, réduction par `simd_shuffle_xor`.
- Pas de `init_value` ni de mémoire threadgroup.
- Pour nous : `mx.fast.gated_delta_update` le remplace.

**Bloc MoE.**
- `softmax(router)` précis, puis `argpartition` sur les k meilleurs (sans tri), puis renormalisation si `norm_topk_prob`.
- `y = Σ score·expert(x)`, plus `sigmoid(shared_expert_gate(x)) · shared_expert(x)`.
- Le routeur et `shared_expert_gate` sont gardés en **8 bits** même quand le reste est quantifié plus bas. C'est une bonne règle pour nous.

**SwitchGLU.**
- Poids empilés `(E, out, in)`, et `gather_qmm(x[...,None,None,:], w, scales, biases, rhs_indices=inds, transpose=True, ...)`.
- Tri par expert (`argsort` + permutation inverse) seulement si `indices.size ≥ 64`, donc jamais en décodage.

**Cache.**
- `KVCache` grandit par pas de 256 et écrit par tranche.
- Les couches linéaires utilisent `ArraysCache(size=2)` : `[0]` = état conv, `[1]` = état récurrent en float32. Il est **non rognable**, donc pas de retour arrière : à prévoir pour la vérification du MTP, en gardant une copie des états.
- `save_prompt_cache` et `load_prompt_cache` passent par safetensors.

**`generate.py`.**
- Stream dédié.
- Prompt par blocs de 2 048 jetons, avec `mx.eval(états)` et `mx.clear_cache()` entre les blocs.
- **Pipelining** : on construit le jeton t+1 et on lance `mx.async_eval` *avant* `y.item()` du jeton t.
- `set_wired_limit(max_recommended_working_set_size)` pendant la génération.

**Déchargement d'experts dans mlx-lm.**
- Issue #1438 : streaming d'experts depuis le SSD, LRU par couche. Avec 30 % d'experts résidents, le taux de réussite tourne autour de 0,5. Le prefetch entre couches est jugé nul ; regrouper les lectures donne +15 à 20 %.
- PR #1588, non fusionnée : LRU + lectures par plage d'octets, 0,3 à 0,6 ms par expert. Leçons : construire les `mx.array` sur le fil du modèle ; une tranche garde tout le tampon parent en vie.

**Limite.** mlx-lm ne gère **pas** l'architecture `qwen4exp` de notre fichier : hyper-connexions (4 flux, rang 320), PLE n-gram, indexeur d'attention clairsemée top-2048, couches compressées. Il faudra l'écrire nous-mêmes.

### 2.6 strata-mlx (yibie) : idées

Le dépôt est public, sous licence MIT. Le « wiki » se trouve dans `docs/wiki/` (l'onglet Wiki de GitHub est vide). **Il vise exactement notre modèle**, Qwen3.8-Flash-Next Q2_0, en Python + MLX : c'est la meilleure référence pour la sémantique des blocs propres à qwen4exp.

**Organisation.**
- GGUF lu tel quel : `gguf.py`, `load.py`.
- Noyaux `metal_kernel` qui calculent sur les blocs GGUF, pour 9 types : `blocks.py`.
- Poids denses gardés en blocs : `dense.py`.
- Hyper-connexions fusionnées : `fused.py`.
- **Cache d'experts et SSD** : `paged.py`.
- Prompt couche par couche : `bylayer.py`.
- MTP et brouillons : `mtp.py`, `drafting.py`.

**Budget mémoire.**
- Experts = RAM − max(25 % de la RAM, 8,5 Go) − 5 Go de travail − poids denses − tête de brouillon (1,6 Go).
- Sur 32 Go, cela fait ≈ 44 % des experts (15 à 16 Go).
- `mx.set_cache_limit(512 Mo)` quand on pagine.

**Cache.**
- Un **LRU global** sur la clé (couche, expert), avec un budget en octets.
- Pré-rempli au démarrage par un profil de fréquences. Le gain est faible : 29,5 → 31,5 jetons/s.
- Chaque expert est gardé en 3 tableaux MLX séparés, passés au noyau comme 10 entrées distinctes. Selon eux, remplacer un expert dans un gros tableau empilé recopiait tout le tableau (2 ms) ; avec la vue modifiable du §2.3, ce n'est plus nécessaire.

**Défauts par jeton mesurés sur ce modèle** (un jeton touche 480 experts) :

| RAM donnée aux experts | Défauts / jeton | Taux de réussite |
|---|---|---|
| 2,1 Go | 226 | 53 % |
| 4,1 Go | 147 | 69 % |
| 8,3 Go | 66 | 86 % |
| 16,6 Go | 21 | 95,6 % |

Un ensemble fixe d'experts, sans remplacement, fait 2× plus de défauts qu'un LRU.

**SSD.**
- `os.pread` + `F_NOCACHE`, avec un pool de 8 fils.
- Pour une couche entière : `os.preadv` par morceaux de 1 Mio directement dans un tableau MLX neuf.
- M4 Max : 6,5 Go/s, et 4,0 à 4,8 Go/s une fois dans le moteur.

**Préchargement.**
- Appliquer le routeur de la couche L+1 au résidu de la couche L retrouve 77 % des vrais experts dans le top 10, et 89 % dans le top 16.
- Le gain maximal est estimé à 1,35×, donc ils ne l'ont **pas construit**. Leur argument : deviner ne réduit pas le nombre de lectures ; c'est la RAM qui compte.
- **Prompt** au-delà de 2 048 jetons : traité couche par couche, en lisant chaque couche une seule fois pendant le calcul de la précédente. Une couche entière est lue si elle utilise au moins 384 experts sur 512.
- Sur un MacBook Air M5 32 Go, un prompt de 8K passe de 45,7 s à 31,5 s.

**Autres points.**
- Le surcoût de synchronisation mesuré chez eux (≈ 10 ms par jeton) est le même que le nôtre (9,2 ms).
- Avec MTP + brouillons, l'acceptation est de 59 à 89 %. Une fenêtre de 4 jetons coûte ≈ 1,5× une passe à 1 jeton. Quand on pagine, l'attente du routeur n'est payée qu'une fois par fenêtre.
- Sur un MacBook Air M5 32 Go avec 16 Go d'experts : 23 à 27 jetons/s, avec MTP.

---

## 3. Mesures sur cette machine

### 3.1 SSD : lectures aléatoires dans le GGUF

Script `k5_ssd.py`. Protocole :
- Lecture par `os.preadv` dans un tampon aligné sur la page, à des **offsets d'experts réels** tirés au hasard dans les 48 couches.
- **Chaque bloc n'est lu qu'une fois**, et `mincore` vérifie avant la mesure qu'il n'est pas en cache.
- Les deux modes mesurent donc le SSD à froid :
  - « sans F_NOCACHE » = lecture normale via le cache de macOS ;
  - « F_NOCACHE » = `fcntl(fd, F_NOCACHE, 1)`.
- Pour 1 382 400 octets : 3 matrices consécutives d'un même tenseur, comme un expert « reconditionné ». Pour 460 800 octets : une matrice d'expert du GGUF.

| Taille | Mode | Fils | Go/s | Lectures/s | Latence p50 | p95 | max |
|---|---|---|---|---|---|---|---|
| 1,38 Mo | F_NOCACHE | 1 | 3,77 | 2 724 | 0,35 ms | 0,44 | 0,49 |
| 1,38 Mo | sans | 1 | 4,07 | 2 942 | 0,33 ms | 0,37 | 0,37 |
| 1,38 Mo | F_NOCACHE | 4 | 6,78 | 4 904 | 0,80 ms | 0,90 | 0,94 |
| 1,38 Mo | sans | 4 | 6,68 | 4 832 | 0,81 ms | 0,92 | 1,07 |
| 1,38 Mo | F_NOCACHE | 8 | 6,77 | 4 898 | 1,60 ms | 1,71 | 1,82 |
| 1,38 Mo | sans | 8 | 6,68 | 4 830 | 1,61 ms | 1,78 | 1,87 |
| 1,38 Mo | F_NOCACHE | 16 | 6,67 | 4 825 | 3,25 ms | 3,43 | 3,49 |
| 1,38 Mo | sans | 16 | 6,71 | 4 855 | 3,20 ms | 3,47 | 3,61 |
| 0,46 Mo | F_NOCACHE | 1 | 2,40 | 5 217 | 0,18 ms | 0,21 | 0,25 |
| 0,46 Mo | sans | 1 | 2,55 | 5 543 | 0,18 ms | 0,20 | 0,25 |
| 0,46 Mo | F_NOCACHE | 4 | 6,37 | 13 827 | 0,28 ms | 0,32 | 0,46 |
| 0,46 Mo | sans | 4 | 6,24 | 13 541 | 0,28 ms | 0,33 | 0,45 |
| 0,46 Mo | F_NOCACHE | 8 | 6,42 | 13 934 | 0,56 ms | 0,60 | 0,72 |
| 0,46 Mo | sans | 8 | 6,36 | 13 792 | 0,57 ms | 0,63 | 0,78 |
| 0,46 Mo | F_NOCACHE | 16 | 6,59 | 14 292 | 1,11 ms | 1,20 | 2,10 |
| 0,46 Mo | sans | 16 | 6,55 | 14 220 | 1,12 ms | 1,18 | 1,22 |

**Lecture.**
- Le SSD sature à **≈ 6,6 à 6,8 Go/s dès 4 fils**. Au-delà, la latence par lecture augmente proportionnellement (file d'attente), sans débit en plus.
- Lire un expert en une fois (1,38 Mo) ou en trois matrices (3 × 0,46 Mo) donne le même débit à partir de 4 fils.
- Avec F_NOCACHE ou sans, le débit est le même.
- Ordre de grandeur : **≈ 4 800 experts par seconde**.

**Autres essais.**

| Essai | Résultat |
|---|---|
| Lecture séquentielle (morceaux de 8 Mo, 4 fils, F_NOCACHE, 512 Mo) | **6,98 Go/s** : c'est le plafond du SSD |
| Alignement 16 Ko, 1,38 Mo, 8 fils | non aligné 6,72 Go/s · aligné (1 392 640 o) 6,80 Go/s : pas d'effet sur le débit |
| Alignement 16 Ko, 0,46 Mo, 8 fils | non aligné 6,52 Go/s · aligné (475 136 o) 6,70 Go/s |
| Petites lectures de 16 Ko dans la table PLE (fichier 2), F_NOCACHE | 1 fil : 12 900 lectures/s, p50 73 µs · 16 fils : 94 900 lectures/s, p50 129 µs, p95 261 µs |

**Lots de k experts demandés ensemble** (k experts d'une couche, 16 fils, F_NOCACHE, médiane sur 12 lots) :

| k experts | GGUF : 3 lectures de 0,46 Mo par expert | Format « paqué » : 1 lecture de 1,38 Mo | Débit |
|---|---|---|---|
| 1 | 0,36 ms | 0,36 ms | 3,8 Go/s |
| 2 | 0,58 ms | 0,57 ms | 4,8 Go/s |
| 5 | 1,23 ms | 1,23 ms | 5,6 Go/s |
| 10 | 2,32 ms | 2,30 ms | 6,0 Go/s |
| 20 | 4,42 ms | 4,41 ms | 6,3 Go/s |

Loi pratique : **t(k) ≈ 0,14 ms + 0,216 ms × k**. Reconditionner les experts pour qu'ils soient contigus **ne fait rien gagner**.

**Ce qui reste dans le cache de macOS** (essai 6, 50 experts par ligne, mesuré par `mincore`) :

| Lecture | Pages restées en cache |
|---|---|
| Sans F_NOCACHE | 100 % |
| F_NOCACHE, offset fichier **non aligné** (offsets GGUF), tampon aligné | 25 % |
| F_NOCACHE, offset non aligné, `os.pread` (tampon Python) | 25 % |
| F_NOCACHE, offset non aligné, tampon décalé de 8 octets | 25 % |
| F_NOCACHE, **offset et longueur alignés sur 16 Ko** | **0 %** |

Ici, c'est **l'alignement de l'offset dans le fichier** qui compte, pas celui du tampon. C'est l'inverse de ce que rapporte strata-mlx sur M4 Max.

Pour ne pas gaspiller de RAM avec des copies inutiles dans le cache de pages, il faut lire la plage alignée qui englobe la matrice :
- `a0 = off & ~0x3FFF` ;
- `len = round_up(off + 460800 − a0, 16384)`, soit 475 136 octets (+3 %).

### 3.2 GPU : bande passante et calcul (MLX)

| Essai | Temps | Débit |
|---|---|---|
| Somme de 0,5 Go float16 | 4,22 ms | 118 Go/s |
| Somme de 2 Go | 16,8 ms | **119 Go/s** |
| Somme de 4 Go | 33,5 ms | 119 Go/s |
| Copie de 2 Go (lecture + écriture) | 33,4 ms | 120 Go/s |
| `max` sur 2 Go en uint32 | 16,5 ms | 121 Go/s |
| matmul 4 096³ float16 / bfloat16 | — | 14,2 / 13,7 TFLOPS |
| `quantized_matmul` affine 2 bits, 2 048 × 2 560 @ 2 560 × 640 | — | 8,5 TFLOPS |

**Plafond pratique de bande passante : ≈ 120 Go/s.**

Partie dense : 3,76 Go par jeton ÷ 120 Go/s = **31,5 ms**. C'est le plancher incompressible d'un jeton, même avec tous les experts en RAM.

---

## 4. Plafond de vitesse en génération

### Modèle de calcul par jeton (1 jeton par passe, sans MTP)

Les termes mesurés :

| Terme | Valeur | Origine |
|---|---|---|
| Partie dense | 31,5 ms | 3,76 Go à 119 Go/s ; plancher, un noyau réel fera plutôt 80 à 90 % de cette bande passante |
| Calcul des 480 experts | 7,8 ms | notre noyau Q2_0 |
| Synchronisations CPU | 9,2 ms | 48 × ≈ 0,19 ms, nécessaires dès qu'un expert peut manquer |
| Lectures SSD | 48 lots de t(k) | k suit une loi binomiale(10, 1 − h) par couche, avec la loi mesurée au §3.1 |

Le scénario « recouvrement parfait » suppose que les lectures sont entièrement cachées derrière le calcul, grâce à une prédiction des experts. Il donne un **plafond** : max(calcul + synchros, octets à lire ÷ 6,5 Go/s).

| Taux de réussite du cache | Défauts / jeton | Mo lus / jeton | Plafond si seul le SSD comptait | E/S par jeton (48 lots) | **Moteur séquentiel** | **Recouvrement parfait** |
|---|---|---|---|---|---|---|
| 50 % | 240 | 332 | 19,6 jetons/s | 58,9 ms | 107 ms → **9,3 jetons/s** | 51 ms → **19,6 jetons/s** |
| 70 % | 144 | 199 | 32,7 jetons/s | 37,8 ms | 86 ms → **11,6 jetons/s** | 48,5 ms → **20,6 jetons/s** |
| 80 % | 96 | 133 | 49 jetons/s | 26,8 ms | 75 ms → **13,3 jetons/s** | 48,5 ms → **20,6 jetons/s** |
| 90 % | 48 | 66 | 98 jetons/s | 14,8 ms | 63 ms → **15,8 jetons/s** | 48,5 ms → **20,6 jetons/s** |
| 95 % | 24 | 33 | 196 jetons/s | 7,9 ms | 56 ms → **17,7 jetons/s** | 48,5 ms → **20,6 jetons/s** |
| 100 % (tout en RAM) | 0 | 0 | — | 0 | 39 ms → **25,4 jetons/s** | 25,4 jetons/s |

### Ce qu'on en tire

1. **Au-delà de ~60 % de réussite, le SSD n'est plus le goulot.** Ce qui compte alors :
   - la partie dense (31,5 ms, dont les hyper-connexions BF16 = 1,27 Go = 10,6 ms) ;
   - les 48 synchronisations (9,2 ms) ;
   - nos noyaux.
2. **La cible Strata (13–17 jetons/s) est atteignable** dès 80–95 % de réussite, même sans recouvrement. 95 % est le taux réaliste avec ~16 Go d'experts sur 32 Go, d'après les mesures de strata-mlx sur ce modèle.
3. **Leviers au-delà de ~20 jetons/s :**
   - **MTP / brouillons** : la partie dense et les synchros sont payées une fois pour plusieurs jetons, ce qui donne ×1,4 à ×1,7 selon strata-mlx. C'est sans doute ce que fait Strata ; la tête MTP est dans `mtp-q2_0.gguf`.
   - Réduire le nombre de synchros, par exemple en lançant le routeur avec `async_eval` et en recouvrant l'attente par le calcul de l'expert partagé.
   - Éventuellement passer les `hc_*` de BF16 en 8 bits (−5 ms par jeton, à valider pour la qualité).

### Prompt de 2 300 jetons (Strata : ~10 s)

- **Calcul** : 2 × (3,68 + 2,36) G = 12,1 GFLOP par jeton, soit ≈ 28 TFLOP en tout. Cela fait **2,0 s** à 14 TFLOPS ou **3,3 s** à 8,5 TFLOPS. Le GDN ajoute 0,18 s.
- **E/S** : avec 2 300 × 10 activations par couche, presque tous les experts de chaque couche servent. Il faut lire ≈ 53 % de 34 Go ≈ 18 Go, soit **2,7 s** à 6,7 Go/s, recouvrables couche par couche.
- **Table PLE** : 2 300 × 16 lectures de 16 Ko ≈ 0,4 s avec 16 fils.
- **Plancher ≈ 3 à 4 s.** Les 10 s de Strata sont donc atteignables avec une marge.

---

## 5. Architecture recommandée du moteur

### 5.1 Budget mémoire sur 32 Go

| Poste | Taille |
|---|---|
| Réserve macOS + applications | 8,5 Go |
| Poids denses (fichier 1 hors experts ; `token_embd` peut rester en mmap côté CPU) | 4,0 Go |
| Tête MTP (`mtp-q2_0.gguf`, optionnelle) | 0,9 Go |
| Activations, cache KV, états GDN (36 × 3,1 Mo) ; pool MLX borné par `mx.set_cache_limit(512 Mo)` | ~2 Go |
| **Cache d'experts** | **~16 Go ≈ 11 200 à 11 500 experts (≈ 46 %)** |

### 5.2 Où vivent les experts

- **Sur le SSD : dans le GGUF tel quel.** Le reconditionnement n'apporte rien au débit (§3.1).
  - On lit la plage **alignée 16 Ko** qui englobe chaque matrice (475 136 octets au lieu de 460 800), ce qui évite toute pollution du cache de macOS.
  - Option plus simple pour le noyau : convertir une fois les experts dans un fichier à part, chaque expert aligné sur 16 Ko et occupant 1 392 640 octets. Cela fait une seule lecture par expert et un pas fixe, mais coûte 34 Go de disque.
- **En RAM : un seul tableau MLX `uint8` (le « slab »)** de ≈ 16 Go.
  - Il est créé une fois par le GPU (`mx.zeros(...) + 0` puis `mx.eval`) et maintenu résident par `mx.set_wired_limit`. Cette limite doit rester sous 26,8 Go.
  - Un tableau peut faire jusqu'à 20,1 Go (`max_buffer_length`).
  - Le CPU a une vue modifiable dessus : `np.array(slab, copy=False)`.
  - Les emplacements font 3 × 475 136 octets. Pour chaque expert actif, le noyau reçoit les **offsets en octets** de gate, up et down dans le slab (au lieu d'un indice d'emplacement), car la lecture alignée décale le début de chaque matrice.
- **Politique : LRU global sur (couche, expert)**, pré-rempli au démarrage avec un profil de fréquences, comme strata-mlx et Strata (`expert-profile.bin`).
  - On épingle les emplacements utilisés par la passe en cours, pour ne jamais les écraser pendant qu'un graphe les lit.
  - Au-delà d'un plafond, les experts qui ne servent qu'au prompt n'entrent pas dans le LRU.

### 5.3 Comment on les lit

- Un pool persistant de **8 à 16 fils Python**, chacun faisant `os.preadv(fd_nocache, [memoryview(vue_slab[...])], offset_aligné)`. `preadv` relâche le GIL, ce qui suffit à saturer le SSD.
- `fcntl(fd, F_NOCACHE, 1)` sur le descripteur des experts. On garde un descripteur normal pour le reste.
- On soumet **tous les défauts d'une couche d'un coup** : 1 défaut ≈ 0,36 ms, 5 défauts ≈ 1,2 ms.
- Table PLE (fichier 2) : 16 petites lectures par jeton, lancées dès que le jeton est connu (≈ 0,1 à 0,3 ms). Pour le prompt, 16 fils (≈ 95 000 lectures/s).
- Pas de `mmap` du GGUF côté GPU (§2.3). Pas de `mx.array(bytes)`, qui copie (20 ms par Gio).

### 5.4 Une couche en décodage

```
GPU : norme / hc → attention ou GDN → hc → logits du routeur        ─ async_eval(top-k)
CPU : attend le top-k (~0,2 ms) → cherche dans le LRU → lance les preadv des défauts (pool de fils)
GPU : pendant ce temps, expert partagé + experts déjà en RAM (graphe soumis sans attendre)
CPU : lectures finies (k=1 : 0,36 ms ; k=5 : 1,2 ms) → GPU : experts manquants + combinaison → couche suivante
```

**Version 2 :**
- préchargement spéculatif de la couche L+1 : son routeur appliqué au résidu de L retrouve 77 % des experts dans le top 10 (strata-mlx) ;
- fenêtres MTP de 3 à 8 jetons, avec une synchro par couche et par fenêtre ;
- noyau GEMV multi-jetons.

### 5.5 Prompt

- Couche par couche, par blocs de jetons.
- Si la couche utilise au moins ~384 experts sur 512 : lecture séquentielle de toute la couche (0,71 Go ≈ 0,1 s à 7 Go/s) **pendant** le calcul de la couche précédente. Sinon, seulement les défauts.
- Jetons triés par expert, puis l'une de deux voies :
  - (v1) désentrelacement Q2_0 → affine sur GPU, puis `gather_qmm(..., sorted_indices=True)` ;
  - (v2) noyau tuilé Q2_0 maison.

### 5.6 Noyaux à écrire nous-mêmes (avec `mx.fast.metal_kernel`)

1. **MoE Q2_0 de décodage**, sur les octets bruts. Le prototype ci-dessus fait 7,8 ms par jeton ; l'objectif est ≈ 5,5 ms.
   - gate et up fusionnés ;
   - down + SwiGLU + somme pondérée fusionnés ;
   - entrée : offsets en octets ;
   - variante 2 à 8 jetons pour le MTP.
2. **Désentrelacement Q2_0 → affine** sur GPU (prompt v1), puis **GEMM Q2_0 tuilé** (prompt v2).
3. **GEMV des types denses** présents dans le fichier : Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, en s'inspirant des noyaux Metal de llama.cpp (MIT).
   - Q8_0 (et Q4_0) passent **exactement** par `quantized_matmul` affine après conversion.
   - BF16 et F32 sont gérés nativement par MLX.
4. **Propres à qwen4exp** : hyper-connexions (`hc_*`, 4 flux, rang 320), PLE n-gram, indexeur d'attention clairsemée (top-2048, couches compressées ×4). Commencer en opérations MLX, puis fusionner. La sémantique est à lire dans strata-mlx (MIT), qui implémente ce modèle.

**À ne pas écrire, MLX l'a déjà :** `mx.fast.gated_delta_update` (vérifié, 60 µs par couche à T=1), `rms_norm`, `rope`, `scaled_dot_product_attention`, softmax, `argpartition`.

---

## 6. Annexe : scripts d'essai

Les scripts sont dans un dossier **temporaire**, qui peut être effacé :
`/private/tmp/claude-501/-Users-arthur--claude-spares-spare-7hlRDM/64b4ac7f-bda7-480b-8d52-9f1ab06b7266/scratchpad/bench/`.

| Script | Contenu |
|---|---|
| `k1_minimal.py` | addition et décodage 2 bits |
| `k2_bandwidth.py` | bande passante GPU |
| `q2moe.py` + `k3_moe_bench.py` | noyau MoE Q2_0 contre `gather_qmm` |
| `k4_zerocopy.py` | copies, vue modifiable, `preadv` dans MLX, mmap |
| `k5_ssd.py` | SSD ; résultats bruts dans `ssd_results.json` |
| `k6_pollution.py` | F_NOCACHE et cache de pages |
| `k7_misc.py` | TFLOPS, aller-retour, `gated_delta_update` |
| `k8_atomic.py` | sorties atomiques |
| `k9_model.py` | modèle de vitesse |
| `carte.py` | bilan des octets à partir de la carte |

Ils tournent avec le venv du même dossier, celui de `/opt/homebrew/bin/python3` + numpy.

---

## 7. Ajouts du 26/11/2026 (étape « vitesse »), mesurés dans le moteur

- **Mémoire câblée indispensable.** Sans `mx.set_wired_limit`, chaque envoi de calcul qui lit l'arène (16 Gio) après
  des lectures SSD coûtait cher : 130 ms par jeton contre 84 ms une fois la limite fixée à
  `max_recommended_working_set_size`. Le pool de tampons de MLX doit aussi être borné (`mx.set_cache_limit`) : il
  gardait 5 à 7 Gio de tampons libres.
- **`gather_qmm` avec `lhs_indices`** calcule chaque paire (jeton, expert) seule : 62 ms pour gate à T = 2 300.
  En recopiant x dans l'ordre des paires triées (sans `lhs_indices`), les lignes d'un même expert forment une vraie
  multiplication : 11 ms.
- **Noyaux sur les blocs GGUF** (un groupe SIMD par ligne, T = 1) : IQ4_XS 125 µs contre 420 en float16, Q3_K 164
  contre 246 en affine 8 bits, Q5_K (tête) 3,6 ms contre 4,8, BF16 (routeur) 34 µs contre 72 en float32. Pour Q8_0
  et Q4_K, le `quantized_matmul` de MLX sur l'affine reste plus rapide que nos noyaux.
- **`mx.compile` ralentit** gdn et l'expert partagé à T = 1 (16,9 ms contre 16,1) : non retenu.
- **Lecture anticipée des experts de la couche suivante** (routeur l + 1 appliqué à l'entrée du MoE l) : rappel des
  défauts 50 % au top 10, 80 % au top 24, mais trop de lectures inutiles (60 à 110 par jeton) : plus lent, non retenu.
  Découper une lecture d'expert en plus de 3 morceaux allonge la latence (0,36 ms pour 1 expert en 3 lectures).
- **Politiques de cache** simulées sur une trace réelle (8 questions × 120 mots) : LRU 94,0 % à 11 400 places,
  2Q 94,1 %, LFU vieillissant 94,0 % ; 95,1 % à 13 400 places. Le cache de fichiers de macOS ne sert presque jamais de
  second niveau (moins de 1 % des défauts avec 7 Go) : F_NOCACHE gardé.
- **Plafond actuel** : 54 ms par jeton quand tous les experts sont en cache (≈ 45 ms de puce, proche du débit
  mémoire de nos formats : ≈ 4,5 Go lus par jeton), plus ≈ 0,4 ms par défaut de cache.

---

## 8. Lot G1 (28/11/2026) : Qwen3.5-397B-A17B heretic, experts lus sur le SSD par l'interface F

Fichier : `~/modeles-geants/qwen3.5-397b-heretic-iq2_m/Qwen3.5-397B-A17B-heretic-fixed.i1-IQ2_M.gguf` (mradermacher,
imatrix, 129,5 Go), `general.architecture = qwen35moe`. On garde ce fichier tel quel : aucune recompression.

### 8.1 Le modèle (en-tête)

- 60 couches : 45 GDN (16 têtes k, 64 têtes v de 128, convolution 4) et 15 attentions complètes à porte (32 têtes q,
  2 têtes kv de 256, RoPE multi-sections sur 64 dimensions). Plongement 4 096, vocabulaire 248 320.
- Bloc d'experts : 512 experts, 10 actifs (softmax, top-10, poids renormalisés), largeur 1 024, plus un expert
  partagé de 1 024 sous porte sigmoïde (`ffn_gate_inp_shexp`). Pas de couche MTP (`nextn`) dans ce fichier.
- Formats : experts gate et up en IQ2_S (1 343 488 o par expert et par matrice), down en IQ2_S sur les couches 4 à 59
  et IQ3_S (1 802 240 o) sur les couches 0 à 3 ; un expert pèse donc 4,03 Mo (4,49 Mo sur les couches 0 à 3).
  Experts : 124,75 Go. Partie dense : 4,73 Go (attn_qkv Q4_K, tête Q5_K 0,70 Go, routeurs F32 0,50 Go, plongements
  IQ3_S 0,44 Go…). Lu par mot : ≈ 4,3 Go de partie dense et 600 experts (2,42 Go).
- Les deux tailles de matrice font un nombre entier de pages de 16 Kio (82 et 110 pages), mais les tenseurs ne
  commencent pas sur une page : les lectures « exactes » ne sont pas alignées (mode « decoupe » : partie alignée à part).

### 8.2 Ce qui a été écrit

- `lumen_moteur/experts_ssd.py` : `ExpertsSSD`, cache d'experts pour TOUTE architecture écrite contre F. Une arène de F
  (`F.arene`), une classe par famille de couches aux mêmes formats (ici 2 : couches 0 à 3 et 4 à 59), une région par
  projection et par classe, de forme (places, sorties, entrées), vue comme un Poids GGUF (`F.poids_arene`) : `F.moe`
  et `F.lin_id` calculent avec ids = places. LRU par classe, places épinglées jusqu'au point d'attente suivant,
  anticipations hors du LRU (annulées si leur couche est passée), insertion « froide » des experts d'un prompt sauf
  ceux de ses derniers jetons (adoption), préchauffage par profil, changement de taille à chaud. Lectures : es.Lecteur
  (preadv + F_NOCACHE), 16 fils, file urgente et file de fond (au plus la moitié des fils pour le fond).
- `lumen_moteur/architectures/qwen35moe.py` : `Qwen35Moe`, qui hérite de `Qwen35` (GDN, attention à porte, états, retour
  arrière) et ne remplace que le FFN. Routeur et porte de l'expert partagé en float32 exact ; un seul point d'attente par
  couche (les k numéros d'experts), l'expert partagé calculé pendant cette attente ; recouvrement (experts présents
  calculés pendant la lecture des absents) ; anticipation (routeur de la couche l + 1 appliqué au résidu de la couche l
  normé avec les gains de l + 1 : rappel 66 % des vrais experts dans les 10 premiers prédits, contre 64 % avec l'entrée
  du MoE de la couche l) ; lecture du prompt couche par couche (les experts d'une couche lus une seule fois), en groupes
  si l'union des choix dépasse la capacité de la classe.
- `lumen_moteur/calcul/mlx/noyaux_experts.py` (extensions F.noyau de F-mlx) : `moe_places` (prompt : noyaux de génération
  sur les blocs GGUF jusqu'à 1 024 paires (jeton, expert), sinon seuls les experts utilisés déquantifiés en float16,
  par groupes de 32), `lin_exact` (routeur en float32 sans TF32), `regler_memoire` (mémoire câblée), `vider_memoire`.
- `calcul/mlx/projections.py` : une arène de plus de 2 Gio a deux dimensions (une dimension MLX ne dépasse pas 2³¹ − 1).

### 8.3 Justesse (28/11/2026)

- Référence : le llama-server livré avec Ollama (build 12651), sur le processeur, fichier en mmap, `--no-warmup`
  (`mesures/llamacpp-qwen3.5-397b-a17b-heretic-iq2_m-20261128-223400.json`) ; il ne tient pas sur la puce.
- Notre moteur sur la puce, experts par le cache SSD (`mesures/verif-r0-qwen3.5-397b-a17b-heretic-iq2_m-mlx-*.json`) :
  court 32/32 (écart moyen 0,017), histoire 32/32 (0,066), code 30/32 (0,020) : **94/96, écart moyen 0,035**.
  Un écart est une quasi-égalité (0,197) ; l'autre, « code » mot 3 (« fonction » contre « solution »), est de 0,349
  chez la référence, juste au-dessus du seuil de 0,3.
- Contrôles :
  - prompt lu jeton par jeton (tous les produits en float32) : 93/96, le même mot 3 : l'écart ne vient pas de la
    lecture du prompt en float16 ;
  - llama.cpp contre lui-même (`--no-repack`) : « solution » −0,815 / −0,539 et « fonction » −1,164 / −1,645 à ce mot
    (0,28 à 0,48 d'écart), 0,060 d'écart moyen sur 8 mots : plus que le nôtre contre lui (0,035). L'écart est dans la
    variation de la référence elle-même (activations passées en 8 bits sur le processeur), comme Phi-3.5-mini (0,35).
- Avant le fichier complet : 2 vraies couches (blk.0 GDN, blk.3 attention) contre llama.cpp : 64/72, tous les écarts
  quasi-égaux, écart moyen 0,043 (distributions très plates) ; 5 vraies couches sur la puce contre NumPy : écarts 0,0000
  à 0,0002, mêmes mots, mêmes routages (135/135).

### 8.4 Vitesse (28/11/2026, M5 32 Go, aucun autre modèle chargé ; `mesures/g1-*.json`)

Génération (mots/s, moyenne de court, histoire et code, 48 mots, 2 tours, A/B entrelacé, arène de 14 Gio = 3 700
places, cache préchauffé par le profil) :

| Réglage | Mots/s | Taux du cache | Lus / mot | Attente SSD / mot |
|---|---|---|---|---|
| base (aucun recouvrement) | 4,14 | 66 % | 202 experts (826 Mo) | 130 ms |
| recouvrement (présents calculés pendant la lecture des absents) | 4,47 | 66 % | 202 | 127 ms |
| anticipation de 4 experts de la couche suivante | 4,69 | 84 % | 94 + 223 anticipés | 77 ms |
| **recouvrement + anticipation de 4** (réglage par défaut) | **5,13 à 5,31** | 83 à 85 % | 90 à 100 + 160 à 220 | 77 ms |
| recouvrement + anticipation de 8 | 4,90 | 92 % | 49 + 354 anticipés | 82 ms |
| seuil de probabilité 0,03 sur l'anticipation | 4,51 | 69 % | 188 + 17 | 124 ms |

- Budget de l'arène (processus neufs) : 14 Gio 5,28 (exact) / 5,31 (découpé) ; 17 Gio 5,25 / 5,32 (taux 85 % au lieu
  de 83 %) ; 12 Gio (après redimensionnement) 4,3 à 4,6. Au-delà de 14 Gio, plus rien : le SSD reste occupé par les
  anticipations et la puce fixe le reste (≈ 100 ms par mot : 4,3 Go de partie dense, 2,4 Go d'experts, 60 points
  d'attente). Gardé : 14 Gio en rapide (budget_par_defaut : 13,9 Gio), ≈ 6 Gio en econome.
- Lectures exactes ou alignées sur 16 Kio (« decoupe ») : même vitesse ; le cache de fichiers de macOS ne grossit pas
  avec les lectures exactes F_NOCACHE (2 à 5 % du fichier, restes de la référence en mmap). Gardé : exact.
- Politique de remplacement (simulation sur la trace réelle, génération seule, 3 700 places) : LRU 65,2 %, « mixte »
  (le moins demandé parmi les 8 / 32 / 64 plus anciens) 65,3 / 65,6 / 65,7 %, LFU vieillissant ≈ +1,6 point (trop cher
  en Python à chaque remplacement). Gardé : LRU.
- Préchauffage par le profil (`profils/Qwen3.5-397B-A17B-heretic-fixed.i1-IQ2_M.npy`, 12 questions de calibrage) :
  cache froid 5,13 sans, 5,18 avec (sur 48 mots, le cache se remplit vite de toute façon).
- Anticipation : rappel des vrais experts de la couche suivante dans les r premiers prédits (modèle entier, vrai
  texte) : 37 % (r = 4), 66 % (8), 76 % (10), 89 % (16) ; 47 à 63 % des experts anticipés servent.
- Lecture du prompt : 26 à 47 jetons en 5 à 6 s (6 à 7 jetons/s : chaque passe lit l'union des experts choisis, ≈ 200
  par couche) ; long prompt de 2 299 jetons en 33 s (69 jetons/s), puis 5,16 mots/s.
- Mémoire : MLX 18,4 Gio actifs (pic 18,9) avec l'arène de 14 Gio ; aucun échange sur le disque de toute la série
  (vm_stat Swapouts constant, vm.swapusage stable à 3,4-3,7 Go, la valeur d'avant).
- Référence llama.cpp (processeur, mmap, 8 fils) : génération 1,0 mot/s, lecture 1,3 à 1,4 jeton/s. **Notre moteur :
  5,3 fois plus vite en génération, ≈ 5 fois en lecture des prompts courts, ≈ 50 fois sur le long prompt.**
- Noyaux d'une couche (un jeton, vrais poids, appels enchaînés) : attn_qkv Q4_K 0,30 ms (93 Go/s), attn_gate IQ2_S 0,14
  (78 Go/s), ssm_out IQ2_S 0,15 (73 Go/s), routeur F32 0,15 (57 Go/s ; gemv_f32 : ≈ 15 % de mieux), 10 experts IQ2_S
  0,39 ms (103 Go/s).

## 9. Décembre 2026 : contexte agrandi, consignes gardées, coût d'une vérification MTP (Flash-Next IQ3_XXS)

Machine : M5, 32 Go (limite de mémoire câblée de la puce 24,96 Gio), SSD ≈ 6,6 Go/s. Pendant ces mesures, le Mac
échangeait déjà 10 à 12 Go sur le disque (émulateur Android, OrbStack, navigateurs) ; un téléchargement de 249 Go
occupait le SSD pendant une partie de la journée (signalé à chaque mesure concernée). Outil : `outils/mesure_opti.py`.

### 9.1 Contexte : ce que coûte un jeton, ce que le moteur se permet (`lumen_moteur/contexte.py`)

Avant : Lumen lançait le moteur sans `--contexte`, donc 32 768 jetons pour tous les modèles. Désormais `--contexte auto`
(défaut) : sur un Mac, pour une architecture dont les caches grandissent à la demande (`contexte_extensible` : qwen4exp,
qwen35), le moteur mesure son empreinte une fois chargé (projecteur de vision compris) et calcule le contexte que permet
la mémoire. Un jeton coûte, dans notre implémentation :

| Modèle | Ce qui grandit | Octets par jeton | Fixe |
|---|---|---|---|
| Flash-Next (qwen4exp) | 12 couches QSA : K, V float16 (2 têtes × 256), clé brute de l'indexeur (128 float32), clé de bloc (128 float32 pour 4 jetons) | 32 256 (31,5 Kio) | GDN 112 Mio |
| Qwen3.8 27B (qwen35) | 16 couches d'attention + la couche MTP : K, V float16 (4 têtes × 256) | 69 632 (68 Kio) | GDN 150 Mio |

`compress_ratios = 4` ne compresse PAS K et V (c'est la taille des blocs de l'indexeur, `attention.md` § 0) : à 262 144
jetons, Flash-Next garderait 7,9 Gio de caches, le 27B 17 Gio. Règle : un long contexte doit tenir DEUX fois (la
conversation en cours et l'instantané qui la reprend au tour suivant), sous le plafond du mode (rapide 68 % de la RAM,
econome 40 %), ou sous ce que prenait déjà l'ancien moteur à 32 768 jetons si c'est plus (aucune régression), et sous la
mémoire disponible au démarrage, en gardant LECTURE = 1,5 Gio pour les transitoires de la lecture d'un long prompt
(activations d'un passage de 16 384 jetons, un morceau d'attention masquée) ; arrondi par 16 384 ; jamais moins de
32 768, jamais plus que l'entraînement (262 144).

Flash-Next a en plus une arène d'experts ÉLASTIQUE (`Modele.preparer_contexte`) : une conversation de plus de
32 768 jetons fait de la place en réduisant l'arène (jusqu'à la moitié de sa taille nominale, 1,2 s pour la
redimensionner), une conversation courte la retrouve entière. Le contexte se calcule donc avec l'arène à ce plancher.
Le générateur borne aussi les instantanés en OCTETS (`Architecture.octets_instantanes` = une conversation pleine) :
avant, 4 instantanés d'un long document pouvaient rester en mémoire.

| Modèle, mode | Empreinte au départ | Contexte retenu |
|---|---|---|
| Flash-Next IQ3_XXS, econome | 12,3 Gio (arène 6,5 Gio, vision comprise) | **49 152** (plafond effectif 14,9 Gio) |
| Flash-Next IQ3_XXS, rapide | 19,5 Gio (arène 14 Gio) | **114 688** (plafond effectif 22,6 Gio) |
| Qwen3.8 27B UD-Q4_K_XL, econome | 18,6 Gio (poids 16,2 Gio, vision, tête MTP) | **32 768** (place pour ≈ 21 000 jetons doublés seulement : gardé à l'ancien défaut) |

### 9.2 Long prompt et « aiguille » (Flash-Next)

Test : la doc du moteur coupée à 100 477 jetons, avec un fait caché au milieu (« Le code secret du portail du jardin de
Margaux Vidalenc est 7419-QX-58. »), puis la question ; mode déterministe, sans réflexion (`outils/mesure_opti.py
aiguille`). L'indexeur top-2048 de l'attention QSA sert dès 2 052 jetons : c'est sa première validation sur de vraies
longueurs.

Premier essai (rapide, contexte 114 688, `mesures/aiguille-flashnext-rapide-100k-echec-memoire-20261207.json`) :
**échec après 678 s**, Metal « Insufficient Memory » (empreinte 25,5 Gio, limite de la puce 24,96 Gio ; 2 → 4 Go
échangés sur le disque). L'arène avait pourtant rendu sa place (14 → 9,75 Gio en 2,5 s). Cause : dans la lecture du
prompt au-delà de 2 051 jetons, l'attention masquée (masque booléen, têtes de 256) n'a pas de noyau fusionné dans MLX :
elle calcule ses scores en entier, ≈ 400 M éléments (0,68 Gio mesurés) par morceau de lignes, et les 6 à 7 morceaux d'un
passage de 1 024 jetons étaient évalués ensemble (≈ 4,5 Gio de transitoires à 100 000 jetons). Correction
(`blocs/qsa.py`) : chaque morceau est évalué avant le suivant (même découpage, mêmes nombres) ; et le calcul du
contexte garde 1,5 Gio pour ces transitoires (`contexte.LECTURE`), ce qui ramène econome de 81 920 à 49 152 jetons.

Second essai, corrigé (rapide, SSD libre, `mesures/aiguille-flashnext-rapide-100k-20261207.json`) :

| | Mesure |
|---|---|
| Prompt | 100 528 jetons, lu en **843 s** (119 jetons/s ; arène 14 → 8,25 Gio en 1,8 s avant la lecture) |
| Réponse | « 7419-QX-58 » : **le fait caché au milieu est retrouvé**, mot pour mot ; puis 8,2 jetons/s à 100 000 jetons |
| Mémoire | empreinte max **22,4 Gio** (plafond effectif 22,6, limite de la puce 24,96), 20,7 à la fin ; aucun échange de plus sur le disque (3,4 Go avant et après) |

La lecture reste longue : 7 passages de 16 384 jetons relisent chacun les experts absents de chaque couche (≈ 35 s de
SSD en tout), le reste est du calcul, dont l'attention masquée (quadratique : chaque ligne parcourt tout le cache, le
masque ne fait qu'écarter les positions non retenues par l'indexeur).

### 9.3 Premier mot : socles des consignes (`generateur.py`)

Vraie requête de Lumen (mode Agent + Recherche Internet : consignes de `src/lib/agent.ts` et `src/lib/toolbox.ts`,
18 outils, repères de date et de dossier au début du message ; `mesures/requete-lumen-agent-web.json`) : 3 307 jetons
de consignes et d'outils, plus 65 à 70 jetons de question. Où partait le temps (econome, code d'avant,
`mesures/premier-mot-avant-econome-20261207.json`) : chaque NOUVELLE conversation relisait tout (0 jeton repris),
premier mot à 21,3 à 25,1 s ; les consignes et outils, identiques d'une conversation à l'autre, en font 98 %. Cause :
l'instantané des consignes était rangé avec ceux des conversations ; chaque requête en ajoute deux, et en econome (2
instantanés) il était évincé dès le tour suivant (même chose en rapide après deux tours). Les consignes de Lumen sont
bien stables (date et dossier sont dans le message de l'utilisateur, `turnContext`, arrondis à l'heure).

Ce qui a changé : l'état à la fin du PREMIER message (consignes + outils) est un « socle », gardé à part (2 jeux de
consignes, LRU), et écrit sur le disque après la réponse (`~/.lumen/moteur/instantanes`, 225 Mo pour Flash-Next,
4 fichiers et 512 Mio au plus en tout ; clé : fichier du modèle, sources du moteur, jetons) : au démarrage suivant, une
nouvelle conversation le relit (0,04 à 0,19 s) au lieu de relire ses consignes. Et la question elle-même (60 à 90
jetons) est lue « à la demande » (seuil relevé de 64 à 256 jetons, voir plus bas). Premier mot, econome, mêmes
requêtes, même machine, SSD libre, code d'origine (`git archive HEAD`) puis nouveau code
(`mesures/premier-mot-{avant,apres,apres-redemarrage}-econome-ssd-libre-20261207.json`) :

| Requête | Avant | Après | Après un redémarrage |
|---|---|---|---|
| Nouvelle conversation 1 (moteur qui vient de démarrer) | 24,4 s (0 repris) | 20,2 s (0 repris) | **2,9 s** (3 307 repris, socle relu du disque) |
| Nouvelles conversations 2 à 4 | 20,9 / 24,0 / 21,3 s (0 repris) | **2,9 / 2,9 / 2,8 s** (3 307 repris) | 2,9 / 3,0 / 2,8 s |
| Tours suivants (≈ 87 jetons nouveaux) | 3,6 à 3,9 s | 3,2 à 3,4 s | 3,2 à 3,4 s |
| Réponse complète (48 jetons) d'une nouvelle conversation | 26,2 à 29,6 s | 8,0 à 8,6 s | 8,2 à 8,7 s |

Première série, faite plus tôt pendant un gros téléchargement sur le SSD et avec le seuil à 64 (mêmes fichiers sans
« -ssd-libre ») : nouvelles conversations 21,3 à 25,1 s avant, 3,0 à 6,6 s après (les questions de 65 jetons et plus
passaient encore par le chemin lent), 7,1 s au premier message après un redémarrage.

Textes : 8 réponses sur 8 IDENTIQUES à celles du code d'origine, dans chaque série (mode déterministe, réflexion
comprise ; `outils/mesure_opti.py premier-mot --comparer`), y compris avec la question lue « à la demande » au lieu de
couche par couche (deux calculs du MoE différents, qui donnent ici les mêmes mots ; une quasi-égalité pourrait un jour
basculer, comme entre deux découpages du prompt). Le socle relu est l'état que la lecture aurait calculé, au bit près
(`tests/test_contexte.py`, créneau puce : miniature, logits identiques au-delà du budget de l'indexeur).

Petits segments (la question elle-même, 60 à 90 jetons avec ses repères) : au-delà de `modele.SEUIL_COUCHE` jetons, le
prompt est lu couche par couche, et chaque couche lit TOUS ses experts absents du cache, en fond ; en deçà, « à la
demande », seuls les experts choisis par le routeur. Mesure (`outils/mesure_opti.py segments`, econome, segment lu juste
après les consignes, cache remis à son état du démarrage avant chaque essai, SSD libre ;
`mesures/segments-flashnext-econome-20261207.json`) :

| Jetons du segment | 48 | 65 | 96 | 128 | 192 | 256 | 384 |
|---|---|---|---|---|---|---|---|
| couche par couche | 6,38 s | 6,34 s | 6,36 s | 6,42 s | 6,56 s | 6,61 s | 6,80 s |
| à la demande | **2,21 s** | **2,79 s** | **3,19 s** | **3,79 s** | **5,01 s** | 6,08 s | 7,88 s |
| experts lus (couche / demande) | 22 848 / 5 391 | 22 859 / 6 530 | 22 819 / 7 389 | 22 839 / 8 499 | 22 678 / 10 492 | 22 821 / 11 392 | 22 787 / 13 516 |

Le seuil était à 64 : la question d'une nouvelle conversation (65 jetons et plus) passait par le chemin lent. Il passe
à 256. Mais la lecture à la demande rangeait ses experts en tête du cache et en chassait ceux de la génération (16
jetons écrits ensuite : 3 à 9 % plus lents qu'après la lecture couche par couche) : ses experts vont désormais au bout
froid du LRU, sauf ceux des 8 derniers jetons (comme `adopter`) (`ExpertsEnCache.places_de(…, froid=True)`).

### 9.4 MTP pour Flash-Next : coût d'une vérification de k jetons (sans tête MTP)

Mesure sans rien télécharger (`outils/mesure_opti.py verification`, rapide, arène 14 Gio) : après une vraie requête de
Lumen (3 344 jetons), le modèle écrit 126 jetons (référence : 11,05 jetons/s), puis on REJOUE ces jetons par passes de
k jetons (le cas d'un brouillon entièrement accepté), en remettant avant chaque série le cache d'experts à son état du
démarrage (arène neuve, préchauffée par le profil) : chaque série lit sur le SSD les experts de ses propres jetons, comme
une vraie génération (`mesures/verification-flashnext-rapide-cache-neuf-20261207.json`).

| k jetons par passe | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| ms par passe | 91,3 | 123,1 | 150,9 | 187,6 | 215,2 |
| coût relatif | 1 | **1,35** | **1,65** | 2,06 | 2,36 |
| ms par jeton gardé | 91,3 | 61,5 | 50,3 | 46,9 | 43,0 |

Même mesure sans remettre le cache à neuf (les experts des jetons rejoués déjà en cache) : 1 / 1,20 / 1,47 / 1,73 / 1,96
(`mesures/verification-flashnext-rapide-20261207.json`) ; c'est le plancher si toutes les lectures étaient évitées. Les
lectures sur le SSD sont l'union des experts des k jetons : rejetés, les jetons d'un brouillon coûtent leurs lectures
pour rien.

Ce que le MTP rapporterait (estimation à partir de ces coûts) : une passe de vérification de n + 1 jetons, plus n jetons
de brouillon par la tête MTP (une couche QSA, un MoE de 512 experts et la tête de sortie : ≈ 6 ms par jeton, ≈ 7 % d'un
jeton du modèle), plus les lectures perdues des jetons refusés. Avec p la probabilité d'accepter chaque jeton du
brouillon (les têtes MTP de Qwen : ≈ 0,7 à 0,85 sur du texte, plus sur du code ou des appels d'outils) :

| Brouillon | p = 0,6 | p = 0,7 | p = 0,8 | p = 0,9 |
|---|---|---|---|---|
| n = 1 (passe de 2) | × 1,13 | × 1,20 | × 1,27 | × 1,34 |
| n = 2 (passe de 3) | × 1,10 | × 1,23 | × 1,37 | × 1,52 |
| n = 3 (passe de 4) | × 0,97 | × 1,12 | × 1,31 | × 1,53 |

(gain = (1 + p + … + pⁿ) / (coût de la passe de n + 1 + n × 0,066) ; avant les lectures perdues des refus, qui
retirent encore ≈ 0,03 à 0,05.) Le MTP rapporterait donc **≈ 15 à 30 % sur Flash-Next**, pas × 1,5 à 2 comme sur le
27B dense (où vérifier 2 jetons coûte 1,04 fois un seul, § lot O3a de `multiplateforme.md`) : ici chaque jeton de plus
lit ses propres experts (10 par couche, 52 lus sur le SSD par jeton en rapide). Le réglage automatique de
`speculation.py` choisirait n = 1 ou 2. Fichier à télécharger si on le fait (dépôt
`SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF`, rien n'a été téléchargé) : `mtp-q2_0.gguf`, 889 Mo (couche MTP
au format de Strata : noms HF, normes brutes, experts Q2_0 ; `blocs.md` § 5.3) ; il existe aussi en Q4_0 (2,2 Go) et
Q8_0 (4,1 Go), trop gros pour le gain attendu. Coût en mémoire : ≈ 0,85 Gio de plus (ses 512 experts gardés en
mémoire), à prendre sur l'arène des experts (≈ − 6 % de places en rapide, − 13 % en econome), ce qui mange une partie du
gain en econome. Écrire la tête (attention QSA et MoE de la couche MTP, vérification et retour d'état des états GDN et
QSA comme `qwen35.verifier` / `retenir`) est un lot à part entière.

### 9.5 Qwen3.8 27B (qwen35) : contexte, MTP, consignes

Lancé comme Lumen le lance (`--memoire econome`, le réglage de l'utilisateur ; `--contexte auto`, sans `--mtp`).

- Contexte : 32 768. Le modèle dense occupe déjà 18,6 Gio au départ ; à 68 Kio par jeton, la place restante ne tient
  que ≈ 21 000 jetons doublés : le moteur garde l'ancien défaut. Pour aller plus loin il faudrait un cache K/V en q8_0
  (34 Kio par jeton, même vitesse mesurée au lot O3a, mais des nombres un peu différents : textes non garantis
  identiques), non activé. Le budget des instantanés en octets (une conversation pleine, ≈ 2,3 Gio) évite désormais
  que 4 instantanés d'une longue conversation restent en mémoire (avant : jusqu'à ≈ 9 Gio, et le Mac échangeait).
- Long prompt (`mesures/aiguille-27b-econome-30k-20261207.json`) : 30 147 jetons lus en 201 s (150 jetons/s), le
  fait caché retrouvé (« 7419-QX-58 »). Mais l'empreinte monte à 24,45 Gio (limite de la puce 24,96) et le Mac a
  échangé 4,5 Go de plus sur le disque : à 32 768 jetons, le 27B est au bord de la mémoire d'un Mac de 32 Go, comme
  avec l'ancien moteur. À garder en tête (cache K/V en q8_0, ou moins de contexte en econome).
- MTP : actif dans Lumen (/props → `lumen_mtp` : disponible, actif, 1 couche, brouillon automatique de 1 à 4 jetons).
  Mêmes questions, mode déterministe, avec le brouillon que demande Lumen puis sans (`draft_num_predict` 0) ;
  `mesures/mtp-27b-econome-20261207.json` :

  | Test | Sans MTP | Avec MTP | Gain | Textes |
  |---|---|---|---|---|
  | court (131 jetons) | 6,95 jetons/s | 12,77 | × 1,84 | identiques |
  | histoire (200) | 6,89 | 10,02 | × 1,45 | identiques |
  | code (200) | 7,04 | 13,79 | × 1,96 | identiques |

  Acceptation du brouillon : 51 à 88 % sur ces tests, 65 à 94 % sur les réponses courtes aux requêtes de Lumen.

- Consignes de Lumen (mêmes 3 307 jetons) : le socle en mémoire marche aussi pour qwen35 ; nouvelle conversation
  **19,1 s → 1,3 à 1,5 s**, tours suivants 1,9 à 2,1 s (`mesures/premier-mot-27b-econome-20261207.json`). Pas encore de
  socle sur le disque pour qwen35 (exporter_etat n'est écrit que pour qwen4exp) : après un redémarrage, la première
  nouvelle conversation relit ses consignes.

## 10. Décembre 2026 (suite) : Flash-Next plus rapide en écrivant (MTP et lecture d'avance)

Demande : « comment le rendre plus rapide ça : réflexion s'écrit à la même vitesse », puis « vasy lance 1 + 2 ». Deux
chantiers cumulés, **sans changer un seul jeton** en mode déterministe. Outils : `outils/mesure_opti.py vitesse` et
`exactitude`. Machine : M5, 32 Go, SSD libre (téléchargement de Qwen4 fini), aucun autre modèle chargé ; **sur
batterie** pendant tous les bancs (AlDente l'avait fait passer sur batterie à 17 h 06) : mêmes conditions pour tous les
réglages, mais des valeurs absolues un peu plus basses que sur secteur.

### 10.1 Vérification exacte d'un brouillon (`lignes_exactes.py`, `modele.Modele.verifier` / `retenir`)

Le MTP vérifie n + 1 jetons en une passe. Pour que le texte ne change pas, chaque ligne de cette passe doit valoir AU BIT
PRÈS la passe d'un jeton seul. Ce n'était pas le cas : MLX calcule une ligne seule par ses noyaux « gemv » (matmul) et
« qmv_fast » / « qmv » (quantized_matmul), et plusieurs lignes par d'autres (gemm, qmv_wide), qui somment dans un autre
ordre (écarts de 1e-7 à 4e-3 mesurés sur les hyper-connexions, l'indexeur, les Q8_0, Q4_K…) ; refaire la passe d'un
jeton pour chaque ligne relirait les poids n + 1 fois (≈ 2,2 Go par ligne de plus : 28 ms au lieu de 15 pour 2 lignes).

- `lignes_exactes.gemv` et `qmv` : les T lignes en UN lancement, chacune par le noyau d'une ligne de MLX — les gabarits
  `GEMVKernel` (gemv.h), `qmv_fast_impl` et `qmv_impl` (quantized.h), **lus dans les en-têtes de la version de MLX
  installée** (jamais recopiés), seule la grille change. Réglages de MLX pour une ligne retrouvés par comparaison au bit
  près (BM, BN, SM, SN, TM, TN selon N et K ; qmv_fast si K % 512 = 0). Auto-contrôle au chargement (`disponible()`) :
  si une autre version de MLX répartissait autrement, le MTP est coupé, avec la raison.
- Mode exact (`lignes_exactes.mode_exact`) pendant `verifier` : `poids.Lineaire`, les mélanges des hyper-connexions
  (mêmes graphes compilés, seuls les produits changent), l'indexeur en float32, la porte de l'expert partagé ; attention
  QSA ligne après ligne (mêmes noyaux, mêmes tranches du cache, clés de blocs mises à jour comme jeton après jeton) ;
  PLE jeton après jeton. Le reste (normes, RoPE, softmax, routeurs, noyaux des experts, récurrence GDN, nos GEMV sur les
  blocs GGUF) donne déjà les mêmes nombres ligne par ligne (vérifié).
- `retenir(etat, n)` : récurrence GDN refaite sur les n premiers jetons à partir de l'état d'avant (`gdn.reprendre`),
  longueurs des caches QSA ramenées, état PLE gardé après le n-ième jeton, tête MTP prévenue.
- Preuve (`mesures/exactitude-verification-flashnext-20261207.json`, econome) : 60 jetons écrits un par un, relus par
  passes de 2 à 5 jetons (10 motifs de jetons gardés) : **83/83 lignes de logits identiques au bit près, contexte court
  et long (3 325 jetons : indexeur clairsemé)**, et le jeton suivant identique après chaque `retenir`. Miniature :
  `tests/test_vitesse_flashnext.py` (créneau puce).
- Coût (cache d'experts chaud, rapide) : vérifier 2 / 3 / 4 / 5 jetons = 1,17 / 1,38 / 1,63 / 1,93 fois un jeton (58 ms),
  comme le chemin à plusieurs lignes de MLX (1,19 / 1,38 / 1,59 / 1,83) : l'exactitude ne coûte rien.

### 10.2 Tête MTP (`architectures/qwen4exp_mtp.py`)

`mtp-q2_0.gguf` (889 Mo, format de Strata : noms HF, normes brutes « 1 + w », experts gate_up fusionnés) est rattaché
par le catalogue (champ `mtp` de `--lister`, comme le mmproj). Un fichier « -mtp » ne compte plus comme un modèle : il
avait détaché le mmproj de Flash-Next. Une couche au format qwen4exp : `fc_hidden · rms(R) + fc_embedding · rms(e)`,
QSA et MoE du modèle (blocs/qsa, blocs/moe), cache K/V propre (dans `modele.Etat.mtp`, copié avec les instantanés,
écrit sur le disque avec les socles), 512 experts en mémoire, sortie par son mixeur puis `output.weight` du modèle.
Une étape de brouillon coûte ≈ 6,5 ms (dont 3,7 ms de lecture de la tête de sortie Q5_K).

- Norme de R **flux par flux** (llama.cpp) plutôt que sur les 10 240 valeurs (vLLM) : premier jeton accepté 80,5 % au
  lieu de 76,0 % (441 positions, maths / histoire / code) ; pas 2 et 3 : 78 et 83 %. Position RoPE i ou i + 1 : pareil.
- Mémoire : 0,83 Gio, pris sur l'arène des experts de chaque mode (`Modele(reserve_gio)`) : econome 6,5 → 5,67 Gio,
  rapide 14 → 13,17 ; empreinte mesurée 12,1-12,7 Gio en econome (12,1-12,5 avant), 19,6-20,3 en rapide (19,4-20,2).
- Réglage du brouillon (`speculation.Reglage`, commun avec le 27B), deux corrections : acceptation suivie **position
  par position** (elle baisse avec la position ; une α commune faisait prendre 4 jetons là où 2 payaient le mieux), et
  temps **remesurés à chaque requête** (`debut_requete`) et jeton seul remesuré tous les 64 tours. Des temps mesurés
  à cache froid, gardés tels quels, faisaient choisir de mauvaises tailles : premier banc à 13,5 / 14,3 jetons/s en
  rapide (« code » plus lent qu'avant), 16,9 / 16,5 après la correction, et toutes les questions plus rapides.

### 10.3 Lecture d'avance des experts de la couche suivante (`lecture_avance.py`, `cache_experts.anticiper`)

À la lecture du routeur de la couche l, le moteur lit aussi le routeur de l + 1 appliqué à l'entrée du MoE de l (même
attente, ≈ 25 µs) ; ses 8 premiers choix absents du cache (au plus 4 par jeton et par couche) sont lus EN FOND (4 fils à
part) pendant que la puce calcule les experts de l et l'attention de l + 1, dans des **places réservées hors du LRU** (24
par classe) : un expert lu d'avance et jamais demandé n'évince rien. Une demande qui le trouve attend la fin de sa lecture
(les lectures pas commencées passent dans ses lectures urgentes) ; il entre alors dans le cache. Jamais dans les zones
tampon d'un long prompt : un premier essai le permettait, une place se retrouvait à deux endroits après un long prompt et
les textes changeaient (83/83 lignes différentes en contexte long) ; corrigé, test `test_jamais_deux_fois_la_meme_place`.
Réglage automatique : pause de 64 jetons si moins de 20 % des lectures d'avance servent. `LUMEN_LECTURE_AVANCE=0` la coupe.

Prédiction (diagnostic, rapide, 120 jetons, 1,1 défaut par couche) : 8 premiers choix → 1,25 lecture par couche, 39 %
servent, 44 % des défauts évités ; 4 → 0,46, 53 %, 22 % ; 10 → 1,8, 33 %, 52 %. Grille (econome) : 8 / 4 le meilleur.
Sur PC (RTX 5080), la même idée lisait à travers le LRU et était plus lente (11 à 14 % servaient) : coupée par défaut.

### 10.4 Vitesse (jetons/s, 320 jetons, réflexion comprise, déterministe ; `mesures/vitesse-flashnext-*-20261207.json`)

Quatre requêtes : maths (réflexion), histoire, code, agent (vraie requête de Lumen, mode Agent + Web, 3 300 jetons de
consignes et d'outils). « avant » et « avance » : moteur sans tête MTP (arène entière) ; « mtp » et « les deux » : tête
chargée. Cache neuf (arène remise à son état du démarrage) puis chaud (même requête relancée).

| Rapide | maths | histoire | code | agent | **moyenne** |
|---|---|---|---|---|---|
| avant (neuf / chaud) | 11,94 / 12,13 | 10,36 / 11,39 | 12,08 / 13,57 | 12,31 / 12,85 | **11,67 / 12,48** |
| MTP seul | 19,92 / 20,08 | 16,12 / 15,93 | 15,89 / 16,07 | 15,47 / 14,01 | **16,85 / 16,52** |
| lecture d'avance seule | 12,91 / 12,72 | 13,47 / 12,96 | 13,14 / 13,19 | 13,18 / 13,17 | **13,18 / 13,01** |
| **les deux** | 20,44 / 20,45 | 17,69 / 17,61 | 16,78 / 16,74 | 14,90 / 14,96 | **17,45 / 17,44** (+50 % / +40 %) |

| Econome | maths | histoire | code | agent | **moyenne** |
|---|---|---|---|---|---|
| avant (neuf / chaud) | 10,09 / 10,17 | 10,10 / 10,08 | 9,98 / 9,98 | 9,72 / 9,72 | **9,97 / 9,99** |
| MTP seul | 12,73 / 12,84 | 11,96 / 12,05 | 10,90 / 10,60 | 11,01 / 11,05 | **11,65 / 11,63** |
| lecture d'avance seule | 10,93 / 10,91 | 10,96 / 10,96 | 10,95 / 10,93 | 10,57 / 10,58 | **10,85 / 10,85** |
| **les deux** | 12,17 / 12,57 | 13,23 / 12,10 | 12,54 / 12,52 | 10,73 / 12,27 | **12,17 / 12,37** (+22 % / +24 %) |

- Acceptation du brouillon : 51 à 86 % (rapide), 57 à 88 % (econome).
- Lecture d'avance : 24 à 38 % des lectures servent en rapide (14 à 33 % des défauts évités), 39 à 53 % en econome
  (20 à 34 % évités) ; elle compte plus avec le MTP (une vérification lit les experts de 2 à 3 jetons).
- Experts lus sur le SSD par jeton : rapide 48-110 avant, 59-127 avec MTP (les jetons refusés lisent leurs experts pour
  rien) ; econome 126-197, 149-231.
- **Textes : 16/16 groupes identiques** (4 requêtes × cache neuf / chaud × 2 modes ; dans chaque groupe les 4 réglages,
  y compris entre le moteur sans tête et le moteur avec tête : `outils/mesure_opti.py vitesse --comparer`).

### 10.5 Ce qui reste

- Chemin PC (`qwen4exp_f.py`, F-ggml) : ni tête MTP ni vérification exacte. Il faudrait la tête écrite contre F, une
  vérification au bit près des noyaux de ggml à plusieurs lignes (CPU et CUDA : à vérifier un par un, sans machine ici)
  et le retour arrière des états GDN et QSA de qwen4exp_f ; un lot à part entière. Sa lecture d'avance existe
  (`LUMEN_GGML_ANTICIPES`), coupée par défaut : elle passait par le LRU (à refaire avec des places réservées, comme ici).
- La tête de sortie (437 Mo) domine une étape de brouillon : une copie 2 bits pour les candidats (comme `argmax_tete`
  du 27B) en retirerait ≈ 3 ms, contre ≈ 200 Mo de mémoire.
- Un jeton refusé lit ses experts pour rien (+10 à +20 % de lectures) : les ranger au bout froid du LRU limiterait ce
  qu'ils évincent.

## 11. Décembre 2026 : qwen4exp générique (Qwen4-35B-A3B)

Demande du coordinateur : lire aussi **Qwen4-35B-A3B** (Unsloth, UD-Q6_K_XL, deux morceaux dont la table n-gram de
21,8 Go, `mmproj-BF16.gguf`), même architecture GGUF « qwen4exp » : largeur 2048, 40 couches (+ une couche MTP « nextn »
au format de llama.cpp, blk.40), 256 experts dont 8 (Q6_K, 3 × 860 160 o = 2,58 Mo par expert, 24,6 Gio en tout),
16 têtes q, GDN de 16 têtes k et 32 têtes v, hyper-connexions de rang 256, partie dense de 2,38 Gio (Q8_0 surtout).

Ce qui a changé (les dimensions par tête restent figées : 256 pour l'attention, 128 pour le GDN et l'indexeur) :
- `catalogue.DIMENSIONS` ne garde que ces dimensions par tête ; largeur, couches, experts, têtes et rang viennent de
  l'en-tête (`FLASH_NEXT` garde celles de Flash-Next pour les miniatures des tests) ; `attention.recurrent_layers`
  donne le type de chaque couche ; tenseurs fusionnés acceptés (`FUSIONS`).
- `blocs/gdn.py` : nombre de têtes k et v en paramètres des noyaux (lus dans les poids) ; `blocs/qsa.py` : têtes q lues
  dans la forme de attn_q ; `blocs/ple.py` : largeur de l'état ; `blocs/hyper.py` : vérification exacte aussi pour des
  projections affines (Q8_0).
- `poids._defusionner` : `hc_*_down_inject` = [down | inject], `attn_qkv_gate` = [q | k | v | porte],
  `ssm_beta_alpha` = [β | α] (`Lineaire.lignes`, `colonnes`).
- Tokeniseur : pré-découpage « qwen4 » = celui de qwen35 (même vocabulaire de 248 320).
- Tête MTP : `TeteMTPQwen4Exp.couche_nextn` lit aussi la couche nextn du GGUF (eh_proj = [fc_embedding | fc_hidden],
  mixeur hc_head_*, experts Q8_0 en mémoire, 0,9 Gio pris sur l'arène).

Premier essai (econome, sur batterie) : chargé en 2,4 s, arène 7,5 Gio, empreinte 11,3 Gio ; « Quelle est la capitale
de la France ? » → « La capitale de la France est Paris. », 19,7 jetons/s (réponse courte, cache froid). Flash-Next
après ces changements : mêmes textes au jeton près (maths et code, avant et les deux).

## 12. Décembre 2026 : Flash-Next dans Lumen, aussi vite qu'au banc (arène élastique réglée sur l'usage réel)

Constat (journal de Lumen du 08/12/2026, 55 réponses, econome) : 8,6 jetons/s en moyenne, pas mieux qu'avant le MTP et la
lecture d'avance (§ 10 : 12,17 au banc), et une première lecture de prompt de 108 s (7 218 jetons).

### 12.1 Causes

- **Va-et-vient de l'arène.** Le moteur ne reçoit jamais le `num_ctx` de Lumen (`agent/strata.ts`, `toOpenAI`, ne le
  transmet pas ; le contexte du moteur est fixé au démarrage par `--contexte auto`). Ce qui alternait, c'est
  `max_tokens` : le préchauffage (`src/chat.ts` `prewarm`, 700 ms après la frappe, et `preparerALOuverture`) envoie
  `num_predict: 1` → `max_tokens: 1` ; la vraie requête (et le résumé de `summarize`) n'en envoie pas, et le serveur
  prend alors tout le reste du contexte (`serveur.completer`). Le générateur réservait `prompt + max_tokens` : 7 316
  jetons pour le préchauffage, 49 152 pour la réponse ; l'arène des experts passait de 5,672 à 3,25 Gio (0,7 à 1,0 s),
  puis revenait à 5,672 au préchauffage suivant (0,8 à 1,1 s) : deux redimensionnements par message, chacun relisant
  sur le SSD les experts gardés, et toutes les réponses écrites avec 43 % de cache en moins, pour des conversations de
  7 000 à 27 000 jetons. Les titres (calculés dans l'interface), la mémoire (outils de la même requête) et la réflexion
  automatique (choix du niveau) n'envoient aucune requête à part. Le banc du § 10 ne voyait rien de tout cela : il
  donne `max_tokens` (320) et n'active pas l'arène élastique.
- **Zones tampon perdues.** Une arène n'avait ses deux zones tampon (lecture des longs prompts couche par couche, en
  fond) qu'à partir de deux fois leur taille : 4,44 Gio pour IQ3_XXS. Réduite à 4,25 Gio ou moins, l'arène d'econome
  les perdait, et tout prompt de plus de 256 jetons était lu « à la demande », sans lecture en fond : 75 à 80 jetons/s au
  lieu de 150 à 180 (7 218 jetons en 108 s dans le journal ; 5 764 en 76,7 s et 11 867 en 152,8 s dans la séance
  rejouée ; les mêmes 5 764 jetons en 34,8 s avec les zones).
- **Socle absent au premier message.** Les sources du moteur avaient changé (fusion de 10 h 11, MTP) : la signature
  (taille et DATE de chaque `.py`) invalidait tous les socles écrits avant ; et le disque n'en gardait que deux
  (512 Mio, ≈ 250 Mo par socle de 3 800 jetons avec le cache de la tête MTP) pour plusieurs jeux de consignes. Le
  premier message (une conversation existante de 7 218 jetons) relisait donc tout, par le chemin lent.
- **Préchauffage perdu après une relecture.** Le générateur ne garde que deux points d'une lecture : la fin des
  consignes et le début de la réponse. Le préchauffage de Lumen finit par un message VIDE de l'utilisateur : quand il
  relit toute une conversation (son instantané évincé : econome n'en garde que 2, une autre conversation les a pris),
  le point utile (juste avant ce message vide) n'était pas gardé, et la vraie requête repartait de la fin des
  consignes : 117 s de préchauffage, puis 235 s de relecture dans la séance rejouée.

### 12.2 Ce qui a changé

- `contexte.reservation` : une requête réserve son prompt et UN bloc de réponse (`BLOC` = 4 096 jetons), arrondi au
  bloc ; le générateur ajoute un bloc chaque fois que la réponse arrive au bout (entre deux jetons, l'arène ne fait
  alors que de la place). Préchauffage et réponse réservent la même place, à un bloc près.
- `contexte.arene_cible` (appelé par `Modele.preparer_contexte`) : l'arène ne rétrécit que si la conversation
  réellement occupée (état, instantanés et socles à leurs vrais octets, instantané du prompt) ne tient plus sous le
  plafond du mode ; alors avec la place de 8 192 jetons de plus (pas une réduction par tour) ; elle ne regrandit qu'au
  début d'une requête, pour 1 Gio de plus ou pour revenir à sa taille nominale, et jamais au-delà de ce que permettrait
  la reprise de la plus longue conversation gardée en mémoire (pas de va-et-vient entre une longue conversation et une
  courte). Les transitoires d'un long prompt (`LECTURE`, 1,5 Gio) ne comptent que pour un segment de plus de 256
  jetons dans une conversation de plus de 32 768.
- `Modele.plancher_arene` : jamais sous ce qu'il faut pour garder les zones ; `ExpertsEnCache` garde ses zones dès
  2,5 fois la taille d'une zone (2,78 Gio pour IQ3_XXS, sous le plancher d'econome de 2,84 Gio) ; à côté des zones,
  les 16 places minimales de chaque classe ne font plus dépasser le budget d'une petite arène.
- `ExpertsEnCache.redimensionner` : les plus récents vont dans les places du cache lui-même (avant : dans celles des
  zones prêtées, qu'un long prompt reprend aussitôt) ; ceux qu'une réduction fait sortir sont retenus et reviennent
  en premier, en fond, quand l'arène regrandit.
- Socles : signature des sources sur leur CONTENU (une réécriture sans changement ne les invalide plus) ; 1 Gio sur le
  disque (4 socles).
- `generateur.generer` : si le dernier message est vide (≤ `MESSAGE_VIDE` jetons), la frontière d'avant lui est
  gardée aussi ; la vraie requête reprend là.

### 12.3 Mesures : une séance de Lumen rejouée (`outils/mesure_opti.py seance`, 08/12/2026, sur secteur)

Le serveur est lancé comme Lumen le lance (`--memoire`, `--contexte auto`, tête MTP, vision), puis reçoit ce que Lumen
envoie vraiment : préchauffage à l'ouverture et pendant la frappe (`max_tokens` 1, sans flux), requêtes en flux SANS
`max_tokens`, étapes de l'agent après chaque appel d'outil (vraie requête Agent + Web de 3 279 jetons ; résultats
d'outils fixes : 5 résultats de recherche, « page » de 14 000 caractères), deux conversations (A, puis B, puis retour à
A), puis un redémarrage et une nouvelle conversation (socle relu sur le disque). Mode déterministe, réflexion
« medium » sauf pour la salutation. Code d'origine (`git archive` de ae8b458) et nouveau code lancés à tour de rôle,
aucun autre modèle chargé ; le Mac échangeait déjà 2 à 8 Go sur le disque (applications ouvertes).
Fichiers : `mesures/seance-flashnext-*-20261208.json`.

| | econome avant | econome après | rapide avant | rapide après |
|---|---|---|---|---|
| Jetons/s (moyenne pondérée des réponses) | 9,27 | **11,99** (+29 %) | 13,25 | **15,45** (+17 %) |
| Redimensionnements de l'arène (temps) | 14 (12,0 s) | **1** (0,9 s) | 14 (28,4 s) | **4** (9,3 s) |
| Arène pendant les réponses | 3 à 4 Gio (5,672 au préchauffage) | 5,672, puis 5 Gio à 17 000 jetons | 7,25 à 10 Gio (13,172 au préchauffage) | 13,172, puis 11 à 12,25 Gio |
| Lecture des prompts, en tout | 681 s | **223 s** | 312 s | **208 s** |
| Premier mot d'un message (conversation reprise) | 3,3 à 5,0 s | **2,9 à 3,6 s** | 2,9 à 5,6 s | **2,2 à 5,2 s** |
| Retour à A après B (instantané évincé) : préchauffage, puis requête | 117 s puis **235 s** | 74 s puis **3,9 s** | 76 s puis **71 s** | 70 s puis **4,9 s** |
| 5 764 jetons d'outil lus (étape 2 de la recherche) | 76,7 s (arène 3,75 Gio, sans zones) | **34,8 s** | 34,3 s | 32,3 s |
| Empreinte maximale relevée | 17,9 Gio | 17,3 Gio | 25,0 Gio | 24,7 Gio |
| Échange sur le disque pendant la séance | + 1,5 Go | + 0 | + 2,4 Go | + 0,4 Go |

Textes : en **rapide**, 10 réponses sur 11 identiques au code d'origine ; en **econome**, identiques jusqu'à la première
lecture d'un long résultat d'outil, que l'ancien code lisait « à la demande » (arène réduite sans zones) et le nouveau
couche par couche : deux calculs différents du MoE, une réponse de 158 jetons au lieu de 464, et la suite de la
conversation diverge. Contrôle : le code d'origine avec l'arène jamais redimensionnée (donc avec ses zones) donne au
nouveau code **10 réponses sur 11 identiques** au jeton près, y compris ces 158 jetons. La seule réponse différente,
dans les deux modes, est le retour à A : le nouveau code reprend l'état gardé par le préchauffage au lieu de relire
13 600 jetons ; le prompt est donc lu en deux morceaux au lieu d'un, et une quasi-égalité bascule au 10e caractère de
la réflexion (même phénomène qu'entre deux découpages du prompt, § 9.3 ; 215 jetons au lieu de 214, même sens).

### 12.4 Ce qui reste

- Résumés et allègements de Lumen (`src/chat.ts`, `tooLong` et `fit`) : ils réécrivent la conversation, qui est
  relue presque entière (journal du 08/12/2026 : 20 456 jetons en 227 s, puis 19 443 en 210 s, vers 27 000 jetons).
  Le seuil compte les jetons à l'estimation (≈ 25 % de trop) ; à revoir côté interface.
- Conversation existante après un redémarrage : seules les consignes ont un socle sur le disque ; l'historique est
  relu (le premier message du 08/12/2026 : 3 400 jetons d'historique, ≈ 20 s avec les zones). Garder aussi sur le
  disque le dernier instantané de la conversation ouverte réglerait ce cas.
- Un redimensionnement relit encore sur le SSD les experts gardés (0,9 s en econome, ≈ 2 s en rapide) : une arène en
  plusieurs morceaux, ou allouée sans copie (`mx.asarray(…, copy=False)` sur une projection mémoire dont on rend la
  fin), l'éviterait ; ils sont désormais rares.
- Empreinte maximale pendant la lecture d'un long résultat d'outil : 17 Gio en econome (plafond 15,2), 24,3 à 25 Gio
  en rapide (limite de la puce 24,96), avant comme après ces changements : `LECTURE` n'est réservé qu'au-delà de
  32 768 jetons. À mesurer finement (relevé toutes les 2 s) avant de le réserver plus tôt.

## 13. Décembre 2026 : petits ajouts au-dessus d'une longue conversation (lecture des prompts, branche opti-prefill)

Constat (journal de Lumen du 11/12/2026, Flash-Next IQ3_XXS, econome, tête MTP, mode Agent, conversations de 5 000 à
17 000 jetons) : chaque étape de l'agent relit quelques dizaines à quelques centaines de jetons (son appel d'outil, le
résultat, le début de sa réponse) au-dessus d'une conversation reprise, et cela coûtait plus que d'écrire : 101 jetons
neufs lus en 7,5 s, 822 en 16,6 s, 889 en 21,5 s ; un prompt neuf de 4 410 jetons en 75,7 s.

### 13.1 Causes (mesurées)

Profil dans le processus (`modele.Modele`, econome, tête MTP, cache d'experts remis à son état du démarrage avant chaque
ajout ; texte : la doc du moteur au-dessus des consignes de Lumen) :

| Ajout | 5 000 | 10 000 | 15 000 | Où part le temps (10 000) |
|---|---|---|---|---|
| 5 jetons | 0,43 s | 0,40 s | 0,46 s | 1 045 experts lus (chemin de génération) |
| 100 jetons | 3,81 s | 3,35 s | 3,48 s | lectures synchrones de l'union 2,1 s (7 843 experts, 13,7 Go), experts par paires 1,2 s |
| 500 jetons | 7,43 s | 7,68 s | 8,01 s | experts 4,5 s, attention et partie dense 1,7 s ; 23 362 experts lus (TOUS les absents) |
| 800 jetons | 10,95 s | 10,19 s | 11,22 s | experts 6,9 s (union déquantifiée en float16), attention 2,3 s |
| 5 000 jetons | — | 30,9 s | 33,5 s | experts 17,7 s, attention et partie dense 11,7 s |

- **Le calcul des experts** dominait, pas le SSD : de 9 à 5 120 paires (jeton, expert), le noyau de génération décode
  l'expert UNE FOIS PAR JETON qui le choisit (500 jetons : 5 000 décodages par couche pour une union de 300 experts) ;
  au-delà, l'union était déquantifiée en float16 (≈ 3,9 Go écrits puis relus par couche).
- **Lectures** : au-delà de 256 jetons, chaque couche lisait TOUS ses experts absents (≈ 470 sur 512 en econome, 40 Go
  et ≈ 6 s de SSD par passe), quel que soit le nombre de jetons (l'union de 500 jetons : ≈ 300 par couche) ; en deçà,
  l'union « à la demande », sans recouvrement (100 jetons : 2,1 s d'attente).
- **Plusieurs passes par ajout** : le générateur coupait la lecture à chaque point de sauvegarde (première frontière
  après la reprise, début de la réponse, avant un dernier message vide) ; un ajout de l'agent (appel d'outil | résultat |
  début de réponse) se lisait en 2 ou 3 passes, chacune relisant ses experts sur le SSD (les experts d'une passe,
  rangés au bout froid du cache, étaient évincés par la suivante).
- Le « coût fixe » d'un tout petit ajout (≈ 10 jetons : le préchauffage de Lumen) n'est que de 0,4 à 0,5 s dans le
  serveur rejoué (banc ci-dessous, deux passes de 5 jetons par le chemin de génération) ; les 1,4 à 2,5 s du journal
  n'ont pas été reproduits (état du cache d'experts après une longue réponse, redimensionnement de l'arène ?).

### 13.2 Ce qui a changé

- **Experts d'un segment calculés par tuiles** (`noyaux.moe_tuiles`). Les paires (jeton, expert) sont triées par
  expert ; une tuile = un expert et jusqu'à BN de ses jetons. Un groupe de 128 fils calcule BM = 512 / BN lignes de la
  tuile : à chaque pas de BK = 2 048 / BM colonnes, chaque fil décode UN morceau de 16 poids avec le chargeur du format
  (le même que les GEMV et le noyau de génération) dans la mémoire du groupe, rangé colonne par colonne (rangés ligne
  par ligne, 16 fils voisins écrivaient dans le même banc), les jetons de la tuile y sont copiés, puis les 4 groupes
  SIMD multiplient par matrices 8 × 8 en float32 (`simdgroup_float8x8`), avec deux accumulateurs NOMMÉS chacun (des
  tableaux de matrices finissaient en mémoire privée : 5 à 7 fois plus lent). gate, up et SwiGLU dans un noyau, down
  pondéré dans un autre, puis la somme des k sorties de chaque jeton par un petit noyau (sans recopier les paires dans
  l'ordre des jetons : 420 Mo pour 4 096 jetons). Écart avec le noyau par paires : 1e-6 (sommes dans un autre ordre).
  Mesure sur une vraie couche (IQ2_XS / IQ4_NL, 512 experts) : 500 jetons 92,7 → 36,7 ms, 800 jetons 153,6 → 53,3 ms,
  2 000 jetons 104,7 ms. BN = 8 jusqu'à 32 jetons par expert en moyenne, 16 au-delà ; 32 n'est jamais plus rapide (32 Kio
  de mémoire par groupe), et des tuiles en float16 non plus (4 096 jetons : 222 ms contre 202 ; paramètre `demi`, coupé).
- **Lecture par l'union des experts choisis, prédite une couche d'avance** (`Modele._couches_generiques`). Pour les
  experts autres que Q2_0 (IQ3_XXS…), tout segment de plus de PETIT = 16 jetons est lu couche par couche : l'attention
  de la couche l pour tous ses jetons, le routeur sur tous à la fois (l'union de la couche), et le routeur de la couche
  l + 1 appliqué à la même entrée, dont les PREDITS = 10 premiers choix par jeton prédisent l'union suivante, lancée EN
  FOND (les experts choisis par le plus de jetons d'abord) pendant le calcul des experts de l et l'attention de l + 1 ;
  les experts qu'elle a manqués sont lus en urgence, les prédits inutiles annulés s'ils ne sont pas commencés. Prédiction
  mesurée (10 000 jetons de contexte) : 100 jetons → 6 238 utiles, 1 895 manqués, 1 789 inutiles ; 800 jetons → 13 538,
  1 740, 2 065. Au-delà de SEUIL_TOUT = 2 048 jetons l'union approche 512 : tous les absents de l + 1, dès le début de la
  couche l, comme avant.
  - Jusqu'à SEUIL_ZONES = 512 jetons, l'union est lue DANS le cache (`ExpertsEnCache.lancer_cache`, `places_cache`) :
    protégée le temps de sa couche (au bout chaud, puis au bout froid une fois la couche calculée : rangés tout de suite
    au bout froid, chaque recherche de place les sautait tous, 1 à 2 s de Python pour 500 jetons) ; les zones tampon
    restent prêtées au cache (les reprendre oubliait ≈ 1 200 experts, un tiers du cache d'econome, à chaque étape de
    l'agent). Au-delà, dans les zones tampon (`lancer_experts`, `places_experts`), comme les longs prompts d'avant.
- **Un segment lu d'un trait, états gardés aux frontières** (`Modele.avancer_points`,
  `Architecture.points_en_une_passe`, `generateur.generer`) : une seule passe ; au passage de chaque point (fin d'un
  morceau), l'état de la couche (GDN, cache QSA, PLE) est copié (sans recopie : les tableaux de MLX sont des valeurs),
  puis la tête MTP reçoit les c premiers jetons. Les autres architectures, et le chemin PC (qwen4exp_f), gardent la
  lecture coupée (`Architecture.avancer_points` par défaut).
- **Mémoire retenue par des vues** : `em.h = R[T − 1 : T]` (tête MTP, après un long prompt) et `etat.hist = H[T:]`
  (PLE) étaient des vues qui gardaient tout R (T × 40 Kio : 671 Mio pour un morceau de 16 384 jetons ; 320 Mio mesurés
  pour 8 192) dans l'état et dans chaque instantané qui le partage ; ce sont désormais des copies (× 1 : mêmes bits).
  L'appelant de la lecture couche par couche ne garde plus non plus l'entrée de la couche 0 pendant toute la passe.

### 13.3 Mesures : le serveur lancé comme Lumen (`outils/mesure_opti.py ajouts`, 11/12/2026, sur secteur)

Serveur du code d'origine (`git archive` de ba32d2c) puis du nouveau, chacun lancé comme Lumen le lance (`--memoire
econome`, `--contexte auto`, tête MTP, vision), aucun autre modèle chargé, mode déterministe, réflexion « medium » ; la
vraie requête Agent + Web de Lumen (3 269 jetons de consignes et d'outils), puis une conversation d'agent qui grandit :
appels `web_fetch` et leurs résultats (la doc du moteur, jamais deux fois le même texte), le préchauffage de Lumen
(historique + message vide, `max_tokens` 1), des étapes d'agent à ≈ 100, 500 et 800 jetons neufs, des écritures de
≈ 210 jetons. Le Mac échangeait déjà 11 à 14 Go sur le disque (autres applications). Lecture du prompt (« lu en »,
journal du moteur), avant → après :

| Jetons neufs | à ≈ 5 000 | à ≈ 10 000 | à ≈ 15 000 |
|---|---|---|---|
| 10 (préchauffage) | 0,4 → 0,5 s | 0,5 → 0,5 s | 0,5 → 0,5 s |
| ≈ 105 | 5,0 → **3,0 s** | 4,9 → **2,9-3,0 s** | 4,8 → **2,9 s** |
| ≈ 506 | 10,3 → **5,2-5,3 s** | 9,9 → **5,3-5,6 s** | 9,8 → **5,5-6,0 s** |
| ≈ 806 | 14,6 → **6,3-6,5 s** | 15,1 → **6,3-6,9 s** | 13,1 → **6,5-7,7 s** |
| 598 / 3 602 (gros résultat d'outil) | 12,7 → 5,2-5,5 s | 26,9 → 21,3-23,5 s | 26,2 → 21,6-22,3 s |

(Deux séries après : `mesures/ajouts-flashnext-apres-econome-20261211.json` et `…-apres2-…` ; avant :
`mesures/ajouts-flashnext-avant-econome-20261211.json`.)

| | avant | après |
|---|---|---|
| Prompt neuf de 4 361 jetons (aucun socle) | 35,5 s (39,2 au premier essai) | **23,8-26,1 s** |
| Écriture à 2 000 / 11 400 / 16 400 jetons (jetons/s, MTP) | 11,4 / 10,6 / 10,5 | 11,3-11,5 / 10,7-11,2 / 9,7-11,0 |
| Empreinte maximale relevée (toutes les 2 s) / depuis le lancement | 16,3 / 17,4 Gio | 17,1-18,0 / 18,7-19,0 Gio |

Pic de mémoire de MLX dans le processus (prompt neuf de 4 400 jetons, puis 800, puis 100) : 12,37 / 12,19 / 11,47 Gio
avant, 12,38 / 11,89 / 11,45 après ; l'écart de l'empreinte maximale du serveur ne vient donc pas de la lecture des
prompts : à comprendre (§ 13.4). Textes : `outils/verifier.py` contre Strata (IQ3_XXS) **95/96**, comme avant (la même
quasi-égalité « brû » / « aspir ») ; les écritures du banc suivent celles de l'ancien code sur 439, 103 et 90 caractères
(réflexion comprise) puis s'en écartent à une quasi-égalité, comme entre deux découpages du prompt (§ 9.3, § 12.3) :
experts en float32 par tuiles (avant : float16 au-delà de 5 120 paires), segments lus d'un trait.

### 13.4 Ce qui reste

- **Le SSD borne les petits ajouts** : 100 jetons neufs lisent l'union de leurs experts, ≈ 180 par couche, presque
  tous absents (le cache d'econome n'en a que 6 % : il garde les experts de la génération, pas ceux d'un texte d'outil
  nouveau) : ≈ 8 000 experts, 14 Go, 2,1 s à 6,7 Go/s. 3 fois plus vite demanderait un cache bien plus grand (mode
  rapide) ou un autre format d'experts sur le disque.
- **Prédiction de l'union** : 20 % des lectures d'un petit ajout sont manquées (lues en urgence) et autant inutiles ;
  un routeur de la couche l + 2, ou un seuil de probabilité, pourrait faire mieux (à mesurer).
- **Gros prompts** : les experts par tuiles restent le premier poste (5 000 jetons : 12,6 s), limités ni par les
  multiplications (float16 pas plus rapide) ni par le SSD ; à creuser (occupation de la puce, copie des jetons dans la
  tuile). Puis l'attention masquée au-delà de 2 051 jetons (pas de noyau fusionné pour des têtes de 256).
- **Écriture en contexte long** : ≈ 11 jetons/s en econome à 11 000-16 000 jetons, pas 12 ; l'arène rétrécit à 5 Gio
  au-delà de ≈ 16 000 jetons (instantanés et socles en mémoire), et l'acceptation du MTP baisse (57 à 65 % contre 80 %).
- Les noyaux par tuiles se compilent à leur premier usage (≈ 1 s au premier petit ajout d'une session).
- **Empreinte du serveur** : le maximum relevé pendant le banc monte de 16,3 à 17,1-18,0 Gio (le Mac échangeait 11 à
  14 Go, autres applications), alors que le pic de MLX pendant la lecture des prompts est le même ou plus bas : relever
  l'empreinte au fil de la séance (instantanés, réserve de tampons de MLX, écritures) pour trouver ce qui la fait monter.

## 14. Décembre 2026 : ne plus relire pour rien (cache sur le disque, socles prêts au chargement ; branche opti-cache)

Constat (journal de Lumen, `~/.lumen/moteur/lumen.log`) : 234 relectures depuis zéro sur 1 240 prompts et 66
démarrages du moteur ; un seul socle relu sur le disque en tout. Une relecture coûte ≈ 55 jetons/s pour un prompt neuf
(§ 13) : une conversation de 15 000 jetons reprise après une pause (le moteur s'arrête après 30 min d'inactivité)
était relue en 3 à 4 minutes, et le premier message en mode Agent après le chargement relisait ses ≈ 4 400 jetons.

### 14.1 Causes

- **Rien d'une conversation ne survivait à un arrêt** (inactivité, « Décharger », arrêt de Lumen) : seuls les socles
  (fin des consignes) étaient écrits sur le disque ; tout l'historique était relu au premier message.
- **Les socles du disque servaient rarement** : leur clé contenait le CONTENU de toutes les sources du moteur (une
  modification du serveur ou du générateur les invalidait tous) ; ils comprenaient la mémoire de l'utilisateur (un
  souvenir retenu les invalidait aussi) ; 4 fichiers seulement pour plusieurs modes ; et une fois périmés, rien ne
  les refaisait avant qu'un premier message en ait besoin.
- **Correction du code en econome** : chaque requête gardait deux instantanés (la première frontière après la reprise
  et la dernière) ; la requête de correction évinçait donc celui qu'elle venait de reprendre (2 en econome), et le
  message suivant relisait 1 875 jetons au lieu de 87 (`scripts/test-prefixe.mjs`).
- **Souvenir retenu** : le socle s'arrêtait à la fin du message système, mémoire comprise ; une nouvelle conversation
  relisait 4 749 jetons identiques (outils, consignes, consigne de la mémoire).
- **Sauts d'allègement** (`src/lib/historique.ts`, paliers) : l'historique réécrit au milieu, la conversation repartait
  des consignes (aucun état entre la fin des consignes et le début de la dernière réponse).
- **L'agent relisait sa propre réponse** : l'état à la fin d'une réponse était jeté.

### 14.2 Ce qui a changé

- **Cache sur le disque** (`lumen_moteur/cache_disque.py`, `generateur.py`) : un fichier par état (`socle-….etat`,
  `conversation-….etat` dans `~/.lumen/moteur/instantanes`) : en-tête JSON (format, genre, signature, longueur,
  description de l'état, place de chaque tableau), puis les jetons et les tableaux tels quels, chacun aligné sur 16 Kio,
  puis une marque de fin. Écrit dans un fichier caché « .….tmp », synchronisé (fsync), renommé ; un fichier tronqué
  (taille, marque de fin) ou d'une autre signature n'est jamais relu (les tronqués et les « .tmp » sont effacés au
  démarrage). Les anciens socles (`socle-*.npz`, format « socle-1 ») sont effacés.
  - **Quoi** : les socles, et l'état de chaque conversation d'où repartira sa requête suivante (le début de sa
    dernière réponse ; avant le message vide d'un préchauffage) s'il dépasse son socle de 256 jetons au moins.
  - **Quand** : en fond (fil « cache-disque »), quand le moteur est au calme : 2 s sans requête pour l'état d'une
    conversation (une boucle d'agent n'écrit donc que son dernier état), 0,5 s pour un socle ou un jalon. La copie
    d'un tableau MLX vers NumPy se fait sous le verrou du calcul (un tableau à la fois : pas de copie de tout l'état
    en mémoire), l'écriture hors de lui, par morceaux de 32 Mio ; une requête qui arrive met l'écriture en pause
    (le SSD sert aux experts). À l'arrêt (`GenerateurLumen.fermer`, appelé par `__main__` après SIGTERM), les états
    en attente sont écrits sans attendre le calme, 12 s au plus, une génération encore en cours n'est pas attendue
    plus d'une seconde (Lumen envoie SIGKILL au bout de 20 s).
  - **Relecture** : au début d'une requête, le plus long état du disque dont les jetons commencent le prompt, s'il
    épargne au moins 64 jetons de plus que la mémoire ; un état de conversation relu sert tel quel (pas de copie), un
    socle rejoint les socles en mémoire. Les tableaux relus sont ceux de la mémoire, au bit près : même texte ensuite
    (vérifié sur le vrai modèle, § 14.3).
  - **Place** : par genre, nombre de fichiers et octets, les moins récemment servis partent d'abord (date du fichier,
    remise à l'heure à chaque relecture). Conversations : `LUMEN_CACHE_CONVERSATIONS` (8 ; chacune a jusqu'à
    `LUMEN_CACHE_JALONS` = 2 fichiers de plus) et `LUMEN_CACHE_GIO` (8 Gio) ; socles : `LUMEN_CACHE_SOCLES` (8) et
    `LUMEN_CACHE_SOCLES_GIO` (2 Gio). `LUMEN_CACHE_DISQUE=0` (ou l'ancien `LUMEN_SOCLES_DISQUE=0`) : rien sur le disque.
    `/props` → `lumen_cache_disque` (fichiers, octets, lectures, écritures, états en attente).
  - **Signature** : format (`etats-3`), modèle (`signature_etat`, taille et date de chaque morceau du GGUF), sources du
    moteur qui CALCULENT les états : les modules de service (`serveur.py`, `generateur.py`, `cache_disque.py`,
    `__main__.py`, `catalogue.py`, `gabarit.py`, `tokeniseur*`, `outils_appel/`, `vision/`, `contexte.py`,
    `speculation.py`, `placement.py`, `embeddings.py`, `telechargement.py`) ne comptent plus.
  - **Chemin PC (ggml/CUDA) et autres architectures** : seul qwen4exp sur MLX exporte son état
    (`exporter_etat` / `importer_etat`) ; ailleurs, le générateur ne crée ni dossier ni fil : comme avant.
- **Jalons** (`CacheDisque._remplacer`) : le nouvel état d'une conversation remplace les anciens, sauf, par tranche de
  2 048 jetons (`LUMEN_CACHE_ESPACEMENT`), le plus long de chaque tranche d'avant la sienne (les 2 plus proches) ; un
  état qui ouvre une nouvelle tranche est écrit après 0,5 s de calme, donc aussi entre deux étapes de l'agent (pendant
  que l'outil tourne). Un saut d'allègement reprend au dernier jalon avant ce qui a changé.
- **Socles préparés au chargement** (`GenerateurLumen.preparer_socles`, lancé par `__main__` dès que le serveur est
  prêt) : les socles périmés du disque (même modèle, sources modifiées) sont relus EN FOND à partir de leurs jetons
  (gardés dans l'en-tête), les 4 plus récemment servis (`LUMEN_CACHE_PREPARER`, 0 : aucun), du plus court au plus
  long (la partie stable des consignes d'un mode d'abord ; la fin des consignes repart d'elle). Une vraie requête passe
  devant : la lecture de fond s'interrompt entre deux couches (`Architecture.regler_interruption`,
  `Modele._peut_continuer` : `LectureInterrompue`, l'état à moitié lu est jeté, le cache d'experts remis en ordre par
  le `finally` de la lecture couche par couche), puis reprend au calme (0,5 s). Une requête qui COMMENCE par le socle
  en préparation l'attend (il finit plus vite qu'elle ne le relirait).
- **Instantané repris gardé (3a)** : une requête ne garde plus que la dernière frontière (plus le socle, et la
  frontière d'avant un message vide) : la requête de correction du code n'évince plus l'instantané qu'elle a repris.
  En econome, `scripts/test-prefixe.mjs` lit désormais autant qu'en rapide.
- **Socle intermédiaire (3b)** : Lumen envoie `lumen_socle` (`agent/strata.ts`, `debutStable` : points de code du
  message système avant « \nCe que tu sais de l'utilisateur ») ; le serveur (`Serveur.place_socle`) trouve ce début
  dans le prompt rendu, en tire la place en jetons (le plus long début commun entre ses jetons et ceux du prompt), et
  le générateur y garde un socle de plus (mémoire et disque).
- **Fin de réponse (3d)** : l'état à la fin d'une réponse finie normalement est gardé (sans copie) jusqu'à la requête
  suivante ; si celle-ci redonne la réponse jeton pour jeton, elle repart de là ; sinon il est libéré avant tout calcul
  (aucun effet sur le pic de mémoire de la lecture). Lumen remplace la réflexion par ses notes (`lib/brouillon.ts`) :
  cela ne sert que pour les réponses sans réflexion, ou dont la réflexion est rendue telle quelle.

### 14.3 Mesures (Flash-Next IQ3_XXS, econome, tête MTP, vision ; 11/12/2026, sur secteur)

Serveur lancé comme Lumen le lance (`--memoire econome`, `--contexte auto`), aucun autre modèle chargé, mode
déterministe ; code d'origine (`git archive` de 2385957) puis nouveau code. Le Mac échangeait déjà 11 à 14 Go sur le
disque (autres applications). Fichiers : `mesures/cache-flashnext-{avant,apres}-econome-20261211.json` et
`mesures/rejouer-flashnext-{avant,apres}-econome-20261211.json`.

**Reprise après un redémarrage** (`outils/mesure_opti.py cache`) : la vraie requête Agent + Web de Lumen, mémoire de
l'utilisateur au bout des consignes (`lumen_socle`), une conversation d'agent qui grandit par résultats d'outils ; à
chaque palier, au calme, un message (74 jetons neufs) est envoyé au moteur qui tourne (reprise en mémoire), puis le
moteur est arrêté (SIGTERM, comme Lumen), le cache du disque remis tel qu'il était avant ce message, le moteur relancé
et le MÊME message renvoyé. Lecture du prompt (journal du moteur) :

| Conversation | Avant | Après | Sans aucun cache sur le disque |
|---|---|---|---|
| 5 000 jetons | 9,6 s (3 412 repris : le socle) | **2,6 s** (4 928 repris, relus en 0,12 s) | 25,6 s |
| 10 000 jetons | 35,9 s | **2,6 s** (9 928 repris, 0,16 s) | 51,0 s |
| 15 000 jetons | 63,1 s | **2,6 s** (14 928 repris, 0,19 s) | 78,0 s |
| (même message, moteur qui tourne) | 2,5 / 2,4 / 2,5 s | 2,5 / 2,3 / 2,3 s | 2,5 / 2,4 / 2,3 s |

(Dernière colonne : nouveau code, `LUMEN_CACHE_DISQUE=0` ; ce que coûtait une conversation après un redémarrage quand
le socle lui-même manquait.)

Textes : la réponse après redémarrage est **identique** à celle du moteur qui tournait, aux trois paliers (24 morceaux,
mode déterministe) ; avant, elle différait (le prompt relu depuis le socle, découpé autrement).

| Cache sur le disque | Valeur |
|---|---|
| Taille d'un état | socle (3 347 à 3 412 jetons) 0,22 Gio ; conversation 0,27 / 0,43 / 0,59 Gio à 5 000 / 10 000 / 15 000 jetons (≈ 36 Kio par jeton + 0,1 Gio d'états GDN) |
| Écriture (en fond, au calme) | 0,04 à 0,13 s (0,6 Gio) |
| Lecture | 0,10 à 0,19 s |
| Arrêt (SIGTERM → fin du processus) | 0,3 à 0,7 s, dont 0,1 à 0,3 s d'écriture des états en attente (avant : 0,2 à 0,7 s) |
| Dossier à la fin de la mesure | 2,4 Gio (2 socles, 4 états de conversation dont 2 jalons) |
| Empreinte maximale relevée (toutes les 2 s) | 16,1 Gio (avant 16,4) ; depuis le lancement 14,0 Gio (avant 14,4) |

Un piège de mesure : la première série « après » donnait 3,1 à 3,8 s pour le message au moteur qui tourne. Ce n'était
pas le moteur : l'outil copiait juste avant tout le dossier du cache (1 à 2 Gio, pour le remettre après le
redémarrage) ; une copie par clones APFS (`cp -c`) ne coûte rien. Une écriture d'état, elle, ne ralentit pas la requête
suivante (essai dans le processus, 10 000 jetons : 1,0 à 1,2 s avant comme après une écriture de 0,6 Gio, F_NOCACHE ou
non). Le même essai a trouvé un vrai défaut, corrigé : l'enveloppe `Qwen4Exp.exporter_etat` ne passait pas l'option
`numpy=False`, et l'écrivain retombait sur une copie NumPy de tout l'état d'un coup.

**Premier message d'une nouvelle conversation en mode Agent juste après le chargement**, socles du disque périmés
(sources « modifiées » : `LUMEN_CACHE_SEL` ; ancien code : socles effacés) :

| Envoyé | Avant | Après |
|---|---|---|
| tout de suite (« Prêt ») | 20,3 s | 20,0 s (il attend le socle en préparation : 17,1 s, puis 139 jetons) |
| 60 s après le chargement | 19,4 s | **2,3 s** (socles préparés en fond : 3 347 jetons en 16,5 s, puis 3 412 repris du premier en 2,1 s) |

**Requêtes de Lumen rejouées** (`scripts/test-prefixe.mjs` → `LUMEN_PREFIXE_CORPS`, puis `mesure_opti.py rejouer` :
conversations A, B, E et C du test, dans l'ordre, `max_tokens` 1, 1 s entre deux requêtes) :

| Requête | Avant | Après |
|---|---|---|
| Message qui suit une correction du code (préchauffage, puis message) | 11,1 s (4 255 repris) + 2,2 s | **2,1 s** (6 041 repris) + 2,2 s |
| Nouvelle conversation après un souvenir retenu | 27,6 s (0 repris sur 5 202) | **3,2 s** (5 057 repris) |
| Mémoire pleine, « continuer » : la coupe avance (étape 33 de C) | 49,1 s (0 repris) | **23,9 s** (5 057 repris) |
| Sauts d'allègement (étapes 14, 18, 23, 29 de C) | 24,9 / 24,7 / 30,2 / 37,5 s | 24,1 / 25,4 / 30,4 / 36,7 s |
| Lecture en tout : A (23 requêtes) / E / C (41 requêtes) | 123,1 / 27,6 / 390,8 s | 113,3 / 3,2 / 359,4 s |

**Fin de réponse reprise** (étapes « libres » de `mesure_opti.py cache` : le modèle écrit son appel d'outil, renvoyé
avec sa réflexion telle quelle, comme Lumen pour une réflexion courte) : 2 étapes sur 2 reprises à la fin de la
réponse, 132 et 150 jetons de réponse non relus.

`scripts/test-prefixe.mjs` (simulation du vrai générateur, econome) : 63 661 → 56 818 jetons lus pour ses 76 requêtes ;
plus de différence entre econome et rapide.

### 14.4 Ce qui reste

- **Sauts d'allègement** : inchangés. Le point où l'historique change (l'ancien palier) tombe au milieu de la longue
  lecture qui a suivi le saut précédent (de la fin des consignes jusqu'au bout), où aucun état n'est gardé ; les jalons
  du disque n'existent qu'aux débuts de réponse. Il faudrait garder, pendant une longue lecture, les états récurrents
  (GDN, PLE, tête MTP : ≈ 0,1 Gio) à quelques frontières, et les compléter par les caches d'attention de l'état final
  (mêmes lignes) ; ou que Lumen envoie la place de ses paliers.
- **Activer la Recherche Internet** change la liste des outils, écrite en tête du prompt : tout est relu (34,8 s dans le
  rejeu). C'est le gabarit et l'ordre des outils (`src/lib/requete.ts`), pas le moteur.
- **Premier message envoyé dès le chargement** : la préparation en fond n'aide pas (il l'attend) ; elle sert au message
  suivant ou à un autre mode.
- **Fin de réponse** : utile seulement si Lumen renvoie la réflexion telle quelle (notes de moins de 400 jetons pour une
  étape, 1 500 pour une réponse : `lib/brouillon.ts`) ; une réflexion condensée change le rendu dès « <think> ».
- Le chemin PC (ggml) n'exporte pas ses états : pas de cache sur le disque (désactivé proprement, comme avant).

## 15. Décembre 2026 : vitesse d'écriture (mode « auto », K/V sur 8 bits, copie du contexte, banc ; branche opti-ecriture)

Constat (§ 13.3, § 14.3, econome, IQ3_XXS, tête MTP) : 11,3 à 11,5 jetons/s à 2 000 jetons de contexte, 10,7 à 11,2 à
11 400, 9,7 à 11,0 à 16 400 (arène réduite à 5 Gio, acceptation du MTP 57 à 65 %) ; environ 12 pour une question courte
en econome, 15,4 en rapide. Le Mac échangeait déjà 11 à 14 Go sur le disque (autres applications).

### 15.1 Où part le temps d'un jeton (mesuré dans le processus, econome, cache remis à son état du démarrage)

Contextes rejoués à partir d'états gardés : un document de 2 010 jetons à résumer, la conversation d'agent de § 13.3 à
11 392 et 16 392 jetons (consignes et outils de Lumen, résultats web_fetch, « résume »), un fichier de code à réécrire
(562 jetons), un appel edit_file après read_file (4 166), une question d'histoire (81). 260 à 700 jetons écrits, mode
déterministe.

| | 2k | 11k | 16k | code | edit_file | prose |
|---|---|---|---|---|---|---|
| jetons/s (MTP) | 12,13 | 11,55 | 11,36 | 13,78 | 12,47 | 12,10 |
| acceptation du brouillon | 69 % | 73 % | 74 % | 99 % | 93 % | 65 % |
| experts lus sur le SSD par jeton | 134 | 152 | 161 | 152 | 174 | 117 |
| sans MTP (jetons/s) | 10,00 | — | 9,29 | — | — | — |
| arène réduite à 5,0 Gio | 11,19 (−7,7 %) | — | 10,69 (−5,9 %) | — | — | — |

- **Le SSD borne l'écriture en econome**, pas l'attention : une couche QSA coûte 0,94 ms par jeton à 2 000, 11 000 et
  16 000 jetons (au-delà de 2 050, l'indexeur ne rassemble que 2 051 positions) ; une vérification de 4 lignes 0,96 →
  1,73 ms (lignes une à une). Ce qui change d'un contexte à l'autre, ce sont les experts lus (117 à 174 par jeton : le
  contenu, pas la longueur) et l'acceptation du MTP (le contenu aussi : 74 % à 16 000 jetons ici, contre 57 à 65 % dans
  § 13.3 pour un autre texte).
- **Une vérification de T jetons** (position fixe, cache chaud : calcul seul) : 65 / 78 / 85 / 99 / 117 / 134 / 154 / 172 ms
  pour T = 1 à 8 ; cache neuf : 189 / 263 / 298 / 348 / 434 / 534 / 586 / 621 ms, 243 → 1 348 experts lus. Chaque jeton
  vérifié de plus lit ≈ 150 experts (≈ 60 ms) : en econome, un brouillon plus long ne paie presque plus.
- **L'arène est le levier** : 0,67 Gio de moins = −6 à −8 % ; 2 Gio de plus (§ 15.2) = +14 à +15 % ; rapide (+7,5 Gio)
  ≈ +28 %.

### 15.2 Mode « auto » (piste 5 : `lumen_moteur/pression.py`, `GenerateurLumen.demarrer_auto`, `Modele.regler_bonus`)

`--memoire auto` (ou `LUMEN_MEMOIRE=auto`, ou `POST /lumen/memoire {"memoire": "auto"}` à chaud) : le moteur part en
econome (contexte, instantanés, réserve de tampons d'econome) ; un fil « memoire-auto » relève la mémoire du Mac toutes
les 5 s (2 s avec un bonus), sans lancer de processus (`sysctl` et `host_statistics64` par ctypes) :
- niveau de pression du noyau (`kern.memorystatus_vm_pressure_level` : 1 normal, 2 avertissement, 4 critique) ;
- mémoire **récupérable sans compresser ni échanger** : pages libres, spéculatives, purgeables, et inactives adossées à
  des fichiers (au plus les pages de fichiers) ; pas la mémoire « libre » de l'Activité, qui compte aussi ce qu'il
  faudrait compresser ;
- croissance des pages échangées (`swapouts`) et compressées (`compressions`) d'un relevé à l'autre : l'échange déjà
  fait par d'autres applications (11 à 14 Go ici) ne compte pas, seul celui qui grimpe.

Décision (`pression.Arbitre`, sans effet de bord, testée) : **monter** seulement si TOUS les relevés de la dernière
minute (`LUMEN_AUTO_MONTEE_S`, 60 s) le permettent (niveau normal, rien qui grimpe, et assez de mémoire récupérable pour
le bonus plus `MARGE_HAUTE` = 6 Gio laissés au système), par paliers de 1 Gio, au calme (3 s sans requête), jusqu'à
l'arène du mode rapide (bonus de 7,5 Gio pour Flash-Next) ; **descendre** dès qu'un relevé montre une pression
(niveau ≥ 2, plus de 4 Mio échangés ou de 256 Mio compressés entre deux relevés : tout le bonus), ou quand la mémoire
récupérable passe sous `MARGE_BASSE` = 3 Gio (le bonus rendu jusqu'à revenir à 6 Gio) ; la descente se fait tout de
suite si aucune réponse n'est en cours, sinon **entre deux jetons** de la réponse. Après une descente forcée, pas de
montée avant 5 min, doublées à chaque nouvelle descente (30 min au plus). La mémoire des experts est câblée
(`mx.set_wired_limit`) : macOS ne pourrait que faire échanger les AUTRES applications ; d'où des marges larges.
`Modele.regler_bonus` agrandit l'arène (une réduction due à un long contexte est gardée) et relève d'autant le plafond
de l'arène élastique (`contexte.arene_cible`) ; un réglage manuel (rapide, econome) annule le bonus. `/props` →
`lumen_memoire` = « auto », `lumen_memoire_auto` (bonus, maximum, raison, attente, dernier relevé). Sur PC (pas de
relevé) ou sans arène réglable, « auto » vaut econome.

Côté Lumen (agent/moteurs.ts, agent/strata.ts, vue Modèles, application mobile) : troisième choix « Auto » ; il compte
comme econome pour les budgets et les plans de placement ; « econome » est passé à un moteur qui ne connaît pas auto.
**Défaut** quand rien n'est enregistré : « auto » sous macOS (même vitesse que rapide quand la mémoire est libre, jamais
d'échange imposé aux autres applications ; contexte d'econome, 49 152 jetons, au-delà de ce que Lumen laisse grandir
avant de résumer), « rapide » ailleurs (sur PC, « auto » vaudrait econome : un recul). Un choix enregistré reste tel
quel (Lumen écrit déjà le mode dans `moteurs.json` : une installation existante garde « rapide » ou « econome »).

### 15.3 K et V sur 8 bits aux longs contextes (piste 7 : `blocs/qsa.py`, `modele.SEUIL_KV8`) : en option, coupé par défaut

**Coupé par défaut** (`LUMEN_KV8=1` l'active au seuil de 4 096, `LUMEN_KV8=N` à un autre seuil) : la qualité n'est
mesurée que sur une conversation, à deux longueurs (ci-dessous) ; à confirmer sur des contenus variés (code, autres
langues, longs documents) avant d'en faire le défaut. Activé, les positions ≥ `SEUIL_KV8` = 4 096 des caches QSA (12 couches et la tête MTP) gardent K et V quantifiés par
`mx.quantize` (8 bits, groupes de 64 le long des 256 d'une tête, échelle et décalage float16) : 544 o au lieu de 1 024
par tête et par position, soit 960 o de moins par position et par cache (34 944 → 22 464 o par jeton au-delà du seuil,
clés de l'indexeur comprises, qui restent en float32). La règle tient à la position : chaque ligne est quantifiée seule,
quand elle est écrite (vérifié : même résultat ligne par ligne ou d'un coup), donc l'état ne dépend que des jetons et du
découpage, comme en float16 ; sous le seuil, rien ne change (mêmes tableaux, mêmes noyaux, textes identiques au bit
près, et le contexte de 4 096 jetons dépasse les 2 050 de l'attention dense). Lecture : `CacheQSA.cles(n)` (tout en
float16 : la partie 8 bits déquantifiée à la suite) pour la lecture d'un prompt ; `CacheQSA.rassembler(pos, n)` pour les
2 051 positions d'un jeton (les deux parties rassemblées, la partie 8 bits déquantifiée, dans l'ordre de `pos`) ; la
vérification d'un brouillon MTP passe par les mêmes fonctions, ligne par ligne : **au bit près** comme jeton par jeton
(test `test_kv8_verification_exacte`). Les noyaux quantifiés de MLX (`quantized_matmul` sur K et V) ne servent pas :
au-delà de 2 050 jetons, un jeton ne lit que 2 051 positions rassemblées, et la déquantification de ces lignes ne coûte
rien de mesurable (16 000 jetons, arène égale : 11,06 à 11,30 jetons/s en 8 bits, 10,6 à 11,4 en float16).

- **Qualité** (`mesures/ecriture-kv8-qualite-20261211.json`) : UNE conversation (la conversation d'agent de § 13.3 :
  consignes et outils de Lumen, la doc du moteur en résultats web_fetch, puis « résume en détail »), lecture forcée des
  260 jetons de sa réponse float16 (réflexion comprise) à 11 392 et 16 392 jetons de contexte : pour chaque position,
  accord du jeton le plus probable, divergence KL(float16 ‖ 8 bits) sur tout le vocabulaire, écart de log-probabilité du
  jeton de la réponse ; puis une écriture déterministe de 260 jetons. Plancher de comparaison : la même mesure entre deux
  états float16 du MÊME prompt lus en morceaux différents (ce que le moteur fait déjà selon les reprises : « découpage »),
  relevée à 11 392 jetons seulement :

| | accord du 1er choix | KL moyenne | KL max | écart moyen de log-prob du jeton |
|---|---|---|---|---|
| float16, deux découpages (11k) | 97,3 % | 0,0051 | 0,095 | 0,028 |
| 8 bits ≥ 4 096 (11k) | 97,7 % | 0,0034 | 0,053 | 0,025 |
| 8 bits ≥ 4 096 (16k) | 98,5 % | 0,0045 | 0,229 | 0,025 |
| 8 bits ≥ 8 192 (11k / 16k) | 97,3 / 98,1 % | 0,0051 / 0,0036 | 0,18 / 0,12 | 0,032 / 0,023 |

  Sur cette conversation, l'écart dû au 8 bits est celui de deux découpages du même prompt en float16 : dans le bruit.
  Les textes déterministes s'écartent du float16 au fil d'une quasi-égalité (après 11 à 119 jetons), comme entre deux
  découpages (§ 9.3). Pas mesuré : d'autres contenus, des contextes plus longs que 16 392 jetons, verifier (ses prompts
  font moins de 4 096 jetons : le 8 bits n'y change rien).
- **Place** : `Modele.preparer_contexte` compte la vraie place d'un jeton (`octets_kv8`) ; le contexte annoncé reste
  calculé en float16 (prudent : 49 152 en econome, comme avant). Selon le modèle de l'arène élastique (§ 12 : socles,
  deux instantanés, la conversation et un bloc de réponse), l'arène d'econome ne rétrécit plus qu'à ≈ 25 000 jetons
  (≈ 20 500 avec un seuil de 8 192) au lieu de ≈ 16 500 ; or 0,67 Gio d'arène = 6 à 8 % de vitesse (§ 15.1). Sur le
  disque, un état de conversation de 16 000 jetons pèse ≈ 0,15 Gio de moins.
- Signature des états (`signature_etat` : `kv8>=4096`) : les états float16 d'avant ne sont pas relus avec ce code
  (et le format sur le disque accepte les codes uint32) ; `LUMEN_KV8=1` l'active (4 096), `LUMEN_KV8=N` change le
  seuil (palier de 1 024, au moins 4 096). Toujours coupé sans indexeur (CYBER-FROST : attention dense à toute longueur) ;
  le chemin PC (qwen4exp_f, ggml) n'est pas touché.

### 15.4 Copie du contexte (piste 3, `lumen_moteur/copie.py`) : abandonnée (coupée par défaut)

Brouillon par recherche de n-grammes (« prompt lookup ») : les 2 derniers jetons écrits retrouvés plus tôt dans la
conversation, la suite de l'occurrence au plus long accord (jusqu'à 32 jetons en remontant) proposée telle quelle,
jusqu'à 7 jetons (8 lignes vérifiées : `lignes_exactes.NT_EXACT`), sans étape de brouillon ; acceptation suivie par
classe d'accord (2-3, 4-7, 8-15, 16 et plus) et choisie seulement si son espérance de jetons par seconde bat celle de la
tête MTP et du jeton seul (temps de vérification mesurés, `speculation.Reglage.debit`). Le texte ne change jamais
(même vérification, même choix des jetons ; vérifié sur toutes les mesures).

- Simulation hors ligne sur les réponses réelles : code recopié, accord ≥ 16 sur 375 positions, 96 % des jetons
  acceptés ; edit_file ≈ 70 % ; prose et résumés : accords de 2 à 3 jetons, 4 à 14 %.
- Mesuré (texte identique dans tous les cas) :

| jetons/s | code recopié | edit_file | prose | résumé 2k | 16k |
|---|---|---|---|---|---|
| econome, MTP seul | 13,05 | 11,40 | 12,27 | 11,67 | 11,08 |
| econome, copie + MTP | 13,39 | 11,32 | 12,13 | 11,53 | 11,29 |
| arène 7,7 Gio, MTP seul (2 séries) | 15,68 / 15,66 | 14,32 / 13,16 | 14,39 / 13,84 | | |
| arène 7,7 Gio, copie + MTP | 15,63 / 15,34 | 13,36 / 10,95 | 13,40 / 13,34 | | |

  La tête MTP accepte déjà 92 à 99 % des jetons recopiés ; une copie plus longue fait vérifier plus de jetons, et chaque
  jeton vérifié de plus lit ses experts sur le SSD (§ 15.1). Jamais plus rapide en moyenne : **coupée par défaut**
  (`LUMEN_COPIE=1` l'active ; code et tests gardés, `/props` → `lumen_mtp.copie`). À remesurer si la vérification
  devenait bon marché (arène bien plus grande, autre machine).

### 15.5 Banc de vitesse automatique (piste 11 : `outils/banc_vitesse.py`)

`cd moteur && .venv/bin/python -m outils.banc_vitesse` (≈ 5 min 10 s en econome) : le serveur lancé comme Lumen le lance
(`--memoire econome --contexte auto`, tête MTP, vision ; port 18082, dossier d'état temporaire effacé à la fin ; le
moteur de l'utilisateur sur 8081, ou tout autre « lumen_moteur », annule la séance), puis une séance Agent : nouvelle
conversation (consignes et outils de Lumen, 3 561 jetons lus) et question courte ; résumé d'un document de 1 968 jetons ;
un fichier de code réécrit avec une modification (réflexion coupée) ; un appel edit_file après read_file ; étapes de
l'agent de 100, 500 et 800 jetons ; la conversation grossie par des résultats web_fetch jusqu'à ≈ 11 400 puis 16 400
jetons, le préchauffage de Lumen (message vide, `max_tokens` 1) et une écriture à chaque palier ; arrêt (SIGTERM) et
relance, et la même requête (reprise par le cache sur le disque). Comparaison avec `mesures/banc-vitesse-econome.json`
(`--enregistrer` la refait) : moyenne pondérée des écritures plus lente de plus de 6 %, une écriture de plus de 12 % (le
bruit d'une séance à l'autre atteint ±8 à 10 % : même code, Mac qui échange déjà), une lecture plus longue de plus de
15 % + 0,5 s, empreinte maximale en hausse de plus de 1 Gio : « RÉGRESSION », code de sortie 1 ; textes (réponse,
réflexion, appels d'outils) différents : signalés « à vérifier ». `--moteur DOSSIER` mesure une autre version
(`git archive`), `--memoire`, `--marge-vitesse`, `--marge-lecture`, `--json`.

Séances (11 et 12/12/2026, econome, sur secteur, Mac qui échangeait 11 à 15 Go) : le code d'origine (`git archive`
de 6e6f5a0 : `mesures/banc-vitesse-econome-avant-20261211.json`) ; le nouveau code avec le défaut final, K/V 8 bits
coupés (`mesures/banc-vitesse-econome-sans-kv8-20261211.json`, devenue la RÉFÉRENCE du banc :
`mesures/banc-vitesse-econome.json`) ; le nouveau code avec K/V 8 bits activés (`…-apres-20261211.json`) :

| Étape (jetons/s, ou lecture en s) | origine | nouveau (défaut) | nouveau, 8 bits activés |
|---|---|---|---|
| question courte (Agent) | 11,0 | 11,0 | 12,1 |
| résumé à 2 000 jetons | 11,5 | 12,1 | 12,6 |
| code recopié | 11,9 | 12,8 | 13,1 |
| appel edit_file | 11,1 | 12,1 | 11,5 |
| écriture à 11 400 jetons | 10,5 | 11,4 | 10,8 |
| écriture à 16 400 jetons | 11,9 | 11,7 | 11,0 |
| moyenne pondérée des écritures | 11,40 | 12,02 | 12,04 |
| prompt neuf (3 561 jetons) | 20,5 s | 18,3 s | 18,6 s |
| étapes de l'agent 100 / 500 / 800 jetons | 2,8 / 5,1 / 7,9 s | 2,9 / 4,9 / 5,9 s | 2,9 / 4,9 / 6,0 s |
| reprise après redémarrage (16 351 jetons) | 0,6 s | 0,7 s | 0,6 s |
| empreinte maximale relevée | 17,83 Gio | 17,51 Gio | 16,98 Gio |
| textes identiques à l'origine | — | 17/17 | 13/17 (au-delà de 4 096 jetons) |

Le nouveau code avec le défaut final donne les MÊMES textes que l'origine à toutes les étapes (appels d'outils compris) :
ni le mode auto (inactif en econome), ni la copie (coupée), ni le reste ne changent un calcul. Les écarts de vitesse entre
séances, pour les mêmes calculs (question, résumé, code : +0 à +10 %), sont le bruit du Mac. Dans cette séance, l'arène
ne rétrécit pas à 16 400 jetons, même avec le code d'origine (moins d'instantanés que dans § 13.3).

Deux dernières séances du défaut final (12/12/2026, `mesures/banc-vitesse-econome-final-20261212.json` pour la
seconde), comparées à la référence : textes identiques à l'origine partout ; la première a signalé une vraie régression,
**la reprise après redémarrage relue entière (86,9 s au lieu de 0,6 s)** : une source qui calcule les états
(`blocs/qsa.py`, sa seule docstring) avait été modifiée PENDANT la séance, la signature des états du disque avait donc
changé entre les deux processus ; c'était la mesure, pas le moteur (séance refaite sans y toucher : 0,6 s). La seconde a
signalé l'écriture à 11 400 jetons à 7,7 jetons/s (−27 %) : mêmes calculs et même texte que l'origine (10,5) et que la
référence (11,4), lecture de 42 jetons en 3,3 s au lieu de 1,3 : le Mac occupé à ce moment-là (bruit, pas une
régression du code). Pic de mémoire de MLX relevé par `/props` (`lumen_mlx_octets`, nouveau) : **16,63 Gio** sur cette
séance (lectures de 3 650 jetons au-dessus de 15 000, instantanés et socles en mémoire), 15,77 après la relance ;
l'empreinte physique maximale, elle, reste celle de l'origine (17,61-17,74 contre 17,83 Gio). Ce pic n'avait été mesuré
avant (§ 13.3 : 12,4 Gio) qu'à ≈ 5 000 jetons de contexte : le plafond de ≈ 13 Gio de MLX en econome n'est donc pas
tenu à 16 000 jetons, avec ou sans ces changements (à traiter : LECTURE réservé plus tôt, § 12.4) ; les K/V sur 8 bits
le baissent (empreinte 16,98 Gio).

### 15.6 Mesures avant / après (Flash-Next IQ3_XXS, econome, tête MTP, serveur lancé comme Lumen ; 11-12/12/2026)

`outils/mesure_opti.py ajouts` (la séance de § 13.3 : avant = `mesures/ajouts-flashnext-apres{,2}-econome-20261211.json`,
après = `mesures/ajouts-flashnext-ecriture-econome-20261211.json`) et le banc (§ 15.5). Les colonnes « après » ont été
mesurées K/V 8 bits ACTIVÉS (seuil 4 096, défaut d'alors) ; avec le défaut final (8 bits coupés), le code donne les
MÊMES calculs et les mêmes textes que l'origine (banc « nouveau sans 8 bits », § 15.5), et l'arène d'econome rétrécit
comme avant vers 16 500 jetons quand la séance garde beaucoup d'instantanés :

| | avant | après |
|---|---|---|
| Écriture à 2 000 jetons (jetons/s) | 11,3-11,5 (banc 11,5) | 10,9 (banc 12,6) : mêmes calculs, bruit |
| Écriture à 11 400 jetons | 10,7-11,2 (banc 10,5) | 9,0 (texte différent : 8 bits ; MTP 50 %) ; banc 10,8 |
| Écriture à 16 400 jetons | 9,7-11,0, arène réduite à 5,0 Gio | 10,9, **arène gardée à 5,67 Gio** (8 bits) ; banc 11,0 |
| Question courte (Agent) | ≈ 12 (banc 11,0) | banc 12,1 |
| Code recopié | 13,05-13,78 (banc 11,9) | banc 13,1 |
| Appel edit_file | 11,40-12,47 (banc 11,1) | banc 11,5 |
| Avec 2 Gio d'arène de plus (« auto », mémoire libre) : code / edit_file / prose | 13,05-13,78 / 11,4-12,5 / 12,1-12,3 | **15,7 / 13,2-14,3 / 13,8-14,4** (+14 à +15 %) |
| Empreinte maximale relevée (toutes les 2 s) | 17,05-17,97 Gio (banc 17,83) | **16,56 Gio** (banc 16,98) |
| Échange du système pendant la séance | + 0,8 Go / + 0 | − 0 (ajouts) ; + 0,9 Go (une séance du banc, Mac occupé par ailleurs) |
| Textes | — | identiques jusqu'à 4 096 jetons de contexte (16/19 réponses de la séance « ajouts ») |

`outils/verifier.py` (IQ3_XXS, contre `mesures/strata-iq3xxs-20261126-185737.json`, code final, econome) : **95/96**
(31 + 32 + 32 mots), la même quasi-égalité « brû » / « aspir » qu'avant ; écarts moyens de log-probabilité 0,0087 /
0,0269 / 0,0016.

**Le mode « auto » sur ce Mac** (serveur lancé avec `--memoire auto`, marges abaissées à 3,5 / 2 Gio pour l'essai) :
Flash-Next chargé en econome, il restait 3,5 à 5 Gio récupérables et le noyau signalait un niveau de pression 2
(avertissement : applications ouvertes, échange de 11 à 12 Go déjà fait) ; le moteur n'a pas grandi en 3 min (raison
annoncée : « démarrage », aucun relevé favorable), ce qui est le comportement voulu. La séance a été arrêtée quand Lumen
a lancé son propre Flash-Next sur 8081 (le gardien de la mesure coupe la sienne : jamais deux gros modèles). La montée,
la descente entre deux jetons, la sortie du réglage et le serveur sont vérifiés par `tests/test_ecriture.py` (relevés
simulés) ; l'effet d'un bonus de 2 Gio sur le vrai modèle, dans le processus (`Modele.regler_bonus`, tableau
ci-dessus). Avec la machine virtuelle Windows en veille et moins d'applications ouvertes (Flash-Next seul : 13,5 à
18,8 Gio récupérables relevés avant son chargement), le bonus serait de 1 à 7,5 Gio.

### 15.7 Ce qui reste

- **Le SSD borne l'écriture en econome** (≈ 45 ms de lectures par jeton) : ni un brouillon plus long (MTP, copie) ni
  l'attention n'y changent rien ; seule une arène plus grande (« auto », rapide) ou des experts plus petits sur le disque.
- **Mode « auto »** : marges prudentes (6 / 3 Gio) choisies sans mesure longue sur ce Mac ; à affiner avec le journal de
  Lumen (raison et bonus dans `/props` → `lumen_memoire_auto`). Une montée relit les experts gardés (≈ 1 à 1,5 s, au
  calme) puis remplit le reste en fond ; une descente pendant une réponse coûte ≈ 1 s entre deux jetons.
- **8 bits** (coupé par défaut) : mesurer la qualité sur d'autres contenus (code recopié en contexte long, autres
  langues, documents de 30 000 jetons et plus) avant de l'activer par défaut ; il ne change la vitesse qu'au-delà de
  ≈ 16 500 jetons (l'arène ne rétrécit plus), pour les longues conversations d'agent ; un seuil plus bas que 4 096
  n'apporterait rien (l'attention ne lit que 2 051 positions).
- **Bruit des mesures** : ±8 à 10 % d'une séance à l'autre pour les mêmes calculs (Mac qui échange déjà, autres
  applications) ; le banc juge donc la moyenne à 6 % et une écriture seule à 12 %.
