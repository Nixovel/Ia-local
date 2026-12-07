# Le moteur de Lumen sur Mac, Windows et Linux, sans Ollama

*Document de décision et feuille de route, 26/11/2026. Aucun code n'a été écrit pour ce document, et la puce graphique
du Mac n'a pas servi : seuls des en-têtes GGUF ont été lus, sur le processeur.*

**Qui lit ce document.** Le coordinateur et ses agents l'exécutent tel quel, lot par lot (§ 11). L'utilisateur y trouve
la décision et ses raisons (§ 0 à 4).

**La consigne de l'utilisateur.** « Lumen utilise son moteur pour TOUS les modèles, plus Ollama dans l'interface ; il
doit aussi marcher sur Windows et Linux. » Puis : « plus d'Ollama du tout, même en appoint invisible, ni sur Mac ni sur
Windows ni sur Linux. Son moteur doit tout faire, sur les trois systèmes. » Lumen vise « tous les PC, même 4 Go » :
GPU NVIDIA, AMD ou Intel, ou processeur seul.

---

## 0. En bref

1. **Sur Mac, on garde MLX** et nos noyaux Metal. C'est notre moteur le plus rapide : il bat Strata et llama.cpp
   (README).
2. **Décidé par l'utilisateur le 26/11/2026 : ggml pour Windows et Linux.** Deux conditions : que ce soit au
   moins aussi rapide, et que les modes mémoire **Rapide** et **Économe** existent aussi sur PC (lots C3, P1, P4).
   **Sur Windows et Linux, on ajoute un second « backend » de calcul : ggml**, la bibliothèque de tenseurs de
   llama.cpp (licence MIT). On s'en sert comme on se sert de MLX : pour ses opérations et ses noyaux, et pour la
   mémoire des puces. Tout le reste du moteur reste à nous : architectures, lecture GGUF, tokeniseurs, gabarits,
   serveur, cache d'experts, placement. Ollama fait exactement cela depuis mai 2025 : il a son propre moteur en Go
   bâti sur ggml.
3. **Pourquoi ggml.** Un seul backend couvre le processeur (AVX2, AVX-512, NEON), CUDA, Vulkan (NVIDIA, AMD, Intel,
   Qualcomm), HIP et SYCL. Il calcule déjà **tous** les formats GGUF sans conversion. Il marche sur les petits PC
   sans carte graphique, et il tourne aussi sur ce Mac en mode processeur, ce qui permet de tout tester sans la puce
   graphique.
4. **On écrit chaque architecture une seule fois**, contre une petite interface de calcul (« F »). Cette interface a
   deux réalisations : F-mlx (Mac) et F-ggml (PC, et le Mac en mode processeur pour les tests).
5. **Les voies écartées.**
   - MLX-CUDA : NVIDIA seulement, Windows non testé en amont, pas d'AMD ni d'Intel, et le chargement direct des
     experts (`preadv`) n'y marche pas tel quel.
   - PyTorch : 2 à 3 Go de dépendances, et aucun format GGUF natif.
   - Noyaux Vulkan ou CUDA écrits par nous : des mois de travail.
   - Triton : pas de Mac, et Windows non officiel.
6. **On remplace un à un les services d'Ollama** (§ 6) : liste des modèles, chargement, téléchargement (Hugging
   Face), recherche web (sans compte : Mwmbl et Wikipédia, plus des clés en option), lecture de pages (pont local),
   vision, MTP et embeddings. Les 10 modèles d'Ollama (79 Go) sont repris **sur place**, sans nouveau téléchargement
   (§ 9).
7. **L'ordre des étapes.**
   - D'abord le Mac sans Ollama, avec les architectures de l'utilisateur : qwen2/llama, qwen35, gemma4, puis
     inkling2_loop, la vision et le MTP.
   - Puis le PC sur processeur (Linux et Windows), puis le PC avec carte graphique : Vulkan d'abord, CUDA ensuite.
   - Enfin les modèles géants lus sur le SSD d'un PC.
8. **Effort estimé** : 60 à 110 jours-agent, soit 4 à 7 semaines avec 4 à 6 agents en parallèle. Le goulot est
   matériel : un seul créneau sur la puce du Mac, et aucune carte NVIDIA ou AMD sous la main.

---

## 1. Ce que la décision implique

- **Tous les modèles passent par notre moteur**, y compris les petits modèles denses que servait Ollama (Qwen 27B,
  Gemma 4, Llama 8B…), et sur les trois systèmes. Aujourd'hui, le moteur ne lit qu'**une** architecture GGUF :
  `qwen4exp` (Flash-Next, CYBER-FROST).
- **Tout ce qu'Ollama faisait en coulisse devient notre travail** :
  - détecter les puces et répartir les couches entre carte graphique et processeur ;
  - gérer le cache KV, la file d'attente, le chargement et le déchargement, et l'arrêt après inactivité ;
  - le décodage spéculatif (MTP) et la vision ;
  - les téléchargements, la recherche web et l'installation.
- **Les références de comparaison doivent être relevées AVANT de retirer Ollama** (lot R0) : textes en mode
  déterministe et vitesses, pour chaque modèle de l'utilisateur. Sans elles, on ne pourra plus prouver « pareil ou
  mieux ».
- **Strata** n'est pas Ollama, mais « notre moteur pour tous les modèles » le rend inutile dans l'interface
  (question ouverte Q5, § 14).

---

## 2. Le moteur actuel : ce qui se porte, ce qui est lié à Mac

Le moteur est fait de Python, de NumPy et de MLX 0.32.5, avec des noyaux Metal écrits via `mx.fast.metal_kernel`.

| Fichier | Dépend de | Sur Windows et Linux |
|---|---|---|
| `gguf.py` | Python pur (`mmap`, `struct`) | **Tel quel.** `mmap` marche sous Windows en 64 bits. |
| `quants.py`, `grilles_iq.py` | NumPy | **Tels quels** : 24 décodeurs identiques à Strata au bit près. Ils deviennent les **références de test** des deux backends. `vers_affine` ne sert qu'à F-mlx. |
| `tokeniseur.py` | `regex` | **Tel quel.** Il faut ajouter des pré-découpages (llama-bpe, qwen2, inkling2) et des types de tokeniseurs (`gemma4`, `bert`) : lot T1. |
| `gabarit.py` | `jinja2` (bac à sable) | **Tel quel.** Les GGUF de l'utilisateur ont tous un `tokenizer.chat_template` Jinja, sauf nomic. |
| `serveur.py` | bibliothèque standard (`http.server`) | **Tel quel.** Seule l'analyse des appels d'outils (XML de Qwen3.8 aujourd'hui) sort dans un module par famille : lot T2. |
| `generateur.py` | NumPy + `Modele` | **Tel quel**, à condition que `Modele` devienne une interface « Architecture » (lot S5). |
| `catalogue.py` | Python pur | **À étendre** : un diagnostic par architecture et par backend. |
| `__main__.py` | `signal`, journal tamponné par ligne | **Petits ajustements Windows** : `SIGTERM` absent, arrêt par Ctrl+Pause. |
| `cache_experts.py` | logique pure (LRU, classes, profils, zones) + arène MLX + `os.preadv` + `fcntl` | **À séparer en trois** : la *politique* (commune), le *stockage* (un par backend) et la *lecture disque* (lot S2). `import fcntl` en tête du fichier casse l'import sous Windows. `os.preadv` n'existe pas sous Windows. |
| `noyaux.py` (1 059 lignes, 13 noyaux, « chargeurs » de 23 formats) | Metal (MSL) | **Mac seulement.** Sur PC, ggml sait déjà calculer tous ces formats. L'idée des « chargeurs » (16 poids → 16 codes + (a, b)) resservira si l'on écrit un jour des noyaux CUDA ou Vulkan à nous. |
| `poids.py` | MLX (affine, `quantized_matmul`) | Va dans F-mlx. Dans F-ggml, les poids restent en blocs GGUF bruts dans des tampons ggml (ou en `mmap` direct pour le processeur). |
| `blocs/*.py`, `modele.py` | opérations MLX + noyaux Metal (`gdn`) | **À ré-exprimer via F.** qwen4exp est porté en dernier (lot A6), car il est déjà optimisé sur Mac. |
| `outils/banc.py`, `outils/verifier.py` | HTTP | **Tels quels**, avec une option `--backend`. |
| `outils/profil.py` | MLX | À généraliser. |

**Ce qui se réutilise sur PC, en résumé** : lecture GGUF, catalogue, tokeniseur, gabarit, serveur, générateur
(instantanés de conversation), décodeurs NumPy, politique du cache d'experts et profils d'usage, bancs et vérificateur.
Il faut **réécrire** l'assemblage des couches (via F) et le stockage ou la lecture des experts.

**Le côté Node est déjà presque prêt.**
- `agent/moteurs.ts` démarre et arrête le moteur, gère le `keep_alive` et un seul gros moteur à la fois.
- `agent/strata.ts` traduit l'API d'Ollama vers l'API OpenAI du moteur.
- `install.sh` installe déjà le moteur sur Mac : Python portable python-build-standalone et SHA-256 vérifiés.
  `moteur_linux()` y est une coquille vide qui renvoie à ce document.

---

## 3. Les voies possibles

### 3.1 Tableau comparatif

| Voie | Systèmes | Puces | Formats GGUF | Ce qui se réutilise | Effort | Vitesse attendue | Verdict |
|---|---|---|---|---|---|---|---|
| **MLX Metal** (actuel) | macOS, puce Apple | GPU Apple | nos noyaux + affine sans perte | tout | — | la meilleure mesurée sur ce Mac | **garder sur Mac** |
| **MLX processeur** (`mlx-cpu`) | roues 0.32.5 pour Linux x86-64 et ARM64, Windows x64 et ARM64 | processeur | via l'affine (Q4_0, Q5_0, Q8_0, Q4_K, Q5_K…). Il n'existe pas d'API pour des noyaux processeur maison. | blocs MLX tels quels | faible | faible sur les formats bas bits (à mesurer) | **outil de test**, pas produit |
| **MLX CUDA** (`mlx-cuda-12`, `mlx-cuda-13`) | Linux (doc officielle) ; roue `win_amd64` depuis la 0.32.x, compilée mais **non testée** en intégration continue en amont | NVIDIA ≥ SM 7.5 (RTX 20 et plus ; pas de GTX 10), pilote ≥ 550 (CUDA 12) ou ≥ 580 (CUDA 13) | à porter : `mx.fast.cuda_kernel` existe en 0.32.5, il faut traduire nos 13 noyaux MSL | blocs MLX + noyaux traduits | grand | bonne en génération ; `gather_qmm` 24 fois plus lent que `quantized_matmul` sur un prompt MoE (ticket #4339) | **pas la base** ; à mesurer plus tard |
| **ggml** (bibliothèque) | Mac, Linux, Windows (x86, ARM) | processeur, CUDA, Vulkan, HIP, SYCL, Metal, OpenCL | **tous, natifs** (K-quants, i-quants, MXFP4…) | toute la partie commune ; architectures ré-exprimées via F | très grand pour le socle, puis moyen par architecture | les noyaux de llama.cpp, donc au niveau de llama.cpp | **retenu pour PC** |
| **PyTorch** | tous | CUDA ; ROCm (Linux, préversion Windows pour Radeon 7000 et 9000) ; XPU (Intel) ; processeur ; DirectML en sommeil | aucun natif : noyaux Triton ou C++ à écrire | logique Python | très grand | bonne sur NVIDIA après noyaux, faible sur processeur | **non** : 2 à 3 Go par installation |
| **Vulkan maison** (wgpu, Slang, shaders) | tous (Mac via KosmicKrisp ou MoltenVK) | tous GPU | à écrire | logique | des mois | bonne à terme | **non pour l'instant** |
| **CUDA ou HIP maison** | Linux, Windows | NVIDIA, AMD | à écrire | logique | des mois | très bonne | **non** |
| **Triton** | Linux (NVIDIA, AMD, Intel) ; Windows non officiel ; pas de Mac | — | à écrire | — | très grand | bonne | **non** |
| Autres (tinygrad, MLC-LLM/TVM, ONNX Runtime GenAI, Candle, Burn/CubeCL, Mojo/MAX) | variables | variables | partiels ou à convertir | peu | très grand | variable | **non** : compilateurs de modèles ou autre langage. MLC reviendrait à recopier un moteur. |

### 3.2 Pourquoi ni MLX-CUDA ni MLX processeur comme base pour PC

- **Couverture.** Ni AMD, ni Intel, ni puces graphiques intégrées. Or c'est l'essentiel des « PC 4 Go ».
- **Mémoire.** Lu dans les en-têtes de MLX installés ici (`mlx/include/mlx/backend/cuda/allocator.h`), MLX-CUDA
  alloue en mémoire de la carte. Dès que NumPy lit ou écrit un tableau (`np.array(arene, copy=False)`), MLX le
  **déplace** en mémoire « unifiée » (`move_to_unified_memory` : mémoire gérée ou mémoire hôte épinglée). Sur une
  carte séparée, la carte relirait alors l'arène à travers le PCIe. Notre astuce Mac (« `preadv` directement dans
  l'arène ») ne se transpose donc pas telle quelle.
- **Taille des dépendances.** cuDNN 9, cuBLAS 13, NVRTC… pèsent plusieurs centaines de Mo à plus de 1 Go. Ollama
  lui-même ne propose son moteur MLX sous Linux et Windows qu'en option, avec CUDA 13 et cuDNN 9 au minimum.
- **Processeur.** MLX n'a pas d'API de noyau processeur maison. Les formats GGUF passeraient par l'affine (quand il
  est exact) ou par le float16 : ce serait lent sur les petits PC.
- **Ce qui reste.** MLX processeur est un excellent **banc d'essai** sur ce Mac et en intégration continue (§ 10).
  MLX-CUDA pourra être mesuré plus tard, sur une vraie carte, contre ggml-CUDA (lot P3).

### 3.3 « Utiliser une bibliothèque de calcul » ou « recopier un moteur »

- **ggml** est une bibliothèque de tenseurs, comme MLX ou NumPy : des opérations (`mul_mat`, `mul_mat_id`,
  `flash_attn_ext`, `rms_norm`, `rope`, `ssm_conv`, `gated_delta_net`…), leurs noyaux pour chaque puce, et la mémoire.
  Elle vit dans le dossier `ggml/` du projet.
- **llama.cpp** est un moteur complet. Son dossier `src/` contient les définitions d'architectures, le chargement des
  modèles, les tokeniseurs, l'échantillonnage, le cache KV, le serveur et le multimodal (`tools/mtmd`).
- **Règle proposée** (dans l'esprit du README : « on n'en recopie pas le code ») :
  - On prend **uniquement `ggml/`**, à une version figée, en conservant sa mention de licence MIT.
  - On écrit nous-mêmes les architectures (graphes), la lecture GGUF (déjà faite), les tokeniseurs, les gabarits et
    l'analyse des outils, le serveur, le générateur, le cache d'experts, le placement, le prétraitement des images et
    les téléchargements.
  - Lire le code de llama.cpp, d'Ollama ou de transformers pour *comprendre* une architecture reste permis, comme on
    l'a fait pour Strata ; le recopier, non.
  - Si une opération manque dans ggml pour une puce (par exemple l'indexeur de QSA), on l'exprime avec des opérations
    existantes, ou on l'ajoute dans **notre** copie figée de ggml. Ce code est à nous ; la licence MIT le permet.
- **Précédent.** Ollama annonce en mai 2025 un moteur « qui utilise directement la bibliothèque de tenseurs GGML
  depuis Go », pour « confiner le rayon d'action de chaque modèle à lui-même ». llama.cpp n'y reste qu'en secours.

---

## 4. L'architecture recommandée

### 4.1 Les couches

```
Lumen (React)  ──HTTP──►  Node (plugins Vite, agent/)  ──HTTP──►  moteur Python (un processus par modèle chargé)
                          · bibliothèque de modèles            · partie COMMUNE (sans MLX) :
                            (~/.lumen/modeles + Ollama repris)    gguf, catalogue, tokeniseur, gabarit, outils,
                          · téléchargements Hugging Face          serveur, générateur, politique du cache,
                          · recherche web, lecture de pages       lecteur disque, planificateur
                          · traduction API Ollama → OpenAI      · architectures/ : écrites UNE fois contre F
                          · démarrage, arrêt, keep_alive        · calcul/ : F-mlx (Mac) │ F-ggml (PC ; Mac processeur)
                                                                · vision/ : prétraitement NumPy + encodeurs via F
```

Arborescence cible du moteur. Les noms sont indicatifs ; chaque lot dit les fichiers qu'il crée.

```
lumen_moteur/
  gguf.py  quants.py  grilles_iq.py  tokeniseur.py  gabarit.py  serveur.py  generateur.py  catalogue.py  __main__.py
  es/lecteur.py                  lecture disque : macOS, Linux, Windows (lot S2)
  experts/politique.py           LRU, classes, profils, zones (sorti de cache_experts.py)
  calcul/__init__.py             choix du backend : LUMEN_CALCUL=mlx | mlx-cpu | ggml-cpu | ggml-vulkan | ggml-cuda | ggml-metal
  calcul/interface.py            l'interface F (liste des opérations ci-dessous)
  calcul/mlx/                    F-mlx : enveloppe de poids.py, noyaux.py, blocs actuels
  calcul/ggml/_lib.py            liaisons ctypes vers libggml (version figée)
  calcul/ggml/                   F-ggml : graphes, tampons, ordonnanceur multi-puces, cache KV
  placement.py                   quelle couche ou quels experts sur quelle puce (lot C3)
  architectures/                 llama.py (llama, qwen2, mistral), qwen35.py, gemma4.py, inkling2.py, qwen3.py,
                                 qwen4exp.py, nomic_bert.py…
  outils_appel/                  analyse des appels d'outils et de la réflexion, par famille (lot T2)
  vision/                        qwen35.py, gemma4.py, inkling2.py (lots V1 à V3)
```

### 4.2 L'interface de calcul F (ce que les architectures ont le droit d'utiliser)

MLX et ggml construisent tous deux un graphe paresseux, calculé à la demande. F suit cette forme commune.

- **Entrées et poids** : `entree(np)`, `poids(tenseur_gguf)` (chargé selon le backend), `zeros`.
- **Produits** : `lin(x, w, biais=None)` pour tout format GGUF, `matmul`.
- **Opérations élément par élément** : `add`, `mul`, `scale`, `silu`, `gelu`, `sigmoid`, `softplus`, `tanh`,
  `exp`, `swiglu`, `geglu`.
- **Normes** : `rms_norm` (avec ou sans « +1 »), `layer_norm`, `l2_norm`.
- **Forme** : `reshape`, `permute`, `vue` (tranche), `concat`, `repeat`, `contigu`.
- **Indexation** : `get_rows` (tout format), `set_rows` (écriture du cache KV), `top_k`, `argmax`.
- **Positions** : `rope(x, pos, mode=normal|neox|multi(sections)|vision, base, mise_a_l_echelle)`.
- **Attention** : `attention(q, k, v, causale, fenetre, puits, softcap, echelle)`, soit `flash_attn_ext` (ggml),
  soit `scaled_dot_product_attention` (MLX).
- **Récurrences** : `conv1d_causale` (`ssm_conv`) et `delta_a_porte` (`gated_delta_net` dans ggml, notre noyau
  `gdn` dans MLX).
- **MoE** : `moe(x, experts, ids, poids)`, soit `mul_mat_id` (ggml), soit nos noyaux ou `gather_qmm` (MLX).
- **Synchronisation et mémoire** :
  - `vers_numpy` marque un point d'attente (le routeur).
  - `calculer` et `calculer_async` lancent le calcul.
  - `arene(octets, ou=carte|hote_epingle|cpu)` et `ecrire(arene, decalage, memoryview)` gèrent la mémoire.
  - `cache_kv(type=f16|q8_0)` crée le cache KV.
- **Extensions** : `F.noyau("nom")`, une opération fusionnée propre à un backend, toujours avec un repli générique.

Une **Architecture** expose `charger(gguf, F, plan)`, `etat_neuf()`, `avancer(ids, etat, images=None) → logits`,
`copier_etat()` et, si le modèle en a une, la tête MTP. `generateur.py` ne voit que cela.

### 4.3 Ce qui tourne où

| Machine | Backend par défaut | Repli |
|---|---|---|
| Mac à puce Apple | **F-mlx (Metal)** | F-ggml-metal, si une architecture va plus vite ainsi (mesuré, pas supposé) |
| Mac Intel | F-ggml-cpu (AVX2) | — (MLX demande une puce Apple) |
| PC avec carte NVIDIA | F-ggml-**vulkan** au premier jalon, puis **cuda** quand il est livré et mesuré plus rapide | ggml-cpu |
| PC avec carte AMD ou Intel, ou puce graphique intégrée | F-ggml-**vulkan** | ggml-cpu |
| PC sans carte graphique, petits PC de 4 Go | F-ggml-**cpu** (AVX2, AVX-512 ou NEON selon le processeur) | — |
| Windows sur ARM (Snapdragon X) | F-ggml-cpu (NEON) | Vulkan Adreno : à mesurer |

Le **planificateur** (lot C3) lit les puces par `ggml_backend_dev_*` (type, mémoire libre et totale). Il choisit
ensuite l'une de ces répartitions :

- tout sur la carte ;
- N couches sur la carte et le reste sur le processeur (l'équivalent de `num_gpu` chez Ollama) ;
- les experts sur le processeur et le reste sur la carte ;
- le streaming SSD (§ 5).

Un micro-banc au premier lancement tranche entre Vulkan, CUDA et processeur. Le plan choisi s'affiche dans
`/lumen/api/ps`.

### 4.4 Vitesses attendues sur PC (ordres de grandeur, à mesurer)

La génération est bornée par la mémoire : jetons/s ≈ 0,7 à 0,8 × (bande passante ÷ octets lus par jeton). Ce
rapport est calé sur ce Mac : 17,4 Go à environ 7 jetons/s sous Ollama, soit environ 122 Go/s utiles sur les
153 Go/s du M5.

| Machine | Modèle | Octets lus par jeton | Estimation |
|---|---|---|---|
| PC 4 Go, DDR4 double canal (≈ 35 Go/s), sans carte | Qwen3.5 2B Q4 | ≈ 1,3 Go | 15 à 20 jetons/s |
| PC 16 Go, DDR5 (≈ 70 Go/s), sans carte | Gemma 4 26B-A4B Q4_K_M (≈ 4 milliards de paramètres actifs) | ≈ 2,5 Go | 15 à 20 |
| idem | Qwen3.8 9B Q6_K | 7,6 Go | 6 à 7 |
| RTX 4060, 8 Go (272 Go/s) | Qwen3.8 9B Q4_K_M | ≈ 5,5 Go | 30 à 40 |
| RTX 3060, 12 Go + 32 Go de RAM | Qwen3.8 27B (17,4 Go : environ 11 sur la carte, 6 sur le processeur) | — | 5 à 8 (la part processeur limite) |
| RTX 4090, 24 Go (≈ 1 To/s) | Qwen3.8 27B UD-Q4_K_XL | 17,4 Go | 40 à 55, plus avec le MTP |
| PC 32 Go, NVMe Gen4, carte de 8 Go | Flash-Next Q2_0 (66 Go) | experts ≈ 0,66 Go par jeton (RAM ou SSD) | 8 à 15 |

---

## 5. Experts lus sur le SSD sur PC (mémoire non unifiée)

**Sur Mac**, la mémoire est unique : `preadv` écrit dans l'arène, et la puce graphique lit ces octets tels quels.

**Sur PC**, il y a trois étages :

- le **NVMe** : Gen4 ≈ 7 Go/s, Gen5 ≈ 12 à 14 Go/s ; un SSD SATA plafonne à environ 0,5 Go/s ;
- la **RAM** (DDR4 ≈ 35 Go/s, DDR5 ≈ 70 Go/s en double canal) ;
- la **mémoire de la carte**, reliée par le PCIe 4.0 x16 (≈ 25 Go/s utiles) ou 5.0 (≈ 50 Go/s).

**Conception retenue.** Les politiques restent communes ; seuls le stockage et la lecture changent.

1. **Arène sur la carte** : les experts « chauds », en un seul tenseur ggml `[places, octets]`. `mul_mat_id` reçoit
   pour identifiants les numéros de place, comme nos noyaux Metal aujourd'hui. Une place réunit [gate | up | down] :
   on garde soit trois tenseurs par classe de taille, soit les décalages en octets.
2. **Arène en RAM épinglée** : les experts « tièdes ». On l'alloue avec le type de tampon hôte du backend
   (`ggml_backend_cuda_host_buffer_type`, son équivalent Vulkan). Ce sont des pages verrouillées, que la carte copie
   en DMA.
3. **SSD** : les experts « froids ». On les lit dans l'arène en RAM, puis on les copie vers la carte de façon
   asynchrone (`ggml_backend_tensor_set_async`, sur un flux à part), couche par couche, comme les « zones » actuelles.
4. **Calcul sur le processeur des experts qui sont en RAM.** C'est l'équivalent de `--cpu-moe` chez llama.cpp, géré
   par l'ordonnanceur multi-puces de ggml. Le planificateur arbitre entre « copier vers la carte » et « calculer sur
   place ». Pour 10 experts de 1,38 Mo, copier coûte environ 0,6 ms sur PCIe 4.0, et calculer sur le processeur à
   70 Go/s environ 0,2 ms de lecture de poids.
5. **Puces graphiques intégrées** (Intel Arc, AMD 890M, Strix Halo) : la mémoire y est partagée. Une mémoire Vulkan
   « device-local + host-visible » permet de lire le SSD directement dans l'arène, **comme sur Mac**.

**Lecture disque par système** (lot S2).

| Système | Appel | Équivalent de F_NOCACHE | Contraintes |
|---|---|---|---|
| macOS | `os.preadv` + `fcntl(F_NOCACHE)` (actuel) | F_NOCACHE | décalage aligné sur 16 Ko |
| Linux | `os.preadv` ; option `O_DIRECT` | `O_DIRECT`, sinon `posix_fadvise(DONTNEED)` après lecture | `O_DIRECT` aligne décalage, taille et adresse sur 512 ou 4 096 o |
| Windows | `ReadFile` avec `OVERLAPPED` (décalage), via ctypes ; Python n'a ni `os.pread` ni `os.preadv` sous Windows | `FILE_FLAG_NO_BUFFERING` | décalage, taille et adresse alignés sur le secteur (4 096 o). Lire une plage alignée qui englobe l'expert, et donner au calcul un décalage en octets. |

Les appels à ctypes et `preadv` relâchent le GIL : 8 à 16 fils suffisent à saturer un NVMe, comme sur Mac.
DirectStorage (Windows) et GPUDirect Storage (Linux, cartes de centre de calcul) ne sont pas utiles ici : le premier
passe par Direct3D 12, le second est hors du grand public.

**Pièges propres au PC.**
- **Windows** : si l'on dépasse la mémoire de la carte, le pilote NVIDIA « déborde » en mémoire système et tout
  ralentit sans erreur. Il faut lire le budget par DXGI (MLX l'a ajouté en 0.32.3) et rester dessous.
- **Disque lent** : refuser un modèle géant sur un SATA ou un disque dur, avec un message clair (diagnostic du
  catalogue).
- **Linux** : sans `O_DIRECT`, le cache de pages peut pousser les pages anonymes vers l'échange disque.

**Précédents, à lire seulement pour comprendre** (code d'autrui) :
- llama.cpp : PR #25294 (streaming des experts depuis le disque, ouverte), PR #27861 (cache LRU des experts sur la
  carte), ticket #20757 (trois étages : carte, RAM épinglée, SSD) ;
- projets tiers : moe-cache (Windows Vulkan, AMD et NVIDIA, et Linux) et qwen3.8flashnext-ssdstreaming (« 12 jetons/s
  dans 24 Go », chiffre annoncé par l'auteur).

---

## 6. Ce que Lumen demande à Ollama, et le remplaçant de chacun

Inventaire relevé dans `src/`, `agent/`, `vite.config.ts`, `scripts/` et les installateurs. Les numéros de ligne
sont ceux du 26/11/2026.

| # | Service d'Ollama | Où Lumen s'en sert | Remplaçant | Lot |
|---|---|---|---|---|
| 1 | `GET /api/version` | `src/store.ts:369` (actualisation), `Sidebar.tsx:251`, `agent/bridge.ts:374`, `scripts/doctor.mjs:68` | `/lumen/api/version` servi par Node : versions de Lumen et du moteur | U1 |
| 2 | `GET /api/tags` : modèles, taille, famille, quantification, contexte, capacités | `store.ts:371`, `ModelPicker`, `ModelsView`, `doctor.mjs:70` | Bibliothèque Node (`~/.lumen/modeles` + modèles Ollama repris), en-têtes lus par `python -m lumen_moteur --lister`, étendu à toutes les architectures. Capacités tirées du GGUF : vision = projecteur présent ; outils et réflexion = gabarit ; embedding = architecture bert. | B1 |
| 3 | `GET /api/ps` : chargés, `size_vram`, `expires_at`, `context_length` | `store.ts:369`, `ModelsView`, `ollama.ts:416` (`stableCtx`) | `agent/moteurs.ts`, déjà en place pour `lumen/`, à étendre à plusieurs processus. Empreinte réelle, part sur la carte. | B4 |
| 4 | `POST /api/show` : `model_info`, `template` | `ollama.ts:344` (MTP, MoE, contexte d'entraînement, niveaux de réflexion) | Lu dans l'en-tête GGUF par Node (`moteurs.json`), déjà fait pour `lumen/` | B1 |
| 5 | `POST /api/generate` vide : charger (`keep_alive`, `num_ctx`, `draft_num_predict`, `num_batch`) ou décharger (`keep_alive: 0`) | `ollama.ts:227` et `:234`, `ModelsView:467` et `:474` | `moteurs.ts` (`assurer`, `decharger`), déjà en place pour `lumen/`. `num_batch` est ignoré : le moteur règle seul ses morceaux. | B4 |
| 6 | `POST /api/chat` en flux NDJSON : messages, `images` base64, `thinking`, `tools`, `think` (booléen ou niveau), options `temperature`, `top_p`, `repeat_penalty`, `num_ctx`, `num_predict`, `draft_num_predict` ; `prompt_eval_count`, `eval_count`, durées | `chat.ts:180` (résumé), `chat.ts:739` (réponse), `chat.ts:230` à `:255` (images) | `agent/strata.ts` traduit vers `/v1/chat/completions` du moteur. Le moteur doit savoir : les images (`image_url` en data URL), `repeat_penalty`, `num_predict`, un contexte qui grandit sans recharger (`qsa._agrandir` le fait déjà), le MTP, et **l'arrêt de la génération quand le client coupe** (le proxy de Vite détruit la requête ; `serveur.py:323` intercepte `BrokenPipe`, à vérifier pour chaque famille). | A*, M1, V* |
| 7 | Préchauffage (`num_predict: 1`) et reprise de préfixe | `chat.ts:631`, `ollama.ts:279` | Instantanés de conversation de `generateur.py`, déjà faits, à généraliser à toutes les architectures (y compris les états GDN de qwen35) | A* |
| 8 | Message « exceeds the available context size » | `chat.ts:137` (détection) | Le moteur renvoie une erreur 400 au même libellé ; on en fait un contrat testé | T2 |
| 9 | `DELETE /api/delete` | `ollama.ts:237`, `ModelsView:486` | Bibliothèque Node : supprime le dossier du modèle (ou seulement notre lien, pour un modèle repris d'Ollama, § 9) | B1 |
| 10 | `POST /api/pull`, progression NDJSON, registre `registry.ollama.ai` et `hf.co/…` (projecteur de vision automatique) | `src/lib/pull.ts:41`, `Onboarding`, outil d'agent `install_model` (`src/lib/agent.ts:45`), `install.ps1:148` à `:156` | Téléchargement Hugging Face par Node : URL `resolve`, reprise par `Range`, SHA-256 lu dans l'API de l'arbre du dépôt (`lfs.oid`), projecteur `mmproj` choisi automatiquement, **même format de progression**, annulation, contrôle de l'espace disque, refus clair des dépôts à accès restreint | B2 |
| 11 | Bibliothèque d'Ollama (noms `qwen3:4b`, `gemma4:12b`…) | `src/lib/hardware.ts:72` et suivantes (catalogue de 36 modèles + non censurés), `models.ts:60`, consignes `agent.ts:220` (« ollama pull ») | Catalogue Hugging Face : dépôt, fichier, révision, SHA-256, projecteur, taille. Il ne propose que les architectures prises en charge, avec leur palier de RAM. | B2 |
| 12 | `POST /api/me` : compte relié | `src/lib/web.ts:17`, `SettingsDialog.tsx:34` et `:193` à `:213` | **Supprimé** : plus de compte | B3 |
| 13 | `POST /api/experimental/web_search` | `web.ts:64` (repli actuel : Wikipédia) | Recherche sans compte par Node (§ 7) | B3 |
| 14 | `POST /api/experimental/web_fetch` | `web.ts:87` (repli actuel : `fetch_url` du pont) | Le pont local `fetch_url` (`agent/bridge.ts:86`, refuse déjà les adresses locales et privées) + extraction du texte principal et des liens côté Node | B3 |
| 15 | Embeddings (`/api/embed`) | **Jamais appelé.** Seule la page Modèles affiche « Embeddings » et retire nomic-embed-text des modèles de discussion (`ModelsView:431`, `models.ts:26`) | `/v1/embeddings` et `/lumen/api/embed` dans le moteur, architecture nomic-bert (tokeniseur WordPiece). Priorité basse. | E1 |
| 16 | Vision (projecteurs « clip ») | `chat.ts:230`, `supportsVision` (`models.ts`) | Encodeurs d'images du moteur, un par famille | V1 à V3 |
| 17 | MTP (`draft_num_predict: 4`) | `ollama.ts:304` (×1,8 à ×2 mesuré sur Qwen3.8 27B) | MTP du moteur pour qwen35 et gemma4 | M1 |
| 18 | En coulisse : détection des puces, répartition des couches (`num_gpu`), attention flash, cache KV `q8_0` (réglés dans `~/Library/LaunchAgents/sh.brew.ollama.plist`), file d'attente, plusieurs modèles chargés | — | Planificateur (C3), cache KV `f16` ou `q8_0` (C2), une génération à la fois par modèle, plusieurs processus (B4) | C2, C3, B4 |
| 19 | Installation et démarrage d'Ollama | `agent/bridge.ts:366` à `:480` (route `/agent/ollama:658`), `src/lib/setup.ts`, `Onboarding.tsx:17` à `:171`, `install.ps1:100` à `:160`, `scripts/doctor.mjs:65` à `:90` | Installation du moteur : Python portable + paquets + bibliothèques ggml, comme `moteur_mac()` dans `install.sh`. Route `/agent/moteur`. `doctor` vérifie le moteur. | U2, P1 |
| 20 | Réglage « Adresse d'Ollama », proxy `/ollama`, `OLLAMA_URL` | `SettingsDialog.tsx:95` à `:117`, `store.ts:238` et `:344`, `vite.config.ts:11` à `:28` | Supprimés. Plus tard, en option : « moteur sur une autre machine » (écoute réseau + jeton) | U1 |
| 21 | Espace disque de `~/.ollama` | `agent/bridge.ts:360` (`system_info`) | `~/.lumen/modeles` | U1 |
| 22 | Textes de l'interface | `ChatView:151`, `Sidebar:243` à `:284`, `ModelPicker:71`, `ModelsView:39` à `:200`, `chat.ts:406` et `:580`, `README.md` (17 mentions) | Réécrits : « le moteur de Lumen » | U1 |

**Couche de compatibilité.** La façon la moins risquée de basculer : **garder l'API d'Ollama comme contrat interne**,
servie par Node sous `/lumen`. `agent/strata.ts` sert déjà `/api/tags`, `ps`, `show`, `chat` et `generate`. On y
ajoute `pull`, `delete`, `version` et `embed`. `src/lib/ollama.ts` change alors seulement d'adresse de base, et l'on
pourra le renommer plus tard. L'interface ne change presque pas, et les tests de `scripts/test-moteurs.mjs` restent
valables.

---

## 7. Recherche web sans compte

**Le constat.** Aucune solution n'égale aujourd'hui la recherche d'Ollama (l'index d'un moteur commercial) tout en
étant gratuite, sans compte, fiable et autorisée par ses conditions d'utilisation. DuckDuckGo bloque les robots :
consigne de l'utilisateur, on ne le contourne pas.

**Proposition, par défaut et sans compte.**
1. **Mwmbl** : `https://api.mwmbl.org/api/v2/search/?q=…`. Sans clé, 1 000 requêtes par mois et par adresse IP, à
   1 requête par seconde. L'index est libre (AGPL-3.0) mais petit : la qualité est à mesurer.
2. **Wikipédia** fr et en (déjà là), avec Wikidata pour les faits.
3. **Sources spécialisées gratuites sans clé**, choisies selon l'intention de la question :
   - Open-Meteo (déjà là) ;
   - OpenStreetMap Nominatim (1 requête par seconde, User-Agent obligatoire) ;
   - OpenAlex et arXiv (sciences) ;
   - Hacker News via Algolia ;
   - Stack Exchange (300 requêtes par jour sans clé) ;
   - GitHub (60 requêtes par heure sans jeton).
4. **Lecture d'une page** (`web_fetch`) : entièrement locale. Le pont existant télécharge la page, puis on extrait le
   titre, le texte principal et les liens. Readability de Mozilla (Apache-2.0) sur linkedom (ISC), avec des limites :
   5 Mo, 15 s, HTML ou texte.

**En option, dans Réglages → Recherche Internet**, au choix de l'utilisateur :
- **une clé à coller** : Brave Search (carte bancaire exigée depuis février 2026), Marginalia (clé par e-mail, usage
  non commercial, CC-BY-NC-SA), Mwmbl avec clé (2 000 requêtes par mois) ;
- **Firecrawl « Keyless »** : sans compte, avec un plafond quotidien par adresse IP. C'est un service tiers : vérifier
  ses conditions avant de l'activer par défaut ;
- **SearXNG local** : métamoteur libre (AGPL), lancé à part par Lumen, sans être lié à son code. Il interroge des
  moteurs grand public depuis la machine de l'utilisateur ; leurs conditions et protections anti-robots
  s'appliquent : jamais de contournement, DuckDuckGo désactivé.

**Critère de choix du réglage par défaut** (lot B3). On mesure 20 questions types (actualité, prix, horaires, sport,
technique, local) et on compte celles qui ont au moins un résultat pertinent dans les 5 premiers, pour chaque chaîne.

---

## 8. Les modèles de l'utilisateur, et l'ordre des architectures

Relevé dans les en-têtes GGUF de `~/.ollama/models/blobs`, sur le processeur seulement. Les 10 noms d'Ollama
correspondent à 9 fichiers distincts : WhiteRabbitNeo et `mon-ia` partagent le même.

| Nom dans Ollama | Architecture | Fichier (+ projecteur) | Formats | Particularités |
|---|---|---|---|---|
| `hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q4_K_XL` (**modèle principal**) | `qwen35` | 17,4 Go + 0,93 | Q5_K, Q4_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q3_K, IQ3_S | 64 couches + 1 MTP ; hybride : GDN sur 3/4, attention complète sur 1/4 (24 têtes, 4 KV, dimension 256, RoPE multi-sections [11, 11, 10, 0]) ; vision (ViT de 27 blocs, BF16) ; contexte 262K |
| `hf.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF:Q6_K` | `qwen35` | 7,6 Go + 0,62 | Q6_K | 32 + 1 couches, MTP, vision |
| `hf.co/HauhauCS/Gemma4-26B-A4B-…-MTP:Q4_K_M` | `gemma4` (MoE) | 16,8 Go + 1,19 | Q4_K, Q8_0, Q5_0, Q6_K | 128 experts, 30 couches, fenêtre glissante de 1 024, vision ; MTP d'après le nom du dépôt (aucune clé `nextn_predict_layers` dans l'en-tête : où est la tête, à voir en A3) ; tokeniseur `gemma4` (pas du BPE gpt2) ; 38 jetons/s sous Ollama |
| `hf.co/HauhauCS/Gemma4-12B-QAT-…:Q4_K_M` | `gemma4` (dense) | 7,4 Go + 0,18 | Q4_K, Q6_K | 48 couches, fenêtre de 1 024 ; projecteur à clés vision + audio, mais 0 bloc ViT déclaré (encodeur d'un autre type, à étudier en V2) |
| `inkling-2-mini-uncensored:q4_k` | `inkling2_loop` (MoE) | 16,5 Go + 0,64 | Q4_K, Q5_0, Q8_0 | 128 experts de 1,8 milliard, top-8 ; 24 couches dont 6 à 18 **bouclées 3 fois** ; attention relative + fenêtre de 1 024 (motif) ; convolutions courtes ; requêtes de résidu ; plafonnement doux des logits ; contexte 1M ; vocabulaire de 201K ; vision 23 blocs. **La plus exotique.** |
| `huihui_ai/qwen2.5-coder-abliterate:7b` (modèle de test de l'utilisateur) | `qwen2` | 4,7 Go | Q4_K, Q6_K | — |
| `WhiteRabbitNeo/…-Qwen-2.5-Coder-7B`, `mon-ia` | `qwen2` | 4,5 Go (même fichier) | Q4_0, Q6_K | gabarit Ollama ChatML simple ; `params` (`num_ctx` 8192, température 0,4 pour `mon-ia`) |
| `hf.co/BaronSecurity/…BaronLLM…Q6_K_GGUF` | `llama` | 6,6 Go | Q6_K | Llama 3.x 8B, contexte 128K |
| `nomic-embed-text` | `nomic-bert` | 0,27 Go | F16 | embeddings, tokeniseur `bert` (WordPiece) |

**Ordre de priorité** : d'abord ce que l'utilisateur utilise, de la plus simple à la plus exotique ; ensuite ce qui
est le plus courant.

1. **A1 · `llama` + `qwen2`** : le transformeur classique. Il couvre aussi Mistral 7B, Mistral-Nemo et les distillats
   DeepSeek-R1 du catalogue. C'est la plus simple, et le modèle de test de l'utilisateur. Elle sert à valider F et
   les deux backends.
2. **A2 · `qwen35`** : le modèle principal. Il réutilise notre GDN de qwen4exp ; ggml a `GATED_DELTA_NET` sur
   processeur, CUDA, Vulkan et Metal. Puis **M1** (MTP) et **V1** (vision).
3. **A3 · `gemma4`** (dense et MoE), puis **V2** (vision ; l'audio plus tard).
4. **A5 · `inkling2_loop`**, puis **V3**.
5. **E1 · `nomic-bert`** (embeddings, non utilisés aujourd'hui).
6. **A4 · `qwen3` / `qwen3moe` / `gemma3`** : le gros du catalogue actuel (qwen3 ×6, gemma3 ×5, qwen3-coder 30B).
   Peu de travail une fois A1 et A3 faits.
7. **A6 · `qwen4exp` sur F** : les modèles géants sur PC.
8. **A7 · `mistral3`** (Mistral Small 3.2, vision), **`gpt-oss`** (MoE, MXFP4, puits d'attention), **`qwen3vl`**,
   `moondream` (catalogue).

---

## 9. Reprendre les modèles d'Ollama sans les retélécharger

**Ce qu'on trouve sur le disque**, dans `~/.ollama/models`, sous Ollama 0.40.18 :

- `blobs/sha256-<64 hex>` : les fichiers eux-mêmes (GGUF du modèle, GGUF du projecteur, `template`, `params`,
  `system`, `license`) et, depuis la 0.40, les manifestes eux-mêmes.
- `manifests/<hôte>/<espace>/<modèle>/<étiquette>` : l'ancien format, des fichiers JSON. L'hôte vaut par exemple
  `registry.ollama.ai` ou `hf.co`.
- `manifests-v2/<hôte>/<espace>/<modèle>/<étiquette>` : le nouveau format, des **liens symboliques** vers un manifeste
  rangé dans `blobs/`. L'hôte vaut `ollama.com` ou `hf.co`. Par exemple, `inkling-2-mini-uncensored/q4_k` n'existe
  que là.
- `metadata/sha256-*.json` : les clés GGUF mises en cache par Ollama, sans utilité pour nous.
- Types de couches : `application/vnd.ollama.image.model`, `.projector`, `.template`, `.params`, `.system`,
  `.license`.

**Méthode** (lot B1).

1. **Lister.** On lit `manifests-v2`, puis `manifests`, et l'on dédoublonne par empreinte. Sous Windows, le dossier
   est `%USERPROFILE%\.ollama\models` ; les liens de `manifests-v2` y sont peut-être des fichiers : on traite les
   deux cas. `OLLAMA_MODELS` peut aussi déplacer ce dossier.
2. **Ranger sans copier.** On crée `~/.lumen/modeles/<nom>/` avec `modele.gguf` et `mmproj.gguf` en **liens physiques**
   vers les blobs. On reste ainsi sur le même volume, à +0 octet ; et si un jour Ollama ou ses dossiers disparaissent,
   les données restent. Si le lien physique est impossible (autre volume), on garde une référence vers le blob et
   l'on avertit.
3. **Métadonnées** dans `lumen.json` :
   - le nom d'origine, gardé **comme identifiant**, pour que les conversations existantes retrouvent leur modèle ;
   - la source, l'empreinte et la taille ;
   - `params` (`stop`, `temperature`, `top_p`, `num_ctx`) et `system` ;
   - le gabarit Ollama, pour mémoire. Le moteur utilise le `tokenizer.chat_template` du GGUF ; on signale les cas où
     le gabarit Ollama était différent (`mon-ia`, WhiteRabbitNeo : ChatML simple).
4. **Vérifier.** Le SHA-256 de chaque fichier doit égaler son nom de blob. C'est long sur 79 Go : une vérification
   paresseuse en fond, au premier chargement.
5. **Ne rien effacer.** La désinstallation d'Ollama et la suppression de `~/.ollama` se font au lot U3, **avec l'accord
   explicite de l'utilisateur**, et après vérification que chaque modèle répond dans Lumen.

---

## 10. Tester sans machine Windows ni Linux

### 10.1 Sur ce Mac, sans la puce graphique

- **ggml en mode processeur** (NEON) : le même code que sous Linux ARM64 et Windows ARM64. Les chemins x86 (AVX2,
  AVX-512) ne sont couverts que par l'intégration continue ou par le labo amd64.
- **MLX en mode processeur** (`mx.set_default_device(mx.cpu)`, ou `LUMEN_CALCUL=mlx-cpu`) : les opérations et
  l'affine quantifié sont le même code que les roues `mlx-cpu` de Linux et Windows. Seules les multiplications denses
  diffèrent : Accelerate sur Mac, OpenBLAS sous Linux. Nos noyaux Metal n'y tournent pas, donc repli NumPy ou affine.
- **Parité croisée, automatisée** (`outils/verifier.py --backend …`) : un même GGUF passe par F-ggml-cpu, par
  F-mlx-cpu et par la référence Ollama (R0) ; on compare les mots en mode déterministe et les log-probabilités.
- **Modèles de test** :
  - **petits modèles réels** de 1 Go au plus, pour aller vite ;
  - **GGUF miniatures** à poids aléatoires, un par architecture et par format (lot S4). Ce sont eux qui rendent
    l'intégration continue possible : les exécuteurs ont 14 à 16 Go de RAM et peu de disque.

### 10.2 Les labos déjà en place (`agent/lab.ts`)

- **Linux ARM64 natif** (Ubuntu 26.04, conteneur OrbStack) : installation complète, tests, lecteur `O_DIRECT`, chemins.
- **Linux amd64 sous Rosetta** : vrai code x86. Vérifier `avx2` dans `/proc/cpuinfo` avant de s'y fier pour les noyaux
  AVX2. Piège connu : GNU tar sous Rosetta (bsdtar à la place).
- **Vraie VM Windows 11 ARM** (QEMU/HVF, SSH 127.0.0.1:21022) :
  - `install.ps1`, roues `win_arm64` (`mlx-cpu`, numpy, regex), ggml compilé pour Windows ARM64 ;
  - `ReadFile` sans tampon, processus lancés par `agent/moteurs.ts` (arbre de processus, `taskkill /T`), chemins
    longs, console UTF-8 ;
  - les binaires x64 tournent par l'émulation Prism (la prise en charge d'AVX2 par Prism est à vérifier).
- **Limites des labos** : pas de puce graphique ; donner au moins 8 Go de RAM à la VM.
- **WSL2** n'a pas d'intérêt ici : il faudrait un vrai Windows avec une carte graphique, et la virtualisation imbriquée
  sous QEMU/HVF est incertaine.

### 10.3 Intégration continue GitHub Actions (dépôt public : exécuteurs standard gratuits)

- **Matrice** : `ubuntu-24.04` (x64), `ubuntu-24.04-arm`, `windows-2025` (x64), `windows-11-arm`, `macos-15` (sans
  garantie de Metal sur ces machines virtuelles).
- **Tâches** :
  - tests unitaires (partie commune, F-ggml-cpu, F-mlx-cpu) ;
  - compilation de ggml pour chaque backend (processeur, Vulkan, CUDA et HIP en **compilation seule**) ;
  - tests Vulkan sur **lavapipe**, le pilote Vulkan sur processeur de Mesa : il prouve la justesse, pas la vitesse ;
  - installateurs en mode « à blanc » ;
  - artefacts : bibliothèques signées par SHA-256.
- **Prérequis.** Pouvoir pousser sur `Nixovel/Ia-local`. Aujourd'hui, la clé du Mac (compte ArthurBarvidat) n'a pas
  ce droit : question ouverte Q1. En attendant, `act` (nektos) exécute les tâches Linux dans Docker sur ce Mac.

### 10.4 Vrai matériel graphique

- **Vulkan sur ce Mac via KosmicKrisp** (pilote Mesa Vulkan 1.4 conforme sur Metal 4, macOS 26 ou plus ; ce Mac est
  en 27.2). On peut y faire tourner F-ggml-vulkan sur la puce Apple pour **vérifier la justesse**, pas la vitesse,
  **uniquement dans un créneau puce graphique**.
- **NVIDIA et AMD** : aucun moyen sur ce Mac. Deux possibilités :
  - louer une machine à l'heure (Windows + NVIDIA, Linux + AMD) : il faut un compte et un paiement, donc l'utilisateur
    décide (Q2) ;
  - des testeurs, avec `lumen doctor --banc`, qui écrit un rapport local sans rien envoyer tout seul (lot I2).
- **Pour CUDA**, rien ne remplace une vraie carte : il n'existe pas d'émulateur fiable.

---

## 11. Feuille de route : les lots

### Règles pour tous les lots

- **Puce du Mac**
  - « non » : le lot ne touche ni Metal ni MLX sur la puce graphique ; il peut tourner en même temps que n'importe quoi.
  - « créneau » : le lot a besoin de la puce graphique. Le coordinateur le lance seul sur la puce, jamais pendant un
    autre agent qui mesure, avec **un seul gros modèle chargé à la fois** (jamais deux 27B ensemble).
- **Conflits de fichiers.** Deux lots qui touchent le même fichier ne tournent pas en même temps. Les architectures
  vivent chacune dans leur fichier ; les analyseurs d'outils et les pré-découpages s'**inscrivent dans un registre**,
  pour éviter qu'ils se disputent `serveur.py` ou `tokeniseur.py`.
- **Précautions connues**
  - Ne pas modifier `src/store.ts` ni `src/chat.ts` pendant une génération : Vite recharge la page et coupe la réponse.
  - Modifier `agent/bridge.ts` redémarre le serveur.
  - Le hook « Fact-Forcing Gate » refuse la première écriture de chaque fichier : énoncer les faits, puis réessayer.
  - Rien n'est commité sans demande de l'utilisateur, et les commits ne portent pas de ligne Co-Authored-By.
- **Tailles** : S (moins d'une demi-journée d'agent), M (une demi à une journée), L (1 à 3 jours), XL (3 à 6 jours).
- **Mesure de justesse commune.** Comparer avec la référence R0 sur 3 questions × 32 mots, en mode déterministe :
  - au moins **90/96** mots identiques, et les écarts doivent être des quasi-égalités (moins de 0,3 de log-prob
    d'écart chez la référence) ;
  - si R0 a des log-probabilités, écart moyen inférieur à 0,05.

### Vague 0 : tout de suite, en parallèle

**R0 · Références Ollama** · M · Puce du Mac : **créneau** · Dépend de : rien · **À faire AVANT tout retrait d'Ollama**
- *But* : pour chacun des 10 modèles (un à la fois), relever :
  - 3 questions en mode déterministe (température 0, graine fixe), avec les log-probabilités si la version d'Ollama
    les fournit (champ `logprobs`), sinon le texte seul ;
  - les vitesses de génération et de lecture du prompt (2 300 jetons), avec et sans MTP pour qwen35 et gemma4 ;
  - un appel d'outil, une image (qwen35, gemma4, inkling) et un tour suivant (reprise) ;
  - pour qwen2 7B et le 9B : les mêmes vitesses **sur processeur seul** (`num_gpu: 0`), qui serviront de référence à
    F-ggml-cpu.
- *Fichiers* : `moteur/outils/reference_ollama.py` (nouveau), `moteur/mesures/ollama-<modèle>-<date>.json`.
- *Critère* : un fichier par modèle, rejouable par `verifier.py`. La liste exacte des réglages d'Ollama
  (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) est notée dans chaque fichier.

**S1 · Partie commune sans MLX** · M · Puce : non · Dépend de : rien
- *But* : `gguf`, `catalogue`, `tokeniseur`, `gabarit`, `serveur`, `generateur` et `__main__` s'importent **sans MLX**
  (import paresseux du backend). Ajustements Windows : `fcntl` conditionnel, signaux, chemins.
  `requirements-linux.txt` et `requirements-windows.txt`.
- *Fichiers* : `lumen_moteur/__main__.py`, `serveur.py`, `generateur.py` (import de `Modele` → interface),
  `cache_experts.py` (`fcntl` seulement), `moteur/requirements-*.txt`.
- *Critère* :
  - `python -m lumen_moteur --lister` et `tests/test_serveur.py`, `test_generateur.py`, `test_gguf.py`,
    `test_tokeniseur.py` passent **sans MLX installé**, dans le labo Linux ARM64 et dans la VM Windows ;
  - sur Mac, les 50 tests passent toujours (sans la puce : les tests qui en ont besoin sont ignorés ici).

**S2 · Lecteur disque multiplateforme** · L · Puce : non · Dépend de : rien
- *But* : `Lecteur(fichier).lire(decalage, taille, destination)`, avec un réservoir de fils :
  - macOS : `preadv` + F_NOCACHE (actuel) ;
  - Linux : `preadv`, option `O_DIRECT` alignée, sinon `fadvise(DONTNEED)` ;
  - Windows : ctypes `CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)` + `ReadFile` à un décalage ;
  - lecture d'une plage alignée qui englobe la demande, rendant le décalage utile.

  `cache_experts.py` s'en sert à la place de `os.preadv`.
- *Fichiers* : `lumen_moteur/es/lecteur.py` (nouveau), `tests/test_lecteur.py` (nouveau), `cache_experts.py`
  (`_lire` seulement).
- *Critère* :
  - octets identiques à `mmap` sur 1 000 plages aléatoires, alignées ou non, sur Mac, dans le labo Linux et dans la VM
    Windows ;
  - débit mesuré et noté ;
  - sur Mac, verifier Flash-Next toujours à 95/96 (ce dernier point dans un créneau puce).

**S3 · ggml : version figée, compilation, liaisons Python** · XL · Puce : non · Dépend de : rien
- *But* :
  - ggml à un commit figé (archive + SHA-256, mention MIT conservée) ;
  - script de compilation pour macOS ARM64 (processeur, Metal, Vulkan), Linux (variantes processeur, Vulkan, CUDA,
    HIP) et Windows (variantes processeur, Vulkan, CUDA), avec `GGML_BACKEND_DL` : un `.so` ou `.dll` par backend,
    chargé à l'exécution, et les variantes processeur choisies selon le processeur ;
  - liaisons ctypes **écrites par nous** (environ 150 fonctions de `ggml.h`, `ggml-backend.h`, `ggml-cpu.h`), générées
    à partir des en-têtes par un petit script maison.
- *Fichiers* : `moteur/ggml/` (version figée + `LICENSE`), `moteur/outils/compiler_ggml.py`,
  `lumen_moteur/calcul/ggml/_lib.py`, `tests/test_ggml_ops.py`.
- *Critère*, sur Mac en mode processeur :
  - `mul_mat` pour les 24 formats contre les décodeurs de `quants.py` : déquantification identique au bit près,
    produit à moins de 1e-3 d'erreur relative ;
  - `mul_mat_id`, `rms_norm`, `rope` (normal, neox, multi), `flash_attn_ext` (fenêtre, puits, softcap),
    `gated_delta_net`, `ssm_conv`, `get_rows` et `set_rows` contre des références NumPy ;
  - compilation réussie dans le labo Linux ARM64 et dans la VM Windows ARM64.

**S4 · Fabrique de GGUF miniatures** · M · Puce : non · Dépend de : rien
- *But* : écrire des GGUF à poids aléatoires, avec les vrais noms de tenseurs et les vraies clés de chaque architecture
  (llama, qwen2, qwen35, gemma4, inkling2_loop, qwen3, qwen3moe, qwen4exp, nomic-bert) et des formats au choix. Un
  écrivain GGUF suffit (on a déjà le lecteur).
- *Fichiers* : `moteur/tests/fabrique.py`, `moteur/tests/test_fabrique.py`.
- *Critère* : chaque miniature fait moins de 50 Mo, est relue par `gguf.py` et acceptée par le diagnostic du catalogue
  de l'architecture.

**S5 · Interface de calcul F et interface Architecture** · M · Puce : non · Dépend de : rien
- *But* :
  - la liste exacte des opérations (§ 4.2), avec leurs formes et leurs types ;
  - le choix du backend (`LUMEN_CALCUL`) ;
  - le protocole `Architecture` (§ 4.2) branché dans `generateur.py` ;
  - un banc de **parité entre backends** : la même opération sur des entrées aléatoires, comparée entre tous les
    backends disponibles.
- *Fichiers* : `lumen_moteur/calcul/__init__.py`, `calcul/interface.py`, `lumen_moteur/architectures/__init__.py`,
  `tests/test_parite.py`.
- *Critère* : la documentation dans le code est complète ; `test_parite.py` tourne avec un backend factice NumPy (de
  référence).

**B1 · Bibliothèque de modèles et reprise d'Ollama (Node)** · L · Puce : non · Dépend de : rien
- *But* : § 9, plus `GET /lumen/api/tags`, `show` et `delete` pour **tous** les modèles de la bibliothèque (capacités
  tirées du GGUF). `moteurs.ts` liste `~/.lumen/modeles` en plus de `LUMEN_MODELES_DIRS`.
- *Fichiers* : `agent/bibliotheque.ts` (nouveau), `agent/moteurs.ts` (liste), `agent/strata.ts` (routes),
  `scripts/test-moteurs.mjs` (faux arbre `~/.ollama` avec les deux formats de manifestes).
- *Critère* :
  - les 10 modèles d'Ollama apparaissent dans la liste du moteur avec leurs capacités exactes (vision là où il y a un
    projecteur, outils et réflexion d'après le gabarit), **sans aucun octet copié** (`du` inchangé) ;
  - `delete` d'un modèle repris ne touche pas aux blobs d'Ollama ;
  - `test-moteurs.mjs` passe entièrement.

**B2 · Téléchargements Hugging Face et nouveau catalogue** · L · Puce : non · Dépend de : rien (B1 pour ranger)
- *But* : `POST /lumen/api/pull` (§ 6, n° 10) et le catalogue de `hardware.ts` réécrit en entrées Hugging Face :
  dépôt, révision figée, fichier, SHA-256, projecteur, taille, palier de RAM, architecture. Seules les architectures
  prises en charge sont proposées ; les autres sont marquées « bientôt ». Le même code sert `install.sh` et
  `install.ps1`.
- *Fichiers* : `agent/telechargement.ts` (nouveau), `agent/strata.ts` (route), `src/lib/hardware.ts` (catalogue),
  `src/lib/models.ts` (`prettyName` des nouveaux noms), `src/lib/pull.ts` (rien, ou presque : même progression).
- *Critère* :
  - télécharger un petit modèle (Qwen3.5 0,8B Q4, environ 0,5 Go) avec coupure et reprise : SHA-256 juste, progression
    affichée dans l'aperçu ;
  - l'outil d'agent `install_model` fonctionne ;
  - un dépôt à accès restreint est refusé avec un message clair.

**B3 · Recherche web et lecture de pages sans compte** · L · Puce : non · Dépend de : rien
- *But* : § 7. `/agent/web/search` et `/agent/web/fetch`. Retrait de `/api/me` et de la section « compte Ollama ».
- *Fichiers* : `agent/web.ts` (nouveau), `agent/bridge.ts` (montage de la route seulement), `src/lib/web.ts`,
  `src/components/SettingsDialog.tsx` (section Recherche Internet).
- *Critère* :
  - fonctionne sans aucun compte ;
  - le banc de 20 questions est mesuré pour chaque chaîne, et le réglage par défaut retenu au vu des chiffres ;
  - aucune requête vers DuckDuckGo ;
  - les adresses locales et privées sont toujours refusées par `fetch`.

### Vague 1 : le socle de calcul

**C1 · F-mlx** · L · Puce : **créneau** pour la non-régression · Dépend de : S5
- *But* : envelopper `poids.py`, `noyaux.py` et les blocs dans F, avec un repli processeur (affine ou NumPy) pour les
  formats sans affine exact, afin de tester en `mlx-cpu`. qwen4exp passe par l'interface `Architecture`, sans toucher
  à ses blocs optimisés.
- *Fichiers* : `lumen_moteur/calcul/mlx/*`, `modele.py` (devient `architectures/qwen4exp.py` ou l'enveloppe).
- *Critère* :
  - Flash-Next : verifier 95/96, banc à au moins 15 jetons/s en mode rapide ;
  - CYBER-FROST 94/96 ;
  - tous les tests actuels passent.

**C2 · F-ggml processeur** · XL · Puce : non · Dépend de : S3, S5
- *But* :
  - construction des graphes depuis Python ;
  - poids GGUF en `mmap` direct pour le processeur (aucune copie) ;
  - cache KV `f16` ou `q8_0` ;
  - ordonnanceur multi-puces (`ggml_backend_sched`) prêt pour la carte ;
  - **réutilisation des graphes** en génération (entrées par tenseurs d'indices), pour limiter le coût de ctypes ;
  - lancement des calculs dans un fil à part.
- *Fichiers* : `lumen_moteur/calcul/ggml/*`.
- *Critère* :
  - `test_parite.py` : F-ggml-cpu = référence NumPy et = F-mlx-cpu, aux tolérances près ;
  - coût de construction plus lancement d'un graphe de génération de 28 couches **inférieur à 1 ms** une fois réutilisé
    (mesuré).

**C3 · Planificateur de placement** · L · Puce : non · Dépend de : S3
- *But* : § 4.3. Lire les puces et leur mémoire, choisir le plan, prévoir un micro-banc au premier lancement, et
  exposer le plan dans `/lumen/api/ps`.
- *Fichiers* : `lumen_moteur/placement.py`, `tests/test_placement.py` (fausses listes de puces).
- *Critère* : plans justes sur 12 machines fictives (4 Go sans carte, iGPU, 8, 12 et 24 Go de VRAM, modèles denses,
  MoE et géants). Jamais plus de 90 % de la mémoire de la carte, et jamais plus que le budget DXGI sous Windows.

**T1 · Tokeniseurs** · L · Puce : non · Dépend de : rien
- *But* : pré-découpages `llama-bpe`, `qwen2` et `inkling2` ; types `gemma4` et `bert` (WordPiece) ; jetons spéciaux
  et `add_bos` selon l'en-tête.
- *Fichiers* : `lumen_moteur/tokeniseur.py` (registre), `tokeniseurs/*.py` (nouveaux), `tests/test_tokeniseur.py`.
- *Critère* : mêmes jetons qu'Ollama pour chaque modèle de l'utilisateur, sur 200 textes (français, code, emoji,
  chiffres), mesuré par `prompt_eval_count` ou par la tokenisation d'Ollama tant qu'elle est là.

**T2 · Gabarits, appels d'outils et réflexion, par famille** · L · Puce : non · Dépend de : rien
- *But* : un analyseur inscrit au registre par famille :
  - Qwen3.8 (XML, actuel) ;
  - Qwen2.5 (`<tool_call>{json}</tool_call>`) ;
  - Llama 3 (JSON) ;
  - Gemma 4 (son format d'outils et de réflexion) ;
  - Inkling 2.

  Niveaux de réflexion (`think` booléen ou niveau). Le contrat d'erreur « exceeds the available context size ».
- *Fichiers* : `lumen_moteur/outils_appel/*.py` (nouveaux), `serveur.py` (registre seulement), `tests/test_outils.py`.
- *Critère* : pour chaque famille, 10 sorties réelles relevées pendant R0 (avec outils et réflexion) sont découpées
  exactement comme Ollama les rendait.

**B4 · Gestionnaire de moteurs : tous les modèles** · M · Puce : non · Dépend de : B1
- *But* :
  - plusieurs processus moteur (ports dynamiques), dans un budget mémoire ; par exemple un modèle de discussion et un
    modèle d'embeddings ;
  - `keep_alive` par modèle, une génération à la fois par modèle ;
  - sous Windows : chemin `Scripts\python.exe` et arrêt de l'arbre de processus.
- *Fichiers* : `agent/moteurs.ts`, `scripts/test-moteurs.mjs`.
- *Critère* : nouveaux cas de test : deux petits modèles ensemble ; un gros qui chasse les autres ; Windows simulé.

### Vague 2 : les architectures

Pour chaque lot A, la justesse se travaille **sur F-ggml-cpu**, sur ce Mac et sans la puce. On la confirme ensuite
sur F-mlx dans un créneau, où l'on mesure aussi la vitesse.

**A1 · llama + qwen2** · L · Puce : créneau (fin) · Dépend de : C2, T1, T2, S4 (C1 pour la mesure Mac)
- *Fichiers* : `architectures/llama.py`, `tests/test_arch_llama.py`.
- *Critère* :
  - qwen2.5-coder-abliterate 7B et BaronLLM 8B : justesse commune contre R0 ;
  - le mode Agent de Lumen appelle `list_dir` ;
  - sur Mac (MLX), au moins 0,9 fois la vitesse d'Ollama en génération et en lecture du prompt ;
  - F-ggml-cpu à au moins 0,9 fois Ollama `num_gpu: 0`.

**A2 · qwen35 (texte)** · XL · Puce : créneau · Dépend de : A1
- *But* : couches GDN (`ssm.*` : inner 6 144, 16 groupes, état 128, 48 têtes, convolution 4) ; attention complète à
  porte toutes les 4 couches, RoPE multi-sections ; instantanés de conversation (états GDN compris).
- *Fichiers* : `architectures/qwen35.py`. Réutilise les noyaux `gdn` côté MLX.
- *Critère* : Qwen3.8 27B et 9B : justesse commune ; sans MTP, au moins 0,9 fois Ollama sans MTP ; reprise d'une
  conversation de 5 000 jetons en moins de 2 s.

**M1 · MTP (qwen35, puis gemma4)** · L · Puce : créneau · Dépend de : A2 (puis A3)
- *Critère* : sortie **identique** avec et sans MTP en mode déterministe ; génération au moins 1,6 fois plus rapide
  sur texte (Ollama : 1,8 à 2) ; au moins 0,9 fois Ollama avec MTP.
- *État au 28/11/2026 (qwen35 fait ; gemma4 reste)* :
  - code : `architectures/qwen35_mtp.py` (tête : plongement d'abord, état caché après output_norm comme llama.cpp,
    cache KV propre), `Qwen35.verifier` / `retenir` (vérification en une passe ; caches KV gardés, états GDN recalculés
    depuis l'état d'avant et les projections de la passe), `speculation.py` (un tirage du modèle par jeton écrit : loi
    exacte, et même sortie que sans MTP à graine égale ; n automatique de 1 à 4, ou jeton par jeton quand le brouillon
    ne paie pas), `generateur.py`, `calcul/mlx/noyaux_multi.py` (passes de 2 à 5 jetons calculées ligne par ligne AU
    BIT PRÈS comme un jeton seul : gemvn, porte-haut, attention ; tête de brouillon en 2 bits + 32 candidats exacts),
    serveur (`--mtp non`, `draft_num_predict`, `/props` → `lumen_mtp`), mesures : `outils/mesure_mtp.py` ;
  - justesse : même sortie avec et sans MTP (miniatures sur numpy, ggml-cpu, mlx-cpu et la puce, états compris ; vrais
    9B et 27B sur la puce, 5 tests R0 chacun) ; textes du 9B identiques à R0 sur toute leur longueur ;
  - 9B (`mesures/mtp-…Qwen3.8-9B…-20261128-143215.json`) : avec MTP 24,8 / 28,5 / 33,3 / 29,4 / 33,9 jetons/s (court,
    histoire, code, long, suite), ×1,35 à ×1,82 sur notre moteur sans MTP, 1,35 / 1,21 / 1,06 / 0,99 / 1,05 fois Ollama
    avec MTP remesuré le même jour ; acceptation 47 à 81 % ;
  - 27B (`mesures/mtp-…Qwen3.8-27B…-20261128-142143.json`, la machine échangeait sur le disque) : avec MTP 10,8 / 8,4 /
    10,4 / 8,7 / 10,3 jetons/s, ×1,33 à ×2,10 sur notre moteur sans MTP, 1,10 / 1,01 / 0,66 / 0,70 / 0,56 fois Ollama
    avec MTP remesuré juste après (9,8 / 8,4 / 15,7 / 12,5 / 18,5) ;
  - reste : vérifier 3 jetons et plus coûte trop (9B : 1,21 / 1,56 / 1,80 fois un jeton pour 3, 4, 5 ; 27B : 1,51 /
    1,94 / 2,36) : chaque ligne doit reprendre l'arithmétique de gemv1 au bit près, et les parts de x relues à chaque
    groupe de lignes, plus les décodages des formats K, saturent registres et calcul ; n reste donc à 1 ou 2, et les
    textes à forte acceptation (code, reprise) restent sous Ollama sur le 27B. Le chemin d'un jeton de qwen35 que
    prépare O2 (rejeu, norme dans le GEMV) devra garder sa variante de 2 à 5 jetons identique au bit près
    (tests/test_mtp_puce.py le vérifie). Puis gemma4.
- *Lot O3a (28/11/2026 au soir ; Qwen3.8 27B seulement, Phi-3.5 abandonné après la suppression du modèle)* :
  - sans MTP : verifier_r0.vitesse, 3 processus neufs, Ollama remesuré juste après, aucun échange sur le disque
    (`mesures/creneau-puce-20261128-o3a.json`). Cache f16 : 7,10 j/s ; cache q8_0 : 7,09 j/s. Ollama : 7,05 j/s,
    soit 1,007 et 1,006 fois. Avec les noyaux d'avant le lot, dans le même créneau : 6,49 j/s (0,92 fois) ;
  - avec MTP (`mesures/mtp-…27B…-20261128-220241.json`), en j/s (court, histoire, code, long, suite) :
    - notre moteur : 12,42 / 11,85 / 15,22 / 12,74 / 14,99 ;
    - Ollama avec MTP, remesuré juste après : 12,88 / 10,74 / 17,0 / 13,13 / 19,17 ;
    - rapport : 0,96 / 1,10 / 0,90 / 0,97 / 0,78 ;
    - la sortie est la même avec et sans MTP sur les cinq tests ;
  - coût d'une vérification de 2, 3, 4 et 5 jetons : 1,04 / 1,16 / 1,57 / 2,07 fois un jeton (avant : 1,08 / 1,49 /
    1,93 / 2,35). Le réglage choisit n = 2 presque toujours ;
  - ce qui a compté :
    - la réserve de tampons libres de MLX, bornée à 1 Go, et les poids câblés en mode Rapide
      (`qwen35._regler_memoire`, extension « reserve_memoire »). Sans cela, la lecture d'un long prompt gardait 5 à
      7 Go de tampons, et chaque série faisait échanger 4 à 5 Go sur le disque (3 à 5 j/s) ;
    - attention1 sur cache q8_0 (blocs lus tels quels) : 143 ms par jeton au lieu de 154 ;
    - la chauffe au chargement (`CHAUFFE_PUCE`, + 3 s de chargement) : avant, les noyaux étaient compilés pendant les
      premiers jetons (1,8 s) ;
    - pour les passes de 2 à 5 jetons, dans `noyaux_multi` :
      - les ordres 4 à 6 (Q4_K, Q5_K, Q6_K : une part par quarts, x gardé pour un groupe de jetons, sommes de x
        précalculées, x en mémoire partagée), réglés par `REGLAGES_K` ;
      - `gemv_iq4xs` ;
      - le porte-haut à formats mélangés, pour 1 à 2 jetons ;
  - identité au bit près : la puce ne fusionne une multiplication et une addition (fma) qu'à l'intérieur d'une même
    instruction. Une variante doit donc garder les expressions de `produit()` dans les mêmes instructions ;
  - reste à faire :
    - la vérification de 4 et 5 jetons (1,6 et 2,1 fois un jeton ; il faudrait environ 1,35 et 1,5 pour suivre
      Ollama sur « suite » et « code ») : avec l'identité imposée, la lecture de x dans le cache de la puce et les
      registres bornent ces passes ;
    - l'attention à groupes de clés pour G = 1 ou 2 (`ATT1_KG_MAX`) est écrite et juste, mais coupée faute de modèle
      à mesurer.

**A3 · gemma4 (dense et MoE)** · XL · Puce : créneau · Dépend de : A1, T1 (`gemma4`)
- *But* : fenêtre glissante de 1 024 et couches globales ; MoE à 128 experts ; spécificités des normes et du
  plafonnement doux d'après l'en-tête.
- *Fichiers* : `architectures/gemma4.py`.
- *Critère* : 12B et 26B-A4B : justesse commune ; 26B-A4B à au moins 0,9 fois Ollama (38 jetons/s mesurés le
  25/11/2026).

**A4 · qwen3, qwen3moe, gemma3** · L · Puce : créneau (court) · Dépend de : A1, A3
- *Critère* : un modèle du catalogue par architecture, justesse contre llama.cpp (outil de test seulement, jamais
  livré, comme `lancer.sh`).

**A5 · inkling2_loop** · XL (risque élevé) · Puce : créneau · Dépend de : A1, T1 (`inkling2`)
- *But* : couches bouclées 6 à 18 (×3) et leurs contrôles (`loop_*_ctrl_*`) ; attention relative, fenêtre et puits ;
  convolutions courtes (`shortconv.l_cache` = 4) ; requêtes de résidu (`attn_res`, bloc de 6) ; activation « situ » ;
  plafonnement doux à 30 ; écrêtage q/k. La sémantique se lit dans l'implémentation d'Ollama, pour comprendre
  seulement.
- *Fichiers* : `architectures/inkling2.py`.
- *Critère* : justesse commune contre R0 ; au moins 0,9 fois Ollama (22 jetons/s mesurés).

**V1 · Vision qwen35** · L à XL · Puce : créneau · Dépend de : A2
- *But* : image en base64 → décodage (Pillow), redimensionnement en tuiles, ViT de 27 blocs, fusion, positions 3D de
  la RoPE multi-sections.
- *Fichiers* : `lumen_moteur/vision/qwen35.py`, `vision/commun.py`, `serveur.py` (champ `image_url`),
  `agent/strata.ts` (`images` → `image_url`).
- *Critère* : 5 images types. Le texte écrit dans une image (OCR) est rendu **exactement** ; les descriptions sont
  jugées équivalentes à R0.

**V1 bis · Vision qwen4exp (Qwen3.8-Flash-Next)** · M · Puce : créneau · Dépend de : V1, C1, P4
- *Projecteur* : `mmproj-Qwen3.8-Flash-Next-BF16.gguf`, celui du dépôt du modèle (SC117), 907 542 944 octets. Son
  en-tête est celui du 27B (`qwen3vl_merger`, ViT de 27 blocs de 1 152, 16 têtes, pièces de 16, fusion 2 × 2, aucune
  couche deepstack), sauf `projection_dim = 2560`, le plongement de Flash-Next. `vision/qwen35.py` sert donc tel quel
  (`MODULES["qwen4exp"] = "qwen35"`). `brancher` lit la largeur dans `arch.dim`, ou à défaut dans l'en-tête.
- *Modèle de texte* : d'après `transformers` (`models/qwen4_exp`), les plongements de l'image remplacent ceux des
  `<|image_pad|>`. La PLE hache les ids, donc 248056 (`ple.image_token_id`) à ces places. La M-RoPE est entrelacée
  `[11, 11, 10, 0]`, avec les positions de `get_rope_index` (celles de qwen35). Les requêtes de l'indexeur prennent la
  position 3D de leur jeton. La clé d'un bloc prend la position 3D de son **premier** jeton (`group_starts`). Pas de
  deepstack.
- *Fichiers* :
  - Mac : `modele.py` (`Etat.rope`, `Etat.decalage`, plongements à la place des `<|image_pad|>`), `blocs/qsa.py`
    (`_rope_3d`), `architectures/qwen4exp.py` ; `__main__.py` charge F-mlx pour le seul projecteur ;
  - PC : `architectures/qwen4exp_f.py` (`_plan_rope`, `_positions`, indexeur en `multi_entrelace` quand une passe
    contient des jetons d'image) ;
  - commun : `qwen35.verifier_images` et `qwen35.inserer_plongements` ;
  - tests : `tests/test_vision_qwen4exp.py`.
- *Critère* : les deux chemins donnent les mêmes logits sur la miniature avec images (`TestCheminMlx`, créneau puce).
  Sur le vrai modèle, il décrit juste 3 images (dont une capture d'écran) ; le texte seul ne recule pas.
- *Mesures* (07/12/2026, Mac M5 de 32 Go, IQ3_XXS, mémoire « rapide », sans réflexion) :
  - la capture d'écran est recopiée exactement ;
  - le robot est bien décrit, et la fenêtre placée du bon côté sur l'image en miroir ;
  - les formes : 7 cercles et 4 carrés sont comptés justes avec la réflexion, mais « 6, 4 » sans elle ;
  - encodage : 12 s pour 1 024 jetons (8,0 s pour l'encodeur seul), 4,0 s pour 680, 2,7 s pour 532 ;
  - premier mot : 12,7 à 22,7 s, dont environ 10 s de lecture du prompt (les experts lus sur le SSD) ;
  - génération : 10,4 à 13,3 jetons/s ;
  - texte seul : mêmes réponses qu'avant, à vitesse égale ou meilleure.
  Sur ggml-cpu (chemin PC, essayé sur ce Mac), une image de 64 jetons est encodée en 8,2 s, le prompt est lu en
  20,9 s, la génération va à 3 jetons/s, et la réponse est juste.

**V2 · Vision gemma4** · L · Puce : créneau · Dépend de : A3. Même critère ; l'audio du 12B vient plus tard.

**V3 · Vision inkling** · L · Puce : créneau · Dépend de : A5. Même critère.

**E1 · Embeddings nomic-bert** · M · Puce : non · Dépend de : C2, T1 (`bert`)
- *Critère* : vecteurs à cosinus de plus de 0,999 avec Ollama (relevés pendant R0) ; `/v1/embeddings` et
  `/lumen/api/embed`.

### Vague 3 : le Mac sans Ollama

**U1 · Bascule de l'interface** · L · Puce : non (test final en créneau) · Dépend de : B1 à B4, A1, A2, A3, V1
(A5 et V3 peuvent suivre : Inkling reste visible avec « bientôt »)
- *But* : tout passe par `/lumen` ; le proxy `/ollama` sort de `vite.config.ts` ; § 6, n° 1, 20, 21 et 22.
- *Fichiers* : `src/lib/ollama.ts` (adresse de base), `src/store.ts`, `src/chat.ts` (textes et détection d'erreur),
  `src/components/Onboarding.tsx`, `SettingsDialog.tsx`, `Sidebar.tsx`, `ModelPicker.tsx`,
  `src/views/ChatView.tsx`, `ModelsView.tsx`, `src/lib/agent.ts`, `vite.config.ts`, `agent/bridge.ts` (route
  `/agent/ollama` → `/agent/moteur`, `system_info`), `README.md`.
- *Critère* :
  - `grep -ri ollama src agent vite.config.ts` ne trouve plus que le module de reprise (B1) ;
  - typecheck et `npm run build` passent ; `test-moteurs.mjs` passe ;
  - dans l'aperçu : liste, choix, réponse en flux avec réflexion, outil (mode Agent), image, téléchargement,
    suppression, charger et décharger, recherche et lecture web ;
  - **avec Ollama arrêté** (`brew services stop ollama`, réversible), tout marche.

**U2 · Installateurs et diagnostic (Mac)** · M · Puce : non · Dépend de : U1
- *Fichiers* : `install.sh` (le modèle conseillé passe par le catalogue B2), `scripts/doctor.mjs` (vérifie le moteur,
  plus Ollama), `src/lib/setup.ts`.
- *Critère* : installation à blanc et réelle dans un compte macOS neuf, sans Ollama ; `lumen doctor` passe.

**U3 · Retrait d'Ollama de la machine** · S · Puce : non · Dépend de : U1, U2, et **accord explicite de
l'utilisateur**
- *But* : `brew services stop ollama`, puis `brew uninstall ollama`. Suppression de `~/.ollama` **seulement si
  l'utilisateur le confirme** : grâce aux liens physiques de B1, les modèles restent dans `~/.lumen/modeles`.
- *Critère* : après redémarrage du Mac, Lumen marche sans Ollama, et les 79 Go de modèles sont toujours lisibles.

### Vague 4 : PC, puis cartes graphiques, puis modèles géants

**P1 · Paquets et installation Linux et Windows (processeur)** · XL · Puce : non · Dépend de : S1, S3, C2, U1
- *But* :
  - `moteur_linux()` dans `install.sh` et `install.ps1` réécrit sans Ollama : Python portable python-build-standalone
    (x86-64 et ARM64), paquets figés, bibliothèques ggml précompilées et vérifiées par SHA-256 ;
  - le backend Vulkan est toujours installé (léger) ; CUDA est proposé si une carte NVIDIA est détectée ;
  - choix de la variante processeur selon le processeur.
- *Fichiers* : `install.sh` (`moteur_linux`), `install.ps1`, `moteur/requirements-*.txt`, `scripts/doctor.mjs`.
- *Critère* : installation depuis zéro dans le labo Linux ARM64, le labo Linux amd64 et la VM Windows ARM ; Lumen y
  répond avec un petit modèle sur processeur ; `doctor` passe.

**P2 · Vulkan** · L · Puce : créneau (KosmicKrisp) · Dépend de : C2, C3
- *Critère* :
  - `test_ggml_ops.py` et `test_parite.py` passent sur lavapipe (labo Linux, puis intégration continue) ;
  - sur KosmicKrisp (puce du Mac) : A1 juste ;
  - vitesse réelle à mesurer chez un testeur ou sur une machine louée (Q2).

**P3 · CUDA** · M, puis la session de test · Puce : non · Dépend de : C2, C3
- *Critère* : compilation en intégration continue ; sur une vraie carte, au moins la vitesse de Vulkan sur le même
  modèle, sinon Vulkan reste le choix par défaut. MLX-CUDA est mesuré en passant, pour mémoire.
- *État (03/12/2026, PC Windows 11, Ryzen 7 9800X3D, 32 Go, RTX 5080 16 Go)* : `LUMEN_CALCUL=ggml-cuda` marche, avec
  déchargement partiel par couches (`calcul/ggml/carte.py`, en-têtes de `graphe.py` et `calcul.py`). ggml compilé
  sur place avec MSVC + nvcc 12.9 (`outils/compiler_ggml_cuda.ps1`, dossier `build-windows-x64-cuda`, hors de git).
  Mesures (`outils/mesure_carte.py`, question courte, décodage glouton, MTP coupé) :

  | Modèle | Processeur seul | Carte + processeur | Couches sur la carte |
  |---|---|---|---|
  | Qwen3.8 27B UD-Q4_K_XL : génération | 2,7 jetons/s | 7,2 jetons/s | 49 sur 64, tête de sortie comprise |
  | idem : lecture d'un prompt de 2 317 jetons | 38,5 s (60 jetons/s) | 6,4 s (365 jetons/s) | idem |
  | idem, serveur du moteur, MTP actif, 200 jetons en stream | 4,4 jetons/s | 9,5 jetons/s | idem : 12,1 Gio de poids en VRAM, ≈ 4,1 Gio en RAM |

  Justesse : logits à 0,3 près de ceux du processeur sur la même suite imposée, et premier écart au 6ᵉ jeton sur une
  quasi-égalité (deux mots à 0,09 de logit). `tests/test_parite.py` passe avec `LUMEN_PARITE=numpy,ggml-cuda`, toutes
  couches ou moitié sur la carte.
- *Optimisation (03/12/2026, même machine)* : jeton de génération rejoué sur F-ggml (`F.rejouable`, processeur et
  carte) pour gemma4 (`_etape`, caches linéaires lus jusqu'au palier de 1 024 places) et qwen35 (`_etape`, états GDN
  et caches KV écrits sur place ; vérification MTP rejouée, `_etape_verif`) ; ggml recompilé avec `GGML_CUDA_GRAPHS=ON`
  (`LUMEN_GGML_REJEU=0` et `GGML_CUDA_DISABLE_GRAPHS=1` pour comparer). Les tampons de la carte ne sont jamais
  rebranchés dans un graphe rejoué (graphe.py : sinon le CUDA graph capturé lirait les anciennes adresses), les copies
  de sortie suivent leur source (0,35 Gio de VRAM de moins en génération, 0,5 au pic d'un long prompt), et nos
  tenseurs laissent toujours 768 Mio libres (au-delà, en RAM : pas de débordement du pilote). Répartition recalibrée
  sur les mesures (carte.py) : 50 couches au lieu de 49. Justesse : mêmes jetons au bit près avec et sans rejeu, avec
  et sans MTP, sur trois réponses de suite (27B : 80 jetons sur la carte, 40 sur le processeur) ; avec le MTP, un
  quasi-ex-aequo (0,06 de logit au 36ᵉ jeton) peut basculer selon que le réglage automatique le calcule seul ou dans une
  vérification groupée, comme avant ce travail.

  | Qwen3.8 27B, RTX 5080 | Avant (49 couches) | Après (50 couches) |
  |---|---|---|
  | génération, `mesure_carte.py` (MTP coupé) | 7,2 jetons/s (136 ms) | 11,4 jetons/s (86 ms) |
  | serveur du moteur, MTP actif, 200 jetons (2ᵉ requête) | 9,5 jetons/s | 10,6 jetons/s (premier jeton 0,27 s) |
  | serveur, MTP coupé | — | 11,4 jetons/s |
  | prompt de 2 317 jetons | 6,4 s | 3,25 s (49 couches) |
  | VRAM (nvidia-smi, bureau compris) / RAM du moteur | 15,0 Go / 4,4 Go | 14,7 à 14,9 Go / 3,8 à 4,8 Go |
  | pic de VRAM, prompt de 4 096 jetons (vu par CUDA) | 15,88 Gio sur 15,89 | 15,13 Gio |

  Repères : processeur seul 2,7 jetons/s (glouton), 3,5 via Lumen ; Mac M5 ≈ 7. Le 27B reste limité par ses 14 couches
  sur le processeur (≈ 5,4 ms chacune). 52 couches donnent 12,9 jetons/s mais montaient à 16,55 Go pendant un long
  prompt ; 51 renvoyaient déjà des instantanés en RAM sous Lumen (10,2 jetons/s). Avec le MTP, une vérification de
  3 jetons coûte 1,2 à 1,6 fois un jeton (couches du processeur) : sous Lumen, le MTP ne rapporte presque plus rien.
  Adresses stables d'une requête à l'autre (qwen35 `_adopter`) : les états du jeton en cours vivent dans une mémoire
  fixe où chaque requête recopie le sien ; les graphes rejoués ne sont tracés qu'une fois (1 pour le jeton seul, 4 pour
  les vérifications de 2 à 5 jetons, sur trois requêtes de suite), et le réglage du MTP n'apprend plus des tours « de
  chauffe » (`Architecture.chauffe`, `Reglage.noter(mesure=False)`). Temps qu'il mesure alors : jeton seul 100 à
  110 ms, vérification de 2 à 5 jetons 168 / 182 / 209 / 236 ms ; il ne propose presque plus de brouillon, et le MTP
  coûte encore ≈ 7 % (sa tête relit l'état caché de chaque jeton : 10,6 jetons/s contre 11,4 sans MTP).
  Vérification MTP écrite sur place (`_etape_verif`, états d'avant la passe sauvegardés par `_sauvegarder` pour
  retenir) : juste (mêmes jetons sur trois requêtes), mais sans gain mesurable (vérification de 2 à 5 jetons 162 à
  172 / 165 à 175 / 226 / 225 ms ; serveur MTP actif 10,6 jetons/s) : la vérification est limitée par le calcul des
  14 couches du processeur, dont les noyaux quantifiés ne lisent pas plus vite un lot de 2 à 5 lignes qu'autant de
  lignes seules (un jeton de plus coûte presque un jeton entier).
  D'où, par défaut (`--mtp auto`), la tête MTP de qwen35 n'est plus chargée quand la carte sert et que des couches
  restent sur le processeur (`--mtp oui` ou `LUMEN_MTP=oui` la garde ; en processeur seul elle reste, 4,4 jetons/s
  avec contre 2,7 sans) : 27B sous Lumen 11,4 à 11,5 jetons/s et 3,9 Go de RAM, contre 10,4 à 10,9 et 4,6 Go avec.
  Reste : un produit en petits lots plus rapide sur le processeur (le réarrangement de ggml, essayé, faisait moins
  bien : 8,8 jetons/s) ; compilation CUDA en intégration continue ; Vulkan (P2) pour comparer.
- *Planificateur au chargement (04/12/2026)* : `placement.planifier_carte` décide, au premier poids d'un modèle, du
  nombre de couches, de la tête de sortie et de la place de la tête MTP, d'après la mémoire libre réelle de la carte
  (CUDA après la création de son contexte, bornée par le budget DXGI sous Windows, `placement.budget_dxgi`) et les
  débits du micro-banc (processeur : produit Q4_0 et coût des petits lots Q4_K, gardés dans `~/.lumen/banc-puces.json`) ;
  `carte.repartir` range les tenseurs, couches MTP comprises (avec la tête de sortie qu'elles relisent). Le plan va dans
  `/props` (`lumen_plan`, d'où Lumen tire `size_vram`). `--mtp auto` ne charge la tête que si le modèle de vitesse lui
  promet 10 % de plus que les couches qu'elle déplace ; `--mtp oui` la met sur la carte. `LUMEN_GGML_PLANIFICATEUR=0` :
  l'ancienne répartition. Mesuré sur le 27B : un produit de 2 à 5 lignes coûte 1,09 / 1,25 / 1,45 / 1,72 fois une ligne
  au micro-banc, mais une vérification de 2 à 5 jetons 1,72 / 1,88 / 2,27 / 2,23 fois un jeton (41 couches, tête MTP
  sur la carte) : le surcoût n'est pas dans les produits, mais dans le reste des couches du processeur. Tête MTP sur la
  carte (48 couches) contre sur le processeur (50) : étape de brouillon 5,6 ms au lieu de 11,2, MTP forcé 8,0 jetons/s
  au lieu de 7,8 (200 jetons, glouton), mais sans MTP 9,2 à 9,4 ; 70 % des premiers jetons du brouillon justes. D'où,
  pour le 27B sur 16 Go, ≈ 7 % promis seulement : `auto` garde 50 couches sans tête MTP ; un modèle qui tient sur la
  carte l'a. Mêmes jetons avec et sans MTP jusqu'à un quasi-ex-aequo (0,06 de logit, 107ᵉ jeton), comme avant.
  Le budget DXGI baisse à mesure que le processus alloue (14,85 → 11,56 Gio une fois 11 Gio pris) : la borne reste celui
  du chargement, plus la marge mesurée de `carte.py`.
- *Partie processeur (04/12/2026, même machine)* : l'état GDN reste rangé comme ggml le veut
  (`F.delta_a_porte(…, etat_natif=True)`, depuis `qwen35.gdn_generique`) : plus de transposition de l'état (3 Mo) à
  l'entrée et à la sortie de chaque couche GDN, 0,58 → 0,10 ms par couche au processeur (11 des 14 couches du
  processeur), 74 copies de moins par jeton sur la carte. 27B, `mesure_carte.py`, 3 tours alternés : 104,5 → 98,7 ms
  par jeton (9,6 → 10,1 jetons/s), mêmes 48 jetons au bit près ; prompt de 737 jetons inchangé (1,85 s). Ce jour-là la
  carte était pleine (autres programmes) : les états des couches de la carte partaient en RAM (« tenseurs suivants en
  RAM », 203 morceaux de graphe par jeton), d'où 104 ms au lieu des 86 du 03/12.
  Mesuré sans gain : variante processeur zen4 (ajoutée au jeu MSVC par `compiler_ggml_cuda.ps1`, choisie ici : aucun
  poids BF16) ; 6, 7 ou 12 fils au lieu de 8 (16 : −75 %) ; `LUMEN_GGML_AFFINITE=coeurs`, `LUMEN_GGML_PRIORITE=haute`
  (réglages de diagnostic, éteints) ; réarrangement CPU_REPACK : sur x86 aucun format n'arrondit comme l'ancien chemin
  (≈ 2e-7, gemv comme gemm, MSVC comme clang) et un jeton n'en va pas plus vite (Q4_K : 59 Go/s). Les 109 produits
  des 14 couches lisent 3,1 Go par jeton à 55-56 Go/s (MSVC, clang de zig, icelake ou zen4 : pareil), le plafond du
  lien d'un seul CCD : ≈ 57 ms incompressibles. La RAM en donne pourtant 77 Go/s au processeur et au PCIe ensemble
  (39,8 + 37,1 ; PCIe seul : 57,3 depuis la RAM épinglée) : faire lire une part des poids du processeur par la carte
  pendant qu'il calcule (piste de recouvrement) gagnerait jusqu'à ≈ 15 ms par jeton.

**P4 · Modèles géants sur PC (A6 + § 5)** · XL · Puce : non (processeur), créneau pour la non-régression Mac ·
Dépend de : C2, C3, S2
- *But* : qwen4exp sur F (hyper-connexions, PLE, QSA + indexeur en opérations ggml) ; arènes carte, RAM épinglée et
  SSD ; experts calculés sur processeur ou copiés vers la carte.
- *Fichiers* : `architectures/qwen4exp.py` (version F), `experts/politique.py` (sorti de `cache_experts.py`),
  `calcul/ggml/experts.py`.
- *Critère* :
  - dans le labo Linux ARM64 (processeur seul, avec le fichier du Mac partagé) : Flash-Next juste (95/96 contre
    Strata), même lentement ;
  - sur Mac, F-mlx inchangé (95/96, au moins 15 jetons/s).
- *État (04/12/2026, PC Windows 11, Ryzen 7 9800X3D, 32 Go de DDR5-6000, RTX 5080 16 Go, SSD Samsung 990 PRO ;
  Qwen3.8-Flash-Next GSQ-RCO abliterated IQ3_XXS, 76 Go en deux morceaux)* : `architectures/qwen4exp_f.py`, qwen4exp
  écrit contre F. Sur Mac (calcul mlx), `qwen4exp.py` garde son enveloppe de `modele.py` ; ailleurs, `Qwen4Exp()` rend
  cette version (`calcul_interne` lu selon le calcul) et le catalogue accepte qwen4exp avec ggml-cpu et ggml-cuda.
  Même calcul que `modele.py` et ses blocs, réécrit avec F : hyper-connexions (4 flux), PLE (table n-gram lue ligne à
  ligne dans le fichier projeté), GDN (`qwen35.gdn_generique`, porte sigmoïde), QSA et son indexeur DANS le graphe
  (clés de blocs tenues à jour à chaque passe, masque additif par top_k et seuil au-delà de 512 blocs), MoE au routeur
  en f32 exact. Experts en trois étages, comme au § 5, mais sans aller-retour Python par couche :
  - carte : une arène FIXE des experts les plus demandés d'après le profil (`moteur/profils`), choisis au meilleur usage
    par octet ; des tables (512, 1) numéro d'expert → place, sur la carte, lues dans le graphe (get_rows) ; un expert
    absent de l'arène y pointe vers la place 0 avec un poids nul ;
  - RAM : le cache de fichiers du système. Le processeur calcule les autres experts dans le fichier projeté (mmap ; un
    expert de l'arène y pointe vers un expert « factice » au poids nul) ;
  - SSD : les experts froids, par défauts de page.
  Un jeton de génération est donc UN graphe rejoué (CUDA graphs), que l'ordonnanceur coupe entre carte et processeur à
  chaque couche. op_offload est coupé (`Moteur.regler_dechargement`) : il recopiait les 512 experts d'une couche à
  chaque passe d'un prompt (essayé : 153 s au lieu de 39 pour 1 350 jetons). Long prompt : couche par couche au-delà
  de 64 jetons (les experts d'une couche lus une fois par prompt, ceux de la suivante lus d'avance dans le cache), et à
  partir de 256 jetons le RELAIS : les 512 experts de chaque couche, lus en direct (sans le cache, qui garde ceux de la
  génération) dans un tampon en RAM, copiés sur la carte (un tampon fixe de 1,1 Gio, pris sur l'arène) et calculés par
  elle pendant que la couche suivante se lit. `carte.repartir` reçoit les tenseurs que l'architecture place elle-même
  (`exclus`), la tête des hyper-connexions va sur la carte avec la sortie, et `F.arene("carte")`, `F.entree_carte`
  existent sur F-ggml.
  Mesures (décodage glouton, réponses de 300 jetons ; « script » : deux questions différentes de suite juste après le
  chargement ; « serveur » : le moteur de Lumen en stream, la même question deux fois, la seconde reprend l'instantané
  de conversation ; RAM : ensemble de travail du processus, dont surtout les pages du fichier projeté, que Windows
  reprend au besoin ; disque : octets lus sur D: pendant la génération, compteur de Windows) :

  | Flash-Next IQ3_XXS | Rapide (arène 6,7 Gio + relais 1,1) | Économe (arène 2,8 Gio + relais 1,1) | Mac M5 (rappel) |
  |---|---|---|---|
  | jetons/s, script, 1re puis 2e question | 14,1 puis 12,9 | 11,7 puis 14,9 | rapide 12,8 à 13,0 ; économe 10,4 à 10,6 |
  | jetons/s, serveur, 1re puis 2e requête | 14,5 puis 18,0 | 14,3 puis 19,9 | |
  | premier mot | 2,3 à 2,6 s (4,4 s à froid par le serveur ; 0,25 s sur la conversation reprise) | 2,5 s (4,7 s à froid ; 0,26 s) | rapide 0,4 à 1,7 s ; économe ≈ 2 s |
  | VRAM (bureau compris) | 13,8 à 14,2 Go | 9,8 à 10,2 Go | |
  | RAM du processus | 15 à 21 Go | 18 à 23 Go | rapide 20,8 Go ; économe 12 à 13 Go |
  | SSD pendant la génération | 4,5 à 6,4 Go lus, 190 à 300 Mo/s | 5,9 à 9,2 Go, 290 à 360 Mo/s | |
  | chargement | 4,7 à 8,6 s (partie dense 1,6 à 3,2 s, arène lue à ≈ 2,2 Go/s) | 4,8 à 5,1 s | |

  Avec la même question deux fois de suite (experts tous dans le cache), 23,5 jetons/s (arène de 7,85 Gio, sans relais).
  La taille de l'arène compte peu : le temps d'un jeton va surtout aux experts froids, lus sur le SSD par défauts de
  page (≈ 300 Mo/s utiles, loin des 6,5 Go/s du disque). Longs prompts : 1 350 jetons lus en 39,5 s morceau par morceau,
  26,5 s couche par couche, 9,9 s avec le relais ; 3 120 jetons (indexeur actif) en 9,7 s, et la génération qui suit à
  13,9 jetons/s (relais lu sans le cache). Processeur seul (ggml-cpu) : 3,4 à 5,8 jetons/s.
  Justesse : textes cohérents, réponses justes sur un code secret placé en tête de prompts de 1 350 et 3 120 jetons ;
  mêmes 60 jetons entre la carte (arène de 7,85 Gio) et le processeur seul ; la suite du processeur relue par la carte :
  même premier choix à 59 positions sur 60, la dernière une quasi-égalité (0,035 de logit côté processeur), cosinus
  ≥ 0,996 ; jeton rejoué et passe ordinaire : mêmes jetons. `tests/test_arch_qwen4exp_f.py` (miniature de la fabrique,
  poids F16) : numpy et ggml-cpu à 1e-4 près, découpage du prompt, couche par couche, jeton rejoué au bit près,
  indexeur forcé à 4 blocs, et avec `LUMEN_PARITE=…,ggml-cuda` la carte (arène partielle, relais).
  *Suite (04/12/2026, « flashnext »)* : la génération ne lit plus ses experts froids par défauts de page. Un nœud
  `F.rappel_hote` par couche (ggml_custom_4d, calculé par le processeur dans le fil de calcul, à l'intérieur du graphe
  rejoué ; quelques octets de code machine ne laissent entrer dans Python que le fil 0 de ggml) reçoit les 10 choix du
  routeur et rend leurs places dans une arène des experts en RAM (`ExpertsRam`, sur `experts_ssd.ExpertsSSD` : LRU
  par classe de formats, remplie au chargement d'après le profil, lectures directes sur 16 fils ; les prompts de 64
  jetons au plus y passent aussi) ; il compte l'usage réel de chaque expert, et sait lancer la lecture d'avance des
  experts probables de la couche suivante (routeur de l + 1 appliqué à l'entrée du MoE de l, calculé sur la carte ;
  coupée par défaut : 11 à 14 % de ces lectures servaient, et elles évinçaient du LRU). Tous les 8 jetons, l'arène de
  la carte échange au plus 16 experts contre ceux que la génération demande davantage (usage récent, demi-vie 256
  jetons, et un quart du profil) : copie depuis l'arène en RAM, tables réécrites sur place (`F.ecrire_tenseur`, mêmes
  adresses). Mesures (même PC, 300 jetons gloutons, réponse longue) : 12,0 → 13,4 à 13,7 jetons/s (médiane 78 → 71
  ms par jeton) ; SSD pendant la génération 10 Go lus à 0,4 Go/s → 7,2 à 7,7 Go à 0,33 Go/s ; arène en RAM de 16,4 Gio
  (RAM disponible moins 6 Gio), 94 à 95 % de réussites ; premier mot 8,0 s → 8,7 à 9,5 s à froid ; VRAM inchangée.
  Question courte, 64 jetons : 8,9 → 12,5 jetons/s, mêmes 64 jetons ; sur 300 jetons, la suite diffère d'abord à une
  quasi-égalité (0,03 de logit).
- *Reste* : vérification contre Strata ou modele.py sur Mac (95/96) ; profil d'usage recalculé sur PC (celui du Mac sert
  au choix de l'arène) ; lecture d'avance utile (places réservées hors du LRU, meilleur prédicteur) ; premier mot (le
  cache de fichiers est plus petit à côté de l'arène en RAM) ; copies de l'arène adaptative en asynchrone ; tête MTP de
  Flash-Next sur F ; Vulkan.

**G1 · qwen35moe : Qwen3.5-397B-A17B heretic sur Mac, experts lus sur le SSD par l'interface F** · L · Puce :
créneau (modèle seul sur la machine) · Dépend de : A2, C1, S2
- *But* : faire tourner `Qwen3.5-397B-A17B-heretic-fixed.i1-IQ2_M.gguf` (mradermacher, 129,5 Go, sans recompression) avec
  le moteur, le plus vite possible (au moins 5 mots/s), juste contre llama.cpp.
- *Fichiers* : `lumen_moteur/experts_ssd.py` (cache d'experts LRU sur SSD pour toute architecture F : qwen3moe, gemma4 et
  deepseek2 pourront s'en servir), `architectures/qwen35moe.py` (hérite de qwen35.py, ne remplace que le FFN),
  `calcul/mlx/noyaux_experts.py` (extensions F-mlx), `outils/mesure_g1.py`, `outils/simuler_cache_experts.py`,
  `tests/test_experts_ssd.py`, `tests/test_arch_qwen35moe.py`, miniature `qwen35moe` de `tests/fabrique.py` ; retouches :
  `calcul/mlx/projections.py` (arène de plus de 2 Gio, tranches évaluées tout de suite), `calcul/mlx/calcul.py`
  (branchement des extensions), `architectures/__init__.py`, `catalogue.py`, `outils/reference_llamacpp.py`
  (`--sans-echauffement`, verrou « lot G1 »), `outils/profil.py` (calibrage renvoyé vers mesure_g1).
- *Détail technique et mesures* : docs/mlx-et-ssd.md § 8.
- *État au 28/11/2026* :
  - justesse contre le llama-server d'Ollama sur le processeur (mmap ; le modèle ne tient pas sur la puce) : 94/96, écart
    moyen 0,035 ; l'unique écart au-dessus de 0,3 (0,349) est dans la variation de llama.cpp lui-même (0,28 à 0,48 sur ce
    mot avec et sans --no-repack) ; ajouté au catalogue Mac (ARCHITECTURES_F) ;
  - vitesse : 5,1 à 5,5 mots/s en génération (référence : 1,0), arène de 14 Gio, sans échange ; leviers gardés :
    recouvrement (+8 %) et anticipation de 4 experts de la couche suivante (+13 %, +24 % les deux) ; sans effet ou
    perdants : arène de 17 Gio, lectures alignées, politique « mixte », anticipation de 8, seuil de probabilité ;
  - pas de MTP : le fichier n'a pas de couche nextn ;
  - reste : noyau GEMM des experts IQ2_S pour les longs prompts (aujourd'hui déquantifiés en float16 par groupes de 32),
    LFU vieillissant (+1,6 point de cache simulé), version ggml de l'arène pour le PC (experts_ssd marche déjà sur
    F-ggml : tests au bit près sur miniature), qwen3moe, gemma4 et deepseek2 sur experts_ssd.

**P5 · HIP/ROCm (Linux) et SYCL (Intel)** · M chacun · optionnels, seulement si Vulkan est mesuré nettement plus lent
sur ces cartes.

**I1 · Intégration continue GitHub Actions** · M · Puce : non · Dépend de : S1, S3, S4 ; **Q1 (droit de pousser) tranché**
- *Fichiers* : `.github/workflows/moteur.yml`.
- *Critère* : matrice verte sur les 5 systèmes ; Vulkan sur lavapipe ; CUDA et HIP compilés.

**I2 · Banc et rapport multiplateforme** · M · Puce : non · Dépend de : C3
- *But* : `lumen doctor --banc` mesure les puces, le plan choisi, les jetons/s sur 2 modèles et le débit disque, puis
  écrit un rapport local (rien n'est envoyé tout seul).
- *Critère* : rapport lisible, produit dans les trois labos.

### Tableau des dépendances (qui peut tourner ensemble)

| Vague | Lots en parallèle (I = intégration continue et banc ; Q = questions du § 14) | Créneaux puce (en série) |
|---|---|---|
| 0 | S1, S2, S3, S4, S5, B1, B2, B3 | R0 |
| 1 | C2, C3, T1, T2, B4 | C1 |
| 2 | A1 → (A2 ∥ A3) → (A4 ∥ A5) ; E1 ; V1 après A2, V2 après A3, V3 après A5 | mesures Mac de A1, A2, M1, A3, A5, V1 à V3 |
| 3 | U1 → U2 → U3 (accord) | test final de U1 |
| 4 | P1, P2, P3, P4, I1, I2 (P5 en option) | KosmicKrisp (P2), non-régression (P4) |

---

## 12. Jalons et effort

| Jalon | Contenu | Lots | Effort (jours-agent) | Calendrier (4 à 6 agents) |
|---|---|---|---|---|
| **J1 · Mac sans Ollama** | les modèles de l'utilisateur, la vision, le MTP, les téléchargements, le web | R0, S1, S3 à S5, B1 à B4, C1, C2, T1, T2, A1 à A3, M1, V1, V2, (A5, V3), E1, U1 à U3 | 35 à 60 | 2 à 3 semaines |
| **J2 · PC processeur** | Linux et Windows, x86 et ARM, petits PC de 4 Go | S2, P1, A4, I1, I2 | 12 à 20 | + 1 semaine |
| **J3 · PC carte graphique** | Vulkan, puis CUDA | P2, P3 (P5) | 6 à 12, plus les tests sur vrai matériel | + 1 à 2 semaines (selon l'accès au matériel) |
| **J4 · Géants sur PC** | Flash-Next et CYBER-FROST sur PC | P4 | 8 à 15 | + 1 à 2 semaines |

Pour se repérer : le moteur qwen4exp complet (lecture GGUF, 24 formats, noyaux, blocs, vitesse au niveau de Strata)
s'est fait en environ une journée calendaire avec 4 à 6 agents. Ici, les architectures sont nombreuses, et il faut
ajouter la vision, l'emballage sur trois systèmes, et surtout l'accès au vrai matériel. D'où la fourchette. Elle est
large exprès : **le goulot est matériel**, pas le code.

---

## 13. Risques et parades

| Risque | Parade |
|---|---|
| L'API de ggml change souvent | Version figée ; liaisons générées et testées (S3) ; mises à jour volontaires seulement, avec `test_ggml_ops.py` et `test_parite.py` |
| Le coût de ctypes pèse sur les petits modèles rapides (plus de 100 jetons/s) | Réutilisation des graphes (C2), critère de moins de 1 ms ; sinon, un petit module C à nous pour l'assemblage des graphes chauds |
| F-mlx plus lent qu'Ollama (qui faisait tourner ces GGUF avec les noyaux Metal de ggml) pour une architecture | Mesurer (critère 0,9×) ; repli **F-ggml-metal** pour cette architecture : c'est notre moteur, avec ggml pour le calcul, sans Ollama |
| Lecture des prompts lente sur MLX pour les K-quants (pas d'affine exact pour Q6_K, IQ4_XS…) | Affine exact quand il existe (Q4_K, Q5_K, Q8_0, Q4_0…), sinon déquantification par couche en float16 (déjà fait pour qwen4exp) ; sinon F-ggml-metal |
| inkling2_loop est exotique et mal documenté | Le faire après qwen35 et gemma4 ; comprendre son implémentation chez Ollama sans la recopier ; critère strict contre R0 |
| Vision : prétraitement subtil (tailles, normalisation, positions 3D) | Tests OCR exacts ; sorties intermédiaires comparées à R0 quand c'est possible |
| Pas de vraie carte NVIDIA ou AMD pour mesurer | Vulkan par défaut (justesse prouvée sur lavapipe et KosmicKrisp) ; vitesses annoncées comme « estimées » tant qu'elles ne sont pas mesurées ; location ou testeurs (Q2) |
| Windows : débordement silencieux de la VRAM, antivirus, chemins, DLL non signées signalées | Budget DXGI (C3) ; dossiers sans espaces exotiques ; signature de code (coût : Q3) |
| Recherche web moins bonne qu'avec Ollama | Banc de 20 questions (B3), sources spécialisées, clés en option ; le dire honnêtement dans l'interface |
| Licences (Lumen est « tous droits réservés ») | Seulement des bibliothèques permissives liées au code : ggml (MIT), MLX (MIT), NumPy (BSD), Pillow (HPND), Readability (Apache-2.0), chargeur Vulkan (Apache-2.0). Redistribution des bibliothèques CUDA selon le contrat de NVIDIA (cudart et cuBLAS redistribuables). Code AGPL (Mwmbl, SearXNG) seulement à distance ou en processus séparé. |
| Les références disparaissent avec Ollama | R0 d'abord, U3 en dernier, avec accord |

---

## 14. Questions ouvertes (Q1 à Q5)

Il n'y a rien à trancher pour démarrer les vagues 0 à 2. Ces questions sont à soumettre à l'utilisateur au moment
indiqué.

- **Q1 · Intégration continue.** Pousser sur `Nixovel/Ia-local` demande que Nixovel ajoute ArthurBarvidat en
  collaborateur (ou `gh auth login` en Nixovel). À quel moment autorise-t-il ces poussées, sachant que l'intégration
  continue en a besoin à chaque essai ? À défaut : `act` en local, Linux seulement.
- **Q2 · Vrai matériel.** Louer une machine Windows + NVIDIA et une machine Linux + AMD à l'heure (compte et paiement à
  sa charge), ou passer par des testeurs ? Utile au jalon J3.
- **Q3 · Signature de code Windows et macOS.** Un certificat payant évite les alertes de SmartScreen et Gatekeeper.
  Utile au jalon J2.
- **Q4 · Retrait d'Ollama (U3)** : désinstaller, et supprimer `~/.ollama` ? À demander à la fin du jalon J1.
- **Q5 · Strata.** Le retirer de l'interface, puisque notre moteur sert tous les modèles et le bat ? Proposition :
  oui, à la fin du jalon J1.

---

## 15. Sources

Vérifié sur la machine (26/11/2026, sans la puce graphique) :
- MLX 0.32.5 installé : `mx.fast.cuda_kernel` et `mx.fast.precompiled_cuda_kernel` (`mlx/core/fast.pyi`) ; extras
  `[cuda12]`, `[cuda13]` et `[cpu]` réservés à Linux dans les métadonnées ; allocateur CUDA
  (`move_to_unified_memory`) et budget WDDM (`mlx/include/mlx/backend/cuda/allocator.h`, `wddm.h`).
- En-têtes GGUF et manifestes de `~/.ollama/models` (§ 8 et 9) ; réglages d'Ollama dans `sh.brew.ollama.plist`.
- Code de Lumen : `src/lib/ollama.ts`, `src/lib/web.ts`, `src/chat.ts`, `src/store.ts`, `agent/bridge.ts`,
  `agent/strata.ts`, `agent/moteurs.ts`, `vite.config.ts`, `install.sh`, `install.ps1`, `scripts/doctor.mjs`.

Web (consulté le 26/11/2026) :
- [mlx-cpu 0.32.5 sur PyPI](https://pypi.org/project/mlx-cpu/) (roues Linux x86-64 et ARM64, Windows x64 et ARM64) ;
  [mlx-cuda-13 0.32.5](https://pypi.org/project/mlx-cuda-13/0.32.5/) (Linux et `win_amd64`, dépendances NVIDIA).
- [Installation de MLX](https://ml-explore.github.io/mlx/build/html/install.html) (SM ≥ 7.5, pilotes ≥ 550 ou 580,
  glibc ≥ 2.35).
- [Notes de version de MLX](https://github.com/ml-explore/mlx/releases) (0.32.x : `gather_qmm` CUDA, Windows CUDA 13,
  budget DXGI) ; [ticket #4339](https://github.com/ml-explore/mlx/issues/4339) (`gather_qmm` lent sur un prompt MoE) ;
  [mlxcel #58](https://github.com/lablup/mlxcel/issues/58) (Windows CUDA compilé sans tests en amont, source tierce).
- [Ollama : MLX en option sous Linux et Windows (CUDA 13 et cuDNN 9)](https://www.ssdnodes.com/learn/fix-ollama-requires-mlx-support-error) ;
  [Ollama 0.40 et MLX sur puce Apple](https://jacar.es/en/ollama-0-40-mlx-default-apple-silicon/) ;
  [Ollama, nouveau moteur sur GGML (mai 2025)](https://ollama.com/blog/multimodal-models).
- llama.cpp : [PR #25294](https://github.com/ggml-org/llama.cpp/pull/25294),
  [PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861),
  [ticket #20757](https://github.com/ggml-org/llama.cpp/issues/20757),
  [discussion #27149](https://github.com/ggml-org/llama.cpp/discussions/27149) ; opération GDN :
  [ticket #20354](https://github.com/ggml-org/llama.cpp/issues/20354),
  [ticket #19957](https://github.com/ggml-org/llama.cpp/issues/19957).
- Streaming d'experts, projets tiers : [moe-cache](https://github.com/IbrahimSiddiqui007/moe-cache),
  [qwen3.8flashnext-ssdstreaming](https://github.com/neutron42-jp/qwen3.8flashnext-ssdstreaming),
  [glm53-ssd-streaming](https://github.com/xMytze/glm53-ssd-streaming).
- [KosmicKrisp (Mesa)](https://docs.mesa3d.org/drivers/kosmickrisp.html) ;
  [Vulkan 1.4 conforme](https://www.phoronix.com/news/KosmicKrisp-Vulkan-1.4-2026).
- [Exécuteurs GitHub](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) ;
  [ARM64 gratuits pour les dépôts publics](https://github.blog/changelog/2025-08-07-arm64-hosted-runners-for-public-repositories-are-now-generally-available/).
- [PyTorch ROCm sous Windows (AMD, janvier 2026)](https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2.html).
- Recherche web : [Mwmbl](https://developer.mwmbl.org/),
  [comparatif Firecrawl (septembre 2026)](https://www.firecrawl.dev/blog/best-free-web-search-apis),
  [Marginalia](https://about.marginalia-search.com/article/api), [Mojeek](https://www.mojeek.com/services/api.html).
- [Mémoire unifiée CUDA (NVIDIA)](https://docs.nvidia.com/cuda/archive/13.4.1/cuda-programming-guide/04-special-topics/unified-memory.html).
