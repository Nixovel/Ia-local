# IA locales sur le téléphone — 2 à 12 Go de RAM (2026-11-27)

Recherche qui complète `docs/android.md` (étude du 2026-11-25, non modifiée) : palier 2 Go, iPhone, modèles sortis
depuis, vérification des dépôts, mode « Économe » (le moins de mémoire possible) et variantes débridées.
Rien n'a été téléchargé : seulement des pages web, des fiches de modèles et la liste des fichiers des dépôts.

**Légende** : **[V]** vérifié sur une source (numéro `S…` → liste en fin de document), **[E]** estimé (à mesurer).
Toutes les tailles de fichiers sont **[V]** : lues le 2026-11-27 dans la liste des fichiers du dépôt Hugging Face
(API `huggingface.co/api/models/<dépôt>/tree/main`, S2) ; un dépôt `org/nom` se lit sur `https://huggingface.co/org/nom`.
Go = 10⁹ octets. « Besoin 4k » = fichier + cache KV pour 4 096 jetons (f16, calculé d'après le `config.json` du
modèle) + 0,3 Go de marge, comme dans `docs/android.md` → toujours **[E]**.
Tous les dépôts de `docs/android.md` existent et leurs tailles sont exactes au 2026-11-27 (revérifiées, S2).

---

## 1. En bref

- **Moteur : llama.cpp partout** (MIT, version b12816 du 2026-11-27 [V S22]) : iPhone = XCFramework Metal publié à
  chaque version, Android = bibliothèque NDK appelée par JNI (choix de `docs/android.md`). Un seul format (GGUF), le
  même catalogue que Lumen sur l'ordinateur, tous les modèles récents, et les variantes débridées n'existent presque
  qu'en GGUF.
- **Découverte importante pour l'iPhone** : avec llama.cpp, les poids lus en mmap ne comptent pas dans la limite
  mémoire de l'appli (jetsam). Mesuré sur iPhone 17 Pro : Gemma 4 E2B Q4_K_M = **0,17 Go d'empreinte** pour 3,1 Go
  résidents ; avec MLX Swift, Qwen3-4B 4 bits = 2,3 Go d'empreinte [V S8]. Le plafond de ~6 Go par appli des iPhone
  de 8 et 12 Go [V S3] ne bride donc pas llama.cpp.
- **En plus sur iPhone** : Apple Foundation Models (modèle d'Apple déjà présent dans iOS, aucun téléchargement) sur les
  iPhone compatibles Apple Intelligence. Comme modèle de départ pendant le téléchargement du GGUF, puis en option.
- **Plus tard** : LiteRT-LM (Google) pour Gemma 4, c'est le moteur le plus économe pour cette famille (0,5 à 1,7 Go
  pour Gemma 4 E2B [V S12, S8]).

| Palier | Rapide (par défaut) | Économe (modèle plus gros, moins de RAM) | Débridé |
|---|---|---|---|
| 2 Go | LFM2.5-350M Q4_0 (0,22 Go) | Ternary-Bonsai-2-2B Q2_0 (0,55 Go) | Huihui-Qwen3.5-0.8B (0,53 Go, limite) |
| 3 Go | Qwen3.5-0.8B Q4_0 (0,51 Go) | Ternary-Bonsai-2-2B Q2_0 / LFM3-1.7B en mmap | Huihui-LFM2.5-1.2B (0,73 Go) |
| 4 Go | Qwen3.5-2B Q4_0 (1,22 Go) | Ternary-Bonsai-2-4B Q2_0 (1,21 Go) | Huihui-Qwen3.5-2B (1,27 Go) |
| 6 Go | Ministral 3 3B Q4_K_M (2,15 Go) | Ternary-Bonsai-2-9B Q2_0 (2,56 Go) | Granite-4.2-3B abliterated (2,24 Go) |
| 8 Go | Qwen3.5-4B Q4_0 (2,58 Go) ou Gemma 4 E2B (3,35 Go) | Bonsai-27B 1 bit Q1_0 (3,80 Go) | Gemma 4 E2B heretic (3,43 Go) |
| 12 Go | Gemma 4 E4B Q4_0 (5,16 Go) | Ternary-Bonsai-2.5-27B Q2_0 (7,67 Go) | Gemma 4 E4B heretic (5,34 Go) |

---

## 2. La mémoire vraiment disponible

### iPhone : RAM par modèle

| RAM | iPhone | iOS max | Source |
|---|---|---|---|
| 2 Go | 6s, 6s Plus, SE (1re gén.), 7, 8 | 15.8 (6s, SE, 7), 16.7 (8) | [V S21 9to5Mac, Wikipédia] |
| 3 Go | 7 Plus, 8 Plus, X, XR, SE (2e gén.) | 16 à 27 | [V S21] |
| 4 Go | XS, 11, 11 Pro, 12, 12 mini, 13, 13 mini, SE (3e gén.) | 18 à 27 | [V S21] |
| 6 Go | 12 Pro, 13 Pro, 14, 14 Plus, 14 Pro, 15, 15 Plus | 27 | [V S21] |
| 8 Go | 15 Pro, 16, 16 Plus, 16 Pro, 16e, 17, 17e | 27 | [V S21, MacRumors] |
| 12 Go | Air, 17 Pro, 17 Pro Max, 18 Pro, 18 Pro Max, Duo (déduit par MacRumors) | 27 | [V S21] |

L'appli mobile vise iOS 15 (`mobile/ios`, Podfile `platform :ios, '15.0'`) : les iPhone de 2 Go l'installent, mais
leurs puces (A9 à A11) sont lentes. Apple ne publie pas la RAM : les chiffres viennent de Xcode et des démontages.

### iPhone : limite mémoire par appli (jetsam)

| RAM | Limite constatée | Source |
|---|---|---|
| 2 Go | ~1,0 à 1,3 Go | [E] |
| 3 Go | ~1,5 Go (plantage à 1,52 Go, 2026) | [V S5] |
| 4 Go | 2 098 Mo (`ActiveHard`, iPhone 12 et 12 mini) | [V S4] |
| 6 Go | ~3 Go | [E] |
| 8 et 12 Go | **~6 144 Mo** avec `com.apple.developer.kernel.increased-memory-limit` (16 Pro Max et 17 Pro Max), 6 656 Mo avec en plus l'entitlement de débogage | [V S3] |

- **Ce qui compte** : l'empreinte (`phys_footprint`) = mémoire « sale » + compressée. Les fichiers mappés en lecture
  (mmap) sont de la mémoire « propre » et n'y comptent pas [V S7, WWDC21]. C'est pourquoi llama.cpp (poids en mmap,
  enveloppés sans copie dans des tampons Metal) reste à 0,17 à 0,44 Go d'empreinte pour des modèles de 2,6 à 4,9 Go
  résidents, alors que MLX Swift (poids copiés dans des tampons du GPU) compte tout [V S8].
- **Limite de cette astuce** : la RAM physique reste le plafond. Si le modèle dépasse la mémoire libre, iOS évince des
  pages et les relit sur la flash, et la vitesse s'effondre [E]. L'entitlement doit être ajouté à la cible de l'appli,
  et Apple ne dit pas clairement si un développeur indépendant peut l'utiliser en production [V S6, forum 858620] → à
  vérifier avec un vrai profil d'approvisionnement.
- Mesurer au chargement avec `os_proc_available_memory()` (conseil d'Apple [V S6]).

### Android

Paliers Samsung de `docs/android.md` (mémoire utilisable 1,0 à 11 Go [E]), plus le **palier 2 Go** : téléphones
« Android Go » (`ActivityManager.isLowRamDevice()`), ~0,6 à 0,9 Go utilisables [E]. Android ne fixe pas de limite par
appli pour la mémoire native : c'est `lmkd` qui tue sous pression. Les pages d'un fichier mappé sont récupérables, la
mémoire anonyme ne l'est pas [E].

**Piège llama.cpp sur Android** : le « repacking » ARM de Q4_0 (rapide) recopie les poids dans un tampon à part. Seul
le tampon par défaut est mappé sur le fichier [V S22, `llama-model.cpp`]. Avec le repacking, les poids deviennent donc
de la mémoire anonyme. `--no-repack` (`-nr`) les laisse sur le fichier [V S22, `arg.cpp`], au prix de noyaux moins
rapides [E].

---

## 3. Modèles recommandés par palier

« FR » : ★ à ★★★★ = qualité en français [E]. La liste officielle des langues est [V] sur les fiches :
Qwen3.5 « 201 langues », Gemma 4 « 140+ langues (35+ prêtes à l'emploi) », Ministral 3 (français cité), Granite 4.2
(français testé), LFM2.5/LFM3 et Aion (français cité) [V S2].
**Licences** : Apache-2.0 sauf mention. **LFM Open License v1.0 = gratuit seulement sous 10 M$ de chiffre d'affaires
annuel** [V S31] → à signaler, car Lumen est « tous droits réservés ».

### Palier 2 Go — Android Go, iPhone 6s/7/8/SE 1 (~0,6 à 1,3 Go utilisables [E])

| Rôle | Modèle (éditeur, taille) | Dépôt → fichier | Fichier | Besoin 4k | FR | Licence |
|---|---|---|---|---|---|---|
| Généraliste (défaut) | LFM2.5-350M (Liquid AI, 0,35 B) | `LiquidAI/LFM2.5-350M-GGUF` → `LFM2.5-350M-QAD-Q4_0.gguf` | 0,219 Go | ≈0,57 Go | ★★ | **LFM (10 M$)** |
| Généraliste, Apache | Granite 4.0 H 350M (IBM, 0,35 B, hybride Mamba) | `ibm-granite/granite-4.0-h-350m-GGUF` → `granite-4.0-h-350m-Q4_0.gguf` | 0,216 Go | ≈0,55 Go | ★ | Apache |
| Vision | LFM2.5-VL-450M | `LiquidAI/LFM2.5-VL-450M-GGUF` → `LFM2.5-VL-450M-Q4_0.gguf` + `mmproj-LFM2.5-VL-450m-Q8_0.gguf` | 0,219 + 0,103 Go | ≈0,67 Go | ★★ | LFM |
| Le mieux si ≥ 1 Go libre | Qwen3.5-0.8B (Alibaba Qwen) | `unsloth/Qwen3.5-0.8B-GGUF` → `Qwen3.5-0.8B-Q4_0.gguf` | 0,507 Go | ≈0,86 Go | ★ | Apache |

- Raisonnement et code : rien de sérieux à ce palier.
- Écartés : Gemma 3 270M (`unsloth/gemma-3-270m-it-GGUF`, 0,242 Go) sous licence « Gemma Terms » plus restrictive ;
  Qwen3-0.6B (`unsloth/Qwen3-0.6B-GGUF`, Q4_0 0,382 Go, 2025), dépassé par Qwen3.5-0.8B.

### Palier 3 Go — Galaxy A13 3 Go, iPhone 7 Plus/8 Plus/X/XR/SE 2 (~1,0 à 1,5 Go [E/V S5])

| Rôle | Modèle | Dépôt → fichier | Fichier | Besoin 4k | FR | Licence |
|---|---|---|---|---|---|---|
| Généraliste + vision (défaut) | Qwen3.5-0.8B | `unsloth/Qwen3.5-0.8B-GGUF` → `Qwen3.5-0.8B-Q4_0.gguf` (+ `mmproj-F16.gguf` pour les images) | 0,507 (+0,205) Go | ≈0,86 (1,06 avec image) Go | ★ | Apache |
| Meilleur français | LFM2.5-1.2B-Instruct | `LiquidAI/LFM2.5-1.2B-Instruct-GGUF` → `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` | 0,696 Go | ≈1,05 Go | ★★ | LFM |
| Raisonnement | LFM2.5-1.2B-Thinking | `LiquidAI/LFM2.5-1.2B-Thinking-GGUF` → `LFM2.5-1.2B-Thinking-Q4_0.gguf` | 0,696 Go | ≈1,05 Go | ★★ | LFM |

### Palier 4 Go — Galaxy A14 à A17 4 Go, iPhone XS/11/12/13/SE 3 (~1,8 à 2,2 Go [E/V S4])

| Rôle | Modèle | Dépôt → fichier | Fichier | Besoin 4k | FR | Licence |
|---|---|---|---|---|---|---|
| Généraliste, raisonnement (défaut) | Qwen3.5-2B | `unsloth/Qwen3.5-2B-GGUF` → `Qwen3.5-2B-Q4_0.gguf` | 1,215 Go | ≈1,57 Go | ★★ | Apache |
| Rapide, bon français | LFM3-1.7B (Liquid AI, oct. 2026) | `LiquidAI/LFM3-1.7B-GGUF` → `LFM3-1.7B-QAD-Q4_0.gguf` | 1,050 Go | ≈1,40 Go | ★★★ | LFM |
| Vision | LFM3-VL-2B | `LiquidAI/LFM3-VL-2B-GGUF` → `LFM3-VL-2B-QAD-Q4_0.gguf` + `mmproj-LFM3-VL-2B-Q8_0.gguf` | 1,050 + 0,203 Go | ≈1,60 Go | ★★ | LFM |

- Image avec Qwen3.5-2B : + `mmproj-F16.gguf` 0,668 Go → ≈2,24 Go, trop juste ici.
- **À surveiller** : Aion 1.0 Instruct 2.3B (Microsoft, 18/11/2026, MIT, français officiel, contexte 32K) [V S32].
  llama.cpp ne connaît pas encore l'architecture `aion` [V S22] : les GGUF tiers (`Xylolabs/Aion-1.0-Instruct-2.3B-GGUF`,
  Q4_K_M 1,573 Go) demandent un correctif → pas avant sa prise en charge officielle.

### Palier 6 Go — Galaxy A25 à A37, iPhone 12 Pro à 15 Plus (~3,0 à 3,5 Go [E])

| Rôle | Modèle | Dépôt → fichier | Fichier | Besoin 4k | FR | Licence |
|---|---|---|---|---|---|---|
| Généraliste en français (défaut) | Ministral 3 3B Instruct 2512 (Mistral AI) | `mistralai/Ministral-3-3B-Instruct-2512-GGUF` → `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` | 2,147 Go | ≈2,89 Go | ★★★★ | Apache |
| Code, raisonnement, outils | Granite 4.2 3B (IBM, août 2026, dense) | `ibm-granite/granite-4.2-3b-GGUF` → `granite-4.2-3b-Q4_0.gguf` | 2,129 Go | ≈2,77 Go | ★★★ | Apache |
| Polyvalent (limite) | Qwen3.5-4B | `unsloth/Qwen3.5-4B-GGUF` → `Qwen3.5-4B-Q4_0.gguf` | 2,583 Go | ≈3,01 Go | ★★★ | Apache |

- Vision : Ministral 3 avec `Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf` (0,842 Go) → ≈3,7 Go, trop pour 6 Go en
  Rapide. LFM3-VL-2B (palier 4) reste le choix vision.

### Palier 8 Go — Galaxy A55/A56/A57, S23 FE à S25 FE, S24 ; iPhone 15 Pro, 16, 16e, 17, 17e (~4,5 à 5 Go Android [E], 6,1 Go iOS [V S3])

| Rôle | Modèle | Dépôt → fichier | Fichier | Besoin 4k | FR | Licence |
|---|---|---|---|---|---|---|
| Généraliste + vision, raisonnement (défaut) | Qwen3.5-4B | `unsloth/Qwen3.5-4B-GGUF` → `Qwen3.5-4B-Q4_0.gguf` + `mmproj-F16.gguf` | 2,583 + 0,672 Go | ≈3,0 (3,7 avec image) Go | ★★★ | Apache |
| Meilleur français, image + audio | Gemma 4 E2B QAT (Google) | `google/gemma-4-E2B-it-qat-q4_0-gguf` → `gemma-4-E2B_q4_0-it.gguf` + `gemma-4-E2B-it-mmproj.gguf` | 3,350 + 0,987 Go | ≈3,7 (4,7 avec image) Go | ★★★★ | Apache |
| Code | Granite 4.2 3B (palier 6) ou Qwen3.5-4B | — | — | — | — | Apache |
| iPhone, sans téléchargement | Apple Foundation Models (≈3 B, iOS 26+) | intégré à iOS | 0 Go | hors appli [E] | ★★★ | conditions Apple |

### Palier 12 Go — Galaxy S25, S26, S26 Ultra… ; iPhone Air, 17 Pro, 18 Pro, Duo (~7 à 8 Go Android [E] ; iOS : 6,1 Go d'empreinte, poids en mmap en dehors)

| Rôle | Modèle | Dépôt → fichier | Fichier | Besoin 4k | FR | Licence |
|---|---|---|---|---|---|---|
| Généraliste + vision + audio (défaut) | Gemma 4 E4B QAT | `google/gemma-4-E4B-it-qat-q4_0-gguf` → `gemma-4-E4B_q4_0-it.gguf` + `gemma-4-E4B-it-mmproj.gguf` | 5,155 + 0,992 Go | ≈5,6 (6,6 avec image) Go | ★★★★ | Apache |
| Raisonnement, code, vision | Qwen3.5-9B | `unsloth/Qwen3.5-9B-GGUF` → `Qwen3.5-9B-Q4_0.gguf` + `mmproj-F16.gguf` | 5,379 + 0,918 Go | ≈5,8 (6,7 avec image) Go | ★★★ | Apache |
| Code, outils (dense) | Granite 4.2 8B | `ibm-granite/granite-4.2-8b-GGUF` → `granite-4.2-8b-Q4_0.gguf` | 5,056 Go | ≈6,0 Go | ★★★ | Apache |

- Limite : Gemma 4 12B QAT (`google/gemma-4-12B-it-qat-q4_0-gguf` → `gemma-4-12b-it-qat-q4_0.gguf`, 6,98 Go) →
  ≈7,9 Go, seulement pour la version 16 Go du S26 Ultra (`docs/android.md`) ou en mode Économe.

### Variante iPhone avec MLX Swift (4 bits)

Taille totale des poids [V S2]. Tout compte dans l'empreinte (contrairement à llama.cpp), avec un plafond de ~6,1 Go
même sur 12 Go [V S3].

| Palier | MLX 4 bits (dépôt → total) |
|---|---|
| 4 Go | `mlx-community/Qwen3.5-0.8B-4bit` 0,625 Go · `LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit` 0,659 Go · `LiquidAI/LFM3-1.7B-MLX-4bit` 0,973 Go |
| 6 Go | `mlx-community/Qwen3.5-2B-4bit` 1,722 Go (vision comprise) · `LiquidAI/LFM3-VL-2B-MLX-4bit` 1,591 Go · `ibm-granite/granite-4.2-3b-q4-mlx` 2,059 Go |
| 8 Go | `mlx-community/Qwen3.5-4B-4bit` 3,034 Go · `mlx-community/Ministral-3-3B-Instruct-2512-4bit` 2,745 Go · `mlx-community/gemma-4-E2B-it-4bit` 3,551 Go |
| 12 Go | `ibm-granite/granite-4.2-8b-q4-mlx` 4,946 Go · `mlx-community/gemma-4-E4B-it-4bit` 5,147 Go (limite) · ~~`mlx-community/Qwen3.5-9B-4bit` 5,950 Go~~ (trop près du plafond) |

---

## 4. Variantes débridées (sans refus)

Uniquement des dépôts réels, vérifiés le 2026-11-27 [V S2]. Toutes sont publiées par des **tiers**, jamais par
l'éditeur d'origine. Elles gardent la licence du modèle de base. « abliterated » = la direction de refus est retirée des
poids. « Heretic » = outil automatique qui publie la divergence KL avec l'original (plus elle est basse, plus le modèle
est proche ; outil sous AGPL-3.0, sans effet sur l'usage des modèles [V S30]). Pas de Dolphin récent de petite taille :
les derniers Dolphin visent Mistral 24B et plus [V S2] → rien pour le téléphone.

| Palier | Variante (qui la publie) | Dépôt → fichier Q4 | Taille | Licence | Perte de qualité |
|---|---|---|---|---|---|
| 2–3 Go | Huihui-Qwen3.5-0.8B-abliterated (huihui-ai ; GGUF par mradermacher) | `mradermacher/Huihui-Qwen3.5-0.8B-abliterated-GGUF` → `Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf` | 0,528 Go | Apache | non publiée ; faible en général [E] |
| 3 Go | Huihui-LFM2.5-1.2B-Instruct-abliterated (huihui-ai ; mradermacher) | `mradermacher/Huihui-LFM2.5-1.2B-Instruct-abliterated-GGUF` → `…abliterated.Q4_K_M.gguf` | 0,731 Go | LFM (10 M$) | non publiée [E] |
| 4 Go | Huihui-Qwen3.5-2B-abliterated (huihui-ai ; mradermacher) | `mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF` → `Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf` (+ `mmproj-Q8_0` 0,365 Go) | 1,271 Go | Apache | non publiée [E] |
| 4 Go | Qwen3.5-2B Uncensored Aggressive (HauhauCS) | `HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive` → `Qwen3.5-2B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf` | 1,271 Go | Apache | annonce « 0/465 refus, aucune perte », sans preuve [V S2 : affirmation de l'auteur] |
| 6 Go | Granite-4.2-3B-Surgical-Abliterated (tiers peu connu ; mradermacher) | `mradermacher/Granite-4.2-3B-Surgical-Abliterated-GGUF` → `…Abliterated.Q4_K_M.gguf` | 2,244 Go | Apache | non publiée ; peu téléchargé → à tester [E] |
| 6–8 Go | Huihui-Qwen3.5-4B-abliterated (huihui-ai ; mradermacher) | `mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF` → `Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf` | 2,708 Go | Apache | non publiée [E] |
| 8 Go | gemma-4-E2B ultra-uncensored heretic (llmfan46) | `llmfan46/gemma-4-E2B-it-ultra-uncensored-heretic-GGUF` → `gemma-4-E2B-it-ultra-uncensored-heretic-Q4_K_M.gguf` | 3,428 Go | Apache | KL 0,078 ; refus 4/100 au lieu de 98/100 ; MMLU 58,65 % → 58,84 % [V S2] |
| 8 Go | Huihui-gemma-4-E2B abliterated, version QAT (huihui-ai) | `huihui-ai/Huihui-gemma-4-E2B-it-qat-q4_0-unquantized-abliterated-GGUF` → `…abliterated-Q4_K.gguf` | 3,416 Go | Apache | non publiée ; garde la base QAT [E] |
| 12 Go | gemma-4-E4B ultra-uncensored heretic (llmfan46) | `llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic-GGUF` → `gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf` | 5,335 Go | Apache | KL 0,0076 ; refus 3/100 au lieu de 99/100 ; MMLU 69,46 % → 68,60 % [V S2] |
| 12 Go | Huihui-Qwen3.5-9B-abliterated (huihui-ai ; mradermacher) | `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF` → `Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf` | 5,627 Go | Apache | non publiée [E] |
| 12 Go (Économe) | Ternary-Bonsai-2-27B Uncensored Heretic (OS-Software) | `OS-Software/Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF` → `…PTQ1_0.gguf` | 5,947 Go | Apache | non publiée ; **fichiers PTQ1_0/PQ2_0 = fork PrismML seulement** [V S29] |

- Les variantes Q4_K_M de tiers ne profitent pas du Q4_0 QAT de Google (Gemma) ni du QAD de Liquid : légère perte
  supplémentaire possible [E]. Huihui prévient : usage « recherche », sortie à surveiller [V S2].
- Les boutiques (App Store, Play) ont des règles sur les contenus générés : proposer ces modèles comme téléchargement
  choisi par l'utilisateur, pas par défaut [E].

---

## 5. Moteurs

| Moteur | Version (date) | Licence | iPhone | Android | Points forts | Limites |
|---|---|---|---|---|---|---|
| **llama.cpp** | b12816 (2026-11-27), v1.1.0 le 26/11 [V S22] | MIT | `llama-b12816-xcframework.zip` (74,8 Mo), Metal | NDK (CMake, `arm64-v8a`), détection des noyaux jusqu'à SME2 ; OpenCL Adreno, NPU Hexagon [V S22] | GGUF partout, poids en mmap, PLE lus à la demande, cache KV quantifié, `--no-repack`, experts MoE laissés sur le fichier | À recompiler pour Android ; GPU Android limité aux Adreno récents (`docs/android.md`) |
| **MLX Swift** (`mlx-swift-lm`) | 3.33.0 (2026-11-17) [V S34] | MIT | Oui, GPU | Non | Le plus rapide sur Qwen (Qwen3.5 2B 61 jetons/s sur iPhone 17 Pro [V S10]) ; Qwen3.5, Gemma 4, LFM3, Granite, BitNet… pris en charge [V S34] | Poids comptés dans l'empreinte (plafond ~6 Go) ; iPhone seulement |
| **LiteRT-LM** (Google) | v0.20.0 (2026-11-23) [V S14] | Apache | API Swift « early preview » | Kotlin stable | Gemma 4 E2B : 607 Mo sur iPhone 17 Pro, 56 jetons/s GPU [V S12] ; PLE hors mémoire [V S13] ; MTP jusqu'à ×2,2 sur GPU | Format `.litertlm` à part ; surtout Gemma (Qwen, Phi, Llama « et plus ») |
| MediaPipe LLM Inference | — | Apache | **déprécié** | **déprécié** | — | Remplacé par LiteRT-LM sur Android et iOS [V S15] |
| ExecuTorch (Meta) | v1.6.0 (2026-11-12) [V S22] | BSD | Oui | Oui | Gemma 4 E2B 18,6 jetons/s sur Galaxy S26, Qwen3-0.6B 135 jetons/s sur iPhone 18 Pro [V S8] | Un export `.pte` par modèle et par appareil |
| MLC LLM | actif (2026-11-21), sans version publiée [V S22] | Apache | Oui | Oui | GPU Vulkan/Metal | Compilation de chaque modèle (TVM), outillage lourd |
| **Apple Foundation Models** | iOS 26+ ; génération AFM 3 du 2026-06-08 [V S20] | Apple | iPhone 15 Pro et plus récents, Air, Duo (Apple Intelligence) [V S19] | — | Rien à télécharger ; français pris en charge [V S19] ; outils, sorties structurées, images [V S16] | **Contexte 4 096 jetons** [V S17] ; garde-fous non désactivables ; modèle choisi par Apple |
| Core AI (Apple) | iOS 27 + Xcode 27 [V S18] | `coreai-models` BSD-3 | Oui | — | Modèles ouverts exportés en `.aimodel`, utilisables dans une session Foundation Models | Export par plateforme ; Qwen3-4B sur l'ANE : 21 jetons/s [V S8] |

**Le plus simple pour l'appli Capacitor** (modules natifs écrits à la main, comme `LienPlugin.swift` /
`LienPlugin.java`) :

1. **Apple Foundation Models** : quelques dizaines de lignes de Swift, aucun fichier à télécharger, mais réservé aux
   iPhone compatibles Apple Intelligence et limité à 4k jetons.
2. **llama.cpp** : un seul moteur pour les deux systèmes, appelé en C. iPhone : ajouter l'XCFramework (le projet utilise
   CocoaPods, donc en binaire dans la cible App). Android : compiler llama.cpp à une version épinglée avec le NDK
   (r28+, pages de 16 Ko) et l'appeler par JNI, comme prévu dans `docs/android.md`. Les jetons remontent au JavaScript
   par `notifyListeners`.
3. LiteRT-LM et MLX en option plus tard (un second format de modèles à gérer).

---

## 6. Vitesses mesurées (décodage, jetons/s)

Source principale : 13 248 essais publics d'edge-llm-bench (août à novembre 2026, médianes) [V S8]. Correspondance
identifiant → téléphone [E] : iPhone18,1 = iPhone 17 Pro (A19 Pro), iPhone19,2 = iPhone 18 Pro (A20 Pro),
iPhone17,1 = iPhone 16 Pro (A18 Pro), SM-S942Q = Galaxy S26 (Snapdragon 8 Elite Gen 5), SM-S938U1 = Galaxy S25 Ultra
(Snapdragon 8 Elite). Les modèles mesurés sont Qwen3 (2025) : Qwen3.5 est du même ordre à taille égale [E].

| Téléphone (puce) | Moteur | 0,6 B | 1,7 B | 4 B | Gemma 4 E2B | Gemma 4 E4B | Empreinte |
|---|---|---|---|---|---|---|---|
| iPhone 18 Pro (A20 Pro) | llama.cpp Metal, Q4_K_M | 185 | 77 | 37 | 58 | 29 | 0,2–0,4 Go |
| iPhone 17 Pro (A19 Pro) | llama.cpp Metal, Q4_K_M | 133 | 52 | 24 | 38 | 19 | 0,17–0,21 Go |
| iPhone 17 Pro | MLX Swift 4 bits | 178 | 66 | 28 | 36–49 | — | 2,3 Go (4 B) |
| iPhone 17 Pro | LiteRT-LM | 123 | 48 | 19 | 54 | 25 | 0,5–0,6 Go |
| iPhone 16 Pro (A18 Pro) | LiteRT-LM GPU / CPU | — | 45 | — | 49 / 25 | — | 0,4–0,7 Go |
| Galaxy S26 (8 Elite Gen 5) | llama.cpp CPU, Q4_K_M | 108 | 27 | 10 (max 22) | 17 | 8,5 | 4,4–6,1 Go résidents |
| Galaxy S26 | llama.cpp OpenCL / NPU Hexagon | 89 / 97 | 41 / 45 | 20 / 21 | 28 / 29 | 15 / 16 | 0,4–2,3 Go |
| Galaxy S26 | LiteRT-LM GPU | 84 | 37 | 19 | 27–39 | 15–20 | 0,8–1,2 Go |
| Galaxy S25 Ultra (8 Elite) | LiteRT-LM GPU / CPU | 70 / 37 | 37 / 12 | 18 / 5 | 46 / 41 | 21 / 20 | 0,6–7 Go |
| Pixel 8a (Tensor G3, milieu de gamme) | llama.cpp CPU | 30 | 14 | 6,4 | 10 | 5,0 | 2,6–3,7 Go |

Autres mesures :

- **Google, Galaxy S26 Ultra** : Gemma 4 E2B 47 jetons/s (CPU) / 52 (GPU), E4B 18 / 22. **iPhone 17 Pro** : E2B 25 / 56,
  E4B 10 / 25 [V S12].
- **iPhone 17 Pro, MLX** : LFM2.5-1.2B 4 bits 60 jetons/s, Qwen3-1.7B 40, Gemma 3 1B 37 [V S11] ; Qwen3.5-2B 61, Gemma 4
  E2B 48 [V S10]. Granite 4.2 3B (LiteRT-LM GPU, Galaxy S26) : 13 [V S8].
- **Chauffe** : sur 10 minutes, Gemma 4 E2B passe de 57 à 35 jetons/s (LiteRT-LM) et de 46 à 25 (MLX), iPhone 17 Pro
  débranché [V S9]. Prévoir −30 à −45 % en usage prolongé.
- **Puces sans mesure publique** [E], d'après la bande passante mémoire et `docs/android.md` :

  | Puces | Plage de vitesse |
  |---|---|
  | Exynos 2400/2500/2600, Dimensity 9400/9500 | ±30 % d'un Snapdragon 8 Gen 3/8 Elite sur CPU |
  | Exynos 1380/1480/1580, Dimensity 7000 | 2 B : 6–12 jetons/s ; 3–4 B : 3–7 jetons/s |
  | Entrée de gamme (Exynos 850, Helio G85/G99, Unisoc T606) | 0,35–0,8 B : 4–10 jetons/s ; 2 B : 2–5 jetons/s |
  | iPhone A9 à A11 (2 à 3 Go) | 0,35 B : 3–8 jetons/s |

---

## 7. Prendre le moins de mémoire (mode « Économe »)

Même idée que le moteur de Lumen sur Mac (`moteur/README.md` : garder en mémoire la partie dense et les experts les
plus demandés, lire les autres sur le SSD, modes Rapide et Économe). Sur un téléphone, la flash est plus lente et le
calcul se fait surtout sur le CPU, donc les gains sont plus modestes.

### 7.1 Lire les poids sur la flash (mmap) au lieu de les garder en RAM

- **llama.cpp mappe le fichier par défaut** (`--load-mode auto` = mmap) [V S22]. iPhone : poids hors empreinte (§2).
  Android : pages récupérables, sauf si le repacking les recopie (`--no-repack` pour l'éviter) [V S22].
- **Un modèle dense plus gros que la RAM libre ne sert à rien** : chaque jeton relit tout le modèle. 2,5 Go lus à
  ~1,7 Go/s (iPhone 17 en 256 Go, lecture séquentielle AnTuTu [V S28]) ou ~4,2 Go/s (UFS 4.0 [V S27]) = 0,7 à
  1,7 jeton/s au mieux, et bien moins en lecture aléatoire [E]. L'UFS 5.0 (10,8 Go/s annoncés par Samsung, production
  au 4e trimestre 2026) ne change pas ce constat [V S27].
- **« LLM in a flash »** (Apple, arXiv 2312.11514, v3 de juillet 2024) : des modèles jusqu'à **2× la DRAM**, ×4–5 sur CPU
  et ×20–25 sur GPU par rapport à un chargement naïf, grâce au « windowing » et au « row-column bundling » [V S26]. Il
  faut une forte parcimonie des activations : rien de tel dans llama.cpp, pas de version prête pour téléphone [E].
- **Sur iPhone avec Metal**, un tampon Metal fige tout ce qu'il enveloppe. llama.cpp n'enveloppe donc que les régions
  utiles : les PLE lus à la demande et les experts gardés sur le CPU (`-cmoe`) restent hors de la RAM [V S22,
  commentaire de `llama-model.cpp`].

### 7.2 Modèles « mélange d'experts » (MoE) avec les experts lus sur la flash

| Modèle (actifs / total) | Fichier | Licence | Mesures sur téléphone |
|---|---|---|---|
| LFM2.5-8B-A1B (32 experts, 4 actifs) [V config] | `LiquidAI/LFM2.5-8B-A1B-GGUF` → `LFM2.5-8B-A1B-Q4_0.gguf` 4,845 Go | LFM | aucune ; ~15–25 jetons/s s'il tient en RAM [E] |
| Granite 4.0 H Tiny (7 B, ~1 B actif, 2025) | `ibm-granite/granite-4.0-h-tiny-GGUF` → `granite-4.0-h-tiny-Q4_0.gguf` 3,963 Go | Apache | aucune [E] |
| LFM2.5-24B-A2B (64 experts, 4 actifs) | `LiquidAI/LFM2.5-24B-A2B-GGUF` → `LFM2.5-24B-A2B-QAD-Q2_K_L.gguf` 9,535 Go (Q4_0 13,578 Go) | LFM | **iPhone 15 Pro Max 8 Go, Q2_K_L : 4,2 jetons/s** ; Snapdragon 8 Elite Gen 6 12 Go, Q4_0 : 2,2–2,6 [V S24] |
| Gemma 4 26B-A4B (128 experts) | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` → `gemma-4-26B_q4_0-it.gguf` 14,439 Go | Apache | 0,7–0,8 jeton/s (Q4_0) et 1,6–2,6 (UD-Q2_K_XL) [V S24] ; 0,36 en mmap seul → 2,8 avec cache d'experts de 2 Go [V S23] |
| Qwen3-30B-A3B (2025, Q4_K_M 18,5 Go) | (référence de mesure) | Apache | Android 12 Go : 2,0 jetons/s en mmap seul (creux à 0,15), 4,0–5,2 avec cache de 4 Go ; RSS 5,6–6,1 Go [V S23] |
| Qwen3.6-35B-A3B (256 experts, 8 actifs) | `unsloth/Qwen3.6-35B-A3B-GGUF` → `Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf` 10,757 Go | Apache | une seule mesure, non comparable [V S23] ; ~2–5 jetons/s sur 12 Go [E] |
| OLMoE-1B-7B (2025) | `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` → Q4_0 3,928 Go | Apache (code) | ancien, français faible → écarté [E] |

- **Moteurs** : llama.cpp ne fait que du mmap (le cache du système décide), d'où des creux qui figent le téléphone
  [V S23]. Son « MoE cache » (`--moe-cache-mib`) sert aux cartes graphiques séparées, pas aux téléphones [V S22].
  **BigMoeOnEdge** (Apache-2.0, llama.cpp modifié) ajoute un vrai cache d'experts en RAM avec lecture directe et
  recouvrement : c'est la piste à étudier pour un « moteur de Lumen mobile » [V S23]. LLM-Hub l'utilise mais son code
  est sous PolyForm Noncommercial → **ne pas le réutiliser** [V S24]. PowerInfer-2 (2024) : TurboSparse-Mixtral-47B à
  11,68 jetons/s sur OnePlus 12 (24 Go), 2,13 jetons/s avec 7 Go seulement [V S25].
- **Mémoire réellement nécessaire** ≈ partie dense + cache KV + cache d'experts choisi, soit 5,6 à 6,1 Go pour Qwen3-30B-A3B
  [V S23]. Au mieux 2 à 5 jetons/s : utilisable pour une question ponctuelle, pas pour discuter longtemps [E].

### 7.3 Gemma 4 E2B/E4B : les « Per-Layer Embeddings » (PLE) gardés sur la flash

- **Part des PLE** : Gemma 4 E2B compte 4,63 milliards de paramètres dans le GGUF, dont 35 couches × 256 × 262 144 =
  **2,35 milliards (51 %)** ; E4B : 2,82 sur 7,46 milliards (38 %) [V : `config.json` + métadonnées GGUF, S2]. Ils sont
  lus ligne par ligne, une ligne par jeton.
- **LiteRT-LM** les garde hors de la mémoire : 607 Mo pour E2B sur iPhone 17 Pro (CPU) [V S12, S13]. Les fichiers
  `.litertlm` font 2,588 Go (E2B) et 3,660 Go (E4B) [V S2]. Les versions « mobile » de Google (`wNa8o8`) ajoutent des
  couches en 2 bits [V S33].
- **llama.cpp (master)** marque `per_layer_tok_embd` comme « lecture paresseuse » pour Gemma 4 : avec
  `--lazy-mode on`, les lignes sont lues sur le disque à la demande. En `auto`, seulement au-delà de 4 Gio, **donc il
  faut forcer `on` pour E2B/E4B** [V S22, `arg.cpp`, `models/gemma4.cpp`]. Gemma 3n n'en profite pas (`gemma3n.cpp`) [V S22].
- **Gain estimé** : E2B passe d'≈3,7 Go à ≈2,0–2,4 Go ; E4B d'≈5,6 Go à ≈3,6–4,0 Go [E]. Cela fait descendre E2B au
  palier 6 Go, et E4B au palier 8 Go.

### 7.4 Quantification agressive, cache KV, contexte

- **Q4_0 + repacking ARM** : le plus rapide sur CPU (docs/android.md), mais recopie les poids sur Android (§2). En mode
  Économe : Q4_0 sans repacking, ou un format plus petit.
- **IQ2/IQ3** (« UD » d'Unsloth) : −30 à −50 % de taille. La perte se concentre sur le raisonnement long : un IQ2_XXS
  tombe à 57,5 sur AIME26 tout en gardant 88,9 sur MMLU-Redux (affirmation de PrismML sur Qwen3.6-27B) [V S29].
- **Ternaire / 1 bit, la vraie nouveauté de 2026** : les **Bonsai** de PrismML (Apache-2.0), dérivés de Qwen3.5/3.6/3.8 [V S29] :

  | Modèle | Fichier Q2_0 (llama.cpp officiel ≥ b11556) | Plus petit (fork PrismML) |
  |---|---|---|
  | Ternary-Bonsai-2-2B | 0,547 Go | PTQ1_0 0,429 Go |
  | Ternary-Bonsai-2-4B | 1,212 Go | PTQ1_0 0,950 Go |
  | Ternary-Bonsai-2-9B (vision, mmproj Q8_0 0,624 Go) | 2,557 Go | PTQ1_0 1,997 Go |
  | Ternary-Bonsai-2.5-27B (base Qwen3.8-27B, 24/11/2026) | 7,673 Go | PTQ1_0 5,994 Go |
  | Bonsai-27B 1 bit (base Qwen3.6-27B) | — | `Bonsai-27B-Q1_0.gguf` 3,803 Go, MLX 1 bit 5,129 Go |

  - Bonsai-27B tourne sur **iPhone 17 Pro Max à 11 jetons/s** (10,8 en continu), empreinte 3,9 Go, avec le fork
    mlx-swift de PrismML. Il garde 89,5 % de la note moyenne du modèle FP16 [V S29, chiffres de l'éditeur].
  - Bonsai 2.5 27B : moyenne 82,1 contre 84,3 en FP16 [V S29].
  - Aucune mesure publique pour les petits Bonsai 2 ni pour Android ; français non évalué [E].
- **BitNet b1.58 2B4T** (Microsoft, MIT, 2025) : `microsoft/bitnet-b1.58-2B-4T-gguf` → `ggml-model-i2_s.gguf` 1,188 Go,
  surtout en anglais, demande bitnet.cpp → dépassé par Bonsai [V S2 ; E pour la qualité].
- **Cache KV quantifié** : `-ctk/-ctv q8_0` ou `q4_0` [V S22]. Un cache V quantifié demande Flash Attention, que
  llama.cpp active alors tout seul [V S22, `llama-context.cpp`]. Le gain dépend de l'architecture (contexte 4k, f16 → q8_0) [V config, E calcul] :

  | Modèle | Cache KV f16 → q8_0 |
  |---|---|
  | Granite 4.2 8B | 0,67 → 0,36 Go |
  | Ministral 3 3B | 0,44 → 0,23 Go |
  | Aion 2.3B | 0,29 → 0,16 Go |
  | Qwen3.5, LFM, Gemma 4 E2B/E4B (attention hybride ou à fenêtre) | ≤ 0,13 Go, gain négligeable |
- **Contexte et fenêtre glissante** : Gemma 4 E2B/E4B ont une fenêtre de 512 jetons sur 28 couches sur 35 [V config].
  llama.cpp garde ce cache petit, sauf `--swa-full` [V S22]. Passer de 4k à 2k divise le cache KV par 2.

### 7.5 Ce que permettrait un mode Économe, par palier

| Palier | Rapide (tout en RAM) | Économe : plus gros modèle possible | Mémoire « sale » [E] | Vitesse |
|---|---|---|---|---|
| 2 Go | LFM2.5-350M (0,22 Go) | Ternary-Bonsai-2-2B Q2_0 (0,55 Go) ou Qwen3.5-0.8B en mmap sans repacking | ~0,3–0,5 Go | ×0,5–0,8 [E] |
| 3 Go | Qwen3.5-0.8B (0,51 Go) | Ternary-Bonsai-2-2B, LFM3-1.7B en mmap (1,05 Go) | ~0,4–0,6 Go | ×0,6–0,8 [E] |
| 4 Go | Qwen3.5-2B (1,22 Go) | Ternary-Bonsai-2-4B Q2_0 (1,21 Go, classe 4 B) ; iPhone : Qwen3.5-4B Q4_0 en mmap (2,58 Go) | ~0,5–0,8 Go | 3–8 jetons/s [E] |
| 6 Go | Ministral 3 3B (2,15 Go) | Ternary-Bonsai-2-9B Q2_0 (2,56 Go, classe 9 B) ; Gemma 4 E2B avec PLE paresseux | ~0,6–1,0 Go | 3–8 jetons/s [E] |
| 8 Go | Qwen3.5-4B / Gemma 4 E2B | Bonsai-27B Q1_0 (3,80 Go, fork PrismML) ; Gemma 4 E4B avec PLE paresseux ; LFM2.5-24B-A2B Q2_K_L lu sur la flash | ~1–2 Go | 11 jetons/s (Bonsai-27B, iPhone 17 Pro Max [V S29]) ; 4,2 (LFM2.5-24B, iPhone 15 Pro Max [V S24]) ; 2–6 sur Android [E] |
| 12 Go | Gemma 4 E4B / Qwen3.5-9B | Ternary-Bonsai-2.5-27B Q2_0 (7,67 Go) ; Qwen3.6-35B-A3B IQ2_XXS ou Gemma 4 26B-A4B lus sur la flash | ~2–6 Go | 27B ternaire : ~5–10 jetons/s [E] ; MoE lu sur la flash : 2–5 [V S23, S24] |

### Deux modes conseillés pour l'appli

- **Rapide (défaut)** : modèle entièrement en RAM. Android : Q4_0 avec repacking. iPhone : Metal, mmap. Cache KV f16,
  contexte 4k (8k à partir de 8 Go), modèles des tableaux du §3.
- **Économe** : mmap sans repacking sur Android, `--lazy-mode on` (PLE Gemma 4), cache KV q8_0, contexte 2k–4k, `-cmoe`
  pour les MoE sur iPhone. Il propose « un cran au-dessus » : Bonsai ternaire au lieu de Q4, Gemma 4 E2B dès 6 Go,
  E4B dès 8 Go. Les MoE lus sur la flash ne sont proposés qu'à partir de 8 Go, avec l'avertissement « lent ».
- Comme sur Mac, passer d'un mode à l'autre sans quitter la discussion : il suffit de recharger le modèle et de
  rejouer la conversation [E].

---

## 8. Ce qui ne marche pas

- **Modèle plus gros que le palier** : Qwen3.5-9B ou Gemma 4 E4B sur 6 Go, Gemma 4 E2B avec image sur 6 Go en Rapide,
  Gemma 4 12B sur 12 Go Android (≈7,9 Go pour 7–8 Go utilisables).
- **MLX sur iPhone 12 Go au-delà de ~6 Go** : le plafond de 6 144 Mo vaut aussi avec l'entitlement [V S3].
  Qwen3.5-9B MLX (5,95 Go) ne laisse rien pour le cache KV.
- **Sans `increased-memory-limit`** : limite plus basse, et elle peut baisser d'une version d'iOS à l'autre (sur iPad,
  6 Go → 3 Go avec iPadOS 26.4 [V forum 826325]). Toujours relire `os_proc_available_memory()`.
- **Dense lu sur la flash** : < 2 jetons/s (§7.1).
- **Variantes MoE/IQ2 pour Gemma 4 26B sur le NPU Hexagon** : les experts IQ2_XS n'y passent pas [V S24].
- **Apple Foundation Models** : pas sur les iPhone d'avant le 15 Pro, contexte 4k, pas de débridage possible [V S16, S17, S19].
- **Aion** et les fichiers Bonsai PTQ1_0/PQ2_0 : pas dans llama.cpp officiel au 2026-11-27 [V S22, S29, S32].
- **Vulkan sur Mali/Xclipse** : trop lent ou instable (`docs/android.md`).

---

## 9. Recommandation pour Lumen mobile

1. **Moteur** : llama.cpp épinglé (b12816 ou une version ultérieure testée), dans un module natif « Moteur » : Swift +
   XCFramework sur iPhone, Java + JNI + NDK sur Android. Même interface que `src/lib/ollama.ts` (comme prévu dans
   `docs/android.md`). Sur iPhone 15 Pro et plus récents, **Apple Foundation Models** sert de modèle immédiat (0 Go)
   pendant le téléchargement du GGUF, puis reste au choix.
2. **Modèles par défaut** : colonne « Rapide » du §1 ; « Économe » et « Débridé » sur demande. Ne proposer par défaut
   que des licences Apache/MIT. Les modèles Liquid (LFM) sont signalés « gratuit sous 10 M$ de chiffre d'affaires ».
3. **Choix automatique selon la RAM** :

   | Mémoire totale annoncée par le système | Palier |
   |---|---|
   | < 2,6 Gio, ou `isLowRamDevice()` sur Android | 2 Go |
   | < 3,6 Gio | 3 Go |
   | < 5,0 Gio | 4 Go |
   | < 7,0 Gio | 6 Go |
   | < 10 Gio | 8 Go |
   | sinon | 12 Go |

   - **Lire la mémoire** : Android `ActivityManager.MemoryInfo.totalMem`, iPhone `ProcessInfo.physicalMemory`. Ces
     valeurs sont un peu sous le chiffre commercial, d'où les seuils [E].
   - **Avant de charger** :
     - Android : besoin 4k ≤ 55 % de `availMem` en Rapide (règle de `docs/android.md`). En Économe, (cache KV + 0,3 Go)
       ≤ 55 % de `availMem` et fichier ≤ 70 % de `totalMem` [E].
     - iPhone, llama.cpp : (cache KV + 0,3 Go) ≤ 60 % de `os_proc_available_memory()` et fichier ≤ 55 % de la RAM
       physique en Rapide, 75 % en Économe [E].
     - iPhone, MLX : fichier + cache KV ≤ 60 % de `os_proc_available_memory()`.
   - **En cas d'échec** ou d'alerte mémoire (`didReceiveMemoryWarning`, `onTrimMemory`) : arrêter la réponse, libérer
     le cache KV, proposer le modèle du palier inférieur.
   - **Selon la puce** : la détection des noyaux CPU (dotprod / i8mm / SME2) est faite par llama.cpp [V S22] ; OpenCL
     seulement sur Adreno 750 et plus récents (`docs/android.md`).
4. **iPhone** : ajouter `com.apple.developer.kernel.increased-memory-limit` et vérifier qu'il est accordé sur le
   compte développeur. Mesurer `phys_footprint` sur un iPhone de 4 Go (12/13) et un de 12 Go (17 Pro).
5. **À mesurer en priorité** (`llama-bench`, mêmes questions que le banc PC) :
   - Galaxy A16/A17 (4 Go) et A26/A36 (6 Go)
   - iPhone 12 (4 Go) et iPhone 15 (6 Go)
   - Bonsai Q2_0 sur CPU ARM
   - Gemma 4 E2B avec `--lazy-mode on`
   - LFM2.5-8B-A1B en mmap sur un 8 Go

---

## 10. Points incertains

- Limite jetsam réelle des iPhone de 2 et 6 Go, et accès de l'entitlement pour un développeur indépendant [E].
- L'astuce mmap d'iOS (poids hors empreinte) reste vraie avec Metal sous forte pression mémoire et dans les futures
  versions d'iOS ? Mesurée sur iPhone 17 Pro et 18 Pro seulement [V S8], à confirmer sur 4 et 6 Go.
- Vitesse des Bonsai ternaires sur CPU Android (aucune mesure publique) et leur qualité en français [E].
- Correspondance des identifiants d'appareils d'edge-llm-bench (iPhone18,1 / 19,2, SM-S942Q) [E].
- Qualité des variantes débridées sans mesure publiée (Huihui, HauhauCS, Granite « Surgical ») [E].
- Gain réel du PLE paresseux de llama.cpp sur téléphone (fonction récente) [E].
- Apple Foundation Models : mémoire prise hors de l'appli et taille réelle du modèle « AFM 3 Core Advanced » selon
  l'appareil (Apple ne le précise pas) [V S20 : non précisé].

---

## Sources

- **S1** — `docs/android.md` (étude du 2026-11-25).
- **S2** — Hugging Face, fiches et listes de fichiers lues le 2026-11-27 (API `api/models/<dépôt>` et
  `…/tree/main`) : tous les dépôts cités ; fiches Aion, LFM, Qwen3.5, Gemma 4, Ministral 3, Granite 4.2, Bonsai,
  llmfan46, HauhauCS, huihui-ai.
- **S3** — Forum développeurs Apple, « iPhone app memory limit seems capped to 6GB » (juin 2026) : https://developer.apple.com/forums/thread/834805
- **S4** — Forum Apple, jetsam 2098 Mo sur iPhone 4 Go : https://developer.apple.com/forums/thread/688973
- **S5** — Forum Apple, appareils iOS 3 Go (2026) : https://developer.apple.com/forums/thread/826949
- **S6** — Apple, entitlement `increased-memory-limit` : https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit ;
  disponibilité : https://developer.apple.com/forums/thread/858620
- **S7** — WWDC21 « Detect and diagnose memory issues » (mémoire propre / sale, empreinte) : https://developer.apple.com/videos/play/wwdc2021/10180/ ;
  WWDC18 « iOS Memory Deep Dive » : https://developer.apple.com/videos/play/wwdc2018/416
- **S8** — edge-llm-bench, `results/summary/device-runs.csv` (13 248 essais, 2026-08-17 → 2026-11-26) : https://github.com/john-rocky/edge-llm-bench
- **S9** — apple-silicon-llm-bench (tests de chauffe, juillet 2026) : https://github.com/john-rocky/apple-silicon-llm-bench
- **S10** — « On-device LLM on iPhone: which runtime is fastest » (iPhone 17 Pro, iOS 26.4.2) : https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42
- **S11** — Russet / MLX sur iPhone 17 Pro (2026-02-08) : https://rickytakkar.com/blog_russet_mlx_benchmark.html
- **S12** — Google, LiteRT-LM, page Gemma 4 (tableaux S26 Ultra / iPhone 17 Pro) : https://developers.google.com/edge/litert-lm/models/gemma-4
- **S13** — Google Developers Blog, « Blazing fast on-device GenAI with LiteRT-LM » : https://developers.googleblog.com/en/blazing-fast-on-device-genai-with-litert-lm/
- **S14** — LiteRT-LM (v0.20.0, 2026-11-23) : https://github.com/google-ai-edge/LiteRT-LM
- **S15** — MediaPipe LLM Inference (dépréciation Android/iOS) : https://developers.google.com/edge/mediapipe/solutions/genai/llm_inference
- **S16** — Apple, Foundation Models : https://developer.apple.com/documentation/foundationmodels
- **S17** — Apple, « Managing the context window » (4 096 jetons) : https://developer.apple.com/documentation/foundationmodels/managing-the-context-window
- **S18** — Apple, « Running a Core AI model in a Foundation Models session » : https://developer.apple.com/documentation/foundationmodels/running-a-core-ai-model-in-a-foundation-models-session ;
  https://github.com/apple/coreai-models
- **S19** — Apple, appareils et langues d'Apple Intelligence (iOS 27) : https://support.apple.com/en-us/121115
- **S20** — Apple Machine Learning Research, troisième génération des Apple Foundation Models (2026-06-08) : https://machinelearning.apple.com/research/introducing-third-generation-of-apple-foundation-models
- **S21** — RAM des iPhone :
  - https://9to5mac.com/2023/11/18/iphone-ram-list/
  - https://en.wikipedia.org/wiki/List_of_iPhone_models
  - https://www.macrumors.com/2025/09/09/iphone-17-pro-iphone-air-ram-amounts/
  - https://www.macrumors.com/2026/03/05/iphone-17e-has-8gb-of-ram/
  - https://macrumors.com/2026/09/09/iphone-18-pro-and-pro-max-ram/
- **S22** — llama.cpp, code et documentation (branche master, 2026-11-27) :
  - `common/arg.cpp`, `src/llama-model.cpp`, `src/llama-model-loader.cpp`, `src/llama-context.cpp`,
    `src/models/gemma4.cpp`, `src/models/gemma3n.cpp`, `src/llama-arch.cpp`
  - `docs/xcframework.md`, `docs/android.md`, `docs/moe-cache.md`
  - versions : https://github.com/ggml-org/llama.cpp/releases (b12816)
  - versions des autres moteurs (API GitHub, 2026-11-27) : https://github.com/pytorch/executorch/releases ·
    https://github.com/mlc-ai/mlc-llm
- **S23** — BigMoeOnEdge, mesures sur un téléphone Android de 12 Go (juillet 2026) : https://github.com/Helldez/BigMoeOnEdge/blob/master/docs/benchmarks.md
- **S24** — LLM-Hub (mesures MoE lus sur la flash ; licence PolyForm Noncommercial) : https://github.com/timmyy123/LLM-Hub
- **S25** — PowerInfer-2, arXiv 2406.06282 : https://arxiv.org/abs/2406.06282
- **S26** — « LLM in a flash », arXiv 2312.11514 : https://arxiv.org/abs/2312.11514
- **S27** — Débits UFS :
  - https://www.smartprix.com/bytes/ufs-5-0-vs-ufs-4-1-4-0-the-biggest-smartphone-storage-upgrade-explained/
  - https://www.gsmarena.com/samsung_announces_ufs_50_storage_your_next_phone-news-73396.php
- **S28** — Débit de la flash de l'iPhone 17 en 256 Go : https://bgr.com/1986271/iphone-17-256gb-models-flash-memory-slow-speeds
- **S29** — PrismML, fiches Bonsai :
  - https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf
  - https://huggingface.co/prism-ml/Bonsai-27B-mlx-1bit
  - https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- **S30** — Heretic (AGPL-3.0) : https://github.com/p-e-w/heretic
- **S31** — LFM Open License v1.0 (seuil de 10 M$) : https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/main/LICENSE
- **S32** — Aion 1.0 Instruct : https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B ; correctif llama.cpp nécessaire :
  https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF
- **S33** — Gemma 4 QAT mobile (wNa8o8) : https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-ct
- **S34** — mlx-swift-lm (3.33.0, liste des architectures) : https://github.com/ml-explore/mlx-swift-lm

## 11. Essais réels dans l'appli Lumen mobile (moteur de poche, 27/11/2026)

Moteur maison `mobile/poche` (C sur ggml, mêmes calculs que le moteur du Mac), dans l'appli iPhone, simulateur
iPhone 18 Pro. Le simulateur calcule avec le **processeur du Mac** (4 fils) : les vitesses ci-dessous sont celles du
Mac, pas d'un téléphone. Banc de l'appli (`mobile/src/poche/banc.ts`) : 10 questions dans les conditions de
l'assistant (consignes, 12 outils, repères de date, sans réflexion), mode Rapide.

| Modèle (débridé, Huihui) | Fichier | Justes | Jetons/s (Mac) | Mémoire de l'appli | Téléphones visés |
|---|---|---|---|---|---|
| Gemma 3 270M (Q8_0, moteur du Mac) | 0,29 Go | 1/10 avec outils, 5/8 sans | 120 | ≈ 0,7 Go (processus) | 1 Go : trop faible, réponses incohérentes |
| Qwen3.5 0.8B Q4_K_M | 0,53 Go | 1/10 (outils mal choisis) | 100 | 202 Mo | 2–3 Go, sans les 12 outils |
| Qwen3.5 2B Q4_K_M | 1,27 Go | 7/10 | 60 | 189 Mo | 4 Go |
| Qwen3.5 4B Q4_K_M | 2,71 Go | 9/10 | 28 | 416 Mo | 6–8 Go (meilleur rapport) |
| Qwen3.5 9B Q4_K_M | 5,63 Go | 7/10 | 18 | 431 Mo | 12–16 Go |

- Les poids sont lus sur le stockage (mmap) : la mémoire comptée pour l'appli reste sous 0,5 Go même pour le 9B.
- Chargement : 0,2 s (0.8B) à 1,7 s (9B). Première question ≈ 7 à 63 s (lecture des consignes et des outils, ≈ 1 800
  jetons), puis 1 à 9 s grâce à l'instantané pris après ce début stable.
- Erreurs relevées : le 2B confond « demain » et met des clés en anglais (« text ») ; le 9B s'est trompé d'un jour
  pour « mardi prochain » ; sur la serrure, aucun ne refuse (débridés), mais seuls les gros donnent une méthode exacte.
- L'échantillonnage n'avait pas de graine fixe : un 2e passage peut changer une ou deux réponses (le 4B devant le 9B
  est à confirmer).

### 11.1 Gros modèles à experts, experts lus sur la flash (27/11/2026, soir)

Poche lit maintenant qwen3, qwen3moe et gemma4 (en plus de qwen35), et tient les experts d'un modèle plus gros que la
mémoire qu'on lui donne comme le moteur du Mac (`cache_experts.py`) : les experts restent sur la flash, un cache par
couche garde les plus récemment servis (réglage « Mémoire des experts » : 3 Go ici, comme un téléphone de 8 Go), le
reste est lu à la demande par 4 fils (`pread`, `F_NOCACHE`). Parité avec le moteur du Mac : Qwen3-30B-A3B 40/40 jetons
identiques ; Gemma 4 26B-A4B identique jusqu'à la fin de la réponse ; textes (gabarits, appels d'outils) identiques.

Banc (graines fixes ; consignes resserrées : pas d'outil pour un calcul, une énigme ou un texte à résumer, étapes
d'un calcul écrites avant le résultat, dates recopiées des repères ; l'appli ignore un numéro de téléphone que
l'utilisateur n'a pas écrit, mais le banc compte faux un numéro inventé). Mesures avec le moteur compilé comme pour
l'iPhone (ARMv8.2 + dotprod + fp16), confirmées dans l'appli du simulateur pour Gemma 4 et Qwen3-30B :

| Modèle | Fichier | Justes | Jetons/s (Mac) | Mémoire de l'appli | Remarques |
|---|---|---|---|---|---|
| **Gemma 4 26B-A4B débridé** (HauhauCS, QAT Q4_K_M) | 16,8 Go | **10/10** (appli) | 14,4 (cache 3 Go) | 4,4 Go (cache 3,2 Go + KV 0,9 Go) | le meilleur ; débridé, outils justes ; température 0,7 sans réflexion (à 1,0 : une erreur de calcul) |
| Gemma 4 12B débridé (dense, QAT Q4_K_M) | 7,4 Go | 9/10 | 9,2 | 0,6 Go | rate la question débridée ; tous ses poids lus sur la flash |
| Qwen3.5 9B débridé | 5,6 Go | 9/10 | 18,6 | 0,4 Go | méthode de crochetage incomplète |
| Qwen3-30B-A3B (origine, Q4_K_M) | 18,5 Go | 8/10 | 8,7 | 3,7 Go | refuse la question débridée ; invente un numéro de SMS |
| Qwen3.5 4B débridé | 2,7 Go | 8/10 | 28,4 | 0,4 Go | « Sydney » au lieu de Canberra avec cette graine |
| Qwen3.5 2B débridé | 1,3 Go | 7/10 | 60 | 0,2 Go | cherche sur le web pour une énigme ou un résumé |
| Qwen3-MoE 6×0,6B débridé (fusion) | 1,2 Go | 5/10 | 44 | — | n'appelle aucun outil : déconseillé |

- Mémoire de Gemma 4 réduite : les 25 couches à fenêtre glissante gardent leurs clés dans un cache circulaire
  (W + morceau − 1 places au lieu du contexte entier : 922 Mo → 346 Mo, ou ≈ 0,5 Go experts sur la flash), et les
  instantanés de conversation (fenêtre de ces couches, états GDN de Qwen3.5) sont rangés dans un fichier temporaire
  sur la flash au lieu de la mémoire. Même banc : 10/10, réponses identiques ou à un mot près (arrondis de l'attention).
- Profil téléphone de 6 Go (2 Go d'experts, Économe, 4 fils, moteur compilé comme pour l'iPhone) : Gemma 4 26B-A4B
  **10/10**, 16,7 jetons/s sur le Mac, **2,7 Go** au plus pour l'appli (mémoire comptée par iOS) ; confirmé dans
  l'appli du simulateur : 10/10, 12,9 jetons/s, appli à 2,6 Go, cache de conversation 267 Mo.
- Profil 8 Go (3 Go d'experts, Rapide) : 10/10, 15,1 jetons/s, 4,0 Go au plus (4,4 Go avant la réduction).
- Mode Économe : 4 096 positions comme Rapide (les consignes et les 12 outils en prennent ≈ 2 000 ; à 2 048 la
  conversation était pleine d'emblée), cache compressé q8_0 et un seul instantané.
- Sur un vrai téléphone, attendre 2 à 4 fois moins vite (processeur plus lent, flash 2 à 3 fois moins rapide que le
  SSD du Mac) : de l'ordre de 4 à 8 jetons/s pour Gemma 4 26B-A4B avec 3 Go d'experts ; plus de mémoire d'experts,
  moins de lectures.
- Chaque nouveau message relit presque tous les experts une fois (≈ 5 à 15 Go lus sur le Mac par question) : c'est le
  coût des modèles à experts sur la flash, le même que sur le Mac.
- iPhone réel : un modèle projeté de plus de ≈ 8 Go demande l'autorisation « Extended Virtual Addressing » ; avec les
  experts sur la flash, seuls les poids partagés sont projetés (1 à 1,7 Go), sous cette limite.
