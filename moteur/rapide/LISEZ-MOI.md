# Moteur rapide de Lumen (cartes NVIDIA)

Ce dossier est le **code de [Basalt](https://github.com/jesdga95/basalt) 0.11.0**, repris dans le moteur de Lumen.
Copyright (c) 2026 Jesús Gulfo, licence MIT : `LICENSE` (à garder avec toute copie) et `THIRD_PARTY_LICENSES`.

`lumen_moteur/rapide.py` s'en sert à la place des noyaux ggml quand il y a une carte NVIDIA, `bin/basalt(.exe)` et un
paquet `.basalt` dans le dossier du modèle. Sinon, le moteur habituel sert le modèle comme avant.

## Ce que Lumen a ajouté ou changé

| Fichier | Changement |
| --- | --- |
| `serve/lumen.py` | nouveau : routes `/lumen/*`, plafond de réflexion, champs `lumen_*` de `/props`, arrêt avec le parent |
| `serve/live.py` | phrases de Lumen sur la fiche d'une requête |
| `serve/service.py`, `serve/service_think.py` | phrase et début de réponse donnés par Lumen, rappel dans la réflexion |
| `serve/handler.py`, `handler_chat.py`, `handler_pages.py`, `server.py` | appels de `serve/lumen.py`, refus d'un texte trop long dans les mots de llama-server |

### DeepSeek V4.1 sur un PC de 32 Go (Windows)

Le modèle (241 Go) reste sur le SSD et le moteur y prend sans arrêt des morceaux (« experts »). D'origine, ces lectures
remplissaient la mémoire de Windows, et le garde-fou arrêtait le moteur à la deuxième question. Mesuré le 25/12/2026
sur une RTX 5080, 32 Go et un 990 PRO : 11,6 jetons/s puis arrêt avant ; 13,6 / 17,2 / 16,7 jetons/s sans arrêt après
(moteur habituel de Lumen, mêmes questions : 13,1 / 12,0 / 13,9). Avec une carte seulement ; à plusieurs, rien ne change.

| Fichier | Changement |
| --- | --- |
| `src/platform/direct_file.*`, `src/platform/file.cpp` | lecture du paquet sans passer par la mémoire de Windows (`LUMEN_LECTURE_CACHE=1` : comme avant) |
| `src/core/expert_tier*.cpp`, `expert_tier.hpp` | le paquet n'est plus projeté en mémoire ; un expert déjà sur la carte laisse sa place en premier ; places alignées sur les pages du fichier |
| `src/core/file_reads.*` | le SSD écrit directement à la place définitive, sans recopie |
| `src/core/ram_load.cpp` | `LUMEN_EPINGLE_MARGE_MIO` : marge de la mémoire épinglée (donnée par `rapide.py`) |
| `src/models/deepseek41/model.*`, `prefill_ffn_stq.cpp`, `src/ngram/ple_reader.*` | emploi de ces lectures |
| `src/program/generate/adapter.cpp` | la projection qui sert à lire l'en-tête est rendue avant de servir |
| `cmake/requirements.cmake` | version de CUDA écrite sur place |
| `serve/models/deepseek41.py` | sans réflexion, la ligne « Reasoning Effort » reste en tête, comme dans le moteur habituel |

Appels d'outils de la version 1214 IQ1_M (très compressée) : sans consigne, elle en écrit parfois un dans une forme inventée,
quel que soit le moteur. Probabilité qu'elle donne à la bonne balise au moment de l'écrire, en moyenne : 0,62 avec le moteur
habituel, 0,64 avec celui-ci (0,56 sans la ligne « Reasoning Effort »). Avec les outils et la consigne de l'agent de Lumen, une
mission complète : aucun appel raté. `rapide.py` donne aussi le tirage du moteur habituel (température 0,6, top-p 0,95 ; ce
serveur part de 1 et 1) et garde la consigne lue dès 256 jetons : une nouvelle discussion avec les mêmes outils commence en
0,5 s au lieu de 7 s.

Non repris : `tests/`, `docs/`, `serve/tests/`, les outils de mesure de `tools/`.

## Le programme (`bin/`)

Il n'est pas dans Git (plus de 700 Mo avec les bibliothèques cuBLAS de NVIDIA). Il se compile d'ici avec Visual Studio 2022
et le compilateur CUDA 13 (cible `basalt`) ; celui de la version officielle 0.11.0 marche aussi, sans les changements
ci-dessus :

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_PYTHON_ENV=OFF -DCMAKE_CUDA_ARCHITECTURES=120

## Faire le paquet d'un modèle

    python tools/convert/convert.py --gguf MODELE-00001-of-0000N.gguf --out MODELE.basalt

(`--dspark BROUILLON.gguf` et `--mmproj VISION.gguf` pour DeepSeek V4.1.) Le ranger à côté du GGUF, que Lumen garde
pour le nom, le gabarit et le secours.
