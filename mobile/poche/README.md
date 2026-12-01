# Poche : le moteur de Lumen dans le téléphone

L'IA qui tourne dans l'iPhone, sans ordinateur ni Internet. © 2026 Nixovel. Tous droits réservés.

Même découpe que le moteur du Mac (`moteur/lumen_moteur`) et que Strata :

| Côté | Fichiers | Rôle (équivalent sur le Mac) |
|---|---|---|
| Natif (C, sur ggml) | `src/poche.c`, `src/experts.c`, `src/interne.h`, `include/poche.h` | lecture GGUF en mmap (`gguf.py`), BPE par octets (`tokeniseurs/bpe_octets.py`) et BPE à métaespace de Gemma 4 (`tokeniseurs/gemma4.py`), architectures qwen35, qwen3, qwen3moe et gemma4 (`architectures/qwen35.py`, `qwen3.py`, `gemma4.py`, calculées comme `calcul/ggml/calcul.py`), experts lus sur la flash dans un cache en mémoire (`cache_experts.py`), échantillonnage, instantanés de conversation (`generateur.py`) |
| Module iOS | `ios/MoteurPlugin.swift`, `LumenPoche.podspec` | module Capacitor « Moteur » : modèles du téléphone, chargement, jetons en flux, mémoire occupée |
| Appli (TypeScript) | `../src/poche/texte.ts`, `local.ts`, `banc.ts` | gabarits Qwen3.5, Qwen3 et Gemma 4, pré-découpage, analyse de la réflexion et des appels d'outils (`gabarit.py`, `outils_appel/qwen35.py`, `qwen2.py`, `gemma4.py`) ; même flux que `/lumen/api/chat`, donc la boucle d'outils de l'appli marche à l'identique |

ggml : la copie figée du moteur du Mac (`moteur/ggml`, v1.1.1, MIT), compilée telle quelle. Aucun autre code tiers.

## Construire

```bash
./construire.sh          # construit/PocheC.xcframework (simulateur + iPhone), CMake et Ninja du SDK Android
```

Puis `npx cap sync ios` (le Podfile inclut `pod 'LumenPoche', :path => '../../poche'`). iPhone : puce A13 (iPhone 11)
ou plus récente (instructions dotprod). Les modèles se déposent dans l'app Fichiers → Sur mon iPhone → Lumen → modeles.

## Vérifications

- `outils/reference.py` (Python du moteur du Mac, `LUMEN_CALCUL=ggml-cpu`) écrit la référence ; `poche-essai` (cible
  `POCHE_ESSAI`, Mac) la compare : BPE 141/141 morceaux identiques, production identique jeton pour jeton jusqu'à la
  fin de la réponse (Qwen3.5 0.8B).
- Qwen3 dense (0,6B) : mêmes 5 premiers candidats que le Mac à chaque pas ; Qwen3-30B-A3B : 40/40 jetons identiques,
  experts projetés ou lus sur la flash ; Gemma 4 26B-A4B : BPE 26/26, production identique jusqu'à la fin de la
  réponse, experts projetés ou sur la flash.
- Portage TypeScript comparé au moteur du Mac : Qwen3.5 (découpage 5/5, gabarit 5/5), Qwen3 (découpage 5/5, gabarit
  7/7, appels JSON 4/4), Gemma 4 (découpage 5/5, gabarit 8/8, appels 5/5).
- `poche-essai --serveur` fait tourner le banc de l'appli sur le Mac (mêmes questions, consignes, outils, graines) ;
  compilé avec `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` comme pour l'iPhone, il donne les
  mêmes réponses que l'appli (les instructions natives du Mac arrondissent autrement et changent parfois un tirage).

## Modes mémoire

- **Rapide** : cache KV f16, 4 096 jetons, 3 instantanés, poids préchargés (madvise).
- **Économe** : cache KV q8_0, 4 096 jetons, 1 instantané (le début stable : consignes et outils).

Gemma 4 : les couches à fenêtre glissante (25 sur 30) ont un cache circulaire de W + morceau − 1 places (une requête
n'en voit que W) ; les instantanés (fenêtre de ces couches, états GDN de Qwen3.5) vont dans un fichier temporaire
effacé à la fermeture, pas en mémoire. Revenir en arrière sans instantané reste gratuit tant que les W − 1 positions
d'avant n'ont pas été écrasées.

Les poids restent dans le fichier (mmap) : sur iPhone, ils ne comptent pas dans la limite mémoire de l'appli.

## Modèles à experts plus gros que la mémoire (comme `cache_experts.py` sur le Mac)

Réglage « Mémoire des experts » de l'appli (`poche_options.octets_experts`) : si les experts du modèle dépassent cette
taille, ils ne sont pas projetés en mémoire. Chaque couche garde un cache de P places (le moins récemment servi est
remplacé) ; les experts choisis par le routeur et absents du cache sont lus sur la flash par 4 fils (`pread`, hors du
cache de fichiers du système sur Apple). Un long prompt passe ses experts manquants par une zone tampon, sans évincer
ceux de la génération. Seuls les poids partagés (attention, FFN dense, plongements) sont projetés : l'espace
d'adresses de l'appli ne contient jamais les experts. Mesuré (Mac, simulateur, cache de 3 Go) : Qwen3-30B-A3B
(18,5 Go) 8,7 jetons/s, appli à 3,7 Go ; Gemma 4 26B-A4B (16,8 Go) 14,4 jetons/s, 4,4 Go, 10/10 au banc.
