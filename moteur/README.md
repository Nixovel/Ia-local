# Moteur de Lumen

Notre propre moteur pour faire tourner des modèles « mélange d'experts » géants sur un Mac qui n'a pas
assez de mémoire pour les contenir : il garde en mémoire la partie toujours utilisée et les experts les plus
demandés, et lit les autres sur le SSD au moment où un mot en a besoin.

Premier modèle visé : **Qwen3.8-Flash-Next GSQ-RCO Q2_0 (abliterated)**, 66 Go, sur un Mac M5 de 32 Go.
Depuis le 2026-11-26, le moteur est **générique** : il lit tout dans l'en-tête du GGUF (format de chaque tenseur,
taille des experts, couches en trop, fichier unique ou en morceaux) et fait aussi tourner **CYBER-FROST 3.8 Q2_K_S**
(83 Go, experts Q2_K + Q4_0), que le moteur de Strata ne sait pas lire (voir plus bas).

## Objectif : au moins aussi bien que Strata

Le moteur est comparé au vrai Strata (0.2.22, moteur Metal 0.1.69), sur la même machine, le même fichier et
les mêmes questions. But : **même vitesse ou mieux, mêmes réponses** (texte juste, outils, réflexion).

Référence mesurée le 2026-11-26 (Strata, préréglage « Flash-Next Lumen » : Q2_0, contexte 32K, sans image,
sans brouillon, experts lus sur le SSD) :

| Test | Strata |
|---|---|
| Question courte (≈ 100 jetons) | 16,7 jetons/s, premier mot à 1,4 s |
| Histoire (500 jetons) | 15,4 jetons/s |
| Code Python (316 jetons) | 13,2 jetons/s |
| Mode Agent dans Lumen (prompt de 2 319 jetons) | prompt lu en ≈ 10 s, puis 13,1 jetons/s |
| Tour suivant (2 456 / 2 495 jetons déjà lus) | réponse complète en 3 s |
| Mémoire occupée | 11 à 14 Go |

## Étapes

1. **Un texte juste** — ✅ fait le 2026-11-26. En mode déterministe, mêmes mots que Strata sur 95 des 96 premiers
   mots des trois questions de référence (`outils/verifier.py`), écart moyen de log-probabilité 0,003 à 0,023. La
   seule différence est une quasi-égalité (« crée » / « provoque », 0,1 d'écart chez les deux moteurs).
2. **La vitesse** — ✅ au niveau de Strata ou mieux le 2026-11-26 (départ : 7,6 jetons/s, prompt de 2 300 jetons
   en 47 s). Mesuré par `outils/banc.py` sur notre serveur, mêmes questions que Strata :

   | Test | Strata | Lumen |
   |---|---|---|
   | Question courte | 16,7 jetons/s | 15,7 jetons/s, premier mot à 1,2 s |
   | Histoire (500 jetons) | 15,4 jetons/s | 16,1 jetons/s |
   | Code Python | 13,2 jetons/s | 15,2 jetons/s |
   | Long prompt | 2 338 jetons en 13,8 s | 2 299 jetons en 9,5 à 10 s (3 940 en 15,5 s), puis 13,6 jetons/s |
   | Tour suivant | premier mot à 2 s | premier mot à 0,9 s |
   | Mémoire | 11 à 14 Go | 20,4 Gio actifs (16 Gio d'experts en cache), pic 21,7 Gio |

   Ce qui a compté (mesures dans `outils/profil.py`) : mémoire « câblée » (`mx.set_wired_limit`, ×1,5 à elle
   seule), noyaux Metal qui calculent directement sur les blocs GGUF (MoE Q2_0 dans l'arène du cache, IQ4_XS,
   Q3_K, Q5_K, BF16), une seule attente par couche (le routeur), lecture des longs prompts couche par couche avec
   les experts lus en fond, cache d'experts préchauffé par un profil d'usage (`profils/`, `outils/profil.py
   --calibrer`).
3. **Lumen** : même API que Strata (`serveur.py`), donc `agent/strata.ts` sait déjà lui parler. Lumen liste tout
   seul les modèles que le moteur sait lire (`python -m lumen_moteur --lister`, dossiers `~/modeles-geants` et
   `~/modeles-ia` par défaut, variable `LUMEN_MODELES_DIRS`), chacun sous « lumen/<nom> » ; en choisir un démarre
   le moteur avec ce fichier (un seul gros moteur à la fois).
4. **Moteur générique et CYBER-FROST 3.8** — ✅ le 2026-11-26. Référence : llama.cpp (llama-server b12651 du
   Homebrew d'Ollama, `lancer.sh` sans décodage spéculatif, pénalités neutralisées : `outils/banc.py --llama`),
   mesures dans `mesures/cyberfrost-llama-20261126-151211.json` et `mesures/cyberfrost-lumen-20261126-152049.json`.

   | Test | llama.cpp (experts sur le CPU, lus en mmap) | Lumen |
   |---|---|---|
   | Mêmes mots (mode déterministe, 3 × 32 premiers mots) | — | 94/96 (31, 31, 32), écart moyen de log-prob 0,013 à 0,019 ; les 2 écarts sont des quasi-égalités : « create »/« write » (0,13 d'écart chez nous, 0,04 chez llama.cpp) et « The »/« \n\n » (0,29 et 0,15) |
   | Question courte (prompt de 135 jetons) | 0,74 jeton/s, prompt lu en 27 s | **16,3 jetons/s**, premier mot à 8 s (cache froid) |
   | Histoire / code | 0,75 / 0,77 jeton/s | **15,4 / 15,3 jetons/s** |
   | Long prompt (5 452 jetons) | lu en 199 s, puis 0,70 jeton/s | **lu en 34 s, puis 13,1 jetons/s** |
   | Tour suivant (5 448 jetons repris) | premier mot à 158 s | **premier mot à 1,7 s**, 14,1 jetons/s |
   | Mémoire (empreinte) | — | 19,2 Gio en mode rapide ; 11,5 Gio, pic 12,8 Gio en mode econome (10,6 jetons/s) |

   Ces écarts sont du bruit de calcul : nos deux façons de lire le prompt (d'un coup, ou jeton par jeton en float32)
   diffèrent entre elles de 0,02 en moyenne (0,14 au plus), autant que de llama.cpp, et la lecture jeton par jeton
   choisit « write » comme llama.cpp. Imiter la quantification 8 bits des activations de llama.cpp sur le CPU
   (`LUMEN_EMULER_LLAMA=1`, diagnostic) ne rapproche pas les deux moteurs (94/96 aussi).
   Détails des formats et des noyaux : `docs/formats.md`, annexe B.

## Lancer le moteur

```bash
cd moteur
.venv/bin/python -m lumen_moteur --modele ~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf --port 8081
```

Avec CYBER-FROST : `--modele ~/modeles-ia/cyber-frost-3.8/CYBER-FROST-3.8-Q2_K_S.gguf`. Réglage de mémoire :
`--memoire rapide` (défaut, ≈ 20 Go, cache d'experts de 14 Gio pour Flash-Next) ou `--memoire econome` (≈ 11 à
14 Go : cache de 6,5 Gio, 2 instantanés de conversation ; Flash-Next 12,3 jetons/s au lieu de 15, empreinte 11,5
Gio, pic 12,9 Gio), ou variable `LUMEN_MEMOIRE`. Lumen le règle (`GET`/`POST /lumen/api/reglages`). Lister les
modèles lisibles : `.venv/bin/python -m lumen_moteur --lister ~/modeles-geants ~/modeles-ia` (JSON, en-têtes
seulement, ~0,3 s) ; un modèle illisible est refusé au chargement avec la raison en français.

Vérifier les réponses contre Strata : `.venv/bin/python outils/verifier.py` (contre llama.cpp pour CYBER-FROST :
`--modele … --reference mesures/cyberfrost-llama-….json`). Mesurer un serveur (Strata ou le
nôtre) : `.venv/bin/python outils/banc.py --url http://127.0.0.1:8081 --nom lumen`, puis
`outils/banc.py --comparer mesures/strata-….json mesures/lumen-….json`. Profil de vitesse sans serveur (génération
cache froid et chaud, prompt de 2 300 jetons, mémoire) : `.venv/bin/python outils/profil.py`.

## Organisation

- `lumen_moteur/` : le moteur (Python + MLX + noyaux Metal).
  - `gguf.py` (lecture du fichier), `quants.py` (17 formats de poids, identiques à Strata au bit près, et passages
    sans perte vers l'affine de MLX), `poids.py` (poids par couche), `cache_experts.py` (experts en mémoire, de
    taille et de format lus dans l'en-tête, lus sur le SSD à la demande), `noyaux.py` (noyaux Metal maison : un
    « chargeur » par format — 16 formats — pour les GEMV, les déquantifications et le MoE de n'importe quel trio de
    formats ; MoE Q2_0 historique), `catalogue.py` (ce que le moteur sait lire : diagnostic et liste des modèles) ;
  - `blocs/` : `gdn.py` (Gated DeltaNet), `qsa.py` (attention complète + indexeur), `hyper.py` (4 flux),
    `ple.py` (table n-gram), `moe.py` (experts), `entree_sortie.py` ;
  - `modele.py` (passe avant), `generateur.py` (génération, reprise des conversations), `tokeniseur.py`,
    `gabarit.py`, `serveur.py` (API compatible OpenAI, comme Strata), `__main__.py`.
- `outils/` : `banc.py` (vitesse et réponses d'un serveur), `verifier.py` (mêmes mots que Strata ?), `profil.py`
  (vitesse du moteur seul, et profil d'usage des experts).
- `profils/` : usage des experts par modèle (préchauffage du cache au chargement) : Flash-Next et CYBER-FROST.
- `mesures/` : résultats du banc (dont la référence de Strata).
- `docs/` : la carte du modèle et les spécifications (formats de poids, attention, blocs, MLX et SSD).
- `tests/` : vérifications sur le vrai modèle (ignorées s'il n'est pas sur la machine).

Tout le code est écrit pour Lumen. Les moteurs existants (Strata, llama.cpp, mlx-lm) servent seulement à
comprendre le format et l'architecture, et à comparer les résultats : on n'en recopie pas le code.

## Installer et vérifier

```bash
cd moteur
/opt/homebrew/bin/python3 -m venv .venv
.venv/bin/pip install mlx numpy
.venv/bin/python -m unittest discover -s tests
```
