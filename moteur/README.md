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
5. **Flash-Next en 3 bits : IQ3_XXS** (SC117, abliterated, 76 Go ; experts gate/up en IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS
   ou IQ3_S selon la couche, down en Q2_0 ou IQ4_NL) — ✅ sur le vrai fichier le 2026-11-26. Poids décodés identiques
   à Strata au bit près (15 formats) ; **95/96 mots identiques à Strata** (`outils/verifier.py`, référence
   `mesures/strata-iq3xxs-20261126-185737.json`), la seule différence étant une quasi-égalité (« brû » / « aspir »).
   Mesures (`outils/banc.py`, mêmes questions, serveur démarré à froid ; Strata 0.2.22 `--model iq3_xxs`, 32K, sans
   brouillon, experts lus sur le SSD) :

   | Test | Strata IQ3_XXS | Lumen rapide | Lumen econome | rappel : Lumen Q2_0 (rapide) |
   |---|---|---|---|---|
   | Question courte | 10,6 jetons/s, 1er mot 2,4 s | **13,0**, 1,2 s | 11,4, 1,6 s | 15,6 |
   | Histoire (500 jetons) | 10,2 | **13,7** | 10,8 | 16,1 |
   | Code Python | 9,4 | **12,5** | 9,2 | 15,2 |
   | Long prompt (9 739 jetons) | lu en 65 s, puis 9,5 | **lu en 52 s**, puis 11,4 | lu en 51 s, puis 9,7 | — |
   | Tour suivant (9 732 jetons repris) | 1er mot 2,5 s, 8,5 | **1,4 s**, 11,0 | 1,8 s, 8,2 | — |
   | Mémoire (empreinte) | 10 à 12 Go | 18,5 Gio au départ, 21,3 après | 11,4 au départ, 12,5 après | 19,7 Gio |

   Mêmes textes que Strata (code et tour suivant en entier, les autres jusqu'à une quasi-égalité). Ce qui a compté :
   les matrices denses Q6_K de ce fichier gardées en blocs GGUF (−0,6 Gio, ~5 ms de moins par jeton, et le mot 0 de
   « court » redevenu celui de Strata), des places de taille variable dans le cache d'experts (ci-dessous) et la
   correction d'un défaut d'`adopter` qui faussait des experts du cache après un long prompt (texte « !!!! »).
   Profil de préchauffage : `profils/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS.npy` (`outils/profil.py
   --calibrer`). Détails : `docs/formats.md`, annexe C.
6. **Places de taille variable** — ✅ le 2026-11-26. Une place du cache avait la taille du plus gros expert de toutes
   les couches (2 329 600 o) alors qu'un expert d'IQ3_XXS en pèse 1 746 133 en moyenne : 25 % de la mémoire du cache
   perdue. Désormais une classe de places par taille d'expert (9 pour IQ3_XXS, une seule pour Q2_0 et CYBER-FROST,
   inchangés), réparties selon le profil d'usage. Même mémoire, **+35 % d'experts en cache** ; experts lus par jeton
   −30 % en rapide (12,3 jetons/s contre 11,7 avec la place unique, `outils/profil.py`), −15 à 20 % en econome (10,6
   contre 9,9) ; long prompt de 2 295 jetons lu en 15,3 s au lieu de 17,4 en econome.
7. **Réglage de mémoire à chaud** — ✅ le 2026-11-26. Passer de « rapide » à « econome » (ou l'inverse) ne redémarre
   plus le moteur : `POST /lumen/memoire {"memoire": "econome"}` (Lumen l'appelle depuis `POST /lumen/api/reglages`
   et répond `"applique": true`). Le cache d'experts change de taille (l'ancienne arène rendue d'abord, puis les experts
   les plus récents relus sur le SSD ; une arène plus grande finit de se remplir en fond), la partie dense et les
   conversations gardées restent. Mesuré avec IQ3_XXS : rapide → econome en 1,4 s (empreinte 21,3 → 12,4 Gio),
   econome → rapide en 1,8 s (12,4 → 19,4 Gio) ; la conversation de 9 766 jetons reprend ensuite sans relire son
   prompt (9 759 jetons repris, premier mot en 0,5 à 0,9 s). Le moteur attend la fin d'une réponse en cours.

8. **Contexte agrandi, consignes gardées, MTP mesuré** — décembre 2026 (détails et mesures : `docs/mlx-et-ssd.md` § 9,
   outil `outils/mesure_opti.py`).
   - **Contexte** : `--contexte auto` (défaut, Lumen le passe) calcule sur un Mac ce que permet la mémoire, pour qwen4exp
     et qwen35 (`lumen_moteur/contexte.py`) : un long contexte doit tenir deux fois (conversation + son instantané) ;
     jamais moins de 32 768 (l'ancien défaut), jamais plus que l'entraînement. Flash-Next : 31,5 Kio par jeton, arène
     d'experts élastique au-delà de 32 768 jetons → **49 152 jetons en econome, 114 688 en rapide** (moins si la mémoire
     disponible au démarrage est faible). Validé sur un long document (voir `docs/mlx-et-ssd.md` § 9.2), qui a
     révélé un dépassement de mémoire de l'attention masquée à 100 000 jetons, corrigé (`blocs/qsa.py`). Le moteur l'annonce (`/v1/models`, `/props` → `lumen_contexte`) ; Lumen le
     reprend dans `/api/show`, `/api/tags` et `/api/ps`. Les instantanés sont bornés en octets.
   - **Premier mot** : l'état des consignes et des outils (fin du premier message) est un « socle » gardé à part, et
     sur le disque (≤ 512 Mio) ; un segment de 65 à 256 jetons (la question) est lu « à la demande » (seuil
     `SEUIL_COUCHE` 64 → 256), ses experts rangés au bout froid du cache. Vraie requête de Lumen (mode Agent + Web,
     3 307 jetons de consignes), econome, SSD libre : nouvelle conversation **20,9 à 24,4 s → 2,8 à 3,0 s**, y compris
     au premier message après un redémarrage (socle relu en 0,04 s) ; tours suivants 3,6-3,9 → 3,2-3,4 s ; textes
     identiques (8/8).
   - **MTP de Flash-Next (faisabilité, rien téléchargé)** : vérifier 2 / 3 / 4 jetons coûte 1,35 / 1,65 / 2,06 fois un
     jeton (cache d'experts compris).

9. **Flash-Next plus rapide en écrivant : MTP et lecture d'avance** — décembre 2026 (détails : `docs/mlx-et-ssd.md`
   § 10 ; outils `outils/mesure_opti.py vitesse` et `exactitude`). Les deux sont actifs par défaut et cumulés ; **le
   texte ne change pas d'un jeton** en mode déterministe (16/16 groupes de réponses identiques, réflexion comprise).
   - **Vérification exacte** (`lignes_exactes.py`, `Modele.verifier` / `retenir`) : les n + 1 jetons d'un brouillon en
     une passe, chaque ligne AU BIT PRÈS comme un jeton seul (noyaux d'une ligne de MLX, lus dans ses en-têtes, pour
     plusieurs lignes à la fois ; attention et PLE ligne après ligne). 83/83 lignes identiques sur le vrai modèle,
     contexte court et long ; vérifier 2 / 3 jetons coûte 1,17 / 1,38 fois un jeton (cache chaud).
   - **Tête MTP** (`architectures/qwen4exp_mtp.py`) : `mtp-q2_0.gguf` du dossier du modèle, rattaché par le catalogue
     (champ `mtp`) ; 0,83 Gio pris sur l'arène des experts (empreinte du mode inchangée) ; brouillon automatique de 1
     à 4 jetons (`speculation.Reglage`, désormais par position et remesuré à chaque requête) ; `--mtp non` la coupe.
   - **Lecture d'avance** (`lecture_avance.py`, `cache_experts.anticiper`) : le routeur de la couche suivante, lu en
     même temps que celui de la couche courante, désigne au plus 4 experts à lire en fond pendant que la puce calcule,
     dans des places réservées hors du LRU. `LUMEN_LECTURE_AVANCE=0` la coupe.
   - Vitesse (moyenne de 4 requêtes longues dont la vraie requête Agent de Lumen, 320 jetons, cache neuf / chaud, sur
     batterie) : **rapide 11,7 / 12,5 → 17,5 / 17,4 jetons/s** (MTP seul 16,9 / 16,5 ; lecture d'avance seule 13,2 /
     13,0) ; **econome 10,0 / 10,0 → 12,2 / 12,4** (MTP seul 11,7 / 11,6 ; lecture d'avance seule 10,9 / 10,9).
   - **qwen4exp générique** (`docs/mlx-et-ssd.md` § 11) : largeur, couches, experts, têtes et tenseurs fusionnés lus
     dans l'en-tête ; Qwen4-35B-A3B (UD-Q6_K_XL) est accepté et répond (premier essai), Flash-Next garde ses textes.

10. **Petits ajouts au-dessus d'une longue conversation (mode Agent)** — décembre 2026, branche opti-prefill (détails :
    `docs/mlx-et-ssd.md` § 13 ; outil `outils/mesure_opti.py ajouts` ; tests `tests/test_prefill.py`).
    - **Experts par tuiles** (`noyaux.moe_tuiles`) : un segment de prompt décode chaque expert une fois pour tous ses
      jetons (avant : une fois par jeton, ou l'union en float16), matrices 8 × 8 en float32.
    - **Lecture par l'union** des experts choisis, prédite une couche d'avance et lue en fond (avant : tous les absents
      de chaque couche au-delà de 256 jetons, ou l'union sans recouvrement en deçà) ; petits segments lus dans le cache
      lui-même, au bout froid, sans reprendre les zones tampon.
    - **Un segment d'un trait** (`Modele.avancer_points`) : états gardés aux frontières de message au passage, au lieu
      d'une passe (et d'une relecture des experts) par message.
    - Serveur lancé comme Lumen, econome, IQ3_XXS : étapes d'agent de ≈ 100 / 500 / 800 jetons à 5 000-15 000 jetons de
      contexte **4,8-5,0 → 2,9-3,0 s, 9,8-10,3 → 5,2-6,0 s, 13,1-15,1 → 6,3-7,7 s** ; prompt neuf de 4 361 jetons
      **35,5 → 23,8-26,1 s** ; écriture inchangée (10 à 11 jetons/s à 11 000-16 000 jetons) ; verifier 95/96.

11. **Ne plus relire pour rien : cache sur le disque, socles prêts au chargement** — décembre 2026, branche opti-cache
    (détails : `docs/mlx-et-ssd.md` § 14 ; outils `outils/mesure_opti.py cache` et `rejouer` ; tests
    `tests/test_cache_disque.py`).
    - **Conversations gardées sur le disque** (`lumen_moteur/cache_disque.py`) : l'état d'où repartira la requête
      suivante de chaque conversation, et les socles, écrits en fond au calme (fichier temporaire, fsync, renommage ;
      signature du format, du modèle et des sources qui calculent ; place bornée, LRU) ; à l'arrêt, ce qui attend est
      écrit (0,1 à 0,3 s). Reprise après un redémarrage, econome, IQ3_XXS : conversation de 5 000 / 10 000 / 15 000
      jetons **9,6 / 35,9 / 63,1 s → 2,6 s**, même texte qu'une reprise en mémoire.
    - **Socles préparés au chargement** : les socles périmés (sources modifiées) relus en fond, une vraie requête passe
      devant ; premier message en mode Agent 60 s après le chargement **19,4 → 2,3 s**.
    - **Socle intermédiaire** (`lumen_socle`, envoyé par `agent/strata.ts`) : nouvelle conversation après un souvenir
      retenu **27,6 → 3,2 s** ; **instantané repris gardé** : message qui suit une correction du code en econome
      **11,1 → 2,1 s** ; **fin de réponse reprise** quand le rendu suivant la redonne jeton pour jeton.
    - Réglages : `LUMEN_CACHE_CONVERSATIONS` (8), `LUMEN_CACHE_GIO` (8), `LUMEN_CACHE_SOCLES` (8),
      `LUMEN_CACHE_SOCLES_GIO` (2), `LUMEN_CACHE_JALONS` (2), `LUMEN_CACHE_ESPACEMENT` (2048), `LUMEN_CACHE_PREPARER`
      (4), `LUMEN_CACHE_DISQUE=0` (rien sur le disque). verifier 95/96.

12. **Vitesse d'écriture** — décembre 2026, branche opti-ecriture (détails : `docs/mlx-et-ssd.md` § 15 ; outils
    `outils/banc_vitesse.py`, `outils/mesure_opti.py ajouts` ; tests `tests/test_ecriture.py`, `tests/test_qsa.py`).
    - Diagnostic : en econome, le SSD borne l'écriture (≈ 150 experts lus par jeton, ≈ 60 ms par jeton vérifié de
      plus), pas l'attention (0,94 ms par couche QSA à 2 000 comme à 16 000 jetons) ; l'arène est le levier
      (0,67 Gio de moins : −6 à −8 % ; 2 Gio de plus : +14 à +15 %).
    - **Réglage « auto »** (`lumen_moteur/pression.py`) : econome au départ, l'arène des experts grandit par paliers de
      1 Gio jusqu'à celle de rapide quand le Mac a de la mémoire vraiment libre (une minute de relevés favorables :
      niveau de pression normal, rien d'échangé ni de compressé en plus, 6 Gio récupérables laissés au système), et la
      rend dès que la pression monte (entre deux jetons d'une réponse). Lumen : troisième choix « Auto » (défaut sous
      macOS quand rien n'est choisi). Réglages : `LUMEN_AUTO_MARGE_HAUTE` (6), `LUMEN_AUTO_MARGE_BASSE` (3),
      `LUMEN_AUTO_MONTEE_S` (60), `LUMEN_AUTO_ATTENTE_S` (300).
    - **K et V sur 8 bits au-delà de 4 096 positions**, en option, **coupé par défaut** (`blocs/qsa.py` ;
      `LUMEN_KV8=1` l'active) : 960 o de moins par position et par couche QSA ; sur une conversation à 11 000 et
      16 000 jetons, écarts de logits au niveau de ceux de deux découpages du même prompt en float16 (à confirmer sur
      d'autres contenus) ; activé, l'arène d'econome ne rétrécit plus à 16 400 jetons (≈ 25 000 au lieu de
      ≈ 16 500) et l'empreinte maximale relevée passe de 17,1-18,0 à 16,6-17,0 Gio. Vérification MTP au bit près.
    - **Copie du contexte** (`lumen_moteur/copie.py`, « prompt lookup ») : jamais plus rapide que la tête MTP (qui
      accepte déjà 92 à 99 % du code recopié) ; coupée par défaut, `LUMEN_COPIE=1` l'active.
    - **Banc de vitesse automatique** (voir plus bas) ; verifier 95/96.

## Lancer le moteur

```bash
cd moteur
.venv/bin/python -m lumen_moteur --modele ~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf --port 8081
```

Avec CYBER-FROST : `--modele ~/modeles-ia/cyber-frost-3.8/CYBER-FROST-3.8-Q2_K_S.gguf` ; avec Flash-Next en 3 bits :
`--modele ~/modeles-geants/flash-next-iq3_xxs/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf`.
Contexte : `--contexte auto` (défaut : voir l'étape 8) ou un nombre de jetons ; Lumen le règle par `LUMEN_CONTEXTE`.
Réglage de mémoire : `--memoire rapide` (défaut, ≈ 20 Go, cache d'experts de 14 Gio pour Flash-Next) ou
`--memoire econome` (≈ 11 à 14 Go : cache de 6,5 Gio, 2 instantanés de conversation ; Flash-Next 12,3 jetons/s au lieu
de 15, empreinte 11,5 Gio, pic 12,9 Gio), ou `--memoire auto` (econome au départ ; l'arène des experts grandit
jusqu'à celle de rapide quand la mémoire du Mac est vraiment libre et la rend dès que la pression monte : étape 12 ;
défaut de Lumen sous macOS quand rien n'est choisi), ou variable `LUMEN_MEMOIRE` ; changeable à chaud, moteur lancé
(`POST /lumen/memoire`). Lumen le règle (`GET`/`POST /lumen/api/reglages`, appliqué tout de suite). Lister les
modèles lisibles : `.venv/bin/python -m lumen_moteur --lister ~/modeles-geants ~/modeles-ia` (ces dossiers plus
`~/.lumen/modeles` ; JSON, en-têtes seulement, ~0,3 s, sans MLX) ; un modèle illisible est refusé au chargement avec
la raison en français.

**Banc de vitesse** (à lancer après tout changement du moteur, ≈ 5 min, aucun autre modèle chargé ; le moteur de
l'utilisateur sur 8081 l'annule) :

```bash
cd moteur
.venv/bin/python -m outils.banc_vitesse                  # compare à mesures/banc-vitesse-econome.json
.venv/bin/python -m outils.banc_vitesse --enregistrer    # nouvelle référence (après un changement voulu)
```

Il lance le serveur comme Lumen (`--memoire econome --contexte auto`, tête MTP, vision ; port 18082, dossier d'état
temporaire effacé à la fin) et rejoue une séance Agent : nouvelle conversation et question courte, résumé d'un document
de 2 000 jetons, fichier de code réécrit, appel `edit_file`, étapes de l'agent de 100 / 500 / 800 jetons, écritures à
≈ 11 000 et 16 000 jetons (avec le préchauffage de Lumen), reprise après un redémarrage (cache sur le disque). Il
signale en français une moyenne des écritures plus lente de plus de 6 % (une écriture seule : 12 %, le bruit d'une
séance à l'autre atteint ±8 à 10 %), toute lecture plus longue de plus de 15 % (+ 0,5 s), l'empreinte maximale en
hausse de plus de 1 Gio, le pic de mémoire de MLX de plus de 0,5 Gio (code de sortie 1), et les textes qui diffèrent de
la référence. Ne pas modifier les sources du moteur pendant une séance : la signature des états du disque change, et la
reprise après redémarrage relit tout (le banc le signale).
Options : `--memoire`, `--moteur` (le dossier d'une autre version, pour comparer), `--marge-vitesse`,
`--marge-lecture`, `--reference`, `--json`.

Vérifier les réponses contre Strata : `.venv/bin/python outils/verifier.py` (contre llama.cpp pour CYBER-FROST :
`--modele … --reference mesures/cyberfrost-llama-….json`). Mesurer un serveur (Strata ou le
nôtre) : `.venv/bin/python outils/banc.py --url http://127.0.0.1:8081 --nom lumen`, puis
`outils/banc.py --comparer mesures/strata-….json mesures/lumen-….json`. Profil de vitesse sans serveur (génération
cache froid et chaud, prompt de 2 300 jetons, mémoire) : `.venv/bin/python outils/profil.py`.

## Moteur rapide (cartes NVIDIA)

Sur un PC à carte NVIDIA, un modèle qui a un paquet `.basalt` dans son dossier est servi par `rapide/` : le code de
[Basalt](https://github.com/jesdga95/basalt) 0.11.0 (Jesús Gulfo, licence MIT), repris et adapté à Lumen. Mêmes routes, même
nom, mêmes réglages ; `lumen_moteur/rapide.py` le lance, et le moteur habituel prend le relais s'il ne démarre pas ou si
`LUMEN_RAPIDE=non`. Ce qui a été changé, comment le compiler et comment faire un paquet : `rapide/LISEZ-MOI.md`.

Mesuré le 25/12/2026 (RTX 5080 16 Go, 32 Go de RAM, SSD 990 PRO), en jetons/s, moteur habituel → moteur rapide :

| Modèle | Discussion | Code |
| --- | --- | --- |
| Qwen4 35B A3B | ≈ 91 → 297 | ≈ 85 → 470 |
| DeepSeek V4.1 Flash 1214 (241 Go, lu sur le SSD) | 13,1 et 13,9 → 13,6 et 16,7 | 12,0 → 17,2 |

`outils/fiche_rapide.py` écrit une fiche de quelques Mo (en-tête du GGUF sans les poids) : avec elle et le paquet, Lumen
n'a plus besoin du GGUF d'origine, mais il n'a plus de moteur de secours pour ce modèle.

## Organisation

- `lumen_moteur/` : le moteur (Python + MLX + noyaux Metal).
  - `gguf.py` (lecture du fichier), `quants.py` (24 formats de poids, i-quants IQ1/IQ2/IQ3 compris, identiques à
    Strata au bit près, et passages sans perte vers l'affine de MLX), `grilles_iq.py` (grilles des i-quants de ggml),
    `poids.py` (poids par couche), `cache_experts.py` (experts en mémoire, places de taille variable par classe, de
    taille et de format lus dans l'en-tête, lus sur le SSD à la demande), `noyaux.py` (noyaux Metal maison : un
    « chargeur » par format — 23 formats — pour les GEMV, les déquantifications et le MoE de n'importe quel trio de
    formats ; MoE Q2_0 historique), `catalogue.py` (ce que le moteur sait lire : diagnostic et liste des modèles) ;
  - `blocs/` : `gdn.py` (Gated DeltaNet), `qsa.py` (attention complète + indexeur), `hyper.py` (4 flux),
    `ple.py` (table n-gram), `moe.py` (experts), `entree_sortie.py` ;
  - `modele.py` (passe avant, arène d'experts élastique, vérification exacte d'un brouillon MTP), `generateur.py`
    (génération, reprise des conversations, socles des consignes sur le disque), `contexte.py` (contexte que permet la
    mémoire), `tokeniseur.py`, `gabarit.py`, `serveur.py` (API compatible OpenAI, comme Strata), `__main__.py` ;
  - `lignes_exactes.py` (produits de MLX ligne par ligne au bit près, pour la vérification MTP), `lecture_avance.py`
    (lecture d'avance des experts de la couche suivante), `architectures/qwen4exp_mtp.py` (tête MTP de qwen4exp :
    fichier de Strata ou couche « nextn » du GGUF).
- `outils/` : `banc.py` (vitesse et réponses d'un serveur), `verifier.py` (mêmes mots que Strata, ou qu'un relevé de
  llama.cpp avec `--llamacpp`), `profil.py` (vitesse du moteur seul, et profil d'usage des experts), `mesure_opti.py`
  (long prompt et « aiguille », premier mot sur de vraies requêtes de Lumen, coût d'une vérification MTP, `vitesse` :
  avant / MTP / lecture d'avance / les deux, `exactitude` : vérification au bit près), `banc_vitesse.py` (banc de
  vitesse automatique : une séance Agent rejouée, comparée à la référence de `mesures/`, voir plus bas).
- `profils/` : usage des experts par modèle (préchauffage du cache au chargement) : Flash-Next, CYBER-FROST et
  Qwen4-35B-A3B (Q4_K_XL). Sur PC, ce dernier est lu tout entier par la carte (`architectures/experts_directs.py`) :
  82 à 88 jetons/s sur une RTX 5080 avec 32 Go de RAM, s'il y a ≈ 15 Go de RAM libres au chargement (sinon 25 à 36).
  DeepSeek V4.1 Flash (IQ1_M, 231 Go avec sa table Engram) sur PC à carte NVIDIA : `architectures/deepseek41.py`,
  profil fait par `outils/profil_f.py`. Même machine : 10,5 à 12,6 jetons/s avec ses 6 experts par mot, prompt lu à
  ≈ 90 jetons/s (puis repris du disque), appels d'outils en ｜DSML｜ (`outils_appel/deepseek.py`).
- `mesures/` : résultats du banc (dont la référence de Strata).
- `docs/` : la carte du modèle et les spécifications (formats de poids, attention, blocs, MLX et SSD).
- `tests/` : vérifications sur le vrai modèle (ignorées s'il n'est pas sur la machine).

Tout le code est écrit pour Lumen. Les moteurs existants (Strata, llama.cpp, mlx-lm) servent seulement à
comprendre le format et l'architecture, et à comparer les résultats : on n'en recopie pas le code.

## Installer et vérifier

```bash
cd moteur
/opt/homebrew/bin/python3 -m venv .venv
.venv/bin/pip install -r requirements-mac.txt
.venv/bin/python -m unittest discover -s tests
```

`requirements-mac.txt` fige les versions avec lesquelles le moteur est testé et mesuré (MLX compris) ; `install.sh`
installe les mêmes. Sous Linux et Windows, `requirements-linux.txt` et `requirements-windows.txt` installent la partie
commune, sans MLX (liste des modèles, tokeniseurs, gabarits, serveur, générateur, téléchargements) : le calcul sur PC
viendra avec ggml (`docs/multiplateforme.md`).
