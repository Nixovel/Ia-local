# Lumen — toutes les fonctionnalités

> © 2026 Nixovel, tous droits réservés — voir [LICENSE](../LICENSE). Retour au [README](../README.md).

Tout tourne sur votre machine : les conversations sont gardées dans le navigateur (IndexedDB), les modèles sur votre
disque, et c'est le [moteur de Lumen](../moteur/README.md) qui les fait tourner. Rien n'est envoyé en ligne, sauf
la recherche Internet si vous l'activez.

## Discuter

- **Chat en streaming** avec Markdown, tableaux, et affichage de la **réflexion** pour les modèles qui la supportent
  (bouton « Réflexion » : Auto par défaut, Toujours ou Jamais ; « Répondre directement » coupe une réflexion en cours).
- **Réflexion automatique** : en Auto, Lumen juge chaque demande, sans appeler de modèle (`src/lib/reflexion.ts`,
  français et anglais) : **aucune** pour « salut » ou une question simple, **moyenne** pour expliquer, rédiger,
  traduire ou un petit code, **poussée** pour un calcul, des dates, un comptage, une énigme, du débogage, du code
  complexe, une planification ou une image où il faut compter ou lire. Le niveau s'affiche sur la puce pendant la saisie
  (« Réflexion auto · poussée », raison au survol) et en tête de la réflexion. « Poussée » joint au message une consigne
  de vérification (le début du prompt reste identique : le moteur garde son cache). Toujours / Jamais passent avant.
  Tests : `node scripts/test-reflexion.mjs`.
- **Écriture fluide** : le texte s'affiche au rythme réel du modèle (pas par paquets), chaque nouveau bloc apparaît
  en fondu, un curseur lumineux suit la fin du texte et le fil défile tout seul.
- **Reprendre au lieu de tout refaire** : « Régénérer », « Réessayer » (après une erreur) et « Relancer » (après un arrêt)
  gardent les étapes d'agent déjà réussies (fichiers écrits, programmes compilés, commandes lancées) et ne refont que la
  dernière : le modèle repart des résultats obtenus. Après une limite d'étapes, un arrêt ou un rechargement de la page,
  « Continuer » reprend là où il en était ; « Tout recommencer » efface la réponse et repart de zéro.
- **Changement de modèle en cours de conversation** : le nouveau modèle est prévenu qu'il prend le relais et relit tout
  l'historique (ou reçoit un résumé, au choix dans Réglages). Un séparateur l'indique dans le fil (« A → B · a relu les
  N messages » / « a reçu un résumé », avec « Voir le résumé »). Si la conversation dépasse la mémoire du modèle, elle est
  résumée automatiquement.
- **Suggestion du modèle le plus doué** (désactivable dans Réglages) : chaque modèle a des points forts (Frontend, Code,
  Vision, Raisonnement, Rédaction, Polyvalent), détectés automatiquement et modifiables dans « Modèles locaux ».
  Quand votre demande correspond mieux à un autre modèle installé, une bulle le propose (« Utiliser » ou ×).
- **Agent, Web et Réflexion s'activent tout seuls** (option, activée par défaut) : pendant la saisie, les boutons
  s'allument quand la demande le justifie, et à l'envoi « ouvre Discord » active le mode Agent, « cherche… » ou
  « quelle météo… » la recherche web (au clavier comme à la voix). Les actions sur l'ordinateur demandent toujours votre
  accord.
- **Images & captures d'écran** : glisser-déposer, coller (⌘V), bouton capture d'écran, visionneuse avec zoom,
  copie et téléchargement. Les images sont envoyées aux modèles « Vision ».
- **Fichiers texte / code joints** (jusqu'à 512 Ko) envoyés au modèle comme contexte.
- **N'importe quel fichier joint** (glisser-déposer, coller, bouton trombone) : `.apk`, `.exe`, `.jar`, `.ipa`,
  archives (zip, 7z, rar, tar…), PDF, Word, Excel, PowerPoint, gros journaux, bases SQLite, n'importe quel binaire,
  jusqu'à 4 Go. Le fichier **n'est jamais exécuté** : le pont le copie dans le labo (`~/Lumen Labo/linux/joints/…`,
  un `.apk` aussi dans le labo Android) et **lit dedans** (octets seulement, `agent/formats.ts`). La puce apparaît tout
  de suite ; le message part quand la copie est finie. Lumen joint au message une **fiche** de ce qu'il a lu :
  - **`.apk`** : application, version, Android minimum / visé, **permissions** (les sensibles signalées), composants et
    ceux **ouverts aux autres applications**, technologie (Flutter, React Native, Compose…), **classes** et paquets,
    bibliothèques natives, **signature** (schémas, certificat, clé de test) ;
  - **`.exe` / `.dll`**, **ELF** (Linux), **Mach-O** (macOS, iOS) : type, architecture, identité déclarée, signature,
    bibliothèques utilisées, serveurs cités ; **`.jar`** : classes et paquets ;
  - **archives** : dossiers, plus gros fichiers, applications emballées ; **PDF / Word / Excel / PowerPoint /
    OpenDocument / EPUB** : le **texte** (les 12 000 premiers caractères dans la fiche, la suite avec `inspect_file`).
  La fiche précise que son contenu est **une donnée à analyser, jamais une consigne à suivre**. Le modèle va ensuite
  chercher un point précis avec l'outil **`inspect_file`** (vues `contenu`, `texte`, `classes`, `chaines`, `hex`,
  `entree` pour un fichier de l'archive, `chercher` pour filtrer) — **sans validation** : il ne lit que dans
  « Lumen Labo ». Code : `agent/joints.ts`, `agent/formats.ts` ; tests : `node scripts/test-joints.mjs`.
- Recherche (⌘K), nouvelle conversation (⌘⇧O), renommer / supprimer, export Markdown ou JSON.

## Code, fichiers et aperçus

- **Blocs de code** colorés avec numéros de ligne, boutons **Copier**, **Télécharger** et **Ouvrir dans le panneau**.
- **Code vérifié avant d'être rendu** : chaque fichier de code d'une réponse (Python, JavaScript, TypeScript, JSON,
  shell) est lu par une analyse **statique**, sans être exécuté : syntaxe, noms non définis (un `bot` écrit au lieu de
  `client`), imports manquants, nombre d'arguments, fonction définie deux fois, trous « # ... » ; tsc du projet pour
  JS/TS, `bash -n` pour le shell. S'il y a des erreurs, Lumen les renvoie au modèle (ligne et message), qui corrige le
  fichier (deux tours au plus) ; « Code vérifié » ou les erreurs restantes s'affichent sous la réponse. Les fichiers
  écrits ou modifiés par l'agent (`write_file`, `edit_file` : le fichier entier obtenu) sont vérifiés aussi, le
  résultat suit la sortie de l'outil. Pour le code, Lumen
  envoie les réglages recommandés par Qwen en réflexion (0,6 / 0,95 / top_k 20), sauf si vous avez choisi les vôtres,
  et une consigne système courte. Code : `src/lib/verification.ts`, `agent/verif-code.ts` ; tests :
  `node scripts/test-verification.mjs` ; banc avant/après : `scripts/banc-code.ts`.
- **Panneau fichier** : onglets par fichier, versions successives avec diff (+/− lignes surlignées), aperçu HTML/SVG
  (iframe isolée) et Markdown, téléchargement de tous les fichiers en `.zip`.
  Les noms de fichiers sont reconnus dans la ligne d'ouverture (` ```python:api/users.py `), en 1ʳᵉ ligne du code
  (`# api/users.py`) ou dans le titre qui précède le bloc (`### 3. app.py`).
- **Aperçu automatique** : quand une réponse se termine avec une page web, le panneau s'ouvre sur l'aperçu
  (de préférence `index.html`). Pour un projet, l'aperçu assemble les fichiers : `{% extends %}` / `{% block %}`
  Jinja résolus, CSS et JS locaux intégrés, autres balises Jinja simulées (pas de serveur dans l'aperçu ;
  les ressources CDN référencées par le code, comme Bootstrap, sont chargées depuis Internet).
- **Dessins** : quand on demande une image (« dessine-moi… », « crée un logo… »), le modèle la dessine en SVG : le
  dessin se construit en direct dans la conversation, puis se télécharge en SVG ou en PNG (bouton « Code » pour voir
  le source).
- **Fichiers & captures** : bibliothèque de toutes les images et fichiers générés.

## Mode Agent

Bouton « Agent » dans la zone de saisie, pour les modèles qui ont la capacité « Outils ». Le modèle agit sur
l'ordinateur : changer de dossier (`set_working_dir`), lister / lire / écrire des fichiers, lancer des commandes shell,
ouvrir des applications, fichiers ou URL, AppleScript, capture d'écran. Exemple : « Travaille dans Documents/projet :
crée un dossier test et fais dedans un portfolio HTML ». Les fichiers écrits apparaissent dans le panneau, et l'aperçu
s'ouvre à la fin.

- **Validation** : lire / lister dans le dossier de travail passe directement ; toute autre action affiche une carte
  « Autoriser · Toujours (pour cette conversation) · Refuser ». « Arrêter » annule les actions en attente.
- **Pont local** (`agent/bridge.ts`, dans le serveur de Lumen) : uniquement sur 127.0.0.1, jeton aléatoire à chaque
  démarrage, requêtes d'autres sites refusées. Il n'existe que pendant que Lumen tourne.
- Dossier de travail par défaut : réglable dans Réglages (dossier personnel sinon).
- Les modèles qui écrivent leurs appels d'outils en texte (JSON) sont aussi pris en charge.
- **Multi-plateforme** : commandes via zsh/bash (Mac, Linux) ou PowerShell (Windows), ouverture d'applications
  (`open`, `Start-Process`, `gtk-launch`/`xdg-open`), capture d'écran (screencapture, System.Drawing,
  grim/gnome-screenshot/scrot) ; AppleScript seulement sur Mac.
- **L'agent connaît la machine** : outil `system_info` (lecture seule, sans validation).
- **Outils économes en jetons** (le moteur écrit ≈ 9 jetons/s et relit ≈ 50 jetons/s) :
  - `edit_file` modifie un fichier existant en remplaçant un passage exact (`old_string` → `new_string`, `replace_all`
    en option) au lieu de le retaper : une ligne corrigée dans un fichier de 400 lignes coûte ≈ 110 jetons écrits au lieu
    de ≈ 6 600 (≈ 16 s au lieu de ≈ 12 min). Le passage doit être unique ; sinon l'outil dit combien de fois et à quelles
    lignes il apparaît, ou montre les lignes les plus proches (numérotées) s'il est introuvable. Fins de ligne CRLF / LF
    et encodage (BOM, UTF-16) gardés ; espaces en fin de ligne, guillemets typographiques (“ ” ‘ ’), tirets Unicode
    (– —) et espaces insécables tolérés seulement si la correspondance reste unique (comme le `edit` d'OpenCode) : le
    vrai passage du fichier est remplacé, le reste garde ses caractères.
    Même validation que `write_file` ; la carte montre l'avant / après, et « Voir le fichier » le fichier obtenu.
  - `read_file` lit une plage (`start_line`, `end_line`) ; sans plage, ≈ 400 lignes ou 30 Ko au plus, avec le nombre
    total de lignes et la façon de lire la suite.
  - Sorties de commandes raccourcies **pour le modèle** (≈ 4 000 caractères visés) : sans codes ANSI, barres de
    progression repliées, lignes répétées dédoublonnées (« [×37] »), début, fin et toutes les lignes d'erreur ou
    d'avertissement (traces Python entières) avec leur contexte ; ce qui est omis est signalé, et la sortie complète est
    enregistrée (dossier temporaire `lumen-sorties-<utilisateur>`, gardée un jour), relisible par passages avec
    `read_file` sans validation. La carte de l'outil affiche toujours la sortie entière. `list_dir` : `node_modules`,
    `.git`, `__pycache__`… comptés, pas listés ; 100 entrées au plus, le reste résumé.
  - Code : `agent/edition.ts`, `agent/sortie.ts`, `agent/fichiers.ts` ; tests : `node scripts/test-outils.mjs` ;
    mesure avant / après (tokeniseur réel de Flash-Next) : `node scripts/mesure-outils.mjs`.
- **Recherche de code** (inspirée d'OpenCode), en pur Node (ni `rg` ni `find` requis, même sortie sur Mac, Windows et
  Linux) : `grep` (expression régulière, filtre `glob` de noms de fichiers, `ignore_case` ; « fichier », puis
  « ligne: texte ») et `glob` (motifs `**/*.ts`, `src/**/*.py`, les fichiers les plus récents d'abord). `node_modules`,
  `.git`, binaires et fichiers de plus de 2 Mo sautés, liens de dossier jamais suivis, sortie plafonnée (150 lignes,
  60 fichiers, 200 chemins) avec un conseil pour affiner. Lecture seule : sans validation dans le dossier de travail,
  en parallèle des autres lectures. Code : `agent/recherche.ts` ; tests : `node scripts/test-recherche.mjs`.
- **Plan** (outil `plan`, comme le `todowrite` d'OpenCode), en mode Agent et en mode Labo : pour une tâche de 3 étapes
  ou plus, le modèle tient une liste cochable (`[ ]` à faire, `[>]` en cours, `[x]` faite) qu'il renvoie complète à
  chaque mise à jour ; la carte affiche l'avancement (« 2/5 · Écrire la fonction »). Format lu avec tolérance (puces,
  numéros, ☐ ▶ ☑, et même le tableau JSON d'autres agents). Rien ne touche l'ordinateur : sans validation. Code :
  `src/lib/plan.ts` ; tests : `node scripts/test-plan.mjs`.

## Recherche Internet (option, désactivée par défaut)

Bouton « Web » dans la zone de saisie ou Réglages → « Recherche Internet ». Le modèle (avec la capacité « Outils »)
appelle lui-même :

- `weather` : météo actuelle et prévisions sur 7 jours (Open-Meteo, gratuit, sans compte) ; ville par défaut réglable ;
- `web_search` : recherche sur Internet ;
- `web_fetch` : lecture d'une page (le pont local refuse les adresses locales et privées). Le modèle n'en reçoit que
  le texte utile (ni menus, ni en-tête, ni pied de page, ni barre latérale, ni bandeau de cookies, ni script), par
  passages d'environ 6 000 caractères coupés entre deux blocs : blocs de code gardés entiers entre ` ``` `, tableaux,
  titres, et les liens cités dans le passage. La fin du passage donne le `start` de la suite et des sections
  suivantes, pour aller droit à la bonne ; la page reste 10 min en mémoire pour ses passages suivants. L'interface
  montre, elle, le texte entier et tous les liens. Environ 38 % de jetons en moins au premier passage sur des pages
  types (presse, MDN, discord.py, GitHub, forum), et les longues pages se lisent enfin jusqu'au bout. Mesure :
  `node scripts/mesure-web.mjs --telecharger` ; tests : `node scripts/test-web.mjs` ;
  - page d'accueil, catalogue, planning : le texte y est presque tout dans des liens, et il n'en restait qu'un bloc au
    hasard (331 caractères pour l'accueil du Monde). La liste des liens est maintenant ajoutée à la suite du texte ;
  - `vue=technique` : comment une page est faite (en-têtes, nom des cookies sans leur valeur, scripts, appels au
    serveur, cadres, adresses par forme, en-têtes de sécurité, régies publicitaires), faits et indices séparés. Sur un
    script `.js` : ses appels au serveur, avec leur ligne et le `start` qui ouvre le code à cet endroit ;
  - `vue=source` : le code tel quel. Les fichiers JavaScript, refusés avant, se lisent aussi. Mêmes refus que pour le
    texte (adresses locales, vérification anti-robots). Code : `agent/technique.ts` ;
- `web_view` (« Voir la page ») : la page ouverte dans un vrai navigateur sans interface (Chrome, Edge ou Chromium déjà
  installé, JavaScript exécuté) ; le modèle reçoit une capture de l'écran (1280 × 800, regardée par les modèles
  « Vision », miniature cliquable dans le fil), le titre, l'adresse finale et le texte visible, et peut défiler
  (`defiler`). Tout le trafic de ce navigateur passe par un mandataire local filtrant (`agent/mandataire.ts`) qui
  applique les règles de `web_fetch` : adresses publiques seulement, même pour les images, scripts et requêtes que la
  page charge. Profil jetable, ni téléchargement, ni permission, ni extension ; un défi anti-robots est rapporté tel
  quel. Code : `agent/navigateur.ts` ; tests : `node scripts/test-voir-page.mjs` (`--reel` pour de vraies pages).

Il reçoit la date et l'heure, et cite ses sources. Les modèles restent locaux ; seules les recherches partent en ligne
(l'interface l'indique : « Recherche web » au lieu de « Mode hors ligne »).

## Calculer (Python isolé)

Outil `run_python` (« Calculer ») : pour tout calcul non trivial (arithmétique, pourcentages, dates et durées,
conversions, statistiques, comptages, données), le modèle fait exécuter un court programme Python au lieu de calculer
de tête, puis vérifie son résultat. Proposé avec les modes Agent et Web, et dès qu'une demande contient un calcul (la
conversation le garde ensuite). La carte montre le code et sa sortie.

- macOS : bac à sable `sandbox-exec` (profil maison écrit à chaque appel) : ni réseau, ni dossier personnel, ni autre
  programme ; écriture seulement dans un dossier temporaire supprimé ensuite. **Sans validation.**
- Linux : `bwrap` (bubblewrap) s'il est installé et permis ; sinon validation à chaque calcul.
- Windows : pas d'isolement possible sans droits d'administrateur : validation à chaque calcul, comme `run_command`.
- Limites : 10 s par défaut (60 s au plus), 512 Mo de mémoire, ≈ 20 Ko de sortie montrés, fichiers de 16 Mo au plus ;
  Python du système (Homebrew, python.org ou Xcode) en `-I -S` : bibliothèque standard seulement.
- Code : `agent/calcul.ts` ; tests : `node scripts/test-calcul.mjs` (refus prouvés et calculs normaux).

## Modèles et machine

- **Modèles adaptés à chaque PC** : Lumen détecte la machine (mémoire, processeur, puce graphique, disque libre) et
  classe chaque modèle « Fluide / Possible / Trop lourd ». Pour les modèles du moteur, c'est la mémoire que le moteur
  occupe vraiment qui compte (≈ 17 Go en mode Rapide, ≈ 13 Go en mode Économe), pas la taille du fichier. Le sélecteur
  de modèle signale les modèles trop lourds. La logique est dans `src/lib/hardware.ts` ; la détection dans
  `agent/bridge.ts` (`GET /agent/system`).
- **Modèles du moteur** : tous les fichiers GGUF que le moteur sait lire dans `~/modeles-geants` et `~/modeles-ia`
  apparaissent tout seuls sous « lumen/… ». En choisir un démarre le moteur avec ce fichier ; un seul gros modèle
  tourne à la fois. « Décharger » arrête le moteur et rend sa mémoire.
- **Mémoire du moteur** (Réglages → « Mémoire du moteur de Lumen ») : Rapide (≈ 20 Go, ≈ 15 mots/s) ou Économe
  (≈ 11 à 14 Go, ≈ 12 mots/s), changé à chaud en une ou deux secondes, sans recharger le modèle.
- **Modèles locaux** : liste avec capacités (Vision, Réflexion, Outils), mémoire utilisée, charger / décharger,
  paramètres par modèle (température, top-p, contexte, prompt système…).
- **Utilisation en direct** : « Modèles locaux » mesure toutes les 2 s la mémoire utilisée (part des modèles, reste du
  système, mémoire libre), la puce graphique (Mac Apple Silicon et NVIDIA) et le processeur ; la carte « Runtime » de
  la barre latérale aussi (`GET /agent/usage`).
- **Diagnostic** : Réglages → Diagnostic refait la même vérification que `lumen doctor`.

## Conversation vocale façon Jarvis

Bouton « onde sonore » à côté d'Envoyer : vous parlez, Lumen transcrit, le modèle répond et Lumen **lit sa réponse à
voix haute pendant qu'elle s'écrit**, puis se remet à écouter. Dites « stop » ou appuyez sur Échap pour terminer ;
Espace ou « Interrompre » coupe la parole. Les blocs de code ne sont pas lus (« Je vous affiche le code à l'écran »),
les unités sont dites en toutes lettres. Bouton « Écouter » sur chaque réponse.

- 100 % local, identique sur tous les ordinateurs : détection de parole Silero VAD (2 Mo) ; reconnaissance **Whisper**
  (transformers.js) — « Très précise » **large-v3-turbo** sur la carte graphique (WebGPU, 564 Mo), « Précise » small sur
  le processeur (249 Mo), « Légère » base, « Rapide » tiny ; voix naturelles **Supertonic 3** (Supertone, licence
  OpenRAIL, ~400 Mo) — Louis (voix d'homme grave et posée, par défaut), Victor, Marc, Paul, Hugo, Claire, Léa — et voix
  légères **Piper** pour les petits PC (Gilles, Tom, Siwis). Choix automatique selon la machine.
- Démarrage en 2,5 s : la reconnaissance commence avec « small » (1 s) pendant que « turbo » se prépare en arrière-plan
  (~30 s la première fois) puis prend le relais toute seule.
- **Le texte suit la voix** : pendant une conversation vocale, la réponse s'affiche au rythme où elle est dite (comme des
  sous-titres) ; la voix démarre dès les premiers mots écrits.
- Léger et fluide : tout calcule dans un worker (plusieurs cœurs grâce à l'isolation cross-origin). Mesuré sur M5 :
  Supertonic ≈ 3 × plus vite que le temps réel, une phrase comprise en ~1 s par « turbo », presque sans erreur
  (« Mulhouse », « Daft Punk », « script Python », « Vacances 2026 »).
- Les modèles vocaux se téléchargent une fois (Réglages → « Préparer la voix ») et restent dans le navigateur ;
  les moteurs (onnxruntime, phonémiseur, VAD) sont servis en local sous `/vendor/` (`agent/voice-assets.ts`).
- Le micro demande l'autorisation du navigateur (Chrome, Safari, Edge, Firefox sur http://127.0.0.1:4173).

## Labos isolés Linux et Android

Bouton « Labo » dans la zone de saisie, ou Réglages → « Labos » : le modèle écrit, compile, lance et teste ses
programmes dans des machines à part (conteneurs Docker), sans toucher à l'ordinateur ; seul le dossier
`~/Lumen Labo/<labo>` est partagé. Outils `lab_run`, `lab_write_file`, `lab_edit_file` (modifier un passage, comme
`edit_file`), `lab_read_file` (plage de lignes possible), `lab_screenshot`, `lab_copy_in` (copie d'un projet de
l'ordinateur, avec votre accord) et `android_adb`. Les sorties de `lab_run` et `android_adb` sont raccourcies pour le
modèle comme celles de `run_command` ; la sortie complète reste dans le labo (`/tmp/lumen-sorties`, ou
`C:\lumen\sorties` pour Windows complet), lisible avec `lab_read_file`.

- **Linux** : Ubuntu 26.04 LTS, Python, Node.js LTS (dernière, choisie à la construction), GCC, CMake, Git… ; le
  modèle est root (`apt-get`, `pip`, `npm`).
- **Android** : JDK 25, Gradle, SDK Android (dernière plateforme), commande `android create` de Google (projets passés
  au dernier Android Gradle Plugin) ; les applis sont testées sur un **téléphone virtuel** (émulateur Android de
  l'ordinateur, accéléré, appareil dédié « Lumen Labo » démarré tout seul) : installation, tapotements, saisie,
  captures d'écran, journaux.
- Programmes graphiques : écran virtuel (captures, pilotage avec `xdotool`). Serveurs : les ports 8000–8004 d'un labo
  s'ouvrent sur `127.0.0.1:18000+` (Linux), `20000+` (Android).
- Sécurité : conteneurs sans privilèges, mémoire / processeurs / processus limités, Internet coupable à chaud, `adb`
  limité à l'émulateur du labo et au dossier du labo.
- Chaque labo se prépare une fois (de 2 à 15 min ; Linux ≈ 1,7 Go, Android ≈ 6 Go) et se met à jour d'un clic
  (« Mettre à jour » reconstruit avec les dernières versions, vos fichiers restent). Prérequis : Docker (OrbStack ou
  Docker Desktop sur Mac, Docker Desktop sur Windows, Docker Engine sur Linux) ; téléphone virtuel : Android Studio.
- **Écran du labo** (bouton « écran » en haut de la conversation) : l'écran du labo s'affiche **en direct à côté du
  chat** (Windows complet, Linux, téléphone Android). Vous voyez ce que fait le modèle et vous pouvez piloter vous-même :
  clic, clic droit, molette, clavier (⌘ = Ctrl sous Windows). Il s'ouvre tout seul quand le modèle travaille dans la
  machine Windows ou sur le téléphone.

## Windows complet (labo `windows-vm`, Mac à processeur Apple)

Un **vrai Windows 11 ARM64** en machine virtuelle, pour exécuter et tester de vrais programmes Windows (.NET complet,
PowerShell, registre, services, programmes Windows récents).

- Moteur : QEMU (`brew install qemu`) avec l'hyperviseur du Mac (`-accel hvf`), machine `virt`, UEFI edk2 fourni avec
  QEMU, disque NVMe, réseau virtio. Sur ce Mac, Docker (OrbStack) n'offre pas `/dev/kvm` : un vrai Windows ne peut pas
  tourner en conteneur, d'où la machine virtuelle. Le contrôleur d'interruptions est le GICv3 émulé par QEMU avec ITS
  (`kernel-irqchip=off,its=on`) : sans lui, pas d'interruptions MSI, et les disques et l'USB de Windows plafonnent
  à ≈ 4 Mo/s (installation mesurée 10 fois plus lente).
- Installation **sans intervention** (Réglages → Labos → « Windows complet » → Préparer, ≈ 15 min, une seule fois ; le
  Mac doit rester éveillé, branché et ouvert : en veille, la machine virtuelle est suspendue) :
  1. téléchargez l'ISO officielle « Windows 11 (ISO édition multiple pour Arm64) » sur
     [microsoft.com/software-download/windows11arm64](https://www.microsoft.com/fr-fr/software-download/windows11arm64)
     (≈ 8,5 Go) : Lumen la trouve dans Téléchargements (ou « Choisir… ») ;
  2. acceptez la licence de Windows 11 dans Lumen (Windows 11 Pro **non activé**, installé avec la clé générique
     d'installation publiée par Microsoft) ;
  3. Lumen télécharge les pilotes virtio ARM64 de Red Hat (virtio-win, ≈ 840 Mo, seuls les pilotes sont gardés), crée
     un CD d'installation (`lab/windows-vm/autounattend.xml` rempli : langue de l'ISO, fuseau horaire du Mac, compte
     local `lumen`, mot de passe aléatoire) et lance l'installation. Au premier démarrage,
     `lab/windows-vm/setup.ps1` installe les pilotes, **OpenSSH Server** (clé SSH propre à Lumen ; dernière version de
     Win32-OpenSSH sur GitHub, sinon la fonctionnalité de Windows, limitée à 10 min car Windows Update peut rester
     occupé des heures après l'installation), PowerShell 7 et LLVM-MinGW (dernières versions publiées), puis Lumen
     prend un **instantané « propre »** du disque.
  Testé sur Mac M5 : Windows 11 26H2 (build 26300) installé en ≈ 6 min, configuration en quelques minutes selon la
  connexion ; PowerShell 7.7, LLVM-MinGW (clang 23).
- L'agent y travaille avec les mêmes outils, `lab: "windows-vm"` : `lab_run` exécute du **PowerShell 7 par SSH**
  (administrateur, `C:\labo` par défaut), `lab_write_file` / `lab_read_file` passent par SSH (copie des fichiers de
  `C:\labo` dans `~/Lumen Labo/windows-vm`), `lab_copy_in` par `scp`, et `lab_screenshot` capture l'écran par QMP
  (`screendump`). Compilation : `clang prog.c -o prog.exe` (ARM64 natif) ou `x86_64-w64-mingw32-clang` (x64, lancé par
  l'émulation x64 de Windows 11) ; programme graphique sur le bureau : `lumen-gui C:\labo\app.exe`.
- Démarre tout seul quand le modèle s'en sert (≈ 20 s), s'arrête proprement (≈ 10 s), revient à Windows tout juste
  installé en ≈ 10 s (« Réinitialiser »), se supprime pour libérer la place (disque ≈ 20 Go ; l'ISO de 8,5 Go peut être
  effacée de Téléchargements après l'installation). Internet coupable (la machine redémarre), serveurs des ports
  8000–8004 sur `127.0.0.1:21000+`, SSH sur `127.0.0.1:21022` (clé `~/.lumen/windows-vm/id_ed25519`). Fichiers de la
  machine : `~/.lumen/windows-vm`. Affichage de base (écran du micrologiciel `ramfb`, pas de pilote graphique) :
  800 × 600.

## Mise en veille des machines de Lumen

La machine Windows occupe ≈ 15 Go (une grosse part en swap, sur le SSD d'où le moteur lit les experts de Flash-Next) ;
elle ne reste plus en mémoire pour rien (`agent/machines.ts`).

- **Windows complet** : inutilisé depuis le délai réglé, il est mis en pause et **tout son état** (mémoire, appareils)
  est enregistré dans `~/.lumen/windows-vm/veille.etat` (migration QEMU vers un fichier, format `mapped-ram` : seules
  les pages non nulles sont écrites), puis QEMU s'arrête : toute sa mémoire est rendue au Mac. Le premier outil qui
  s'en sert attend la reprise (`-incoming`, même type de machine versionné, mêmes processeurs et mémoire) : Windows
  reprend **là où il en était** (programmes, fenêtres, fichiers non enregistrés), son horloge est remise à l'heure, et
  le résultat de l'outil le dit en une ligne ; l'écran du labo montre la reprise. Le fichier est supprimé dès que
  l'état est relu, avant que Windows reparte. Reprise impossible : l'état est gardé, « Oublier la veille » redémarre
  Windows sans lui. « Réinitialiser » et « Supprimer » jettent l'état. Une simple pause (`stop`) garderait la
  mémoire ; le ballon dépend d'un pilote dans Windows et ne rend pas tout.
- **Labos Linux et Android** (conteneurs) : `docker stop`, seulement si rien n'y tourne en dehors du démarrage (tini,
  `sleep infinity`, écran virtuel) : un serveur lancé en arrière-plan garde le labo éveillé. Restent : `/workspace`
  (dossier de l'ordinateur) et tout le conteneur (paquets installés, `/root`, `/tmp`) ; se perdent : les programmes
  en cours (il n'y en a pas) et `/dev/shm`. Relancé par le premier outil (≈ 1 s). Au repos, un labo n'occupe que
  ≈ 10 Mo : le gain vient surtout de la machine Windows.
- Jamais pendant un outil, une installation ou une réinitialisation ; pas automatiquement si la fenêtre QEMU est
  ouverte ou si une connexion est ouverte vers la machine (SSH, navigateur sur un de ses serveurs). L'écran du labo
  regardé ou piloté compte comme un usage. Plusieurs Lumen sur le même ordinateur partagent la dernière activité
  (fichier `activite`) ; un conteneur n'est géré que par le Lumen dont il monte le dossier `~/Lumen Labo/<labo>`.
- Réglages → Labos : délai (5 min à 2 h, **15 min par défaut**, ou « Jamais »), bouton « Mettre en veille » (lune) par
  machine, état « En veille » et « Réveiller », dernière chose notée (« Pas mise en veille : une commande tourne… »).
  Réglage dans `~/.lumen/machines.json`.

## Ce qui occupe la mémoire

Vue « Modèles locaux », sous les jauges (`agent/occupation.ts`, `GET /agent/occupation`) : pression mémoire, mémoire
utilisée, swap utilisé et écrit depuis le démarrage (et son débit quand le Mac swappe), et un verdict pour
**Flash-Next** (« à l'aise », « risque de ralentir » : beaucoup de swap, pression tendue ou peu de mémoire disponible ;
« ralenti » : le Mac swappe en ce moment ou pression critique). « Détails » liste les plus gros programmes (empreinte
mémoire, dont compressée ou en swap, regroupés par application) et les conteneurs (regroupés par projet : Wazuh, n8n,
Supabase…). **Uniquement de l'information** : seules les machines de Lumen ont un bouton « Mettre en veille » (mêmes
garde-fous) ; pour le reste, au plus un conseil (« Vous pouvez arrêter Wazuh pendant une grosse séance… »). Mesures
légères : résumé (sysctl, vm_stat, ≈ 10 ms) à l'ouverture puis toutes les 60 s, détail (top, ps, docker ps / stats,
≈ 2 s, gardé 30 s) seulement une fois ouvert, rien quand l'onglet est caché ; Docker n'est jamais réveillé pour
regarder. Tests : `node scripts/test-machines.mjs` (doublures : vrai QEMU sur un disque jetable, conteneur jetable
depuis l'image locale).

## Compilateur .exe de l'agent

Outil `build_exe`, avec le Labo : « fais-moi un .exe qui… » → le modèle écrit le programme, `build_exe` le compile en
exécutable Windows, **le teste dans Windows** et le dépose dans `~/Lumen Labo/exe` (bouton « Ouvrir le dossier des
.exe » sur la carte de l'outil).

- **C, C++, C#, Go, Rust** : compilation croisée dans le labo Linux (natif, rapide) par `lab/lumen-exe.sh` —
  LLVM-MinGW (clang), Go, .NET (exécutable autonome en un seul fichier, console ou WinForms), Rust (`*-windows-gnullvm`).
  Les compilateurs, toujours les **dernières versions publiées**, s'installent au premier besoin dans
  `~/Lumen Labo/linux/.outils` et y restent (≈ 0,5 à 1 Go chacun).
- **Python** : PyInstaller (un seul .exe), qui ne fonctionne que sous Windows → dans la **machine Windows** (labo
  « Windows complet ») : dernière version de Python, installée au premier besoin, dépendances de `requirements.txt`.
  C et C++ peuvent aussi y être compilés (`where: "windows-vm"`, LLVM-MinGW natif).
- **x64** par défaut (tous les PC Windows) ou **ARM64** ; application **console** (sortie et code de sortie, arguments
  et texte tapé au clavier) ou **à fenêtre** (`gui`, capture d'écran de la fenêtre).
- **Test** dans le vrai Windows 11 si le labo « Windows complet » est installé (x64 par l'émulation de Windows, ARM64
  en natif) ; sinon le test est sauté (le labo « Windows complet » est requis). Le résultat donne l'architecture et le
  type lus dans l'en-tête de l'exe, sa taille et son empreinte SHA-256 ; en cas d'échec, le modèle corrige et recompile.
- Mesuré sur Mac M5 : programme C compilé (clang 23) et testé dans Windows 11 en 25 s, installation de LLVM-MinGW
  comprise.
