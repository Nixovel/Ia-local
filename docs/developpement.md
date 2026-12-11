# Lumen — développement et réglages avancés

> © 2026 Nixovel, tous droits réservés — voir [LICENSE](../LICENSE). Retour au [README](../README.md).
> Maquette Figma : https://www.figma.com/design/ZhCQJQa6sali7FNecXlQJa

## Lancer Lumen en développement

```bash
npm install
npm run dev                     # http://127.0.0.1:5173 (rechargement à chaud)
npm run doctor                  # vérification complète (ne démarre rien, n'utilise pas la puce graphique)
npm run typecheck               # vérification des types
npm run build && npm start      # version installée, plus légère : http://127.0.0.1:4173 (même agent, même moteur)
node scripts/test-moteurs.mjs   # démarrage et arrêt automatiques des moteurs, avec de faux moteurs (sans modèle réel)
node scripts/test-reconstruction.mjs   # mise à jour au lancement après un git pull (faux projet, faux npm, faux Vite)
```

## Le moteur

Le moteur vit dans [`moteur/`](../moteur/) ; son fonctionnement, ses mesures et ses outils sont décrits dans
[`moteur/README.md`](../moteur/README.md). Le portage vers Windows et Linux est suivi dans
[`moteur/docs/multiplateforme.md`](../moteur/docs/multiplateforme.md).

Sur Mac à puce Apple, l'installateur prépare `moteur/.venv` tout seul. À la main :

```bash
cd moteur
python3.13 -m venv .venv          # Python 3.12 à 3.15, natif arm64
.venv/bin/pip install --only-binary=:all: -r requirements-mac.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m lumen_moteur --lister ~/modeles-geants ~/modeles-ia   # modèles lisibles (JSON, en-têtes seulement)
```

[`moteur/requirements-mac.txt`](../moteur/requirements-mac.txt) fige les versions avec lesquelles le moteur est testé
(MLX 0.32.5, NumPy 2.5.5, regex, Jinja2). `lumen doctor` vérifie qu'elles sont bien installées.

Réglages lus par Lumen pour démarrer le moteur (détails en tête de `agent/moteurs.ts`) :

| Variable | Par défaut | Rôle |
|---|---|---|
| `LUMEN_MODELES_DIRS` | `~/modeles-geants:~/modeles-ia` | dossiers des modèles (« : » entre deux, « ; » sous Windows) |
| `LUMEN_MOTEUR_URL` | `http://127.0.0.1:8081` | adresse du moteur |
| `LUMEN_MEMOIRE` | `rapide` | mode de mémoire du moteur lancé à la main (`rapide`, `econome` ou `auto`) ; dans Lumen : Réglages (`auto` par défaut sous macOS, `rapide` ailleurs) |
| `LUMEN_ETAT_DIR` | `~/.lumen` | réglages gardés (`moteurs.json`) et journaux du moteur (`moteur/lumen.log`) |
| `LUMEN_DEMARRAGE_S` | `180` | attente maximale du démarrage du moteur, en secondes |

## L'installateur en détail

`install.sh` (Mac, Linux) et `install.ps1` (Windows) font, dans l'ordre :

1. **Machine** : système, puce, mémoire, place libre ; le moteur tourne-t-il sur ce système ?
2. **Lumen** : le dossier du dépôt s'il est lancé depuis là, sinon un clone dans `~/.lumen/app` (mise à jour par
   `git pull` s'il existe déjà ; archive du dépôt si git manque).
3. **Node.js** : celui du système s'il est assez récent (20.19+ ou 22.12+), sinon Node.js 24 portable dans
   `~/.lumen/node` (`%LOCALAPPDATA%\Lumen\node`), empreinte SHA-256 vérifiée.
4. **Moteur**, une fonction par plateforme :
   - Mac à puce Apple, macOS 14 ou plus récent (`moteur_mac`) : un Python 3.12 à 3.15 déjà présent (Homebrew,
     python.org, `LUMEN_PYTHON`), sinon Python 3.13 portable (python-build-standalone, version et empreinte figées
     dans le script) dans `~/.lumen/python` ; puis `moteur/.venv` avec les paquets de `requirements-mac.txt`
     (paquets déjà compilés seulement). Rien n'est refait si tout est déjà aux bonnes versions ; un environnement
     abîmé est recréé. Les dossiers `~/modeles-geants` et `~/modeles-ia` sont créés.
   - Linux (`moteur_linux`) et Windows (`Install-MoteurWindows`) : Python 3.13 portable, `moteur/.venv` aux versions
     de `requirements-<système>.txt`, bibliothèques ggml livrées (vérifiées par SHA-256) : calcul sur le processeur.
   - Mac Intel ou macOS trop ancien : message clair, pas de moteur.
5. **Choix du modèle** (Mac à puce Apple, Linux et Windows ; si aucun modèle n'est déjà prêt, ou toujours avec
   `--modele`) : `scripts/conseil-modele.mjs` lit le catalogue partagé avec l'interface (`src/lib/catalogue-moteur.json`)
   et les architectures que le moteur accepte sur ce système (`ARCHITECTURES_F` sur Mac, `ARCHITECTURES_GGML` sur PC,
   dans `moteur/lumen_moteur/catalogue.py`). Il propose le dernier modèle de `echelle` (Qwen3.5 0.8B → Qwen3.8 27B) qui
   reste « Fluide » avec la règle de l'interface (`budget()` de `hardware.ts`) et qui tient sur le disque (taille + 5 Go),
   jamais un géant ; « liste » ou un numéro choisit dans une courte liste (meilleur modèle par usage, non censuré,
   géants sur Mac ≥ 24 Go). Téléchargé **seulement si la personne tape « oui »** (Entrée, « non » ou pas de terminal :
   rien). Un modèle déjà prêt (même nom, ou même empreinte : repris d'Ollama) n'est pas reproposé. Géant choisi de
   24 à 31 Go : mode Économe enregistré dans `~/.lumen/moteurs.json` s'il n'y a pas déjà un choix.
6. **Dépendances et construction** : `npm ci` puis `npm run build` (journal : `~/.lumen/build.log`) ; la construction
   marque `dist/` (`dist/.lumen-build.json`), puis `node scripts/reconstruction.mjs --sans-attente` note les autres
   repères de la mise à jour au lancement (voir plus bas), pour que le premier lancement n'ait rien à refaire.
7. **Téléchargement du modèle** (après un « oui ») : `python -m lumen_moteur.telechargement <source figée> --sha256
   NOM=EMPREINTE… --lisible`, comme la page Modèles : place vérifiée, empreintes du catalogue comparées à Hugging Face
   puis au fichier, reprise après coupure (Mac gardé éveillé par `caffeinate`), rangé dans `~/.lumen/modeles/<modèle>/`
   et préparé (fiche `lumen.json`).
8. **Vérification** : `node scripts/doctor.mjs --quiet`.
9. **Raccourcis** : commande `lumen` (`~/.lumen/bin/lumen`, ajoutée au PATH par une ligne `# lumen-path` dans
   `~/.zshrc` / `~/.bashrc`), application `~/Applications/Lumen.app` (Mac), entrée du menu des applications (Linux),
   `lumen.cmd`, PATH du compte et raccourcis Menu Démarrer / Bureau (Windows).
10. **Lancement** de Lumen dans le navigateur.

Aucune commande `sudo`, aucun droit administrateur : tout va dans le dossier personnel.

### Mise à jour par « git pull »

Lumen installé sert l'interface déjà construite (`dist/`, avec `vite preview`). Après un simple `git pull` dans
`~/.lumen/app` (`%LOCALAPPDATA%\Lumen\app`), rien d'autre à faire : au lancement suivant, avant de servir quoi que ce
soit, [`scripts/reconstruction.mjs`](../scripts/reconstruction.mjs) compare des empreintes et refait ce qui ne
correspond plus.

| Quoi | Comparé à | Si différent |
|---|---|---|
| `package-lock.json` (SHA-256) | `node_modules/.lumen-dependances.json` (sinon le verrou caché de npm, `node_modules/.package-lock.json`) | `npm ci` dans `.lumen-installation/`, puis échange avec `node_modules` |
| sources : `src/`, `public/`, `agent/`, `stubs/`, `index.html`, `vite.config.ts`, `package.json`, `tsconfig.json`, `.env*`, et dépendances installées | `dist/.lumen-build.json`, écrit par chaque `vite build` (commit, date, empreinte) | `vite build` dans `.lumen-dist-nouveau/`, puis échange avec `dist/` |
| `moteur/requirements-<système>.txt` | `moteur/.venv/.lumen-exigences.json` | `controle_installation.py --exigences` ; paquets pas aux versions figées : `pip install --only-binary=:all: -r …` (comme `lumen update`) |
| `moteur/ggml/build-<système>-<arch>/SHA256SUMS` | `node_modules/.lumen-ggml.json` | fichiers revérifiés ; différents : avertissement (pull interrompu par une DLL verrouillée) |

- **Deux portes d'entrée.** Le plugin `agent/reconstruction.ts` de `vite.config.ts`, au démarrage de `vite preview`,
  marche avec tous les lanceurs, y compris ceux installés avant cette vérification (`lumen.ps1`, `Lumen.exe`,
  `Lumen.app`), qui appellent `vite preview` directement. Les lanceurs récents (`lumen`, `lumen.ps1`) lancent d'abord
  `node scripts/reconstruction.mjs`, avant que Vite ne charge `vite.config.ts` : une nouvelle dépendance importée par
  la configuration est ainsi installée à temps. En développement (`npm run dev`), rien n'est vérifié.
- **Pendant le travail**, une page « Lumen se met à jour » répond sur le port de Lumen (Lumen.exe n'attend que 30 s le
  serveur) et se recharge seule quand Lumen est prêt. Le journal détaillé est dans `build.log` (`~/.lumen`,
  `%LOCALAPPDATA%\Lumen`), les messages dans la sortie du serveur (`lumen.log`).
- **En cas d'échec**, `dist/` et `node_modules` restent tels quels : l'ancienne version est servie, avec un avertissement.
  Le même essai n'est refait qu'après 30 minutes (`LUMEN_RECONSTRUCTION=forcer` : tout de suite ; `=0` : jamais).
- **Sans `tsc -b`.** La vérification des types ne change rien à `dist/` (tsconfig : `noEmit`). Sur le PC, une erreur de
  type bloquerait la mise à jour pour rien ; elle se voit sur le Mac avec `npm run typecheck`.
- **Sous Windows**, si `node_modules` change alors que `vite preview` tourne déjà (ancien lanceur), ses bibliothèques
  natives chargées (rolldown) sont d'abord déplacées dans `.lumen-corbeille/`. Windows permet de renommer une DLL en
  service, pas de la supprimer. Le processus relance ensuite `vite preview` à l'identique avec le nouveau Vite et le
  suit. Le code Python du moteur (`moteur/lumen_moteur/`) et ses bibliothèques ggml sont lus sur place : un pull
  n'appelle rien d'autre.
- `node scripts/reconstruction.mjs --verifier` dit ce qui serait refait, sans rien toucher, et `lumen doctor` le
  signale aussi.

### Options

| Option | Effet |
|---|---|
| `--dry-run` (ou `LUMEN_DRY_RUN=1`) | à blanc : décrit chaque action sans rien installer, écrire ni télécharger |
| `--modele` | seulement le moteur, le choix du modèle et son téléchargement (c'est `lumen modele`) |
| `--help` | aide (install.sh) |
| `LUMEN_HOME` | dossier d'installation (`~/.lumen`, `%LOCALAPPDATA%\Lumen` sous Windows) |
| `LUMEN_REPO`, `LUMEN_BRANCH` | dépôt et branche à installer (`Nixovel/Ia-local`, `main`) |
| `LUMEN_NO_MODEL=1` | ne pas proposer de modèle |
| `LUMEN_NO_LAUNCH=1` | ne pas lancer Lumen à la fin |
| `LUMEN_NO_SHORTCUTS=1` | ni commande `lumen` ni raccourcis |
| `LUMEN_PYTHON` | chemin d'un Python 3.12 à 3.15 à utiliser pour le moteur |
| `LUMEN_MODELES_DIRS` | dossiers des modèles ; le premier reçoit les téléchargements |

Avec `curl` : `curl -fsSL https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.sh | bash -s -- --dry-run`.
Avec PowerShell : `$env:LUMEN_DRY_RUN = '1'` avant `irm … | iex`, ou `install.ps1 --dry-run`.

### Désinstaller

- Mac / Linux : `~/.lumen`, `~/Applications/Lumen.app`, `~/.local/share/applications/lumen.desktop` (Linux) et la ligne
  `# lumen-path` de `~/.zshrc` / `~/.bashrc`.
- Windows : `%LOCALAPPDATA%\Lumen`, les raccourcis « Lumen » du Menu Démarrer et du Bureau, et l'entrée
  `%LOCALAPPDATA%\Lumen` du PATH du compte.
- Les modèles (`~/modeles-geants`, `~/modeles-ia`) et l'environnement du moteur (`moteur/.venv`, dans le dossier de
  Lumen) se suppriment à part.

## Organisation du code

```
src/
  lib/                 client des modèles, détection du matériel (hardware.ts), réglages du moteur…
  store.ts             état global (zustand) + sauvegarde IndexedDB
  chat.ts              envoi, régénération, arrêt, pièces jointes
  components/          Sidebar, Composer, Message, CodeBlock, FilePanel, ImageViewer…
  views/               ChatView (accueil + conversation), ModelsView, LibraryView
  voice/               conversation vocale : worker (Whisper + Piper), micro (VAD), lecture, découpage en phrases
  styles.css           tokens du design system (identiques aux variables Figma)
agent/
  bridge.ts            pont local de l'agent (outils, diagnostic, usage)
  moteurs.ts           démarrage, arrêt, liste des modèles et mémoire du moteur de Lumen
  strata.ts            traduction de l'API des modèles pour le moteur
  lab.ts               labos isolés : conteneurs Docker, téléphone virtuel Android, outils lab_* et android_adb, écran en direct
  winvm.ts             labo « Windows complet » : machine virtuelle Windows 11 ARM (QEMU, SSH, QMP)
  exe.ts               compilateur .exe de l'agent (outil build_exe : compile, teste dans Windows, dépose l'exe)
  proc.ts              lancement de processus partagé par les labos
  reconstruction.ts    plugin Vite : mise à jour au lancement de vite preview, marque de dist/ à chaque construction
moteur/                le moteur de Lumen (Python + MLX + noyaux Metal), ses outils, mesures et tests
lab/                   recettes des labos (linux, android .Dockerfile), « android create » à jour, lumen-exe.sh
  windows-vm/          installation sans intervention de Windows 11 ARM (autounattend.xml, setup.ps1)
scripts/
  doctor.mjs           vérification (« lumen doctor », Réglages → Diagnostic, fin d'installation)
  test-moteurs.mjs     tests du démarrage automatique des moteurs
  reconstruction.mjs   Lumen à jour après un git pull (dépendances, interface, paquets du moteur), avant de servir
  test-reconstruction.mjs  ses essais (faux projet, faux npm, faux Vite, faux Python)
  fingerprint.mjs      empreinte de l'œuvre (AUTHORSHIP.sha256)
install.sh, install.ps1   installateurs
```

## Ce qui a été testé

- Moteur : Mac M5 de 32 Go (macOS 27) avec Qwen3.8-Flash-Next et CYBER-FROST 3.8 ; voir `moteur/README.md`.
- Conseil de modèle (lot U2) : à blanc pour Mac et Linux simulés (`LUMEN_SIMULER_SYSTEME`, `LUMEN_SIMULER_MEMOIRE_GO`,
  `LUMEN_SIMULER_LIBRE_GO`) de 4 à 64 Go, dans un compte vide (`HOME` temporaire), réponses tapées avec `expect`
  (« oui », « liste » puis un numéro, un géant, numéro faux, refus, disque juste ou plein), bash 3.2 de macOS.
- `install.sh` : à blanc (`--dry-run`) sur Mac (moteur déjà prêt, et moteur absent), Linux simulé, question du modèle
  (« oui », « non », Entrée, pas de terminal), et téléchargement réel contre un serveur local (premier téléchargement,
  relance, reprise d'un morceau coupé, morceau abîmé refusé), avec le bash 3.2 de macOS.
- `install.ps1` : relu, pas encore exécuté (pas de PowerShell sur la machine de test) : à vérifier sur un PC Windows,
  par exemple avec `install.ps1 --dry-run`.
- L'ancienne version des installateurs avait été testée de bout en bout sur macOS 27 et Ubuntu 24.04 (ARM, conteneur).
