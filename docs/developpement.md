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
| `LUMEN_MEMOIRE` | `rapide` | mode de mémoire du moteur lancé à la main (`rapide` ou `econome`) ; dans Lumen : Réglages |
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
6. **Dépendances et construction** : `npm ci` puis `npm run build` (journal : `~/.lumen/build.log`).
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
moteur/                le moteur de Lumen (Python + MLX + noyaux Metal), ses outils, mesures et tests
lab/                   recettes des labos (linux, android .Dockerfile), « android create » à jour, lumen-exe.sh
  windows-vm/          installation sans intervention de Windows 11 ARM (autounattend.xml, setup.ps1)
scripts/
  doctor.mjs           vérification (« lumen doctor », Réglages → Diagnostic, fin d'installation)
  test-moteurs.mjs     tests du démarrage automatique des moteurs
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
