<div align="center">

<img src="docs/images/banniere.svg" alt="Lumen — votre IA, sur votre ordinateur" width="100%">

<br>

<img alt="Mac à puce Apple" src="https://img.shields.io/badge/Mac-puce%20Apple-1c1c22?style=flat-square">
<img alt="Windows 10 et 11" src="https://img.shields.io/badge/Windows-10%20%7C%2011-1c1c22?style=flat-square">
<img alt="Linux" src="https://img.shields.io/badge/Linux-x64%20%7C%20ARM64-1c1c22?style=flat-square">
<img alt="100 % hors ligne" src="https://img.shields.io/badge/hors%20ligne-100%20%25-FF7340?style=flat-square">
<img alt="Aucun compte" src="https://img.shields.io/badge/compte-aucun-FF7340?style=flat-square">
<img alt="Licence : tous droits réservés" src="https://img.shields.io/badge/licence-tous%20droits%20r%C3%A9serv%C3%A9s-555?style=flat-square">

<br><br>

**[Installer](#installer)** &nbsp;·&nbsp; [Premier lancement](#premier-lancement) &nbsp;·&nbsp; [Choisir un modèle](#choisir-un-modèle) &nbsp;·&nbsp; [Le moteur](#le-moteur-de-lumen) &nbsp;·&nbsp; [PC distant](#se-servir-de-son-pc-depuis-le-mac) &nbsp;·&nbsp; [Questions](#questions-fréquentes)

</div>

<br>

**Lumen** est une application pour discuter avec une intelligence artificielle qui tourne **entièrement chez vous** :
pas de compte, pas d'abonnement, et vos conversations ne quittent pas votre ordinateur. Les modèles d'IA y sont lancés
par **le moteur de Lumen**, un programme écrit spécialement pour Lumen. Il fait tourner des modèles géants (67 Go et plus)
sur un simple Mac, même quand le modèle est plus gros que sa mémoire.

<p align="center">
  <img src="docs/images/accueil.png" alt="L'accueil de Lumen : une seule zone pour écrire, coller du code ou glisser une capture" width="100%">
</p>

> Conçu et développé par **[Nixovel](https://github.com/Nixovel)** · © 2026 · tous droits réservés. Voir [LICENSE](LICENSE)
> et [AUTHORSHIP.md](AUTHORSHIP.md). Dépôt officiel : https://github.com/Nixovel/Ia-local

---

## Ce que fait Lumen

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>🔒 Tout reste chez vous</h3>
      Pas de compte, pas d'abonnement. Les conversations, les modèles et le moteur restent sur votre ordinateur. Internet ne sert que si vous l'activez.
    </td>
    <td width="33%" valign="top">
      <h3>🧠 Son propre moteur</h3>
      Écrit pour Lumen. Il fait tenir un modèle de 67 Go dans un Mac de 32 Go, en allant chercher sur le SSD ce qui manque, au bon moment.
    </td>
    <td width="33%" valign="top">
      <h3>⚡ Une ligne pour installer</h3>
      Sur Mac, Windows et Linux, sans mot de passe administrateur. L'installateur choisit un modèle adapté à votre machine.
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <h3>💻 Code et fichiers</h3>
      Blocs colorés, panneau de fichiers avec versions, aperçu des pages créées. Le mode <b>Agent</b> agit sur l'ordinateur, toujours avec votre accord.
    </td>
    <td width="33%" valign="top">
      <h3>🖼️ Images et voix</h3>
      L'IA lit vos images et vos captures d'écran, dessine en SVG, et vous parle à voix haute. Tout est calculé sur place.
    </td>
    <td width="33%" valign="top">
      <h3>🧪 Labos isolés</h3>
      L'IA programme et teste dans des machines à part (Linux, Android, Windows 11), sans toucher à la vôtre.
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <h3>🖥️ Votre PC, depuis le Mac</h3>
      Le Mac se sert de la carte graphique du PC, à la maison comme dehors, même quand la box ne peut pas être réglée (par Tor).
    </td>
    <td width="33%" valign="top">
      <h3>📱 Sur le téléphone</h3>
      Une appli iPhone et Android discute avec les modèles de votre ordinateur, par une connexion chiffrée et jumelée.
    </td>
    <td width="33%" valign="top">
      <h3>🌐 Internet, si vous voulez</h3>
      Recherche, météo, lecture de pages, sources citées. C'est coupé tant que vous ne l'activez pas.
    </td>
  </tr>
</table>

La liste complète, avec les détails : [docs/fonctionnalites.md](docs/fonctionnalites.md).

---

## Installer

Copiez **une seule ligne**, collez-la, appuyez sur Entrée. L'installateur s'occupe du reste.

<table>
  <tr>
    <th align="left">🍎 Mac ou 🐧 Linux, dans le <b>Terminal</b></th>
  </tr>
  <tr>
    <td>

```bash
curl -fsSL https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.sh | bash
```

Sur Mac, pour ouvrir le Terminal : touches ⌘ Espace, tapez « Terminal », puis Entrée.

</td>
  </tr>
  <tr>
    <th align="left">🪟 Windows 10 ou 11, dans <b>PowerShell</b></th>
  </tr>
  <tr>
    <td>

```powershell
irm https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.ps1 | iex
```

Pour ouvrir PowerShell : menu Démarrer, tapez « PowerShell », puis Entrée.

</td>
  </tr>
</table>

### Ce qui se passe ensuite

L'installateur explique chaque étape en français :

1. Il regarde votre ordinateur : système, puce, mémoire, place libre sur le disque.
2. Il télécharge Lumen et Node.js **sans mot de passe administrateur** : tout va dans votre dossier personnel.
3. Il prépare **le moteur de Lumen** (Python et ses bibliothèques de calcul) dans le dossier de Lumen.
4. Il **propose un modèle d'IA adapté** à votre mémoire, avec sa taille. Rien n'est téléchargé avant que vous tapiez
   **« oui »**. C'est la seule question.
5. Il vérifie que tout marche, crée la commande `lumen` et **l'application Lumen**, puis l'ouvre.

Vous pouvez le relancer autant de fois que vous voulez : ce qui est en place est gardé, et un téléchargement
interrompu reprend là où il s'était arrêté.

> 💡 **Astuce** : pour voir ce qu'il ferait sans rien changer, ajoutez `--dry-run` :
> `curl -fsSL https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.sh | bash -s -- --dry-run`

### Systèmes pris en charge

| Système | L'application | Le moteur (faire tourner les modèles) |
|---|:---:|---|
| **Mac à puce Apple** (M1 à M5…), macOS 14 ou plus récent | ✅ | ✅ sur la puce (MLX), modèles géants compris |
| **Windows 10 / 11** (x64 ou ARM64) | ✅ | ✅ sur le processeur · 🧪 carte NVIDIA en essai (CUDA) |
| **Linux** (x64 ou ARM64, glibc 2.28 ou plus) | ✅ | ✅ sur le processeur |
| Mac à processeur Intel | ✅ | ❌ pas pour l'instant (le moteur demande une puce Apple) |

Sous Windows et Linux, l'installateur met tout en place sans droits administrateur, moteur compris : un Python
portable, les paquets du moteur et ses bibliothèques de calcul. Les modèles que le moteur ne sait pas encore faire
tourner y sont marqués « bientôt ». Les cartes graphiques arrivent par les mises à jour (`lumen update`).

---

## Premier lancement

<p align="center">
  <img src="docs/images/bienvenue.png" alt="Bienvenue dans Lumen : la machine est reconnue et un pack de modèles adaptés est proposé" width="85%">
</p>

1. À la fin de l'installation, Lumen s'ouvre **dans sa propre fenêtre** (sur Mac : l'application Lumen, avec son icône
   dans la barre des menus). Il est aussi dans votre navigateur, à l'adresse **http://127.0.0.1:4173**. Cette adresse
   n'existe que sur votre ordinateur : personne d'autre n'y a accès.
2. Lumen reconnaît votre machine et **propose un pack de modèles** qui y tournent bien, en version standard ou non
   censurée. Vous pouvez aussi passer et choisir plus tard.
3. **Dès que Lumen s'ouvre, le moteur démarre et prépare le modèle choisi** : le temps d'écrire votre premier message,
   il est prêt. (Réglages → « Préparer le modèle dès l'ouverture de Lumen » ; jamais deux modèles à la fois, ni un
   modèle trop lourd pour votre machine.)
4. **Fermer la fenêtre** ne coupe rien : Lumen reste dans la barre des menus, la réponse en cours continue, et une
   notification vous prévient quand elle est prête. **« Quitter Lumen »** (menu de l'icône, ou ⌘Q) arrête tout et le
   moteur rend sa mémoire. Sans servir, le modèle se décharge de lui-même après 30 minutes.
5. Pour **rouvrir Lumen** : l'application **Lumen** (Spotlight, Launchpad, Dock, ou l'icône de la barre des menus), ou
   `lumen` dans un terminal. Elle peut aussi s'ouvrir avec le Mac : menu de l'icône → « Ouvrir au démarrage du Mac ».

| Commande | À quoi elle sert |
|---|---|
| `lumen` | ouvrir Lumen |
| `lumen modele` | choisir et télécharger un modèle, ou reprendre un téléchargement |
| `lumen doctor` | tout vérifier et dire en clair ce qui ne va pas |
| `lumen update` | mettre Lumen à jour |

---

## Choisir un modèle

Un **modèle**, c'est le « cerveau » de l'IA : un gros fichier que le moteur fait tourner. Le bon choix dépend surtout
de la **mémoire** (la RAM) de votre ordinateur. L'installateur choisit pour vous le plus capable des modèles qui restent
fluides sur votre machine :

| Votre ordinateur | Modèle proposé | À télécharger |
|---|---|---:|
| Mac à puce Apple, **8 Go** | Qwen3.5 4B | 3,4 Go |
| Mac à puce Apple, **16 ou 24 Go** | Qwen3.5 9B | 6,6 Go |
| Mac à puce Apple, **32 Go** ou plus | Qwen3.8 27B | 17,5 Go |
| PC Windows ou Linux, **4 Go** | Qwen3.5 0.8B | 0,7 Go |
| PC Windows ou Linux, **8 Go** | Qwen3.5 2B | 1,9 Go |
| PC Windows ou Linux, **16 Go** ou plus | Qwen3.5 4B | 3,4 Go |

Tous lisent les images, réfléchissent avant de répondre et savent utiliser des outils. Pour chaque modèle, Lumen indique
s'il sera **« Fluide »**, **« Possible »** ou **« Trop lourd »** sur votre machine.

<table>
  <tr>
    <td width="42%" valign="top"><img src="docs/images/selecteur.png" alt="Le sélecteur de modèle, avec les capacités de chacun"></td>
    <td width="58%" valign="top"><img src="docs/images/modeles.png" alt="La page Modèles : mémoire en direct, disque, mode du moteur et réglages du modèle"></td>
  </tr>
  <tr>
    <td align="center"><sub>Le sélecteur : capacités de chaque modèle, et ceux qui sont trop lourds</sub></td>
    <td align="center"><sub>La page Modèles : mémoire en direct, disque, mode du moteur, réglages</sub></td>
  </tr>
</table>

**Un autre modèle ?** À la question de l'installateur, tapez « liste » : il montre une courte liste numérotée (le
meilleur pour le code, la rédaction, le raisonnement, une version non censurée…), et sur un Mac d'au moins 24 Go les
modèles géants. Plus tard : `lumen modele`, ou dans Lumen, la page **Modèles**. Le catalogue complet est dans
[`src/lib/catalogue-moteur.json`](src/lib/catalogue-moteur.json).

**Vérifié, prêt tout seul.** L'empreinte SHA-256 de chaque fichier est vérifiée (un fichier abîmé ou modifié est
refusé), un téléchargement coupé reprend là où il s'était arrêté, et le modèle est rangé dans `~/.lumen/modeles` puis
préparé : il est prêt dans Lumen sans rien régler. Il faut la taille du modèle plus 5 Go de marge sur le disque ;
s'il en manque, l'installateur propose un modèle plus petit.

<details>
<summary><b>Combien de mémoire a mon ordinateur ?</b></summary>

- Mac : menu  → **À propos de ce Mac** → ligne « Mémoire ».
- Windows : **Paramètres → Système → Informations** → « Mémoire RAM installée ».
- Linux : `free -h` dans un terminal (colonne « total »).

</details>

<details>
<summary><b>Les modèles géants</b> (Mac à puce Apple d'au moins 24 Go)</summary>

Jamais proposés d'office :

- **Qwen3.8-Flash-Next** (66,8 Go) : un très grand modèle de la famille Qwen (Alibaba), plus de 100 milliards de
  paramètres, en version « abliterated » (modifiée pour refuser moins de demandes) publiée par SC117 sur Hugging Face.
  C'est lui qui a servi à construire et à mesurer le moteur ;
- sa version **IQ3_XXS**, plus précise mais un peu plus lente ;
- **CYBER-FROST 3.8** (83 Go).

Un fichier GGUF rangé à la main dans un dossier de modèles (voir plus bas) apparaît aussi tout seul dans Lumen.

</details>

---

## Le moteur de Lumen

Le moteur est le programme qui fait réellement « penser » l'IA. Il a été écrit pour Lumen (dossier
[`moteur/`](moteur/)), en Python : avec **MLX**, la bibliothèque de calcul d'Apple, sur Mac, et avec **ggml** sur PC.
Lumen le démarre et l'arrête tout seul : vous n'avez jamais à vous en occuper.

### Comment un modèle de 67 Go tient dans un Mac de 32 Go

Les modèles comme Qwen3.8-Flash-Next sont des **« mélanges d'experts »**. Imaginez une équipe de 512 spécialistes à
chaque étape du raisonnement : pour chaque mot, seuls **10** d'entre eux sont consultés. Inutile de garder toute
l'équipe en mémoire.

```mermaid
flowchart LR
    Q(["Votre message"]) --> C["Partie commune<br/>toujours en mémoire"]
    C --> R{"10 experts choisis<br/>sur 512"}
    R -- souvent appelés --> M["En mémoire<br/>tout de suite"]
    R -- rarement appelés --> S["Lus sur le SSD<br/>au moment voulu"]
    M --> A(["Mot suivant"])
    S --> A
```

Le moteur garde en mémoire la partie qui sert à chaque mot et **les experts les plus souvent appelés**. Il va chercher
les autres sur le **SSD** au moment précis où un mot en a besoin. Le SSD d'un Mac est assez rapide pour que cela se
sente à peine : un modèle bien plus gros que la mémoire répond à une vitesse de conversation normale. Sur PC, les
experts se répartissent de la même façon entre la carte graphique, la RAM et le SSD.

### Deux modes : Rapide ou Économe

| Mode | Mémoire utilisée | Vitesse (Flash-Next, Mac M5 32 Go) | Pour qui |
|---|---|---|---|
| ⚡ **Rapide** (par défaut) | ≈ 20 Go | ≈ 15 à 16 mots par seconde | Mac de 32 Go ou plus, quand rien d'autre de lourd ne tourne |
| 🍃 **Économe** | ≈ 11 à 14 Go | ≈ 11 à 12 mots par seconde | Mac de 24 Go, ou pour laisser de la place aux autres applications |

Pour changer : **Réglages → Mémoire du moteur de Lumen**, ou la page Modèles. Le changement prend une ou deux
secondes, sans recharger le modèle ni perdre la conversation en cours. Sur un Mac de 24 à 31 Go, l'installateur choisit
Économe pour vous.

### Aussi rapide que la référence, et plus encore

Mesures du 26 novembre 2026, sur un Mac M5 de 32 Go, mêmes fichiers et mêmes questions :

| | Strata (le moteur de référence pour ces modèles) | Le moteur de Lumen |
|---|---|---|
| Qwen3.8-Flash-Next, question courte | 16,7 mots/s | 15,7 mots/s |
| Qwen3.8-Flash-Next, histoire ou code | 13,2 à 15,4 mots/s | **15,2 à 16,1 mots/s** |
| Reprendre une longue conversation | premier mot en 2 s | **premier mot en 0,9 s** |
| CYBER-FROST 3.8 (83 Go) | ne sait pas le lire | **15 à 16 mots/s** |

Le moteur donne aussi **les mêmes réponses** que Strata : mot pour mot sur 95 des 96 premiers mots testés.

### Et sur un PC avec une carte graphique

Mesures de décembre 2026, en essai, sur un PC Windows (Ryzen 7 9800X3D, 32 Go, RTX 5080 16 Go, SSD PCIe 4.0),
comparé au Mac M5 de 32 Go :

| | Mac M5 | PC, processeur seul | PC avec la carte NVIDIA |
|---|---|---|---|
| Qwen3.8 27B | ≈ 7 mots/s | 3,5 mots/s | **11,4 mots/s** |
| Qwen3.8-Flash-Next IQ3_XXS | 10,4 à 13 mots/s | — | **14 à 20 mots/s** |

Détails et méthode : [`moteur/README.md`](moteur/README.md) et
[`moteur/docs/multiplateforme.md`](moteur/docs/multiplateforme.md).

### Où ranger les modèles

Lumen télécharge les modèles dans **`~/.lumen/modeles`**. Le moteur lit aussi `~/modeles-geants` et `~/modeles-ia`,
sous-dossiers compris. Un modèle, c'est un fichier **`.gguf`** ; s'il est en plusieurs morceaux
(`…-00001-of-00002.gguf`, `…-00002-of-00002.gguf`), gardez-les tous **dans le même dossier**. Lumen voit les nouveaux
modèles en moins de 30 secondes, sous un nom qui commence par `lumen/`. Si un fichier n'est pas lisible par le moteur,
`lumen doctor` vous dit pourquoi, en français.

Le moteur lit les grandes familles de modèles ouverts : Qwen (dont Flash-Next et CYBER-FROST), Gemma, Llama, Mistral,
Phi, et sur PC aussi DeepSeek et gpt-oss. La page **Modèles** indique ce que votre moteur sait faire tourner.

---

## Se servir de son PC depuis le Mac

Votre PC a une bonne carte graphique ? Le Lumen du Mac peut se servir de ses modèles comme s'ils étaient chez lui :
les choisir, les charger, discuter avec eux (images comprises) et voir la mémoire du PC. Les outils de l'agent restent
ceux du Mac : le PC ne fait que générer le texte.

- **À la maison** (ou de partout par Tor) : jumelez les deux ordinateurs une fois (Réglages → « PC distant »). La connexion est chiffrée, avec
  un certificat épinglé et un jeton propre au Mac, révocable depuis le PC.
- **Dehors** : soit en ouvrant un port de la box (automatique si elle accepte l'UPnP), soit **par Tor**, sans rien
  toucher dans la box. Cette dernière solution passe même quand l'opérateur partage l'adresse IPv4.

Mode d'emploi : [docs/pc-distant.md](docs/pc-distant.md).

---

## Questions fréquentes

<details>
<summary><b>Mes conversations partent-elles sur Internet ?</b></summary>

Non. Les conversations restent sur votre ordinateur, les modèles sur votre disque, et le moteur ne parle qu'à votre
ordinateur. Internet ne sert qu'à télécharger Lumen, les modèles et les voix, et à la **recherche Internet**, qui reste
coupée tant que vous ne l'activez pas.

</details>

<details>
<summary><b>J'avais des modèles dans Ollama.</b></summary>

Lumen les reprend tout seul au démarrage, sans les retélécharger ni les recopier : ils sont rangés dans
`~/.lumen/modeles` par des liens vers leurs fichiers. Vos anciennes conversations retrouvent leur modèle, et un modèle
créé à partir d'un autre (comme `mon-ia`) garde ses réglages. Lumen ne se sert plus d'Ollama pour les faire tourner.

</details>

<details>
<summary><b>L'installation me demande-t-elle mon mot de passe ?</b></summary>

Non. Tout s'installe dans votre dossier personnel, sans droits administrateur.

</details>

<details>
<summary><b>Le téléchargement du modèle s'est arrêté (coupure, ordinateur éteint…).</b></summary>

Tapez `lumen modele` : il reprend là où il en était. Pendant le téléchargement, l'installateur empêche le Mac de se
mettre en veille tout seul.

</details>

<details>
<summary><b>Je ne vois pas mon modèle dans la liste.</b></summary>

Vérifiez qu'il est bien dans `~/.lumen/modeles`, `~/modeles-geants` ou `~/modeles-ia`, que son nom finit par `.gguf`
et que tous ses morceaux sont là, puis attendez 30 secondes. Toujours rien ? `lumen doctor` dit quels fichiers il voit
et pourquoi un fichier est refusé.

</details>

<details>
<summary><b>La première réponse met du temps.</b></summary>

Lumen prépare le modèle dès son ouverture : s'il vient de s'ouvrir, attendez quelques secondes que le moteur ait
fini de le charger (de 15 secondes à une minute selon le modèle). Si vous avez coupé « Préparer le modèle dès
l'ouverture de Lumen » (Réglages), c'est le premier message qui le charge. Ensuite, les réponses arrivent tout de suite,
et une longue conversation reprend en moins de deux secondes.

</details>

<details>
<summary><b>Mon Mac ralentit pendant que l'IA répond.</b></summary>

Passez en mode **Économe** (Réglages → Mémoire du moteur de Lumen) et fermez les applications gourmandes.

</details>

<details>
<summary><b>Et sous Windows ou Linux ?</b></summary>

L'application et le moteur s'installent tous les deux. Le moteur calcule sur le processeur ; les cartes NVIDIA sont en
essai (CUDA), et les autres cartes arriveront par `lumen update`, sans rien réinstaller.

</details>

<details>
<summary><b>Le mode Agent peut-il toucher à mes fichiers ?</b></summary>

Seulement avec votre accord. Lire un dossier se fait directement ; toute autre action (écrire, lancer une commande,
ouvrir une application) affiche d'abord une carte « Autoriser · Toujours · Refuser ».

</details>

<details>
<summary><b>« lumen : command not found ».</b></summary>

Ouvrez un **nouveau** terminal : l'ancien ne connaît pas encore la commande. Sinon, elle est dans `~/.lumen/bin/lumen`
(Windows : `%LOCALAPPDATA%\Lumen\lumen.cmd`).

</details>

<details>
<summary><b>Le navigateur ne s'ouvre pas, ou la page reste blanche.</b></summary>

Ouvrez vous-même http://127.0.0.1:4173. Si rien ne s'affiche, `lumen doctor` dit ce qui manque.

</details>

<details>
<summary><b>Comment mettre à jour, ou désinstaller ?</b></summary>

Pour mettre à jour : `lumen update`.

Un simple `git pull` dans le dossier de Lumen (`~/.lumen/app`, ou `%LOCALAPPDATA%\Lumen\app` sous Windows) suffit
aussi : au lancement suivant, Lumen voit ce qui a changé et se prépare avant de s'ouvrir, avec une page « Lumen se met
à jour ». Il réinstalle les dépendances si `package-lock.json` a changé, reconstruit l'interface et met à jour les
paquets Python du moteur s'ils ont changé. Il n'y a rien d'autre à faire. Si la construction échoue, l'ancienne version
s'ouvre, et `build.log` (dans `~/.lumen` ou `%LOCALAPPDATA%\Lumen`) dit pourquoi.

Pour désinstaller, sur Mac et Linux, supprimez :
- le dossier `~/.lumen` (il contient aussi les modèles téléchargés, dans `~/.lumen/modeles`) ;
- l'application `~/Applications/Lumen.app` ;
- la ligne qui finit par `# lumen-path` dans `~/.zshrc` ou `~/.bashrc`.

Les modèles rangés à la main dans `~/modeles-geants` et `~/modeles-ia` sont à part : supprimez-les pour libérer de la
place, ils sont gros. Sous Windows, supprimez le dossier `%LOCALAPPDATA%\Lumen` et les raccourcis « Lumen ».

</details>

---

## Pour aller plus loin

- 📖 [**Fonctionnalités**](docs/fonctionnalites.md) : tout ce que sait faire Lumen, en détail.
- 🛠️ [**Développement**](docs/developpement.md) : développer Lumen, options de l'installateur, réglages avancés,
  organisation du code.
- 🖥️ [**PC distant**](docs/pc-distant.md) : se servir d'un PC comme serveur, à la maison ou dehors (Internet, Tor).
- 🌐 [**Modèles en ligne**](docs/api-en-ligne.md) : Claude, GPT, Gemini… avec votre clé d'API, à côté des modèles locaux (vos messages partent alors chez le fournisseur).
- 🧠 [**Le moteur**](moteur/README.md) : mesures, formats, organisation.
- 🪟 [**Le moteur sur PC**](moteur/docs/multiplateforme.md) : Windows et Linux, cartes graphiques.

---

## Auteur et licence

Lumen (code, architecture, interface, maquette, textes) et son moteur sont l'œuvre de **Nixovel** —
https://github.com/Nixovel.
© 2026 Nixovel, **tous droits réservés** ([LICENSE](LICENSE)) : vous pouvez l'installer et l'utiliser pour vous, mais pas le
republier, le revendre, ni le présenter comme le vôtre — y compris réécrit, restructuré, renommé ou reformulé par une IA —
sans accord écrit. Les preuves de paternité (historique daté, empreinte du code, mentions dans l'application) sont décrites
dans [AUTHORSHIP.md](AUTHORSHIP.md). Les composants tiers (modèles, voix, bibliothèques) gardent leurs propres licences.

<br>

<div align="center">
  <img src="public/logo.svg" alt="" width="40">
  <br>
  <sub>Lumen — votre IA, sur votre ordinateur · par <a href="https://github.com/Nixovel">Nixovel</a></sub>
</div>
