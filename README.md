# Lumen — votre IA, sur votre ordinateur

> Conçu et développé par **[Nixovel](https://github.com/Nixovel)** · © 2026 · tous droits réservés — voir [LICENSE](LICENSE)
> et [AUTHORSHIP.md](AUTHORSHIP.md). Dépôt officiel : https://github.com/Nixovel/Ia-local

**Lumen** est une application pour discuter avec une intelligence artificielle qui tourne **entièrement chez vous** :
pas de compte, pas d'abonnement, vos conversations ne quittent pas votre ordinateur.
Les modèles d'IA y sont lancés par **le moteur de Lumen**, un programme écrit spécialement pour Lumen, qui fait
tourner des modèles géants (67 Go et plus) sur un simple Mac, même quand le modèle est plus gros que sa mémoire.
Vous écrivez, l'IA répond, et elle peut aussi lire vos images, écrire du code, chercher sur Internet si vous le
permettez, ou vous parler à voix haute.

---

## Sommaire

1. [Installer](#installer) — une seule commande
2. [Premier lancement](#premier-lancement)
3. [Choisir un modèle](#choisir-un-modèle) — selon la mémoire de votre ordinateur
4. [Le moteur de Lumen](#le-moteur-de-lumen) — comment il fait tenir un modèle géant dans votre Mac
5. [Questions fréquentes](#questions-fréquentes) et problèmes courants
6. [Ce que sait faire Lumen](#ce-que-sait-faire-lumen)
7. [Pour aller plus loin](#pour-aller-plus-loin) — détails techniques
8. [Auteur et licence](#auteur-et-licence)

---

## Installer

Copiez **une seule ligne**, collez-la, appuyez sur Entrée. L'installateur s'occupe de tout le reste.

**Sur Mac ou Linux** — ouvrez l'application **Terminal** (sur Mac : touches ⌘ Espace, tapez « Terminal », Entrée) :

```bash
curl -fsSL https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.sh | bash
```

**Sur Windows 10 ou 11** — ouvrez **PowerShell** (menu Démarrer, tapez « PowerShell », Entrée) :

```powershell
irm https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.ps1 | iex
```

### Ce qui se passe ensuite

L'installateur vous explique chaque étape en français. Il :

1. regarde votre ordinateur (système, puce, mémoire, place libre sur le disque) ;
2. télécharge Lumen et ce dont l'interface a besoin (Node.js), **sans mot de passe administrateur** : tout va dans
   votre dossier personnel ;
3. prépare **le moteur de Lumen** sur Mac à puce Apple (Python et MLX, rangés dans le dossier de Lumen) ;
4. vous **propose un modèle d'IA adapté** à votre mémoire, avec sa taille. Rien n'est téléchargé tant que vous
   n'avez pas tapé **« oui »**. Si vous acceptez, vous pouvez ensuite laisser faire : c'est la seule question ;
5. vérifie que tout fonctionne, crée la commande `lumen` et une icône Lumen, puis **ouvre Lumen** dans votre navigateur.

Vous pouvez relancer l'installateur autant de fois que vous voulez : ce qui est déjà en place est gardé, et un
téléchargement interrompu reprend là où il s'était arrêté.

> Envie de voir ce qu'il ferait, sans rien changer ? Ajoutez `--dry-run` :
> `curl -fsSL https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.sh | bash -s -- --dry-run`

### Systèmes pris en charge

| Système | L'application Lumen | Le moteur (faire tourner les modèles) |
|---|---|---|
| **Mac à puce Apple** (M1, M2, M3, M4, M5…), macOS 14 ou plus récent | ✅ Oui | ✅ Oui |
| **Windows 10 / 11** (x64 ou ARM64) | ✅ Oui | ✅ Oui, sur le processeur (cartes graphiques bientôt) |
| **Linux** (x64 ou ARM64, glibc 2.28 ou plus) | ✅ Oui | ✅ Oui, sur le processeur (cartes graphiques bientôt) |
| Mac à processeur Intel | ✅ Oui | ❌ Pas pour l'instant (le moteur demande une puce Apple) |

Sous Windows et Linux, l'installateur met tout en place, moteur compris, sans droits administrateur : un Python
portable, les paquets du moteur et ses bibliothèques de calcul. Téléchargez ensuite un modèle dans Lumen (page
Modèles) : le moteur le reconnaît tout seul ; ceux qu'il ne sait pas encore faire tourner y sont marqués « bientôt ».
Les cartes graphiques (Vulkan, puis CUDA) arriveront avec une mise à jour (`lumen update`).

---

## Premier lancement

1. À la fin de l'installation, Lumen s'ouvre dans votre navigateur, à l'adresse **http://127.0.0.1:4173**. Cette
   adresse n'existe que sur votre ordinateur : personne d'autre n'y a accès.
2. Dans le **sélecteur de modèle**, choisissez le modèle du moteur. Son nom commence par `lumen/`, par exemple
   `lumen/lumen-qwen3.8-flash-next-gsq-rco-abliterated-q2_0`.
3. Écrivez votre premier message. **La première fois**, le moteur démarre tout seul et charge le modèle : comptez
   de 15 secondes à une minute. Ensuite, les réponses arrivent tout de suite.
4. Pour **rouvrir Lumen** plus tard : tapez `lumen` dans un nouveau terminal, ou ouvrez l'application **Lumen**
   (sur Mac : Spotlight ou Launchpad ; sous Windows : l'icône du Bureau ou du menu Démarrer).
5. Pour **fermer Lumen** : fermez la fenêtre de terminal de Lumen (ou Ctrl + C). Le moteur s'arrête avec lui et rend
   sa mémoire à l'ordinateur. Il s'arrête aussi tout seul s'il n'a pas servi pendant 30 minutes.

Les commandes à retenir :

| Commande | À quoi elle sert |
|---|---|
| `lumen` | ouvrir Lumen |
| `lumen modele` | choisir et télécharger un modèle (si vous avez dit « non » à l'installation, ou pour reprendre un téléchargement) |
| `lumen doctor` | tout vérifier et dire ce qui ne va pas, en clair |
| `lumen update` | mettre Lumen à jour |

---

## Choisir un modèle

Un **modèle**, c'est le « cerveau » de l'IA : un gros fichier que le moteur fait tourner. Le bon choix dépend surtout
de la **mémoire** (la RAM) de votre ordinateur. L'installateur choisit pour vous ; voici ce qu'il propose :

| Votre ordinateur | Modèle proposé | À télécharger | Vitesse de réponse |
|---|---|---|---|
| Mac à puce Apple, **32 Go** de mémoire ou plus | Qwen3.8-Flash-Next, mode **Rapide** | 66,8 Go | ≈ 15 mots par seconde |
| Mac à puce Apple, **24 Go** | Qwen3.8-Flash-Next, mode **Économe** (réglé tout seul) | 66,8 Go | ≈ 12 mots par seconde |
| Mac à puce Apple, moins de 24 Go | aucun pour l'instant : le modèle que lit le moteur aujourd'hui ralentirait tout le Mac | — | — |
| Windows, Linux | le moteur arrive (portage en cours) | — | — |

Vitesses mesurées sur un Mac M5 de 32 Go. 15 mots par seconde, c'est plus vite que vous ne lisez.

**Combien de mémoire a mon ordinateur ?**
- Mac : menu  → **À propos de ce Mac** → ligne « Mémoire ».
- Windows : **Paramètres → Système → Informations** → « Mémoire RAM installée ».
- Linux : tapez `free -h` dans un terminal (colonne « total »).

**Et la place sur le disque ?** Le modèle pèse 66,8 Go : gardez environ **77 Go libres** pour le télécharger.
L'installateur vérifie la place avant de vous proposer quoi que ce soit.

**Qwen3.8-Flash-Next**, c'est quoi ? Un très grand modèle récent de la famille Qwen (Alibaba), plus de 100 milliards de paramètres :
il raisonne, écrit du code, utilise des outils et répond très bien en français. La version proposée est publiée par
SC117 sur Hugging Face. Elle est « abliterated », c'est-à-dire modifiée pour refuser moins de demandes. C'est elle
qui a servi à construire et à mesurer le moteur. L'installateur vérifie l'empreinte de chaque fichier téléchargé :
un fichier abîmé ou modifié est refusé.

**D'autres modèles ?** Le moteur sait aussi lire les autres versions de Qwen3.8-Flash-Next, par exemple IQ3_XXS,
plus précise mais plus lente, ainsi que **CYBER-FROST 3.8** (83 Go). Pour en ajouter un, rangez son fichier dans le
dossier des modèles (voir plus bas) : il apparaît tout seul dans Lumen.

---

## Le moteur de Lumen

### Ce que c'est

Le moteur est le programme qui fait réellement « penser » l'IA. Il a été écrit pour Lumen (dossier [`moteur/`](moteur/)),
en Python, avec **MLX**, la bibliothèque de calcul d'Apple pour ses puces. Lumen le démarre et l'arrête tout seul :
vous n'avez jamais à vous en occuper.

### Comment un modèle de 67 Go tient dans un Mac de 32 Go

Les modèles comme Qwen3.8-Flash-Next sont des **« mélanges d'experts »**. Imaginez une équipe de 512 spécialistes
à chaque étape du raisonnement : pour chaque mot, seuls **10** d'entre eux sont consultés. Inutile donc de garder
toute l'équipe en mémoire en même temps.

Le moteur garde en mémoire la partie du modèle qui sert à chaque mot, ainsi que **les experts les plus souvent
appelés**. Il va chercher les autres sur le **disque (SSD)** au moment précis où un mot en a besoin. Le SSD d'un Mac
est assez rapide pour que cela se sente à peine. Résultat : un modèle bien plus gros que la mémoire répond à une
vitesse de conversation normale.

### Deux modes : Rapide ou Économe

| Mode | Mémoire utilisée | Vitesse | Pour qui |
|---|---|---|---|
| **Rapide** (par défaut) | ≈ 20 Go | ≈ 15 à 16 mots par seconde | Mac de 32 Go ou plus, quand rien d'autre de lourd ne tourne |
| **Économe** | ≈ 11 à 14 Go | ≈ 11 à 12 mots par seconde | Mac de 24 Go, ou pour laisser de la place à d'autres applications |

Pour changer : **Réglages → Mémoire du moteur de Lumen**. Le changement prend une ou deux secondes, sans recharger
le modèle et sans perdre la conversation en cours. Sur un Mac de 24 à 31 Go, l'installateur choisit Économe pour vous.

### Où ranger les modèles

Le moteur cherche les modèles dans deux dossiers de votre dossier personnel, que l'installateur crée :

- `~/modeles-geants` (c'est là que l'installateur range ce qu'il télécharge) ;
- `~/modeles-ia`.

Les sous-dossiers sont acceptés. Un modèle, c'est un fichier **`.gguf`**. S'il est en plusieurs morceaux
(`…-00001-of-00002.gguf`, `…-00002-of-00002.gguf`), gardez-les tous **dans le même dossier**. Lumen voit les
nouveaux modèles en moins de 30 secondes, sous un nom qui commence par `lumen/`. Si un fichier n'est pas lisible
par le moteur, `lumen doctor` vous dit pourquoi, en français.

Le moteur lit aujourd'hui la famille **Qwen3.8-Flash-Next** (et ses dérivés, comme CYBER-FROST 3.8).

### Aussi rapide que la référence, et plus encore

Mesures du 26 novembre 2026, sur un Mac M5 de 32 Go, mêmes fichiers et mêmes questions :

| | Strata (le moteur de référence pour ces modèles) | Le moteur de Lumen |
|---|---|---|
| Qwen3.8-Flash-Next, question courte | 16,7 mots/s | 15,7 mots/s |
| Qwen3.8-Flash-Next, histoire ou code | 13,2 à 15,4 mots/s | **15,2 à 16,1 mots/s** |
| Reprendre une longue conversation | premier mot en 2 s | **premier mot en 0,9 s** |
| CYBER-FROST 3.8 (83 Go) | ne sait pas le lire | **15 à 16 mots/s** |

Le moteur donne aussi **les mêmes réponses** que Strata : mot pour mot sur 95 des 96 premiers mots testés.
Détails et méthode : [`moteur/README.md`](moteur/README.md).

---

## Questions fréquentes

**Mes conversations partent-elles sur Internet ?**
Non. Les conversations sont gardées dans votre navigateur, les modèles sur votre disque, et le moteur ne parle qu'à
votre ordinateur. Internet ne sert qu'à télécharger Lumen, le modèle et les voix, et à la **recherche Internet**,
qui est désactivée tant que vous ne l'activez pas.

**J'avais des modèles dans Ollama.**
Lumen les reprend tout seul au démarrage, sans les retélécharger ni les recopier : ils sont rangés dans
`~/.lumen/modeles` par des liens vers leurs fichiers. Vos anciennes conversations retrouvent leur modèle, et un modèle
créé à partir d'un autre (comme `mon-ia`) garde ses réglages. Lumen ne se sert plus d'Ollama pour les faire tourner.

**Le téléchargement du modèle s'est arrêté (coupure, Mac éteint…).**
Tapez `lumen modele` : il reprend là où il en était, sans tout recommencer. Pendant le téléchargement, l'installateur
empêche le Mac de se mettre en veille tout seul.

**L'installation me demande-t-elle mon mot de passe ?**
Non. Tout s'installe dans votre dossier personnel, sans droits administrateur.

**Je ne vois pas mon modèle dans la liste.**
Vérifiez qu'il est bien dans `~/.lumen/modeles`, `~/modeles-geants` ou `~/modeles-ia`, que son nom finit par `.gguf` et que tous ses
morceaux sont là, puis attendez 30 secondes. Toujours rien ? `lumen doctor` dit quels fichiers il voit et pourquoi
un fichier est refusé.

**La première réponse met du temps.**
C'est normal : le moteur démarre et charge le modèle (de 15 secondes à une minute). Les réponses suivantes arrivent
tout de suite, et une longue conversation reprend en moins de deux secondes.

**Mon Mac ralentit pendant que l'IA répond.**
Passez en mode **Économe** (Réglages → Mémoire du moteur de Lumen) et fermez les applications gourmandes.

**« lumen : command not found ».**
Ouvrez un **nouveau** terminal (l'ancien ne connaît pas encore la commande). Sinon, la commande est
`~/.lumen/bin/lumen` (Windows : `%LOCALAPPDATA%\Lumen\lumen.cmd`).

**Le navigateur ne s'ouvre pas, ou la page reste blanche.**
Ouvrez vous-même http://127.0.0.1:4173. Si rien ne s'affiche, `lumen doctor` dit ce qui manque.

**Et sous Windows ou Linux ?**
L'application s'installe dès maintenant, et le moteur est en cours de portage. Quand il sera prêt, `lumen update`
le mettra en place, sans rien réinstaller d'autre.

**Le mode Agent peut-il toucher à mes fichiers ?**
Seulement avec votre accord. Lire un dossier se fait directement ; toute autre action (écrire, lancer une commande,
ouvrir une application) affiche d'abord une carte « Autoriser · Toujours · Refuser ».

**Comment mettre à jour ?** `lumen update`.

**Comment désinstaller ?**
Sur Mac et Linux, supprimez :
- le dossier `~/.lumen` ;
- l'application `~/Applications/Lumen.app` ;
- la ligne qui finit par `# lumen-path` dans `~/.zshrc` ou `~/.bashrc`.

Les modèles sont à part, dans `~/modeles-geants` et `~/modeles-ia` : supprimez-les pour libérer de la place, ils sont
gros. Sous Windows, supprimez le dossier `%LOCALAPPDATA%\Lumen` et les raccourcis « Lumen ».

---

## Ce que sait faire Lumen

- **Discuter** avec l'IA : les réponses s'écrivent en direct, avec mise en forme, tableaux et, pour les modèles qui
  réfléchissent, leur **réflexion** affichée à part.
- **Écrire du code** : blocs colorés, copie, téléchargement, panneau de fichiers avec versions et **aperçu** des pages
  web créées.
- **Agir sur l'ordinateur** (mode **Agent**, toujours avec votre accord) : créer des dossiers et des fichiers, lancer
  des commandes, ouvrir des applications.
- **Labos isolés** : l'IA programme et teste dans des machines à part (Linux, Android, Windows 11 complet) sans
  toucher à votre ordinateur, et peut fabriquer de vrais programmes Windows (.exe).
- **Parler** comme avec Jarvis : vous parlez, Lumen écoute, l'IA répond à voix haute. Tout reste local.
- **Lire vos images** et captures d'écran (modèles « Vision »), et **dessiner** des images en SVG.
- **Chercher sur Internet** (seulement si vous l'activez) : météo, recherche, lecture de pages, sources citées.
- **Choisir le bon modèle** : Lumen détecte votre machine et indique pour chaque modèle s'il sera « Fluide »,
  « Possible » ou « Trop lourd ».

La liste complète, avec les détails : [docs/fonctionnalites.md](docs/fonctionnalites.md).

---

## Pour aller plus loin

- [docs/fonctionnalites.md](docs/fonctionnalites.md) : toutes les fonctionnalités, en détail.
- [docs/developpement.md](docs/developpement.md) : développer Lumen, options de l'installateur, réglages avancés,
  organisation du code.
- [moteur/README.md](moteur/README.md) : le moteur en détail (mesures, formats, organisation).
- [moteur/docs/multiplateforme.md](moteur/docs/multiplateforme.md) : le portage du moteur vers Windows et Linux.

---

## Auteur et licence

Lumen (code, architecture, interface, maquette, textes) et son moteur sont l'œuvre de **Nixovel** —
https://github.com/Nixovel.
© 2026 Nixovel, **tous droits réservés** ([LICENSE](LICENSE)) : vous pouvez l'installer et l'utiliser pour vous, mais pas le
republier, le revendre, ni le présenter comme le vôtre — y compris réécrit, restructuré, renommé ou reformulé par une IA —
sans accord écrit. Les preuves de paternité (historique daté, empreinte du code, mentions dans l'application) sont décrites
dans [AUTHORSHIP.md](AUTHORSHIP.md). Les composants tiers (modèles, voix, bibliothèques) gardent leurs propres licences.
