# Lumen pour Windows, en application de bureau

> © 2026 Nixovel, tous droits réservés — voir [LICENSE](../../LICENSE).

`Lumen.cs` fait de Lumen une vraie application Windows, sans fenêtre PowerShell :

- **sa propre fenêtre** : Microsoft Edge en mode application (`--app=http://127.0.0.1:4173`, profil à part dans
  `%LOCALAPPDATA%\Lumen\fenetre`), avec son bouton et l'icône de Lumen dans la barre des tâches. Sans Edge : Chrome de
  la même façon (profil `fenetre-chrome`), sinon le navigateur par défaut ;
- **aucune console** : le serveur (`node … vite.js preview`, le même que la commande `lumen`) est lancé caché s'il ne
  répond pas déjà ; sa sortie va dans `%LOCALAPPDATA%\Lumen\lumen.log` ;
- **une icône près de l'horloge** : « Ouvrir Lumen » (aussi au double-clic), « Ouvrir dans le navigateur »,
  « Démarrer avec Windows » (serveur seul à l'ouverture de session, `Lumen.exe --arriere-plan`), « Quitter Lumen »
  (ferme la fenêtre, arrête le serveur et le moteur qu'il a lancé : `taskkill /T`, puis `/F`). « Démarrer avec
  Windows » est la même option que « Démarrer Lumen avec Windows » des Réglages (Accès depuis le téléphone,
  `agent/demarrage.ts`, raccourci `Lumen.lnk` du dossier Démarrage) : cochée si la valeur `Lumen` de
  `HKCU\…\Run` ou ce raccourci existe, décocher retire les deux ;
- **le serveur relancé** : s'il s'arrête de lui-même (plantage, processus tué, sans « Quitter Lumen ») alors que
  l'accès distant est activé (`"actif": true` dans `~\.lumen\distant\etat.json`, ou `LUMEN_ETAT_DIR`), il est relancé
  10 s plus tard, 5 fois en 15 min au plus (une relance ratée compte aussi), puis une bulle le dit. Chaque décision
  est écrite dans `lumen.log`, qui n'est pas refait à une relance (la fin du précédent dit pourquoi il s'est arrêté).
  Le serveur reçoit `LUMEN_BUREAU` (chemin de `Lumen.exe`) : la page Réglages sait qu'il est suivi ;
- **une seule instance** : relancer Lumen ramène la fenêtre déjà ouverte au premier plan ;
- pendant le démarrage du serveur (30 s au plus), « Lumen démarre… » ; s'il ne répond pas, un message donne le
  chemin du journal.

Les notifications « réponse prête » viennent de la page elle-même (API Notification), qu'Edge affiche comme des
notifications de Windows.

## Compilation

`install.ps1` (étape « Application de bureau et raccourcis ») compile `Lumen.cs` avec le compilateur C# du .NET
Framework 4 livré avec Windows 10 et 11 (`%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`, sinon `Framework`).
Rien n'est téléchargé. Ce compilateur ne connaît que **C# 5** : pas de `$"…"`, `?.`, `nameof`, membres `=>`,
`using static`, `out var`, initialiseurs de propriétés automatiques.

```
csc.exe /nologo /target:winexe /optimize+ /codepage:65001 /utf8output /out:Lumen.exe ^
        /reference:System.Windows.Forms.dll /reference:System.Drawing.dll Lumen.cs
Lumen.exe --ecrire-icone Lumen.ico                     (icône dessinée par le programme : 16 à 256 px)
csc.exe … /win32icon:Lumen.ico …                       (deuxième passe : l'icône intégrée à Lumen.exe)
```

L'installateur écrit aussi `Lumen.ini` (`app=` dossier de Lumen, `node=` dossier de node.exe, les mêmes que
`lumen.ps1` ; `port=`, facultatif, change le port du serveur, 4173 par défaut : une instance à part par port, pour un
second Lumen ou des essais à côté de celui qui tourne) et fait pointer les raccourcis « Lumen » du Bureau et du menu Démarrer vers `Lumen.exe`. Sans
compilateur, ou si la compilation échoue, les raccourcis gardent l'ancien lanceur. La commande `lumen` (et `lumen
doctor|modele|update`) ne change pas. Si `Lumen.exe` tourne pendant une mise à jour, il est renommé
(`Lumen.exe.ancien-…`, effacé à l'installation suivante) et le nouveau sert dès le prochain lancement.

## À vérifier sur un vrai PC Windows

Déjà essayé dans la machine virtuelle Windows 11 ARM64 du labo (.NET Framework 4.8.1), avec un faux serveur puis avec
le vrai `vite preview` : compilation (`csc` C# 5, aucun avertissement), icône (.ico lu par Windows en 16 à 256 px),
lancement sans console, arbre cmd → node → moteur, journal, fenêtre Edge et son icône dans la barre des tâches,
instance unique (fenêtre ramenée, restaurée si réduite, rouverte si fermée), serveur orphelin repris après un arrêt
brutal, « Démarrer avec Windows », `--arriere-plan`, « Quitter Lumen » (tout l'arbre arrêté, port libéré), message
quand le serveur n'est pas le sien, message d'échec et ouverture du journal, étape d'`install.ps1` sous Windows
PowerShell 5.1 (à blanc, installation, réinstallation pendant que Lumen tourne) dans un dossier
`Lumen d'Hélène`.

Reste à voir sur un PC x64 réel, après une installation complète (`irm … | iex` puis `lumen update`) :

1. Raccourci du Bureau → Lumen s'ouvre dans sa fenêtre, aucune fenêtre PowerShell ; icône près de l'horloge (sous
   « ^ » au début : Paramètres → Personnalisation → Barre des tâches → Autres icônes pour l'afficher).
2. Bouton de la fenêtre dans la barre des tâches : icône de Lumen, séparé d'Edge ; épingler la fenêtre, puis la rouvrir
   par l'épingle.
3. Choisir un modèle et discuter : le moteur Python démarre sans console visible.
4. « Quitter Lumen » pendant une réponse : plus aucun `node.exe` ni `python.exe` de Lumen (Gestionnaire des tâches),
   mémoire rendue.
5. « Démarrer avec Windows » coché, fermer la session et la rouvrir : serveur prêt, pas de fenêtre ; double-clic sur
   l'icône : la fenêtre s'ouvre tout de suite.
6. Notifications « réponse prête » dans la fenêtre d'Edge (autorisation demandée une fois pour ce profil).
7. Affichage à 125 % et 150 % : icône nette près de l'horloge, menu lisible.
8. Antivirus (Defender ou autre) : rien ne bloque un `Lumen.exe` compilé sur place.
9. `lumen` dans un terminal pendant que l'application tourne : ouvre Lumen dans un onglet, sans second serveur ; et
   l'inverse (Lumen lancé par `lumen`, puis « Quitter Lumen » : le serveur du terminal continue, et l'application le dit).

Relance du serveur, déjà essayée sur un PC x64 avec un `Lumen.exe` d'essai (`port=4177`, état et dossier Démarrage à
part) : serveur tué → relancé en 12 s, journal gardé ; relance ratée (page absente) → réessayée 10 s plus tard ;
6ᵉ arrêt en 15 min → plus de relance ; accès distant coupé → pas de relance. Reste à voir : la case du menu de l'icône
décochée alors que le raccourci des Réglages existe (les deux retirés), et « Quitter Lumen » pendant l'attente d'une
relance (rien ne repart).
