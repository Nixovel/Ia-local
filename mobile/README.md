# Lumen mobile

Discuter depuis son téléphone (iPhone ou Android) avec les modèles qui tournent dans Lumen sur l'ordinateur, ou avec
une IA qui tourne dans le téléphone lui-même (moteur de poche, `poche/README.md`) : réponses en direct, réflexion
repliable, photos, historique gardé sur le téléphone, choix du modèle, modes mémoire Rapide ou Économe, et un
assistant qui agit (recherche sur Internet par l'ordinateur, météo, itinéraires, appels, SMS, e-mails, rappels,
minuteurs, agenda, applis : `src/outils.ts`).

© 2026 Nixovel. Tous droits réservés (voir `../LICENSE`).

## Comment ça marche

```
Téléphone (Capacitor : React + module natif « Lien »)
   │  HTTPS, certificat de l'ordinateur épinglé (empreinte SHA-256 lue dans le QR code)
   │  en-tête Authorization: Bearer <jeton de cet appareil>
   ▼
Ordinateur : agent/distant.ts (port 5180, ARRÊTÉ par défaut)
   │  liste blanche, requêtes reconstruites champ par champ, sans outils
   ▼
Moteur de Lumen : /lumen/api/chat · tags · ps · reglages (127.0.0.1)
```

- **Activer** : Lumen → Réglages → « Accès depuis le téléphone ». Rien n'écoute hors de l'ordinateur tant que c'est éteint.
- **Jumeler** : « Jumeler un téléphone » affiche un QR code (code à usage unique, 5 minutes). On le scanne avec
  l'appareil photo du téléphone : il ouvre l'appli (`lumen://jumeler?…`), qui reçoit un jeton propre à ce téléphone.
  Sans appareil photo (simulateur) : « Copier le lien » dans Lumen, puis coller dans l'appli.
- **Jumeler sans le même Wi-Fi (Android)** : « Téléphone, pas le même Wi-Fi » affiche un QR code qui passe par Tor (usage
  unique, 1 heure). Si l'accès par Tor est coupé, Lumen propose de l'activer.
- **Révoquer** : bouton « Révoquer » en face de l'appareil, dans les Réglages de Lumen. Effet immédiat, même au milieu
  d'une réponse ; l'appli revient à l'écran de jumelage.
- **Dehors, sans aucun service tiers** : Réglages de Lumen → « Accès depuis Internet » (désactivé par défaut). Lumen
  demande à la box d'ouvrir le port (UPnP, `agent/distant-upnp.ts`) et lit l'adresse publique auprès d'elle ; sinon,
  IPv6 publique de l'ordinateur, ou adresse/nom indiqué à la main après avoir redirigé le port 5180 dans la box.
  Le jumelage reste réservé au réseau local. L'appli essaie le réseau local d'abord, puis Internet en direct.
- **Dehors, box fermée (Android)** : avec « Accès par Tor » activé dans Lumen, l'appli Android joint l'ordinateur par
  son adresse .onion, grâce à Tor intégré (`Tor.java`, bibliothèque tor-android du Guardian Project) : aucune autre
  appli, rien à ouvrir dans la box. Tor démarre à la première requête .onion (20 à 40 s), puis une à deux secondes par
  aller-retour ; le certificat de l'ordinateur reste épinglé. Jumelage loin de la maison : bouton
  « Téléphone, pas le même Wi-Fi » (`POST /distant/jumelage {"tor": true, "minutes": n}`), qui donne un lien qui porte l'adresse .onion (usage unique, 3 h au plus).

## Fonctions de l'appli

Discussion en flux (réflexion repliable, vitesse en direct), photos (1024 px, seules les 2 dernières renvoyées au
modèle), code coloré avec bouton Copier, régénérer la réponse, modifier sa question, lecture à voix haute (voix du
téléphone, hors ligne), partage, vibrations, consignes pour l'IA, suggestions de départ, historique avec recherche
(index léger, sans photos), glisser depuis le bord pour la liste, bouton retour d'Android.

**Sur le PC, depuis le téléphone** (permission « Agir sur ce PC », donnée sur l'ordinateur ; modèles de l'ordinateur) :
l'assistant crée un site, une appli, un script, lance des commandes, ouvre un programme ou le VPN de Lumen **sur
l'ordinateur**, avec les outils du mode Agent (agent/distant-pc.ts). Chaque action qui change quelque chose s'affiche
sur le téléphone : Accepter, Refuser, ou Tout accepter (pour cette réponse). **Envoyer des fichiers au PC** (bouton
image → « Envoyer des fichiers au PC ») : tout type (photos, vidéos, APK, archives), par morceaux de 3 Mo avec reprise,
rangés dans Téléchargements\Lumen sans être ouverts ; leur chemin s'ajoute au message, pour enchaîner (« installe-le »).

## Sécurité

| Risque | Parade |
|---|---|
| Quelqu'un sur le même Wi-Fi écoute | TLS 1.3 ; le téléphone n'accepte que le certificat dont l'empreinte est dans le QR code |
| Faux serveur (Wi-Fi public, adresse IP réutilisée) | Empreinte différente → connexion refusée par le module natif |
| Téléphone perdu | « Révoquer » dans Lumen ; le jeton est dans le trousseau (iOS) / chiffré par le Keystore (Android) |
| Téléphone qui demande autre chose que discuter | Liste blanche : jamais `/agent/*` (commandes, fichiers, VPN), `/ollama`, `/strata`, fichiers de Vite. Les outils décrits par le téléphone ne sont que du texte pour le modèle ; le seul travail fait par l'ordinateur pour eux est la lecture du web public (désactivable dans Lumen) |
| Actions de l'IA | Appel, SMS, e-mail, agenda, itinéraire : un bouton que l'utilisateur touche lui-même ; jamais de code de service (renvoi d'appel) |
| Agir sur le PC depuis le téléphone | Permission « Agir sur ce PC » par appareil, coupée par défaut, donnée sur l'ordinateur (avec confirmation) ; `/v1/pc/outil` limité aux outils du mode Agent (commandes, fichiers, dossier, ouvrir, VPN ; ni capture d'écran ni AppleScript) ; chaque action qui modifie quelque chose est acceptée sur le téléphone ; `~/.lumen/distant/actions.jsonl` (sans le contenu des fichiers). Fichiers reçus (`/v1/pc/fichier`) : jamais ouverts ni exécutés, nom nettoyé, 8 Go au plus |
| Essais de jetons au hasard | Jeton de 256 bits ; 10 échecs par minute → adresse bloquée 15 min |
| Abus d'un appareil | 60 requêtes par minute, une réponse à la fois, corps ≤ 32 Mo |
| Traçabilité | `~/.lumen/distant/journal.jsonl` : date, adresse, appareil, route, statut, durée, modèle (jamais le texte) |

## Rapidité avec l'ordinateur

Mesuré avec `scripts/banc-jumelage.ts` (vrai serveur d'accès distant sur 127.0.0.1, faux moteur, aller-retour réseau
simulé de 100 ms comme en 4G), puis dans l'appli Android du téléphone virtuel :

- **connexions gardées** : le téléphone (Android et iPhone) garde une connexion chiffrée par ordinateur et la réutilise
  (avant : une connexion TCP + TLS neuve à chaque requête, 2 à 3 allers-retours de plus à chaque message, 150 à 400 ms
  loin de la maison) ; l'ordinateur la garde 75 s (5 s avant) et envoie chaque jeton sans attendre (Nagle coupé) ;
- **préchauffage** : dès que l'appli est reliée (ou qu'un modèle de l'ordinateur est choisi), elle demande son
  chargement (`/v1/prechauffer`) : le premier message n'attend plus le chargement du modèle (des dizaines de secondes
  pour un gros) ;
- **réponse ouverte tout de suite** : l'ordinateur répond en 1 aller-retour, puis envoie un signe de vie toutes les
  2 s tant que le moteur n'a rien produit ; l'appli affiche « <ordinateur> charge le modèle… 12 s » au lieu de trois
  points muets, et la box ou la 4G ne coupent pas la connexion ;
- **photos envoyées une fois** : l'ordinateur garde les photos reçues (48 Mo par téléphone, en mémoire) ; les messages
  suivants, qui renvoient tout l'historique, n'en portent plus que l'empreinte (`ref:<sha256>`). S'il les a oubliées
  (Lumen redémarré), il le dit (409) et l'appli les renvoie, une fois ;
- **photos envoyées en avance** : dès qu'une photo est jointe, elle part vers l'ordinateur (`/v1/images`) pendant qu'on
  écrit la question ; le message ne porte que son empreinte. S'il part avant la fin de l'envoi, il l'attend au lieu de
  la renvoyer ;
- **corps compressés** : au-delà de 4 Ko (long historique, document joint, photos), le téléphone compresse sa requête
  (gzip) ; le base64 des photos y perd son tiers de surpoids ;
- les jetons arrivent sans retard ni regroupement (le délai est celui du réseau : la moitié d'un aller-retour).

Premier mot reçu par le téléphone (faux moteur, banc `--scenarios`) :

| Situation | 4G (80 ms, 8 Mbit/s) | 4G faible (250 ms, 1,5 Mbit/s) |
| --- | --- | --- |
| message court, connexion gardée | 97 ms | 267 ms |
| photo de 300 Ko jointe : envoyée avec le message, sans compression | 509 ms | 2 459 ms |
| la même, compressée | 420 ms | 1 938 ms |
| la même, envoyée en avance pendant l'écriture | 98 ms | 271 ms |
| message suivant, historique avec 2 photos (leurs empreintes au lieu de 817 Ko) | 97 ms | 272 ms |
| document joint de 60 Ko (texte), sans / avec compression | 160 / 121 ms | 603 / 392 ms |

**Gros modèles** (moteur de Lumen sur le Mac 32 Go, aller-retour simulé de 100 ms, consignes et outils de l'appli :
~2 200 jetons à lire avant le premier mot). Le jumelage n'ajoute qu'un aller-retour (en-têtes en ~110 ms) ; le reste
est la lecture des consignes par le moteur. Le préchauffage les fait lire dès que l'appli est ouverte, avec le même
réglage de réflexion que les messages (chez Qwen3.8 il s'écrit dans les consignes : sinon le moteur ne reprend rien) :

| Premier mot du premier message | Qwen3.8 27B | Qwen3.8 Flash-Next (Q2) |
| --- | --- | --- |
| sans préchauffage (modèle à charger, consignes à lire) | 42,6 s | ~17 s (estimé : chargement 5 s + lecture 12 s) |
| préchauffé, message envoyé 10 s après l'ouverture | 31,1 s | — |
| préchauffé, message envoyé 20 s après | — | 1,5 s |
| préchauffé, message envoyé 45 s après | 5,7 s | — |
| messages suivants (consignes reprises par le moteur) | 1,5 à 2 s | 1,5 à 3 s |

Lumen garde ensuite le modèle 30 min sans message (puis il faut le recharger et relire les consignes).

**Changement de réseau** (Wi-Fi de la maison quitté pour la 4G, ou retour) :

- Android prévient l'appli (suivi du réseau dans `LienPlugin.java`) : elle cherche aussitôt l'ordinateur sur toutes ses
  adresses, avant le prochain message ; au retour à la maison, elle repasse par le Wi-Fi, plus rapide que la box ;
- sans prévenance (iPhone, ou réseau qui se tait), une adresse qui ne répond plus est abandonnée au bout de 8 s (plus le
  temps d'envoi du corps) au lieu du délai de la discussion (15 min) ; l'appli cherche l'ordinateur ailleurs et refait la
  demande d'elle-même, une fois : pas de « Réessayez ».

Mesuré dans le téléphone virtuel Android, avec deux adresses de l'ordinateur et l'adresse en service coupée net (plus
rien ne revient, comme un Wi-Fi quitté) : message suivant reçu en 8,2 s sans erreur ; avec le Wi-Fi coupé en même
temps (changement signalé par Android) : premier mot en 43 ms. Bascules répétées Wi-Fi ↔ 4G : 43 à 108 ms.

Loin de la maison : l'ordinateur doit rester joignable (« Accès depuis Internet » dans Lumen : port ouvert par la box en
UPnP, ou IPv6). Un ordinateur lui-même hors de chez vous (4G, Wi-Fi public) n'est en général pas joignable sans service
tiers de relais, que Lumen n'utilise pas.

## Construire et lancer

Prérequis : Node 20+, Xcode (iOS), Android SDK + JDK 21 (Android). Les dépendances sont celles de Capacitor 8
(MIT), React et Vite ; tout le reste (module natif, Markdown, icônes, QR code, certificat) est écrit pour Lumen.

```bash
npm install
npm run build          # appli web dans dist/
npx cap sync           # copie dans ios/ et android/ (iOS : CocoaPods, LANG=fr_FR.UTF-8)
```

- **iPhone** : ouvrir `ios/App/App.xcworkspace` dans Xcode, choisir l'iPhone (ou un simulateur), Lancer.
- **Android** : `cd android && JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home ./gradlew --offline assembleRelease`
  donne `app/build/outputs/apk/release/app-release.apk`, signé avec la clé de développement de ce Mac
  (`~/.android/debug.keystore`) : à copier sur le téléphone et à installer (autoriser l'installation depuis cette
  source). Gradle compile aussi le moteur de poche (`poche/android/`, NDK 27 et CMake du SDK, sans téléchargement) :
  arm64, ARMv8.2 avec dotprod et f16 (Cortex-A55 et plus récents), pages de 16 Ko acceptées.
  La plateforme visée est celle installée sur ce Mac (`android-37.0`, voir `android/variables.gradle`).
- **Images, PDF et fichiers** : un document joint (PDF, texte, CSV) est lu dans l'appli et son texte accompagne la
  question ; une image envoyée à un modèle qui ne voit pas lui est décrite par l'appli (texte lu par Vision sur
  l'iPhone, ou par le modèle de l'ordinateur qui voit ; formes et couleurs comptées) ; un modèle qui voit reçoit en
  plus le comptage exact des formes. Outils `creer_pdf` et `creer_fichier` : le document est fait dans l'appli, un
  bouton l'ouvre ou le partage (lecteur de PDF, Fichiers, Drive, impression).
- **Modèles sur Android** : rangés dans la mémoire interne de l'appli (lecture directe : le stockage `Android/data`
  passe par FUSE, des dizaines de fois plus lent pour un modèle lu en mmap). On en met un par « Modèles → Ajouter un
  fichier GGUF du téléphone », ou en le copiant depuis l'ordinateur jumelé (« À copier depuis … » : copie chiffrée, à
  la maison, reprise après coupure). Sans ordinateur, l'appli marche seule (« Utiliser l'IA du téléphone »).
  Mesure dans un téléphone virtuel arm64 à 4 cœurs (Android 17, Mac M) : Qwen3.5 0.8B à 85 jetons/s, appli à 0,8 Go.

Développement de l'interface dans un navigateur : `npm run dev` (http://127.0.0.1:5190) ; les requêtes passent par
le relais `/pc` de `vite.config.ts` vers l'accès distant de cet ordinateur.

## Fichiers

| Fichier | Rôle |
|---|---|
| `src/App.tsx` | Écrans : jumelage, discussion, tiroir des discussions, modèles, réglages |
| `src/pc.ts` | Lien de jumelage, adresses (réseau local → Internet direct), état, modèles, discussion en flux |
| `src/lien.ts` | Pont vers le module natif (requêtes épinglées, secrets, lien d'ouverture) |
| `src/stockage.ts` | Historique (IndexedDB du téléphone), photos réduites à 1024 px |
| `src/texte.tsx` | Markdown sans bibliothèque, icônes, noms lisibles des modèles |
| `src/outils.ts` | Outils de l'assistant : définitions pour le modèle, exécution (web par l'ordinateur, actions sur le téléphone) |
| `src/poche/` | IA du téléphone : pont du module « Moteur », gabarit et analyse (portage du moteur du Mac), banc d'essai |
| `poche/` | Moteur de poche : C sur ggml (`moteur/ggml`), module iOS, construction |
| `ios/App/App/LienPlugin.swift` | Module natif iOS : URLSession + épinglage, trousseau, liens `lumen://` |
| `android/app/src/main/java/fr/nixovel/lumen/LienPlugin.java` | Module natif Android : HttpsURLConnection + épinglage, Keystore, liens `lumen://` |
| `android/app/src/main/java/fr/nixovel/lumen/MoteurPlugin.java`, `Poche.java` | Module « Moteur » Android : moteur de poche (JNI), import d'un GGUF, copie depuis l'ordinateur |
| `poche/android/` | Pont JNI du moteur (`poche_jni.c`) et sa construction CMake, appelée par Gradle |
| `src/superviseur.ts` | Aides des petits modèles : faits calculés (dates, ordre, suites, arnaques), relances, actions de secours |
| `src/regard.ts` | Ce que l'appli voit d'une image : texte lu remis en lignes, formes nettes comptées (couleur, sorte, place), graphiques en barres, flèches |
| `src/pieces.ts` | Pièces jointes : texte des documents (PDF, texte, CSV), images décrites pour un modèle qui ne voit pas, comptage des formes pour un modèle qui voit |
| `src/pdf.ts` | PDF sans bibliothèque : lecture du texte (FlateDecode, flux d'objets, ToUnicode, WinAnsi, MacRoman) et création A4 depuis du Markdown |
| `../agent/distant.ts` | Côté ordinateur : serveur HTTPS, jumelage, liste blanche, limites, journal, modèles à copier sur le téléphone |
| `../agent/distant-certificat.ts`, `../agent/distant-qr.ts`, `../agent/distant-upnp.ts` | Certificat auto-signé, QR code (versions 1 à 20), UPnP de la box, sans bibliothèque |
| `../src/components/AccesDistant.tsx` | Section des Réglages de Lumen |
