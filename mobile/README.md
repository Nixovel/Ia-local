# Lumen mobile

Discuter depuis son téléphone (iPhone ou Android) avec les modèles qui tournent dans Lumen sur l'ordinateur :
réponses en direct, réflexion repliable, photos (prises ou choisies), historique gardé sur le téléphone, choix du
modèle, mode mémoire Rapide ou Économe, état de l'ordinateur.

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
- **Révoquer** : bouton « Révoquer » en face de l'appareil, dans les Réglages de Lumen. Effet immédiat, même au milieu
  d'une réponse ; l'appli revient à l'écran de jumelage.
- **Dehors, sans aucun service tiers** : Réglages de Lumen → « Accès depuis Internet » (désactivé par défaut). Lumen
  demande à la box d'ouvrir le port (UPnP, `agent/distant-upnp.ts`) et lit l'adresse publique auprès d'elle ; sinon,
  IPv6 publique de l'ordinateur, ou adresse/nom indiqué à la main après avoir redirigé le port 5180 dans la box.
  Le jumelage reste réservé au réseau local. L'appli essaie le réseau local d'abord, puis Internet en direct.

## Fonctions de l'appli

Discussion en flux (réflexion repliable, vitesse en direct), photos (1024 px, seules les 2 dernières renvoyées au
modèle), code coloré avec bouton Copier, régénérer la réponse, modifier sa question, lecture à voix haute (voix du
téléphone, hors ligne), partage, vibrations, consignes pour l'IA, suggestions de départ, historique avec recherche
(index léger, sans photos), glisser depuis le bord pour la liste, bouton retour d'Android.

## Sécurité

| Risque | Parade |
|---|---|
| Quelqu'un sur le même Wi-Fi écoute | TLS 1.3 ; le téléphone n'accepte que le certificat dont l'empreinte est dans le QR code |
| Faux serveur (Wi-Fi public, adresse IP réutilisée) | Empreinte différente → connexion refusée par le module natif |
| Téléphone perdu | « Révoquer » dans Lumen ; le jeton est dans le trousseau (iOS) / chiffré par le Keystore (Android) |
| Téléphone qui demande autre chose que discuter | Liste blanche : jamais `/agent/*` (commandes, fichiers, VPN), `/ollama`, `/strata`, fichiers de Vite ; outils retirés |
| Essais de jetons au hasard | Jeton de 256 bits ; 10 échecs par minute → adresse bloquée 15 min |
| Abus d'un appareil | 60 requêtes par minute, une réponse à la fois, corps ≤ 32 Mo |
| Traçabilité | `~/.lumen/distant/journal.jsonl` : date, adresse, appareil, route, statut, durée, modèle (jamais le texte) |

## Construire et lancer

Prérequis : Node 20+, Xcode (iOS), Android SDK + JDK 21 (Android). Les dépendances sont celles de Capacitor 8
(MIT), React et Vite ; tout le reste (module natif, Markdown, icônes, QR code, certificat) est écrit pour Lumen.

```bash
npm install
npm run build          # appli web dans dist/
npx cap sync           # copie dans ios/ et android/ (iOS : CocoaPods, LANG=fr_FR.UTF-8)
```

- **iPhone** : ouvrir `ios/App/App.xcworkspace` dans Xcode, choisir l'iPhone (ou un simulateur), Lancer.
- **Android** : `cd android && JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home ./gradlew assembleDebug`,
  puis installer `app/build/outputs/apk/debug/app-debug.apk` (`adb install -r …`).
  La plateforme visée est celle installée sur ce Mac (`android-37.0`, voir `android/variables.gradle`).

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
| `ios/App/App/LienPlugin.swift` | Module natif iOS : URLSession + épinglage, trousseau, liens `lumen://` |
| `android/app/src/main/java/fr/nixovel/lumen/LienPlugin.java` | Module natif Android : HttpsURLConnection + épinglage, Keystore, liens `lumen://` |
| `../agent/distant.ts` | Côté ordinateur : serveur HTTPS, jumelage, liste blanche, limites, journal |
| `../agent/distant-certificat.ts`, `../agent/distant-qr.ts`, `../agent/distant-upnp.ts` | Certificat auto-signé, QR code (versions 1 à 20), UPnP de la box, sans bibliothèque |
| `../src/components/AccesDistant.tsx` | Section des Réglages de Lumen |
