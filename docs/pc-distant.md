# Se servir d'un PC comme serveur (« PC distant »)

Le Lumen d'un ordinateur (un Mac, par exemple) peut utiliser les modèles du Lumen d'un autre ordinateur (le PC à la
carte graphique) comme s'ils étaient chez lui, à la maison comme dehors. Aucun compte, aucun service tiers : le Mac parle
directement à l'accès distant du PC (`agent/distant.ts`), celui de l'appli du téléphone.

Code : `agent/pc-distant.ts` (le Mac), `agent/distant.ts` (le PC), `src/components/PcDistant.tsx` (interface),
banc d'essai `scripts/banc-pc-distant.ts` ; test de la chaîne entière, sans modèle : `node scripts/test-mac-pc.mjs`.

## Ce que le Mac peut faire

- voir les modèles du PC dans le sélecteur, sous le nom « PC · … » (groupe « Sur le PC distant ») ;
  ceux que le PC fait tourner avec Strata (modèles géants, « strata/… » chez lui) y sont aussi, sous
  « lumen/strata-… » : le téléphone et le Mac s'en servent comme des autres, sans mise à jour ;
- discuter avec eux, en flux, images comprises. En mode Agent, Web ou Labo, les **outils restent ceux du Mac** : le PC
  ne fait que réfléchir, les commandes, les fichiers, le labo et les captures d'écran sont ceux du Mac. Une longue séance
  passe entière (gros fichiers écrits, nombreuses captures, jusqu'à 64 Mo) ; les limites plus basses du téléphone ne
  valent que pour lui ;
- continuer sur le Mac une conversation commencée sur le PC (synchronisation), et l'inverse : chaque ordinateur garde
  **son** dossier de travail pour cette conversation, et le modèle est prévenu qu'il agit maintenant sur l'autre machine
  (les fichiers déjà créés restent où ils sont). Un dossier de travail qui n'existe pas ici : la commande est refusée,
  jamais lancée ailleurs ;
- changer de modèle à distance : choisir, **charger**, **décharger**, **préchauffer** (page Modèles → onglet « PC
  distant ») et voir lequel est chargé (aussi dans la barre latérale) ;
- voir l'état du PC : modèles chargés, mémoire, carte graphique (VRAM, activité), mode mémoire du moteur ;
- télécharger et supprimer des modèles sur le PC **seulement si le PC le permet à ce Mac** (permission coupée par
  défaut, à donner sur le PC).

Jamais : les commandes, les fichiers ni le VPN du PC (`/agent/*`), sa bibliothèque complète, ses réglages.

## Jumeler le Mac (à la maison, ou de partout par Tor)

1. Sur le PC : Réglages → « Accès depuis le téléphone » → activer, puis **Jumeler un ordinateur**. Le PC affiche son
   adresse, un code (12 signes, valable 5 minutes, à usage unique) et l'empreinte de son certificat.
   La première fois que l'accès distant écoute sur le réseau, **Windows demande s'il faut laisser Node.js recevoir des
   connexions** (pare-feu) : il faut l'accepter (droits administrateur), au moins pour les réseaux privés, sinon le Mac
   ne voit pas le PC, même à la maison.
2. Sur le Mac, sur le même réseau (ou n'importe où si l'accès par Tor du PC est actif, voir plus bas) : Réglages → **PC distant** →
   - « Coller le lien » : le lien `lumen://jumeler?…` copié sur le PC (le plus simple si vous pouvez le faire passer
     d'un ordinateur à l'autre) ;
   - ou « Saisir à la main » : l'adresse, le code, et les 24 chiffres de l'empreinte (6 groupes).
3. Le Mac vérifie l'empreinte du certificat **avant d'envoyer quoi que ce soit**, puis échange le code contre un jeton
   propre à ce Mac. Le PC le liste parmi ses appareils (« Mac »), révocable à tout moment.

Depuis Internet en direct, le jumelage est refusé. Par Tor, seul le lien « Jumeler un ordinateur » est accepté : il
porte l'adresse .onion du PC, et son code (60 bits) ne sert qu'une fois, 3 h au plus. Le QR code d'un téléphone ne
marche qu'à la maison.

## Dehors (Internet)

Le Mac essaie toutes les adresses connues du PC en cascade (une nouvelle toutes les 300 ms) : le Wi-Fi à la maison,
l'adresse publique dehors. Pour qu'il y ait une adresse publique, il faut, **sur le PC** :

1. activer « Accès depuis Internet, sans service tiers » (Réglages → Accès depuis le téléphone). Lumen demande alors à
   la box d'ouvrir le port 5180 vers le PC (UPnP) et lit l'adresse publique ;
   - sans UPnP : rediriger soi-même le port 5180 (TCP) de la box vers le PC, et indiquer l'adresse publique ou un nom ;
   - en IPv6 : laisser entrer le port 5180 dans le pare-feu de la box ;
   - box sans adresse IPv4 publique (réseau partagé de l'opérateur) : demander une IPv4 publique, ou passer par l'IPv6 ;
2. dans le pare-feu de Windows, la règle de Node.js doit couvrir le profil du réseau de la box (« Privé » en général) ;
3. ouvrir le Mac une fois à la maison après ce réglage : il apprend les adresses publiques du PC. Ou les ajouter à la main
   sur le Mac (Réglages → PC distant → « Ajouter » : nom ou IP publique, suivi de `:port` si la box redirige un autre
   port).

Le PC doit rester allumé, sans veille, Lumen ouvert (voir ci-dessous).

## Le PC en serveur, sans personne devant

Sur le PC, Réglages → Accès depuis le téléphone (code : `agent/veille.ts`, `agent/demarrage.ts`, `bureau/windows/Lumen.cs` ;
banc d'essai `scripts/banc-serveur.ts`) :

- **Empêcher la mise en veille tant que l'accès est ouvert** (active par défaut, sans effet tant que l'accès est
  arrêté). Un petit processus (`powershell.exe`, ou `caffeinate -i` sur un Mac) demande « système requis »
  (`SetThreadExecutionState`) ; la demande est rendue dès que l'accès se ferme ou que Lumen s'arrête, même brutalement.
  Aucun réglage d'alimentation n'est changé, aucun droit d'administrateur : l'écran s'éteint toujours, et le PC s'endort
  quand on le demande (menu, bouton, capot fermé). Vérifier : `powercfg /requests` dans un terminal administrateur
  (rubrique SYSTEM : `powershell.exe`).
- **Démarrer Lumen avec Windows** (coupée par défaut) : un raccourci « Lumen » dans le dossier Démarrage de l'utilisateur
  (`shell:startup`) lance `Lumen.exe --arriere-plan` à l'ouverture de session (serveur sans fenêtre, icône près de
  l'horloge). La couper retire le raccourci. Même option que « Démarrer avec Windows » du menu de l'icône.
  **La session doit s'ouvrir** : après une coupure de courant, Windows attend sur l'écran de connexion. Pour un PC
  serveur, à régler soi-même : connexion automatique (ou, pour les mises à jour, « Utiliser mes informations de
  connexion pour terminer automatiquement la configuration après une mise à jour »), et dans le BIOS/UEFI, redémarrage
  après une coupure de courant (« Restore on AC power loss »).
- **Relance du serveur** : ouvert par l'application de bureau (`Lumen.exe`, raccourci « Lumen »), le serveur ne dépend
  d'aucune fenêtre, et s'il s'arrête de lui-même pendant que l'accès est activé, il est relancé (10 s après, 5 fois en
  15 min au plus). Ouvert par la commande `lumen` dans un terminal, fermer ce terminal coupe l'accès, et rien ne le
  relance : la page Réglages le signale.

## Dehors sans toucher à la box : Tor

Si la box ne peut pas être réglée (pas ses codes, routeur géré par quelqu'un d'autre) ou si l'opérateur partage son
adresse IPv4 (le PC reçoit une adresse 100.64.x.x), ouvrir un port ne sert à rien. L'accès par Tor passe quand même :
c'est le PC qui se connecte au réseau Tor, comme pour une page web, et il y publie une adresse `….onion` qui mène à lui.
Rien n'est ouvert dans la box, aucun compte, aucun service d'entreprise au milieu.

1. Installer Tor (une fois) :
   - PC Windows : le « Tor Expert Bundle » de torproject.org, décompressé dans `%LOCALAPPDATA%\Lumen\tor` (le programme
     se retrouve dans `%LOCALAPPDATA%\Lumen\tor\tor\tor.exe`). Autre emplacement : variable `LUMEN_TOR` ;
   - Mac : `brew install tor` (le Mac en a besoin pour joindre le PC par Tor) ;
2. sur le PC : Réglages → Accès depuis le téléphone → **Accès par Tor, sans toucher à la box**. Lumen lance tor, crée
   l'adresse .onion (gardée d'une fois à l'autre) et l'affiche ;
3. ouvrir le Mac une fois à la maison après ce réglage : il apprend l'adresse .onion du PC. Dehors, il l'essaie en
   dernier, après les adresses directes, et lance alors son propre tor (arrêté après 30 min sans usage).

Vitesse : la toute première connexion prend 10 à 60 s (tor rejoint son réseau, puis trouve le PC), ensuite une à deux
secondes de plus avant le premier mot ; le texte arrive ensuite au même rythme. Sur le Mac, l'état du PC distant
affiche « En ligne par Tor ».

Sécurité : en plus du chiffrement de Tor, c'est le même HTTPS au certificat épinglé et le même jeton par appareil.
Tout ce qui arrive par Tor compte comme Internet : jamais de copie de modèle, jamais de jumelage avec le QR code
ordinaire d'un téléphone (permis : le lien d'un ordinateur, et le QR code « Téléphone, pas le même Wi-Fi »). L'adresse .onion ne
se devine pas, mais ses clés (`~/.lumen/distant/tor/service`, droits 700) sont à garder comme le jeton. Tous les
clients Tor partagent une même adresse vue par le PC (« tor ») : 10 essais refusés en une minute bloquent Tor 15 min
pour tout le monde. L'appli Android passe aussi par Tor (intégré) ; l'appli iPhone, non.

Banc d'essai, sur le vrai réseau Tor : `node --import ./scripts/ts-ext.mjs scripts/banc-tor.ts`.

Risques d'un port ouvert sur Internet : le PC devient visible et sera sondé par des robots. Seuls les appareils déjà
jumelés passent (jeton de 256 bits par appareil, HTTPS au certificat épinglé), le jumelage reste réservé au réseau
local (et à Tor, avec un code créé pour), chaque adresse est bloquée après des échecs répétés, et toutes les adresses Internet ensemble au-delà de 300
échecs en 10 minutes. Reste le risque d'une faille dans Node.js ou dans Lumen lui-même, et d'un jeton volé avec le Mac :
révoquez le Mac sur le PC s'il est perdu. Avec la permission « télécharger et supprimer », un Mac volé pourrait remplir
ou vider le disque des modèles : laissez-la coupée si vous n'en avez pas besoin.

## Fichiers

- Mac : `~/.lumen/pc-distant/pc.json` (droits 600) — jeton, empreinte épinglée, adresses du PC.
- PC : `~/.lumen/distant/etat.json` — appareils (empreinte du jeton seulement), permission « gestion » par appareil.
- `LUMEN_ETAT_DIR` déplace les deux (essais).
