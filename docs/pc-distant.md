# Se servir d'un PC comme serveur (« PC distant »)

Le Lumen d'un ordinateur (un Mac, par exemple) peut utiliser les modèles du Lumen d'un autre ordinateur (le PC à la
carte graphique) comme s'ils étaient chez lui, à la maison comme dehors. Aucun compte, aucun service tiers : le Mac parle
directement à l'accès distant du PC (`agent/distant.ts`), celui de l'appli du téléphone.

Code : `agent/pc-distant.ts` (le Mac), `agent/distant.ts` (le PC), `src/components/PcDistant.tsx` (interface),
banc d'essai `scripts/banc-pc-distant.ts`.

## Ce que le Mac peut faire

- voir les modèles du PC dans le sélecteur, sous le nom « PC · … » (groupe « Sur le PC distant ») ;
- discuter avec eux, en flux, images comprises. En mode Agent, Web ou Labo, les **outils restent ceux du Mac** : le PC
  ne fait que générer le texte, les commandes et les fichiers sont ceux du Mac ;
- changer de modèle à distance : choisir, **charger**, **décharger**, **préchauffer** (page Modèles → onglet « PC
  distant ») et voir lequel est chargé (aussi dans la barre latérale) ;
- voir l'état du PC : modèles chargés, mémoire, carte graphique (VRAM, activité), mode mémoire du moteur ;
- télécharger et supprimer des modèles sur le PC **seulement si le PC le permet à ce Mac** (permission coupée par
  défaut, à donner sur le PC).

Jamais : les commandes, les fichiers ni le VPN du PC (`/agent/*`), sa bibliothèque complète, ses réglages.

## Jumeler le Mac (à la maison)

1. Sur le PC : Réglages → « Accès depuis le téléphone » → activer, puis **Jumeler un ordinateur**. Le PC affiche son
   adresse, un code (12 signes, valable 5 minutes, à usage unique) et l'empreinte de son certificat.
   La première fois que l'accès distant écoute sur le réseau, **Windows demande s'il faut laisser Node.js recevoir des
   connexions** (pare-feu) : il faut l'accepter (droits administrateur), au moins pour les réseaux privés, sinon le Mac
   ne voit pas le PC, même à la maison.
2. Sur le Mac, sur le même réseau : Réglages → **PC distant** →
   - « Coller le lien » : le lien `lumen://jumeler?…` copié sur le PC (le plus simple si vous pouvez le faire passer
     d'un ordinateur à l'autre) ;
   - ou « Saisir à la main » : l'adresse, le code, et les 24 chiffres de l'empreinte (6 groupes).
3. Le Mac vérifie l'empreinte du certificat **avant d'envoyer quoi que ce soit**, puis échange le code contre un jeton
   propre à ce Mac. Le PC le liste parmi ses appareils (« Mac »), révocable à tout moment.

Le jumelage est refusé depuis Internet : il se fait toujours à la maison.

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

Le PC doit rester allumé, sans veille, Lumen ouvert.

Risques d'un port ouvert sur Internet : le PC devient visible et sera sondé par des robots. Seuls les appareils déjà
jumelés passent (jeton de 256 bits par appareil, HTTPS au certificat épinglé), le jumelage reste réservé au réseau
local, chaque adresse est bloquée après des échecs répétés, et toutes les adresses Internet ensemble au-delà de 300
échecs en 10 minutes. Reste le risque d'une faille dans Node.js ou dans Lumen lui-même, et d'un jeton volé avec le Mac :
révoquez le Mac sur le PC s'il est perdu. Avec la permission « télécharger et supprimer », un Mac volé pourrait remplir
ou vider le disque des modèles : laissez-la coupée si vous n'en avez pas besoin.

## Fichiers

- Mac : `~/.lumen/pc-distant/pc.json` (droits 600) — jeton, empreinte épinglée, adresses du PC.
- PC : `~/.lumen/distant/etat.json` — appareils (empreinte du jeton seulement), permission « gestion » par appareil.
- `LUMEN_ETAT_DIR` déplace les deux (essais).
