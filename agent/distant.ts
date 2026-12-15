// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Accès depuis le téléphone (appli « Lumen mobile », dossier mobile/) : discuter avec les modèles du moteur de Lumen
 * depuis un iPhone ou un Android, à la maison (même Wi-Fi) ou dehors (Internet, en direct). Aucun service tiers.
 *
 * ARRÊTÉ PAR DÉFAUT. Il s'active dans Réglages → « Accès depuis le téléphone » (src/components/AccesDistant.tsx).
 *
 * Un serveur HTTPS à part (port 5180 par défaut, toutes les interfaces), distinct du serveur de Lumen (qui reste sur
 * 127.0.0.1:5173) :
 *  - TLS avec un certificat propre à ce Mac (agent/distant-certificat.ts), épinglé par le téléphone : l'empreinte
 *    SHA-256 voyage dans le QR code, lu sur l'écran du Mac ;
 *  - jumelage : QR code (agent/distant-qr.ts) avec un code à usage unique valable 5 min, échangé contre un jeton propre
 *    à l'appareil (256 bits). Le Mac n'en garde que l'empreinte SHA-256. Révocation immédiate : les réponses en cours
 *    de cet appareil sont coupées ;
 *  - LISTE BLANCHE : seules les routes ci-dessous existent. Elles relaient vers le moteur de Lumen (/lumen/api/…, sur
 *    127.0.0.1) des requêtes reconstruites champ par champ. Tout le reste est refusé (404) : jamais /agent/* (commandes,
 *    fichiers, VPN), jamais les fichiers servis par Vite, et pour le moteur ni pull, ni delete, ni
 *    bibliotheque (seule la progression des téléchargements est lue). Outils de l'assistant : le téléphone décrit ses
 *    outils au modèle (du texte, rien n'est exécuté ici : appels, rappels, itinéraires… se font SUR LE TÉLÉPHONE) ; le
 *    seul travail fait ici pour lui est la lecture du web public (recherche, page, avec les garde-fous d'agent/web.ts),
 *    qui se coupe dans les Réglages. Commandes, fichiers et VPN : seulement par /v1/pc/… (agent/distant-pc.ts), pour
 *    un appareil qui a la permission « pc » (coupée par défaut, donnée sur ce PC), chaque action acceptée d'abord sur
 *    le téléphone et notée dans ~/.lumen/distant/actions.jsonl ; jamais /agent/* lui-même. Fichiers envoyés par le
 *    téléphone (tout type) : rangés dans Téléchargements\Lumen, jamais exécutés. Fichiers lus : seulement les modèles
 *    de la bibliothèque que le téléphone peut faire tourner lui-même (copie en lecture seule, à la maison) ;
 *  - limites : 60 requêtes par minute et par appareil, une réponse à la fois par appareil (la nouvelle remplace
 *    l'ancienne), 10 échecs (jeton ou code faux) par minute et par adresse → adresse bloquée 15 min, corps ≤ 32 Mo ;
 *  - journal des connexions (~/.lumen/distant/journal.jsonl) : date, adresse, appareil, route, statut, durée, modèle.
 *    Jamais le contenu des messages.
 *
 * Accès depuis Internet (deuxième interrupteur, ARRÊTÉ par défaut), sans compte ni service tiers :
 *  - IPv4 : Lumen demande à la box d'ouvrir le port (UPnP, agent/distant-upnp.ts) et lit l'adresse publique auprès
 *    d'elle ; sans UPnP, on redirige le port soi-même dans la box et on indique son adresse publique ou son nom ;
 *  - IPv6 : les adresses publiques de cet ordinateur (le serveur écoute en IPv4 et en IPv6), joignables si le pare-feu
 *    de la box laisse entrer le port ;
 *  - le JUMELAGE reste réservé au réseau local (adresse source privée), sauf par Tor avec un code prévu pour (plus bas) :
 *    depuis Internet en direct, seuls les appareils déjà jumelés passent ; au-delà de 300 échecs en 10 min, toutes les
 *    adresses Internet sont refusées 10 min.
 *
 * Accès par Tor (troisième interrupteur, ARRÊTÉ par défaut), SANS TOUCHER À LA BOX (box sans code, IPv4 partagée de
 * l'opérateur) : un service .onion (agent/tor.ts) mène à un second écouteur HTTPS, sur 127.0.0.1 seulement, que seul
 * tor dessert. Tout ce qui arrive par lui vaut « Internet » (adresse « tor ») : jamais de copie de modèle ni de
 * jumelage par le QR code ordinaire, mêmes jetons, mêmes limites (les échecs de tous les clients Tor comptent ensemble).
 * Exceptions : le jumelage d'un ORDINATEUR, et celui d'un TÉLÉPHONE dont le code a été créé pour Tor ({"tor": true} :
 * l'appli Android a Tor intégré), leur lien portant l'adresse .onion (code à usage unique, 3 h au plus ; 10 échecs en
 * une minute bloquent Tor 15 min) : on jumelle ainsi le Mac ou le téléphone loin de la maison. Les clés du service
 * (donc son adresse, stable) restent dans ~/.lumen/distant/tor/service (droits 700).
 *
 * Routes du téléphone (HTTPS, en-tête Authorization: Bearer <jeton>, sauf le jumelage) :
 *   POST /v1/jumeler {"code", "nom", "plateforme"}  → 200 {"jeton", "appareil": {id, nom}, "pc"}
 *   GET  /v1/etat                                   → 200 {"pc", "appareil", "adresses", "memoire", "charges"}
 *   POST /v1/oublier                                → 200 {} : l'appareil se retire lui-même (« Oublier ce PC »)
 *   GET  /lumen/api/tags                            → modèles de discussion du moteur de Lumen, puis ceux de Strata s'il est
 *                                                     installé ici (modèles géants), nommés « lumen/strata-<id> » : chat,
 *                                                     ps, show, generate et prechauffer les acceptent comme les autres
 *   GET  /lumen/api/ps                              → modèles chargés
 *   POST /lumen/api/chat                            → discussion en flux NDJSON (images et outils du téléphone compris) ;
 *                                                     réponse ouverte tout de suite, { lumen_attente, chargement } toutes
 *                                                     les 2 s tant que le moteur n'a rien envoyé, erreurs en ligne { error }
 *   POST /v1/prechauffer {"model", "messages"?, "tools"?, "think"?} → 202 : le modèle se charge en arrière-plan et lit
 *                                                     les consignes (system) et les outils du téléphone, avant le
 *                                                     premier message
 *   POST /v1/images {"images": [base64]}            → 200 {"refs"} : photos envoyées dès qu'elles sont jointes, pendant
 *                                                     qu'on écrit ; le message ne porte ensuite que « ref:<empreinte> »
 *   GET  /lumen/api/reglages, POST {"memoire"}      → mode mémoire « auto », « rapide » ou « econome » (appliqué à chaud)
 *   GET  /lumen/api/telechargements                 → progression des téléchargements, en lecture seule
 *   POST /v1/web/recherche {"question", "max", "ville", "meteo"} → {"ok", "output", "resultats"} (si permis)
 *   POST /v1/web/page {"url"}                       → {"ok", "url", "titre", "output"} : pages publiques seulement
 *   GET  /v1/telephone/modeles                      → {"modeles": [{id, nom, fichier, octets, architecture}]} : modèles
 *                                                     de la bibliothèque (~/.lumen/modeles) que le moteur du téléphone
 *                                                     lit (un seul fichier GGUF : qwen35, qwen3, qwen3moe, gemma4)
 *   GET  /v1/telephone/modele?id=…                  → le fichier, en flux (Range : reprise d'une copie coupée). À la
 *                                                     maison seulement (même réseau) : jamais depuis Internet
 *   POST /lumen/api/show {"model"}                  → capacités et gabarit d'un modèle (réglages de la discussion)
 *   POST /lumen/api/generate {"model", "keep_alive"} → charger un modèle sans rien générer ; keep_alive 0 : le
 *                                                     décharger (« changer de modèle » à distance)
 *   POST /lumen/api/pull {"model", "source", …}     → télécharger un modèle (Hugging Face seulement), progression en
 *   DELETE /lumen/api/delete {"model"}                flux ; supprimer un modèle. SEULEMENT pour un appareil qui en a la
 *                                                     permission (« gestion », coupée par défaut, donnée appareil par
 *                                                     appareil dans les Réglages de cet ordinateur) : sinon 403
 *
 * Un autre ORDINATEUR (le Lumen d'un Mac qui se sert de ce PC comme serveur, agent/pc-distant.ts) se jumelle de la même
 * façon, sans QR code : lien copié, ou code plus court à saisir (12 signes sans ambiguïté) et empreinte du certificat
 * lue ici. Mêmes routes, même jeton, mêmes limites (débit plus large : son interface relit l'état toutes les 4 s) ; ses
 * outils (commandes, fichiers) restent les siens, exécutés sur lui : ce PC ne fait que générer le texte.
 *
 * Synchronisation des conversations, projets et fichiers joints avec un ordinateur jumelé (agent/synchro-donnees.ts) :
 *   POST|PUT|GET /v1/synchro/…                      → SEULEMENT pour un ordinateur (jamais un téléphone) qui en a la
 *                                                     permission « synchro » (coupée par défaut ; donnée ici, appareil
 *                                                     par appareil, ou demandée par le Mac au jumelage avec le code d'un
 *                                                     ordinateur) : sinon 403. Retirée : ses requêtes en cours sont coupées
 *
 * Routes de la page Réglages, sur le serveur de Lumen : connexion venue de 127.0.0.1 (adresse de la socket), Host local,
 * Origin exactement celui de Lumen s'il y en a un, en-tête x-lumen-distant obligatoire (ni une page web tierce, ni une
 * autre page servie en local ne peut les lire ni les appeler) :
 *   GET  /distant/etat · POST /distant/activer {"actif"} · POST /distant/internet {"actif", "publique"}
 *   POST /distant/tor {"actif"}                   → service .onion (accès par Tor)
 *   POST /distant/jumelage {"ordinateur"?, "tor"?, "minutes"?} · POST /distant/revoquer {"id"} · POST /distant/web {"actif"}
 *   POST /distant/permission {"id", "gestion"}     → télécharger et supprimer des modèles depuis cet appareil
 *   POST /distant/permission {"id", "synchro"}     → synchroniser les conversations et fichiers avec cet ordinateur
 *   POST /distant/eveil {"actif"}                  → empêcher la mise en veille tant que l'accès écoute (agent/veille.ts)
 *   POST /distant/demarrage {"actif"}              → démarrer Lumen avec Windows (agent/demarrage.ts)
 *
 * Ordinateur serveur, pour un usage loin de lui (le Mac dehors, par Tor) :
 *  - tant que l'accès distant écoute, l'ordinateur ne se met pas en veille tout seul (option « eveil », ACTIVE par
 *    défaut, et sans effet tant que l'accès est arrêté) : demande rendue dès qu'il se ferme ou que Lumen s'arrête ;
 *  - « Démarrer Lumen avec Windows » (COUPÉE par défaut) : raccourci dans le dossier Démarrage de l'utilisateur ;
 *  - lancé par l'application de bureau (Lumen.exe), le serveur est relancé par elle s'il s'arrête de lui-même alors que
 *    l'accès distant est activé (bureau/windows/Lumen.cs) ; LUMEN_BUREAU, donné par Lumen.exe, le dit à la page.
 *
 * Fichiers : ~/.lumen/distant/ (LUMEN_ETAT_DIR/distant si ce réglage est donné) — etat.json (activé, port, appareils,
 * web, eveil), cle.pem + certificat.pem (droits 600), journal.jsonl (≤ 2 Mo, puis journal.1.jsonl).
 */
import type { Connect, Plugin } from 'vite'
import http, { type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import https from 'node:https'
import type { AddressInfo, Socket } from 'node:net'
import { execFile, spawnSync } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { createReadStream, promises as fs } from 'node:fs'
import { createGunzip } from 'node:zlib'
import os from 'node:os'
import path from 'node:path'
import { BIBLIOTHEQUE, ETAT_DIR } from './bibliotheque'
import { creerCertificat, empreinteDe } from './distant-certificat'
import { qrSvg } from './distant-qr'
import { adresseNonPublique, adressePublique, fermerPort, ouvrirPort, trouverBox, type Box } from './distant-upnp'
import { etatDemarrage, reglerDemarrage } from './demarrage'
import { lancerTor, lireOnion, trouverTor, type Tor } from './tor'
import { etatVeille, garderEveille } from './veille'
import { lirePage, NOMS, rechercher } from './web'
import { couperSynchro, etatAppareils, routeSynchroPc } from './synchro-donnees'
import { morceauRecu, outilDistant } from './distant-pc'

const DOSSIER = path.join(ETAT_DIR, 'distant')
const F_ETAT = path.join(DOSSIER, 'etat.json')
const F_CLE = path.join(DOSSIER, 'cle.pem')
const F_CERT = path.join(DOSSIER, 'certificat.pem')
const F_JOURNAL = path.join(DOSSIER, 'journal.jsonl')

const PORT_DEFAUT = 5180
const MAX_CORPS = 32 * 1024 * 1024
/** Discussion d'un ordinateur jumelé : autant que son relais en envoie (agent/pc-distant.ts). */
const MAX_CORPS_ORDINATEUR = 64 * 1024 * 1024
const DUREE_CODE = 5 * 60_000
/** Code d'un ordinateur, ou d'un téléphone par Tor : durée demandée ({"minutes": n}, l'appareil n'est pas toujours sous
 *  la main), plafonnée. */
const DUREE_CODE_ORDINATEUR_MAX = 3 * 60 * 60_000
const REQUETES_PAR_MINUTE = 60
/** Un ordinateur jumelé : son interface relit les modèles chargés toutes les 4 s, la liste toutes les 30 s. */
const REQUETES_PAR_MINUTE_ORDINATEUR = 180
const ECHECS_PAR_MINUTE = 10
const BLOCAGE = 15 * 60_000
const JOURNAL_MAX = 2 * 1024 * 1024

type Obj = Record<string, unknown>

/** iPhone, Android, ou un autre ordinateur (le Lumen d'un Mac qui se sert de celui-ci comme serveur). */
const PLATEFORMES = new Set(['ios', 'android', 'mac', 'windows', 'linux'])
const ORDINATEURS = new Set(['mac', 'windows', 'linux'])

type Appareil = {
  id: string
  nom: string
  plateforme: string
  /** SHA-256 (hex) du jeton : le jeton lui-même n'est gardé que par le téléphone. */
  jeton: string
  cree: string
  vu: string | null
  ip: string | null
  /** Permission de télécharger et de supprimer des modèles sur cet ordinateur. Coupée par défaut, donnée ici seulement. */
  gestion?: boolean
  /** Permission de synchroniser les conversations, projets et fichiers joints (ordinateurs seulement). Coupée par
   *  défaut : donnée ici, ou demandée au jumelage avec le code d'un ordinateur. */
  synchro?: boolean
  /** Permission d'agir sur cet ordinateur depuis l'appareil : commandes (PowerShell ici) et VPN de Lumen, chaque action
   *  acceptée d'abord sur le téléphone. Coupée par défaut, donnée ici seulement (Réglages, sous le nom de l'appareil). */
  pc?: boolean
}

const estOrdinateur = (a: Appareil) => ORDINATEURS.has(a.plateforme)

type Etat = {
  actif: boolean
  port: number
  appareils: Appareil[]
  /** Accès depuis Internet (UPnP, IPv6, adresse indiquée). */
  internet: boolean
  /** Adresse publique ou nom indiqué par l'utilisateur (box sans UPnP, port redirigé à la main). */
  publique: string
  /** Lumen a ouvert un port dans la box (règle UPnP) : à retirer, même après un arrêt brutal (au démarrage suivant). */
  regle: boolean
  /** Les téléphones peuvent chercher sur Internet et lire des pages publiques par cet ordinateur (outils de l'assistant). */
  web: boolean
  /** Accès par Tor (service .onion) : joignable dehors sans rien ouvrir dans la box. */
  tor: boolean
  /** Pas de mise en veille d'inactivité tant que l'accès écoute (agent/veille.ts). Active par défaut. */
  eveil: boolean
}

type Ligne = { t: string; ip: string; appareil: string | null; nom?: string; methode: string; route: string; statut: number; ms: number; modele?: string; internet?: boolean }

export type Adresse = { ip: string; type: 'reseau' | 'prive' | 'nom' | 'internet' | 'tor' }

// ---------- état sur disque

let etat: Etat = { actif: false, port: PORT_DEFAUT, appareils: [], internet: false, publique: '', regle: false, web: true, tor: false, eveil: true }
let etatLu: Promise<void> | null = null

function lireEtat(): Promise<void> {
  etatLu ??= fs
    .readFile(F_ETAT, 'utf8')
    .then((t) => {
      const e = JSON.parse(t) as Partial<Etat>
      etat = {
        actif: e.actif === true,
        port: Number.isInteger(e.port) && e.port! > 1023 && e.port! < 65536 ? e.port! : PORT_DEFAUT,
        appareils: Array.isArray(e.appareils)
          ? e.appareils.filter((a) => a && typeof a.id === 'string' && /^[0-9a-f]{64}$/.test(a.jeton)).map((a) => ({ ...a, gestion: a.gestion === true, synchro: a.synchro === true, pc: a.pc === true }))
          : [],
        internet: e.internet === true,
        regle: e.regle === true,
        publique: typeof e.publique === 'string' && NOM_PUBLIC.test(e.publique) ? e.publique : '',
        web: e.web !== false,
        tor: e.tor === true,
        eveil: e.eveil !== false,
      }
    })
    .catch(() => undefined)
  return etatLu
}

let ecriture: Promise<void> = Promise.resolve()
function ecrireEtat(): Promise<void> {
  ecriture = ecriture.then(async () => {
    await fs.mkdir(DOSSIER, { recursive: true, mode: 0o700 })
    const tmp = `${F_ETAT}.${process.pid}.tmp`
    await fs.writeFile(tmp, JSON.stringify(etat, null, 2), { mode: 0o600 })
    await fs.rename(tmp, F_ETAT)
  })
  return ecriture.catch(() => undefined)
}

/** « vu » change à chaque requête : écrit au plus une fois par minute. */
let vuEnAttente: ReturnType<typeof setTimeout> | null = null
function noterVu(a: Appareil, ip: string) {
  a.vu = new Date().toISOString()
  a.ip = ip
  vuEnAttente ??= setTimeout(() => {
    vuEnAttente = null
    void ecrireEtat()
  }, 60_000)
}

async function certificat(): Promise<{ cle: string; cert: string; empreinte: string }> {
  try {
    const [cle, cert] = await Promise.all([fs.readFile(F_CLE, 'utf8'), fs.readFile(F_CERT, 'utf8')])
    return { cle, cert, empreinte: empreinteDe(cert) }
  } catch {
    const c = creerCertificat(`Lumen sur ${nomDuPc()}`, adresses().filter((a) => a.type !== 'nom').map((a) => a.ip))
    await fs.mkdir(DOSSIER, { recursive: true, mode: 0o700 })
    await fs.writeFile(F_CLE, c.cle, { mode: 0o600 })
    await fs.writeFile(F_CERT, c.certificat, { mode: 0o600 })
    return { cle: c.cle, cert: c.certificat, empreinte: c.empreinte }
  }
}

// ---------- journal

const recents: Ligne[] = []
let tailleJournal = -1

function journaliser(l: Ligne) {
  recents.push(l)
  if (recents.length > 200) recents.shift()
  const texte = `${JSON.stringify(l)}\n`
  void (async () => {
    try {
      await fs.mkdir(DOSSIER, { recursive: true, mode: 0o700 })
      if (tailleJournal < 0) tailleJournal = await fs.stat(F_JOURNAL).then((s) => s.size, () => 0)
      if (tailleJournal > JOURNAL_MAX) {
        await fs.rename(F_JOURNAL, path.join(DOSSIER, 'journal.1.jsonl')).catch(() => undefined)
        tailleJournal = 0
      }
      await fs.appendFile(F_JOURNAL, texte, { mode: 0o600 })
      tailleJournal += Buffer.byteLength(texte)
    } catch {
      /* journal indisponible : la ligne reste en mémoire */
    }
  })()
}

async function journalRecent(n: number): Promise<Ligne[]> {
  if (recents.length >= n) return recents.slice(-n)
  try {
    const t = await fs.readFile(F_JOURNAL, 'utf8')
    const lignes = t.trim().split('\n').slice(-n).map((x) => JSON.parse(x) as Ligne)
    return lignes.length >= recents.length ? lignes : recents.slice(-n)
  } catch {
    return recents.slice(-n)
  }
}

// ---------- réseau

let nomEnCache = ''
/** Nom de cet ordinateur (celui du Mac sous macOS, sinon son nom d'hôte) : montré aux appareils jumelés, et donné au PC
 *  quand c'est cet ordinateur qui se jumelle à un autre (agent/pc-distant.ts). */
export function nomDuPc(): string {
  if (nomEnCache) return nomEnCache
  if (process.platform === 'darwin') {
    const r = spawnSync('scutil', ['--get', 'ComputerName'], { encoding: 'utf8', timeout: 2000 })
    if (r.status === 0 && r.stdout.trim()) return (nomEnCache = r.stdout.trim())
  }
  return (nomEnCache = os.hostname().replace(/\.local$/i, ''))
}

const estPrive100 = (ip: string) => {
  const [a, b] = ip.split('.').map(Number)
  return a === 100 && b >= 64 && b <= 127 // 100.64.0.0/10
}

/** Adresse publique indiquée par l'utilisateur : IPv4, IPv6 ou nom de domaine. */
const NOM_PUBLIC = /^(?=.{1,253}$)([A-Za-z0-9-]+\.)*[A-Za-z0-9-]+$|^[0-9a-fA-F:]{2,39}$/

/** Source d'une requête sur un réseau local (jumelage permis) : boucle, IPv4 privée, 100.64/10, lien local, ULA. */
export function estAdresseLocale(ip: string): boolean {
  const v = ip.replace(/^::ffff:/, '').toLowerCase()
  if (v === 'tor') return false // arrivé par le service .onion : Internet, même si tor le relaie depuis 127.0.0.1
  if (v === '::1') return true
  if (v.includes(':')) return /^(fe[89ab]|f[cd])/.test(v)
  return adresseNonPublique(v)
}

/** IPv6 publiques de cet ordinateur (2000::/3), au plus 3. */
function ipv6Publiques(): string[] {
  const sortie: string[] = []
  for (const [nom, liste] of Object.entries(os.networkInterfaces())) {
    if (/^(utun|awdl|llw|bridge|docker|vmnet|veth)/.test(nom)) continue // VPN, AirDrop, machines virtuelles
    for (const i of liste ?? []) if (i.family === 'IPv6' && !i.internal && /^[23]/.test(i.address) && !sortie.includes(i.address)) sortie.push(i.address)
  }
  return sortie.slice(0, 3)
}

/**
 * Adresses où le téléphone peut joindre ce Mac : réseau local d'abord (Wi-Fi), puis réseau privé, puis le nom Bonjour,
 * puis, si l'accès depuis Internet est activé, l'adresse publique de la box, celle indiquée, et les IPv6 publiques.
 */
export function adresses(): Adresse[] {
  const reseau: Adresse[] = []
  const prives: Adresse[] = []
  const interfaces = os.networkInterfaces()
  // en0 (Wi-Fi ou Ethernet du Mac) en tête
  const noms = Object.keys(interfaces).sort((a, b) => (a === 'en0' ? -1 : b === 'en0' ? 1 : a.localeCompare(b)))
  for (const nom of noms) {
    for (const i of interfaces[nom] ?? []) {
      if (i.family !== 'IPv4' || i.internal || i.address.startsWith('169.254.')) continue
      if (/^(docker|br-|veth|vmnet|bridge|vboxnet)/.test(nom)) continue
      // Windows : réseaux virtuels des machines virtuelles (VMware, VirtualBox), injoignables depuis un autre appareil
      if (/VMware Network Adapter|VirtualBox Host-Only/i.test(nom)) continue
      if (estPrive100(i.address)) prives.push({ ip: i.address, type: 'prive' })
      else reseau.push({ ip: i.address, type: 'reseau' })
    }
  }
  const sorties: Adresse[] = [...reseau, ...prives]
  const hote = os.hostname()
  if (process.platform === 'darwin' && hote) sorties.push({ ip: hote.endsWith('.local') ? hote : `${hote}.local`, type: 'nom' })
  if (etat.internet && G.instance?.serveur) {
    const publiques = [G.instance.internet.ip, etat.publique, ...ipv6Publiques()].filter((x): x is string => !!x)
    for (const ip of new Set(publiques)) sorties.push({ ip, type: 'internet' })
  }
  // Adresse .onion (accès par Tor) : la dernière essayée, la plus lente, mais celle qui passe partout
  const onion = G.instance?.tor?.onion
  if (etat.tor && onion && G.instance?.serveur) sorties.push({ ip: onion, type: 'tor' })
  return sorties
}

const ipDe = (req: IncomingMessage) => (req.socket.remoteAddress ?? '?').replace(/^::ffff:/, '')

// ---------- limites

const echecs = new Map<string, { n: number; depuis: number; bloqueJusqua: number }>()
const debits = new Map<string, { n: number; depuis: number }>()

/** Secondes de blocage restantes pour cette adresse (0 = libre). */
/** Échecs venus d'Internet, toutes adresses confondues (10 min glissantes) : au-delà de 300, Internet attend 10 min. */
const internetEchecs = { n: 0, depuis: 0, bloqueJusqua: 0 }

function bloquee(ip: string): number {
  const now = Date.now()
  if (!estAdresseLocale(ip) && internetEchecs.bloqueJusqua > now) return Math.ceil((internetEchecs.bloqueJusqua - now) / 1000)
  const e = echecs.get(ip)
  return e && e.bloqueJusqua > now ? Math.ceil((e.bloqueJusqua - now) / 1000) : 0
}

function echec(ip: string) {
  const now = Date.now()
  if (!estAdresseLocale(ip)) {
    if (now - internetEchecs.depuis > 10 * 60_000) Object.assign(internetEchecs, { n: 0, depuis: now })
    if (++internetEchecs.n >= 300) internetEchecs.bloqueJusqua = now + 10 * 60_000
  }
  const e = echecs.get(ip)
  if (!e || now - e.depuis > 60_000) echecs.set(ip, { n: 1, depuis: now, bloqueJusqua: 0 })
  else if (++e.n >= ECHECS_PAR_MINUTE) e.bloqueJusqua = now + BLOCAGE
}

function depasse(id: string, max = REQUETES_PAR_MINUTE): boolean {
  const now = Date.now()
  const d = debits.get(id)
  if (!d || now - d.depuis > 60_000) {
    debits.set(id, { n: 1, depuis: now })
    return false
  }
  return ++d.n > max
}

// ---------- matériel (état du PC pour un ordinateur jumelé : mémoire, carte graphique)

type Materiel = {
  plateforme: string
  processeur: string
  coeurs: number
  /** Octets. */
  ram_totale: number
  ram_utilisee: number
  carte: { nom: string; vram_totale: number | null; vram_utilisee: number | null; utilisation: number | null } | null
}

const sortieDe = (cmd: string, args: string[], delai: number) =>
  new Promise<string>((resolve) => execFile(cmd, args, { timeout: delai, windowsHide: true }, (e, sortie) => resolve(e ? '' : String(sortie))))

async function mesurerMateriel(): Promise<Materiel> {
  const total = os.totalmem()
  let libre = os.freemem()
  let carte: Materiel['carte'] = null
  if (process.platform === 'darwin') {
    // os.freemem() ignore les caches que macOS libère à la demande : comme le Moniteur d'activité
    const vm = await sortieDe('vm_stat', [], 3000)
    const page = Number(/page size of (\d+)/.exec(vm)?.[1]) || 16384
    const pages = (l: string) => Number(new RegExp(`${l}:\\s+(\\d+)`).exec(vm)?.[1] ?? 0)
    const n = pages('Pages free') + pages('Pages inactive') + pages('Pages speculative') + pages('Pages purgeable')
    if (n) libre = n * page
    if (process.arch === 'arm64') carte = { nom: 'Puce Apple (mémoire unifiée)', vram_totale: null, vram_utilisee: null, utilisation: null }
  } else {
    if (process.platform === 'linux') {
      const mi = await fs.readFile('/proc/meminfo', 'utf8').catch(() => '')
      const dispo = Number(/MemAvailable:\s+(\d+)/.exec(mi)?.[1])
      if (dispo) libre = dispo * 1024
    }
    const n = await sortieDe('nvidia-smi', ['--query-gpu=name,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], 4000)
    const [nom, mt, mu, ut] = (n.trim().split('\n')[0] ?? '').split(',').map((x) => x.trim())
    const mio = (x: string) => (Number.isFinite(Number(x)) && x !== '' ? Number(x) * 2 ** 20 : null)
    if (nom) carte = { nom, vram_totale: mio(mt), vram_utilisee: mio(mu), utilisation: Number.isFinite(Number(ut)) && ut !== '' ? Number(ut) : null }
  }
  const cpus = os.cpus()
  return {
    plateforme: process.platform,
    processeur: cpus[0]?.model?.trim() || 'Processeur',
    coeurs: cpus.length,
    ram_totale: total,
    ram_utilisee: Math.max(0, total - libre),
    carte,
  }
}

/** Une mesure toutes les 3 s au plus, quel que soit le nombre d'appareils qui la demandent. */
let materielEnCache: { quand: number; p: Promise<Materiel> } | null = null
function materiel(): Promise<Materiel> {
  if (!materielEnCache || Date.now() - materielEnCache.quand > 3000) materielEnCache = { quand: Date.now(), p: mesurerMateriel() }
  return materielEnCache.p
}

// ---------- jumelage d'un ordinateur : code à saisir

/** 32 signes sans ambiguïté à l'écran (ni I, O, 0, 1) : 5 bits chacun. */
const ALPHABET_CODE = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'
/** 12 signes (60 bits) : à usage unique, valable 5 min, essayé depuis le réseau local seulement, 10 échecs par minute
 *  au plus par adresse. Montré par groupes de 4 (« ABCD-EFGH-JKLM »). */
const codeOrdinateur = () => [...randomBytes(12)].map((x) => ALPHABET_CODE[x & 31]).join('')
/** Code saisi à la main : casse, espaces et tirets ignorés. */
const normaliserCode = (c: string) => c.toUpperCase().replace(/[\s-]/g, '')
/** Empreinte du certificat en chiffres hexadécimaux par groupes de 4 (les 24 premiers : 96 bits), plus facile à lire
 *  et à saisir que la forme base64url du lien. Le Mac en exige au moins 16 (64 bits). */
const empreinteCourte = (e: string) => (Buffer.from(e, 'base64url').toString('hex').slice(0, 24).toUpperCase().match(/.{4}/g) ?? []).join(' ')

// ---------- serveur HTTPS

type Instance = {
  serveur: https.Server | null
  sockets: Set<Socket>
  /** Réponses en cours par appareil (coupées à la révocation). */
  actives: Map<string, Set<ServerResponse>>
  /** Discussion en cours par appareil (une seule : la nouvelle remplace l'ancienne). */
  discussions: Map<string, ServerResponse>
  portLocal: () => number
  erreur: string | null
  /** Accès depuis Internet : box UPnP trouvée, adresse publique, port ouvert, renouvellement. */
  internet: { box: Box | null; ip: string | null; ouvert: boolean; bail: number; erreur: string | null; minuterie: ReturnType<typeof setInterval> | null }
  /** Accès par Tor : processus tor, écouteur sur 127.0.0.1 qu'il dessert, adresse .onion publiée. */
  tor: AccesTor
}

type AccesTor = {
  proc: Tor | null
  serveur: https.Server | null
  etat: 'arrete' | 'demarrage' | 'pret' | 'erreur'
  onion: string | null
  erreur: string | null
  /** Change à chaque arrêt : un démarrage en cours qui ne le voit plus s'efface. */
  generation: number
}

type Global = { instance?: Instance }
const G = ((globalThis as Obj).__lumenDistant ??= {}) as Global

/** Code de jumelage en cours (un seul à la fois) : son empreinte, son échéance, et s'il est à saisir (ordinateur). */
/** tor : code d'un téléphone permis par Tor (lien qui porte l'adresse .onion, créé avec {"tor": true}). */
let codeEnCours: { empreinte: string; expire: number; ordinateur: boolean; tor: boolean } | null = null

const hacher = (s: string) => createHash('sha256').update(s).digest('hex')

function envoyer(res: ServerResponse, statut: number, donnees: unknown, entetes: Record<string, string> = {}) {
  if (res.headersSent) return void res.end()
  res.writeHead(statut, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff', ...entetes })
  res.end(JSON.stringify(donnees))
}

/** Corps JSON d'une requête, compressé (gzip : le téléphone compresse les gros corps, photos et longs historiques) ou
 *  non ; `max` octets au plus APRÈS décompression (pas de « bombe » qui gonflerait en mémoire). */
function lireCorps(req: IncomingMessage, max = MAX_CORPS): Promise<Obj> {
  return new Promise((resolve, reject) => {
    const morceaux: Buffer[] = []
    let taille = 0
    const gzip = /^\s*gzip\s*$/i.test(String(req.headers['content-encoding'] ?? ''))
    const flux = gzip ? req.pipe(createGunzip()) : req
    flux.on('data', (c: Buffer) => {
      taille += c.length
      if (taille > max) {
        reject(Object.assign(new Error(`Requête trop volumineuse (${Math.round(max / 1024 / 1024) || 1} Mo au plus)`), { statut: 413 }))
        req.destroy()
        if (gzip) flux.destroy()
      } else morceaux.push(c)
    })
    if (gzip) flux.on('error', () => reject(Object.assign(new Error('Corps compressé illisible'), { statut: 400 })))
    flux.on('end', () => {
      try {
        const t = Buffer.concat(morceaux).toString('utf8')
        const v = t ? JSON.parse(t) : {}
        resolve(v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {})
      } catch {
        reject(Object.assign(new Error('JSON illisible'), { statut: 400 }))
      }
    })
    req.on('error', reject)
  })
}

/** Requête vers le serveur de Lumen (127.0.0.1), sans Origin : le moteur la voit comme locale. */
function versLumen(inst: Instance, methode: string, chemin: string, corps?: unknown): Promise<IncomingMessage> {
  return new Promise((resolve, reject) => {
    const donnees = corps === undefined ? undefined : Buffer.from(JSON.stringify(corps))
    const port = inst.portLocal()
    const r = http.request(
      {
        host: '127.0.0.1',
        port,
        method: methode,
        path: chemin,
        headers: { Host: `127.0.0.1:${port}`, Accept: 'application/json', ...(donnees ? { 'Content-Type': 'application/json', 'Content-Length': String(donnees.length) } : {}) },
      },
      resolve,
    )
    r.on('error', reject)
    r.end(donnees)
  })
}

async function jsonDeLumen(inst: Instance, methode: string, chemin: string, corps?: unknown): Promise<{ statut: number; json: Obj }> {
  const r = await versLumen(inst, methode, chemin, corps)
  const morceaux: Buffer[] = []
  for await (const c of r) morceaux.push(c as Buffer)
  let json: Obj
  try {
    json = JSON.parse(Buffer.concat(morceaux).toString('utf8')) as Obj
  } catch {
    json = { error: 'Réponse illisible du moteur de Lumen' }
  }
  return { statut: r.statusCode ?? 502, json }
}

/**
 * Modèles de Strata (« strata/<id> », modèles géants) : montrés aux appareils jumelés sous « lumen/strata-<id> ». Le
 * téléphone et l'ordinateur jumelé ne connaissent que « lumen/… » : ils les voient et s'en servent sans mise à jour.
 * « identifiant » garde le vrai nom : une conversation commencée ici avec « strata/<id> » y retrouve son modèle.
 */
const ALIAS_STRATA = 'lumen/strata-'
const nomsDe = (v: unknown): Obj[] => (Array.isArray(v) ? (v as Obj[]).filter((x) => x && typeof x === 'object' && typeof x.name === 'string') : [])

/** Modèles de Strata (tous, ou chargés), sous leur nom distant ; vide si Strata n'est pas là ou ne répond pas. */
async function modelesStrata(inst: Instance, quoi: 'tags' | 'ps'): Promise<Obj[]> {
  const r = await jsonDeLumen(inst, 'GET', `/strata/api/${quoi}`).catch(() => null)
  if (r?.statut !== 200) return []
  return nomsDe(r.json.models)
    .filter((x) => String(x.name).startsWith('strata/'))
    .map((x) => ({ ...x, name: ALIAS_STRATA + String(x.name).slice(7), model: ALIAS_STRATA + String(x.name).slice(7), identifiant: x.name }))
}

/** Modèles que les appareils jumelés peuvent utiliser (tags) ou qui sont chargés (ps) : moteur de Lumen, puis Strata. */
async function listeModeles(inst: Instance, quoi: 'tags' | 'ps'): Promise<{ statut: number; json: Obj }> {
  const [r, strata] = await Promise.all([jsonDeLumen(inst, 'GET', `/lumen/api/${quoi}`), modelesStrata(inst, quoi)])
  if (r.statut !== 200) return r
  const lumen = nomsDe(r.json.models)
  const pris = new Set(lumen.map((x) => x.name))
  return { statut: 200, json: { ...r.json, models: [...lumen, ...strata.filter((x) => !pris.has(x.name))] } }
}

/** Moteur et vrai nom d'un modèle demandé par un appareil. Seul un modèle que Strata annonce mène à Strata. */
async function cibleDe(inst: Instance, modele: string): Promise<{ chemin: '/lumen' | '/strata'; modele: string }> {
  if (modele.startsWith(ALIAS_STRATA)) {
    const vrai = `strata/${modele.slice(ALIAS_STRATA.length)}`
    const { json } = await listeModeles(inst, 'tags')
    if (nomsDe(json.models).some((x) => x.name === modele && x.identifiant === vrai)) return { chemin: '/strata', modele: vrai }
  }
  return { chemin: '/lumen', modele }
}

const MODES_REFLEXION = new Set<unknown>([true, false, 'low', 'medium', 'high'])
const BASE64 = /^[A-Za-z0-9+/]+={0,2}$/

/** Discussion reconstruite champ par champ : texte, images, réflexion. Ni outils ni appels d'outils. */
const NOM_OUTIL = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/
const ID_APPEL = /^[A-Za-z0-9_-]{1,64}$/
const tailleJson = (v: unknown) => {
  try {
    return JSON.stringify(v)?.length ?? 0
  } catch {
    return Infinity
  }
}

/** Outils décrits par le téléphone (ou l'ordinateur jumelé : son mode Agent en a davantage) : du texte pour le modèle
 *  (nom, description, paramètres), jamais exécuté ici. */
function nettoyerOutils(v: unknown): Obj[] | string {
  if (!Array.isArray(v) || v.length > 64) return 'Outils invalides (64 au plus).'
  const sortie: Obj[] = []
  for (const t of v as Obj[]) {
    const f = (t && typeof t === 'object' ? t.function : null) as Obj | null
    if (!f || t.type !== 'function' || typeof f !== 'object' || typeof f.name !== 'string' || !NOM_OUTIL.test(f.name)) return 'Outil invalide.'
    if (f.description !== undefined && (typeof f.description !== 'string' || f.description.length > 2000)) return 'Description d’outil invalide ou trop longue.'
    const p = f.parameters ?? { type: 'object', properties: {} }
    if (!p || typeof p !== 'object' || Array.isArray(p) || tailleJson(p) > 8000) return 'Paramètres d’outil invalides.'
    sortie.push({ type: 'function', function: { name: f.name, ...(f.description ? { description: f.description } : {}), parameters: JSON.parse(JSON.stringify(p)) } })
  }
  return sortie
}

/**
 * Ce qu'une discussion peut contenir. Téléphone : des messages, quelques photos, de petits appels d'outils. Ordinateur
 * jumelé : ses modes Agent et Labo, exécutés chez lui, renvoient à chaque étape toute la séance (fichiers entiers écrits,
 * captures d'écran, centaines d'actions) ; un refus y bloquerait la conversation pour de bon. Le tout reste borné (corps, en octets).
 */
type Limites = { messages: number; images: number; appels: number; arguments: number; capturesOutils: boolean; corps: number }
const LIMITES_TELEPHONE: Limites = { messages: 500, images: 16, appels: 8, arguments: 20_000, capturesOutils: false, corps: MAX_CORPS }
const LIMITES_ORDINATEUR: Limites = { messages: 10_000, images: 200, appels: 100, arguments: 8 * 1024 * 1024, capturesOutils: true, corps: MAX_CORPS_ORDINATEUR }
const limitesDe = (a: Appareil) => (estOrdinateur(a) ? LIMITES_ORDINATEUR : LIMITES_TELEPHONE)

/** Appels d'outils d'une réponse précédente (l'appareil les a exécutés et renvoie leurs résultats). */
function nettoyerAppels(v: unknown, max: Limites): Obj[] | string {
  if (!Array.isArray(v) || v.length > max.appels) return `Appels d’outils invalides (${max.appels} au plus).`
  const sortie: Obj[] = []
  for (const c of v as Obj[]) {
    const f = (c && typeof c === 'object' ? c.function : null) as Obj | null
    if (!f || typeof f !== 'object' || typeof f.name !== 'string' || !NOM_OUTIL.test(f.name)) return 'Appel d’outil invalide.'
    const args = f.arguments ?? {}
    if ((typeof args !== 'string' && (typeof args !== 'object' || Array.isArray(args))) || tailleJson(args) > max.arguments) return 'Arguments d’outil invalides.'
    sortie.push({ ...(typeof c.id === 'string' && ID_APPEL.test(c.id) ? { id: c.id } : {}), function: { name: f.name, arguments: typeof args === 'string' ? args : JSON.parse(JSON.stringify(args)) } })
  }
  return sortie
}

/** Photos déjà reçues de chaque téléphone (empreinte SHA-256 de leur base64 → base64), en mémoire seulement : un
 *  message suivant n'envoie plus que « ref:<empreinte> » (loin de la maison, une photo de 300 Ko coûte 0,5 à 2 s de
 *  montée en 4G, et l'historique en garde deux, renvoyées à chaque message). 48 Mo au plus par téléphone, les plus
 *  anciennes oubliées d'abord ; une empreinte inconnue (Lumen redémarré) : 409, le téléphone renvoie la photo. */
const IMAGES_PAR_APPAREIL = new Map<string, Map<string, string>>()
/** Téléchargements en cours par appareil : arrêtés si sa permission « gestion » lui est retirée. */
const TELECHARGEMENTS = new Map<string, Set<ServerResponse>>()

/**
 * Réponse en flux du moteur de Lumen (discussion, progression d'un téléchargement) relayée à l'appareil :
 *  - le moteur s'arrête en pleine réponse (processus tué, erreur) : une ligne { error } termine la réponse, au lieu de
 *    la laisser ouverte pour rien ;
 *  - un ordinateur jumelé reçoit une ligne { lumen_vie } après 15 s de silence (appel d'outil assemblé sans rien
 *    envoyer, préparation d'un modèle), toujours entre deux lignes : son relais (agent/pc-distant.ts) coupe une réponse
 *    restée muette 90 s (ordinateur en veille, réseau perdu sans fermeture). Pas pour le téléphone, qui n'en a pas besoin.
 */
function relayerMoteur(amont: IncomingMessage, res: ServerResponse, battements: boolean): void {
  let finDeLigne = true
  let dernier = Date.now()
  amont.on('data', (c: Buffer) => {
    dernier = Date.now()
    if (c.length) finDeLigne = c[c.length - 1] === 0x0a
  })
  const t = battements
    ? setInterval(() => {
        if (res.writableEnded || res.destroyed) return clearInterval(t!)
        if (finDeLigne && Date.now() - dernier >= 15_000) {
          res.write(`${JSON.stringify({ lumen_vie: Math.round((Date.now() - dernier) / 1000) })}\n`)
          dernier = Date.now()
        }
      }, 5000)
    : null
  const arreter = () => t && clearInterval(t)
  res.on('close', arreter)
  amont.on('error', () => undefined) // traité par « close »
  amont.on('close', () => {
    arreter()
    if (res.writableEnded || res.destroyed) return
    res.end(`${finDeLigne ? '' : '\n'}${JSON.stringify({ error: 'Le moteur de Lumen s’est arrêté pendant la réponse.', done: true })}\n`)
  })
  amont.pipe(res)
}
/** Préchauffages en cours (modèle + empreinte des consignes) : pas deux fois le même en même temps */
const PRECHAUFFAGES = new Set<string>()
const MAX_IMAGES_OCTETS = 48 * 1024 * 1024

function imagesDe(appareil: string): Map<string, string> {
  let m = IMAGES_PAR_APPAREIL.get(appareil)
  if (!m) IMAGES_PAR_APPAREIL.set(appareil, (m = new Map()))
  return m
}

function garderImage(cache: Map<string, string>, base64: string): void {
  const h = createHash('sha256').update(base64).digest('hex')
  cache.delete(h)
  cache.set(h, base64)
  let total = 0
  for (const v of cache.values()) total += v.length
  for (const [k, v] of cache) {
    if (total <= MAX_IMAGES_OCTETS) break
    cache.delete(k)
    total -= v.length
  }
}

function nettoyerDiscussion(b: Obj, max: Limites, cache?: Map<string, string>, manquantes: string[] = []): Obj | string {
  const modele = b.model
  if (typeof modele !== 'string' || !modele.startsWith('lumen/') || modele.length > 300) return 'Modèle invalide : seuls les modèles du moteur de Lumen (lumen/…) sont permis.'
  if (!Array.isArray(b.messages) || !b.messages.length || b.messages.length > max.messages) return `Messages manquants ou trop nombreux (${max.messages} au plus).`
  const messages: Obj[] = []
  let images = 0
  for (const m of b.messages as Obj[]) {
    if (!m || typeof m !== 'object') return 'Message invalide.'
    if (m.role !== 'user' && m.role !== 'assistant' && m.role !== 'system' && m.role !== 'tool') return 'Rôle de message invalide.'
    if (typeof m.content !== 'string' || m.content.length > 400_000) return 'Contenu de message invalide ou trop long.'
    const sortie: Obj = { role: m.role, content: m.content }
    if (m.role === 'assistant' && typeof m.thinking === 'string' && m.thinking.length <= 400_000) sortie.thinking = m.thinking
    if (m.role === 'assistant' && m.tool_calls !== undefined) {
      const appels = nettoyerAppels(m.tool_calls, max)
      if (typeof appels === 'string') return appels
      if (appels.length) sortie.tool_calls = appels
    }
    if (m.role === 'tool') {
      if (m.tool_name !== undefined && (typeof m.tool_name !== 'string' || !NOM_OUTIL.test(m.tool_name))) return 'Résultat d’outil invalide.'
      if (m.tool_name) sortie.tool_name = m.tool_name
      if (typeof m.tool_call_id === 'string' && ID_APPEL.test(m.tool_call_id)) sortie.tool_call_id = m.tool_call_id
    }
    if (Array.isArray(m.images) && m.images.length) {
      // Résultat d'un outil de l'ordinateur jumelé : capture de son écran, de son labo ou d'une page web
      if (m.role !== 'user' && !(m.role === 'tool' && max.capturesOutils)) return 'Seuls vos messages peuvent porter des images.'
      const liste: string[] = []
      for (const i of m.images) {
        // photo déjà envoyée : son empreinte seulement
        const ref = typeof i === 'string' ? /^ref:([0-9a-f]{64})$/.exec(i) : null
        if (ref) {
          const v = cache?.get(ref[1])
          if (v) liste.push(v)
          else manquantes.push(ref[1])
          continue
        }
        if (typeof i !== 'string' || i.length > 16 * 1024 * 1024 || !BASE64.test(i)) return 'Image invalide (JPEG ou PNG en base64 attendu).'
        if (cache) garderImage(cache, i)
        liste.push(i)
      }
      images += m.images.length
      sortie.images = liste
    }
    messages.push(sortie)
  }
  if (images > max.images) return `Trop d’images dans la discussion (${max.images} au plus).`
  const outils = b.tools === undefined ? [] : nettoyerOutils(b.tools)
  if (typeof outils === 'string') return outils
  const options: Obj = {}
  const o = (b.options ?? {}) as Obj
  for (const k of ['temperature', 'top_p', 'top_k', 'num_predict', 'seed', 'repeat_penalty']) if (typeof o[k] === 'number' && Number.isFinite(o[k])) options[k] = o[k]
  const garde = gardeDistante(b.keep_alive)
  return {
    model: modele,
    messages,
    stream: true,
    ...(outils.length ? { tools: outils } : {}),
    ...(MODES_REFLEXION.has(b.think) ? { think: b.think } : {}),
    // Plafond de réflexion (src/lib/reflexion.ts) : un nombre de jetons, et la phrase écrite avant de refermer la réflexion
    ...(plafondReflexion(b.lumen_reflexion) ?? {}),
    ...(Object.keys(options).length ? { options } : {}),
    ...(garde !== undefined ? { keep_alive: garde } : {}),
  }
}

/** Plafond de réflexion demandé par un appareil, reconstruit : 64 à 65 536 jetons, phrase de 400 caractères au plus. */
function plafondReflexion(v: unknown): { lumen_reflexion: { max: number; fin?: string } } | null {
  const o = v && typeof v === 'object' ? (v as Obj) : null
  const max = Number(o?.max)
  if (!o || !Number.isFinite(max) || max < 64) return null
  const fin = typeof o.fin === 'string' ? o.fin.slice(0, 400) : ''
  return { lumen_reflexion: { max: Math.min(65_536, Math.round(max)), ...(fin ? { fin } : {}) } }
}

/** Nom d'un modèle du moteur de Lumen (« lumen/… ») ; null pour tout autre nom. */
const modeleLumen = (v: unknown): string | null => (typeof v === 'string' && v.startsWith('lumen/') && v.length > 6 && v.length <= 300 && !/[\0-\x1f]/.test(v) ? v : null)
const ERREUR_MODELE = 'Modèle invalide : seuls les modèles du moteur de Lumen (lumen/…) sont permis.'

/**
 * keep_alive demandé par un appareil (durée de garde du modèle après la réponse, comme dans Ollama) : nombre de
 * secondes, ou durée « 30m », « 1h30m », « 45s ». 24 h au plus : « jamais » (-1) ou plus long deviennent 24 h, pour
 * qu'un appareil oublié ne garde pas indéfiniment la mémoire de cet ordinateur. undefined : celle par défaut (30 min).
 */
function gardeDistante(v: unknown): string | number | undefined {
  const JOUR = 86_400
  if (typeof v === 'number') return Number.isFinite(v) && v >= 0 && v <= JOUR ? Math.round(v) : Number.isFinite(v) ? '24h' : undefined
  if (typeof v !== 'string') return undefined
  const s = v.trim()
  if (/^-?\d{1,9}$/.test(s)) return gardeDistante(Number(s))
  const d = /^(?:(\d{1,3})h)?(?:(\d{1,5})m)?(?:(\d{1,7})s)?$/.exec(s)
  if (!s || !d) return undefined
  const secondes = Number(d[1] ?? 0) * 3600 + Number(d[2] ?? 0) * 60 + Number(d[3] ?? 0)
  return secondes <= JOUR ? s : '24h'
}

/** Source d'un téléchargement : Hugging Face seulement (« hf.co/auteur/dépôt:Q4_K_M » ou adresse huggingface.co). */
const SOURCE_HF = /^(?:hf\.co\/|https:\/\/huggingface\.co\/)[^\s\0-\x1f"'<>\\]{3,1900}$/

/** Téléchargement demandé par un appareil qui en a la permission, reconstruit champ par champ (agent/telechargement.ts). */
function nettoyerTelechargement(b: Obj): Obj | string {
  const model = modeleLumen(b.model)
  if (!model) return ERREUR_MODELE
  const source = typeof b.source === 'string' ? b.source.trim() : model.slice('lumen/'.length)
  if (!SOURCE_HF.test(source)) return 'Source invalide : un modèle de Hugging Face (hf.co/auteur/dépôt:Q4_K_M ou adresse huggingface.co).'
  const sortie: Obj = { model, source, stream: true }
  if (b.fichier !== undefined) {
    if (typeof b.fichier !== 'string' || !/^[\w.+-]{1,200}\.gguf$/i.test(b.fichier)) return 'Fichier invalide.'
    sortie.fichier = b.fichier
  }
  if (b.sha256 !== undefined) {
    const s = b.sha256 as Obj
    if (!s || typeof s !== 'object' || Array.isArray(s) || Object.keys(s).length > 16) return 'Empreintes invalides.'
    for (const [k, v] of Object.entries(s)) if (!/^[\w.+-]{1,200}$/.test(k) || typeof v !== 'string' || !/^[0-9a-f]{64}$/i.test(v)) return 'Empreintes invalides.'
    sortie.sha256 = { ...s }
  }
  if (typeof b.vision === 'boolean') sortie.vision = b.vision
  if (b.identifiant !== undefined) {
    if (typeof b.identifiant !== 'string' || !b.identifiant.trim() || b.identifiant.length > 200 || /[\0-\x1f]/.test(b.identifiant)) return 'Identifiant invalide.'
    sortie.identifiant = b.identifiant
  }
  return sortie
}

const SANS_PERMISSION =
  'Cet appareil n’a pas la permission de télécharger ni de supprimer des modèles sur l’ordinateur : elle se donne sur l’ordinateur lui-même (Réglages → Accès depuis le téléphone, sous le nom de l’appareil).'

// ---------- modèles pour le moteur du téléphone (copiés sur le téléphone par le jumelage)

/** Architectures que le moteur de poche (mobile/poche) sait faire tourner */
const ARCHITECTURES_POCHE = new Set(['qwen35', 'qwen3', 'qwen3moe', 'gemma4'])
type ModeleTelephone = { id: string; nom: string; fichier: string; octets: number; architecture: string; chemin: string }

/** general.architecture d'un GGUF (lu dans son en-tête) ; '' si illisible */
async function architectureGguf(chemin: string): Promise<string> {
  const f = await fs.open(chemin, 'r')
  try {
    const b = Buffer.alloc(1 << 16)
    const { bytesRead } = await f.read(b, 0, b.length, 0)
    if (bytesRead < 24 || b.toString('latin1', 0, 4) !== 'GGUF') return ''
    const cle = Buffer.from('general.architecture')
    const i = b.indexOf(cle)
    const j = i + cle.length
    // valeur : type (8 = chaîne), longueur sur 8 octets, texte
    if (i < 0 || j + 12 > bytesRead || b.readUInt32LE(j) !== 8) return ''
    const n = Number(b.readBigUInt64LE(j + 4))
    return n > 0 && n <= 64 && j + 12 + n <= bytesRead ? b.toString('utf8', j + 12, j + 12 + n) : ''
  } finally {
    await f.close()
  }
}

let modelesTelephone: { quand: number; liste: ModeleTelephone[] } | null = null

/** Les modèles de la bibliothèque qu'un téléphone peut faire tourner : un seul fichier GGUF (hors projecteur de vision
 *  « mmproj » et modèles en plusieurs morceaux), d'une architecture que lit le moteur de poche. Du plus petit au plus
 *  gros ; liste gardée 30 s. */
async function modelesPourTelephone(): Promise<ModeleTelephone[]> {
  if (modelesTelephone && Date.now() - modelesTelephone.quand < 30_000) return modelesTelephone.liste
  const liste: ModeleTelephone[] = []
  for (const d of await fs.readdir(BIBLIOTHEQUE, { withFileTypes: true }).catch(() => [])) {
    if (!d.isDirectory() || d.name.startsWith('.')) continue
    const dossier = path.join(BIBLIOTHEQUE, d.name)
    const ggufs = (await fs.readdir(dossier).catch(() => [] as string[])).filter((f) => /\.gguf$/i.test(f) && !/mmproj/i.test(f) && !/-\d{5}-of-\d{5}\.gguf$/i.test(f))
    if (ggufs.length !== 1) continue
    const chemin = path.join(dossier, ggufs[0])
    const st = await fs.stat(chemin).catch(() => null)
    if (!st?.isFile()) continue
    const architecture = await architectureGguf(chemin).catch(() => '')
    if (!ARCHITECTURES_POCHE.has(architecture)) continue
    liste.push({
      id: createHash('sha256').update(chemin).digest('base64url').slice(0, 22),
      nom: d.name,
      // « modele.gguf » : nommé d'après son dossier sur le téléphone
      fichier: /^mod[eè]le\.gguf$/i.test(ggufs[0]) ? `${d.name}.gguf` : ggufs[0],
      octets: st.size,
      architecture,
      chemin,
    })
  }
  liste.sort((a, b) => a.octets - b.octets)
  modelesTelephone = { quand: Date.now(), liste }
  return liste
}

async function routeTelephone(inst: Instance, req: IncomingMessage, res: ServerResponse, parTor = false) {
  const debut = Date.now()
  // Par le service .onion, tor relaie depuis 127.0.0.1 : l'adresse « tor » le classe dans Internet
  const ip = parTor ? 'tor' : ipDe(req)
  const route = (req.url ?? '/').split('?')[0]
  const methode = req.method ?? 'GET'
  const ligne: Ligne = { t: new Date().toISOString(), ip, appareil: null, methode, route: route.slice(0, 80), statut: 0, ms: 0, ...(estAdresseLocale(ip) ? {} : { internet: true }) }
  res.on('close', () => {
    ligne.statut = res.writableEnded ? res.statusCode : 499 // 499 : coupé avant la fin (arrêt, réseau, révocation)
    ligne.ms = Date.now() - debut
    journaliser(ligne)
  })

  // Blocage après trop d'échecs : pour un jumelage ou un jeton faux seulement. Un jeton valable (256 bits, rien à deviner)
  // passe toujours : sinon n'importe qui, par Tor (une seule adresse « tor » pour tous) ou depuis Internet (blocage de
  // toutes les adresses), couperait l'accès des appareils jumelés en échouant exprès
  const attente = bloquee(ip)
  const trop = () => envoyer(res, 429, { error: `Trop d’essais refusés : réessayez dans ${Math.ceil(attente / 60)} min.` }, { 'Retry-After': String(attente) })

  try {
    // ---- jumelage (sans jeton)
    if (route === '/v1/jumeler' && methode === 'POST') {
      if (attente) return trop()
      // À la maison (réseau de l'ordinateur) ; par Tor aussi, mais seulement pour le code d'un ORDINATEUR, ou celui
      // d'un téléphone créé pour Tor (leur lien porte l'adresse .onion ; code à usage unique, 3 h au plus, échecs Internet
      // plafonnés). Jamais depuis Internet en direct, ni pour le QR code ordinaire d'un téléphone.
      const permisParTor = ip === 'tor' && (codeEnCours?.ordinateur === true || codeEnCours?.tor === true)
      if (!estAdresseLocale(ip) && !permisParTor) return envoyer(res, 403, { error: 'Le jumelage se fait à la maison, sur le même réseau que l’ordinateur.' })
      const b = await lireCorps(req, 4096)
      const brut = typeof b.code === 'string' ? b.code.slice(0, 200) : ''
      // Code d'un ordinateur : saisi à la main, casse, espaces et tirets ignorés ; celui du QR code : tel quel
      const code = codeEnCours?.ordinateur ? normaliserCode(brut) : brut
      if (!codeEnCours || codeEnCours.expire < Date.now() || hacher(code) !== codeEnCours.empreinte) {
        echec(ip)
        return envoyer(res, 401, { error: 'Code de jumelage invalide ou expiré : affichez un nouveau code dans Lumen sur l’ordinateur (Réglages → Accès depuis le téléphone).' })
      }
      const codeOrdi = codeEnCours.ordinateur
      codeEnCours = null // usage unique
      const jeton = randomBytes(32).toString('base64url')
      const plateforme = typeof b.plateforme === 'string' && PLATEFORMES.has(b.plateforme) ? b.plateforme : 'autre'
      const nom = (typeof b.nom === 'string' && b.nom.trim() ? b.nom.trim() : ORDINATEURS.has(plateforme) ? 'Ordinateur' : 'Téléphone').slice(0, 60)
      // Synchronisation demandée par le Mac au jumelage (case cochée chez lui) : seulement un ordinateur, avec le code
      // d'un ordinateur créé ici ; elle se retire ici, appareil par appareil
      const synchro = b.synchro === true && codeOrdi && ORDINATEURS.has(plateforme)
      const a: Appareil = { id: randomBytes(6).toString('hex'), nom, plateforme, jeton: hacher(jeton), cree: new Date().toISOString(), vu: new Date().toISOString(), ip, gestion: false, synchro }
      etat.appareils.push(a)
      await ecrireEtat()
      ligne.appareil = a.id
      ligne.nom = a.nom
      return envoyer(res, 200, { jeton, appareil: { id: a.id, nom: a.nom }, pc: nomDuPc(), permissions: { gestion: false, synchro, pc: false } })
    }

    // ---- tout le reste : jeton d'un appareil jumelé
    const m = /^Bearer ([A-Za-z0-9_-]{20,100})$/.exec(req.headers.authorization ?? '')
    const appareil = m ? etat.appareils.find((x) => x.jeton === hacher(m[1])) : undefined
    if (!appareil) {
      if (attente) return trop()
      echec(ip)
      return envoyer(res, 401, { error: 'Cet appareil n’est plus autorisé par l’ordinateur : jumelez-le à nouveau depuis Lumen (Réglages).', revoque: true })
    }
    ligne.appareil = appareil.id
    ligne.nom = appareil.nom
    // Fichiers du téléphone : des centaines de morceaux à la suite, comptés à part (plafond plus large)
    const envoiFichier = route === '/v1/pc/fichier'
    if (depasse(envoiFichier ? `${appareil.id}:fichiers` : appareil.id, envoiFichier ? 1200 : estOrdinateur(appareil) ? REQUETES_PAR_MINUTE_ORDINATEUR : REQUETES_PAR_MINUTE))
      return envoyer(res, 429, { error: 'Trop de requêtes : patientez une minute.' }, { 'Retry-After': '60' })
    noterVu(appareil, ip)
    let actives = inst.actives.get(appareil.id)
    if (!actives) inst.actives.set(appareil.id, (actives = new Set()))
    const miennes = actives
    miennes.add(res)
    res.on('close', () => miennes.delete(res))

    if (route === '/v1/etat' && methode === 'GET') {
      const [ps, reglages, mat] = await Promise.all([listeModeles(inst, 'ps'), jsonDeLumen(inst, 'GET', '/lumen/api/reglages'), materiel()])
      const charges = Array.isArray(ps.json.models)
        ? (ps.json.models as Obj[]).map((x) => ({ name: x.name, size: x.size, size_vram: x.size_vram, expires_at: x.expires_at, context_length: x.context_length, attente: x.lumen_attente ?? 0 }))
        : []
      return envoyer(res, 200, {
        pc: nomDuPc(),
        appareil: { id: appareil.id, nom: appareil.nom },
        // l'adresse .onion à tous les appareils jumelés : l'appli Android passe par Tor (Tor intégré) loin de la maison
        adresses: adresses(),
        port: etat.port,
        memoire: reglages.json.memoire ?? null,
        charges,
        // mémoire et carte graphique de cet ordinateur (octets), pour l'ordinateur jumelé qui s'en sert comme serveur
        materiel: mat,
        // ce que cet appareil peut faire en plus de discuter et de changer de modèle (donné sur cet ordinateur seulement)
        // pc : agir sur cet ordinateur (outils de l'agent, VPN) ; fichiers : il reçoit les fichiers du téléphone
        permissions: { gestion: appareil.gestion === true, synchro: estOrdinateur(appareil) && appareil.synchro === true, pc: appareil.pc === true, fichiers: true },
        // pour que l'assistant du téléphone écrive des commandes et des chemins de CE système (seulement avec « pc »)
        ...(appareil.pc === true ? { systeme: { plateforme: process.platform, shell: process.platform === 'win32' ? 'PowerShell' : process.platform === 'darwin' ? 'zsh' : 'bash', dossier: os.homedir() } } : {}),
        web: etat.web,
        // le téléphone peut n'envoyer qu'une fois chaque photo (puis « ref:<empreinte> ») et demander le préchauffage
        images_ref: true,
        images_avance: true,
        prechauffage: true,
        // corps des requêtes compressés (gzip) acceptés
        gzip: true,
        // synchronisation des conversations et fichiers (/v1/synchro/…, agent/synchro-donnees.ts), version 1
        synchro: 1,
      })
    }

    if (route === '/v1/oublier' && methode === 'POST') {
      IMAGES_PAR_APPAREIL.delete(appareil.id)
      etat.appareils = etat.appareils.filter((x) => x.id !== appareil.id)
      await ecrireEtat()
      return envoyer(res, 200, {})
    }

    if (route === '/lumen/api/tags' && methode === 'GET') {
      const r = await listeModeles(inst, 'tags')
      const modeles = Array.isArray(r.json.models)
        ? (r.json.models as Obj[]).map((x) => ({
            name: x.name,
            model: x.model,
            size: x.size,
            modified_at: x.modified_at,
            details: x.details,
            capabilities: x.capabilities,
            memoire: x.memoire,
            // pour l'interface d'un ordinateur jumelé : nom d'origine (nom lisible), empreinte du fichier, alias, réglages
            // par défaut de la fiche (température…) ; rien d'autre de la fiche
            ...(typeof x.digest === 'string' ? { digest: x.digest } : {}),
            ...(typeof x.identifiant === 'string' ? { identifiant: x.identifiant } : {}),
            ...(typeof x.alias_de === 'string' ? { alias_de: x.alias_de } : {}),
            ...(x.params && typeof x.params === 'object' ? { params: Object.fromEntries(Object.entries(x.params as Obj).filter(([, v]) => typeof v === 'number')) } : {}),
          }))
        : []
      return envoyer(res, r.statut, r.statut === 200 ? { models: modeles } : r.json)
    }

    if (route === '/lumen/api/ps' && methode === 'GET') {
      const r = await listeModeles(inst, 'ps')
      const modeles = Array.isArray(r.json.models)
        ? (r.json.models as Obj[]).map((x) => ({ name: x.name, model: x.model, size: x.size, size_vram: x.size_vram, expires_at: x.expires_at, context_length: x.context_length, details: x.details, lumen_attente: x.lumen_attente ?? 0 }))
        : []
      return envoyer(res, r.statut, r.statut === 200 ? { models: modeles } : r.json)
    }

    // Capacités et gabarit d'un modèle (l'interface d'un ordinateur jumelé y règle sa discussion : réflexion, contexte)
    if (route === '/lumen/api/show' && methode === 'POST') {
      const b = await lireCorps(req, 4096)
      const modele = modeleLumen(b.model)
      if (!modele) return envoyer(res, 400, { error: ERREUR_MODELE })
      const cible = await cibleDe(inst, modele)
      const r = await jsonDeLumen(inst, 'POST', `${cible.chemin}/api/show`, { model: cible.modele })
      if (r.statut !== 200) return envoyer(res, r.statut, { error: String(r.json.error ?? `Erreur ${r.statut} du moteur de Lumen.`) })
      const j = r.json
      return envoyer(res, 200, {
        ...(typeof j.template === 'string' ? { template: j.template.slice(0, 200_000) } : {}),
        details: j.details,
        model_info: j.model_info,
        capabilities: j.capabilities,
        modified_at: j.modified_at,
        ...(typeof j.parameters === 'string' ? { parameters: j.parameters.slice(0, 4000) } : {}),
        ...(typeof j.identifiant === 'string' ? { identifiant: j.identifiant } : {}),
      })
    }

    // Changer de modèle à distance : charger un modèle (son processus démarre, rien n'est généré ; la réponse attend
    // qu'il soit prêt) ou le décharger (keep_alive 0 : son processus s'arrête et rend sa mémoire). Un modèle chargé
    // ainsi reste gardé keep_alive (30 min par défaut, 24 h au plus) ; le moteur décharge lui-même le moins récemment
    // utilisé s'il manque de mémoire
    if (route === '/lumen/api/generate' && methode === 'POST') {
      const b = await lireCorps(req, 8192)
      const modele = modeleLumen(b.model)
      if (!modele) return envoyer(res, 400, { error: ERREUR_MODELE })
      if (b.prompt !== undefined && b.prompt !== '') return envoyer(res, 400, { error: 'Seuls le chargement et le déchargement d’un modèle passent par ici ; la discussion passe par /lumen/api/chat.' })
      ligne.modele = modele
      const decharger = b.keep_alive === 0 || b.keep_alive === '0'
      if (!decharger) {
        const tags = await listeModeles(inst, 'tags')
        if (!(Array.isArray(tags.json.models) ? (tags.json.models as Obj[]) : []).some((x) => x.name === modele)) return envoyer(res, 404, { error: 'Modèle inconnu de Lumen sur cet ordinateur.' })
      }
      const garde = decharger ? 0 : gardeDistante(b.keep_alive)
      const cible = await cibleDe(inst, modele)
      const r = await jsonDeLumen(inst, 'POST', `${cible.chemin}/api/generate`, { model: cible.modele, ...(garde !== undefined ? { keep_alive: garde } : {}) })
      if (r.statut !== 200) return envoyer(res, r.statut, { error: String(r.json.error ?? `Erreur ${r.statut} du moteur de Lumen.`) })
      return envoyer(res, 200, { model: modele, created_at: new Date().toISOString(), response: '', done: true, done_reason: decharger ? 'unload' : 'load' })
    }

    // Télécharger ou supprimer un modèle : seulement si cet appareil en a la permission (coupée par défaut)
    if ((route === '/lumen/api/pull' && methode === 'POST') || (route === '/lumen/api/delete' && methode === 'DELETE')) {
      if (!appareil.gestion) return envoyer(res, 403, { error: SANS_PERMISSION, permission: 'gestion' })
      if (route === '/lumen/api/delete') {
        const b = await lireCorps(req, 4096)
        const modele = modeleLumen(b.model)
        if (!modele) return envoyer(res, 400, { error: ERREUR_MODELE })
        ligne.modele = modele
        if ((await cibleDe(inst, modele)).chemin === '/strata') return envoyer(res, 400, { error: 'Ce modèle se gère avec Strata, sur l’ordinateur lui-même.' })
        const r = await jsonDeLumen(inst, 'DELETE', '/lumen/api/delete', { model: modele })
        return envoyer(res, r.statut, r.statut === 200 ? {} : { error: String(r.json.error ?? `Erreur ${r.statut} du moteur de Lumen.`) })
      }
      const d = nettoyerTelechargement(await lireCorps(req, 64 * 1024))
      if (typeof d === 'string') return envoyer(res, 400, { error: d })
      ligne.modele = String(d.model)
      const amont = await versLumen(inst, 'POST', '/lumen/api/pull', d)
      // Progression relayée telle quelle (NDJSON). Appareil parti (« Annuler », réseau perdu, révocation) ou permission
      // retirée : le téléchargement s'arrête comme dans Lumen, et reprendra là où il s'est arrêté
      let miens = TELECHARGEMENTS.get(appareil.id)
      if (!miens) TELECHARGEMENTS.set(appareil.id, (miens = new Set()))
      const enCours = miens
      enCours.add(res)
      res.on('close', () => {
        enCours.delete(res)
        if (!res.writableEnded) amont.destroy()
      })
      res.writeHead(amont.statusCode ?? 502, { 'Content-Type': String(amont.headers['content-type'] ?? 'application/x-ndjson'), 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' })
      res.flushHeaders()
      relayerMoteur(amont, res, estOrdinateur(appareil))
      return
    }

    // Préchauffage : le téléphone demande le modèle avant d'écrire (modèle choisi, appli ouverte). Un simple chargement
    // ne suffit pas pour un gros modèle (27B dense : 23 s au premier mot malgré lui, les poids lus du disque au premier
    // passage) : une discussion d'un mot, avec les consignes et les outils que le téléphone enverra, fait ce premier
    // passage et laisse au moteur l'état « consignes lues » (instantané repris au vrai message). En arrière-plan : le
    // téléphone n'attend pas
    if (route === '/v1/prechauffer' && methode === 'POST') {
      const b = await lireCorps(req, 1024 * 1024)
      const modele = typeof b.model === 'string' ? b.model.slice(0, 200) : ''
      if (!modele) return envoyer(res, 400, { error: 'Modèle manquant.' })
      ligne.modele = modele
      const [tags, ps] = await Promise.all([listeModeles(inst, 'tags'), listeModeles(inst, 'ps')])
      const noms = (Array.isArray(tags.json.models) ? (tags.json.models as Obj[]) : []).map((x) => x.name)
      if (!noms.includes(modele)) return envoyer(res, 404, { error: 'Modèle inconnu de Lumen sur cet ordinateur.' })
      const dejaCharge = (Array.isArray(ps.json.models) ? (ps.json.models as Obj[]) : []).some((x) => x.name === modele)
      const consignes = (Array.isArray(b.messages) ? (b.messages as Obj[]) : []).filter((m) => m?.role === 'system').slice(0, 2)
      const essai = nettoyerDiscussion({ model: modele, messages: [...consignes, { role: 'user', content: '.' }], tools: b.tools, think: b.think }, limitesDe(appareil))
      if (typeof essai === 'string') return envoyer(res, 400, { error: essai })
      const cible = await cibleDe(inst, modele)
      // un seul préchauffage à la fois par modèle et par consignes
      const cle = `${modele}\n${createHash('sha256').update(JSON.stringify([essai.messages, essai.tools ?? null, essai.think ?? null])).digest('hex')}`
      if (!PRECHAUFFAGES.has(cle)) {
        PRECHAUFFAGES.add(cle)
        void jsonDeLumen(inst, 'POST', `${cible.chemin}/api/chat`, { ...essai, model: cible.modele, stream: false, keep_alive: '30m', options: { num_predict: 1 } })
          .catch(() => undefined)
          .finally(() => PRECHAUFFAGES.delete(cle))
      }
      return envoyer(res, 202, { modele, charge: dejaCharge })
    }

    // Photos envoyées en avance (dès qu'elles sont jointes, pendant qu'on écrit la question) : gardées comme celles
    // d'un message, le message ne porte ensuite que leur empreinte. Loin de la maison, l'envoi d'une photo (0,5 à 2 s
    // en 4G) ne retarde plus la réponse
    if (route === '/v1/images' && methode === 'POST') {
      const b = await lireCorps(req)
      const images = Array.isArray(b.images) ? b.images : []
      if (!images.length || images.length > 4) return envoyer(res, 400, { error: 'De 1 à 4 photos à la fois.' })
      const cache = imagesDe(appareil.id)
      const refs: string[] = []
      for (const i of images) {
        if (typeof i !== 'string' || i.length > 16 * 1024 * 1024 || !BASE64.test(i)) return envoyer(res, 400, { error: 'Image invalide (JPEG ou PNG en base64 attendu).' })
        garderImage(cache, i)
        refs.push(createHash('sha256').update(i).digest('hex'))
      }
      return envoyer(res, 200, { refs })
    }

    if (route === '/lumen/api/reglages' && methode === 'GET') {
      const r = await jsonDeLumen(inst, 'GET', '/lumen/api/reglages')
      return envoyer(res, r.statut, r.json)
    }
    if (route === '/lumen/api/reglages' && methode === 'POST') {
      const b = await lireCorps(req, 1024)
      if (b.memoire !== 'auto' && b.memoire !== 'rapide' && b.memoire !== 'econome') return envoyer(res, 400, { error: 'Mode de mémoire inconnu : « auto », « rapide » ou « econome ».' })
      const r = await jsonDeLumen(inst, 'POST', '/lumen/api/reglages', { memoire: b.memoire })
      return envoyer(res, r.statut, r.json)
    }

    if (route === '/lumen/api/telechargements' && methode === 'GET') {
      const r = await jsonDeLumen(inst, 'GET', '/lumen/api/bibliotheque')
      return envoyer(res, r.statut, r.statut === 200 ? { telechargements: r.json.telechargements ?? [] } : r.json)
    }

    if (route === '/lumen/api/chat' && methode === 'POST') {
      const manquantes: string[] = []
      const corps = nettoyerDiscussion(await lireCorps(req, limitesDe(appareil).corps), limitesDe(appareil), imagesDe(appareil.id), manquantes)
      if (typeof corps === 'string') return envoyer(res, 400, { error: corps })
      if (manquantes.length) return envoyer(res, 409, { error: 'Photos à renvoyer (oubliées par l’ordinateur).', manquantes })
      ligne.modele = String(corps.model)
      // Une réponse à la fois par appareil : la nouvelle remplace l'ancienne (appli relancée, réseau changé…)
      inst.discussions.get(appareil.id)?.destroy()
      inst.discussions.set(appareil.id, res)
      // Réponse ouverte tout de suite : le téléphone sait que l'ordinateur a reçu sa demande. Tant que le moteur n'a rien
      // envoyé (modèle à charger : jusqu'à quelques minutes pour un gros ; lecture d'un long prompt), une ligne
      // { lumen_attente: secondes, chargement } toutes les 2 s : le téléphone l'affiche, et la connexion reste vivante
      // (box, 4G). Une erreur du moteur arrive ensuite en ligne { error }, comme les autres erreurs de la discussion.
      res.writeHead(200, { 'Content-Type': 'application/x-ndjson', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' })
      res.flushHeaders()
      const debut = Date.now()
      let chargement = false
      const signe = () => {
        if (!res.writableEnded) res.write(`${JSON.stringify({ lumen_attente: Math.round((Date.now() - debut) / 1000), chargement })}\n`)
      }
      let attente: ReturnType<typeof setInterval> | null = setInterval(signe, 2000)
      const arreterAttente = () => {
        if (attente) clearInterval(attente)
        attente = null
      }
      res.on('close', arreterAttente)
      void listeModeles(inst, 'ps')
        .then((ps) => {
          const charges = Array.isArray(ps.json.models) ? (ps.json.models as Obj[]).map((x) => x.name) : []
          chargement = !charges.includes(corps.model)
          if (chargement && attente) signe()
        })
        .catch(() => undefined)
      let amont: IncomingMessage
      try {
        const cible = await cibleDe(inst, String(corps.model))
        amont = await versLumen(inst, 'POST', `${cible.chemin}/api/chat`, { ...corps, model: cible.modele })
      } catch (e) {
        arreterAttente()
        const code = (e as { code?: string }).code
        return void res.end(`${JSON.stringify({ error: code === 'ECONNREFUSED' ? 'Lumen ne répond pas sur cet ordinateur.' : `Erreur de l’accès distant : ${(e as Error).message}` })}\n`)
      }
      // Téléphone parti (bouton « Arrêter », réseau perdu, révocation) : on coupe aussi le moteur
      res.on('close', () => {
        if (inst.discussions.get(appareil.id) === res) inst.discussions.delete(appareil.id)
        if (!res.writableEnded) amont.destroy()
      })
      if (res.destroyed) return void amont.destroy()
      if ((amont.statusCode ?? 502) !== 200) {
        const morceaux: Buffer[] = []
        for await (const c of amont) morceaux.push(c as Buffer)
        arreterAttente()
        let message = `Erreur ${amont.statusCode} du moteur de Lumen.`
        try {
          message = String((JSON.parse(Buffer.concat(morceaux).toString('utf8')) as Obj).error ?? message)
        } catch {
          /* corps illisible */
        }
        return void res.end(`${JSON.stringify({ error: message })}\n`)
      }
      amont.once('data', arreterAttente)
      amont.on('end', arreterAttente)
      relayerMoteur(amont, res, estOrdinateur(appareil))
      return
    }

    // ---- Internet par cet ordinateur, pour les outils du téléphone : recherche, lecture d'une page publique
    if ((route === '/v1/web/recherche' || route === '/v1/web/page') && methode === 'POST') {
      if (!etat.web) return envoyer(res, 403, { error: 'Recherche sur Internet désactivée dans Lumen (Réglages → Accès depuis le téléphone).' })
      const b = await lireCorps(req, 8192)
      // Téléphone parti (« Arrêter », réseau perdu, révocation) : la recherche s'arrête aussi
      const ctl = new AbortController()
      res.on('close', () => {
        if (!res.writableEnded) ctl.abort()
      })
      if (route === '/v1/web/recherche') {
        const question = typeof b.question === 'string' ? b.question.trim().slice(0, 400) : ''
        if (!question) return envoyer(res, 400, { error: 'Question manquante.' })
        const r = await rechercher(question, {
          max: Math.min(8, Math.max(1, Math.round(Number(b.max)) || 5)),
          ville: typeof b.ville === 'string' ? b.ville.trim().slice(0, 100) : undefined,
          signal: ctl.signal,
          ...(b.meteo === true ? { sources: ['open-meteo' as const] } : {}),
        })
        return envoyer(res, 200, { ok: r.ok, output: r.output, resultats: r.resultats.map((x) => ({ titre: x.titre, url: x.url, source: NOMS[x.source] })) })
      }
      const p = await lirePage(typeof b.url === 'string' ? b.url.trim().slice(0, 2000) : '', { signal: ctl.signal })
      return envoyer(res, 200, p.ok ? { ok: true, url: p.url, titre: p.titre, output: p.output } : { ok: false, output: p.output })
    }

    // ---- modèles que le téléphone peut faire tourner lui-même : liste, et copie du fichier (à la maison seulement)
    if (route === '/v1/telephone/modeles' && methode === 'GET') {
      const liste = await modelesPourTelephone()
      return envoyer(res, 200, { modeles: liste.map((m) => ({ id: m.id, nom: m.nom, fichier: m.fichier, octets: m.octets, architecture: m.architecture })) })
    }
    if (route === '/v1/telephone/modele' && methode === 'GET') {
      if (!estAdresseLocale(ip)) return envoyer(res, 403, { error: 'La copie d’un modèle se fait à la maison, sur le même réseau que l’ordinateur.' })
      const id = new URL(req.url ?? '/', 'https://lumen').searchParams.get('id') ?? ''
      const m = (await modelesPourTelephone()).find((x) => x.id === id)
      if (!m) return envoyer(res, 404, { error: 'Modèle introuvable sur cet ordinateur.' })
      ligne.modele = m.nom
      const plage = /^bytes=(\d+)-$/.exec(String(req.headers.range ?? ''))
      const debut = plage ? Number(plage[1]) : 0
      if (debut >= m.octets && m.octets > 0) return envoyer(res, 416, { error: 'Copie déjà complète.' }, { 'Content-Range': `bytes */${m.octets}` })
      res.writeHead(plage ? 206 : 200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(m.octets - debut),
        'Accept-Ranges': 'bytes',
        'Cache-Control': 'no-store',
        ...(plage ? { 'Content-Range': `bytes ${debut}-${m.octets - 1}/${m.octets}` } : {}),
      })
      const flux = createReadStream(m.chemin, { start: debut, highWaterMark: 1 << 20 })
      res.on('close', () => flux.destroy())
      flux.on('error', () => res.destroy())
      flux.pipe(res)
      return
    }

    // ---- le téléphone agit sur ce PC (agent/distant-pc.ts) : outils de l'agent et VPN avec la permission « pc »
    // (refus sinon, là-bas) ; fichiers du téléphone reçus pour tout appareil jumelé
    if (route === '/v1/pc/outil' || envoiFichier) {
      if (req.method !== 'POST') return envoyer(res, 405, { error: 'POST attendu' })
      const b = await lireCorps(req)
      const qui = { id: appareil.id, nom: appareil.nom, pc: appareil.pc === true, ip }
      const r = envoiFichier ? await morceauRecu(qui, b) : await outilDistant(qui, b)
      return envoyer(res, r.statut, r.donnees)
    }

    // ---- synchronisation des conversations, projets et fichiers joints : un ordinateur qui en a la permission
    if (route.startsWith('/v1/synchro/')) {
      if (!estOrdinateur(appareil)) return envoyer(res, 403, { error: 'La synchronisation est réservée aux ordinateurs jumelés.' })
      if (!appareil.synchro)
        return envoyer(res, 403, {
          error: 'Cet ordinateur n’a pas la permission de synchroniser les conversations et fichiers : elle se donne sur le PC (Réglages → Accès depuis le téléphone, sous le nom de cet ordinateur).',
          permission: 'synchro',
        })
      return await routeSynchroPc({ id: appareil.id, nom: appareil.nom }, route.slice('/v1/synchro'.length), req, res)
    }

    return envoyer(res, 404, { error: 'Route inconnue ou interdite à distance.' })
  } catch (e) {
    const statut = (e as { statut?: number }).statut
    if (statut) return envoyer(res, statut, { error: (e as Error).message })
    if ((e as { code?: string }).code === 'ECONNREFUSED') return envoyer(res, 503, { error: 'Lumen ne répond pas sur cet ordinateur.' })
    return envoyer(res, 500, { error: `Erreur de l’accès distant : ${(e as Error).message}` })
  }
}

/** Serveur HTTPS de l'accès distant ; `parTor` : l'écouteur que dessert le service .onion. */
function creerServeur(inst: Instance, cle: string, cert: string, parTor: boolean): https.Server {
  const serveur = https.createServer({ key: cle, cert, minVersion: 'TLSv1.2' }, (req, res) => void routeTelephone(inst, req, res, parTor))
  serveur.headersTimeout = 20_000
  serveur.maxConnections = 64
  serveur.requestTimeout = 120_000 // réception de la requête (images comprises) ; la réponse en flux n'a pas de limite
  // Connexion gardée 75 s entre deux requêtes (5 s par défaut) : loin de la maison, chaque nouvelle connexion chiffrée
  // coûte deux à trois allers-retours (150 à 400 ms en 4G) ; le téléphone garde les siennes plus longtemps encore
  serveur.keepAliveTimeout = 75_000
  serveur.on('connection', (s: Socket) => {
    // chaque jeton part tout de suite (pas d'attente de Nagle pour regrouper les petits paquets)
    s.setNoDelay(true)
    inst.sockets.add(s)
    s.on('close', () => inst.sockets.delete(s))
  })
  return serveur
}

async function demarrer(inst: Instance): Promise<void> {
  if (inst.serveur) return
  const { cle, cert } = await certificat()
  const serveur = creerServeur(inst, cle, cert, false)
  // IPv4 et IPv6 (« :: », double pile) ; IPv4 seulement si l'IPv6 est coupé sur cet ordinateur
  const ecouter = (hote: string) =>
    new Promise<void>((resolve, reject) => {
      serveur.once('error', reject)
      serveur.listen({ port: etat.port, host: hote, ipv6Only: false }, () => {
        serveur.off('error', reject)
        resolve()
      })
    })
  // LUMEN_DISTANT_HOTE (essais, scripts/banc-jumelage.ts) : une seule adresse, 127.0.0.1 par exemple : rien d'ouvert sur
  // le réseau
  const hoteImpose = process.env.LUMEN_DISTANT_HOTE
  if (hoteImpose) await ecouter(hoteImpose)
  else
    await ecouter('::').catch((e: Error & { code?: string }) => {
      if (e.code === 'EADDRINUSE') throw e
      return ecouter('0.0.0.0')
    })
  serveur.on('error', (e) => (inst.erreur = e.message))
  inst.serveur = serveur
  inst.erreur = null
  appliquerEveil()
  if (etat.internet) void ouvrirInternet(inst)
  if (etat.tor) void demarrerTor(inst)
}

/**
 * Accès par Tor : un écouteur HTTPS sur 127.0.0.1 (port libre), puis tor avec un service .onion qui y mène (port
 * virtuel : celui de l'accès distant, pour que les ordinateurs jumelés n'aient pas à le connaître). L'adresse est lue
 * tout de suite ; joignable une fois tor connecté et le service publié (une minute environ la première fois).
 */
async function demarrerTor(inst: Instance): Promise<void> {
  const t = inst.tor
  if (!inst.serveur || t.proc || t.etat === 'demarrage') return
  const gen = t.generation
  const perime = () => gen !== t.generation || G.instance !== inst
  t.etat = 'demarrage'
  t.erreur = null
  try {
    const { cle, cert } = await certificat()
    const serveur = creerServeur(inst, cle, cert, true)
    await new Promise<void>((ok, ko) => {
      serveur.once('error', ko)
      serveur.listen({ port: 0, host: '127.0.0.1' }, () => (serveur.off('error', ko), ok()))
    })
    if (perime()) return void serveur.close()
    t.serveur = serveur
    const port = (serveur.address() as AddressInfo).port
    const dossier = path.join(DOSSIER, 'tor')
    const service = path.join(dossier, 'service')
    await fs.mkdir(service, { recursive: true, mode: 0o700 })
    if (process.platform !== 'win32') await fs.chmod(service, 0o700) // tor refuse un dossier de service lisible par d'autres
    const proc = await lancerTor({
      dossier,
      lignes: ['SocksPort 0', `HiddenServiceDir ${JSON.stringify(service)}`, `HiddenServicePort ${etat.port} 127.0.0.1:${port}`],
      surFin: (p) => {
        if (t.proc !== p) return
        t.proc = null
        if (t.etat !== 'arrete') Object.assign(t, { etat: 'erreur', erreur: p.erreur ? `Tor s’est arrêté : ${p.erreur}` : 'Tor s’est arrêté.' })
      },
    })
    if (perime()) return void (await proc.arreter())
    t.proc = proc
    t.onion = await lireOnion(service)
    await proc.pret
    if (perime()) return
    t.etat = 'pret'
  } catch (e) {
    if (perime()) return
    const message = (e as Error).message
    await arreterTor(inst)
    Object.assign(t, { etat: 'erreur', erreur: message })
  }
}

async function arreterTor(inst: Instance): Promise<void> {
  const t = inst.tor as AccesTor | undefined
  if (!t) return // instance laissée par une version précédente (rechargement de Vite pendant une mise à jour)
  t.generation++
  const { proc, serveur } = t
  Object.assign(t, { proc: null, serveur: null, etat: 'arrete', erreur: null })
  if (proc) await proc.arreter() // attendu : un nouveau tor sur le même dossier ne démarre pas tant que l'ancien vit
  if (serveur) await new Promise<void>((r) => serveur.close(() => r()))
}

/**
 * Accès depuis Internet : trouve la box (UPnP), lit son adresse publique, redirige le port vers cet ordinateur, et
 * recommence toutes les 20 min (bail d'une heure renouvelé, adresse publique tenue à jour). Sans box UPnP : l'IPv6 et
 * l'adresse indiquée par l'utilisateur restent proposées au téléphone.
 */
async function ouvrirInternet(inst: Instance): Promise<void> {
  const n = inst.internet
  n.minuterie ??= setInterval(() => void ouvrirInternet(inst), 20 * 60_000)
  try {
    n.box ??= await trouverBox()
    if (!n.box) {
      n.erreur = 'Box sans UPnP (ou UPnP désactivé) : redirigez vous-même le port dans la box, ou passez par l’IPv6.'
      return
    }
    const ip = await adressePublique(n.box)
    if (adresseNonPublique(ip)) {
      n.ip = null
      n.erreur = `La box n’a pas d’adresse publique propre (${ip} : réseau partagé de l’opérateur). Demandez une IPv4 publique à votre opérateur, ou passez par l’IPv6.`
      return
    }
    n.bail = await ouvrirPort(n.box, etat.port)
    n.ip = ip
    n.ouvert = true
    if (!etat.regle) {
      etat.regle = true
      await ecrireEtat()
    }
    n.erreur = null
  } catch (e) {
    n.box = null // box changée ou redémarrée : nouvelle découverte la prochaine fois
    n.erreur = `Box : ${(e as Error).message}`
  }
}

/** Referme le port de la box (si Lumen l'avait ouvert) et arrête le renouvellement. */
async function fermerInternet(inst: Instance): Promise<void> {
  const n = inst.internet
  if (n.minuterie) clearInterval(n.minuterie)
  n.minuterie = null
  if (n.ouvert || etat.regle) {
    // Box retrouvée si besoin (règle laissée par un arrêt brutal) ; règle oubliée seulement une fois retirée
    const box = n.box ?? (await trouverBox().catch(() => null))
    const retiree = box ? await fermerPort(box, etat.port).then(() => true, () => false) : false
    if (retiree && etat.regle) {
      etat.regle = false
      await ecrireEtat()
    }
  }
  Object.assign(n, { ouvert: false, ip: null, erreur: null, bail: 0 })
}

/**
 * Ordinateur gardé éveillé tant que l'accès distant de l'instance en cours écoute et que l'option le veut ; rendu dès
 * que l'un des deux cesse. L'arrêt d'une instance remplacée (rechargement de Vite) ne rend rien si la nouvelle écoute.
 */
function appliquerEveil(): void {
  garderEveille(!!G.instance?.serveur && etat.eveil)
}

async function arreter(inst: Instance): Promise<void> {
  const s = inst.serveur
  inst.serveur = null
  appliquerEveil()
  await fermerInternet(inst)
  await arreterTor(inst)
  if (!s) return
  for (const sock of inst.sockets) sock.destroy()
  inst.sockets.clear()
  inst.discussions.clear()
  inst.actives.clear()
  await new Promise<void>((r) => s.close(() => r()))
}

const messagePort = (e: Error & { code?: string }) => (e.code === 'EADDRINUSE' ? `Le port ${etat.port} est déjà utilisé par un autre programme.` : e.message)

// ---------- page Réglages (serveur de Lumen, 127.0.0.1)

const LOCAL = /^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/
const BOUCLE = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1'])

/** Requête de la page Réglages de Lumen sur cet ordinateur (aussi pour celles du PC distant, agent/pc-distant.ts). */
export function estLocal(req: IncomingMessage): boolean {
  // La connexion elle-même vient de cet ordinateur (adresse de la socket : un en-tête Host se falsifie, elle non),
  // même si le serveur de Lumen écoutait un jour sur le réseau (vite --host)
  if (!BOUCLE.has(req.socket.remoteAddress ?? '')) return false
  const hote = req.headers.host ?? ''
  if (!LOCAL.test(hote)) return false // pas de « DNS rebinding »
  // Origin, s'il y en a un, exactement celui de Lumen (même hôte, même port), et pas d'appel d'un autre site : jamais
  // une autre page servie en local (localhost:3000, ComfyUI sur 127.0.0.1:8188…). Vite accorde la pré-vérification CORS
  // à toute origine localhost (server.cors par défaut) : l'en-tête x-lumen-distant seul ne la retient pas
  const origine = req.headers.origin
  if (origine) {
    try {
      if (new URL(origine).host !== hote) return false
    } catch {
      return false
    }
  }
  const site = req.headers['sec-fetch-site']
  if (site && site !== 'same-origin' && site !== 'none') return false
  return req.headers['x-lumen-distant'] === '1'
}

async function vueEtat(inst: Instance) {
  let empreinte: string | null = null
  try {
    empreinte = empreinteDe(await fs.readFile(F_CERT, 'utf8'))
  } catch {
    /* pas encore créé */
  }
  // L'appli ouverte demande l'état du PC toutes les 15 s : vu il y a moins de 45 s = en ligne
  const enLigne = (a: Appareil) => (inst.actives.get(a.id)?.size ?? 0) > 0 || (!!a.vu && Date.now() - Date.parse(a.vu) < 45_000)
  const synchros = etatAppareils()
  return {
    actif: !!inst.serveur,
    demande: etat.actif,
    port: etat.port,
    pc: nomDuPc(),
    adresses: adresses(),
    empreinte,
    erreur: inst.erreur,
    appareils: etat.appareils.map((a) => ({
      id: a.id,
      nom: a.nom,
      plateforme: a.plateforme,
      ordinateur: estOrdinateur(a),
      gestion: a.gestion === true,
      synchro: estOrdinateur(a) && a.synchro === true,
      pc: a.pc === true,
      // synchronisation avec cet ordinateur : dernière, éléments reçus et envoyés, erreur, en attente de changements
      ...(synchros[a.id] ? { synchroEtat: synchros[a.id] } : {}),
      cree: a.cree,
      vu: a.vu,
      ip: a.ip,
      enLigne: enLigne(a),
    })),
    web: etat.web,
    internet: {
      demande: etat.internet,
      box: inst.internet.box?.nom ?? null,
      ip: inst.internet.ip,
      ouvert: inst.internet.ouvert,
      bail: inst.internet.bail,
      erreur: inst.internet.erreur,
      ipv6: etat.internet ? ipv6Publiques() : [],
      publique: etat.publique,
      ipLocale: inst.internet.box?.ipLocale ?? adresses().find((a) => a.type === 'reseau')?.ip ?? null,
    },
    tor: {
      demande: etat.tor,
      etat: inst.tor.etat,
      progression: inst.tor.proc?.progression ?? 0,
      onion: etat.tor ? inst.tor.onion : null,
      erreur: inst.tor.erreur,
      installe: !!trouverTor(),
    },
    eveil: { demande: etat.eveil, ...etatVeille() },
    demarrage: await etatDemarrage(),
    journal: (await journalRecent(60)).reverse(),
  }
}

async function routeReglages(inst: Instance, req: Connect.IncomingMessage, res: ServerResponse) {
  if (!estLocal(req)) return envoyer(res, 403, { error: 'Réservé à la page Réglages de Lumen sur cet ordinateur.' })
  const route = (req.url ?? '/').split('?')[0]
  try {
    await lireEtat()
    if (req.method === 'GET' && route === '/etat') return envoyer(res, 200, await vueEtat(inst))
    if (req.method !== 'POST') return envoyer(res, 405, { error: 'Méthode non prise en charge' })
    const b = await lireCorps(req, 4096)

    if (route === '/activer') {
      etat.actif = b.actif === true
      await ecrireEtat()
      if (etat.actif) await demarrer(inst).catch((e: Error) => void (inst.erreur = messagePort(e)))
      else {
        codeEnCours = null
        await arreter(inst)
        inst.erreur = null
      }
      return envoyer(res, 200, await vueEtat(inst))
    }

    if (route === '/internet') {
      if (typeof b.publique === 'string') {
        const p = b.publique.trim()
        if (p && !NOM_PUBLIC.test(p)) return envoyer(res, 400, { error: 'Adresse publique invalide : une adresse IP ou un nom de domaine.' })
        etat.publique = p
      }
      if (typeof b.actif === 'boolean') etat.internet = b.actif
      await ecrireEtat()
      if (!etat.internet) await fermerInternet(inst)
      else if (inst.serveur) await ouvrirInternet(inst)
      return envoyer(res, 200, await vueEtat(inst))
    }

    if (route === '/tor') {
      if (typeof b.actif !== 'boolean') return envoyer(res, 400, { error: 'Attendu : {"actif": true|false}.' })
      etat.tor = b.actif
      await ecrireEtat()
      if (!etat.tor) await arreterTor(inst)
      else if (inst.serveur) void demarrerTor(inst)
      return envoyer(res, 200, await vueEtat(inst))
    }

    if (route === '/jumelage') {
      if (!inst.serveur) return envoyer(res, 409, { error: 'Activez d’abord l’accès depuis le téléphone.' })
      const { empreinte } = await certificat()
      // Un ordinateur (le Lumen d'un Mac) : code court à saisir ; un téléphone : code du QR code
      const ordinateur = b.ordinateur === true
      // Un téléphone loin de la maison ({"tor": true}) : son lien porte l'adresse .onion, et le code passe par Tor
      const tor = !ordinateur && b.tor === true
      if (tor && !(etat.tor && inst.tor.onion)) return envoyer(res, 409, { error: 'Activez d’abord l’accès par Tor.' })
      const code = ordinateur ? codeOrdinateur() : randomBytes(16).toString('base64url')
      // Toujours à usage unique ; réseau local seulement, sauf le code d'un ordinateur et celui d'un téléphone pour Tor
      // (aussi par Tor), seuls à pouvoir demander plus de 5 minutes
      const minutes = Number(b.minutes)
      const duree = (ordinateur || tor) && Number.isFinite(minutes) && minutes > 0 ? Math.min(minutes * 60_000, DUREE_CODE_ORDINATEUR_MAX) : DUREE_CODE
      codeEnCours = { empreinte: hacher(code), expire: Date.now() + duree, ordinateur, tor }
      const lien = new URL('lumen://jumeler')
      lien.searchParams.set('v', '1')
      lien.searchParams.set('n', nomDuPc().slice(0, 40))
      // QR code lisible facilement : au plus 2 adresses locales, le nom Bonjour, l'adresse publique (box ou indiquée)
      // et 1 IPv6 ; le téléphone reçoit les autres à sa première connexion (/v1/etat)
      const toutes = adresses()
      const choisies = [
        ...toutes.filter((a) => a.type === 'reseau').slice(0, 2),
        ...toutes.filter((a) => a.type === 'prive').slice(0, 1),
        ...toutes.filter((a) => a.type === 'nom').slice(0, 1),
        ...toutes.filter((a) => a.type === 'internet' && !a.ip.includes(':')).slice(0, 2),
        ...toutes.filter((a) => a.type === 'internet' && a.ip.includes(':')).slice(0, 1),
        // l'adresse .onion : pour un ordinateur, ou un téléphone jumelé par Tor
        ...(ordinateur || tor ? toutes.filter((a) => a.type === 'tor').slice(0, 1) : []),
      ]
      lien.searchParams.set('a', choisies.map((a) => a.ip).join(','))
      lien.searchParams.set('p', String(etat.port))
      lien.searchParams.set('e', empreinte)
      lien.searchParams.set('c', code)
      const texte = lien.toString()
      const expire = new Date(codeEnCours.expire).toISOString()
      if (ordinateur) {
        // À recopier sur l'autre ordinateur (Réglages → PC distant), ou le lien à coller
        return envoyer(res, 200, {
          lien: texte,
          expire,
          code: (code.match(/.{4}/g) ?? [code]).join('-'),
          empreinte,
          empreinte_courte: empreinteCourte(empreinte),
          adresses: choisies,
          port: etat.port,
          pc: nomDuPc(),
        })
      }
      return envoyer(res, 200, { lien: texte, svg: qrSvg(texte), expire })
    }

    // Permission de télécharger et de supprimer des modèles depuis cet appareil (coupée par défaut) ; permission de
    // synchroniser les conversations et fichiers (ordinateurs seulement, coupée par défaut)
    if (route === '/permission') {
      const a = etat.appareils.find((x) => x.id === b.id)
      if (!a) return envoyer(res, 404, { error: 'Appareil inconnu' })
      if (typeof b.synchro === 'boolean') {
        if (b.synchro && !estOrdinateur(a)) return envoyer(res, 400, { error: 'La synchronisation est réservée aux ordinateurs.' })
        a.synchro = b.synchro
        await ecrireEtat()
        // Retirée : ses requêtes de synchronisation en cours sont coupées tout de suite
        if (!a.synchro) couperSynchro(a.id)
        return envoyer(res, 200, await vueEtat(inst))
      }
      // Agir sur ce PC depuis l'appareil (outils de l'agent, VPN) : téléphones comme ordinateurs, coupée par défaut
      if (typeof b.pc === 'boolean') {
        a.pc = b.pc
        await ecrireEtat()
        return envoyer(res, 200, await vueEtat(inst))
      }
      if (typeof b.gestion !== 'boolean') return envoyer(res, 400, { error: 'Permission attendue : {"id", "gestion" | "synchro" | "pc": true|false}.' })
      a.gestion = b.gestion
      await ecrireEtat()
      // Retirée : ses téléchargements en cours s'arrêtent tout de suite (ils reprendront si on la lui redonne)
      if (!a.gestion) {
        for (const r of TELECHARGEMENTS.get(a.id) ?? []) r.destroy()
        TELECHARGEMENTS.delete(a.id)
      }
      return envoyer(res, 200, await vueEtat(inst))
    }

    if (route === '/web') {
      etat.web = b.actif === true
      await ecrireEtat()
      return envoyer(res, 200, await vueEtat(inst))
    }

    // Empêcher la mise en veille tant que l'accès écoute (actif par défaut) : appliqué tout de suite
    if (route === '/eveil') {
      if (typeof b.actif !== 'boolean') return envoyer(res, 400, { error: 'Attendu : {"actif": true|false}.' })
      etat.eveil = b.actif
      await ecrireEtat()
      appliquerEveil()
      return envoyer(res, 200, await vueEtat(inst))
    }

    // Démarrer Lumen avec Windows (coupé par défaut) : raccourci du dossier Démarrage, retiré quand on coupe
    if (route === '/demarrage') {
      if (typeof b.actif !== 'boolean') return envoyer(res, 400, { error: 'Attendu : {"actif": true|false}.' })
      await reglerDemarrage(b.actif)
      return envoyer(res, 200, await vueEtat(inst))
    }

    if (route === '/revoquer') {
      const id = typeof b.id === 'string' ? b.id : ''
      const avant = etat.appareils.length
      etat.appareils = etat.appareils.filter((a) => a.id !== id)
      if (etat.appareils.length === avant) return envoyer(res, 404, { error: 'Appareil inconnu' })
      await ecrireEtat()
      // Effet immédiat : ses réponses en cours sont coupées
      for (const r of inst.actives.get(id) ?? []) r.destroy()
      inst.actives.delete(id)
      inst.discussions.delete(id)
      IMAGES_PAR_APPAREIL.delete(id)
      debits.delete(id)
      couperSynchro(id)
      return envoyer(res, 200, await vueEtat(inst))
    }

    return envoyer(res, 404, { error: 'Introuvable' })
  } catch (e) {
    return envoyer(res, (e as { statut?: number }).statut ?? 500, { error: (e as Error).message })
  }
}

type ServeurVite = { middlewares: Connect.Server; httpServer: unknown; config: { server: { port?: number }; preview: { port?: number } } }

/**
 * Monte l'accès depuis le téléphone dans le serveur Vite (dev et preview) : routes de la page Réglages sous /distant,
 * et serveur HTTPS démarré si l'utilisateur l'a activé. Un redémarrage du serveur Vite (fichier agent/*.ts modifié)
 * arrête le serveur HTTPS de l'instance précédente avant d'ouvrir le sien (même port).
 */
export function accesDistant(): Plugin {
  const monter = (server: ServeurVite, apercu: boolean) => {
    const local = server.httpServer as Server | null
    const precedente = G.instance
    const inst: Instance = {
      serveur: null,
      sockets: new Set(),
      actives: new Map(),
      discussions: new Map(),
      erreur: null,
      internet: { box: null, ip: null, ouvert: false, bail: 0, erreur: null, minuterie: null },
      tor: { proc: null, serveur: null, etat: 'arrete', onion: null, erreur: null, generation: 0 },
      portLocal: () => {
        const a = local?.address()
        return a && typeof a === 'object' ? a.port : ((apercu ? server.config.preview.port : server.config.server.port) ?? (apercu ? 4173 : 5173))
      },
    }
    G.instance = inst
    server.middlewares.use('/distant', (req, res) => void routeReglages(inst, req, res))
    local?.on('close', () => void arreter(inst))
    void (async () => {
      if (precedente) await arreter(precedente)
      await lireEtat()
      // Règle UPnP laissée par un arrêt brutal alors que l'accès Internet n'est plus voulu : retirée tout de suite
      if (etat.regle && !(etat.actif && etat.internet)) await fermerInternet(inst)
      if (etat.actif && G.instance === inst) await demarrer(inst).catch((e: Error) => void (inst.erreur = messagePort(e)))
    })()
  }
  return {
    name: 'lumen-acces-distant',
    configureServer: (s) => monter(s, false),
    configurePreviewServer: (s) => monter(s, true),
  }
}
