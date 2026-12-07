// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Un PC distant comme serveur : le Lumen de cet ordinateur (un Mac, par exemple) se sert des modèles du Lumen d'un
 * autre ordinateur (le PC à la carte graphique), à la maison comme dehors, par l'accès distant de ce PC
 * (agent/distant.ts, Réglages → « Accès depuis le téléphone », à activer sur le PC). Aucun service tiers.
 *
 * Jumelage (Réglages → « PC distant », src/components/PcDistant.tsx), à la maison, ou de partout par Tor si le PC l'a activé : le
 * lien « lumen://jumeler?… » copié sur le PC (Réglages → Accès depuis le téléphone → « Jumeler un ordinateur »), ou à
 * la main : adresse du PC, code (12 signes, usage unique, 5 min) et empreinte de son certificat (les 24 premiers
 * chiffres hexadécimaux affichés par le PC, ou l'empreinte complète du lien). Lumen ouvre une connexion
 * chiffrée vers le PC et vérifie l'empreinte de son certificat AVANT d'envoyer quoi que ce soit ; puis il échange le
 * code contre un jeton propre à cet ordinateur. Gardés ici : le jeton, l'empreinte complète (épinglée : tout autre
 * certificat est refusé, même sur un Wi-Fi public, et rien ne lui est envoyé), les adresses du PC.
 *
 * Moteur « pc/ » de l'interface (src/lib/ollama.ts) : les modèles du PC s'appellent ici « pc/lumen/… » et passent par
 * /pc/api/…, relayés vers le PC, qui refait chaque requête champ par champ (liste blanche d'agent/distant.ts) :
 *   GET  /pc/api/tags, /pc/api/ps   modèles du PC, modèles chargés sur le PC. Interrogations de fond : réponse en 4 s
 *                                   (2,5 s) au plus ; PC injoignable : sa dernière liste de modèles reste à l'écran
 *                                   (le modèle choisi ne change pas tout seul), aucun modèle chargé
 *   POST /pc/api/show               capacités et gabarit d'un modèle
 *   POST /pc/api/chat               discussion en flux, images comprises. Les outils (mode Agent, Web, Labo) restent
 *                                   ceux de CET ordinateur : le PC ne fait que générer le texte, les actions se font ici
 *   POST /pc/api/generate           charger (keep_alive) ou décharger (keep_alive 0) un modèle du PC
 *   POST /pc/api/pull, DELETE /pc/api/delete   télécharger, supprimer un modèle sur le PC : seulement si le PC donne
 *                                   cette permission à cet ordinateur (coupée par défaut, à donner sur le PC)
 *   GET/POST /pc/api/reglages       mode mémoire du moteur du PC
 * Garde : connexion locale, Host local, Origin exactement celui de Lumen, requêtes qui agissent en JSON seulement
 * (requeteLocale). Réponses en flux : arrêtées si le PC reste muet 90 s (il donne signe de vie toutes les 15 s).
 *
 * Routes de la page Réglages (comme agent/distant.ts : connexion locale, en-tête x-lumen-distant) :
 *   GET  /pc-distant/etat[?forcer=1]       PC jumelé, connexion (adresse, maison ou Internet), état du PC (modèles
 *                                          chargés, mémoire, carte graphique, permissions)
 *   POST /pc-distant/jumeler {lien} ou {adresse, port, code, empreinte} (+ synchro: true : demande au PC la permission
 *                                          de synchroniser les conversations et fichiers, agent/synchro.ts)
 *   POST /pc-distant/oublier               retire cet ordinateur du PC (s'il répond) et oublie le PC ici
 *   POST /pc-distant/adresse {adresse, retirer?}   adresse de plus pour le joindre dehors : nom ou IP publique, « hôte:port »
 *   POST /pc-distant/prechauffer {model}   charge un modèle du PC et lui fait faire son premier passage, en arrière-plan
 *
 * Adresses : la dernière qui a marché d'abord, puis celles du réseau local, du lien, du nom, d'Internet (données par
 * le PC dans /v1/etat quand l'accès depuis Internet y est activé) et celles ajoutées ici. Lumen les essaie en cascade
 * (une nouvelle toutes les 300 ms, ou dès qu'une échoue ; la première qui répond avec le bon certificat gagne) : à la
 * maison le Wi-Fi répond tout de suite, dehors l'adresse publique.
 *
 * Par Tor, sans toucher à la box du PC : quand le PC a activé l'accès par Tor, il donne aussi son adresse .onion. Elle
 * est essayée en dernier ; Lumen lance alors son propre client tor (agent/tor.ts, port SOCKS sur 127.0.0.1, dossier
 * pc-distant/tor), arrêté après 30 min sans usage. Le certificat reste épinglé et vérifié de la même façon. Comptez
 * 10 à 60 s pour la toute première connexion (tor rejoint son réseau, puis le service du PC), une à deux secondes
 * ensuite pour chaque requête.
 *
 * Fichier : <LUMEN_ETAT_DIR ou ~/.lumen>/pc-distant/pc.json (droits 600 : il contient le jeton).
 */
import type { Connect, Plugin } from 'vite'
import http, { type IncomingMessage, type ServerResponse } from 'node:http'
import net from 'node:net'
import tls, { type TLSSocket } from 'node:tls'
import { createHash } from 'node:crypto'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { gzipSync } from 'node:zlib'
import { ETAT_DIR } from './bibliotheque'
import { estAdresseLocale, estLocal, nomDuPc } from './distant'
import { connecterSocks, estOnion, lancerTor, type Tor } from './tor'

const DOSSIER = path.join(ETAT_DIR, 'pc-distant')
const FICHIER = path.join(DOSSIER, 'pc.json')
const PREFIXE = 'pc/'
const PORT_DEFAUT = 5180
/** Une adresse de plus essayée toutes les 300 ms tant qu'aucune n'a répondu. */
const ETALEMENT_MS = 300
const DELAI_CONNEXION_MS = 5000
/** Par Tor : rejoindre le réseau (première fois), trouver le service du PC, puis TLS à travers trois relais. */
const DELAI_ONION_MS = 60_000
/** Client tor arrêté après ce temps sans connexion par Tor. */
const TOR_INACTIF_MS = 30 * 60_000
const MAX_REPONSE = 32 * 1024 * 1024
const MAX_CORPS = 64 * 1024 * 1024
/** Corps compressés au-delà (le PC les accepte : historique long, photos) */
const COMPRESSION_OCTETS = 16 * 1024
/** Réponse en flux : le PC donne signe de vie toutes les 15 s au moins ; muet 90 s (LUMEN_PC_SILENCE_S), il est perdu. */
const silenceMax = () => (Number(process.env.LUMEN_PC_SILENCE_S) || 90) * 1000
/** Une ligne de réponse (un morceau de texte, un appel d'outil) ne dépasse pas cette taille. */
const MAX_LIGNE = 16 * 1024 * 1024

type Obj = Record<string, unknown>
type Adresse = { ip: string; type: string }

type Pc = {
  nom: string
  port: number
  /** Jeton propre à cet ordinateur, donné par le PC au jumelage. */
  jeton: string
  /** SHA-256 du certificat du PC (DER, base64url) : tout autre certificat est refusé. */
  empreinte: string
  appareil: { id: string; nom: string }
  /** Adresses données par le PC (et par le lien de jumelage). */
  adresses: Adresse[]
  /** Ajoutées ici : nom de domaine, adresse publique, « hôte:port » (port redirigé autrement par la box). */
  manuelles: string[]
  /** « hôte:port » qui a répondu la dernière fois : essayé en premier. */
  derniere: string | null
  jumele: string
  /** Le PC a retiré l'accès de cet ordinateur (401) : plus rien ne lui est demandé. */
  revoque: boolean
  /** Dernière liste de ses modèles (déjà renommés « pc/… ») : montrée quand il est injoignable. */
  modeles: Obj[]
}

type Connexion = {
  etat: 'inconnu' | 'ok' | 'injoignable' | 'empreinte' | 'revoque'
  /** « hôte:port » joint. */
  adresse: string | null
  /** Joint par Internet (pas par le réseau local). */
  internet: boolean
  /** Joint par Tor (adresse .onion du PC). */
  tor: boolean
  /** Temps de connexion (TCP + TLS), ms. */
  ms: number | null
  erreur: string | null
  quand: number
}

class ErreurPc extends Error {
  statut: number
  code: 'reseau' | 'delai' | 'empreinte' | 'injoignable' | 'revoque' | 'aucun' | 'refus'
  constructor(message: string, statut = 502, code: ErreurPc['code'] = 'reseau') {
    super(message)
    this.statut = statut
    this.code = code
  }
}

// ---------- état sur disque

let pc: Pc | null = null
let lecture: Promise<void> | null = null
const connexion: Connexion = { etat: 'inconnu', adresse: null, internet: false, tor: false, ms: null, erreur: null, quand: 0 }

/** Nom d'hôte : IPv4, IPv6 (sans crochets), nom de domaine. */
const HOTE = /^(?=.{1,253}$)(?:[A-Za-z0-9-]+\.)*[A-Za-z0-9-]+$|^[0-9a-fA-F:.]{2,45}$/

/** « hôte », « hôte:port », « [IPv6]:port » ou IPv6 seule ; null si illisible. */
function lireHotePort(s: string, portDefaut: number): { hote: string; port: number } | null {
  const t = s.trim()
  let hote = t
  let port = portDefaut
  const v6 = /^\[([0-9a-fA-F:.]+)\](?::(\d{1,5}))?$/.exec(t)
  if (v6) {
    hote = v6[1]
    if (v6[2]) port = Number(v6[2])
  } else if ((t.match(/:/g) ?? []).length === 1) {
    const [h, p] = t.split(':')
    hote = h
    port = Number(p)
  }
  if (!HOTE.test(hote) || !Number.isInteger(port) || port < 1 || port > 65535) return null
  return { hote, port }
}

const cleDe = (hote: string, port: number) => `${hote.includes(':') ? `[${hote}]` : hote}:${port}`

function valider(v: unknown): Pc | null {
  const p = v as Partial<Pc> | null
  if (!p || typeof p.jeton !== 'string' || !/^[A-Za-z0-9_-]{20,100}$/.test(p.jeton) || typeof p.empreinte !== 'string' || !/^[A-Za-z0-9_-]{43}$/.test(p.empreinte)) return null
  return {
    nom: typeof p.nom === 'string' && p.nom ? p.nom.slice(0, 60) : 'PC',
    port: Number.isInteger(p.port) && p.port! > 0 && p.port! < 65536 ? p.port! : PORT_DEFAUT,
    jeton: p.jeton,
    empreinte: p.empreinte,
    appareil: p.appareil && typeof p.appareil.id === 'string' ? { id: p.appareil.id, nom: String(p.appareil.nom ?? '') } : { id: '', nom: '' },
    adresses: Array.isArray(p.adresses)
      ? p.adresses.filter((a) => a && typeof a.ip === 'string' && !!lireHotePort(a.ip, PORT_DEFAUT)).map((a) => ({ ip: a.ip, type: String(a.type ?? '') })).slice(0, 16)
      : [],
    manuelles: Array.isArray(p.manuelles) ? p.manuelles.filter((m) => typeof m === 'string' && !!lireHotePort(m, PORT_DEFAUT)).slice(0, 8) : [],
    derniere: typeof p.derniere === 'string' ? p.derniere : null,
    jumele: typeof p.jumele === 'string' ? p.jumele : new Date().toISOString(),
    revoque: p.revoque === true,
    modeles: Array.isArray(p.modeles) ? p.modeles.filter((m) => m && typeof m === 'object').slice(0, 300) : [],
  }
}

function lireEtat(): Promise<void> {
  lecture ??= fs
    .readFile(FICHIER, 'utf8')
    .then((t) => void (pc = valider(JSON.parse(t))))
    .catch(() => void (pc = null))
  return lecture
}

let ecriture: Promise<void> = Promise.resolve()
function ecrireEtat(): Promise<void> {
  const contenu = pc ? JSON.stringify(pc, null, 2) : null
  ecriture = ecriture
    .then(async () => {
      if (contenu === null) return fs.rm(FICHIER, { force: true })
      await fs.mkdir(DOSSIER, { recursive: true, mode: 0o700 })
      const tmp = `${FICHIER}.${process.pid}.tmp`
      await fs.writeFile(tmp, contenu, { mode: 0o600 })
      await fs.rename(tmp, FICHIER)
    })
    .catch(() => undefined)
  return ecriture
}

// ---------- connexion au PC : certificat vérifié AVANT tout envoi

type Cible = { hote: string; port: number; cle: string }

const ORDRE: Record<string, number> = { reseau: 0, lien: 1, prive: 2, nom: 3, internet: 5, tor: 6 }

/** Adresses à essayer : la dernière qui a marché, celles du réseau local, celles ajoutées à la main, puis Internet. Une
 *  adresse peut porter son port (« hôte:port », « [IPv6]:port ») ; sinon celui du PC. */
function ciblesDe(p: Pick<Pc, 'adresses' | 'port' | 'manuelles' | 'derniere'>): Cible[] {
  const liste: Cible[] = []
  const ajouter = (texte: string) => {
    const c = lireHotePort(texte, p.port)
    if (!c) return
    const cle = cleDe(c.hote, c.port)
    if (!liste.some((x) => x.cle === cle)) liste.push({ ...c, cle })
  }
  // une adresse .onion passe toujours en dernier, quel que soit son type (lien, ajoutée à la main) : la plus lente
  const rang = (texte: string, r: number) => (estOnion(lireHotePort(texte, p.port)?.hote ?? '') ? 6 : r)
  const toutes = [...p.adresses.map((a) => ({ texte: a.ip, rang: rang(a.ip, ORDRE[a.type] ?? 4) })), ...p.manuelles.map((m) => ({ texte: m, rang: rang(m, 3.5) }))]
  if (p.derniere) ajouter(p.derniere)
  for (const a of toutes.sort((x, y) => x.rang - y.rang)) ajouter(a.texte)
  return liste.slice(0, 24)
}

const empreinteDe = (der: Buffer) => createHash('sha256').update(der).digest('base64url')
/** Les 24 premiers chiffres hexadécimaux de l'empreinte, par groupes de 4 : comme le PC les affiche. */
const empreinteCourte = (e: string) => (Buffer.from(e, 'base64url').toString('hex').slice(0, 24).toUpperCase().match(/.{4}/g) ?? []).join(' ')

// ---------- client tor (adresses .onion) : un seul, partagé, gardé d'un rechargement de Vite à l'autre

type ClientTor = { tor: Tor | null; lancement: Promise<Tor> | null; dernier: number; veille: ReturnType<typeof setInterval> | null }
const CT = ((globalThis as Obj).__lumenPcTor ??= { tor: null, lancement: null, dernier: 0, veille: null }) as ClientTor

/** Port SOCKS du client tor, lancé au besoin (prêt : connecté au réseau Tor). */
async function socksTor(): Promise<number> {
  CT.dernier = Date.now()
  if (!CT.tor || CT.tor.fini) {
    CT.lancement ??= lancerTor({ dossier: path.join(DOSSIER, 'tor'), lignes: ['SocksPort 127.0.0.1:auto ExtendedErrors', 'ClientOnly 1'], delai: DELAI_ONION_MS })
      .then((t) => (CT.tor = t))
      .finally(() => (CT.lancement = null))
    await CT.lancement
  }
  const t = CT.tor!
  try {
    await t.pret
  } catch (e) {
    // Pas connecté à temps (premier démarrage lent, réseau coupé) : ce tor est arrêté et oublié, la requête suivante en
    // relance un (son dossier garde ce qu'il a déjà appris du réseau). Sinon l'échec resterait acquis jusqu'au
    // redémarrage de Lumen : tor continue de tourner, mais `pret` est rejeté pour de bon
    if (CT.tor === t) CT.tor = null
    await t.arreter()
    throw e
  }
  if (!t.socks) throw new Error('Tor n’a pas ouvert son port local')
  CT.veille ??= setInterval(() => {
    if (Date.now() - CT.dernier < TOR_INACTIF_MS) return
    if (CT.veille) clearInterval(CT.veille)
    CT.veille = null
    const ancien = CT.tor
    CT.tor = null
    void ancien?.arreter()
  }, 60_000)
  CT.veille.unref?.()
  return t.socks
}

/** Connexion TLS à `c` ; le certificat est vérifié par `accepte` avant que le socket ne serve à quoi que ce soit. Il
 *  n'est lisible que pendant « secureConnect » (Node le libère ensuite, avec TLS 1.3) : on le rend avec le socket.
 *  Adresse .onion : par le client tor (SOCKS), délai plus long. */
function ouvrir(c: Cible, accepte: (der: Buffer) => boolean): Promise<{ socket: TLSSocket; der: Buffer }> {
  const onion = estOnion(c.hote)
  return new Promise((ok, ko) => {
    let s: TLSSocket | null = null
    let fini = false
    const terminer = (e: ErreurPc | null, r?: { socket: TLSSocket; der: Buffer }) => {
      if (fini) return
      fini = true
      clearTimeout(minuterie)
      if (e) {
        s?.destroy()
        return ko(e)
      }
      ok(r!)
    }
    const minuterie = setTimeout(() => terminer(new ErreurPc(`${c.cle} : pas de réponse${onion ? ' par Tor' : ''}`, 504, 'delai')), onion ? DELAI_ONION_MS : DELAI_CONNEXION_MS)
    const brancher = (sock: TLSSocket) => {
      s = sock
      if (fini) return void sock.destroy()
      sock.once('secureConnect', () => {
        const der = sock.getPeerX509Certificate()?.raw
        if (!der || !accepte(der)) return terminer(new ErreurPc(`${c.cle} : certificat différent de celui du PC`, 502, 'empreinte'))
        sock.setNoDelay(true)
        terminer(null, { socket: sock, der })
      })
      sock.on('error', (e: Error & { code?: string }) => terminer(new ErreurPc(`${c.cle} : ${e.code ?? e.message}`, 502, 'reseau')))
    }
    // Certificat auto-signé du PC : pas d'autorité à consulter, c'est l'empreinte épinglée qui fait foi (ci-dessus)
    if (!onion) return brancher(tls.connect({ host: c.hote, port: c.port, rejectUnauthorized: false, ...(net.isIP(c.hote) ? {} : { servername: c.hote }) }))
    socksTor()
      .then((port) => connecterSocks(port, c.hote, c.port, DELAI_ONION_MS))
      .then(
        (brut) => (fini ? brut.destroy() : brancher(tls.connect({ socket: brut, rejectUnauthorized: false }))),
        (e: Error) => terminer(new ErreurPc(`${c.cle} : ${e.message}`, 502, 'reseau')),
      )
  })
}

function resumer(echecs: ErreurPc[]): ErreurPc {
  if (echecs.some((e) => e.code === 'empreinte'))
    return new ErreurPc(
      'Le PC a répondu avec un autre certificat que celui du jumelage : ce n’est pas lui (réseau inconnu ?), ou son accès distant a été réinstallé. Rien ne lui a été envoyé. Si vous avez réinstallé Lumen sur le PC, jumelez-le à nouveau.',
      502,
      'empreinte',
    )
  const essais = echecs.slice(0, 4).map((e) => e.message).join(' ; ')
  return new ErreurPc(
    `PC injoignable (${essais}${echecs.length > 4 ? ' ; …' : ''}). Est-il allumé, Lumen ouvert et l’accès distant activé ? Hors de chez vous, l’accès depuis Internet doit être activé sur le PC (ou ajoutez ici son adresse publique).`,
    503,
    'injoignable',
  )
}

/** Essaie les adresses en cascade ; la première qui répond avec un certificat accepté gagne, les autres sont fermées. */
function connecter(cibles: Cible[], accepte: (der: Buffer) => boolean): Promise<{ socket: TLSSocket; der: Buffer; cible: Cible; ms: number }> {
  const debut = Date.now()
  if (!cibles.length) return Promise.reject(new ErreurPc('Aucune adresse connue pour le PC : ajoutez-en une (Réglages → PC distant).', 503, 'aucun'))
  return new Promise((ok, ko) => {
    let fini = false
    let suivant = 0
    const echecs: ErreurPc[] = []
    let minuterie: ReturnType<typeof setTimeout> | null = null
    const lancer = () => {
      if (minuterie) clearTimeout(minuterie)
      minuterie = null
      if (fini || suivant >= cibles.length) return
      const c = cibles[suivant++]
      ouvrir(c, accepte).then(
        ({ socket, der }) => {
          if (fini) return void socket.destroy()
          fini = true
          if (minuterie) clearTimeout(minuterie)
          ok({ socket, der, cible: c, ms: Date.now() - debut })
        },
        (e: ErreurPc) => {
          echecs.push(e)
          if (fini) return
          if (echecs.length === cibles.length) {
            fini = true
            return ko(resumer(echecs))
          }
          lancer() // celle-ci a échoué : la suivante sans attendre
        },
      )
      if (suivant < cibles.length) minuterie = setTimeout(lancer, ETALEMENT_MS)
    }
    lancer()
  })
}

/** Requête HTTP sur un socket déjà vérifié (jeton seulement après la vérification du certificat). Corps JSON, ou
 *  octets bruts (Buffer : tranche d'un fichier joint, agent/synchro.ts). */
function envoyerSur(socket: TLSSocket, c: Cible, methode: string, chemin: string, corps: unknown, jeton: string | null, signal?: AbortSignal, entetes: Record<string, string> = {}): Promise<IncomingMessage> {
  const octets = Buffer.isBuffer(corps)
  const brut = corps === undefined ? undefined : octets ? corps : Buffer.from(JSON.stringify(corps))
  const gz = !octets && brut && brut.length > COMPRESSION_OCTETS ? gzipSync(brut) : null
  const donnees = gz ?? brut
  return new Promise((ok, ko) => {
    const r = http.request(
      {
        host: c.hote,
        port: c.port,
        method: methode,
        path: chemin,
        createConnection: () => socket,
        headers: {
          Host: c.cle,
          Accept: 'application/json',
          ...(jeton ? { Authorization: `Bearer ${jeton}` } : {}),
          ...(donnees ? { 'Content-Type': octets ? 'application/octet-stream' : 'application/json', 'Content-Length': String(donnees.length), ...(gz ? { 'Content-Encoding': 'gzip' } : {}) } : {}),
          ...entetes,
        },
      },
      ok,
    )
    r.on('error', (e) => ko(new ErreurPc(signal?.aborted ? 'Annulé' : `Connexion au PC coupée : ${e.message}`, 502, 'reseau')))
    if (signal) {
      if (signal.aborted) r.destroy()
      else signal.addEventListener('abort', () => r.destroy(), { once: true })
    }
    r.end(donnees)
  })
}

/** Par où le PC a été joint : Tor (adresse .onion, le socket local est celui de tor), sinon Internet ou la maison. */
function joint(c: Cible, socket: TLSSocket): Pick<Connexion, 'internet' | 'tor'> {
  if (estOnion(c.hote)) return { internet: true, tor: true }
  return { internet: !estAdresseLocale(socket.remoteAddress ?? ''), tor: false }
}

function noter(etat: Connexion['etat'], o: Partial<Connexion> = {}) {
  Object.assign(connexion, { etat, quand: Date.now(), ...o })
}

type Options = {
  signal?: AbortSignal
  /** Interrogation de fond : pas de nouvel essai 10 s après un échec. */
  presse?: boolean
  /** En-têtes de plus (synchronisation : Range, réponse compressée). */
  entetes?: Record<string, string>
}

/**
 * Requête au PC `p` : connexion (adresses en cascade, certificat épinglé), puis la requête avec son jeton. L'état de la
 * connexion n'est noté que si `p` est toujours le PC jumelé (il a pu être oublié, ou remplacé, pendant l'attente).
 */
async function requeteSur(p: Pc, methode: string, chemin: string, corps?: unknown, o: Options = {}): Promise<IncomingMessage> {
  if (p.revoque) throw new ErreurPc('Le PC a retiré l’accès de cet ordinateur : jumelez-le à nouveau (Réglages → PC distant).', 401, 'revoque')
  if (o.presse && pc === p && (connexion.etat === 'injoignable' || connexion.etat === 'empreinte') && Date.now() - connexion.quand < 10_000)
    throw new ErreurPc(connexion.erreur ?? 'PC injoignable', 503, 'injoignable')
  let c: Awaited<ReturnType<typeof connecter>>
  try {
    c = await connecter(ciblesDe(p), (der) => empreinteDe(der) === p.empreinte)
  } catch (e) {
    const err = e as ErreurPc
    if (pc === p) noter(err.code === 'empreinte' ? 'empreinte' : 'injoignable', { erreur: err.message, adresse: null, ms: null })
    throw err
  }
  if (pc === p) {
    noter('ok', { adresse: c.cible.cle, ...joint(c.cible, c.socket), ms: c.ms, erreur: null })
    if (p.derniere !== c.cible.cle) {
      p.derniere = c.cible.cle
      void ecrireEtat()
    }
  }
  return envoyerSur(c.socket, c.cible, methode, chemin, corps, p.jeton, o.signal, o.entetes)
}

/** Requête au PC jumelé ; rend aussi ce PC, pour que la réponse ne s'applique qu'à lui. */
async function requete(methode: string, chemin: string, corps?: unknown, o: Options = {}): Promise<{ rep: IncomingMessage; p: Pc }> {
  await lireEtat()
  const p = pc
  if (!p) throw new ErreurPc('Aucun PC jumelé : Réglages → PC distant.', 409, 'aucun')
  return { rep: await requeteSur(p, methode, chemin, corps, o), p }
}

async function lireJson(r: IncomingMessage): Promise<Obj> {
  const morceaux: Buffer[] = []
  let n = 0
  for await (const c of r as AsyncIterable<Buffer>) {
    n += c.length
    if (n > MAX_REPONSE) {
      r.destroy()
      throw new ErreurPc('Réponse du PC trop volumineuse.', 502)
    }
    morceaux.push(c)
  }
  try {
    const v = JSON.parse(Buffer.concat(morceaux).toString('utf8')) as unknown
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {}
  } catch {
    return { error: 'Réponse illisible du PC.' }
  }
}

/** 401 « revoque » : le PC `p` a retiré l'accès de cet ordinateur (Réglages du PC) ; on ne lui demande plus rien. Sans
 *  effet si `p` n'est plus le PC jumelé (réponse d'un PC oublié entre-temps). */
function verifierRevocation(p: Pc, statut: number, json: Obj) {
  if (statut !== 401 || json.revoque !== true || pc !== p || p.revoque) return
  p.revoque = true
  noter('revoque', { erreur: String(json.error ?? 'Accès retiré par le PC.') })
  void ecrireEtat()
}

async function jsonPc(methode: string, chemin: string, corps?: unknown, o?: Options): Promise<{ statut: number; json: Obj; p: Pc }> {
  const { rep, p } = await requete(methode, chemin, corps, o)
  const json = await lireJson(rep)
  const statut = rep.statusCode ?? 502
  verifierRevocation(p, statut, json)
  return { statut, json, p }
}

// ---------- pour la synchronisation des conversations et fichiers avec le PC (agent/synchro.ts)

/** Requête au PC jumelé (adresses en cascade, certificat épinglé, jeton) ; corps JSON ou octets bruts (Buffer). */
export async function requetePcSynchro(methode: string, chemin: string, corps?: unknown, o: Options = {}): Promise<IncomingMessage> {
  return (await requete(methode, chemin, corps, o)).rep
}

/** Le PC jumelé : une clé propre à lui (empreinte de son certificat : la même après un nouveau jumelage), son nom, la
 *  connexion (maison, Internet, Tor). null : aucun PC jumelé. */
export async function etatPcSynchro(): Promise<{ cle: string; nom: string; revoque: boolean; connexion: Pick<Connexion, 'etat' | 'internet' | 'tor' | 'erreur' | 'quand'> } | null> {
  await lireEtat()
  if (!pc) return null
  return {
    cle: createHash('sha256').update(pc.empreinte).digest('hex').slice(0, 16),
    nom: pc.nom,
    revoque: pc.revoque,
    connexion: { etat: connexion.etat, internet: connexion.internet, tor: connexion.tor, erreur: connexion.erreur, quand: connexion.quand },
  }
}

/** Réponse du PC à une requête de synchronisation : un 401 « revoque » le note (plus rien ne lui est demandé). */
export function noterReponsePc(statut: number, json: Obj) {
  if (pc) verifierRevocation(pc, statut, json)
}

// ---------- listes gardées (interrogations de fond de l'interface : modèles chargés toutes les 4 s, liste toutes les 30 s)

type Liste = { quand: number; modeles: Obj[] }
const listes: Record<'tags' | 'ps', { valeur: Liste | null; vol: Promise<Liste> | null }> = { tags: { valeur: null, vol: null }, ps: { valeur: null, vol: null } }
const VALIDITE = { tags: 15_000, ps: 3000 }
const ATTENTE = { tags: 4000, ps: 2500 }

const nomPc = (n: unknown) => (typeof n === 'string' && n.startsWith(PREFIXE + 'lumen/') && n.length <= 320 ? n.slice(PREFIXE.length) : null)
const nomIci = (n: unknown) => (typeof n === 'string' ? PREFIXE + n : n)

function renommer(modeles: unknown): Obj[] {
  return (Array.isArray(modeles) ? (modeles as Obj[]) : [])
    .filter((m) => m && typeof m === 'object' && typeof m.name === 'string')
    .map((m) => ({ ...m, name: nomIci(m.name), model: nomIci(m.model ?? m.name), ...(typeof m.alias_de === 'string' ? { alias_de: nomIci(m.alias_de) } : {}) }))
}

function oublierListes() {
  for (const l of Object.values(listes)) {
    l.valeur = null
    l.vol = null
  }
  etatDistant = null
}

/** Liste des modèles (tags) ou des modèles chargés (ps) du PC, gardée quelques secondes, rendue à temps même si le PC
 *  tarde : sinon sa dernière liste de modèles (aucun modèle chargé), et la réponse met la liste à jour plus tard. */
async function lister(quoi: 'tags' | 'ps'): Promise<Obj[]> {
  const l = listes[quoi]
  if (l.valeur && Date.now() - l.valeur.quand < VALIDITE[quoi]) return l.valeur.modeles
  if (!l.vol) {
    const vol: Promise<Liste> = jsonPc('GET', `/lumen/api/${quoi}`, undefined, { presse: true })
      .then(({ statut, json, p }) => {
        if (statut !== 200) throw new ErreurPc(String(json.error ?? `Erreur ${statut} du PC.`), statut)
        const v = { quand: Date.now(), modeles: renommer(json.models) }
        if (pc !== p) return v // PC oublié ou remplacé pendant la requête : rien n'est gardé
        l.valeur = v
        if (quoi === 'tags' && JSON.stringify(p.modeles) !== JSON.stringify(v.modeles)) {
          p.modeles = v.modeles
          void ecrireEtat()
        }
        return v
      })
      .finally(() => {
        if (l.vol === vol) l.vol = null
      })
    l.vol = vol
  }
  const secours = quoi === 'tags' ? (l.valeur?.modeles ?? pc?.modeles ?? []) : []
  let minuterie: ReturnType<typeof setTimeout> | undefined
  const tard = new Promise<Obj[]>((r) => (minuterie = setTimeout(() => r(secours), ATTENTE[quoi])))
  return Promise.race([l.vol.then((v) => v.modeles, () => secours), tard]).finally(() => clearTimeout(minuterie))
}

// ---------- serveur local : utilitaires

function envoyer(res: ServerResponse, statut: number, donnees: unknown) {
  if (res.headersSent) return void res.end()
  res.writeHead(statut, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' })
  res.end(JSON.stringify(donnees))
}

function erreur(res: ServerResponse, e: unknown) {
  if (e instanceof ErreurPc) return envoyer(res, e.statut, { error: e.message, code: e.code })
  return envoyer(res, (e as { statut?: number }).statut ?? 500, { error: `PC distant : ${(e as Error).message}` })
}

function lireCorps(req: IncomingMessage, max: number): Promise<Obj> {
  return new Promise((resolve, reject) => {
    const morceaux: Buffer[] = []
    let taille = 0
    req.on('data', (c: Buffer) => {
      taille += c.length
      if (taille > max) {
        reject(Object.assign(new Error('Requête trop volumineuse'), { statut: 413 }))
        req.destroy()
      } else morceaux.push(c)
    })
    req.on('end', () => {
      try {
        const t = Buffer.concat(morceaux).toString('utf8')
        const v = t ? (JSON.parse(t) as unknown) : {}
        resolve(v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {})
      } catch {
        reject(Object.assign(new Error('JSON illisible'), { statut: 400 }))
      }
    })
    req.on('error', reject)
  })
}

const BOUCLE = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1'])
const HOTE_LOCAL = /^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/

/**
 * La page de Lumen elle-même (ou un outil local sans Origin, comme curl) : jamais une autre page, même servie par cet
 * ordinateur sur un autre port (un autre projet sur localhost:3000).
 *  - connexion venue de cet ordinateur, Host local (pas de « DNS rebinding ») ;
 *  - Origin, s'il y en a un, exactement celui de Lumen (même hôte, même port) ;
 *  - toute requête qui agit (POST, DELETE) en JSON : une autre page ne peut pas en envoyer sans pré-vérification CORS,
 *    jamais accordée ici (un formulaire ou un « text/plain » est refusé).
 */
function requeteLocale(req: IncomingMessage): boolean {
  if (!BOUCLE.has(req.socket.remoteAddress ?? '')) return false
  const hote = req.headers.host ?? ''
  if (!HOTE_LOCAL.test(hote)) return false
  const origine = req.headers.origin
  if (origine) {
    try {
      if (new URL(origine).host !== hote) return false
    } catch {
      return false
    }
  }
  if (req.method !== 'GET' && req.method !== 'HEAD' && !/^application\/json\b/i.test(String(req.headers['content-type'] ?? ''))) return false
  return true
}

// ---------- moteur « pc/ » : relais vers le PC

const ERREUR_NOM = 'Modèle du PC distant attendu (pc/lumen/…).'

/** Discussion (en flux, ou rassemblée si stream false) ou téléchargement (progression en flux), relayés ligne par ligne. */
async function relayerFlux(req: IncomingMessage, res: ServerResponse, url: '/api/chat' | '/api/pull') {
  const b = await lireCorps(req, MAX_CORPS)
  const modele = nomPc(b.model)
  if (!modele) return envoyer(res, 400, { error: ERREUR_NOM })
  const chat = url === '/api/chat'
  const rassembler = chat && b.stream === false
  const ctl = new AbortController()
  // Page fermée ou « Arrêter » : la requête au PC est coupée, et le PC arrête son moteur (ou le téléchargement)
  res.on('close', () => {
    if (!res.writableEnded) ctl.abort()
  })
  const { rep: amont, p } = await requete('POST', chat ? '/lumen/api/chat' : '/lumen/api/pull', { ...b, model: modele, stream: true }, { signal: ctl.signal })
  if (amont.statusCode !== 200) {
    const json = await lireJson(amont)
    verifierRevocation(p, amont.statusCode ?? 502, json)
    return envoyer(res, amont.statusCode ?? 502, { error: String(json.error ?? `Erreur ${amont.statusCode} du PC.`), ...(json.permission ? { permission: json.permission } : {}) })
  }
  if (!rassembler) {
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'Cache-Control': 'no-cache', 'X-Content-Type-Options': 'nosniff' })
    res.flushHeaders()
  }
  // stream false (préchauffage de l'interface) : une seule réponse, comme le moteur local
  const total = { content: '', thinking: '', tool_calls: [] as unknown[], fin: null as Obj | null, erreur: null as string | null }
  const ligne = (l: string) => {
    if (!l.trim()) return
    let o: Obj | null = null
    if (rassembler || l.includes('lumen_')) {
      try {
        o = JSON.parse(l) as Obj
      } catch {
        o = null
      }
    }
    // Signes de vie du PC (modèle en chargement, appel d'outil assemblé en silence) : pas pour l'interface
    if (o && ('lumen_attente' in o || 'lumen_vie' in o)) return
    if (!rassembler) return void res.write(`${l}\n`)
    if (!o) return
    if (typeof o.error === 'string') total.erreur = o.error
    const m = o.message as Obj | undefined
    if (typeof m?.content === 'string') total.content += m.content
    if (typeof m?.thinking === 'string') total.thinking += m.thinking
    if (Array.isArray(m?.tool_calls)) total.tool_calls.push(...m.tool_calls)
    if (o.done === true) total.fin = o
  }

  // Une seule fin : réponse complète, connexion perdue, PC muet trop longtemps, ou page partie
  let fini = false
  let vu = Date.now()
  const finir = (erreur?: string) => {
    if (fini) return
    fini = true
    clearInterval(veille)
    if (!chat && pc === p) listes.tags.valeur = null // le modèle téléchargé paraît tout de suite dans la liste
    if (res.writableEnded || ctl.signal.aborted) return
    if (rassembler) {
      const e = erreur ?? (total.erreur && !total.fin ? total.erreur : null)
      if (e) return envoyer(res, 502, { error: e })
      return envoyer(res, 200, {
        ...(total.fin ?? {}),
        model: b.model,
        message: {
          role: 'assistant',
          content: total.content,
          ...(total.thinking ? { thinking: total.thinking } : {}),
          ...(total.tool_calls.length ? { tool_calls: total.tool_calls } : {}),
        },
        done: true,
      })
    }
    res.end(erreur ? `${JSON.stringify({ error: erreur, done: true })}\n` : undefined)
  }
  // Le PC donne signe de vie au moins toutes les 15 s (lignes « lumen_vie ») ; au-delà de 90 s sans rien, il est en
  // veille ou le réseau est tombé sans prévenir : la réponse s'arrête au lieu d'attendre indéfiniment
  const silence = silenceMax()
  const veille = setInterval(() => {
    if (Date.now() - vu < silence) return
    finir(`Le PC ne répond plus (${Math.round(silence / 1000)} s sans nouvelles) : réseau perdu ou PC en veille ?`)
    amont.destroy()
  }, Math.min(5000, silence / 3))
  let reste = ''
  amont.setEncoding('utf8')
  amont.on('data', (c: string) => {
    vu = Date.now()
    reste += c
    let i: number
    while ((i = reste.indexOf('\n')) >= 0) {
      ligne(reste.slice(0, i))
      reste = reste.slice(i + 1)
    }
    if (reste.length > MAX_LIGNE) {
      finir('Réponse du PC illisible (ligne démesurée).')
      amont.destroy()
    }
  })
  amont.on('end', () => {
    ligne(reste)
    reste = ''
    finir()
  })
  amont.on('error', () => undefined) // la fin est traitée par « close »
  // Connexion au PC perdue en pleine réponse (réseau coupé, PC éteint) ; sans effet après une fin normale
  amont.on('close', () => finir('Connexion au PC coupée pendant la réponse.'))
}

async function routeMoteur(req: Connect.IncomingMessage, res: ServerResponse) {
  if (!requeteLocale(req)) return envoyer(res, 403, { error: 'Origine refusée' })
  const url = (req.url ?? '/').split('?')[0]
  const methode = req.method ?? 'GET'
  try {
    await lireEtat()
    if (methode === 'GET' && url === '/api/version') return envoyer(res, 200, { version: 'pc' })
    if (methode === 'GET' && (url === '/api/tags' || url === '/api/ps')) {
      if (!pc || pc.revoque) return envoyer(res, 200, { models: [] })
      return envoyer(res, 200, { models: await lister(url === '/api/tags' ? 'tags' : 'ps') })
    }
    if (!pc) return envoyer(res, 409, { error: 'Aucun PC jumelé : Réglages → PC distant.' })

    if (url === '/api/reglages' && (methode === 'GET' || methode === 'POST')) {
      const corps = methode === 'POST' ? await lireCorps(req, 4096) : undefined
      const r = await jsonPc(methode, '/lumen/api/reglages', corps)
      return envoyer(res, r.statut, r.json)
    }
    if (methode === 'POST' && url === '/api/show') {
      const modele = nomPc((await lireCorps(req, 8192)).model)
      if (!modele) return envoyer(res, 400, { error: ERREUR_NOM })
      const r = await jsonPc('POST', '/lumen/api/show', { model: modele })
      return envoyer(res, r.statut, r.json)
    }
    // Charger (keep_alive) ou décharger (keep_alive 0) un modèle du PC
    if (methode === 'POST' && url === '/api/generate') {
      const b = await lireCorps(req, 64 * 1024)
      const modele = nomPc(b.model)
      if (!modele) return envoyer(res, 400, { error: ERREUR_NOM })
      const r = await jsonPc('POST', '/lumen/api/generate', { model: modele, ...(b.keep_alive !== undefined ? { keep_alive: b.keep_alive } : {}), ...(b.prompt ? { prompt: b.prompt } : {}) })
      listes.ps.valeur = null
      etatDistant = null
      return envoyer(res, r.statut, r.statut === 200 ? { ...r.json, model: b.model } : r.json)
    }
    if (methode === 'DELETE' && url === '/api/delete') {
      const modele = nomPc((await lireCorps(req, 8192)).model)
      if (!modele) return envoyer(res, 400, { error: ERREUR_NOM })
      const r = await jsonPc('DELETE', '/lumen/api/delete', { model: modele })
      listes.tags.valeur = null
      return envoyer(res, r.statut, r.json)
    }
    if (methode === 'POST' && (url === '/api/chat' || url === '/api/pull')) return await relayerFlux(req, res, url)
    if (url === '/api/embed' || url === '/api/embeddings')
      return envoyer(res, 400, { error: 'Les plongements (recherche dans les documents) se calculent sur cet ordinateur, pas sur le PC distant.' })
    return envoyer(res, 404, { error: `Route inconnue pour le PC distant : ${url}` })
  } catch (e) {
    return erreur(res, e)
  }
}

// ---------- page Réglages

/** État du PC (/v1/etat) gardé 3 s : la page le relit toutes les 5 s, plusieurs onglets peuvent être ouverts. */
let etatDistant: { quand: number; json: Obj } | null = null

async function vue(forcer: boolean) {
  const base = { mac: nomDuPc(), jumele: !!pc }
  if (!pc) return { ...base, pc: null, connexion: { ...connexion }, distant: null }
  let distant: Obj | null = null
  if (!pc.revoque) {
    if (!forcer && etatDistant && Date.now() - etatDistant.quand < 3000) distant = etatDistant.json
    else {
      try {
        const r = await jsonPc('GET', '/v1/etat', undefined, { presse: !forcer })
        // PC oublié ou remplacé pendant la requête : sa réponse ne s'applique plus
        if (r.statut === 200 && r.p === pc) {
          const p = r.p
          distant = r.json
          etatDistant = { quand: Date.now(), json: r.json }
          // Adresses du PC à jour (Internet comprise, quand il l'a activé) ; son nom
          // L'adresse .onion garde le port annoncé par le PC (port virtuel de son service), même si ce Mac a été jumelé
          // par une adresse redirigée sur un autre port
          const portPc = Number.isInteger(r.json.port) && (r.json.port as number) > 0 && (r.json.port as number) < 65536 ? (r.json.port as number) : p.port
          const adresses = Array.isArray(r.json.adresses)
            ? (r.json.adresses as Obj[])
                .filter((a) => a && typeof a.ip === 'string' && HOTE.test(a.ip))
                .map((a) => ({ ip: estOnion(String(a.ip)) && portPc !== p.port ? `${a.ip}:${portPc}` : String(a.ip), type: String(a.type ?? '') }))
                .slice(0, 12)
            : []
          const nom = typeof r.json.pc === 'string' && r.json.pc ? r.json.pc.slice(0, 60) : p.nom
          // les adresses du jumelage (« lien ») que le PC ne donne pas (nom saisi, adresse par laquelle il a été joint) restent
          const nouvelles = [...adresses, ...p.adresses.filter((a) => a.type === 'lien' && !adresses.some((n) => n.ip === a.ip))].slice(0, 16)
          if (adresses.length && (JSON.stringify(nouvelles) !== JSON.stringify(p.adresses) || nom !== p.nom)) {
            p.adresses = nouvelles
            p.nom = nom
            void ecrireEtat()
          }
        }
      } catch {
        /* connexion notée : l'interface affiche l'erreur */
      }
    }
  }
  const p = pc
  return {
    ...base,
    pc: p
      ? {
          nom: p.nom,
          port: p.port,
          adresses: p.adresses,
          manuelles: p.manuelles,
          derniere: p.derniere,
          jumele: p.jumele,
          appareil: p.appareil,
          revoque: p.revoque,
          empreinte_courte: empreinteCourte(p.empreinte),
        }
      : null,
    connexion: { ...connexion },
    distant: distant
      ? {
          charges: renommer(distant.charges),
          materiel: distant.materiel ?? null,
          memoire: distant.memoire ?? null,
          permissions: distant.permissions ?? { gestion: false },
        }
      : null,
  }
}

/** Code saisi : celui d'un ordinateur (12 signes, casse, espaces et tirets ignorés) ou celui d'un QR code (tel quel). */
const normaliserCode = (code: string) => {
  const s = code.trim()
  return /^[A-Za-z0-9_-]{22}$/.test(s) ? s : s.toUpperCase().replace(/[\s-]/g, '')
}

/** Vérification de l'empreinte saisie : complète (base64url, 43 signes, celle du lien) ou ses premiers chiffres
 *  hexadécimaux, 24 au moins (96 bits : les 6 groupes affichés par le PC). Moins laisserait à un imposteur sur le même
 *  réseau, très bien équipé, une chance de fabriquer un certificat qui commence pareil. */
function verificateur(saisie: string): (der: Buffer) => boolean {
  const s = saisie.trim()
  if (/^[A-Za-z0-9_-]{43}$/.test(s) && !/^[0-9a-fA-F]{43}$/.test(s)) return (der) => empreinteDe(der) === s
  const hex = s.toLowerCase().replace(/[\s:.-]/g, '')
  if (/^[0-9a-f]{24,64}$/.test(hex)) return (der) => createHash('sha256').update(der).digest('hex').startsWith(hex)
  throw new ErreurPc(
    'Empreinte du certificat invalide : recopiez les 24 chiffres affichés par le PC (6 groupes, par exemple « 9F3A 12BC 77D0 4E21 A0C5 33E1 »), ou collez le lien de jumelage.',
    400,
    'refus',
  )
}

const plateforme = () => (process.platform === 'darwin' ? 'mac' : process.platform === 'win32' ? 'windows' : 'linux')

async function jumeler(b: Obj) {
  let adresses: string[]
  let port = PORT_DEFAUT
  let code: string
  let empreinte: string
  let nom = ''
  if (typeof b.lien === 'string' && b.lien.trim()) {
    let u: URL | null = null
    try {
      u = new URL(b.lien.trim())
    } catch {
      u = null
    }
    if (!u || u.protocol !== 'lumen:' || u.hostname !== 'jumeler')
      throw new ErreurPc('Lien de jumelage illisible : copiez-le en entier sur le PC (il commence par « lumen://jumeler »).', 400, 'refus')
    adresses = (u.searchParams.get('a') ?? '').split(',').map((s) => s.trim()).filter(Boolean)
    port = Number(u.searchParams.get('p') ?? PORT_DEFAUT)
    empreinte = u.searchParams.get('e') ?? ''
    code = u.searchParams.get('c') ?? ''
    nom = (u.searchParams.get('n') ?? '').slice(0, 60)
  } else {
    adresses = String(b.adresse ?? '').split(/[\s,;]+/).filter(Boolean)
    if (b.port !== undefined && b.port !== '') port = Number(b.port)
    code = String(b.code ?? '')
    empreinte = String(b.empreinte ?? '')
  }
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new ErreurPc('Port invalide (5180 par défaut).', 400, 'refus')
  const cibles: Cible[] = []
  for (const a of adresses.slice(0, 8)) {
    const c = lireHotePort(a, port)
    if (c && !cibles.some((x) => x.cle === cleDe(c.hote, c.port))) cibles.push({ ...c, cle: cleDe(c.hote, c.port) })
  }
  if (!cibles.length) throw new ErreurPc('Adresse du PC manquante ou invalide (par exemple 192.168.1.20, affichée sur le PC).', 400, 'refus')
  const accepte = verificateur(empreinte)
  const codeNet = normaliserCode(code)
  if (!/^[A-Za-z0-9_-]{8,64}$/.test(codeNet)) throw new ErreurPc('Code de jumelage manquant ou illisible (affiché sur le PC, valable 5 minutes).', 400, 'refus')

  // 1. Le PC, certificat vérifié avant tout envoi
  let c: Awaited<ReturnType<typeof connecter>>
  try {
    c = await connecter(cibles, accepte)
  } catch (e) {
    const err = e as ErreurPc
    if (err.code === 'empreinte')
      throw new ErreurPc(
        'L’empreinte ne correspond pas au certificat du PC à cette adresse : vérifiez-la (et l’adresse) sur l’écran du PC. Rien n’a été envoyé.',
        400,
        'empreinte',
      )
    throw new ErreurPc(`${err.message.replace(/^PC injoignable/, 'Le PC ne répond pas')} Jumelez à la maison, sur le même réseau que le PC, ou activez l’accès par Tor sur le PC.`, err.statut, err.code)
  }
  const der = c.der
  // 2. Le code contre un jeton propre à cet ordinateur
  // synchro : demande au PC la permission « Synchroniser les conversations et fichiers » (case cochée au jumelage ;
  // le PC ne l'accorde qu'avec le code d'un ordinateur, et elle se retire sur lui)
  const r = await envoyerSur(c.socket, c.cible, 'POST', '/v1/jumeler', { code: codeNet, nom: nomDuPc(), plateforme: plateforme(), ...(b.synchro === true ? { synchro: true } : {}) }, null)
  const json = await lireJson(r)
  if (r.statusCode !== 200 || typeof json.jeton !== 'string' || !/^[A-Za-z0-9_-]{20,100}$/.test(json.jeton))
    throw new ErreurPc(String(json.error ?? `Jumelage refusé par le PC (${r.statusCode}).`), r.statusCode && r.statusCode >= 400 ? r.statusCode : 502, 'refus')
  const appareil = (json.appareil ?? {}) as Obj
  const ancien = pc
  pc = {
    nom: (typeof json.pc === 'string' && json.pc ? json.pc : nom || 'PC').slice(0, 60),
    port: c.cible.port,
    jeton: json.jeton,
    empreinte: empreinteDe(der),
    appareil: { id: String(appareil.id ?? ''), nom: String(appareil.nom ?? '') },
    // chaque adresse garde son port s'il diffère de celui par lequel le PC a répondu
    adresses: cibles.map((x) => ({ ip: x.port === c.cible.port ? x.hote : x.cle, type: 'lien' })),
    manuelles: [],
    derniere: c.cible.cle,
    jumele: new Date().toISOString(),
    revoque: false,
    modeles: [],
  }
  oublierListes()
  noter('ok', { adresse: c.cible.cle, ...joint(c.cible, c.socket), ms: c.ms, erreur: null })
  await ecrireEtat()
  // Un PC était déjà jumelé (le même, ou un autre) : il retire l'ancien accès de cet ordinateur, s'il répond
  if (ancien && !ancien.revoque) void avant(requeteSur(ancien, 'POST', '/v1/oublier', {}).then((x) => x.resume()), 4000).catch(() => undefined)
  // 3. Ses adresses (Internet comprise s'il l'a activé), son état
  return vue(true)
}

/** `p`, ou rien au bout de `ms` (minuterie annulée dans tous les cas). */
function avant<T>(p: Promise<T>, ms: number): Promise<T | undefined> {
  let t: ReturnType<typeof setTimeout> | undefined
  return Promise.race([p, new Promise<undefined>((r) => (t = setTimeout(() => r(undefined), ms)))]).finally(() => clearTimeout(t))
}

async function oublier() {
  // Le PC retire cet ordinateur de sa liste, s'il répond (4 s au plus) ; sinon, on l'oublie ici quand même
  if (pc && !pc.revoque) await avant(jsonPc('POST', '/v1/oublier', {}), 4000).catch(() => undefined)
  pc = null
  oublierListes()
  noter('inconnu', { adresse: null, ms: null, erreur: null, internet: false })
  await ecrireEtat()
}

async function routeReglages(req: Connect.IncomingMessage, res: ServerResponse) {
  if (!estLocal(req)) return envoyer(res, 403, { error: 'Réservé à la page Réglages de Lumen sur cet ordinateur.' })
  const [route, requeteTexte] = (req.url ?? '/').split('?')
  try {
    await lireEtat()
    if (req.method === 'GET' && route === '/etat') return envoyer(res, 200, await vue(new URLSearchParams(requeteTexte ?? '').get('forcer') === '1'))
    if (req.method !== 'POST') return envoyer(res, 405, { error: 'Méthode non prise en charge' })
    const b = await lireCorps(req, 16 * 1024)

    if (route === '/jumeler') return envoyer(res, 200, await jumeler(b))
    if (route === '/oublier') {
      await oublier()
      return envoyer(res, 200, await vue(false))
    }
    if (!pc) return envoyer(res, 409, { error: 'Aucun PC jumelé.' })

    // Adresse de plus pour le joindre dehors : nom de domaine, IPv4 publique de la box, « hôte:port »
    if (route === '/adresse') {
      const a = typeof b.adresse === 'string' ? b.adresse.trim() : ''
      if (b.retirer === true) {
        pc.manuelles = pc.manuelles.filter((m) => m !== a)
        // retirée : plus essayée en premier non plus
        const r = lireHotePort(a, pc.port)
        if (r && pc.derniere === cleDe(r.hote, r.port)) pc.derniere = null
      } else {
        if (!lireHotePort(a, pc.port)) return envoyer(res, 400, { error: 'Adresse invalide : un nom (mon-pc.exemple.fr), une adresse IP, éventuellement suivie de « :port ».' })
        if (!pc.manuelles.includes(a)) pc.manuelles = [...pc.manuelles, a].slice(-8)
      }
      await ecrireEtat()
      return envoyer(res, 200, await vue(false))
    }

    // Charger un modèle du PC et lui faire faire son premier passage, en arrière-plan (le PC répond tout de suite)
    if (route === '/prechauffer') {
      const modele = nomPc(b.model)
      if (!modele) return envoyer(res, 400, { error: ERREUR_NOM })
      const r = await jsonPc('POST', '/v1/prechauffer', { model: modele })
      listes.ps.valeur = null
      return envoyer(res, r.statut, r.json)
    }
    return envoyer(res, 404, { error: 'Introuvable' })
  } catch (e) {
    return erreur(res, e)
  }
}

type ServeurVite = { middlewares: Connect.Server }

/** Monte le PC distant dans le serveur de Lumen (dev et preview) : moteur « pc/ » sous /pc, page Réglages sous /pc-distant. */
export function pcDistant(): Plugin {
  const monter = (server: ServeurVite) => {
    server.middlewares.use('/pc-distant', (req, res) => void routeReglages(req, res))
    server.middlewares.use('/pc', (req, res) => void routeMoteur(req, res))
  }
  return {
    name: 'lumen-pc-distant',
    configureServer: (s) => monter(s),
    configurePreviewServer: (s) => monter(s),
  }
}
