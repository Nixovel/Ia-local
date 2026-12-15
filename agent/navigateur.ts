// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * « Voir la page » (outil web_view de l'IA) : la page est ouverte dans un VRAI moteur de navigateur, JavaScript exécuté,
 * comme une personne la verrait. Le modèle reçoit une capture JPEG de l'écran (1280 × 800), le titre, l'adresse finale,
 * le texte visible à l'écran, le texte de la suite de la page et les liens à l'écran. « defiler » descend d'autant
 * d'écrans (80 px de recouvrement d'un écran au suivant). Un modèle qui ne lit pas les images reçoit seulement le texte
 * (src/chat.ts, buildMessages : l'image n'est jointe qu'aux modèles « Vision »).
 *
 * Rendu : Google Chrome, Microsoft Edge ou Chromium déjà installés (trouverNavigateur ; LUMEN_CHROME pour un autre
 * chemin), lancé sans interface (--headless=new) et piloté par le protocole DevTools en Node pur, sans Puppeteer ni
 * Playwright : messages JSON séparés par un octet nul sur deux tubes (--remote-debugging-pipe, descripteurs 3 et 4).
 * Aucun port de débogage n'est ouvert : aucun autre programme ne peut prendre la main sur ce navigateur. Il est lancé à
 * la première demande, gardé ouvert entre deux pages (une seule à la fois, en file), arrêté après LUMEN_NAVIGATEUR_INACTIF_S
 * secondes sans demande (180), et tué quand Lumen s'arrête (« exit » ; et si Node meurt brutalement, Chrome s'arrête de
 * lui-même : son tube se ferme). Sa puce graphique n'est jamais utilisée (--disable-gpu : rendu logiciel).
 *
 * Sécurité :
 *  - TOUT son trafic passe par le mandataire filtrant (agent/mandataire.ts) : --proxy-server vers 127.0.0.1:<port
 *    aléatoire>, --proxy-bypass-list="<-loopback>" pour que même localhost y passe, et --host-resolver-rules qui interdit
 *    à Chrome toute résolution de nom (seul le mandataire résout, une fois, et refuse toute adresse non publique) ;
 *    WebRTC ne sort pas hors du mandataire (disable_non_proxied_udp), et ses constructeurs sont retirés des pages ;
 *  - l'adresse demandée est vérifiée AVANT de lancer quoi que ce soit, avec les mêmes règles (refus immédiat) ;
 *  - profil jetable : --user-data-dir dans un dossier temporaire neuf (lumen-navigateur-<pid>-…), supprimé à l'arrêt
 *    (et au lancement suivant s'il en reste un d'un Lumen mort). Jamais le profil de l'utilisateur, ni ses cookies ;
 *  - aucun téléchargement (Browser.setDownloadBehavior « deny »), aucune permission (caméra, micro, notifications,
 *    position : --deny-permission-prompts), aucune extension, aucune fenêtre surgissante (--block-new-web-contents),
 *    boîtes de dialogue JavaScript refusées, sélecteur de fichier intercepté (rien n'est jamais envoyé) ;
 *  - limites : 35 s par page en tout (15 s de chargement, puis l'état affiché est pris), 50 Mo de trafic par page
 *    (mandataire), texte coupé (4 000 caractères à l'écran, 4 000 pour la suite), 20 liens ;
 *  - aucun contournement anti-robots : l'agent utilisateur reste celui de Chrome sans interface (« HeadlessChrome »), et
 *    un défi (Cloudflare, DataDome…) ou un refus (403, 429) est rapporté tel quel, capture comprise, jamais réessayé
 *    autrement. Aucune requête vers DuckDuckGo n'est faite par Lumen.
 *
 * Route du pont (agent/bridge.ts vérifie le jeton avant l'appel) :
 *   POST /agent/web/view {"url", "defiler"?} → {ok: true, output, image (data:image/jpeg;base64,…), url, titre, ecran,
 *                                              ecrans, bloquees…} ou {ok: false, raison, output, image?}
 * Tests : scripts/test-voir-page.mjs (hors ligne : refus des adresses locales et privées, page qui charge une ressource
 * locale ; --reel : quelques pages publiques).
 *
 * Le même navigateur porte aussi les onglets que l'IA pilote (outils browser_*, agent/navigation.ts) : il n'est pas
 * arrêté pour inactivité tant que l'un d'eux est ouvert (garderNavigateur).
 */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process'
import { existsSync, mkdtempSync, readdirSync, rmSync } from 'node:fs'
import type { IncomingMessage, ServerResponse } from 'node:http'
import os from 'node:os'
import path from 'node:path'
import type { Readable, Writable } from 'node:stream'
import { cibleVerifiee, demarrerMandataire, LIMITE_OCTETS, type Mandataire, type Refus } from './mandataire'
import { resoudreDns, TITRE_DEFI, type IpResolue } from './web'

type Obj = Record<string, unknown>

export const LARGEUR = 1280
export const HAUTEUR = 800
/** Pixels gardés d'un écran au suivant quand on défile (une ligne coupée reste lisible). */
const RECOUVREMENT = 80
const DELAI_TOTAL_MS = 35_000
const DELAI_CHARGEMENT_MS = 15_000
const DELAI_DEMARRAGE_MS = 20_000
const MAX_DEFILER = 30
const TEXTE_ECRAN = 4000
const TEXTE_SUITE = 4000
const MAX_LIENS = 20
/** Même adresse revue avec « defiler » dans ce délai : la page déjà ouverte est reprise (pas rechargée). */
const REPRISE_MS = 5 * 60_000
/** Un message du protocole plus gros que ça (une capture fait 100 à 400 Ko) : navigateur arrêté. */
const MAX_MESSAGE = 64 * 1024 * 1024
const estWin = process.platform === 'win32'
const inactifMs = () => Math.max(5, Number(process.env.LUMEN_NAVIGATEUR_INACTIF_S) || 180) * 1000
const PREFIXE_PROFIL = 'lumen-navigateur-'

export type RaisonVue = 'url' | 'adresse' | 'dns' | 'absent' | 'lancement' | 'reseau' | 'statut' | 'robots' | 'telechargement' | 'taille' | 'delai' | 'navigateur'
export type Lien = { url: string; texte: string }
export type Vue = {
  ok: true
  /** Adresse finale (après redirections et navigation par JavaScript). */
  url: string
  demandee: string
  titre: string
  statut: number
  /** Capture de l'écran : data:image/jpeg;base64,… */
  image: string
  largeur: number
  hauteur: number
  /** Écran affiché (1 = le haut de la page) et nombre d'écrans de la page. */
  ecran: number
  ecrans: number
  texteEcran: string
  texteSuite: string
  liens: Lien[]
  /** Ressources refusées par le mandataire pendant cette page (adresses locales, ports…). */
  bloquees: Refus[]
  octets: number
  ms: number
  /** Le texte que lit le modèle. */
  output: string
}
export type EchecVue = { ok: false; raison: RaisonVue; output: string; image?: string; url?: string; titre?: string }
export type OptionsVue = {
  /** Écrans à descendre depuis le haut de la page (0 à 30). */
  defiler?: number
  signal?: AbortSignal
  /** Tests : faux DNS, pour la vérification préalable ET le mandataire. */
  resoudre?: (hote: string) => Promise<IpResolue[]>
}

export class ErreurVue extends Error {
  raison: RaisonVue
  constructor(raison: RaisonVue, message: string) {
    super(message)
    this.raison = raison
  }
}

const echec = (raison: RaisonVue, output: string, plus: Partial<EchecVue> = {}): EchecVue => ({ ok: false, raison, output, ...plus })
const couper = (s: string, n: number) => (s.length > n ? `${s.slice(0, n).trimEnd()}…` : s)

// ---------- trouver le navigateur

/** Chrome, Edge ou Chromium installé (dans cet ordre), ou LUMEN_CHROME ; null si aucun. */
export function trouverNavigateur(): string | null {
  const choisi = process.env.LUMEN_CHROME?.trim()
  if (choisi) return existsSync(choisi) ? choisi : null
  const candidats: string[] = []
  if (process.platform === 'darwin') {
    for (const racine of ['/Applications', path.join(os.homedir(), 'Applications')])
      candidats.push(
        `${racine}/Google Chrome.app/Contents/MacOS/Google Chrome`,
        `${racine}/Microsoft Edge.app/Contents/MacOS/Microsoft Edge`,
        `${racine}/Chromium.app/Contents/MacOS/Chromium`,
        `${racine}/Google Chrome Beta.app/Contents/MacOS/Google Chrome Beta`,
        `${racine}/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary`,
      )
  } else if (estWin) {
    const racines = [process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA].filter((x): x is string => !!x)
    for (const [editeur, appli] of [['Google\\Chrome', 'chrome.exe'], ['Microsoft\\Edge', 'msedge.exe'], ['Chromium', 'chrome.exe']])
      for (const r of racines) candidats.push(path.win32.join(r, editeur, 'Application', appli))
  } else {
    const dossiers = [...new Set([...(process.env.PATH ?? '').split(path.delimiter).filter(Boolean), '/usr/bin', '/usr/local/bin', '/snap/bin'])]
    for (const nom of ['google-chrome-stable', 'google-chrome', 'microsoft-edge-stable', 'microsoft-edge', 'chromium', 'chromium-browser'])
      for (const d of dossiers) candidats.push(path.join(d, nom))
    candidats.push('/opt/google/chrome/chrome', '/opt/microsoft/msedge/msedge')
  }
  return candidats.find((c) => existsSync(c)) ?? null
}

const MESSAGE_ABSENT =
  "Aucun navigateur trouvé pour voir la page : installez Google Chrome, Microsoft Edge ou Chromium (ou donnez son chemin dans la variable LUMEN_CHROME). En attendant, web_fetch lit le texte des pages."

// ---------- protocole DevTools sur tubes

type Message = { id?: number; method?: string; params?: Obj; result?: Obj; error?: { message?: string }; sessionId?: string }

/** Client minimal du protocole DevTools : messages JSON terminés par un octet nul (--remote-debugging-pipe). */
class Cdp {
  private ecrire: Writable
  private suivant = 0
  private attente = new Map<number, { ok: (r: Obj) => void; ko: (e: Error) => void; minuterie: NodeJS.Timeout }>()
  private ecouteurs = new Set<(m: Message) => void>()
  ferme: Error | null = null

  constructor(ecrire: Writable, lire: Readable) {
    this.ecrire = ecrire
    let morceaux: Buffer[] = []
    let taille = 0
    lire.on('data', (d: Buffer) => {
      let debut = 0
      for (let i = d.indexOf(0); i >= 0; i = d.indexOf(0, debut)) {
        morceaux.push(d.subarray(debut, i))
        const brut = Buffer.concat(morceaux).toString('utf8')
        morceaux = []
        taille = 0
        debut = i + 1
        let m: Message
        try {
          m = JSON.parse(brut) as Message
        } catch {
          continue // message illisible : ignoré
        }
        this.recevoir(m)
      }
      if (debut < d.length) {
        morceaux.push(d.subarray(debut))
        taille += d.length - debut
        if (taille > MAX_MESSAGE) this.fermer(new Error('message du navigateur trop gros'))
      }
    })
    lire.on('error', (e) => this.fermer(e))
    lire.on('close', () => this.fermer(new Error("le navigateur s'est arrêté")))
    ecrire.on('error', (e) => this.fermer(e))
  }

  private recevoir(m: Message) {
    if (typeof m.id === 'number') {
      const a = this.attente.get(m.id)
      if (!a) return
      this.attente.delete(m.id)
      clearTimeout(a.minuterie)
      if (m.error) a.ko(new Error(m.error.message || 'erreur du navigateur'))
      else a.ok(m.result ?? {})
      return
    }
    for (const f of this.ecouteurs) f(m)
  }

  envoyer(method: string, params: Obj = {}, sessionId?: string, delai = 15_000): Promise<Obj> {
    if (this.ferme) return Promise.reject(this.ferme)
    const id = ++this.suivant
    return new Promise((ok, ko) => {
      const minuterie = setTimeout(() => {
        this.attente.delete(id)
        ko(new Error(`le navigateur ne répond pas (${method})`))
      }, delai)
      this.attente.set(id, { ok, ko, minuterie })
      this.ecrire.write(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }) + '\0')
    })
  }

  /** Abonnement aux événements ; rend la fonction de désabonnement. */
  surEvenement(f: (m: Message) => void): () => void {
    this.ecouteurs.add(f)
    return () => this.ecouteurs.delete(f)
  }

  /** Attend l'événement `method` (de cette session) ; null au bout du délai ou si le signal s'arrête. */
  attendre(method: string, sessionId: string, delai: number, signal?: AbortSignal, cond: (p: Obj) => boolean = () => true): Promise<Obj | null> {
    return new Promise((resolve) => {
      let fini = false
      const finir = (v: Obj | null) => {
        if (fini) return
        fini = true
        clearTimeout(minuterie)
        desabonner()
        signal?.removeEventListener('abort', surAbandon)
        resolve(v)
      }
      const surAbandon = () => finir(null)
      const minuterie = setTimeout(() => finir(null), delai)
      const desabonner = this.surEvenement((m) => {
        if (m.method === method && m.sessionId === sessionId && cond(m.params ?? {})) finir(m.params ?? {})
      })
      signal?.addEventListener('abort', surAbandon, { once: true })
      if (signal?.aborted || this.ferme) finir(null)
    })
  }

  fermer(e: Error) {
    if (this.ferme) return
    this.ferme = e
    for (const a of this.attente.values()) {
      clearTimeout(a.minuterie)
      a.ko(e)
    }
    this.attente.clear()
  }
}

// ---------- le navigateur : lancement, arrêt

export type Instance = {
  proc: ChildProcess
  cdp: Cdp
  mandataire: Mandataire
  dossier: string
  session: string
  cadre: string
  /** Requêtes en cours (identifiant → début), pour attendre que la page se calme. */
  requetes: Map<string, number>
  /** Réponse du document principal (après redirections). */
  document: { statut: number; url: string; entetes: Record<string, string> } | null
  derniere: { demandee: string; quand: number } | null
  journal: string
  /** Tests : le faux DNS de son mandataire (null : celui du système). */
  resoudre: ((h: string) => Promise<IpResolue[]>) | null
}

type Global = {
  instance: Instance | null
  lancement: Promise<Instance> | null
  file: Promise<unknown>
  minuteur: NodeJS.Timeout | null
  sortie: boolean
  arretImmediat?: () => void
  /** Vrai tant qu'un onglet de l'IA est ouvert (agent/navigation.ts) : pas d'arrêt pour inactivité. */
  garder?: () => boolean
}
// Gardé sur globalThis : la configuration de Vite rechargée réimporte ce module sans perdre le navigateur ouvert
const G = ((globalThis as Obj).__lumenNavigateur ??= { instance: null, lancement: null, file: Promise.resolve(), minuteur: null, sortie: false }) as Global

/** Tue le navigateur et tout son groupe de processus (Windows : tout son arbre). */
function tuer(proc: ChildProcess) {
  if (!proc.pid || proc.exitCode !== null || proc.signalCode !== null) return
  try {
    if (estWin) spawnSync('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true, timeout: 10_000 })
    else process.kill(-proc.pid, 'SIGKILL')
  } catch {
    try {
      proc.kill('SIGKILL')
    } catch {
      /* déjà arrêté */
    }
  }
}

const supprimer = (dossier: string) => {
  try {
    rmSync(dossier, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
  } catch {
    /* au mieux : repris au prochain lancement */
  }
}

const vivant = (pid: number) => {
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'EPERM'
  }
}

/** Profils jetables laissés par un Lumen arrêté brutalement : supprimés. */
function nettoyerAnciensProfils() {
  try {
    for (const nom of readdirSync(os.tmpdir())) {
      const m = new RegExp(`^${PREFIXE_PROFIL}(\\d+)-`).exec(nom)
      if (m && Number(m[1]) !== process.pid && !vivant(Number(m[1]))) supprimer(path.join(os.tmpdir(), nom))
    }
  } catch {
    /* dossier temporaire illisible : tant pis */
  }
}

/** Arrêt synchrone (événement « exit » de Node) : rien d'asynchrone n'aboutirait. */
function arretImmediat() {
  const inst = G.instance
  G.instance = null
  if (!inst) return
  tuer(inst.proc)
  // Windows : les processus de Chrome lâchent leurs fichiers un peu après taskkill, et rmSync renvoie alors EPERM tout de
  // suite (ses maxRetries n'y jouent pas). Quelques essais, 3 s au plus ; attente synchrone, seule possible ici
  const pause = new Int32Array(new SharedArrayBuffer(4))
  for (let i = 0; i < 15 && existsSync(inst.dossier); i++) {
    if (i) Atomics.wait(pause, 0, 0, 200)
    supprimer(inst.dossier)
  }
}

function surveillerSortie() {
  G.arretImmediat = arretImmediat // le code le plus récent (configuration de Vite rechargée)
  if (G.sortie) return
  G.sortie = true
  process.on('exit', () => G.arretImmediat?.())
}

/** Retire WebRTC des pages (en plus de disable_non_proxied_udp) : rien ne doit sortir hors du mandataire. */
export const SCRIPT_INITIAL = `(() => { for (const k of ['RTCPeerConnection', 'webkitRTCPeerConnection', 'RTCDataChannel', 'RTCIceCandidate']) { try { delete window[k] } catch (e) {} } })()`

/** Dernières lignes utiles de la sortie d'erreur de Chrome (sans le bruit habituel). */
const resumeJournal = (j: string) =>
  j
    .split('\n')
    .filter((l) => l.trim() && !/CVDisplayLink|allocator multiple times|DevTools listening|dbus|Fontconfig|GPU process|gpu_init|viz_main/i.test(l))
    .slice(-4)
    .join(' | ')
    .slice(0, 600)

async function lancer(resoudre: ((h: string) => Promise<IpResolue[]>) | null): Promise<Instance> {
  const exe = trouverNavigateur()
  if (!exe) throw new ErreurVue('absent', MESSAGE_ABSENT)
  surveillerSortie()
  nettoyerAnciensProfils()
  const mandataire = await demarrerMandataire({ resoudre: resoudre ?? resoudreDns })
  const dossier = mkdtempSync(path.join(os.tmpdir(), `${PREFIXE_PROFIL}${process.pid}-`))
  const args = [
    '--headless=new',
    '--remote-debugging-pipe',
    `--user-data-dir=${dossier}`,
    // Tout passe par le mandataire filtrant, même localhost ; Chrome ne résout aucun nom lui-même
    `--proxy-server=http://127.0.0.1:${mandataire.port}`,
    '--proxy-bypass-list=<-loopback>',
    '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1',
    '--force-webrtc-ip-handling-policy=disable_non_proxied_udp',
    '--webrtc-ip-handling-policy=disable_non_proxied_udp',
    // Ni téléchargement, ni permission, ni extension, ni fenêtre surgissante, ni service de Google en arrière-plan
    '--deny-permission-prompts',
    '--disable-notifications',
    '--disable-extensions',
    '--disable-component-extensions-with-background-pages',
    '--block-new-web-contents',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-default-apps',
    '--disable-sync',
    '--disable-background-networking',
    '--disable-component-update',
    '--disable-domain-reliability',
    '--disable-client-side-phishing-detection',
    '--disable-breakpad',
    // Requêtes de fond de Chrome vers Google, relevées dans son journal réseau (--log-net-log) : heure du réseau
    // (clients2.google.com/time), clés de Safe Browsing (www.gstatic.com/ohttp_gateway), éligibilité au « mode IA »
    // (www.google.com/async/folae), comptes Google (accounts.google.com/ListAccounts), préconnexion au moteur de
    // recherche. Avec ces réglages, un Chrome inactif ne fait AUCUNE requête (vérifié par scripts/test-voir-page.mjs).
    // Un nom inconnu d'une version de Chrome est simplement ignoré par elle.
    `--disable-features=${[
      'Translate', 'OptimizationHints', 'MediaRouter', 'DialMediaRouteProvider', 'AutofillServerCommunication', 'CertificateTransparencyComponentUpdater',
      'InterestFeedContentSuggestions', 'PrivacySandboxSettings4', 'NetworkTimeServiceQuerying', 'SafeBrowsingHashPrefixRealTimeLookups', 'PreconnectToSearch',
      'AimEligibility', 'AimEnabled', 'AiModeEligibility', 'AiModeOmniboxEntryPoint', 'AimEligibilityService', 'AimServerEligibilityEnabled', 'AimServerRequestOnStartupEnabled',
    ].join(',')}`,
    '--enable-features=SkipListAccountsWithoutGaiaCookies',
    '--no-pings',
    '--password-store=basic',
    '--use-mock-keychain', // macOS : jamais le trousseau de l'utilisateur
    // Rendu logiciel, sans la puce graphique ; pas de son
    '--disable-gpu',
    '--disable-dev-shm-usage',
    '--mute-audio',
    '--autoplay-policy=user-gesture-required',
    '--hide-scrollbars',
    `--window-size=${LARGEUR},${HAUTEUR}`,
    '--lang=fr-FR',
    '--accept-lang=fr-FR,fr,en',
    'about:blank',
  ]
  let proc: ChildProcess
  try {
    // Son propre groupe de processus (hors Windows) : un seul signal arrête Chrome et ses processus d'aide
    proc = spawn(exe, args, { stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'], detached: !estWin, windowsHide: true })
  } catch (e) {
    await mandataire.fermer()
    supprimer(dossier)
    throw new ErreurVue('lancement', `Le navigateur n'a pas pu démarrer : ${(e as Error).message}`)
  }
  const cdp = new Cdp(proc.stdio[3] as Writable, proc.stdio[4] as Readable)
  const inst: Instance = { proc, cdp, mandataire, dossier, session: '', cadre: '', requetes: new Map(), document: null, derniere: null, journal: '', resoudre }
  proc.stderr?.on('data', (d: Buffer) => {
    inst.journal = (inst.journal + d.toString()).slice(-6000)
  })
  proc.on('error', (e) => cdp.fermer(e))
  proc.on('exit', () => {
    cdp.fermer(new Error("le navigateur s'est arrêté"))
    if (G.instance === inst) G.instance = null
    void mandataire.fermer()
    supprimer(dossier)
  })
  try {
    await cdp.envoyer('Browser.getVersion', {}, undefined, DELAI_DEMARRAGE_MS)
    await cdp.envoyer('Browser.setDownloadBehavior', { behavior: 'deny' })
    const { targetId } = await cdp.envoyer('Target.createTarget', { url: 'about:blank' })
    const { sessionId } = await cdp.envoyer('Target.attachToTarget', { targetId, flatten: true })
    const s = String(sessionId)
    inst.session = s
    await Promise.all([
      cdp.envoyer('Page.enable', {}, s),
      cdp.envoyer('Network.enable', {}, s),
      cdp.envoyer('Page.setLifecycleEventsEnabled', { enabled: true }, s),
      cdp.envoyer('Emulation.setDeviceMetricsOverride', { width: LARGEUR, height: HAUTEUR, deviceScaleFactor: 1, mobile: false }, s),
      cdp.envoyer('Page.addScriptToEvaluateOnNewDocument', { source: SCRIPT_INITIAL }, s),
      cdp.envoyer('Page.setInterceptFileChooserDialog', { enabled: true }, s),
    ])
    const arbre = (await cdp.envoyer('Page.getFrameTree', {}, s)).frameTree as { frame?: { id?: string } } | undefined
    inst.cadre = String(arbre?.frame?.id ?? targetId)
  } catch (e) {
    tuer(proc)
    await mandataire.fermer()
    supprimer(dossier)
    const j = resumeJournal(inst.journal)
    const root = /running as root without --no-sandbox/i.test(inst.journal)
      ? " Chrome refuse de tourner en administrateur (root) avec son bac à sable : lancez Lumen avec un compte ordinaire (Lumen ne désactive jamais ce bac à sable)."
      : ''
    throw new ErreurVue('lancement', `Le navigateur sans interface n'a pas démarré (${(e as Error).message}).${root}${j && !root ? ` Chrome : ${j}` : ''}`)
  }
  const s = inst.session
  cdp.surEvenement((m) => {
    if (m.sessionId !== s) return
    const p = m.params ?? {}
    switch (m.method) {
      case 'Page.javascriptDialogOpening': // alert, confirm, prompt, « quitter la page ? » : refusés
        void cdp.envoyer('Page.handleJavaScriptDialog', { accept: false }, s).catch(() => {})
        break
      case 'Network.requestWillBeSent':
        inst.requetes.set(String(p.requestId), Date.now())
        break
      case 'Network.loadingFinished':
      case 'Network.loadingFailed':
        inst.requetes.delete(String(p.requestId))
        break
      case 'Network.responseReceived': {
        if (p.type !== 'Document' || p.frameId !== inst.cadre) break
        const r = (p.response ?? {}) as { status?: number; url?: string; headers?: Record<string, unknown> }
        const entetes: Record<string, string> = {}
        for (const [k, v] of Object.entries(r.headers ?? {})) entetes[k.toLowerCase()] = String(v)
        inst.document = { statut: Number(r.status) || 0, url: String(r.url ?? ''), entetes }
        break
      }
    }
  })
  return inst
}

export async function instance(resoudre: ((h: string) => Promise<IpResolue[]>) | null): Promise<Instance> {
  // Tests : un autre faux DNS demande un autre mandataire, donc un autre navigateur
  if (G.instance && G.instance.resoudre !== resoudre) await arreterNavigateur()
  if (G.instance && !G.instance.cdp.ferme) return G.instance
  if (!G.lancement)
    G.lancement = lancer(resoudre).then(
      (i) => {
        G.instance = i
        G.lancement = null
        return i
      },
      (e) => {
        G.lancement = null
        throw e
      },
    )
  return G.lancement
}

function annulerArret() {
  if (G.minuteur) clearTimeout(G.minuteur)
  G.minuteur = null
}

/** Arrêt du navigateur dans LUMEN_NAVIGATEUR_INACTIF_S secondes, repoussé tant qu'un onglet de l'IA est ouvert. */
export function armerArret() {
  annulerArret()
  G.minuteur = setTimeout(() => {
    if (G.garder?.()) armerArret()
    else void arreterNavigateur()
  }, inactifMs())
  G.minuteur.unref?.()
}

/** agent/navigation.ts : dit si ses onglets sont encore ouverts (le navigateur reste alors lancé). */
export function garderNavigateur(f: () => boolean) {
  G.garder = f
}

/** Arrête le navigateur (fermeture propre, puis tué au bout de 3 s), le mandataire, et supprime le profil jetable. */
export async function arreterNavigateur(): Promise<void> {
  annulerArret()
  const lancement = G.lancement
  const inst = G.instance ?? (lancement ? await lancement.catch(() => null) : null)
  G.instance = null
  if (!inst) return
  const sortie = new Promise<boolean>((r) => {
    if (inst.proc.exitCode !== null || inst.proc.signalCode !== null) return r(true)
    const t = setTimeout(() => r(false), 3000)
    inst.proc.once('exit', () => {
      clearTimeout(t)
      r(true)
    })
  })
  await inst.cdp.envoyer('Browser.close', {}, undefined, 3000).catch(() => {})
  if (!(await sortie)) tuer(inst.proc)
  await inst.mandataire.fermer()
  supprimer(inst.dossier)
}

/** Le navigateur est-il ouvert ? (tests) */
export const navigateurOuvert = () => !!G.instance && !G.instance.cdp.ferme

/** Pid du navigateur et dossier de son profil (tests). */
export const etatNavigateur = () =>
  G.instance ? { pid: G.instance.proc.pid ?? 0, dossier: G.instance.dossier, port: G.instance.mandataire.port, connexions: [...G.instance.mandataire.connexions] } : null

// ---------- une page

export const attendreMs = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    const t = setTimeout(fin, ms)
    function fin() {
      clearTimeout(t)
      signal.removeEventListener('abort', fin)
      resolve()
    }
    signal.addEventListener('abort', fin, { once: true })
  })

/** La page se calme : au plus 2 requêtes en cours (hors requêtes de plus de 10 s : flux, sondages) pendant 500 ms. */
export async function calme(inst: Pick<Instance, 'requetes'>, signal: AbortSignal, max: number) {
  const fin = Date.now() + max
  let calmeDepuis = 0
  while (Date.now() < fin && !signal.aborted) {
    const maintenant = Date.now()
    let actives = 0
    for (const t of inst.requetes.values()) if (maintenant - t < 10_000) actives++
    if (actives <= 2) {
      calmeDepuis ||= maintenant
      if (maintenant - calmeDepuis >= 500) return
    } else calmeDepuis = 0
    await attendreMs(100, signal)
  }
}

async function evaluer<T>(inst: Instance, expression: string, delai = 10_000): Promise<T> {
  const r = await inst.cdp.envoyer('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }, inst.session, delai)
  if (r.exceptionDetails) throw new Error('script de lecture de la page en échec')
  return (r.result as { value?: T } | undefined)?.value as T
}

/** Fait défiler (la fenêtre, sinon le plus grand bloc défilant) et rend la position, en écrans. */
const scriptDefiler = (n: number) => `(() => {
  const pas = Math.max(100, innerHeight - ${RECOUVREMENT})
  const doc = document.scrollingElement || document.documentElement
  // defiler = 0 : la page reste où elle s'est ouverte (le haut, ou l'ancre « #… » de l'adresse)
  if (${n} > 0) window.scrollTo(0, ${n} * pas)
  let haut = doc.scrollTop, total = doc.scrollHeight, vue = innerHeight
  // Page dont le contenu défile dans un bloc (corps fixe) : le plus grand bloc défilant
  if (doc.scrollHeight <= innerHeight + 4) {
    let choix = null, aire = 0, vus = 0
    for (const el of document.querySelectorAll('body *')) {
      if (++vus > 6000) break
      if (el.scrollHeight <= el.clientHeight + 40 || el.clientHeight < 200) continue
      const oy = getComputedStyle(el).overflowY
      if (oy !== 'auto' && oy !== 'scroll' && oy !== 'overlay') continue
      const a = el.clientWidth * el.clientHeight
      if (a > aire) { aire = a; choix = el }
    }
    if (choix) {
      const p = Math.max(100, choix.clientHeight - ${RECOUVREMENT})
      if (${n} > 0) choix.scrollTop = ${n} * p
      return { ecran: Math.round(choix.scrollTop / p) + 1, ecrans: Math.max(1, Math.ceil((choix.scrollHeight - choix.clientHeight) / p) + 1), fin: choix.scrollTop + choix.clientHeight >= choix.scrollHeight - 4 }
    }
  }
  return { ecran: Math.round(haut / pas) + 1, ecrans: Math.max(1, Math.ceil((total - vue) / pas) + 1), fin: haut + vue >= total - 4 }
})()`

/**
 * Ce que voit une personne : le texte des nœuds visibles à l'écran, celui de la suite (plus bas), dans l'ordre du
 * document, avec un retour à la ligne quand le texte passe à la ligne à l'écran ; les liens et images (texte
 * alternatif) à l'écran.
 */
export const SCRIPT_LIRE = `(() => {
  const vw = innerWidth, vh = innerHeight
  const r = document.createRange()
  const zone = () => ({ t: '', bas: -1e9, haut: -1e9, droite: 0, bloc: null, plein: false })
  const zones = { ecran: zone(), suite: zone() }
  const lim = { ecran: ${TEXTE_ECRAN}, suite: ${TEXTE_SUITE} }
  const racine = document.body || document.documentElement
  // Bloc d'affichage d'un élément (le premier ancêtre qui n'est pas « inline »), gardé en mémoire
  const blocs = new WeakMap()
  const blocDe = (el) => {
    const chemin = []
    let e = el, res = null
    while (e && e !== racine) {
      if (blocs.has(e)) { res = blocs.get(e); break }
      chemin.push(e)
      if (!/^(inline|contents)/.test(getComputedStyle(e).display)) { res = e; break }
      e = e.parentElement
    }
    res = res || racine
    for (const x of chemin) blocs.set(x, res)
    return res
  }
  // Élément caché à la vue (lui ou un ancêtre) : visibility, opacity 0, ou « visuellement caché » (clip, 1 × 1 px)
  const caches = new WeakMap()
  const cache = (el) => {
    if (!el || el === document.documentElement) return false
    if (caches.has(el)) return caches.get(el)
    const cs = getComputedStyle(el)
    const r = cs.visibility !== 'visible' || cs.opacity === '0' ||
      ((cs.position === 'absolute' || cs.position === 'fixed') && cs.clip && cs.clip !== 'auto') ||
      (cs.display !== 'inline' && el.offsetWidth <= 1 && el.offsetHeight <= 1 && /hidden|clip/.test(cs.overflow)) ||
      cache(el.parentElement)
    caches.set(el, r)
    return r
  }
  const w = document.createTreeWalker(racine, NodeFilter.SHOW_TEXT)
  let vus = 0
  for (let n = w.nextNode(); n && vus < 150000; n = w.nextNode()) {
    vus++
    const p = n.parentElement
    if (!p || /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE)$/.test(p.tagName)) continue
    const t = n.nodeValue.replace(/\\s+/g, ' ')
    if (!t.trim()) continue
    r.selectNodeContents(n)
    const b = r.getBoundingClientRect()
    if (b.width < 2 || b.height < 2 || b.right <= 0 || b.left >= vw || b.bottom <= 0 || cache(p)) continue
    const z = b.top < vh ? zones.ecran : zones.suite
    if (z.plein) { if (zones.ecran.plein && zones.suite.plein) break; continue }
    // Même ligne à l'écran : collé tel quel (« lien , » → « lien, »), avec une espace seulement si un vide sépare les
    // deux morceaux ou s'ils sont dans deux blocs différents (cellules d'un tableau, éléments d'un menu…). Ligne suivante du même paragraphe (coupure entre deux mots) : une espace.
    // Sinon (autre bloc, <br>, remontée vers une autre colonne) : retour à la ligne
    const bloc = blocDe(p)
    const saut = b.top >= z.bas - 3 || b.bottom <= z.haut + 3
    const blanc = z.t.endsWith(' ') || t.startsWith(' ')
    const sep = !z.t ? '' : !saut ? ((bloc !== z.bloc || b.left - z.droite > 2) && !blanc ? ' ' : '') : bloc === z.bloc && blanc ? '' : '\\n'
    z.t += sep + (sep === '\\n' || !z.t ? t.trimStart() : t)
    z.bas = saut ? b.bottom : Math.max(z.bas, b.bottom)
    z.haut = b.top
    z.droite = b.right
    z.bloc = bloc
    if (z.t.length > lim[z === zones.ecran ? 'ecran' : 'suite']) z.plein = true
  }
  const net = (s) => s.split('\\n').map((l) => l.replace(/ +/g, ' ').trim()).filter((l, i, a) => l || (i > 0 && a[i - 1])).join('\\n').trim()
  const dans = (el) => { const b = el.getBoundingClientRect(); return b.width > 1 && b.height > 1 && b.bottom > 0 && b.top < vh && b.right > 0 && b.left < vw && !cache(el) }
  const liens = [], vusL = new Set()
  for (const a of document.querySelectorAll('a[href]')) {
    if (liens.length >= ${MAX_LIENS}) break
    const h = a.href
    if (!/^https?:/i.test(h) || vusL.has(h) || !dans(a)) continue
    vusL.add(h)
    liens.push({ url: h, texte: (a.innerText || a.getAttribute('aria-label') || a.title || '').replace(/\\s+/g, ' ').trim().slice(0, 100) })
  }
  const images = []
  for (const im of document.querySelectorAll('img[alt]')) {
    if (images.length >= 12) break
    const alt = im.alt.replace(/\\s+/g, ' ').trim()
    if (alt.length > 2 && dans(im)) images.push(alt.slice(0, 120))
  }
  return { titre: document.title || '', url: location.href, ecran: net(zones.ecran.t), suite: net(zones.suite.t), ecranCoupe: zones.ecran.plein, suiteCoupee: zones.suite.plein, liens, images }
})()`

export type Lecture = { titre: string; url: string; ecran: string; suite: string; ecranCoupe: boolean; suiteCoupee: boolean; liens: Lien[]; images: string[] }
type Position = { ecran: number; ecrans: number; fin: boolean }

export const hoteDe = (url: string) => {
  try {
    return new URL(url).hostname.replace(/^\[|\]$/g, '')
  } catch {
    return ''
  }
}

/** Ressources bloquées, regroupées par raison : « adresse locale ou privée refusée (127.0.0.1, localhost) ». */
export function resumeBlocages(refus: Refus[]): string {
  const parRaison = new Map<string, Set<string>>()
  for (const r of refus) {
    const raison = r.raison.replace(/\s*\([^)]*\)\s*\.?$/, '').replace(/\.$/, '')
    if (!parRaison.has(raison)) parRaison.set(raison, new Set())
    parRaison.get(raison)!.add(r.hote)
  }
  return [...parRaison].map(([raison, hotes]) => `${raison} : ${[...hotes].slice(0, 6).join(', ')}${hotes.size > 6 ? '…' : ''}`).join(' ; ')
}

/** Défi anti-robots (Cloudflare, DataDome…) ou refus d'accès : rapporté, jamais contourné. */
export function defiAntiRobots(doc: Instance['document'], titre: string, texte: string): boolean {
  if (doc?.entetes['cf-mitigated'] === 'challenge') return true
  const statut = doc?.statut ?? 0
  const protection = /cloudflare|ddos-guard|datadome|perimeterx|akamai|sucuri|incapsula/i.test(`${doc?.entetes.server ?? ''} ${doc?.entetes['x-datadome'] ? 'datadome' : ''} ${doc?.entetes['x-sucuri-id'] ? 'sucuri' : ''}`)
  if ((statut === 403 || statut === 429 || statut === 503) && protection) return true
  return TITRE_DEFI.test(titre.trim()) && texte.length < 600
}

/** Charge la page ; rend le statut du document principal, ou un échec (adresse refusée, téléchargement…). */
async function naviguer(inst: Instance, url: string, signal: AbortSignal): Promise<{ ok: true } | EchecVue> {
  const s = inst.session
  inst.document = null
  inst.requetes.clear()
  inst.derniere = null
  const charge = inst.cdp.attendre('Page.loadEventFired', s, DELAI_CHARGEMENT_MS, signal)
  const nav = await inst.cdp.envoyer('Page.navigate', { url }, s, DELAI_CHARGEMENT_MS + 2000)
  const erreur = String(nav.errorText ?? '')
  if (erreur || nav.isDownload) {
    void charge
    const refus = inst.mandataire.refus.find((r) => r.hote === hoteDe(url)) ?? inst.mandataire.refus.at(-1)
    if (nav.isDownload || (/ERR_ABORTED/.test(erreur) && !refus))
      return echec('telechargement', "Cette adresse lance le téléchargement d'un fichier (ou a été interrompue) : refusé, « Voir la page » n'enregistre rien. web_fetch peut lire un fichier texte.")
    if (refus) return echec('adresse', `Adresse refusée par Lumen (${refus.hote}) : ${refus.raison} Seules les adresses publiques d'Internet sont ouvertes.`)
    return echec('reseau', `Page injoignable (${erreur.replace(/^net::/, '')}).`)
  }
  // Au plus 15 s : au-delà, on montre ce qui est déjà affiché. Navigation dans le même document (ancre « #… » de la
  // page déjà ouverte) : pas de nouveau chargement à attendre
  if (nav.loaderId) await charge
  await calme(inst, signal, 3000)
  // Réponse refusée par le mandataire (http en clair, ou redirection vers une adresse interdite)
  // (lu à travers un type élargi : TypeScript croit encore inst.document à null, remis plus haut avant les attentes)
  const doc = inst.document as Instance['document']
  const refusDoc = doc?.entetes['x-lumen-refus']
  if (refusDoc) return echec('adresse', `Adresse refusée par Lumen (${hoteDe(doc?.url ?? url)}) : ${decodeURIComponent(refusDoc)} Seules les adresses publiques d'Internet sont ouvertes.`)
  return { ok: true }
}

async function voir(u: URL, options: OptionsVue): Promise<Vue | EchecVue> {
  const debut = Date.now()
  const minuterie = AbortSignal.timeout(DELAI_TOTAL_MS)
  const signal = options.signal ? AbortSignal.any([options.signal, minuterie]) : minuterie
  const defiler = Math.min(MAX_DEFILER, Math.max(0, Math.round(Number(options.defiler) || 0)))
  annulerArret()
  let inst: Instance | null = null
  try {
    inst = await instance(options.resoudre ?? null)
    if (signal.aborted) throw new Error('annulé')
    const reprise = defiler > 0 && inst.derniere?.demandee === u.href && Date.now() - inst.derniere.quand < REPRISE_MS
    if (!reprise) {
      inst.mandataire.remettreAZero()
      const n = await naviguer(inst, u.href, signal)
      if (!n.ok) return n
      inst.derniere = { demandee: u.href, quand: Date.now() }
    }
    const pos = await evaluer<Position>(inst, scriptDefiler(defiler))
    if (defiler > 0) {
      await attendreMs(300, signal) // images chargées au défilement
      await calme(inst, signal, 2500)
    }
    if (signal.aborted) throw new Error('annulé')
    const lu = await evaluer<Lecture>(inst, SCRIPT_LIRE)
    let cap = await inst.cdp.envoyer('Page.captureScreenshot', { format: 'jpeg', quality: 72, captureBeyondViewport: false, optimizeForSpeed: true }, inst.session, 15_000)
    if (String(cap.data ?? '').length > 2_000_000) cap = await inst.cdp.envoyer('Page.captureScreenshot', { format: 'jpeg', quality: 45, captureBeyondViewport: false }, inst.session, 15_000)
    const image = `data:image/jpeg;base64,${String(cap.data ?? '')}`
    if (/^chrome-error:/.test(lu.url)) {
      const refus = inst.mandataire.refus.at(-1)
      return echec(refus ? 'adresse' : 'reseau', refus ? `La page a voulu aller vers une adresse refusée par Lumen (${refus.hote}) : ${refus.raison}` : 'La page a fini sur une erreur de chargement du navigateur.')
    }
    const doc = inst.document
    const statut = doc?.statut ?? 0
    const texte = [lu.ecran, lu.suite].filter(Boolean).join('\n')
    const bloquees = [...inst.mandataire.refus]
    const vue: Vue = {
      ok: true,
      url: lu.url || doc?.url || u.href,
      demandee: u.href,
      titre: lu.titre.trim(),
      statut,
      image,
      largeur: LARGEUR,
      hauteur: HAUTEUR,
      ecran: pos.ecran,
      ecrans: pos.ecrans,
      texteEcran: lu.ecran,
      texteSuite: lu.suite,
      liens: lu.liens,
      bloquees,
      octets: inst.mandataire.octets(),
      ms: Date.now() - debut,
      output: '',
    }
    vue.output = vueEnTexte(vue, lu, defiler, pos, inst.mandataire.coupe())
    if (defiAntiRobots(doc, vue.titre, texte))
      return echec('robots', `Ce site affiche une vérification anti-robots ou refuse l'accès (${statut || 'défi'}) : Lumen ne la contourne pas. La capture montre ce que le site affiche. Ouvrez la page dans votre navigateur, ou cherchez une autre source.\n\n${vue.output}`, { image, url: vue.url, titre: vue.titre })
    if (statut >= 400)
      return echec('statut', `La page a répondu ${statut}. Ce qu'elle affiche :\n\n${vue.output}`, { image, url: vue.url, titre: vue.titre })
    return vue
  } catch (e) {
    if (inst && !inst.cdp.ferme) void inst.cdp.envoyer('Page.stopLoading', {}, inst.session, 3000).catch(() => {})
    if (inst) inst.derniere = null
    if (options.signal?.aborted) return echec('delai', 'Affichage de la page annulé.')
    if (minuterie.aborted) return echec('delai', `La page n'a pas pu être affichée à temps (${DELAI_TOTAL_MS / 1000} s au plus).`)
    if (e instanceof ErreurVue) return echec(e.raison, e.message)
    return echec('navigateur', `Navigateur sans interface : ${(e as Error).message}`)
  } finally {
    armerArret()
  }
}

/** Le texte que lit le modèle. */
function vueEnTexte(v: Vue, lu: Lecture, defiler: number, pos: Position, coupe: boolean): string {
  const parties = [`${v.titre || hoteDe(v.url)}\n${v.url}`]
  const fin = pos.fin ? (pos.ecrans > 1 ? ' : bas de la page' : ' : toute la page tient à l’écran') : ''
  const plusLoin = defiler > 0 && pos.ecran < defiler + 1 ? ` (demandé : écran ${defiler + 1}, la page s'arrête avant)` : ''
  parties.push(`Écran ${pos.ecran} sur ${pos.ecrans}${fin}${plusLoin}. Capture de cet écran jointe (${v.largeur} × ${v.hauteur} px).`)
  parties.push(lu.ecran ? `Texte visible à l'écran :\n${couper(lu.ecran, TEXTE_ECRAN)}` : "Texte visible à l'écran : (aucun : image, vidéo, carte, ou page encore vide)")
  if (lu.images.length) parties.push(`Images à l'écran (texte alternatif) : ${lu.images.join(' ; ')}`)
  if (lu.suite) parties.push(`Plus bas dans la page (texte seulement ; web_view avec defiler=${pos.ecran} pour voir l'écran suivant) :\n${couper(lu.suite, TEXTE_SUITE)}`)
  if (lu.liens.length) parties.push(`Liens à l'écran :\n${lu.liens.map((l) => `- ${l.texte || '(sans texte)'} : ${l.url}`).join('\n')}`)
  if (v.bloquees.length) parties.push(`Bloqué par Lumen (${v.bloquees.length} ressource${v.bloquees.length > 1 ? 's' : ''}) : ${resumeBlocages(v.bloquees)}.`)
  if (coupe) parties.push(`(Page coupée : plus de ${LIMITE_OCTETS / 1048576} Mo téléchargés.)`)
  return parties.join('\n\n')
}

/** Voir une page : voir l'en-tête du fichier. */
export async function voirPage(adresse: string, options: OptionsVue = {}): Promise<Vue | EchecVue> {
  let u: URL
  try {
    u = new URL(String(adresse ?? '').trim())
  } catch {
    return echec('url', `Adresse invalide : ${String(adresse ?? '').slice(0, 200)}`)
  }
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return echec('url', 'Seules les adresses http(s) sont acceptées.')
  // Vérifiée ici avec les règles du mandataire, sans rien lancer : un refus est immédiat
  const ip = await cibleVerifiee(u, options.resoudre ?? resoudreDns)
  if ('refus' in ip) return echec(ip.raison === 'url' || ip.raison === 'dns' ? ip.raison : 'adresse', ip.refus)
  // Une page à la fois (un seul onglet) : les demandes attendent leur tour
  const tour = G.file.then(() => voir(u, options))
  G.file = tour.catch(() => undefined)
  return tour
}

// ---------- route du pont (agent/bridge.ts)

type Send = (res: ServerResponse, status: number, data: unknown) => void
const objet = (v: unknown): Obj => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {})

/**
 * POST /agent/web/view (le jeton est vérifié par le pont avant l'appel) : voir l'en-tête du fichier. `essai` : tests
 * seulement (faux DNS) ; le pont ne le donne jamais.
 */
export async function routeVoirPage(
  req: IncomingMessage,
  res: ServerResponse,
  send: Send,
  readBody: (req: IncomingMessage) => Promise<unknown>,
  essai: Pick<OptionsVue, 'resoudre'> = {},
) {
  if (req.method !== 'POST') return send(res, 405, { ok: false, output: 'Méthode non permise' })
  // « Arrêter » dans Lumen (ou page rechargée) : l'affichage s'arrête aussi
  const ctl = new AbortController()
  res.on('close', () => {
    if (!res.writableEnded) ctl.abort()
  })
  try {
    const b = objet(await readBody(req))
    const r = await voirPage(String(b.url ?? ''), { defiler: Number(b.defiler) || 0, signal: ctl.signal, resoudre: essai.resoudre })
    // Rien de plus que ce dont l'interface a besoin (le texte, la capture, l'adresse et le titre)
    return send(res, 200, r.ok ? { ok: true, output: r.output, image: r.image, url: r.url, titre: r.titre, ecran: r.ecran, ecrans: r.ecrans, ms: r.ms } : r)
  } catch (e) {
    return send(res, 500, { ok: false, output: `Voir la page : ${(e as Error).message}` })
  }
}
