// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Moteurs locaux compatibles OpenAI que Lumen démarre et arrête tout seul :
 *  - Strata (https://github.com/Niko1221/Strata), http://127.0.0.1:8080, modèles nommés « strata/<id> » ;
 *  - le moteur de Lumen (dossier moteur/), http://127.0.0.1:8081, modèles nommés « lumen/<id> ».
 * agent/strata.ts traduit pour eux l'API d'Ollama et s'appuie sur ce module pour :
 *  - savoir quels modèles chacun sert, même arrêté : les préréglages de Strata ; pour le nôtre, tous les GGUF qu'il sait
 *    lire dans LUMEN_MODELES_DIRS (« python -m lumen_moteur --lister », qui ne lit que leurs en-têtes ; liste gardée 30 s) ;
 *  - le démarrer avec le modèle qu'une discussion ou un chargement vise (relancé s'il en sert un autre), et attendre
 *    qu'il réponde (3 min au plus) ;
 *  - n'en faire tourner qu'un à la fois (32 Go de mémoire) : démarrer l'un arrête l'autre ;
 *  - l'arrêter après inactivité (keep_alive de la requête : 30 min par défaut, -1 = jamais) s'il l'a lancé lui-même,
 *    quand on le décharge (keep_alive 0), et quand Lumen s'arrête ;
 *  - garder dans ~/.lumen/moteurs.json les capacités et le gabarit de chaque modèle, lus quand il tourne, et la dernière
 *    liste de nos modèles (reprise si le listeur échoue) ;
 *  - régler la mémoire de notre moteur : « rapide » (par défaut, ≈ 17 Go) ou « econome » (cache d'experts réduit,
 *    ≈ 11 à 14 Go). Réglage gardé dans moteurs.json (clé « memoire »), donné au moteur à chaque démarrage (--memoire, et
 *    LUMEN_MEMOIRE dans son environnement). GET /lumen/api/reglages le lit, POST l'enregistre (agent/strata.ts) ; si le
 *    moteur tourne avec l'autre mode et que Lumen l'a lancé, il est redémarré avec le même modèle et la réponse n'arrive
 *    qu'une fois qu'il est de nouveau prêt (une réponse en cours est coupée) ; lancé hors de Lumen, il n'est pas touché.
 * Tout reste sur cet ordinateur.
 *
 * Réglages (variables d'environnement ; les tests s'en servent pour lancer de faux moteurs : scripts/test-moteurs.mjs) :
 *   STRATA_URL, STRATA_CMD, STRATA_STOP_CMD     adresse de Strata, commandes de démarrage et d'arrêt (shell)
 *   LUMEN_MOTEUR_URL, LUMEN_MOTEUR_CMD, LUMEN_MOTEUR_STOP_CMD   idem pour notre moteur. Dans LUMEN_MOTEUR_CMD, {modele},
 *                        {nom} et {memoire} deviennent le fichier et le nom du modèle choisi et le mode de mémoire (déjà
 *                        entre guillemets), aussi donnés au processus dans LUMEN_MODELE_CHOISI, LUMEN_NOM_CHOISI et LUMEN_MEMOIRE
 *   LUMEN_MODELES_DIRS   dossiers où notre moteur cherche ses modèles, séparés par « : » (~/modeles-geants:~/modeles-ia)
 *   LUMEN_MOTEUR_LISTER_CMD   commande (shell) à la place du listeur ; elle imprime le même JSON
 *   LUMEN_CATALOGUE_S    durée de validité de la liste trouvée, en secondes (30)
 *   LUMEN_MOTEUR_MODELE  un GGUF de plus pour notre moteur, ajouté s'il n'est pas déjà dans la liste
 *   LUMEN_ETAT_DIR       dossier du cache et des journaux (~/.lumen)
 *   LUMEN_DEMARRAGE_S    attente maximale d'un démarrage, en secondes (180)
 *   XDG_CONFIG_HOME, XDG_STATE_HOME   où chercher les préréglages de Strata (comme Strata lui-même)
 */
import { spawn, spawnSync, execFile } from 'node:child_process'
import { closeSync, existsSync, openSync, promises as fs, readFileSync, writeSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { exec, sleep } from './proc'

type Obj = Record<string, unknown>

/** Un modèle servi par un moteur, avec ce qu'en lit Lumen (capacités, gabarit, fichier). */
export type ModeleMoteur = {
  id: string
  ctx: number
  vision: boolean
  tools: boolean
  thinking: boolean
  template: string
  size: number
  modified: string
}

type Commande = { cmd: string; args: string[]; cwd?: string; env?: Record<string, string> }

/**
 * Modèle qu'un moteur sait servir, même arrêté. `preset` : préréglage Strata qui le lance ;
 * `taille` (octets, tous morceaux) et `modifie` : donnés par le listeur de notre moteur.
 */
type Connu = { id: string; fichier?: string; preset?: string; taille?: number; modifie?: string }

/** Réglage de mémoire de notre moteur : « rapide » (cache d'experts complet) ou « econome » (cache réduit). */
export type ModeMemoire = 'rapide' | 'econome'
export const estModeMemoire = (v: unknown): v is ModeMemoire => v === 'rapide' || v === 'econome'

export type Moteur = {
  cle: 'strata' | 'lumen'
  /** Nom dans les messages : « Strata », « Le moteur de Lumen ». */
  nom: string
  /** Début du nom des modèles dans Lumen (« strata/ ») et chemin du traducteur (« /strata »). */
  prefixe: string
  chemin: string
  url: string
  famille: string
  /** Réponse aux demandes de téléchargement ou de suppression : ces modèles ne se gèrent pas depuis Lumen. */
  geres: string
  /** Commande qui le démarre avec ce modèle (et ce réglage de mémoire, pour le nôtre) ; null s'il n'est pas installé (ou le fichier du modèle introuvable). */
  demarrage: (k: Connu, memoire: ModeMemoire) => Commande | null
  /** Commande qui l'arrête ; null : Lumen arrête lui-même le processus. */
  arret: (preset?: string) => Commande | null
  connus: () => Promise<Connu[]>
  /** Message quand il ne peut pas être démarré avec ce modèle. */
  absent: (k: Connu) => string
}

export class ErreurMoteur extends Error {
  statut: number
  constructor(statut: number, message: string) {
    super(message)
    this.statut = statut
  }
}

// ---------- réglages

const HOME = os.homedir()
const estWin = process.platform === 'win32'
const developper = (p: string) => (p === '~' || p.startsWith('~/') ? path.join(HOME, p.slice(1)) : p)
/** Chemin affiché dans les messages, avec « ~ » pour le dossier personnel. */
const enClair = (p: string) => (p === HOME || p.startsWith(HOME + path.sep) ? `~${p.slice(HOME.length)}` : p)
const sansSlash = (u: string) => u.replace(/\/+$/, '')
const portDe = (url: string) => {
  const u = new URL(url)
  return u.port || (u.protocol === 'https:' ? '443' : '80')
}
const local = (url: string) => ['127.0.0.1', 'localhost', '[::1]'].includes(new URL(url).hostname)
const shell = (s: string): Commande => (estWin ? { cmd: 'cmd.exe', args: ['/d', '/s', '/c', s] } : { cmd: '/bin/sh', args: ['-c', s] })
/** Entre guillemets pour le shell qui lance une commande de réglage (LUMEN_MOTEUR_CMD). */
const citer = (s: string) => (estWin ? `"${s.replace(/"/g, '""')}"` : `'${s.replace(/'/g, `'\\''`)}'`)

const ETAT_DIR = developper(process.env.LUMEN_ETAT_DIR || path.join(HOME, '.lumen'))
const CACHE = path.join(ETAT_DIR, 'moteurs.json')
const JOURNAUX = path.join(ETAT_DIR, 'moteur')
const DEMARRAGE_MS = (Number(process.env.LUMEN_DEMARRAGE_S) || 180) * 1000
const GARDE_MS = 30 * 60_000

// Strata : préréglages de « strata launch », lus comme Strata les range (XDG)
const STRATA_URL = sansSlash(process.env.STRATA_URL ?? 'http://127.0.0.1:8080')
const STRATA_BIN = path.join(HOME, '.local', 'bin', 'strata')
const STRATA_PRESET = 'Flash-Next Lumen'

async function presetsStrata(): Promise<Connu[]> {
  const config = path.join(process.env.XDG_CONFIG_HOME || path.join(HOME, '.config'), 'strata', 'launch-presets')
  const etat = path.join(process.env.XDG_STATE_HOME || path.join(HOME, '.local', 'state'), 'strata', 'launch')
  const port = portDe(STRATA_URL)
  const sortie: Connu[] = []
  for (const n of (await fs.readdir(config).catch((): string[] => [])).filter((n) => n.endsWith('.json'))) {
    try {
      const p = JSON.parse(await fs.readFile(path.join(config, n), 'utf8')) as Obj
      if (p.port != null && String(p.port) !== port) continue // autre adresse : un autre serveur que celui de Lumen
      // Le nom du modèle n'est connu qu'après un premier lancement du préréglage (état écrit par Strata)
      const s = JSON.parse(await fs.readFile(path.join(etat, n), 'utf8')) as Obj
      const id = String(s.model_name ?? '')
      if (!id || sortie.some((k) => k.id === id)) continue
      const args = Array.isArray(s.args) ? s.args.map(String) : []
      const i = args.indexOf('--native')
      sortie.push({ id, fichier: i >= 0 ? args[i + 1] : args.find((a) => a.endsWith('.gguf')), preset: String(p.name ?? STRATA_PRESET) })
    } catch {
      /* préréglage jamais lancé ou illisible : ignoré */
    }
  }
  return sortie
}

// Notre moteur : moteur/.venv/bin/python -m lumen_moteur --modele <gguf> --nom <id> --port 8081
const LUMEN_URL = sansSlash(process.env.LUMEN_MOTEUR_URL ?? 'http://127.0.0.1:8081')
const MOTEUR_DIR = fileURLToPath(new URL('../moteur', import.meta.url))
const MOTEUR_PY = path.join(MOTEUR_DIR, '.venv', 'bin', 'python')
/** Dossiers où il cherche ses modèles : « : » entre deux (« ; » sous Windows, comme PATH) ; absolus, car le listeur tourne dans moteur/. */
const MODELES_DIRS = (process.env.LUMEN_MODELES_DIRS || ['~/modeles-geants', '~/modeles-ia'].join(path.delimiter))
  .split(path.delimiter)
  .map((d) => d.trim())
  .filter(Boolean)
  .map((d) => path.resolve(developper(d)))
const MODELE_EN_PLUS = process.env.LUMEN_MOTEUR_MODELE ? path.resolve(developper(process.env.LUMEN_MOTEUR_MODELE)) : null
const CATALOGUE_MS = (Number(process.env.LUMEN_CATALOGUE_S) || 30) * 1000
/** Le listeur ne lit que des en-têtes (≈ 1 s) : au-delà, quelque chose cloche. */
const LISTEUR_MS = 30_000
/** Nom annoncé par le moteur (lumen_moteur/__main__.py) : « lumen- » + nom du fichier sans « -0000N-of-0000M.gguf », en minuscules. */
const nomLumen = (f: string) => `lumen-${path.basename(f).replace(/\.gguf$/, '').replace(/-\d{5}-of-\d{5}$/, '').toLowerCase()}`
const lumenInstalle = () => existsSync(MOTEUR_PY)
/** Le moteur connaît --memoire (sinon argparse refuserait de démarrer) ; LUMEN_MEMOIRE lui est donné dans tous les cas. */
const moteurConnaitMemoire = () => {
  try {
    return readFileSync(path.join(MOTEUR_DIR, 'lumen_moteur', '__main__.py'), 'utf8').includes('--memoire')
  } catch {
    return false
  }
}

export const MOTEURS: Moteur[] = [
  {
    cle: 'strata',
    nom: 'Strata',
    prefixe: 'strata/',
    chemin: '/strata',
    url: STRATA_URL,
    famille: 'Strata',
    geres: 'Les modèles Strata se gèrent avec Strata lui-même (« strata launch »), pas depuis Lumen.',
    demarrage: (k) =>
      process.env.STRATA_CMD
        ? shell(process.env.STRATA_CMD)
        : existsSync(STRATA_BIN)
          ? { cmd: STRATA_BIN, args: ['launch', '--preset', k.preset ?? STRATA_PRESET, '--no-tui'] }
          : null,
    arret: (preset) =>
      process.env.STRATA_STOP_CMD
        ? shell(process.env.STRATA_STOP_CMD)
        : existsSync(STRATA_BIN)
          ? { cmd: STRATA_BIN, args: ['launch', '--stop', ...(preset ? ['--preset', preset] : [])] }
          : null,
    connus: presetsStrata,
    absent: () => `Strata n'est pas installé (${STRATA_BIN} introuvable).`,
  },
  {
    cle: 'lumen',
    nom: 'Le moteur de Lumen',
    prefixe: 'lumen/',
    chemin: '/lumen',
    url: LUMEN_URL,
    famille: 'Lumen',
    geres: `Les modèles du moteur de Lumen sont les fichiers GGUF qu'il sait lire dans ${MODELES_DIRS.map(enClair).join(' et ')} (réglage LUMEN_MODELES_DIRS) : ajoutez-les ou retirez-les là, pas depuis cette page.`,
    demarrage: (k, memoire) => {
      const choisi = { LUMEN_MODELE_CHOISI: k.fichier ?? '', LUMEN_NOM_CHOISI: k.id, LUMEN_MEMOIRE: memoire }
      const cmd = process.env.LUMEN_MOTEUR_CMD
      // Fonctions de remplacement : un « $ » dans le chemin ne doit rien déclencher
      if (cmd) {
        const c = cmd
          .replace(/\{modele\}/g, () => citer(k.fichier ?? ''))
          .replace(/\{nom\}/g, () => citer(k.id))
          .replace(/\{memoire\}/g, () => citer(memoire))
        return { ...shell(c), env: choisi }
      }
      if (!lumenInstalle() || !k.fichier || !existsSync(k.fichier)) return null
      const u = new URL(LUMEN_URL)
      // --nom : celui du listeur, pour que le moteur annonce exactement le nom que Lumen attend
      return {
        cmd: MOTEUR_PY,
        args: [
          ...['-m', 'lumen_moteur', '--modele', k.fichier, '--nom', k.id, '--hote', u.hostname, '--port', portDe(LUMEN_URL)],
          ...(moteurConnaitMemoire() ? ['--memoire', memoire] : []),
        ],
        cwd: MOTEUR_DIR,
        env: choisi,
      }
    },
    arret: () => (process.env.LUMEN_MOTEUR_STOP_CMD ? shell(process.env.LUMEN_MOTEUR_STOP_CMD) : null),
    connus: () => connusLumen(),
    absent: (k) =>
      lumenInstalle()
        ? `Le moteur de Lumen ne trouve plus le fichier de « ${k.id} » (${k.fichier ? enClair(k.fichier) : 'aucun fichier'}) : déplacé ou supprimé ?`
        : `Le moteur de Lumen n'est pas installé : ${enClair(path.join(MOTEUR_DIR, '.venv'))} introuvable (voir moteur/README.md).`,
  },
]

// ---------- état (sur globalThis : il survit aux rechargements de la configuration de Vite)

type Etat = {
  /** Processus lancé par Lumen (chef de son groupe), tant qu'il tourne. */
  pid: number | null
  /** Lumen l'a démarré lui-même : il peut l'arrêter après inactivité. */
  lance: boolean
  preset?: string
  /** Modèle avec lequel Lumen l'a démarré : on sait ce qu'il sert même quand il est trop occupé pour répondre. */
  modele?: string
  /** Réglage de mémoire avec lequel Lumen l'a démarré. */
  memoire?: ModeMemoire
  enCours: number
  /** keep_alive de la dernière requête, en millisecondes ; < 0 : jamais d'arrêt. */
  garde: number
  echeance: number | null
  minuteur: ReturnType<typeof setTimeout> | null
}

/** Liste des modèles d'un moteur trouvée par son listeur, et quand. */
type Catalogue = { at: number; liste: Connu[] | null; enCours: Promise<Connu[]> | null; erreur: string }

type Global = {
  etats: Map<string, Etat>
  file: Promise<unknown>
  ecriture: Promise<unknown>
  cache: Record<string, Omit<ModeleMoteur, 'id'>> | null
  sortie: boolean
  /** Ajoutés après coup : absents d'un état laissé par une version précédente de ce module. */
  catalogues?: Map<string, Catalogue>
  listes?: Record<string, unknown>
  memoire?: ModeMemoire
}

const G = ((globalThis as Obj).__lumenMoteurs ??= {
  etats: new Map(),
  file: Promise.resolve(),
  ecriture: Promise.resolve(),
  cache: null,
  sortie: false,
}) as Global
const catalogues = (G.catalogues ??= new Map<string, Catalogue>())

function etatDe(m: Moteur): Etat {
  let e = G.etats.get(m.cle)
  if (!e) G.etats.set(m.cle, (e = { pid: null, lance: false, enCours: 0, garde: GARDE_MS, echeance: null, minuteur: null }))
  return e
}

/** Démarrages et arrêts, un à la fois pour tous les moteurs (un seul gros moteur en mémoire). */
function exclusif<T>(fn: () => Promise<T>): Promise<T> {
  const p = G.file.then(fn, fn)
  G.file = p.catch(() => {})
  return p
}

// ---------- les modèles de notre moteur : ceux que son listeur trouve dans LUMEN_MODELES_DIRS

/** Commande qui liste nos modèles ; null : rien à lister (moteur pas installé ou trop ancien pour lister, aucun dossier). */
function commandeListeur(): Commande | null {
  if (process.env.LUMEN_MOTEUR_LISTER_CMD) return shell(process.env.LUMEN_MOTEUR_LISTER_CMD)
  const dossiers = MODELES_DIRS.filter((d) => existsSync(d))
  // Sans lumen_moteur/catalogue.py, le moteur ne sait pas lister : inutile de lancer Python (et MLX) pour une erreur
  if (!dossiers.length || !lumenInstalle() || !existsSync(path.join(MOTEUR_DIR, 'lumen_moteur', 'catalogue.py'))) return null
  return { cmd: MOTEUR_PY, args: ['-m', 'lumen_moteur', '--lister', ...dossiers], cwd: MOTEUR_DIR }
}

/** Sortie standard d'une commande ; une erreur avec la fin de ce qu'elle a écrit si elle échoue ou dépasse `ms`. */
const sortieDe = (c: Commande, ms: number) =>
  new Promise<string>((resolve, reject) =>
    execFile(c.cmd, c.args, { cwd: c.cwd, timeout: ms, killSignal: 'SIGKILL', maxBuffer: 32 * 2 ** 20, windowsHide: true }, (err, out, errs) => {
      if (!err) return resolve(String(out))
      reject(new Error(err.killed ? `pas de réponse en ${ms / 1000} s` : (String(errs).trim() || err.message).slice(-300)))
    }),
  )

/** Lit le JSON du listeur : seuls les modèles pris en charge deviennent des modèles de Lumen, un seul par nom. */
function lireListe(sortie: string): Connu[] {
  let j: { modeles?: unknown } | null
  try {
    j = JSON.parse(sortie) as { modeles?: unknown } | null
  } catch {
    throw new Error(`sortie illisible : ${sortie.trim().slice(0, 200) || '(vide)'}`)
  }
  if (!Array.isArray(j?.modeles)) throw new Error('réponse sans liste « modeles »')
  const liste: Connu[] = []
  for (const x of j.modeles as (Obj | null)[]) {
    const nom = x?.nom
    const chemin = x?.chemin
    if (x?.pris_en_charge !== true || typeof nom !== 'string' || !nom || typeof chemin !== 'string' || !chemin) continue
    // Deux fichiers du même nom dans deux dossiers : le moteur les annoncerait pareil, on garde le premier
    if (liste.some((k) => k.id === nom)) continue
    const taille = Number(x.taille)
    liste.push({
      id: nom,
      fichier: path.resolve(developper(chemin)),
      ...(taille > 0 ? { taille } : {}),
      ...(typeof x.modifie === 'string' && x.modifie ? { modifie: x.modifie } : {}),
    })
  }
  return liste
}

async function rafraichir(c: Catalogue): Promise<Connu[]> {
  const cmd = commandeListeur()
  let liste: Connu[]
  try {
    liste = cmd ? lireListe(await sortieDe(cmd, LISTEUR_MS)) : []
    // Attendue (quelques ms) : sans cela, un Lumen arrêté juste après gardait l'ancienne liste sur disque, avec des
    // modèles retirés depuis (course vue dans scripts/test-moteurs.mjs, cas 14)
    if (cmd) await memoriserListe('lumen', liste)
    c.erreur = ''
  } catch (e) {
    const msg = (e as Error).message
    if (msg !== c.erreur) console.warn(`[Lumen] Le moteur de Lumen n'a pas pu lister ses modèles (${msg}) : dernière liste connue gardée.`)
    c.erreur = msg
    // Dernière liste connue : celle d'avant, sinon celle gardée sur disque (Lumen vient de démarrer)
    liste = c.liste ?? (await listeSurDisque('lumen')) ?? []
  }
  c.liste = liste
  c.at = Date.now()
  return liste
}

/** Modèles trouvés par le listeur, gardés CATALOGUE_MS : l'interface redemande la liste toutes les 30 s. */
async function catalogueLumen(): Promise<Connu[]> {
  let c = catalogues.get('lumen')
  if (!c) catalogues.set('lumen', (c = { at: 0, liste: null, enCours: null, erreur: '' }))
  if (c.liste && Date.now() - c.at < CATALOGUE_MS) return c.liste
  const cat = c
  cat.enCours ??= rafraichir(cat).finally(() => (cat.enCours = null))
  // Une liste plus ancienne existe : on ne la fait pas attendre plus de 3 s (l'interface abandonne au bout de 5)
  return cat.liste ? Promise.race([cat.enCours, sleep(3000).then(() => cat.liste ?? [])]) : cat.enCours
}

/** Modèles de notre moteur : ceux du listeur, plus LUMEN_MOTEUR_MODELE s'il n'y est pas déjà. */
async function connusLumen(): Promise<Connu[]> {
  const liste = await catalogueLumen()
  const f = MODELE_EN_PLUS
  if (!f || !existsSync(f) || !(process.env.LUMEN_MOTEUR_CMD || lumenInstalle())) return liste
  const id = nomLumen(f)
  return liste.some((k) => k.id === id || k.fichier === f) ? liste : [...liste, { id, fichier: f }]
}

// ---------- ce que sert un moteur

const now = () => new Date().toISOString()

const getJson = async <T>(url: string, ms = 3000): Promise<T> => {
  const r = await fetch(url, { signal: AbortSignal.timeout(ms) })
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
  return (await r.json()) as T
}

const charge = (m: Obj) => ((m.status as Obj | undefined)?.value ?? 'loaded') === 'loaded'

type Sonde = { etat: 'arrete' } | { etat: 'occupe' } | { etat: 'chargement' } | { etat: 'pret'; ids: string[] }

/** arrete : personne n'écoute ; occupe : pas de réponse à temps ; chargement : répond, mais aucun modèle prêt. */
async function sonder(m: Moteur, ms = 3000): Promise<Sonde> {
  try {
    const r = await fetch(`${m.url}/v1/models`, { signal: AbortSignal.timeout(ms) })
    if (!r.ok) return { etat: 'chargement' }
    const ids = (((await r.json()) as { data?: Obj[] }).data ?? []).filter(charge).map((x) => String(x.id))
    return ids.length ? { etat: 'pret', ids } : { etat: 'chargement' }
  } catch (e) {
    return (e as Error).name === 'TimeoutError' ? { etat: 'occupe' } : { etat: 'arrete' }
  }
}

/**
 * Il sert déjà `id` : prêt avec lui, ou trop occupé pour répondre (il génère) alors que Lumen l'a démarré avec lui.
 * Occupé et lancé hors de Lumen : on ne peut pas savoir, la requête attendra son tour chez lui.
 */
const sert = (m: Moteur, s: Sonde, id: string) => (s.etat === 'pret' ? s.ids.includes(id) : s.etat === 'occupe' && (etatDe(m).modele ?? id) === id)

const fichiers = new Map<string, { size: number; modified: string }>()

/** Taille sur disque du modèle : tous les morceaux « …-0000N-of-0000M.gguf » de son fichier principal. */
async function fileInfo(file: string): Promise<{ size: number; modified: string }> {
  const known = fichiers.get(file)
  if (known) return known
  const info = { size: 0, modified: now() }
  try {
    const dir = path.dirname(file)
    const base = path.basename(file)
    const shard = base.match(/^(.*)-\d{5}-of-(\d{5})\.gguf$/i)
    const names = shard ? (await fs.readdir(dir)).filter((n) => n.startsWith(`${shard[1]}-`) && n.endsWith(`-of-${shard[2]}.gguf`)) : [base]
    for (const n of names) info.size += (await fs.stat(path.join(dir, n))).size
    info.modified = (await fs.stat(file)).mtime.toISOString()
  } catch {
    /* fichier inconnu : taille 0 */
  }
  if (file) fichiers.set(file, info)
  return info
}

/** Taille et date d'un modèle connu : celles du listeur, sinon lues sur le disque. */
async function tailleDe(k: Connu): Promise<{ size: number; modified: string }> {
  if (!k.taille) return fileInfo(k.fichier ?? '')
  return { size: k.taille, modified: k.modifie ?? (await fileInfo(k.fichier ?? '')).modified }
}

/** Modèles servis par le moteur s'il tourne (null sinon), avec capacités et gabarit lus dans /props ; gardés en cache. */
export async function modelesActifs(m: Moteur): Promise<ModeleMoteur[] | null> {
  try {
    const [list, props] = await Promise.all([getJson<{ data?: Obj[] }>(`${m.url}/v1/models`), getJson<Obj>(`${m.url}/props`).catch((): Obj => ({}))])
    const template = String(props.chat_template ?? '')
    const caps = (props.chat_template_caps ?? {}) as Obj
    const vision = (props.modalities as Obj | undefined)?.vision === true
    const file = await fileInfo(String(props.model_path ?? ''))
    const modeles = (list.data ?? []).filter(charge).map((x) => ({
      id: String(x.id),
      ctx: Number(x.context_length ?? x.max_model_len) || 32768,
      vision: vision || ((x.architecture as Obj | undefined)?.input_modalities as string[] | undefined)?.includes('image') === true,
      tools: caps.supports_tools !== false,
      thinking: template.includes('<think>'),
      template,
      size: file.size,
      modified: file.modified,
    }))
    void memoriser(m, modeles)
    return modeles
  } catch {
    return null
  }
}

// ---------- ~/.lumen/moteurs.json : capacités des modèles et dernière liste de chaque listeur

const lireFichier = async (): Promise<Obj> => {
  try {
    return (JSON.parse(await fs.readFile(CACHE, 'utf8')) as Obj | null) ?? {}
  } catch {
    return {}
  }
}

async function lireCache(): Promise<NonNullable<Global['cache']>> {
  G.cache ??= ((await lireFichier()).modeles ?? {}) as NonNullable<Global['cache']>
  return G.cache
}

async function lireListes(): Promise<Record<string, unknown>> {
  G.listes ??= ((await lireFichier()).listes ?? {}) as Record<string, unknown>
  return G.listes
}

/** Dernière liste trouvée par le listeur, gardée sur disque : reprise s'il échoue juste après le démarrage de Lumen. */
async function listeSurDisque(cle: string): Promise<Connu[] | undefined> {
  const l = (await lireListes())[cle]
  return Array.isArray(l) ? (l as Connu[]).filter((k) => typeof k?.id === 'string' && k.id) : undefined
}

/** Réglage de mémoire de notre moteur : « rapide » s'il est absent ou invalide. */
async function lireMemoire(): Promise<ModeMemoire> {
  if (!G.memoire) {
    const v = (await lireFichier()).memoire
    G.memoire ??= estModeMemoire(v) ? v : 'rapide'
  }
  return G.memoire
}

/**
 * Applique `maj` puis, si elle a changé quelque chose, réécrit le fichier (en entier, sans perdre les clés qu'on ne
 * connaît pas ; fichier temporaire puis renommage : jamais à moitié écrit) ; une écriture à la fois.
 */
function sauver(maj: () => Promise<boolean>): Promise<void> {
  const tache = G.ecriture.then(async () => {
    if (!(await maj())) return
    const [avant, modeles, listes, memoire] = await Promise.all([lireFichier(), lireCache(), lireListes(), lireMemoire()])
    await fs.mkdir(ETAT_DIR, { recursive: true })
    await fs.writeFile(`${CACHE}.tmp`, JSON.stringify({ ...avant, version: 1, modeles, listes, memoire }, null, 1))
    await fs.rename(`${CACHE}.tmp`, CACHE)
  })
  G.ecriture = tache.catch(() => {})
  return tache.catch(() => {})
}

/** Capacités et gabarit gardés : la liste et /api/show en ont besoin moteur arrêté. */
function memoriser(m: Moteur, modeles: ModeleMoteur[]): Promise<void> {
  return sauver(async () => {
    const cache = await lireCache()
    let change = false
    for (const { id, ...reste } of modeles) {
      if (JSON.stringify(cache[m.prefixe + id]) === JSON.stringify(reste)) continue
      cache[m.prefixe + id] = reste
      change = true
    }
    return change
  })
}

function memoriserListe(cle: string, liste: Connu[]): Promise<void> {
  return sauver(async () => {
    const listes = await lireListes()
    if (JSON.stringify(listes[cle]) === JSON.stringify(liste)) return false
    listes[cle] = liste
    return true
  })
}

/** Capacités d'un modèle d'après le cache, moteur arrêté (undefined s'il n'a jamais tourné). */
export async function enCache(m: Moteur, id: string): Promise<ModeleMoteur | undefined> {
  const c = (await lireCache())[m.prefixe + id]
  return c ? { id, ...c } : undefined
}

/** Tous les modèles du moteur : ceux qu'il sert s'il tourne, puis ceux qu'il sait servir (même arrêté). */
export async function modeles(m: Moteur): Promise<{ tous: ModeleMoteur[]; actifs: ModeleMoteur[] }> {
  const [actifs, connus] = await Promise.all([modelesActifs(m).then((x) => x ?? []), m.connus()])
  const tous = [...actifs]
  for (const k of connus) {
    if (tous.some((x) => x.id === k.id)) continue
    const [file, vu] = await Promise.all([tailleDe(k), enCache(m, k.id)])
    // Déjà vu tourner : ses capacités ; sinon supposées (les modèles visés sont des Qwen3.8 : outils et réflexion)
    tous.push(vu && !file.size ? vu : { ...(vu ?? { id: k.id, ctx: 32768, vision: false, tools: true, thinking: true, template: '' }), ...file })
  }
  return { tous, actifs }
}

// ---------- mémoire occupée

const run = (cmd: string, args: string[]) =>
  new Promise<string>((resolve) => execFile(cmd, args, { timeout: 2000 }, (err, out) => resolve(err ? '' : String(out))))

const ecouteurs = async (m: Moteur): Promise<number[]> =>
  estWin || !local(m.url)
    ? []
    : (await run('lsof', ['-t', `-iTCP:${portDe(m.url)}`, '-sTCP:LISTEN']))
        .split(/\s+/)
        .filter(Boolean)
        .map(Number)
        .filter((pid) => pid > 1 && pid !== process.pid)

const memoires = new Map<string, { at: number; octets: Promise<number> }>()

/** Mémoire réellement occupée par le moteur (le processus qui écoute et ses enfants), en octets. 0 si on ne sait pas la lire. */
export function memoire(m: Moteur): Promise<number> {
  const deja = memoires.get(m.cle)
  if (deja && Date.now() - deja.at < 2000) return deja.octets
  const octets = (async () => {
    // Notre moteur annonce son empreinte réelle (/props : lumen_empreinte_octets, comme le « Mémoire » du Moniteur
    // d'activité) : la RSS de ps sous-compte la mémoire de la puce graphique de MLX (mesuré : 16,9 Go de RSS pour
    // 20 Go d'empreinte avec CYBER-FROST).
    if (m.cle === 'lumen') {
      const props = await getJson<Obj>(`${m.url}/props`, 1500).catch((): Obj => ({}))
      const empreinte = Number(props.lumen_empreinte_octets)
      if (empreinte > 0) return empreinte
    }
    const pids = await ecouteurs(m)
    if (!pids.length) return 0
    const rows = (await run('ps', ['-axo', 'pid=,ppid=,rss=']))
      .trim()
      .split('\n')
      .map((l) => l.trim().split(/\s+/).map(Number))
    const tree = new Set(pids)
    for (let grew = true; grew; ) {
      grew = false
      for (const [pid, ppid] of rows) if (tree.has(ppid) && !tree.has(pid)) (tree.add(pid), (grew = true))
    }
    return rows.reduce((n, [pid, , rss]) => (tree.has(pid) ? n + rss * 1024 : n), 0)
  })()
  memoires.set(m.cle, { at: Date.now(), octets })
  return octets
}

// ---------- démarrage et arrêt

const tuerGroupe = (pid: number, signal: NodeJS.Signals) => {
  try {
    process.kill(estWin ? pid : -pid, signal)
  } catch {
    try {
      process.kill(pid, signal)
    } catch {
      /* déjà terminé */
    }
  }
}

async function tuerEcouteurs(m: Moteur, signal: NodeJS.Signals) {
  for (const pid of await ecouteurs(m)) {
    try {
      process.kill(pid, signal)
    } catch {
      /* déjà terminé */
    }
  }
}

/** Plus personne n'écoute sur son adresse. */
async function attendreArret(m: Moteur, ms: number): Promise<boolean> {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(300)) if ((await sonder(m, 1000)).etat === 'arrete') return true
  return false
}

const vivant = (pid: number) => {
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'EPERM'
  }
}

/** Le processus lancé par Lumen est terminé (plus sûr que l'adresse : un autre moteur peut déjà y écouter). */
async function attendreFin(pid: number, ms: number): Promise<boolean> {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(200)) if (!vivant(pid)) return true
  return !vivant(pid)
}

const finJournal = async (journal: string) =>
  (await fs.readFile(journal, 'utf8').catch(() => ''))
    .split('\n')
    .filter((l) => l.trim())
    .slice(-6)
    .join('\n')
    .slice(-800)

async function demarrer(m: Moteur, k: Connu): Promise<void> {
  const memoire = await lireMemoire()
  const c = m.demarrage(k, memoire)
  if (!c) throw new ErreurMoteur(503, m.absent(k))
  const e = etatDe(m)
  await fs.mkdir(JOURNAUX, { recursive: true })
  const journal = path.join(JOURNAUX, `${m.cle}.log`)
  const taille = await fs.stat(journal).then((s) => s.size, () => 0)
  const fd = openSync(journal, taille > 5 * 2 ** 20 ? 'w' : 'a')
  writeSync(fd, `\n=== ${now()} : Lumen démarre ${m.nom} (${k.id}) : ${[c.cmd, ...c.args].join(' ')}\n`)
  let sortie: string | null = null
  // Détaché (son propre groupe de processus) : il ne reçoit pas le Ctrl-C du terminal de Lumen, qui l'arrête lui-même
  const enfant = spawn(c.cmd, c.args, { cwd: c.cwd, env: { ...process.env, ...c.env }, detached: true, stdio: ['ignore', fd, fd], windowsHide: true })
  closeSync(fd)
  enfant.unref()
  const pid = enfant.pid ?? null
  Object.assign(e, { pid, lance: true, preset: k.preset, modele: k.id, memoire })
  enfant.on('error', (err) => (sortie = err.message))
  enfant.on('exit', (code, signal) => {
    if (e.pid === pid) e.pid = null
    // Code 0 : un lanceur qui rend la main une fois le serveur parti (strata launch --no-tui) ; on attend qu'il réponde
    if (code !== 0) sortie = signal ? `arrêté par ${signal}` : `code ${code}`
  })
  const limite = Date.now() + DEMARRAGE_MS
  for (;;) {
    const s = await sonder(m, 2000)
    if (s.etat === 'pret') {
      if (!s.ids.includes(k.id)) {
        await arreter(m).catch(() => {}) // il ne sert pas le modèle demandé : inutile de lui laisser la mémoire
        throw new ErreurMoteur(502, `${m.nom} a démarré avec « ${s.ids.join(', ')} » au lieu de « ${k.id} ».`)
      }
      await modelesActifs(m) // capacités et gabarit gardés pour quand il sera arrêté
      return
    }
    if (sortie) {
      Object.assign(e, { pid: null, lance: false, modele: undefined, memoire: undefined })
      throw new ErreurMoteur(502, `${m.nom} n'a pas pu démarrer (${sortie}). Journal : ${journal}\n${await finJournal(journal)}`)
    }
    if (Date.now() > limite) {
      await arreter(m).catch(() => {})
      throw new ErreurMoteur(504, `${m.nom} n'a pas répondu en ${Math.round(DEMARRAGE_MS / 1000)} s. Journal : ${journal}`)
    }
    await sleep(500)
  }
}

/** Arrête le moteur, qu'il ait été lancé par Lumen ou non : sa commande d'arrêt, sinon son processus. */
async function arreter(m: Moteur): Promise<void> {
  const e = etatDe(m)
  annuler(e)
  const pid = e.pid
  const c = m.arret(e.preset)
  if (c) await exec(c.cmd, c.args, { timeout: 60_000 })
  if (pid) {
    // Ce que Lumen a lancé et qui tourne encore (le moteur, ou un lanceur qui attend son serveur) : tout son groupe
    tuerGroupe(pid, 'SIGTERM')
    if (!(await attendreFin(pid, 20_000))) {
      tuerGroupe(pid, 'SIGKILL')
      await attendreFin(pid, 5_000)
    }
  } else if (!c) await tuerEcouteurs(m, 'SIGTERM') // lancé hors de Lumen : le processus qui écoute sur son port
  // Sans processus à nous (ou avec une commande d'arrêt, comme Strata) : on attend que l'adresse se libère, sinon on force
  if ((!pid || c) && !(await attendreArret(m, 20_000))) {
    await tuerEcouteurs(m, 'SIGTERM')
    if (!(await attendreArret(m, 10_000))) {
      await tuerEcouteurs(m, 'SIGKILL')
      await attendreArret(m, 5_000)
    }
  }
  Object.assign(e, { pid: null, lance: false, preset: undefined, modele: undefined, memoire: undefined, echeance: null })
}

/** Démarre `m` avec `k` : un seul gros moteur à la fois (32 Go ne suffisent pas pour deux), l'autre est donc arrêté. */
async function demarrerSeul(m: Moteur, k: Connu): Promise<void> {
  for (const autre of MOTEURS) if (autre !== m && (await sonder(autre)).etat !== 'arrete') await arreter(autre)
  await demarrer(m, k)
}

/**
 * Fait servir le modèle `id` par le moteur : le démarre s'il est arrêté (après avoir arrêté l'autre moteur),
 * le relance avec ce modèle s'il en sert un autre, et attend qu'il réponde.
 */
export async function assurer(m: Moteur, id: string): Promise<void> {
  // Déjà prêt, ou trop occupé pour répondre vite (il génère) : la requête attendra son tour chez lui
  if (sert(m, await sonder(m), id)) return
  return exclusif(async () => {
    let s = await sonder(m)
    if (s.etat === 'chargement') {
      // Il démarre (lancé ailleurs) : on attend qu'il soit prêt
      for (const fin = Date.now() + DEMARRAGE_MS; s.etat === 'chargement' && Date.now() < fin; ) {
        await sleep(500)
        s = await sonder(m)
      }
      if (s.etat === 'chargement') throw new ErreurMoteur(504, `${m.nom} charge encore son modèle : réessayez dans un instant.`)
    }
    if (sert(m, s, id)) return
    const k = (await m.connus()).find((x) => x.id === id)
    if (!k) throw new ErreurMoteur(404, `Modèle « ${id} » introuvable dans ${m.nom}`)
    // Il sert un autre modèle (prêt, ou occupé à générer avec lui) : on le relance avec celui demandé
    if (s.etat !== 'arrete') await arreter(m)
    await demarrerSeul(m, k)
  })
}

// ---------- réglage de mémoire de notre moteur

/** Le réglage enregistré (« rapide » par défaut). */
export const reglageMemoire = () => lireMemoire()

/** Mode annoncé par le moteur qui tourne (/props, « lumen_memoire »), s'il le dit. */
async function modeAnnonce(m: Moteur): Promise<ModeMemoire | undefined> {
  const v = (await getJson<Obj>(`${m.url}/props`, 2000).catch((): Obj => ({}))).lumen_memoire
  return estModeMemoire(v) ? v : undefined
}

export type ChangementMemoire = { memoire: ModeMemoire; redemarrage: boolean; note?: string }

/**
 * Enregistre le réglage de mémoire. Moteur arrêté : il servira au prochain démarrage. Lancé par Lumen avec l'autre
 * mode : redémarré avec le même modèle, la promesse se résout une fois prêt (ErreurMoteur si le redémarrage échoue ;
 * le réglage reste enregistré). Lancé hors de Lumen : laissé tel quel, avec une note.
 */
export async function changerMemoire(m: Moteur, mode: ModeMemoire): Promise<ChangementMemoire> {
  await sauver(async () => {
    G.memoire = mode
    return true
  })
  return exclusif(async () => {
    const e = etatDe(m)
    const s = await sonder(m)
    if (s.etat === 'arrete') return { memoire: mode, redemarrage: false }
    const annonce = await modeAnnonce(m)
    if (!e.lance) {
      const note =
        annonce === mode
          ? `${m.nom} tourne déjà en mode « ${mode} » (lancé hors de Lumen).`
          : `${m.nom} tourne, lancé hors de Lumen (mode ${annonce ? `« ${annonce} »` : 'inconnu'}) : Lumen ne l'arrête pas. Le mode « ${mode} » servira quand Lumen le démarrera.`
      return { memoire: mode, redemarrage: false, note }
    }
    // Démarré avant que Lumen retienne le mode : celui qu'il annonce, sinon celui du moteur par défaut
    if ((e.memoire ?? annonce ?? 'rapide') === mode) return { memoire: mode, redemarrage: false }
    const id = e.modele ?? (s.etat === 'pret' ? s.ids[0] : undefined)
    const k = id ? (await m.connus()).find((x) => x.id === id) : undefined
    if (!k) {
      return { memoire: mode, redemarrage: false, note: `${m.nom} sert un modèle que Lumen ne trouve plus : il n'est pas redémarré. Le mode « ${mode} » servira à son prochain démarrage.` }
    }
    await arreter(m)
    await demarrerSeul(m, k)
    planifier(m) // arrêt pour inactivité, comme après sa dernière requête
    return { memoire: mode, redemarrage: true }
  })
}

/** « Décharger » (keep_alive 0) : arrête le moteur s'il tourne, même si Lumen ne l'a pas lancé. */
export function decharger(m: Moteur): Promise<void> {
  return exclusif(async () => {
    if (etatDe(m).pid || (await sonder(m)).etat !== 'arrete') await arreter(m)
    else Object.assign(etatDe(m), { lance: false, echeance: null })
  })
}

// ---------- inactivité

/** keep_alive à la façon d'Ollama : nombre de secondes, durée (« 30m », « 1h30m », « 10s »), négatif = jamais. */
export function dureeGarde(v: unknown): number {
  if (v === undefined || v === null || v === '') return GARDE_MS
  const s = String(v).trim()
  if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s) < 0 ? -1 : Number(s) * 1000
  if (s.startsWith('-')) return -1
  const unites: Record<string, number> = { ms: 1, s: 1000, m: 60_000, h: 3_600_000 }
  let ms = 0
  let lu = false
  for (const [, n, u] of s.matchAll(/(\d+(?:\.\d+)?)(ms|h|m|s)/g)) {
    ms += Number(n) * unites[u]
    lu = true
  }
  return lu ? ms : GARDE_MS
}

function annuler(e: Etat) {
  if (e.minuteur) clearTimeout(e.minuteur)
  e.minuteur = null
  e.echeance = null
}

/** Programme l'arrêt d'un moteur lancé par Lumen, `garde` après la fin de sa dernière requête. */
function planifier(m: Moteur) {
  const e = etatDe(m)
  annuler(e)
  if (!e.lance || e.enCours > 0 || e.garde < 0) return
  const echeance = Date.now() + e.garde
  e.echeance = echeance
  e.minuteur = setTimeout(() => {
    void exclusif(async () => {
      if (e.lance && e.enCours === 0 && e.echeance === echeance) await arreter(m)
    }).catch(() => {})
  }, e.garde)
  e.minuteur.unref?.()
}

/** Une requête commence : pas d'arrêt pour inactivité tant qu'elle n'est pas finie. */
export function debut(m: Moteur) {
  const e = etatDe(m)
  e.enCours++
  annuler(e)
}

/** Une requête est finie : arrêt programmé selon son keep_alive (seulement si Lumen a lancé le moteur). */
export function fin(m: Moteur, keepAlive: unknown) {
  const e = etatDe(m)
  e.enCours = Math.max(0, e.enCours - 1)
  e.garde = dureeGarde(keepAlive)
  planifier(m)
}

/** Échéance affichée dans /api/ps : l'arrêt programmé, sinon jamais. */
export function echeance(m: Moteur): string {
  const e = etatDe(m)
  if (e.lance && e.garde >= 0) {
    if (e.echeance) return new Date(e.echeance).toISOString()
    if (e.enCours > 0) return new Date(Date.now() + e.garde).toISOString()
  }
  return '2999-01-01T00:00:00Z'
}

// ---------- arrêt de Lumen

/** Arrête, sans attendre, les moteurs que Lumen a lancés : sinon ils garderaient leur mémoire après lui. */
function arretFinal() {
  for (const m of MOTEURS) {
    const e = G.etats.get(m.cle)
    if (!e?.lance) continue
    e.lance = false
    const c = m.arret(e.preset)
    try {
      if (c) spawnSync(c.cmd, c.args, { timeout: 15_000, stdio: 'ignore' })
      else if (e.pid) tuerGroupe(e.pid, 'SIGTERM')
    } catch {
      /* au mieux */
    }
  }
}

/** À appeler une fois le serveur prêt : Ctrl-C, fermeture du terminal ou arrêt de Vite arrêtent aussi nos moteurs. */
export function surveillerSortie() {
  if (G.sortie) return
  G.sortie = true
  process.on('exit', arretFinal)
  for (const [signal, code] of [['SIGINT', 130], ['SIGHUP', 129]] as const)
    process.once(signal, () => {
      arretFinal()
      process.exit(code)
    })
}
