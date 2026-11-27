// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Téléchargements Hugging Face pour le moteur de Lumen (moteur/docs/multiplateforme.md, § 6 n° 10, lot B2), servis
 * par agent/strata.ts sous POST /lumen/api/pull.
 *
 * Lumen lance « python -m lumen_moteur.telechargement SOURCE » (moteur/lumen_moteur/telechargement.py : reprise par
 * Range après une coupure, SHA-256 vérifié, place sur le disque, dépôts protégés refusés avec un message clair, fiche
 * lumen.json écrite à la fin : le modèle est prêt sans rien faire) et relaie sa progression TELLE QUELLE, une ligne JSON
 * par événement, avec les champs du flux /api/pull d'Ollama (status, digest, total, completed, error) : src/lib/pull.ts
 * la lit comme celle d'Ollama, avec la même barre de progression.
 *
 *   POST /lumen/api/pull {"model": "lumen/<nom>", "source": "https://huggingface.co/<dépôt>/resolve/<révision>/<fichier>",
 *                         "sha256": {"<nom du fichier>": "<hex>"}, "vision": false, "stream": true}
 *     source   : ce que le module accepte (hf.co/owner/repo:Q4_K_M, adresse …/resolve/…) ; absente : le nom du modèle
 *                sans « lumen/ » (« lumen/hf.co/owner/repo:Q4_K_M ») ;
 *     sha256   : empreintes attendues (catalogue de src/lib/hardware.ts), comparées à la fin à celles de la fiche ;
 *     vision   : false pour ne pas prendre le fichier de vision (mmproj) du dépôt ;
 *     identifiant : nom sous lequel Lumen connaîtra le modèle (le moteur l'annonce « lumen-<identifiant> »). Sans lui,
 *                c'est la source demandée : avec une adresse …/resolve/<révision>/…, le nom serait illisible. Écrit dans
 *                la fiche lumen.json une fois le modèle prêt (la préparation le garde ensuite) ;
 *     stream   : false pour une seule réponse à la fin, {"status": "success", …} ou {"error"} (code 500).
 *   Le même téléchargement demandé deux fois : la deuxième requête suit le premier. Quand plus personne ne le suit
 *   (client parti, « Annuler »), il reçoit SIGTERM : il s'arrête proprement et garde son .part ; une nouvelle demande
 *   reprend là où il s'était arrêté. Lumen arrêté : ses téléchargements aussi.
 */
import { spawn, type ChildProcess } from 'node:child_process'
import { promises as fs } from 'node:fs'
import type { ServerResponse } from 'node:http'
import { createInterface } from 'node:readline'
import { commandeModule, envLancement, estWin, tuerGroupe } from './bibliotheque'

type Obj = Record<string, unknown>

export type DemandeTelechargement = {
  model?: string
  source?: string
  fichier?: string
  sha256?: Record<string, string>
  vision?: boolean
  identifiant?: string
  stream?: boolean
}

/** Reçoit chaque ligne relayée, telle quelle. */
type Suivi = (ligne: string) => void

/** Comme nom_lumen du moteur (catalogue.py) : « lumen- » + identifiant en minuscules, hors [a-z0-9._-] → « - ». */
const nomLumen = (identifiant: string) => `lumen-${identifiant.toLowerCase().replace(/[^a-z0-9._-]/g, '-')}`

/**
 * L'identifiant demandé, écrit dans la fiche (et le nom qui en découle) : la préparation garde l'identifiant d'une
 * fiche précédente, le listeur en tire le nom du modèle. Rend l'événement « fini » mis à jour.
 */
async function nommer(fini: Obj, identifiant: string | undefined): Promise<Obj> {
  const ou = String(fini.fiche ?? '')
  if (!identifiant || !ou) return fini
  const fiche = JSON.parse(await fs.readFile(ou, 'utf8')) as Obj
  if (fiche.identifiant === identifiant) return fini
  Object.assign(fiche, { identifiant, nom: nomLumen(identifiant) })
  const tmp = `${ou}.${process.pid}.tmp`
  await fs.writeFile(tmp, `${JSON.stringify(fiche, null, 2)}\n`)
  await fs.rename(tmp, ou)
  return { ...fini, identifiant }
}

type Telechargement = {
  source: string
  model: string
  proc: ChildProcess
  suivis: Set<Suivi>
  /** Dernier événement qui porte une progression : pour qui arrive en cours de route, et pour la liste. */
  dernier: Obj | null
  /** Ligne finale (succès ou erreur), une fois connue. */
  fin: Promise<{ ok: boolean; ligne: string; evenement: Obj }>
  debut: number
  annule: boolean
}

type Global = { enCours: Map<string, Telechargement>; sortie: boolean }
const G = ((globalThis as Obj).__lumenTelechargements ??= { enCours: new Map(), sortie: false }) as Global

const ligneDe = (o: Obj) => `${JSON.stringify(o)}\n`
const erreur = (message: string): Obj => ({ evenement: 'erreur', status: 'error', error: message, message })

/** Empreintes attendues comparées à celles de la fiche écrite à la fin (calculées pendant le téléchargement). */
async function verifierEmpreintes(fini: Obj, attendues: Record<string, string> | undefined): Promise<string | null> {
  const liste = Object.entries(attendues ?? {}).filter(([, v]) => typeof v === 'string' && v)
  if (!liste.length) return null
  let lues: Obj = {}
  try {
    lues = ((JSON.parse(await fs.readFile(String(fini.fiche ?? ''), 'utf8')) as Obj).sha256 ?? {}) as Obj
  } catch {
    return "la fiche du modèle est illisible : impossible de comparer les empreintes SHA-256 au catalogue de Lumen"
  }
  for (const [nom, hex] of liste) {
    const lu = String(lues[nom] ?? '').toLowerCase()
    if (lu !== hex.toLowerCase()) {
      return `${nom} n'a pas l'empreinte SHA-256 attendue par le catalogue de Lumen (${lu ? `${lu.slice(0, 12)}…` : 'inconnue'} au lieu de ${hex.slice(0, 12)}…) : le dépôt a peut-être changé. Le fichier est gardé dans ${String(fini.dossier ?? '')} ; supprimez-le depuis la page Modèles si vous n'en voulez pas.`
    }
  }
  return null
}

function lancer(d: DemandeTelechargement, source: string, apres: (fini: Obj) => Promise<void>): Telechargement | string {
  const args = [source, ...(d.fichier ? ['--fichier', d.fichier] : []), ...(d.vision === false ? ['--sans-vision'] : [])]
  const c = commandeModule('telechargement', args)
  if (!c) return "Le moteur de Lumen n'est pas installé (moteur/.venv introuvable, voir moteur/README.md) : impossible de télécharger ses modèles."
  // Son propre groupe de processus : SIGTERM l'atteint même lancé par un shell (LUMEN_TELECHARGEMENT_CMD)
  const proc = spawn(c.cmd, c.args, { cwd: c.cwd, env: envLancement(c.env), stdio: ['ignore', 'pipe', 'pipe'], detached: !estWin, windowsHide: true })
  let finale: { ok: boolean; ligne: string; evenement: Obj } | null = null
  let vuErreur = false
  let stderr = ''
  const t: Telechargement = { source, model: d.model ?? source, proc, suivis: new Set(), dernier: null, fin: Promise.resolve(null as never), debut: Date.now(), annule: false }
  const relayer = (ligne: string) => {
    for (const s of t.suivis) s(ligne)
  }
  const lues: Promise<void>[] = []
  proc.stderr?.on('data', (b: Buffer) => (stderr = (stderr + b.toString()).slice(-2000)))
  const lecteur = createInterface({ input: proc.stdout! })
  const toutLu = new Promise<void>((r) => lecteur.once('close', () => r()))
  lecteur.on('line', (ligne) => {
    let ev: Obj
    try {
      ev = JSON.parse(ligne) as Obj
    } catch {
      return // ligne de journal : rien à relayer
    }
    if (ev.error) {
      vuErreur = true
      finale = { ok: false, ligne: `${ligne}\n`, evenement: ev }
      return
    }
    if (ev.evenement === 'fini') {
      // Gardé le temps de comparer les empreintes au catalogue et de relire la liste des modèles
      lues.push(
        (async () => {
          const ecart = await verifierEmpreintes(ev, d.sha256)
          if (ecart) {
            finale = { ok: false, ligne: ligneDe(erreur(ecart)), evenement: erreur(ecart) }
            vuErreur = true
          } else {
            const fini = await nommer(ev, d.identifiant).catch(() => ev)
            finale = { ok: true, ligne: fini === ev ? `${ligne}\n` : ligneDe(fini), evenement: fini }
          }
          await apres(ev).catch(() => {})
        })(),
      )
      return
    }
    if (ev.total !== undefined || ev.status) t.dernier = ev
    relayer(`${ligne}\n`)
  })
  t.fin = new Promise((resolve) => {
    let fini = false
    const terminer = async (code: number | null, signal: NodeJS.Signals | null) => {
      if (fini) return
      fini = true
      await toutLu
      await Promise.all(lues)
      if (G.enCours.get(source) === t) G.enCours.delete(source)
      if (!finale) {
        const message = t.annule
          ? 'Téléchargement annulé ; il reprendra là où il s’est arrêté.'
          : `Le téléchargement s'est arrêté (${signal ? `signal ${signal}` : `code ${code}`})${vuErreur ? '' : stderr.trim() ? ` : ${stderr.trim().split('\n').slice(-3).join(' ')}` : ''}.`
        finale = { ok: false, ligne: ligneDe(erreur(message)), evenement: erreur(message) }
      }
      relayer(finale.ligne)
      resolve(finale)
    }
    proc.on('error', (e) => {
      finale ??= { ok: false, ligne: ligneDe(erreur(`Téléchargement impossible à lancer : ${e.message}`)), evenement: erreur(e.message) }
      void terminer(null, null)
    })
    proc.on('close', (code, signal) => void terminer(code, signal))
  })
  G.enCours.set(source, t)
  return t
}

/** Arrête les téléchargements en cours quand Lumen s'arrête (ils reprendront à la prochaine demande). */
function surveillerSortie() {
  if (G.sortie) return
  G.sortie = true
  process.on('exit', () => {
    for (const t of G.enCours.values()) if (t.proc.pid) tuerGroupe(t.proc.pid, 'SIGTERM')
  })
}

/** Téléchargements en cours (page Modèles) : nom, source, dernier état connu. */
export const telechargementsEnCours = () =>
  [...G.enCours.values()].map((t) => ({
    model: t.model,
    source: t.source,
    status: String(t.dernier?.status ?? 'pulling manifest'),
    ...(typeof t.dernier?.total === 'number' ? { total: t.dernier.total } : {}),
    ...(typeof t.dernier?.completed === 'number' ? { completed: t.dernier.completed } : {}),
    depuis: new Date(t.debut).toISOString(),
  }))

/** Un téléchargement de ce modèle est en cours (sa suppression attendra). */
export const telechargementDe = (model: string) => [...G.enCours.values()].some((t) => t.model === model)

/**
 * POST /lumen/api/pull : lance (ou rejoint) le téléchargement et relaie sa progression à `res`. `apres` est appelé une
 * fois le modèle prêt, avant la dernière ligne (« success ») : la liste des modèles y est relue.
 */
export async function tirer(d: DemandeTelechargement, res: ServerResponse, apres: (fini: Obj) => Promise<void>): Promise<void> {
  surveillerSortie()
  const source = String(d.source ?? (d.model ?? '').replace(/^lumen\//, '')).trim()
  const envoyer = (statut: number, o: Obj) => {
    res.statusCode = statut
    res.setHeader('Content-Type', 'application/json; charset=utf-8')
    res.end(JSON.stringify(o))
  }
  if (!source || source.length > 2000 || /[\r\n\0]/.test(source)) {
    return envoyer(400, { error: 'Quel modèle télécharger ? Donnez sa source Hugging Face (par exemple hf.co/<auteur>/<modèle>-GGUF:Q4_K_M).' })
  }
  if (d.identifiant !== undefined && (typeof d.identifiant !== 'string' || !d.identifiant.trim() || d.identifiant.length > 200 || /[\0-\x1f]/.test(d.identifiant))) {
    return envoyer(400, { error: 'Identifiant du modèle invalide : un nom court, sans retour à la ligne.' })
  }
  let t = G.enCours.get(source)
  if (!t) {
    const lance = lancer(d, source, apres)
    if (typeof lance === 'string') return envoyer(503, { error: lance })
    t = lance
  }
  const tel = t
  if (d.stream === false) {
    const suivi: Suivi = () => {}
    tel.suivis.add(suivi)
    res.on('close', () => quitter(tel, suivi, res))
    const f = await tel.fin
    if (res.destroyed) return
    return f.ok ? envoyer(200, { ...f.evenement, status: 'success' }) : envoyer(500, { error: String(f.evenement.error ?? 'échec du téléchargement') })
  }
  res.statusCode = 200
  res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8')
  res.setHeader('Cache-Control', 'no-cache')
  const suivi: Suivi = (ligne) => {
    if (!res.destroyed) res.write(ligne)
  }
  if (tel.dernier) suivi(ligneDe(tel.dernier)) // arrivé en cours de route : où il en est
  tel.suivis.add(suivi)
  res.on('close', () => quitter(tel, suivi, res))
  await tel.fin
  if (!res.destroyed) res.end()
}

/** Ce client ne suit plus : si personne d'autre ne suit, le téléchargement s'arrête (SIGTERM, il garde son .part). */
function quitter(t: Telechargement, suivi: Suivi, res: ServerResponse) {
  t.suivis.delete(suivi)
  if (res.writableEnded || t.suivis.size || t.proc.exitCode !== null || t.proc.signalCode) return
  t.annule = true
  if (t.proc.pid) tuerGroupe(t.proc.pid, 'SIGTERM')
}
