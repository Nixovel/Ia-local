// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mise en veille des machines de Lumen quand elles ne servent pas : la machine virtuelle Windows (agent/winvm.ts) et
 * les conteneurs des labos (agent/lab.ts). Sur un Mac de 32 Go, la VM Windows seule occupe ≈ 15 Go (dont une grosse
 * part en swap, sur le SSD d'où le moteur lit les experts de Flash-Next) : elle ne doit pas rester en mémoire des
 * heures pour rien.
 *  - Chaque machine s'inscrit ici (enregistrerMachine) avec trois fonctions : est-elle allumée, est-elle occupée
 *    (commande en cours, connexion ouverte…), et l'endormir. Ce qui la relance reste chez elle (ensureVm, ensureLab) :
 *    le premier outil qui s'en sert attend la reprise.
 *  - Toute utilisation la garde éveillée : outils de l'agent (pendant), écran regardé ou piloté, démarrage (activite).
 *  - Délai réglable (Réglages → Labos), 15 min par défaut, 0 = jamais. Vérifié une fois par minute, par le serveur de
 *    Lumen seulement (demarrerVeille, appelé par agent/bridge.ts) : les scripts d'essai appellent verifierVeille.
 * Seules les machines de Lumen sont concernées : rien ici ne connaît ni n'arrête les autres programmes du Mac.
 * Réglage : <LUMEN_ETAT_DIR ou ~/.lumen>/machines.json ({"veilleMinutes": 15}).
 */
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { exec } from './proc'

export type Emit = (o: Record<string, unknown>) => void
export type Machine = {
  /** windows-vm, lab-linux, lab-android */
  id: string
  nom: string
  /** Allumée (processus QEMU, conteneur en marche) ? */
  eveillee(): Promise<boolean>
  /**
   * Pourquoi ne pas l'endormir maintenant (installation, commande qui tourne, connexion ouverte…), null si rien.
   * manuel : demandé par l'utilisateur (bouton) plutôt qu'au bout du délai.
   */
  occupee(manuel: boolean): Promise<string | null>
  endormir(emit: Emit): Promise<void>
  /**
   * Fichier dont la date marque la dernière activité, partagé par tous les Lumen de l'ordinateur (un second serveur, en
   * aperçu par exemple, n'endort pas une machine dont le premier se sert). Écrit au plus toutes les 30 s.
   */
  marque?: string
}

export const VEILLE_DEFAUT_MIN = 15
const TOUR_MS = Number(process.env.LUMEN_VEILLE_TOUR_MS) || 60_000

type Note = { texte: string; a: number; ton: 'info' | 'veille' | 'erreur' }
type Etat = {
  machines: Map<string, Machine>
  derniere: Map<string, number>
  enCours: Map<string, number>
  endormissement: Map<string, Promise<void>>
  note: Map<string, Note>
  minuterie: ReturnType<typeof setInterval> | null
  tour: Promise<void> | null
  depart: number
  marquee?: Map<string, number>
}
// Partagé entre les rechargements des modules du serveur (agent/*.ts modifié) : une seule minuterie, activité gardée
const G = ((globalThis as Record<string, unknown>).__lumenMachines ??= {
  machines: new Map(),
  derniere: new Map(),
  enCours: new Map(),
  endormissement: new Map(),
  note: new Map(),
  minuterie: null,
  tour: null,
  depart: Date.now(),
}) as Etat

const fichierReglage = () => path.join(process.env.LUMEN_ETAT_DIR || path.join(os.homedir(), '.lumen'), 'machines.json')

/** Délai avant la mise en veille, en minutes (0 = jamais). */
export async function delaiVeille(): Promise<number> {
  try {
    const j = JSON.parse(await fs.readFile(fichierReglage(), 'utf8')) as { veilleMinutes?: unknown }
    const n = Number(j.veilleMinutes)
    return Number.isFinite(n) && n >= 0 ? Math.min(24 * 60, n) : VEILLE_DEFAUT_MIN
  } catch {
    return VEILLE_DEFAUT_MIN
  }
}

export async function reglerVeille(minutes: unknown): Promise<number> {
  const n = Number(minutes)
  if (!Number.isFinite(n) || n < 0 || n > 24 * 60) throw new Error('Délai de mise en veille invalide (0 à 1 440 minutes).')
  const f = fichierReglage()
  let j: Record<string, unknown> = {}
  try {
    j = JSON.parse(await fs.readFile(f, 'utf8')) as Record<string, unknown>
  } catch {
    /* premier réglage */
  }
  j.veilleMinutes = n
  await fs.mkdir(path.dirname(f), { recursive: true })
  await fs.writeFile(f, JSON.stringify(j, null, 2))
  return n
}

export function enregistrerMachine(m: Machine) {
  G.machines.set(m.id, m)
}

/** La machine sert (écran regardé, clic, démarrage) : son délai repart de zéro, ici et pour les autres Lumen. */
export function activite(id: string) {
  const t = Date.now()
  G.derniere.set(id, t)
  const f = G.machines.get(id)?.marque
  G.marquee ??= new Map()
  if (!f || t - (G.marquee.get(id) ?? 0) < 30_000) return
  G.marquee.set(id, t)
  void fs
    .mkdir(path.dirname(f), { recursive: true })
    .then(() => fs.writeFile(f, String(t)))
    .catch(() => {})
}

/** Dernière activité connue : la nôtre, ou celle notée par un autre Lumen dans la marque. */
async function derniereActivite(m: Machine): Promise<number> {
  const ici = G.derniere.get(m.id) ?? G.depart
  if (!m.marque) return ici
  const autre = await fs.stat(m.marque).then((s) => s.mtimeMs, () => 0)
  return Math.max(ici, autre)
}

/**
 * Un outil de l'agent se sert de la machine : jamais endormie pendant ce temps. Si elle est en train de s'endormir,
 * on attend la fin, puis `fn` la relance (ensureVm, ensureLab) : la reprise est transparente pour l'agent.
 */
export async function pendant<T>(id: string, fn: () => Promise<T>): Promise<T> {
  // Compté AVANT toute attente : un tour de veille qui démarre maintenant voit la machine occupée
  G.enCours.set(id, (G.enCours.get(id) ?? 0) + 1)
  activite(id)
  try {
    await G.endormissement.get(id)?.catch(() => {})
    return await fn()
  } finally {
    G.enCours.set(id, Math.max(0, (G.enCours.get(id) ?? 1) - 1))
    if (G.marquee) G.marquee.delete(id) // fin d'outil : toujours notée pour les autres Lumen
    activite(id)
  }
}

const noter = (id: string, texte: string, ton: Note['ton'] = 'info') => G.note.set(id, { texte, a: Date.now(), ton })
const heure = (t: number) => new Date(t).toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })

/** Endort la machine si rien ne s'y oppose ; renvoie la raison du refus, ou null si elle a été endormie. */
async function essayer(m: Machine, manuel: boolean, emit: Emit): Promise<string | null> {
  if (G.endormissement.has(m.id)) return 'déjà en train de se mettre en veille'
  if (G.enCours.get(m.id)) return "l'IA s'en sert en ce moment"
  if (!(await m.eveillee())) return 'elle est déjà arrêtée ou en veille'
  const raison = await m.occupee(manuel)
  if (raison) return raison
  // Revérifié juste avant (un outil a pu commencer pendant les vérifications), puis marqué sans attente entre les deux
  if (G.enCours.get(m.id) || G.endormissement.has(m.id)) return "l'IA s'en sert en ce moment"
  const p = m.endormir(emit)
  G.endormissement.set(m.id, p)
  try {
    await p
  } finally {
    G.endormissement.delete(m.id)
  }
  return null
}

/** Bouton « Mettre en veille » (Réglages → Labos, Ce qui occupe la mémoire) : tout de suite, mêmes garde-fous. */
export async function endormirMaintenant(id: string, emit: Emit = () => {}): Promise<void> {
  const m = G.machines.get(id)
  if (!m) throw new Error(`Machine inconnue : « ${id} ». Seules les machines de Lumen se mettent en veille.`)
  try {
    const refus = await essayer(m, true, emit)
    if (refus) throw new Error(`${m.nom} n'est pas mise en veille : ${refus}.`)
    noter(id, `En veille depuis ${heure(Date.now())} (demandé)`, 'veille')
  } catch (e) {
    if (!/n'est pas mise en veille/.test((e as Error).message)) noter(id, (e as Error).message.split('\n')[0], 'erreur')
    throw e
  }
}

/** Un tour : chaque machine allumée et inutilisée depuis le délai est endormie (sauf si elle est occupée). */
export function verifierVeille(maintenant = Date.now()): Promise<void> {
  if (G.tour) return G.tour
  G.tour = (async () => {
    const minutes = await delaiVeille()
    if (!minutes) return
    for (const m of G.machines.values()) {
      if (G.enCours.get(m.id) || maintenant - (G.derniere.get(m.id) ?? G.depart) < minutes * 60_000) continue
      if (maintenant - (await derniereActivite(m)) < minutes * 60_000) continue
      try {
        if (!(await m.eveillee())) {
          G.derniere.set(m.id, maintenant) // éteinte : revue au prochain délai seulement
          continue
        }
        const refus = await essayer(m, false, () => {})
        if (refus) noter(m.id, `Pas mise en veille à ${heure(maintenant)} : ${refus}`)
        else noter(m.id, `En veille depuis ${heure(Date.now())} (${minutes < 1 ? 'moins d’une minute' : `${minutes} min`} sans usage)`, 'veille')
      } catch (e) {
        noter(m.id, `Mise en veille impossible : ${(e as Error).message.split('\n')[0]}`, 'erreur')
      }
      G.derniere.set(m.id, Date.now()) // pas de nouvel essai avant un délai complet
    }
  })().finally(() => (G.tour = null))
  return G.tour
}

/** Démarre la vérification périodique (serveur de Lumen) ; une seule minuterie, même après un rechargement. */
export function demarrerVeille() {
  if (G.minuterie) clearInterval(G.minuterie)
  G.minuterie = setInterval(() => void verifierVeille().catch(() => {}), TOUR_MS)
  G.minuterie.unref?.()
}

export type EtatMachine = { nom: string; derniereActivite: number; enCours: boolean; note: Note | null }
/** Pour Réglages → Labos : le délai, et pour chaque machine sa dernière activité et la dernière chose à dire. */
export async function etatVeille(): Promise<{ minutes: number; machines: Record<string, EtatMachine> }> {
  const machines: Record<string, EtatMachine> = {}
  for (const m of G.machines.values())
    machines[m.id] = { nom: m.nom, derniereActivite: G.derniere.get(m.id) ?? G.depart, enCours: !!G.enCours.get(m.id), note: G.note.get(m.id) ?? null }
  return { minutes: await delaiVeille(), machines }
}

/** Une machine reprise (outil, bouton Démarrer) : la note « En veille depuis… » n'a plus lieu d'être. */
export function reveillee(id: string) {
  if (G.note.get(id)?.ton === 'veille') G.note.delete(id)
  activite(id)
}

/**
 * Connexions TCP ouvertes vers ces ports de l'ordinateur (SSH de l'utilisateur vers la VM, navigateur sur un serveur du
 * labo…) : la machine sert, même sans Lumen. Celles des processus lancés par Lumen lui-même ne comptent pas. Lu par
 * lsof (≈ 0,1 s), seulement quand le délai est écoulé. Renvoie les programmes, ou null s'il n'y en a pas.
 */
export async function connexionsVers(ports: number[]): Promise<string | null> {
  if (process.platform === 'win32' || !ports.length) return null
  const r = await exec('lsof', ['-nP', '-R', ...ports.map((p) => `-iTCP:${p}`), '-sTCP:ESTABLISHED', '-F', 'pRcn'], { timeout: 10_000 })
  if (r.code !== 0 && !r.out.trim()) return null // rien d'ouvert (lsof répond 1)
  const voulus = new Set(ports)
  const programmes = new Set<string>()
  let pere = 0
  let nom = ''
  for (const l of r.out.split('\n')) {
    const k = l[0]
    const v = l.slice(1)
    if (k === 'p') {
      pere = 0
      nom = ''
    } else if (k === 'R') pere = Number(v)
    else if (k === 'c') nom = v
    else if (k === 'n') {
      // « 127.0.0.1:52344->127.0.0.1:21022 » : le côté client vise un de nos ports
      const distant = Number(/->.*:(\d+)$/.exec(v)?.[1])
      if (voulus.has(distant) && pere !== process.pid) programmes.add(nom || '?')
    }
  }
  return programmes.size ? [...programmes].slice(0, 3).join(', ') : null
}

/** Essais : remet l'état à zéro (machines inscrites gardées). */
export function _reinitialiser(depart = Date.now()) {
  G.derniere.clear()
  G.enCours.clear()
  G.note.clear()
  G.marquee?.clear()
  G.depart = depart
}
