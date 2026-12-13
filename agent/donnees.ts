// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Données de l'utilisateur gardées par le serveur de Lumen : conversations, projets, souvenirs (sa mémoire) et réglages.
 *
 * Le navigateur garde aussi tout (IndexedDB), mais ce stockage dépend de l'adresse de la page : Lumen en développement
 * (127.0.0.1:5173) et Lumen installé (127.0.0.1:4173) ne voient pas les mêmes données, et un navigateur nettoyé les
 * perd. Ici, tout est écrit sur le disque, dans ~/.lumen/donnees (LUMEN_DONNEES_DIR), et relu au démarrage de la page :
 * conversations et projets survivent à un redémarrage du serveur, à un changement de port ou de navigateur.
 *
 *   conversations/<id>.json   une conversation (messages, pièces jointes, résumé…)
 *   projets/<id>.json         un projet (nom, description, consignes, fichiers de connaissances)
 *   souvenirs/<id>.json       un souvenir de la mémoire de l'utilisateur (texte, catégorie, date, source)
 *   index.json                ordre de la barre latérale, réglages, conversations, projets et souvenirs supprimés (date)
 *   corbeille/                ce qui a été supprimé, gardé 30 jours (récupérable à la main)
 *
 * Écritures atomiques (fichier temporaire puis renommage) et en file : un arrêt brutal ne laisse pas de fichier coupé.
 * Dossier en 700 et fichiers en 600 : les conversations ne regardent que leur propriétaire.
 * Rien n'est jamais effacé sans être demandé par son identifiant (removeConversations / removeProjects / removeSouvenirs).
 */
import type { IncomingMessage, ServerResponse } from 'node:http'
import { promises as fs } from 'node:fs'
import { randomBytes } from 'node:crypto'
import os from 'node:os'
import path from 'node:path'

const developper = (p: string) => (p === '~' || p.startsWith('~/') ? path.join(os.homedir(), p.slice(1)) : p)
export const DONNEES = path.resolve(developper(process.env.LUMEN_DONNEES_DIR || path.join(os.homedir(), '.lumen', 'donnees')))
const CONVERSATIONS = path.join(DONNEES, 'conversations')
const PROJETS = path.join(DONNEES, 'projets')
const SOUVENIRS = path.join(DONNEES, 'souvenirs')
const CORBEILLE = path.join(DONNEES, 'corbeille')
const INDEX = path.join(DONNEES, 'index.json')
const GARDE_CORBEILLE_MS = 30 * 24 * 3600 * 1000
const MAX_SUPPRESSIONS = 5000
/** Une conversation peut porter beaucoup d'images : bien plus que la limite des autres routes du pont. */
const MAX_CORPS = 512 * 1024 * 1024

type Obj = Record<string, unknown>
type Index = {
  version: 1
  savedAt: number
  order: string[]
  /** Identifiant → date de suppression : une autre page (autre port) qui l'aurait encore ne le fait pas revenir. */
  deleted: Record<string, number>
  deletedProjects: Record<string, number>
  deletedSouvenirs: Record<string, number>
  reglages: Obj | null
}
type Send = (res: ServerResponse, status: number, data: unknown) => void

const ID = /^[A-Za-z0-9_-]{1,80}$/
const estId = (v: unknown): v is string => typeof v === 'string' && ID.test(v)
const fichier = (dossier: string, id: string) => path.join(dossier, `${id}.json`)
const vide = (): Index => ({ version: 1, savedAt: 0, order: [], deleted: {}, deletedProjects: {}, deletedSouvenirs: {}, reglages: null })

// Une seule opération à la fois sur le dossier
let file: Promise<unknown> = Promise.resolve()
function enFile<T>(fn: () => Promise<T>): Promise<T> {
  const p = file.then(fn, fn)
  file = p.catch(() => {})
  return p
}

/**
 * Renommage qui insiste sous Windows : remplacer ou déplacer un fichier y est refusé (EPERM, EACCES, EBUSY) tant qu'un
 * autre programme le lit (antivirus, indexation, sauvegarde). Il le lâche en général aussitôt : on réessaie ≈ 2 s.
 */
const ATTENTES_RENOMMAGE = [10, 25, 50, 100, 200, 400, 600, 600]
async function renommer(src: string, dest: string) {
  for (let i = 0; ; i++) {
    try {
      return await fs.rename(src, dest)
    } catch (e) {
      const refus = /^(EPERM|EACCES|EBUSY)$/.test((e as NodeJS.ErrnoException).code ?? '')
      if (process.platform !== 'win32' || !refus || i >= ATTENTES_RENOMMAGE.length) throw e
      await new Promise((r) => setTimeout(r, ATTENTES_RENOMMAGE[i]))
    }
  }
}

async function ecrireAtomique(p: string, data: string) {
  await fs.mkdir(path.dirname(p), { recursive: true, mode: 0o700 })
  const tmp = `${p}.${randomBytes(4).toString('hex')}.tmp`
  try {
    await fs.writeFile(tmp, data, { mode: 0o600 })
    await renommer(tmp, p)
  } catch (e) {
    await fs.rm(tmp, { force: true }).catch(() => {})
    throw e
  }
}

async function lireIndex(): Promise<Index> {
  try {
    const j = JSON.parse(await fs.readFile(INDEX, 'utf8')) as Partial<Index>
    const v = vide()
    return {
      ...v,
      savedAt: typeof j.savedAt === 'number' ? j.savedAt : 0,
      order: Array.isArray(j.order) ? j.order.filter(estId) : [],
      deleted: j.deleted && typeof j.deleted === 'object' ? j.deleted : {},
      deletedProjects: j.deletedProjects && typeof j.deletedProjects === 'object' ? j.deletedProjects : {},
      deletedSouvenirs: j.deletedSouvenirs && typeof j.deletedSouvenirs === 'object' ? j.deletedSouvenirs : {},
      reglages: j.reglages && typeof j.reglages === 'object' ? j.reglages : null,
    }
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== 'ENOENT') console.error('[Lumen] index des données illisible :', (e as Error).message)
    return vide()
  }
}

/** Tous les objets d'un dossier (un fichier par identifiant) ; un fichier illisible est signalé et sauté. */
async function lireDossier(dossier: string): Promise<Obj[]> {
  const noms = await fs.readdir(dossier).catch(() => [] as string[])
  const out: Obj[] = []
  for (const n of noms) {
    if (!n.endsWith('.json')) continue
    const id = n.slice(0, -5)
    if (!ID.test(id)) continue
    try {
      const o = JSON.parse(await fs.readFile(path.join(dossier, n), 'utf8')) as Obj
      if (o && typeof o === 'object' && o.id === id) out.push(o)
    } catch (e) {
      console.error(`[Lumen] ${path.join(dossier, n)} illisible :`, (e as Error).message)
    }
  }
  return out
}

/** Supprimé = déplacé dans la corbeille (récupérable 30 jours). */
async function jeter(dossier: string, id: string) {
  const src = fichier(dossier, id)
  const dest = path.join(CORBEILLE, `${path.basename(dossier)}-${id}-${Date.now()}.json`)
  await fs.mkdir(CORBEILLE, { recursive: true, mode: 0o700 })
  await renommer(src, dest).catch((e: NodeJS.ErrnoException) => {
    if (e.code !== 'ENOENT') throw e
  })
}

let corbeilleVidee = false
async function viderCorbeille() {
  if (corbeilleVidee) return
  corbeilleVidee = true
  const noms = await fs.readdir(CORBEILLE).catch(() => [] as string[])
  for (const n of noms) {
    const p = path.join(CORBEILLE, n)
    const st = await fs.stat(p).catch(() => null)
    if (st && Date.now() - st.mtimeMs > GARDE_CORBEILLE_MS) await fs.rm(p, { force: true }).catch(() => {})
  }
}

/** Les plus récentes seulement : la liste des suppressions ne grossit pas sans fin. */
function borner(m: Record<string, number>): Record<string, number> {
  const e = Object.entries(m).filter(([k, v]) => ID.test(k) && typeof v === 'number')
  if (e.length <= MAX_SUPPRESSIONS) return Object.fromEntries(e)
  return Object.fromEntries(e.sort((a, b) => b[1] - a[1]).slice(0, MAX_SUPPRESSIONS))
}

export type Envoi = {
  conversations?: Obj[]
  removeConversations?: string[]
  projects?: Obj[]
  removeProjects?: string[]
  souvenirs?: Obj[]
  removeSouvenirs?: string[]
  order?: string[]
  reglages?: Obj
}

export function lireDonnees() {
  return enFile(async () => {
    const [index, conversations, projects, souvenirs] = await Promise.all([lireIndex(), lireDossier(CONVERSATIONS), lireDossier(PROJETS), lireDossier(SOUVENIRS)])
    return { ...index, conversations, projects, souvenirs }
  })
}

export function ecrireDonnees(e: Envoi) {
  return enFile(async () => {
    const index = await lireIndex()
    const now = Date.now()
    for (const c of e.conversations ?? []) {
      if (!estId(c?.id)) continue
      await ecrireAtomique(fichier(CONVERSATIONS, c.id), JSON.stringify(c))
      delete index.deleted[c.id]
    }
    for (const id of e.removeConversations ?? []) {
      if (!estId(id)) continue
      await jeter(CONVERSATIONS, id)
      index.deleted[id] = now
    }
    for (const p of e.projects ?? []) {
      if (!estId(p?.id)) continue
      await ecrireAtomique(fichier(PROJETS, p.id), JSON.stringify(p))
      delete index.deletedProjects[p.id]
    }
    for (const id of e.removeProjects ?? []) {
      if (!estId(id)) continue
      await jeter(PROJETS, id)
      index.deletedProjects[id] = now
    }
    for (const x of e.souvenirs ?? []) {
      if (!estId(x?.id)) continue
      await ecrireAtomique(fichier(SOUVENIRS, x.id), JSON.stringify(x))
      delete index.deletedSouvenirs[x.id]
    }
    for (const id of e.removeSouvenirs ?? []) {
      if (!estId(id)) continue
      await jeter(SOUVENIRS, id)
      index.deletedSouvenirs[id] = now
    }
    if (Array.isArray(e.order)) index.order = e.order.filter(estId)
    if (e.reglages && typeof e.reglages === 'object') index.reglages = e.reglages
    index.deleted = borner(index.deleted)
    index.deletedProjects = borner(index.deletedProjects)
    index.deletedSouvenirs = borner(index.deletedSouvenirs)
    index.savedAt = now
    await ecrireAtomique(INDEX, JSON.stringify(index))
    void viderCorbeille()
    return now
  })
}

function lireCorps(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    let taille = 0
    const morceaux: Buffer[] = []
    req.on('data', (c: Buffer) => {
      taille += c.length
      if (taille > MAX_CORPS) {
        reject(new Error('Données trop volumineuses'))
        req.destroy()
      } else morceaux.push(c)
    })
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(morceaux).toString('utf8') || '{}'))
      } catch (e) {
        reject(e)
      }
    })
    req.on('error', reject)
  })
}

/** /agent/donnees — GET : tout relire ; POST : enregistrer ce qui a changé (jeton du pont vérifié avant). */
export async function routeDonnees(req: IncomingMessage, res: ServerResponse, send: Send) {
  if (req.method === 'GET') return send(res, 200, { ok: true, dossier: DONNEES, ...(await lireDonnees()) })
  if (req.method === 'POST') {
    const corps = (await lireCorps(req)) as Envoi
    const savedAt = await ecrireDonnees(corps)
    return send(res, 200, { ok: true, savedAt })
  }
  return send(res, 405, { ok: false, output: 'Méthode non prise en charge' })
}
