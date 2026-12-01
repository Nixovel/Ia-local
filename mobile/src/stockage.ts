// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Historique des discussions, gardé sur le téléphone seulement (IndexedDB de l'appli, base « lumen »). Rien n'est
 * gardé sur l'ordinateur : il ne voit passer que les messages, le temps de répondre.
 *
 * Deux magasins : « discussions » (tout, photos comprises) et « index » (titre, modèle, date et texte sans photos, pour
 * la liste et la recherche). L'ouverture de l'appli ne lit que l'index : elle ne charge plus aucune photo.
 */

import type { Etape, MessageApi } from './outils'

export type Message = {
  id: string
  role: 'user' | 'assistant'
  contenu: string
  reflexion?: string
  /** JPEG en base64 (sans le préfixe data:), réduits à 1024 px au plus. */
  images?: string[]
  /** Documents joints (PDF, texte, CSV) : leur texte, extrait par l'appli (pieces.ts). */
  documents?: { nom: string; texte: string; pages?: number }[]
  /** Les images vues par l'appli (pieces.ts) : description complète pour un modèle qui ne voit pas (texte lu, formes),
   *  et comptage des formes nettes pour un modèle qui voit ; une entrée par image, calculée une fois. */
  vues?: { description: string; comptage: string }[]
  erreur?: string
  jetons?: number
  duree?: number
  /** Pendant la réponse : jetons par seconde estimés (remplacés à la fin par jetons / duree). */
  vitesse?: number
  /** Pendant la réponse, avant le premier mot : ce que l'ordinateur fait (« charge le modèle… 12 s »). */
  attente?: string
  /** Outils utilisés pour cette réponse (recherche, itinéraire, rappel…), tels que l'utilisateur les voit. */
  etapes?: Etape[]
  /** Les mêmes, tels que le modèle les a vus (appels et résultats), renvoyés pour les réponses récentes. */
  outils?: MessageApi[]
  /** Texte du dernier tour (après les outils) : ce que le modèle relit de cette réponse. */
  finale?: string
  date: number
}

export type Discussion = { id: string; titre: string; modele: string; cree: number; maj: number; messages: Message[] }

/** Ce que la liste et la recherche lisent : jamais les photos. */
export type Resume = { id: string; titre: string; modele: string; maj: number; nombre: number; texte: string }

const BASE = 'lumen'
const TOUT = 'discussions'
const INDEX = 'index'
let base: Promise<IDBDatabase> | null = null

/** Minuscules sans accents : « Économe » et « econome » se trouvent l'un l'autre. */
export const replier = (t: string) => t.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase()

const resumer = (d: Discussion): Resume => ({
  id: d.id,
  titre: d.titre,
  modele: d.modele,
  maj: d.maj,
  nombre: d.messages.length,
  texte: replier(`${d.titre}\n${d.messages.map((m) => m.contenu).join('\n')}`).slice(0, 40_000),
})

function ouvrir(): Promise<IDBDatabase> {
  base ??= new Promise((resolve, reject) => {
    const r = indexedDB.open(BASE, 2)
    r.onupgradeneeded = (e) => {
      const db = r.result
      if (!db.objectStoreNames.contains(TOUT)) db.createObjectStore(TOUT, { keyPath: 'id' })
      if (db.objectStoreNames.contains(INDEX)) return
      const index = db.createObjectStore(INDEX, { keyPath: 'id' })
      // Version 1 (sans index) : on résume les discussions déjà là
      if (e.oldVersion >= 1) {
        const curseur = r.transaction!.objectStore(TOUT).openCursor()
        curseur.onsuccess = () => {
          const c = curseur.result
          if (!c) return
          index.put(resumer(c.value as Discussion))
          c.continue()
        }
      }
    }
    r.onsuccess = () => resolve(r.result)
    r.onerror = () => reject(r.error)
  })
  return base
}

async function transaction(magasins: string[], mode: IDBTransactionMode, f: (t: IDBTransaction) => void): Promise<void> {
  const db = await ouvrir()
  return new Promise((resolve, reject) => {
    const t = db.transaction(magasins, mode)
    f(t)
    t.oncomplete = () => resolve()
    t.onerror = () => reject(t.error)
    t.onabort = () => reject(t.error)
  })
}

async function lireUn<T>(magasin: string, f: (m: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await ouvrir()
  return new Promise((resolve, reject) => {
    const r = f(db.transaction(magasin, 'readonly').objectStore(magasin))
    r.onsuccess = () => resolve(r.result)
    r.onerror = () => reject(r.error)
  })
}

/** La liste des discussions, la plus récente d'abord (sans les messages ni les photos). */
export async function resumes(): Promise<Resume[]> {
  const tous = await lireUn<Resume[]>(INDEX, (m) => m.getAll())
  return tous.sort((a, b) => b.maj - a.maj)
}

export const lire = (id: string) => lireUn<Discussion | undefined>(TOUT, (m) => m.get(id))

export const enregistrer = (d: Discussion) =>
  transaction([TOUT, INDEX], 'readwrite', (t) => {
    t.objectStore(TOUT).put(d)
    t.objectStore(INDEX).put(resumer(d))
  })

export const supprimer = (id: string) =>
  transaction([TOUT, INDEX], 'readwrite', (t) => {
    t.objectStore(TOUT).delete(id)
    t.objectStore(INDEX).delete(id)
  })

export const toutSupprimer = () =>
  transaction([TOUT, INDEX], 'readwrite', (t) => {
    t.objectStore(TOUT).clear()
    t.objectStore(INDEX).clear()
  })

/** Discussions dont le titre ou le texte contient tous les mots cherchés (sans tenir compte des accents). */
export function chercher(liste: Resume[], recherche: string): Resume[] {
  const mots = replier(recherche).split(/\s+/).filter(Boolean)
  if (!mots.length) return liste
  return liste.filter((r) => mots.every((m) => r.texte.includes(m)))
}

export const nouvelId = () => `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`

/** Titre tiré du premier message : ses premiers mots. */
export function titreDe(texte: string): string {
  const t = texte.replace(/\s+/g, ' ').trim()
  if (!t) return 'Image'
  return t.length > 48 ? `${t.slice(0, 46).replace(/\s+\S*$/, '')}…` : t
}

/**
 * Photo prise ou choisie → JPEG réduit (1024 px au plus, qualité 0,85), en base64 sans préfixe. Assez pour que le
 * modèle lise la photo ; au-delà, le moteur de l'ordinateur met bien plus de temps et de mémoire à l'analyser.
 */
export async function preparerImage(fichier: File): Promise<string> {
  const bitmap = await createImageBitmap(fichier).catch(async () => {
    // Anciens moteurs : passage par <img>
    const u = URL.createObjectURL(fichier)
    try {
      const img = new Image()
      img.src = u
      await img.decode()
      return img
    } finally {
      URL.revokeObjectURL(u)
    }
  })
  const max = 1024
  const k = Math.min(1, max / Math.max(bitmap.width, bitmap.height))
  const w = Math.max(1, Math.round(bitmap.width * k))
  const h = Math.max(1, Math.round(bitmap.height * k))
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  c.getContext('2d')!.drawImage(bitmap, 0, 0, w, h)
  if ('close' in bitmap) bitmap.close()
  return c.toDataURL('image/jpeg', 0.85).replace(/^data:image\/jpeg;base64,/, '')
}
