// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Synchronisation entre deux Lumen jumelés (un Mac et le PC dont il se sert à distance, agent/pc-distant.ts) : le cœur,
 * commun aux deux ordinateurs. Ce dont on parle sur l'un se retrouve sur l'autre : conversations (avec leurs fichiers et
 * images joints), projets (consignes et documents), et toute autre « collection » enregistrée ici (la mémoire de
 * l'utilisateur, par exemple : enregistrerCollection). Aucun service tiers : tout passe par l'accès distant du PC
 * (agent/distant.ts : HTTPS au certificat épinglé, jeton de l'appareil jumelé, à la maison, par Internet ou par Tor).
 *
 * Collections : un dossier, un fichier <id>.json par élément (comme ~/.lumen/donnees/conversations, agent/donnees.ts).
 *
 * Journal (synchro/journal.json, dans le dossier des données) : pour chaque élément, l'empreinte de sa « forme
 * d'échange », sa date de modification et un numéro de changement croissant (« depuis n » : on ne demande que ce qui a
 * changé). Il est tenu à jour par une analyse du dossier (taille, date et inode de chaque fichier : un fichier inchangé
 * n'est pas relu) ; une suppression laisse une trace (h null) gardée 180 jours.
 *
 * Fichiers joints : dans la forme d'échange, toute chaîne de plus de 16 Ko (image en data URL, fichier texte joint) est
 * remplacée par « lumen-fichier:<sha256> ». Un fichier joint ne passe donc qu'une fois : l'autre ordinateur dit ceux
 * qui lui manquent. Les petits partent par lots, les gros (plus de 1 Mo) en flux avec reprise (fichiers/<sha>.partiel
 * garde ce qui est arrivé, la suite repart de là) ; l'empreinte est vérifiée à l'arrivée. Au-delà de la taille
 * maximale (réglable, 64 Mo par défaut), le fichier reste sur son ordinateur : l'autre garde la marque, et la recolle
 * telle quelle s'il renvoie l'élément (rien n'est perdu de ce côté).
 *
 * Fusion par élément : la version de l'autre ordinateur s'applique si celle d'ici n'a pas changé depuis le dernier
 * accord. Si les deux ont changé (conflit), la plus récente gagne et l'autre va dans la corbeille
 * (« <collection>-<id>-<date>-conflit.json », gardée 30 jours comme le reste de la corbeille). Une suppression reçue
 * passe aussi par la corbeille : jamais d'effacement définitif d'un côté qui en entraîne un de l'autre.
 *
 * Côté PC (serveur), routes de l'accès distant, appelées par agent/distant.ts une fois vérifiés le jeton, un appareil
 * de type ordinateur et sa permission « Synchroniser les conversations et fichiers » (coupée par défaut) :
 *   POST /v1/synchro/changements {epoque, depuis, attendre?}  → éléments changés depuis n (h, m, s) ; sans rien de
 *                                                    neuf, la réponse attend jusqu'à « attendre » s (25 au plus)
 *   POST /v1/synchro/elements {cles}                 → formes d'échange et fichiers joints qu'elles citent
 *   POST /v1/synchro/manquants {fichiers}            → fichiers joints absents ici, et ce qui en est déjà arrivé
 *   POST /v1/synchro/fichiers {fichiers: {sha: texte}} → petits fichiers joints, par lots
 *   PUT  /v1/synchro/fichier?sha&debut&total         → gros fichier joint, par tranches, reprise à « debut »
 *   POST /v1/synchro/fichiers/lire {fichiers}        → petits fichiers joints d'ici, par lots
 *   GET  /v1/synchro/fichier?sha  (Range)            → gros fichier joint d'ici, en flux, reprise par Range
 *   POST /v1/synchro/envoyer {elements}              → éléments modifiés de l'autre côté : acceptés, refusés (modifiés
 *                                                    ici plus récemment) ou en attente (fichier joint manquant)
 *
 * Dossier synchro/ : journal.json, reglages.json, fichiers/ (fichiers joints en transit), ombres/ (versions reçues pas
 * encore vues par la page : si elle les écrase sans les avoir vues, elles vont dans la corbeille), pc-<clé>.json (côté
 * Mac : accord avec le PC, agent/synchro.ts). Droits 700 / 600.
 */
import type { IncomingMessage, ServerResponse } from 'node:http'
import { createHash, randomBytes } from 'node:crypto'
import { createReadStream, createWriteStream, promises as fs, watch, type FSWatcher } from 'node:fs'
import { EventEmitter } from 'node:events'
import { Transform } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { createGunzip, gzipSync } from 'node:zlib'
import path from 'node:path'
import { DONNEES, ecrireDonnees } from './donnees'

type Obj = Record<string, unknown>

export const DOSSIER_SYNCHRO = path.join(DONNEES, 'synchro')
const F_JOURNAL = path.join(DOSSIER_SYNCHRO, 'journal.json')
const F_REGLAGES = path.join(DOSSIER_SYNCHRO, 'reglages.json')
const FICHIERS = path.join(DOSSIER_SYNCHRO, 'fichiers')
const OMBRES = path.join(DOSSIER_SYNCHRO, 'ombres')
export const CORBEILLE = path.join(DONNEES, 'corbeille')

/** Chaînes plus longues : fichiers joints, échangés à part (une fois). */
export const SEUIL_FICHIER = 16 * 1024
/** Fichiers joints plus petits : par lots ; plus gros : en flux, avec reprise. */
export const PETIT_FICHIER = 1024 * 1024
/** Taille visée d'un lot (éléments ou petits fichiers joints) par requête. */
export const LOT_OCTETS = 8 * 1024 * 1024
const MAX_CORPS_JSON = 192 * 1024 * 1024
const ATTENTE_MAX_S = 25
const GARDE_SUPPRESSIONS_MS = 180 * 24 * 3600 * 1000
/** Fichiers joints en transit gardés au plus (reprise), et partiels oubliés après une semaine. */
const MAX_PARTIELS_OCTETS = 4 * 1024 * 1024 * 1024
const GARDE_PARTIELS_MS = 7 * 24 * 3600 * 1000
export const MARQUE = 'lumen-fichier:'
export const ID = /^[A-Za-z0-9_-]{1,80}$/
const NOM_COLLECTION = /^[a-z][a-z0-9-]{0,30}$/
export const SHA = /^[0-9a-f]{64}$/

export const empreinte = (t: string | Buffer) => createHash('sha256').update(t).digest('hex')
const ceder = () => new Promise<void>((r) => setImmediate(r))

// ---------- état partagé (gardé d'un rechargement de Vite à l'autre : un seul journal en mémoire)

type Entree = {
  /** SHA-256 de la forme d'échange (fichiers joints remplacés par leur empreinte) ; null : supprimé. */
  h: string | null
  /** Modification (ms, horloge de cet ordinateur) : fichier modifié ici, suppression, ou version reçue. */
  m: number
  /** Numéro de changement, croissant. */
  s: number
  /** Date, taille et inode du fichier à la dernière analyse : inchangés, il n'est pas relu. */
  t?: number
  o?: number
  i?: number
  /** Empreintes des fichiers joints qu'il contient. */
  b?: string[]
  /** Créé sur un autre ordinateur (son nom) et reçu ici. */
  v?: string
  /** Version actuelle reçue d'un autre ordinateur (la page la fusionne). */
  r?: 1
}
export type Journal = { version: 1; epoque: string; seq: number; elements: Record<string, Entree> }

export type Collection = {
  /** Nom sur le fil et dans le journal : « conversations », « projets », « memoire »… */
  nom: string
  /** Un fichier <id>.json par élément, dont le champ « id » vaut <id>. */
  dossier: string
  /** Écrit des éléments reçus de l'autre ordinateur (écriture atomique, comme agent/donnees.ts). */
  ecrire: (objets: Obj[]) => Promise<void>
  /** Supprime des éléments : vers la corbeille (30 jours), jamais d'effacement définitif. */
  supprimer: (ids: string[]) => Promise<void>
  /** Date de suppression de chaque élément supprimé ici (sinon : l'heure où l'analyse le voit disparaître). */
  datesSuppression?: () => Promise<Record<string, number>>
}

export type Conflit = { cle: string; titre: string; quand: number; gagnant: 'ici' | 'autre'; corbeille: string | null }
type StatAppareil = { nom: string; derniere: number | null; recus: number; envoyes: number; erreur: string | null; attente: boolean }

type Etat = {
  journal: Journal | null
  lecture: Promise<Journal> | null
  sauvegarde: ReturnType<typeof setTimeout> | null
  collections: Map<string, Collection>
  index: Map<string, string> | null
  cache: Map<string, string>
  cacheOctets: number
  ev: EventEmitter
  analyse: { p: Promise<boolean>; debut: number } | null
  derniereAnalyse: number
  surveillance: Map<string, FSWatcher>
  surveillee: boolean
  delaiSurveillance: ReturnType<typeof setTimeout> | null
  ombres: Map<string, number>
  pageVu: number
  pageVue: number
  conflits: Conflit[]
  appareils: Map<string, StatAppareil>
  reponses: Map<string, Set<ServerResponse>>
  envois: Set<string>
  reglages: Reglages | null
}
const G = ((globalThis as Obj).__lumenSynchro ??= {}) as Partial<Etat>
G.collections ??= new Map()
G.cache ??= new Map()
G.cacheOctets ??= 0
G.ev ??= new EventEmitter()
G.ev.setMaxListeners(200)
G.surveillance ??= new Map()
G.ombres ??= new Map()
G.pageVu ??= 0
G.pageVue ??= 0
G.conflits ??= []
G.appareils ??= new Map()
G.reponses ??= new Map()
G.envois ??= new Set()
G.derniereAnalyse ??= 0
const S = G as Etat
/** « change » : le journal a changé (ici ou par l'autre ordinateur) ; « local » : modification faite ici ; « recu » :
 *  version reçue de l'autre ordinateur (la page la fusionne). */
export const evenements = S.ev

// ---------- écriture sur le disque

async function ecrireAtomique(p: string, data: string | Buffer) {
  await fs.mkdir(path.dirname(p), { recursive: true, mode: 0o700 })
  const tmp = `${p}.${randomBytes(4).toString('hex')}.tmp`
  try {
    await fs.writeFile(tmp, data, { mode: 0o600 })
    await fs.rename(tmp, p)
  } catch (e) {
    await fs.rm(tmp, { force: true }).catch(() => {})
    throw e
  }
}

// ---------- réglages (les mêmes des deux côtés : chaque Lumen a les siens)

export type Reglages = {
  /** Synchroniser avec le PC jumelé (côté Mac). Coupé par défaut. */
  actif: boolean
  /** Fichier joint le plus gros échangé (Mo). */
  maxFichierMo: number
  /** Débit maximal loin de la maison (Internet, Tor), en Ko/s. */
  debitKoS: number
}
const REGLAGES_DEFAUT: Reglages = { actif: false, maxFichierMo: 64, debitKoS: 256 }
const borne = (v: unknown, min: number, max: number, d: number) => (typeof v === 'number' && Number.isFinite(v) ? Math.min(max, Math.max(min, Math.round(v))) : d)

export async function reglages(): Promise<Reglages> {
  if (S.reglages) return S.reglages
  let r: Partial<Reglages> = {}
  try {
    r = JSON.parse(await fs.readFile(F_REGLAGES, 'utf8')) as Partial<Reglages>
  } catch {
    /* premier usage */
  }
  S.reglages = {
    actif: r.actif === true,
    maxFichierMo: borne(r.maxFichierMo, 1, 2048, REGLAGES_DEFAUT.maxFichierMo),
    debitKoS: borne(r.debitKoS, 16, 1_000_000, REGLAGES_DEFAUT.debitKoS),
  }
  return S.reglages
}

export async function changerReglages(p: Partial<Reglages>): Promise<Reglages> {
  const r = { ...(await reglages()) }
  if (typeof p.actif === 'boolean') r.actif = p.actif
  if (p.maxFichierMo !== undefined) r.maxFichierMo = borne(p.maxFichierMo, 1, 2048, r.maxFichierMo)
  if (p.debitKoS !== undefined) r.debitKoS = borne(p.debitKoS, 16, 1_000_000, r.debitKoS)
  S.reglages = r
  await ecrireAtomique(F_REGLAGES, JSON.stringify(r, null, 2))
  return r
}

export const maxFichierOctets = async () => (await reglages()).maxFichierMo * 1024 * 1024

// ---------- collections

export function enregistrerCollection(c: Collection) {
  if (!NOM_COLLECTION.test(c.nom)) throw new Error(`Nom de collection invalide : ${c.nom}`)
  S.collections.set(c.nom, c)
  S.index = null
  if (S.surveillee) surveiller()
}

export const collections = () => [...S.collections.values()]

/** « conversations/abc » → sa collection et son identifiant (null : collection inconnue ici, ou clé invalide). */
export function collectionDe(cle: unknown): { c: Collection; id: string } | null {
  if (typeof cle !== 'string') return null
  const i = cle.indexOf('/')
  if (i < 1) return null
  const c = S.collections.get(cle.slice(0, i))
  const id = cle.slice(i + 1)
  return c && ID.test(id) ? { c, id } : null
}

async function lireIndexDonnees(): Promise<Obj> {
  try {
    const j = JSON.parse(await fs.readFile(path.join(DONNEES, 'index.json'), 'utf8')) as Obj
    return j && typeof j === 'object' ? j : {}
  } catch {
    return {}
  }
}
const dates = (v: unknown): Record<string, number> => (v && typeof v === 'object' ? (v as Record<string, number>) : {})

// Conversations et projets : ceux d'agent/donnees.ts (même file d'écriture que la page, corbeille de 30 jours)
enregistrerCollection({
  nom: 'conversations',
  dossier: path.join(DONNEES, 'conversations'),
  ecrire: async (objets) => void (await ecrireDonnees({ conversations: objets })),
  supprimer: async (ids) => void (await ecrireDonnees({ removeConversations: ids })),
  datesSuppression: async () => dates((await lireIndexDonnees()).deleted),
})
enregistrerCollection({
  nom: 'projets',
  dossier: path.join(DONNEES, 'projets'),
  ecrire: async (objets) => void (await ecrireDonnees({ projects: objets })),
  supprimer: async (ids) => void (await ecrireDonnees({ removeProjects: ids })),
  datesSuppression: async () => dates((await lireIndexDonnees()).deletedProjects),
})
// Souvenirs (mémoire de l'utilisateur, src/lib/memoire.ts) : même route que les conversations (agent/donnees.ts :
// souvenirs/<id>.json, suppressions notées dans index.json sous « deletedSouvenirs »). Un Lumen dont donnees.ts ne
// les garde pas encore n'écrit rien : appliquer() le voit (fichier absent après l'écriture) et ne note rien.
const ecrireAutre = ecrireDonnees as (e: Obj) => Promise<number>
enregistrerCollection({
  nom: 'souvenirs',
  dossier: path.join(DONNEES, 'souvenirs'),
  ecrire: async (objets) => void (await ecrireAutre({ souvenirs: objets })),
  supprimer: async (ids) => void (await ecrireAutre({ removeSouvenirs: ids })),
  datesSuppression: async () => dates((await lireIndexDonnees()).deletedSouvenirs),
})

// ---------- forme d'échange : fichiers joints remplacés par leur empreinte

/** Remplace chaque chaîne de plus de 16 Ko par « lumen-fichier:<sha256> » ; `fichiers` reçoit empreinte → texte. */
export function externaliser(v: unknown, fichiers: Map<string, string>): unknown {
  if (typeof v === 'string') {
    if (v.length <= SEUIL_FICHIER) return v
    const sha = empreinte(v)
    fichiers.set(sha, v)
    return MARQUE + sha
  }
  if (Array.isArray(v)) return v.map((x) => externaliser(x, fichiers))
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v as Obj).map(([k, x]) => [k, externaliser(x, fichiers)]))
  return v
}

/** L'inverse, pour les seules empreintes de `textes` (une chaîne qui ressemble à une marque sans y être reste telle
 *  quelle ; un fichier joint absent garde sa marque). */
export function reconstituer(v: unknown, textes: Map<string, string>): unknown {
  if (typeof v === 'string') {
    if (v.length !== MARQUE.length + 64 || !v.startsWith(MARQUE)) return v
    return textes.get(v.slice(MARQUE.length)) ?? v
  }
  if (Array.isArray(v)) return v.map((x) => reconstituer(x, textes))
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v as Obj).map(([k, x]) => [k, reconstituer(x, textes)]))
  return v
}

/** Empreintes des marques « lumen-fichier:<sha256> » d'une forme d'échange. */
export function marquesDe(v: unknown, sortie: string[] = []): string[] {
  if (typeof v === 'string') {
    if (v.length === MARQUE.length + 64 && v.startsWith(MARQUE) && SHA.test(v.slice(MARQUE.length))) sortie.push(v.slice(MARQUE.length))
  } else if (Array.isArray(v)) for (const x of v) marquesDe(x, sortie)
  else if (v && typeof v === 'object') for (const x of Object.values(v as Obj)) marquesDe(x, sortie)
  return sortie
}

export type Lu = { h: string; ext: Obj; json: string; fichiers: Map<string, string>; objet: Obj }

/** Un élément tel qu'il est sur le disque, et sa forme d'échange ; null s'il n'existe pas ou est illisible. */
export async function lireElement(c: Collection, id: string): Promise<Lu | null> {
  let texte: string
  try {
    texte = await fs.readFile(path.join(c.dossier, `${id}.json`), 'utf8')
  } catch {
    return null
  }
  let o: unknown
  try {
    o = JSON.parse(texte)
  } catch {
    return null
  }
  if (!o || typeof o !== 'object' || Array.isArray(o) || (o as Obj).id !== id) return null
  const fichiers = new Map<string, string>()
  const ext = externaliser(o, fichiers) as Obj
  const json = JSON.stringify(ext)
  return { h: empreinte(json), ext, json, fichiers, objet: o as Obj }
}

/** Titre lisible d'un élément (conflits affichés dans les Réglages). */
const titreDe = (o: Obj | null | undefined, id: string) => String((o && (o.title ?? o.name ?? o.titre ?? o.nom)) || id).slice(0, 80)

// ---------- journal

const nouveauJournal = (): Journal => ({ version: 1, epoque: randomBytes(8).toString('hex'), seq: 0, elements: {} })

export function journal(): Promise<Journal> {
  if (S.journal) return Promise.resolve(S.journal)
  S.lecture ??= fs
    .readFile(F_JOURNAL, 'utf8')
    .then((t) => {
      const j = JSON.parse(t) as Partial<Journal>
      if (j.version !== 1 || typeof j.epoque !== 'string' || !Number.isInteger(j.seq) || !j.elements || typeof j.elements !== 'object') throw new Error('journal illisible')
      return j as Journal
    })
    .catch((e: NodeJS.ErrnoException) => {
      if (e.code !== 'ENOENT') console.error('[Lumen] journal de synchronisation illisible, recommencé :', e.message)
      return nouveauJournal()
    })
    .then((j) => (S.journal ??= j))
  return S.lecture
}

/** Écrit le journal au plus toutes les 2 s. */
function aSauver() {
  if (S.sauvegarde) return
  S.sauvegarde = setTimeout(() => {
    S.sauvegarde = null
    void sauverJournal()
  }, 2000)
  S.sauvegarde.unref?.()
}

export async function sauverJournal() {
  if (S.sauvegarde) clearTimeout(S.sauvegarde)
  S.sauvegarde = null
  if (S.journal) await ecrireAtomique(F_JOURNAL, JSON.stringify(S.journal)).catch((e: Error) => console.error('[Lumen] journal de synchronisation :', e.message))
}

/**
 * Analyse des dossiers : chaque fichier nouveau ou changé (date, taille, inode) est relu et son empreinte comparée ;
 * un fichier disparu laisse une trace de suppression. Une seule analyse à la fois ; `ageMax` : celle qui vient de
 * finir suffit si elle date de moins de ageMax ms. Rend true si quelque chose a changé.
 */
export async function analyser(ageMax = 0): Promise<boolean> {
  const appel = Date.now()
  for (;;) {
    const enCours = S.analyse
    if (!enCours) break
    // commencée depuis cet appel : elle voit tout ce qui précède
    if (enCours.debut >= appel) return enCours.p.catch(() => false)
    const r = await enCours.p.catch(() => false)
    if (ageMax > 0) return r
  }
  if (ageMax > 0 && Date.now() - S.derniereAnalyse < ageMax) return false
  const a = { debut: Date.now(), p: analyserMaintenant() }
  S.analyse = a
  try {
    return await a.p
  } finally {
    if (S.analyse === a) S.analyse = null
    S.derniereAnalyse = Date.now()
  }
}

async function analyserMaintenant(): Promise<boolean> {
  const j = await journal()
  let change = false
  for (const c of S.collections.values()) {
    const noms = await fs.readdir(c.dossier).catch(() => [] as string[])
    const vus = new Set<string>()
    for (const n of noms) {
      if (!n.endsWith('.json')) continue
      const id = n.slice(0, -5)
      if (!ID.test(id)) continue
      const cle = `${c.nom}/${id}`
      vus.add(cle)
      const st = await fs.stat(path.join(c.dossier, n)).catch(() => null)
      if (!st?.isFile()) continue
      const e = j.elements[cle]
      if (e && e.h !== null && e.t === st.mtimeMs && e.o === st.size && e.i === st.ino) continue
      const lu = await lireElement(c, id).catch(() => null)
      if (!lu) continue
      if (e && e.h === lu.h) {
        Object.assign(e, { t: st.mtimeMs, o: st.size, i: st.ino })
        aSauver()
        continue
      }
      // Modifié ici (par la page, ou à la main)
      conflitOmbre(cle)
      j.elements[cle] = {
        h: lu.h,
        m: Math.round(st.mtimeMs),
        s: ++j.seq,
        t: st.mtimeMs,
        o: st.size,
        i: st.ino,
        ...(lu.fichiers.size ? { b: [...lu.fichiers.keys()] } : {}),
        ...(e?.v ? { v: e.v } : {}),
      }
      change = true
      if (lu.json.length > 1_000_000) await ceder() // gros élément : laisser respirer le serveur
    }
    let supprimes: Record<string, number> | null = null
    const prefixe = `${c.nom}/`
    for (const [cle, e] of Object.entries(j.elements)) {
      if (!cle.startsWith(prefixe) || e.h === null || vus.has(cle)) continue
      supprimes ??= (await c.datesSuppression?.().catch(() => ({}))) ?? {}
      const d = supprimes[cle.slice(prefixe.length)]
      conflitOmbre(cle)
      j.elements[cle] = { h: null, m: typeof d === 'number' && d > 0 ? d : Date.now(), s: ++j.seq, ...(e.v ? { v: e.v } : {}) }
      change = true
    }
  }
  // Traces de suppression trop anciennes : oubliées
  const limite = Date.now() - GARDE_SUPPRESSIONS_MS
  for (const [cle, e] of Object.entries(j.elements)) if (e.h === null && e.m < limite) delete j.elements[cle]
  if (change) {
    S.index = null
    aSauver()
    S.ev.emit('change')
    S.ev.emit('local')
  }
  return change
}

/** Éléments changés depuis `depuis`, dans l'ordre, pour les collections connues ici. */
export function listerDepuis(j: Journal, depuis: number, max: number): [string, Entree][] {
  const sortie: [string, Entree][] = []
  for (const x of Object.entries(j.elements)) if (x[1].s > depuis && collectionDe(x[0])) sortie.push(x)
  return sortie.sort((a, b) => a[1].s - b[1].s).slice(0, max)
}

// ---------- surveillance des dossiers (une modification de la page part sans attendre)

export function surveiller() {
  S.surveillee = true
  for (const c of S.collections.values()) {
    if (S.surveillance.has(c.dossier)) continue
    void fs
      .mkdir(c.dossier, { recursive: true, mode: 0o700 })
      .then(() => {
        if (S.surveillance.has(c.dossier)) return
        try {
          const w = watch(c.dossier, { persistent: false }, (_t, nom) => {
            if (nom && String(nom).endsWith('.tmp')) return
            if (S.delaiSurveillance) clearTimeout(S.delaiSurveillance)
            S.delaiSurveillance = setTimeout(() => void analyser(0).catch(() => false), 600)
          })
          w.on('error', () => S.surveillance.delete(c.dossier))
          S.surveillance.set(c.dossier, w)
        } catch {
          /* surveillance indisponible : les analyses régulières suffisent */
        }
      })
      .catch(() => undefined)
  }
}

// ---------- fichiers joints : cache, dossier de transit, index des éléments qui les contiennent

async function indexFichiers(): Promise<Map<string, string>> {
  if (S.index) return S.index
  const j = await journal()
  const m = new Map<string, string>()
  for (const [cle, e] of Object.entries(j.elements)) for (const sha of e.b ?? []) m.set(sha, cle)
  return (S.index = m)
}

const CACHE_MAX = 96 * 1024 * 1024
function cacher(sha: string, t: string) {
  if (t.length > CACHE_MAX / 2) return
  if (S.cache.has(sha)) {
    S.cache.delete(sha)
    S.cache.set(sha, t)
    return
  }
  S.cache.set(sha, t)
  S.cacheOctets += t.length
  for (const [k, v] of S.cache) {
    if (S.cacheOctets <= CACHE_MAX) break
    S.cache.delete(k)
    S.cacheOctets -= v.length
  }
}

const cheminFichier = (sha: string) => path.join(FICHIERS, sha)
export const cheminPartiel = (sha: string) => path.join(FICHIERS, `${sha}.partiel`)

/** Le texte d'un fichier joint présent ici (dossier de transit, ou dans un élément), sinon null. */
export async function texteFichier(sha: string): Promise<string | null> {
  if (!SHA.test(sha)) return null
  const enCache = S.cache.get(sha)
  if (enCache !== undefined) return enCache
  const t = await fs.readFile(cheminFichier(sha), 'utf8').catch(() => null)
  if (t !== null) {
    cacher(sha, t)
    return t
  }
  const cle = (await indexFichiers()).get(sha)
  const ce = cle ? collectionDe(cle) : null
  if (!ce) return null
  const lu = await lireElement(ce.c, ce.id)
  const v = lu?.fichiers.get(sha)
  if (v === undefined) return null
  for (const [k, x] of lu!.fichiers) if (x.length <= PETIT_FICHIER * 4) cacher(k, x)
  cacher(sha, v)
  return v
}

export async function aFichier(sha: string): Promise<boolean> {
  if (S.cache.has(sha)) return true
  if ((await indexFichiers()).has(sha)) return true
  return fs.stat(cheminFichier(sha)).then((s) => s.isFile(), () => false)
}

/** Fichier joint reçu en entier : gardé s'il a bien cette empreinte. */
export async function garderFichier(sha: string, texte: string): Promise<boolean> {
  if (!SHA.test(sha) || empreinte(texte) !== sha) return false
  await ecrireAtomique(cheminFichier(sha), texte)
  cacher(sha, texte)
  return true
}

export const taillePartielle = (sha: string) => fs.stat(cheminPartiel(sha)).then((s) => s.size, () => 0)

/** Partiel complet : empreinte vérifiée, puis rangé ; altéré : effacé (à refaire). */
export async function finirPartiel(sha: string, total: number): Promise<boolean> {
  const p = cheminPartiel(sha)
  const taille = await taillePartielle(sha)
  if (taille < total) return false
  const h = createHash('sha256')
  if (taille === total) for await (const c of createReadStream(p)) h.update(c as Buffer)
  if (taille !== total || h.digest('hex') !== sha) {
    await fs.rm(p, { force: true })
    return false
  }
  await fs.rename(p, cheminFichier(sha))
  return true
}

/** Dossier de transit : fichiers déjà recopiés dans un élément, partiels trop vieux, ou trop nombreux. */
let menage = 0
async function faireLeMenage() {
  if (Date.now() - menage < 10 * 60_000) return
  menage = Date.now()
  const index = await indexFichiers()
  const noms = await fs.readdir(FICHIERS).catch(() => [] as string[])
  const partiels: { p: string; taille: number; quand: number }[] = []
  for (const n of noms) {
    const p = path.join(FICHIERS, n)
    const st = await fs.stat(p).catch(() => null)
    if (!st) continue
    if (n.endsWith('.partiel')) {
      if (Date.now() - st.mtimeMs > GARDE_PARTIELS_MS) await fs.rm(p, { force: true })
      else partiels.push({ p, taille: st.size, quand: st.mtimeMs })
    } else if (n.endsWith('.tmp')) {
      if (Date.now() - st.mtimeMs > 3600_000) await fs.rm(p, { force: true })
    } else if (index.has(n) && Date.now() - st.mtimeMs > 3600_000) await fs.rm(p, { force: true })
  }
  let total = partiels.reduce((n, x) => n + x.taille, 0)
  for (const x of partiels.sort((a, b) => a.quand - b.quand)) {
    if (total <= MAX_PARTIELS_OCTETS) break
    await fs.rm(x.p, { force: true })
    total -= x.taille
  }
}

// ---------- corbeille, conflits, ombres

async function copierEnCorbeille(nom: string, id: string, texte: string, suffixe: string): Promise<string> {
  const dest = path.join(CORBEILLE, `${nom}-${id}-${Date.now()}-${suffixe}.json`)
  await fs.mkdir(CORBEILLE, { recursive: true, mode: 0o700 })
  await fs.writeFile(dest, texte, { mode: 0o600 })
  return dest
}

export function noterConflit(c: Omit<Conflit, 'quand'>) {
  S.conflits.unshift({ ...c, quand: Date.now() })
  S.conflits.length = Math.min(S.conflits.length, 30)
}
export const conflitsRecents = () => S.conflits.slice()

const cheminOmbre = (cle: string) => path.join(OMBRES, `${cle.replace('/', '--')}.json`)

/** La page de Lumen vient de demander l'état ou les versions reçues : elle est ouverte. */
export function pageVue() {
  S.pageVue = Date.now()
}
const pageOuverte = () => Date.now() - S.pageVue < 120_000

/** La page a fusionné les versions reçues jusqu'à `seq` ; celles de `conflits` ne l'ont pas été (elle avait des
 *  modifications en cours : la sienne est gardée, la version reçue va dans la corbeille). */
export async function accuserReception(seq: number, conflits: string[]) {
  S.pageVu = Math.max(S.pageVu, seq)
  const enConflit = new Set(conflits)
  for (const [cle, s] of [...S.ombres]) {
    if (s > seq && !enConflit.has(cle)) continue
    S.ombres.delete(cle)
    await libererOmbre(cle, enConflit.has(cle))
  }
}

/** Ombre d'une version reçue : effacée, ou mise à la corbeille (conflit avec la page). */
async function libererOmbre(cle: string, conflit: boolean) {
  const p = cheminOmbre(cle)
  if (!conflit) return void (await fs.rm(p, { force: true }).catch(() => undefined))
  const texte = await fs.readFile(p, 'utf8').catch(() => null)
  if (texte === null) return
  const [nom, id] = cle.split('/')
  let titre = id
  try {
    titre = titreDe(JSON.parse(texte) as Obj, id)
  } catch {
    /* titre par défaut */
  }
  const dest = await copierEnCorbeille(nom, id, texte, 'conflit').catch(() => null)
  await fs.rm(p, { force: true }).catch(() => undefined)
  noterConflit({ cle, titre, gagnant: 'ici', corbeille: dest })
}

/** Modification faite ici sur un élément dont une version reçue attend encore la page : si la page ne l'avait pas vue,
 *  elle l'a écrasée sans le savoir (conflit) ; la version reçue va dans la corbeille. */
function conflitOmbre(cle: string) {
  const s = S.ombres.get(cle)
  if (s === undefined) return
  S.ombres.delete(cle)
  void libererOmbre(cle, s > S.pageVu)
}

/** Ombres restées d'un arrêt de Lumen : mises à la corbeille si l'élément a changé depuis, effacées sinon. */
let ombresRelues = false
export async function relireOmbres() {
  if (ombresRelues) return
  ombresRelues = true
  const j = await journal()
  for (const n of await fs.readdir(OMBRES).catch(() => [] as string[])) {
    if (!n.endsWith('.json')) continue
    const cle = n.slice(0, -5).replace('--', '/')
    const texte = await fs.readFile(path.join(OMBRES, n), 'utf8').catch(() => null)
    let h: string | null = null
    try {
      h = texte === null ? null : empreinte(JSON.stringify(externaliser(JSON.parse(texte), new Map())))
    } catch {
      h = null
    }
    await libererOmbre(cle, !!h && j.elements[cle]?.h !== h)
  }
}

// ---------- appliquer une version venue de l'autre ordinateur

/**
 * Écrit (ou supprime, vers la corbeille) un élément reçu de l'autre ordinateur, et le note dans le journal comme reçu.
 * `perdante` : la version d'ici perd un conflit, elle est d'abord copiée dans la corbeille. `fichiers` : empreintes
 * citées par l'élément ; celles présentes ici sont recollées, les autres gardent leur marque.
 */
export async function appliquer(a: { c: Collection; id: string; h: string | null; m: number; ext?: Obj; fichiers?: string[]; origine: string; perdante?: boolean }): Promise<Entree> {
  const j = await journal()
  const cle = `${a.c.nom}/${a.id}`
  const avant = j.elements[cle]
  const chemin = path.join(a.c.dossier, `${a.id}.json`)
  const actuel = await fs.readFile(chemin, 'utf8').catch(() => null)
  if (a.perdante && actuel !== null) {
    let titre = a.id
    try {
      titre = titreDe(JSON.parse(actuel) as Obj, a.id)
    } catch {
      /* titre par défaut */
    }
    const dest = await copierEnCorbeille(a.c.nom, a.id, actuel, 'conflit')
    noterConflit({ cle, titre, gagnant: 'autre', corbeille: dest })
  }
  const v = avant?.v ?? (!avant || avant.h === null ? a.origine : undefined)
  // Une version reçue précédente qui attendait la page : remplacée par celle-ci
  if (S.ombres.has(cle)) {
    S.ombres.delete(cle)
    await fs.rm(cheminOmbre(cle), { force: true }).catch(() => undefined)
  }
  let entree: Entree
  if (a.h === null) {
    if (actuel !== null) {
      await a.c.supprimer([a.id])
      if (await fs.stat(chemin).then(() => true, () => false)) throw new Error(`${cle} : suppression non faite par cette version de Lumen.`)
    }
    entree = { h: null, m: a.m, s: ++j.seq, r: 1, ...(v ? { v } : {}) }
  } else {
    const textes = new Map<string, string>()
    // Fichiers joints cités, et toute marque de l'élément dont le fichier est ici (resté ici parce que trop gros : l'autre
    // ordinateur renvoie l'élément avec la marque, on recolle notre copie)
    for (const sha of new Set([...(a.fichiers ?? []), ...marquesDe(a.ext)])) {
      const t = await texteFichier(sha)
      if (t !== null) textes.set(sha, t)
    }
    const objet = reconstituer(a.ext, textes) as Obj
    const json = JSON.stringify(objet)
    await a.c.ecrire([objet])
    const st = await fs.stat(chemin).catch(() => null)
    // Même taille que ce qui vient d'être écrit : c'est bien notre écriture (pas déjà une de la page)
    const notre = !!st && st.size === Buffer.byteLength(json)
    // Sinon, relu : une écriture qui n'a pas eu lieu (collection que cette version ne garde pas) ou déjà remplacée par la
    // page n'est pas notée comme reçue (elle sera revue au prochain tour)
    if (!notre && (await lireElement(a.c, a.id))?.h !== a.h) throw new Error(`${cle} : écriture non faite, ou remplacée entre-temps.`)
    entree = {
      h: a.h,
      m: a.m,
      s: ++j.seq,
      ...(notre ? { t: st!.mtimeMs, o: st!.size, i: st!.ino } : {}),
      ...(textes.size ? { b: [...textes.keys()] } : {}),
      r: 1,
      ...(v ? { v } : {}),
    }
    // La page ouverte n'a pas encore vu cette version : une ombre la garde jusqu'à ce qu'elle l'ait fusionnée
    if (pageOuverte()) {
      await ecrireAtomique(cheminOmbre(cle), json).catch(() => undefined)
      S.ombres.set(cle, entree.s)
    }
  }
  j.elements[cle] = entree
  S.index = null
  aSauver()
  S.ev.emit('change')
  S.ev.emit('recu')
  void faireLeMenage().catch(() => undefined)
  return entree
}

/** Versions reçues depuis `depuis` (pour la page : à fusionner dans son état). */
export function recusDepuis(j: Journal, depuis: number): [string, Entree][] {
  return Object.entries(j.elements)
    .filter(([k, e]) => e.r === 1 && e.s > depuis && collectionDe(k))
    .sort((a, b) => a[1].s - b[1].s)
}

/** Éléments venus d'un autre ordinateur : collection → identifiant → nom de cet ordinateur. */
export async function venues(): Promise<Record<string, Record<string, string>>> {
  const j = await journal()
  const sortie: Record<string, Record<string, string>> = {}
  for (const [cle, e] of Object.entries(j.elements)) {
    if (!e.v || e.h === null) continue
    const i = cle.indexOf('/')
    ;(sortie[cle.slice(0, i)] ??= {})[cle.slice(i + 1)] = e.v
  }
  return sortie
}

// ---------- requêtes et réponses

/** Corps JSON, compressé (gzip) ou non, `max` octets au plus après décompression. */
export function lireCorpsJson(req: IncomingMessage, max: number): Promise<Obj> {
  return new Promise((resolve, reject) => {
    const morceaux: Buffer[] = []
    let taille = 0
    const gzip = /^\s*gzip\s*$/i.test(String(req.headers['content-encoding'] ?? ''))
    const flux = gzip ? req.pipe(createGunzip()) : req
    flux.on('data', (c: Buffer) => {
      taille += c.length
      if (taille > max) {
        reject(Object.assign(new Error('Requête trop volumineuse'), { statut: 413 }))
        req.destroy()
        if (gzip) flux.destroy()
      } else morceaux.push(c)
    })
    flux.on('error', () => reject(Object.assign(new Error('Corps illisible'), { statut: 400 })))
    flux.on('end', () => {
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

/** Réponse JSON, compressée si l'autre côté le demande (x-lumen-gzip) et qu'elle dépasse 16 Ko. */
export function repondre(res: ServerResponse, statut: number, donnees: unknown, gz: boolean) {
  if (res.headersSent) return void res.end()
  const brut = Buffer.from(JSON.stringify(donnees))
  const z = gz && brut.length > 16 * 1024 ? gzipSync(brut) : null
  res.writeHead(statut, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    'Content-Length': String((z ?? brut).length),
    ...(z ? { 'Content-Encoding': 'gzip' } : {}),
  })
  res.end(z ?? brut)
}

const listeSha = (v: unknown, max: number): string[] => (Array.isArray(v) ? [...new Set(v.filter((x): x is string => typeof x === 'string' && SHA.test(x)))].slice(0, max) : [])

// ---------- côté PC : routes de l'accès distant pour un ordinateur jumelé (permission « synchro »)

function statDe(appareil: { id: string; nom: string }): StatAppareil {
  let st = S.appareils.get(appareil.id)
  if (!st) S.appareils.set(appareil.id, (st = { nom: appareil.nom, derniere: null, recus: 0, envoyes: 0, erreur: null, attente: false }))
  st.nom = appareil.nom
  return st
}

/** État de la synchronisation de chaque appareil (Réglages du PC). */
export function etatAppareils(): Record<string, Omit<StatAppareil, 'nom'>> {
  return Object.fromEntries([...S.appareils].map(([id, s]) => [id, { derniere: s.derniere, recus: s.recus, envoyes: s.envoyes, erreur: s.erreur, attente: s.attente }]))
}

/** Permission retirée ou appareil révoqué : ses requêtes de synchronisation en cours sont coupées. */
export function couperSynchro(id: string) {
  for (const r of S.reponses.get(id) ?? []) r.destroy()
  S.reponses.delete(id)
  const st = S.appareils.get(id)
  if (st) st.attente = false
}

/** Réveille les ordinateurs qui attendent des changements (« Synchroniser maintenant » sur le PC). */
export async function reveiller() {
  surveiller()
  await analyser(0)
  S.ev.emit('change')
}

function attendreChangement(ms: number, res: ServerResponse): Promise<void> {
  return new Promise((ok) => {
    const fin = () => {
      clearTimeout(t)
      clearInterval(iv)
      S.ev.off('change', fin)
      res.off('close', fin)
      ok()
    }
    const t = setTimeout(fin, ms)
    // Sans surveillance des dossiers (système qui n'en a pas), une analyse toutes les 3 s
    const iv = setInterval(() => void analyser(2500).catch(() => false), 3000)
    S.ev.on('change', fin)
    res.on('close', fin)
  })
}

const sansMarge = (q: URLSearchParams, k: string) => {
  const v = Number(q.get(k))
  return Number.isSafeInteger(v) && v >= 0 ? v : -1
}

export async function routeSynchroPc(appareil: { id: string; nom: string }, route: string, req: IncomingMessage, res: ServerResponse): Promise<void> {
  surveiller()
  void relireOmbres().catch(() => undefined)
  const st = statDe(appareil)
  let miennes = S.reponses.get(appareil.id)
  if (!miennes) S.reponses.set(appareil.id, (miennes = new Set()))
  const ensemble = miennes
  ensemble.add(res)
  res.on('close', () => ensemble.delete(res))
  const gz = req.headers['x-lumen-gzip'] === '1'
  // Heures d'arrivée et de réponse (horloge de cet ordinateur) : l'autre en déduit l'écart des horloges, temps de
  // traitement et attente de changements exclus (formule de NTP)
  const arrivee = Date.now()
  const rep = (statut: number, d: Obj) => repondre(res, statut, { ...d, arrivee, maintenant: Date.now() }, gz)
  const methode = req.method ?? 'GET'
  const q = new URL(req.url ?? '/', 'https://lumen').searchParams
  try {
    if (route === '/changements' && methode === 'POST') {
      const b = await lireCorpsJson(req, 64 * 1024)
      await analyser(1000)
      const j = await journal()
      const depuis = b.epoque === j.epoque && Number.isSafeInteger(b.depuis) && (b.depuis as number) >= 0 ? (b.depuis as number) : 0
      const max = borne(b.max, 1, 5000, 2000)
      const attendre = borne(b.attendre, 0, ATTENTE_MAX_S, 0)
      let liste = listerDepuis(j, depuis, max + 1)
      if (!liste.length && attendre) {
        st.attente = true
        await attendreChangement(attendre * 1000, res)
        st.attente = false
        if (res.destroyed) return
        await analyser(500)
        liste = listerDepuis(j, depuis, max + 1)
      }
      const suite = liste.length > max
      if (suite) liste = liste.slice(0, max)
      st.derniere = Date.now()
      st.erreur = null
      return rep(200, { epoque: j.epoque, seq: suite ? liste[liste.length - 1][1].s : j.seq, elements: liste.map(([k, e]) => ({ k, h: e.h, m: e.m, s: e.s })), suite })
    }

    if (route === '/elements' && methode === 'POST') {
      const b = await lireCorpsJson(req, 1024 * 1024)
      const cles = Array.isArray(b.cles) ? [...new Set(b.cles.filter((x): x is string => typeof x === 'string'))].slice(0, 500) : []
      await analyser(0)
      const j = await journal()
      const elements: Obj[] = []
      const suite: string[] = []
      let taille = 0
      for (const k of cles) {
        const ce = collectionDe(k)
        if (!ce) {
          elements.push({ k, inconnu: true })
          continue
        }
        if (taille >= LOT_OCTETS) {
          suite.push(k)
          continue
        }
        const e = j.elements[k]
        if (!e || e.h === null) {
          elements.push({ k, h: null, m: e?.m ?? Date.now(), s: e?.s ?? 0 })
          continue
        }
        const lu = await lireElement(ce.c, ce.id)
        if (!lu) {
          // illisible pour l'instant (fichier abîmé, en cours de remplacement) : surtout pas « supprimé »
          elements.push({ k, indisponible: true })
          continue
        }
        taille += lu.json.length
        for (const [sha, t] of lu.fichiers) if (t.length <= PETIT_FICHIER) cacher(sha, t)
        elements.push({
          k,
          h: lu.h,
          m: lu.h === e.h ? e.m : Date.now(),
          s: e.s,
          contenu: lu.ext,
          fichiers: [...lu.fichiers].map(([sha, t]) => ({ sha, octets: Buffer.byteLength(t) })),
        })
        st.envoyes++
      }
      st.derniere = Date.now()
      return rep(200, { elements, suite })
    }

    if (route === '/manquants' && methode === 'POST') {
      const b = await lireCorpsJson(req, 1024 * 1024)
      const manquants: Obj[] = []
      for (const sha of listeSha(b.fichiers, 5000)) if (!(await aFichier(sha))) manquants.push({ sha, recu: await taillePartielle(sha) })
      return rep(200, { manquants })
    }

    if (route === '/fichiers' && methode === 'POST') {
      const b = await lireCorpsJson(req, LOT_OCTETS * 3)
      const max = await maxFichierOctets()
      const ok: string[] = []
      const refuses: string[] = []
      const f = b.fichiers && typeof b.fichiers === 'object' ? (b.fichiers as Obj) : {}
      for (const [sha, t] of Object.entries(f).slice(0, 2000)) {
        if (typeof t === 'string' && Buffer.byteLength(t) <= max && (await garderFichier(sha, t))) ok.push(sha)
        else refuses.push(sha)
      }
      return rep(200, { ok, refuses })
    }

    if (route === '/fichier' && methode === 'PUT') {
      const sha = q.get('sha') ?? ''
      const debut = sansMarge(q, 'debut')
      const total = sansMarge(q, 'total')
      if (!SHA.test(sha) || debut < 0 || total < 1) {
        req.resume()
        return rep(400, { error: 'Fichier joint invalide.' })
      }
      if (total > (await maxFichierOctets())) {
        req.resume()
        return rep(413, { error: 'Fichier joint plus gros que la limite de cet ordinateur.', trop: true })
      }
      if (await aFichier(sha)) {
        req.resume()
        return rep(200, { recu: total, complet: true })
      }
      if (S.envois.has(sha)) {
        req.resume()
        return rep(409, { recu: await taillePartielle(sha), occupe: true })
      }
      S.envois.add(sha)
      try {
        const actuel = await taillePartielle(sha)
        if (debut !== actuel || actuel >= total) {
          req.resume()
          return rep(409, { recu: actuel })
        }
        await fs.mkdir(FICHIERS, { recursive: true, mode: 0o700 })
        let n = 0
        const reste = total - debut
        const compteur = new Transform({
          transform(c: Buffer, _e, fini) {
            n += c.length
            if (n > reste) return fini(Object.assign(new Error('Tranche trop longue'), { statut: 413 }))
            fini(null, c)
          },
        })
        // Ce qui arrive est écrit au fur et à mesure : connexion coupée en route, la suite repartira de là
        await pipeline(req, compteur, createWriteStream(cheminPartiel(sha), { flags: 'a', mode: 0o600 })).catch((e: Error & { statut?: number }) => {
          if (e.statut) throw e
        })
        if (res.destroyed) return
        const recu = await taillePartielle(sha)
        if (recu === total) {
          if (!(await finirPartiel(sha, total))) return rep(422, { error: 'Fichier joint altéré en route (empreinte différente) : il repart de zéro.', recu: 0 })
          return rep(200, { recu: total, complet: true })
        }
        return rep(200, { recu, complet: false })
      } finally {
        S.envois.delete(sha)
      }
    }

    if (route === '/fichiers/lire' && methode === 'POST') {
      const b = await lireCorpsJson(req, 1024 * 1024)
      const fichiers: Record<string, string> = {}
      const absents: string[] = []
      const suite: string[] = []
      let taille = 0
      for (const sha of listeSha(b.fichiers, 5000)) {
        if (taille >= LOT_OCTETS) {
          suite.push(sha)
          continue
        }
        const t = await texteFichier(sha)
        if (t === null) absents.push(sha)
        else {
          fichiers[sha] = t
          taille += t.length
        }
      }
      return rep(200, { fichiers, absents, suite })
    }

    if (route === '/fichier' && methode === 'GET') {
      const sha = q.get('sha') ?? ''
      const t = SHA.test(sha) ? await texteFichier(sha) : null
      if (t === null) return rep(404, { error: 'Fichier joint absent de cet ordinateur.' })
      const octets = Buffer.from(t, 'utf8')
      const plage = /^bytes=(\d+)-$/.exec(String(req.headers.range ?? ''))
      const debut = plage ? Number(plage[1]) : 0
      if (debut >= octets.length) return rep(416, { error: 'Déjà reçu en entier.' })
      res.writeHead(plage ? 206 : 200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(octets.length - debut),
        'Cache-Control': 'no-store',
        ...(plage ? { 'Content-Range': `bytes ${debut}-${octets.length - 1}/${octets.length}` } : {}),
      })
      // Par morceaux de 256 Ko, au rythme où l'autre côté lit (il peut brider le débit)
      const place = () =>
        new Promise<void>((r) => {
          const fin = () => (res.off('drain', fin), res.off('close', fin), r())
          res.on('drain', fin)
          res.on('close', fin)
        })
      for (let i = debut; i < octets.length && !res.destroyed; i += 256 * 1024) {
        if (!res.write(octets.subarray(i, Math.min(octets.length, i + 256 * 1024)))) await place()
      }
      st.derniere = Date.now()
      return void res.end()
    }

    if (route === '/envoyer' && methode === 'POST') {
      const b = await lireCorpsJson(req, MAX_CORPS_JSON)
      const liste = Array.isArray(b.elements) ? (b.elements as Obj[]).slice(0, 500) : []
      await analyser(0)
      const j = await journal()
      const resultats: Obj[] = []
      for (const x of liste) {
        if (!x || typeof x !== 'object' || Array.isArray(x)) {
          resultats.push({ k: null, etat: 'invalide' })
          continue
        }
        const k = x.k
        const ce = collectionDe(k)
        const h = x.h === null ? null : typeof x.h === 'string' && SHA.test(x.h) ? x.h : undefined
        const m = Number(x.m)
        if (!ce || h === undefined || !Number.isFinite(m) || m <= 0) {
          resultats.push({ k, etat: 'invalide' })
          continue
        }
        let ext: Obj | undefined
        if (h !== null) {
          const c = x.contenu as Obj | undefined
          if (!c || typeof c !== 'object' || Array.isArray(c) || c.id !== ce.id || empreinte(JSON.stringify(c)) !== h) {
            resultats.push({ k, etat: 'invalide' })
            continue
          }
          ext = c
        }
        const fichiers = listeSha(x.fichiers, 5000)
        const absents = new Set(listeSha(x.absents, 5000))
        const manquants: string[] = []
        for (const sha of fichiers) if (!absents.has(sha) && !(await aFichier(sha))) manquants.push(sha)
        if (manquants.length) {
          resultats.push({ k, etat: 'attente', manquants })
          continue
        }
        const e = j.elements[k as string]
        const hc = e ? e.h : undefined
        if (hc === h || (hc === undefined && h === null)) {
          resultats.push({ k, etat: 'ok', s: e?.s ?? 0 })
          continue
        }
        const base = x.base === null ? null : typeof x.base === 'string' && SHA.test(x.base) ? x.base : undefined
        const remplace = 'remplace' in x ? (x.remplace === null ? null : typeof x.remplace === 'string' && SHA.test(x.remplace) ? x.remplace : undefined) : undefined
        let accepte = false
        let perdante = false
        if (hc === undefined || (base !== undefined && hc === base)) accepte = true
        else if (remplace !== undefined && hc === remplace) {
          // l'autre ordinateur a vu la version d'ici et la sienne est plus récente : la nôtre va à la corbeille
          accepte = true
          perdante = hc !== null
        } else if (m > e!.m || (m === e!.m && String(h) > String(hc))) {
          // modifié des deux côtés sans que l'autre ait vu la version d'ici : la plus récente gagne
          accepte = true
          perdante = hc !== null
        }
        if (!accepte) {
          resultats.push({ k, etat: 'refuse', h: hc, m: e!.m, s: e!.s })
          continue
        }
        try {
          const entree = await appliquer({ c: ce.c, id: ce.id, h, m, ext, fichiers, origine: appareil.nom, perdante })
          resultats.push({ k, etat: 'ok', s: entree.s })
          st.recus++
        } catch (e) {
          // cet élément seulement (disque, collection que cette version ne garde pas) : les autres passent
          st.erreur = (e as Error).message
          resultats.push({ k, etat: 'erreur', error: (e as Error).message })
        }
      }
      st.derniere = Date.now()
      st.erreur = null
      return rep(200, { resultats, seq: j.seq })
    }

    return rep(404, { error: 'Route de synchronisation inconnue.' })
  } catch (e) {
    const statut = (e as { statut?: number }).statut ?? 500
    st.erreur = (e as Error).message
    if (res.destroyed) return
    return rep(statut, { error: `Synchronisation : ${(e as Error).message}` })
  }
}
