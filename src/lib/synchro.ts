// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Synchronisation avec l'autre ordinateur, côté page. Le travail se fait dans le serveur de Lumen (agent/synchro.ts) :
 * la page ne fait que relire son état et fusionner ce qui est arrivé, sans jamais attendre le réseau.
 *  - état (Réglages → PC distant, appareils du PC, petite icône de la barre latérale) relu toutes les 3 s, toutes les
 *    20 s quand la page est cachée ;
 *  - versions reçues de l'autre ordinateur, fusionnées dans le store : conversations, projets, souvenirs (mémoire), et
 *    toute collection ajoutée par enregistrerCollectionPage. Le serveur les a déjà écrites sur le disque : elles ne
 *    repartent pas (lib/sauvegarde.ts, dejaSurDisque) ;
 *  - conflit avec la page (modification pas encore partie, réponse en cours d'écriture) : la version de la page est
 *    gardée et partira ; celle reçue va dans la corbeille (le serveur la garde jusqu'à ce que la page l'ait vue) ;
 *  - au démarrage de la page, pour ce qui est arrivé depuis sa dernière visite, la version du disque l'emporte.
 * Curseur (journal du serveur, numéro) gardé dans le localStorage : propre à l'adresse de la page, comme IndexedDB.
 */
import { useSyncExternalStore } from 'react'
import { useStore } from '../store'
import { definirArbitreDemarrage, dejaSurDisque, modifieDepuisEnvoi, retireDuDisque, sauvegardePrete } from './sauvegarde'

type Obj = Record<string, unknown>

export type EtatClientSynchro = 'arrete' | 'synchro' | 'a-jour' | 'hors-ligne' | 'erreur' | 'permission' | 'revoque' | 'ancien'
export type AppareilSynchro = { derniere: number | null; recus: number; envoyes: number; erreur: string | null; attente: boolean }
export type ConflitSynchro = { cle: string; titre: string; quand: number; gagnant: 'ici' | 'autre'; corbeille: string | null }
export type EtatSynchro = {
  reglages: { actif: boolean; maxFichierMo: number; debitKoS: number }
  client: {
    jumele: boolean
    pc: string | null
    actif: boolean
    etat: EtatClientSynchro
    erreur: string | null
    permission: boolean | null
    voie: 'maison' | 'internet' | 'tor' | null
    derniere: number | null
    attente: { envoi: number; reception: number }
    transfert: { sens: 'envoi' | 'reception'; octets: number; total: number } | null
    trop: number
    recus: number
    envoyes: number
  }
  serveur: { appareils: Record<string, AppareilSynchro> }
  conflits: ConflitSynchro[]
  recus: { epoque: string; seq: number }
  venues: number
  corbeille: string
}

type Recus = { epoque: string; seq: number; suite: boolean; objets: Record<string, Obj[]>; supprimes: Record<string, string[]> }

/** Collection du serveur → état du store (Record<id, objet>) et genre de lib/sauvegarde.ts. */
type CollectionPage = { cle: string; genre: string }
const COLLECTIONS: Record<string, CollectionPage> = {
  conversations: { cle: 'conversations', genre: 'conversations' },
  projets: { cle: 'projects', genre: 'projects' },
  souvenirs: { cle: 'souvenirs', genre: 'souvenirs' },
}
/** Une collection de plus (enregistrée aussi côté serveur, agent/synchro-donnees.ts). */
export function enregistrerCollectionPage(nom: string, c: CollectionPage) {
  COLLECTIONS[nom] = c
}

async function appel<T>(chemin: string, corps?: unknown): Promise<T> {
  const r = await fetch(`/synchro${chemin}`, {
    method: corps === undefined ? 'GET' : 'POST',
    cache: 'no-store',
    headers: { 'x-lumen-distant': '1', 'x-lumen-page': '1', ...(corps === undefined ? {} : { 'Content-Type': 'application/json' }) },
    body: corps === undefined ? undefined : JSON.stringify(corps),
  })
  const json = (await r.json().catch(() => ({}))) as T & { error?: string }
  if (!r.ok) throw Object.assign(new Error(json.error ?? `Erreur ${r.status}`), { statut: r.status })
  return json
}

// ---------- état observable (Réglages, barre latérale)

let etat: EtatSynchro | null = null
let venues: Record<string, Record<string, string>> = {}
let venuesV = -1
const abonnes = new Set<() => void>()
const abonner = (f: () => void) => {
  abonnes.add(f)
  return () => void abonnes.delete(f)
}
const publier = () => abonnes.forEach((f) => f())

export const useSynchro = () => useSyncExternalStore(abonner, () => etat)
const VIDE: Record<string, string> = {}
/** Éléments d'une collection venus de l'autre ordinateur : identifiant → nom de cet ordinateur. */
export const useVenues = (nom = 'conversations') => useSyncExternalStore(abonner, () => venues[nom] ?? VIDE)

// ---------- curseur de la page

const CLE_CURSEUR = 'lumen-synchro-curseur'
type Curseur = { epoque: string; seq: number }
function lireCurseur(): Curseur | null {
  try {
    const c = JSON.parse(localStorage.getItem(CLE_CURSEUR) ?? 'null') as Curseur | null
    return c && typeof c.epoque === 'string' && Number.isSafeInteger(c.seq) ? c : null
  } catch {
    return null
  }
}
let curseur: Curseur | null = typeof localStorage === 'undefined' ? null : lireCurseur()
function noterCurseur(c: Curseur) {
  curseur = c
  try {
    localStorage.setItem(CLE_CURSEUR, JSON.stringify(c))
  } catch {
    /* stockage plein ou interdit : la page refusionnera (sans effet sur ce qui est identique) */
  }
}
const depuis = () => (curseur ? `depuis=${curseur.seq}&epoque=${encodeURIComponent(curseur.epoque)}` : 'depuis=0')

// Fusion du démarrage (lib/sauvegarde.ts) : ce qui est arrivé depuis la dernière visite, le disque l'emporte
let curseurDemarrage: Curseur | null = null
definirArbitreDemarrage(async () => {
  const r = await Promise.race([
    appel<{ epoque: string; seq: number; cles: Record<string, string[]> }>(`/recus/cles?${depuis()}`),
    new Promise<null>((ok) => setTimeout(() => ok(null), 1500)),
  ])
  if (!r) return null
  curseurDemarrage = { epoque: r.epoque, seq: r.seq }
  return new Set(Object.values(r.cles ?? {}).flat())
})

// ---------- fusion des versions reçues

type Element = { id: string; updatedAt?: number }

/** Fusionne dans le store ; rend les clés en conflit (la page garde sa version, la reçue va à la corbeille). */
function fusionner(r: Recus): string[] {
  const s = useStore.getState() as unknown as Record<string, unknown> & { streaming: Record<string, boolean>; order: string[]; activeId: string | null; activeProjectId: string | null }
  const patch: Record<string, unknown> = {}
  const conflits: string[] = []
  let order = s.order
  for (const [nom, c] of Object.entries(COLLECTIONS)) {
    const actuel = s[c.cle] as Record<string, Element> | undefined
    const objets = (r.objets?.[nom] ?? []).filter((o): o is Obj & Element => !!o && typeof o.id === 'string')
    const supprimes = r.supprimes?.[nom] ?? []
    // Collection que cette page ne connaît pas (version sans elle) : rien à fusionner ici, le disque la garde
    if (!actuel || typeof actuel !== 'object' || (!objets.length && !supprimes.length)) continue
    const suivant = { ...actuel }
    let change = false
    const occupe = (id: string, l: Element) => !!s.streaming?.[id] || modifieDepuisEnvoi(c.genre, id, l)
    for (const o of objets) {
      const l = suivant[o.id]
      if (l && JSON.stringify(l) === JSON.stringify(o)) {
        dejaSurDisque(c.genre, l)
        continue
      }
      if (l && occupe(o.id, l)) {
        conflits.push(`${nom}/${o.id}`)
        continue
      }
      suivant[o.id] = o
      dejaSurDisque(c.genre, o)
      change = true
      // Nouvelle conversation : à sa place dans la barre latérale (la plus récente en tête)
      if (nom === 'conversations' && !order.includes(o.id)) {
        const t = o.updatedAt ?? 0
        const i = order.findIndex((id) => ((suivant[id]?.updatedAt ?? 0) as number) < t)
        order = i < 0 ? [...order, o.id] : [...order.slice(0, i), o.id, ...order.slice(i)]
      }
    }
    for (const id of supprimes) {
      const l = suivant[id]
      if (!l) {
        retireDuDisque(c.genre, id)
        continue
      }
      if (occupe(id, l)) {
        conflits.push(`${nom}/${id}`)
        continue
      }
      delete suivant[id]
      retireDuDisque(c.genre, id)
      change = true
      if (nom === 'conversations') order = order.filter((x) => x !== id)
    }
    if (change) patch[c.cle] = suivant
  }
  if (order !== s.order) patch.order = order
  const conv = patch.conversations as Record<string, unknown> | undefined
  if (conv && s.activeId && !conv[s.activeId]) patch.activeId = null
  const proj = patch.projects as Record<string, unknown> | undefined
  if (proj && s.activeProjectId && !proj[s.activeProjectId]) patch.activeProjectId = null
  if (Object.keys(patch).length) useStore.setState(patch as never)
  return conflits
}

async function recevoir() {
  for (let k = 0; k < 20; k++) {
    const r = await appel<Recus>(`/recus?${depuis()}`)
    const conflits = fusionner(r)
    await appel('/vu', { seq: r.seq, epoque: r.epoque, conflits })
    noterCurseur({ epoque: r.epoque, seq: r.seq })
    if (!r.suite) break
  }
}

// ---------- boucle

let minuterie: ReturnType<typeof setTimeout> | undefined
let enCours = false
let indisponible = 0

async function sonder() {
  if (enCours) return
  enCours = true
  try {
    // La fusion du démarrage a pris le disque pour ce qui était arrivé : la page en est là
    if (curseurDemarrage && sauvegardePrete()) {
      const c = curseurDemarrage
      curseurDemarrage = null
      noterCurseur(c)
      await appel('/vu', { seq: c.seq, epoque: c.epoque, conflits: [] }).catch(() => undefined)
    }
    etat = await appel<EtatSynchro>('/etat')
    indisponible = 0
    if (etat.venues !== venuesV) {
      venues = await appel<Record<string, Record<string, string>>>('/venues')
      venuesV = etat.venues
    }
    publier()
    // Avant la première relecture du disque, la page ne sait pas encore ce qui est « envoyé » : elle attend
    if (sauvegardePrete() && (!curseur || curseur.epoque !== etat.recus.epoque || etat.recus.seq > curseur.seq)) await recevoir()
  } catch (e) {
    // Serveur de Lumen sans synchronisation (404) ou arrêté : on réessaie plus tard
    indisponible = (e as { statut?: number }).statut === 404 ? 60_000 : 10_000
  } finally {
    enCours = false
  }
}

/**
 * Synchronisation coupée ici, ni jumelée à un PC, ni aucun appareil autorisé à synchroniser avec cet ordinateur : rien ne
 * peut arriver, l'état est relu toutes les 30 s (et tout de suite après un réglage : reglerSynchro, relireSynchro).
 */
const auRepos = () => !!etat && !etat.reglages?.actif && !etat.client?.jumele && !Object.keys(etat.serveur?.appareils ?? {}).length

function planifier(ms?: number) {
  clearTimeout(minuterie)
  const attente = ms ?? (indisponible || (document.hidden ? 20_000 : auRepos() ? 30_000 : 3000))
  minuterie = setTimeout(() => void sonder().finally(() => planifier()), attente)
}

function demarrer() {
  planifier(0)
  document.addEventListener('visibilitychange', () => !document.hidden && planifier(0))
}

if (typeof window !== 'undefined') {
  if (useStore.getState().hydrated) demarrer()
  else {
    const fin = useStore.subscribe((s) => {
      if (!s.hydrated) return
      fin()
      demarrer()
    })
  }
}

// ---------- actions (Réglages)

export async function reglerSynchro(p: Partial<EtatSynchro['reglages']>) {
  etat = await appel<EtatSynchro>('/reglages', p)
  publier()
  planifier(0)
}

/** « Synchroniser maintenant » : un tour complet avec le PC (côté Mac), ou réveille les ordinateurs qui attendent
 *  celui-ci (côté PC). */
export async function synchroniserMaintenant() {
  etat = await appel<EtatSynchro>('/maintenant', {})
  publier()
  planifier(0)
}

/** Relecture immédiate de l'état (après un changement de permission sur le PC, par exemple). */
export const relireSynchro = () => planifier(0)
