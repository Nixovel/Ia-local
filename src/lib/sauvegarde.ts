// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Copie sur le disque des conversations, des projets, des souvenirs (mémoire de l'utilisateur, lib/memoire.ts) et des
 * réglages (agent/donnees.ts → ~/.lumen/donnees).
 *
 * IndexedDB reste la mémoire immédiate de la page, mais il dépend de l'adresse (127.0.0.1:5173 en développement,
 * 127.0.0.1:4173 pour Lumen installé…) et d'un navigateur qu'on peut nettoyer. Le serveur garde donc une copie :
 *  - à chaque sauvegarde de la page, seul ce qui a changé part (les objets du store sont immuables : un objet
 *    différent de celui déjà envoyé = une modification) ; un envoi raté est refait 5 s plus tard ;
 *  - au démarrage de la page, sa copie est relue et fusionnée : ce qui manque d'un côté est repris de l'autre, la
 *    version la plus avancée d'une conversation l'emporte, une suppression faite ailleurs est respectée.
 * Rien n'est envoyé avant cette première relecture : une page vide (nouveau port) n'efface jamais la copie du disque.
 */
import type { Conversation, Project } from '../store'
import type { Souvenir } from './memoire'
import { agentInfo, resetAgentInfo } from './agent'

type Reglages = Record<string, unknown>

export type Donnees = {
  conversations: Record<string, Conversation>
  order: string[]
  projects: Record<string, Project>
  souvenirs: Record<string, Souvenir>
  reglages: Reglages
}

type Serveur = {
  dossier: string
  savedAt: number
  order: string[]
  deleted: Record<string, number>
  deletedProjects: Record<string, number>
  deletedSouvenirs?: Record<string, number>
  reglages: Reglages | null
  conversations: Conversation[]
  projects: Project[]
  souvenirs?: Souvenir[]
}

type Hooks = {
  /** État actuel de la page. */
  lire: () => Donnees
  /** Applique la fusion (réglages seulement si la page n'en avait pas). */
  appliquer: (d: Partial<Donnees>) => void
}

const ROUTE = '/agent/donnees'
const RELANCE_MS = 5000
/** Au-delà, le navigateur refuse keepalive (envoi à la fermeture de la page) : l'envoi part sans. */
const KEEPALIVE_MAX = 60_000

let pret = false
let enCours = false
let attente: Donnees | null = null
let relance: ReturnType<typeof setTimeout> | undefined
const envoyes = {
  conversations: new Map<string, Conversation>(),
  projects: new Map<string, Project>(),
  souvenirs: new Map<string, Souvenir>(),
  order: '',
  reglages: '',
}

/** Dossier du disque où le serveur garde les données (connu après la première relecture). */
export let dossierDonnees = ''

async function requete<T>(method: 'GET' | 'POST', body?: unknown, retry = true): Promise<T> {
  const info = await agentInfo()
  const texte = body === undefined ? undefined : JSON.stringify(body)
  const r = await fetch(ROUTE, {
    method,
    cache: 'no-store',
    headers: { 'Content-Type': 'application/json', 'x-lumen-token': info.token },
    body: texte,
    keepalive: !!texte && texte.length < KEEPALIVE_MAX,
  })
  if (r.status === 401 && retry) {
    resetAgentInfo() // le serveur a redémarré : nouveau jeton
    return requete<T>(method, body, false)
  }
  if (!r.ok) throw new Error(`Sauvegarde sur le disque impossible (${r.status})`)
  return (await r.json()) as T
}

/** Enregistre sur le disque ce qui a changé depuis le dernier envoi réussi. */
export function sauvegarderServeur(d: Donnees) {
  attente = d
  if (!pret || enCours) return // la relecture n'est pas faite, ou un envoi est en cours : il repartira à sa fin
  void envoyer()
}

async function envoyer() {
  const d = attente
  if (!d) return
  attente = null
  clearTimeout(relance)

  const conversations: Conversation[] = []
  const removeConversations: string[] = []
  for (const [id, c] of Object.entries(d.conversations)) if (envoyes.conversations.get(id) !== c) conversations.push(c)
  for (const id of envoyes.conversations.keys()) if (!(id in d.conversations)) removeConversations.push(id)
  const projects: Project[] = []
  const removeProjects: string[] = []
  for (const [id, p] of Object.entries(d.projects)) if (envoyes.projects.get(id) !== p) projects.push(p)
  for (const id of envoyes.projects.keys()) if (!(id in d.projects)) removeProjects.push(id)
  const souvenirs: Souvenir[] = []
  const removeSouvenirs: string[] = []
  const locaux = d.souvenirs ?? {}
  for (const [id, x] of Object.entries(locaux)) if (envoyes.souvenirs.get(id) !== x) souvenirs.push(x)
  for (const id of envoyes.souvenirs.keys()) if (!(id in locaux)) removeSouvenirs.push(id)
  const order = JSON.stringify(d.order)
  const reglages = JSON.stringify(d.reglages)

  const body: Record<string, unknown> = {}
  if (conversations.length) body.conversations = conversations
  if (removeConversations.length) body.removeConversations = removeConversations
  if (projects.length) body.projects = projects
  if (removeProjects.length) body.removeProjects = removeProjects
  if (souvenirs.length) body.souvenirs = souvenirs
  if (removeSouvenirs.length) body.removeSouvenirs = removeSouvenirs
  if (order !== envoyes.order) body.order = d.order
  if (reglages !== envoyes.reglages) body.reglages = d.reglages
  if (!Object.keys(body).length) return

  enCours = true
  try {
    await requete('POST', body)
    for (const c of conversations) envoyes.conversations.set(c.id, c)
    for (const id of removeConversations) envoyes.conversations.delete(id)
    for (const p of projects) envoyes.projects.set(p.id, p)
    for (const id of removeProjects) envoyes.projects.delete(id)
    for (const x of souvenirs) envoyes.souvenirs.set(x.id, x)
    for (const id of removeSouvenirs) envoyes.souvenirs.delete(id)
    envoyes.order = order
    envoyes.reglages = reglages
  } catch (e) {
    // Serveur arrêté ou en redémarrage : la page garde tout (IndexedDB), on réessaie avec l'état le plus récent
    console.warn((e as Error).message)
    attente ??= d
    relance = setTimeout(() => void envoyer(), RELANCE_MS)
    return
  } finally {
    enCours = false
  }
  if (attente) void envoyer()
}

const memeContenu = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** La version de la page est-elle plus avancée que celle du disque ? (à égalité : celle de la page) */
const convPlusAvancee = (l: Conversation, s: Conversation) =>
  l.messages.length !== s.messages.length ? l.messages.length > s.messages.length : (l.updatedAt ?? 0) >= (s.updatedAt ?? 0)
const projetPlusRecent = (l: Project, s: Project) => (l.updatedAt ?? 0) >= (s.updatedAt ?? 0)
const souvenirPlusRecent = (l: Souvenir, s: Souvenir) => (l.updatedAt ?? 0) >= (s.updatedAt ?? 0)

/**
 * Fusion page + disque. Retourne le résultat et la liste des objets identiques au disque (déjà « envoyés ») ;
 * le reste (absent du disque, ou plus avancé dans la page) partira au prochain envoi.
 */
function fusionner<T extends { id: string; updatedAt: number }>(
  local: Record<string, T>,
  serveur: T[],
  supprimes: Record<string, number>,
  pageGagne: (l: T, s: T) => boolean,
) {
  const out: Record<string, T> = {}
  const surDisque: T[] = []
  const duServeur = new Map(serveur.map((x) => [x.id, x]))
  for (const id of new Set([...Object.keys(local), ...duServeur.keys()])) {
    const l = local[id]
    const s = duServeur.get(id)
    // Supprimé ailleurs après sa dernière modification ici : il ne revient pas (ni s'il a été supprimé sur l'autre
    // ordinateur depuis la dernière visite de cette page : synchronisation, lib/synchro.ts)
    if (supprimes[id] && (!l || (l.updatedAt ?? 0) <= supprimes[id] || recusDeLAutre?.has(id))) continue
    if (!s) out[id] = l
    else if (!l) {
      out[id] = s
      surDisque.push(s)
    } else if (memeContenu(l, s)) {
      out[id] = l
      surDisque.push(l)
    } else if (!recusDeLAutre?.has(id) && pageGagne(l, s)) out[id] = l
    else {
      out[id] = s
      surDisque.push(s)
    }
  }
  return { out, surDisque }
}

const memesObjets = <T>(a: Record<string, T>, b: Record<string, T>) =>
  Object.keys(a).length === Object.keys(b).length && Object.entries(a).every(([id, x]) => b[id] === x)

/**
 * Première relecture du disque, puis fusion avec la page. Réessaie toutes les 5 s tant que le serveur ne répond pas
 * (la page fonctionne en attendant, avec IndexedDB). `pageVide` : la page n'avait encore rien enregistré (nouvelle
 * adresse, navigateur nettoyé) → elle reprend aussi les réglages du disque.
 */
export async function demarrerSauvegarde(hooks: Hooks, pageVide: boolean): Promise<boolean> {
  let srv: Serveur
  try {
    srv = await requete<Serveur>('GET')
  } catch (e) {
    console.warn((e as Error).message)
    setTimeout(() => void demarrerSauvegarde(hooks, pageVide), RELANCE_MS)
    return false
  }
  dossierDonnees = srv.dossier
  recusDeLAutre = (await arbitreDemarrage?.().catch(() => null)) ?? null
  const local = hooks.lire()
  const conv = fusionner(local.conversations, srv.conversations ?? [], srv.deleted ?? {}, convPlusAvancee)
  const proj = fusionner(local.projects, srv.projects ?? [], srv.deletedProjects ?? {}, projetPlusRecent)
  const souv = fusionner(local.souvenirs ?? {}, srv.souvenirs ?? [], srv.deletedSouvenirs ?? {}, souvenirPlusRecent)

  for (const c of conv.surDisque) envoyes.conversations.set(c.id, c)
  for (const p of proj.surDisque) envoyes.projects.set(p.id, p)
  for (const x of souv.surDisque) envoyes.souvenirs.set(x.id, x)
  envoyes.order = JSON.stringify(srv.order ?? [])
  envoyes.reglages = JSON.stringify(srv.reglages ?? null)

  const patch: Partial<Donnees> = {}
  if (!memesObjets(conv.out, local.conversations)) {
    patch.conversations = conv.out
    // Plus récente en tête, comme la barre latérale (chaque message de l'utilisateur remonte sa conversation)
    patch.order = Object.values(conv.out)
      .sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0))
      .map((c) => c.id)
  }
  if (!memesObjets(proj.out, local.projects)) patch.projects = proj.out
  if (!memesObjets(souv.out, local.souvenirs ?? {})) patch.souvenirs = souv.out
  if (pageVide && srv.reglages) patch.reglages = srv.reglages
  if (Object.keys(patch).length) hooks.appliquer(patch)

  pret = true
  // Ce que la page avait en plus (ou de plus avancé) part tout de suite
  sauvegarderServeur(hooks.lire())
  return true
}

// ---------- synchronisation avec l'autre ordinateur (lib/synchro.ts)

/** Identifiants reçus de l'autre ordinateur depuis la dernière visite de cette page : à la fusion du démarrage, la
 *  version du disque l'emporte pour eux (la page n'avait pas pu les voir). */
let recusDeLAutre: Set<string> | null = null
let arbitreDemarrage: (() => Promise<Set<string> | null>) | null = null
export function definirArbitreDemarrage(fn: () => Promise<Set<string> | null>) {
  arbitreDemarrage = fn
}

/** La première relecture du disque est faite : ce qui est « envoyé » est connu. */
export const sauvegardePrete = () => pret

/** Genre d'objets du store copiés sur le disque (« conversations », « projects », et ceux ajoutés à `envoyes`). */
const enCopie = (genre: string): Map<string, unknown> | null => {
  const m = (envoyes as Record<string, unknown>)[genre]
  return m instanceof Map ? (m as Map<string, unknown>) : null
}
/** Objet reçu de l'autre ordinateur et déjà écrit sur le disque par le serveur : il ne repart pas. */
export function dejaSurDisque(genre: string, o: { id: string }) {
  enCopie(genre)?.set(o.id, o)
}
/** Objet supprimé par l'autre ordinateur (déjà mis à la corbeille par le serveur) : pas de suppression à renvoyer. */
export function retireDuDisque(genre: string, id: string) {
  enCopie(genre)?.delete(id)
}
/** La page a-t-elle modifié cet objet depuis son dernier envoi au disque (modification pas encore partie) ? */
export const modifieDepuisEnvoi = (genre: string, id: string, o: unknown) => enCopie(genre)?.get(id) !== o
