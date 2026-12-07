// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Synchronisation avec le PC jumelé (agent/pc-distant.ts) : ce dont on parle sur le Mac se retrouve sur le PC, et
 * l'inverse (conversations, projets, fichiers joints, et toute collection enregistrée dans agent/synchro-donnees.ts).
 *
 * C'est toujours le Mac qui appelle le PC (le PC ne sait pas joindre le Mac, souvent dehors) : par l'accès distant du PC
 * (même jeton, même certificat épinglé, à la maison, par Internet ou par Tor). Deux tâches, qui ne bloquent jamais
 * l'interface (tout se passe dans le serveur de Lumen, la page ne fait que relire l'état) :
 *  - réception : « quoi de neuf depuis n ? », réponse qui attend jusqu'à 25 s sans nouveauté (le PC répond dès qu'il
 *    change quelque chose) ; puis seuls les éléments changés, et seuls les fichiers joints qui manquent ici ;
 *  - envoi : dès qu'une modification est faite ici (dossier surveillé, petits envois groupés : 1,5 s à la maison, 8 s
 *    loin), et toutes les 30 s ; seuls les éléments différents du dernier accord avec le PC.
 * Accord : pour chaque élément, l'empreinte de la dernière version commune (et son numéro chez le PC) ; une version
 * d'ici différente de l'accord est à envoyer, une version du PC différente de l'accord est à appliquer ; les deux
 * différentes : conflit, la plus récente gagne (horloges comparées après correction de leur écart), l'autre va dans
 * la corbeille de son ordinateur. Hors connexion, rien ne se perd : les changements attendent, et partent au retour.
 * Loin de la maison (Internet, Tor), le débit est bridé (réglable : 256 Ko/s par défaut).
 *
 * Routes de la page (comme agent/distant.ts : connexion locale, en-tête x-lumen-distant) :
 *   GET  /synchro/etat                          état : réglages, PC, dernière synchro, en attente, transfert, erreurs,
 *                                               conflits, appareils qui se synchronisent avec cet ordinateur
 *   POST /synchro/reglages {actif?, maxFichierMo?, debitKoS?}
 *   POST /synchro/maintenant                    « Synchroniser maintenant » (aussi sur le PC : réveille le Mac qui attend)
 *   GET  /synchro/recus?depuis&epoque           versions reçues de l'autre ordinateur depuis n (la page les fusionne)
 *   GET  /synchro/recus/cles?depuis&epoque      leurs seules clés (fusion au démarrage de la page : le disque l'emporte)
 *   POST /synchro/vu {seq, epoque, conflits}    la page a fusionné jusqu'à seq ; ses conflits vont à la corbeille
 *   GET  /synchro/venues                        éléments venus de l'autre ordinateur (petite icône de la barre latérale)
 */
import type { Connect, Plugin } from 'vite'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { createWriteStream, promises as fs } from 'node:fs'
import { createGunzip } from 'node:zlib'
import path from 'node:path'
import { estLocal } from './distant'
import { etatPcSynchro, noterReponsePc, requetePcSynchro } from './pc-distant'
import {
  accuserReception,
  aFichier,
  analyser,
  appliquer,
  changerReglages,
  cheminPartiel,
  collectionDe,
  collections,
  conflitsRecents,
  CORBEILLE,
  DOSSIER_SYNCHRO,
  empreinte,
  etatAppareils,
  evenements,
  finirPartiel,
  garderFichier,
  journal,
  lireCorpsJson,
  lireElement,
  LOT_OCTETS,
  maxFichierOctets,
  noterConflit,
  pageVue,
  PETIT_FICHIER,
  recusDepuis,
  reglages,
  repondre,
  relireOmbres,
  reveiller,
  SHA,
  surveiller,
  taillePartielle,
  texteFichier,
  venues,
  type Journal,
} from './synchro-donnees'

type Obj = Record<string, unknown>

/** Attente d'une réponse « quoi de neuf » sans nouveauté (s). */
const ATTENTE_S = 20
const MAX_REPONSE = 256 * 1024 * 1024
/** Relance après un échec : 2, 4, 8… s, jusqu'à LUMEN_SYNCHRO_RELANCE_MAX_S (60 par défaut). */
const relanceMax = () => (Number(process.env.LUMEN_SYNCHRO_RELANCE_MAX_S) || 60) * 1000

// ---------- accord avec le PC (sur le disque : survit à un redémarrage, à une coupure)

type Base = { h: string | null; s: number }
type Pair = {
  cle: string
  nom: string
  /** Journal du PC : s'il change (PC réinstallé), tout est recomparé (les empreintes de l'accord restent valables). */
  epoque: string | null
  curseur: number
  /** Collections connues ici lors du dernier tour : une de plus, et tout est redemandé. */
  collections: string[]
  bases: Record<string, Base>
  /** Conflits gagnés ici : la version du PC (empreinte) que l'envoi remplace, à mettre dans sa corbeille. */
  remplace: Record<string, string | null>
  derniere: number | null
  recus: number
  envoyes: number
}

const cheminPair = (cle: string) => path.join(DOSSIER_SYNCHRO, `pc-${cle}.json`)

async function lirePair(cle: string, nom: string): Promise<Pair> {
  try {
    const p = JSON.parse(await fs.readFile(cheminPair(cle), 'utf8')) as Partial<Pair>
    if (p.cle === cle && p.bases && typeof p.bases === 'object')
      return {
        cle,
        nom,
        epoque: typeof p.epoque === 'string' ? p.epoque : null,
        curseur: Number.isSafeInteger(p.curseur) ? p.curseur! : 0,
        collections: Array.isArray(p.collections) ? p.collections.map(String) : [],
        bases: p.bases,
        remplace: p.remplace && typeof p.remplace === 'object' ? p.remplace : {},
        derniere: typeof p.derniere === 'number' ? p.derniere : null,
        recus: Number(p.recus) || 0,
        envoyes: Number(p.envoyes) || 0,
      }
  } catch {
    /* premier tour avec ce PC */
  }
  return { cle, nom, epoque: null, curseur: 0, collections: [], bases: {}, remplace: {}, derniere: null, recus: 0, envoyes: 0 }
}

let ecriturePair: Promise<void> = Promise.resolve()
function sauverPair(p: Pair) {
  const contenu = JSON.stringify(p)
  ecriturePair = ecriturePair
    .then(async () => {
      await fs.mkdir(DOSSIER_SYNCHRO, { recursive: true, mode: 0o700 })
      const tmp = `${cheminPair(p.cle)}.${process.pid}.tmp`
      await fs.writeFile(tmp, contenu, { mode: 0o600 })
      await fs.rename(tmp, cheminPair(p.cle))
    })
    .catch((e: Error) => console.error('[Lumen] synchronisation : accord avec le PC non écrit :', e.message))
  return ecriturePair
}

// ---------- état du client (gardé d'un rechargement de Vite à l'autre : les anciennes tâches s'arrêtent)

type EtatClient = 'arrete' | 'synchro' | 'a-jour' | 'hors-ligne' | 'erreur' | 'permission' | 'revoque' | 'ancien'
type Client = {
  generation: number
  pair: Pair | null
  etat: EtatClient
  erreur: string | null
  permission: boolean | null
  permissionVue: number
  voie: 'maison' | 'internet' | 'tor' | null
  transfert: { sens: 'envoi' | 'reception'; octets: number; total: number } | null
  attenteEnvoi: number
  attenteReception: number
  /** Fichiers joints restés sur leur ordinateur (plus gros que la limite) : leurs empreintes. */
  trop: Set<string>
  /** Horloge du PC moins celle d'ici (ms), et la mesure retenue (délai réseau, heure). */
  decalage: number
  mesureHorloge: { delai: number; quand: number } | null
  premierPull: boolean
  pullForce: boolean
  attentePull: AbortController | null
  reveilEnvoi: (() => void) | null
  minuterieEnvoi: ReturnType<typeof setTimeout> | null
  verrou: Promise<unknown>
  echecs: number
  surLocal: (() => void) | null
}
const C = ((globalThis as Obj).__lumenSynchroClient ??= {
  generation: 0,
  pair: null,
  etat: 'arrete',
  erreur: null,
  permission: null,
  permissionVue: 0,
  voie: null,
  transfert: null,
  attenteEnvoi: 0,
  attenteReception: 0,
  trop: new Set<string>(),
  decalage: 0,
  mesureHorloge: null,
  premierPull: false,
  pullForce: false,
  attentePull: null,
  reveilEnvoi: null,
  minuterieEnvoi: null,
  verrou: Promise.resolve(),
  echecs: 0,
  surLocal: null,
}) as Client

/** Une seule application à la fois (réception, envoi) : l'accord ne change pas sous les pieds de l'autre. */
function enFile<T>(fn: () => Promise<T>): Promise<T> {
  const p = C.verrou.then(fn, fn)
  C.verrou = p.catch(() => undefined)
  return p
}

function dormir(ms: number, gen?: number): Promise<void> {
  return new Promise((r) => {
    const t = setTimeout(r, ms)
    t.unref?.()
    if (gen !== undefined && gen !== C.generation) {
      clearTimeout(t)
      r()
    }
  })
}

class ErreurSynchro extends Error {
  etat: EtatClient
  constructor(message: string, etat: EtatClient) {
    super(message)
    this.etat = etat
  }
}

/** Prêt à synchroniser : activé ici, un PC jumelé, accès pas retiré. Charge l'accord avec ce PC. */
async function preparer(): Promise<boolean> {
  const r = await reglages()
  if (!r.actif) {
    C.etat = 'arrete'
    return false
  }
  const pc = await etatPcSynchro()
  if (!pc) {
    C.pair = null
    C.etat = 'arrete'
    return false
  }
  if (pc.revoque) {
    C.etat = 'revoque'
    C.erreur = 'Le PC a retiré l’accès de cet ordinateur : jumelez-le à nouveau (Réglages → PC distant).'
    return false
  }
  if (!C.pair || C.pair.cle !== pc.cle) {
    C.pair = await lirePair(pc.cle, pc.nom)
    C.premierPull = false
    C.permission = null
  }
  C.pair.nom = pc.nom
  const noms = collections()
    .map((c) => c.nom)
    .sort()
  if (JSON.stringify(noms) !== JSON.stringify(C.pair.collections)) {
    C.pair.collections = noms
    C.pair.curseur = 0
  }
  return true
}

async function noterVoie() {
  const pc = await etatPcSynchro()
  if (pc?.connexion.etat === 'ok') C.voie = pc.connexion.tor ? 'tor' : pc.connexion.internet ? 'internet' : 'maison'
}

/** Délai d'une requête : plus long par Tor, et après un échec (la cascade des adresses peut alors finir par l'adresse
 *  .onion du PC : jusqu'à une minute rien que pour la joindre). */
const delaiRequete = () => (C.voie === 'tor' || C.etat === 'hors-ligne' ? 240_000 : C.voie === 'internet' ? 120_000 : 60_000)

/** Loin de la maison : attend ce qu'il faut pour ne pas dépasser le débit réglé. */
async function brider(octets: number, debut: number) {
  if (C.voie !== 'internet' && C.voie !== 'tor') return
  const r = await reglages()
  const reste = (octets / (r.debitKoS * 1024)) * 1000 - (Date.now() - debut)
  if (reste > 5) await dormir(reste)
}

async function lireTout(rep: IncomingMessage, max: number): Promise<Buffer> {
  const flux = /^\s*gzip\s*$/i.test(String(rep.headers['content-encoding'] ?? '')) ? rep.pipe(createGunzip()) : rep
  const morceaux: Buffer[] = []
  let n = 0
  for await (const c of flux as AsyncIterable<Buffer>) {
    n += c.length
    if (n > max) {
      rep.destroy()
      throw new Error('Réponse du PC trop volumineuse.')
    }
    morceaux.push(c)
  }
  return Buffer.concat(morceaux)
}

type Rep = { statut: number; json: Obj; octets: number }

/** Requête au PC (JSON, ou octets bruts pour une tranche de fichier joint), réponse JSON. */
async function demander(methode: string, chemin: string, corps?: unknown, o: { signal?: AbortSignal; delai?: number } = {}): Promise<Rep> {
  const ctl = new AbortController()
  const minuterie = setTimeout(() => ctl.abort(), o.delai ?? delaiRequete())
  const lier = () => ctl.abort()
  o.signal?.addEventListener('abort', lier, { once: true })
  if (o.signal?.aborted) ctl.abort()
  const debut = Date.now()
  try {
    const rep = await requetePcSynchro(methode, chemin, corps, { signal: ctl.signal, entetes: { 'x-lumen-gzip': '1' } })
    await noterVoie()
    const brut = await lireTout(rep, MAX_REPONSE)
    let json: Obj
    try {
      const v = JSON.parse(brut.toString('utf8')) as unknown
      json = v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {}
    } catch {
      json = { error: 'Réponse illisible du PC.' }
    }
    const statut = rep.statusCode ?? 502
    if (statut === 401) noterReponsePc(statut, json)
    noterHorloge(json, debut, Date.now())
    const envoye = Buffer.isBuffer(corps) ? corps.length : corps === undefined ? 0 : JSON.stringify(corps).length
    return { statut, json, octets: brut.length + envoye }
  } finally {
    clearTimeout(minuterie)
    o.signal?.removeEventListener('abort', lier)
  }
}

/**
 * Écart des horloges (formule de NTP) : arrivée et réponse chez le PC, envoi et réception ici. Le délai réseau seul
 * (traitement et attente exclus) borne l'erreur : on garde la mesure au plus petit délai (renouvelée toutes les 10 min).
 * Un écart plus petit qu'une seconde, ou que l'incertitude, compte pour nul : deux horloges réglées à l'heure d'Internet
 * ne diffèrent que de quelques millisecondes, et une mesure bruitée ne doit pas décider d'un conflit.
 */
function noterHorloge(json: Obj, envoi: number, reception: number) {
  const { arrivee, maintenant } = json
  if (typeof arrivee !== 'number' || typeof maintenant !== 'number' || maintenant < arrivee) return
  const delai = reception - envoi - (maintenant - arrivee)
  if (delai < 0 || delai > 5000) return
  const m = C.mesureHorloge
  if (m && delai > m.delai && Date.now() - m.quand < 600_000) return
  C.mesureHorloge = { delai, quand: Date.now() }
  const ecart = (arrivee - envoi + (maintenant - reception)) / 2
  C.decalage = Math.abs(ecart) <= Math.max(1000, delai) ? 0 : Math.round(ecart)
}

/** Statut d'une réponse du PC : permission, accès retiré, PC sans synchronisation, autre erreur. */
function verifier(r: Rep): void {
  if (r.statut === 200) {
    C.permission = true
    return
  }
  const message = String(r.json.error ?? `Erreur ${r.statut} du PC.`)
  if (r.statut === 403 && r.json.permission === 'synchro') {
    C.permission = false
    C.permissionVue = Date.now()
    throw new ErreurSynchro('Le PC ne donne pas encore à cet ordinateur la permission de synchroniser : sur le PC, Réglages → Accès depuis le téléphone → « Synchroniser les conversations et fichiers » sous le nom de ce Mac.', 'permission')
  }
  if (r.statut === 401) throw new ErreurSynchro(message, 'revoque')
  if (r.statut === 404 && /Route inconnue/.test(message)) throw new ErreurSynchro('Le PC ne sait pas encore synchroniser : mettez Lumen à jour sur le PC.', 'ancien')
  throw new ErreurSynchro(message, 'erreur')
}

// ---------- réception : ce qui a changé sur le PC

type Distant = { k: string; h: string | null; m: number; s: number }
const distantDe = (x: unknown): Distant | null => {
  const o = x as Obj | null
  if (!o || typeof o !== 'object' || !collectionDe(o.k)) return null
  const h = o.h === null ? null : typeof o.h === 'string' && SHA.test(o.h) ? o.h : undefined
  const m = Number(o.m)
  const s = Number(o.s)
  if (h === undefined || !Number.isFinite(m) || !Number.isSafeInteger(s)) return null
  return { k: o.k as string, h, m, s }
}

type Decision = 'rien' | { supprimer: boolean; perdante: boolean }

/** Que faire d'une version du PC, au vu de celle d'ici et du dernier accord. */
async function decider(R: Distant, j: Journal, p: Pair): Promise<Decision> {
  const base = p.bases[R.k]
  if (base && R.s <= base.s) return 'rien' // déjà vue (ou plus ancienne que notre dernier envoi accepté)
  const L = j.elements[R.k]
  const hl = L ? L.h : undefined
  if (hl === R.h || (hl === undefined && R.h === null)) {
    p.bases[R.k] = { h: R.h, s: R.s }
    delete p.remplace[R.k]
    return 'rien'
  }
  if (base && base.h === R.h) {
    base.s = R.s // inchangée chez le PC : c'est la version d'ici qui partira
    return 'rien'
  }
  const ici = hl !== undefined && (!base || hl !== base.h)
  if (!ici) return { supprimer: R.h === null, perdante: false }
  // Conflit : modifié des deux côtés depuis le dernier accord. La plus récente gagne (horloges recalées)
  const mR = R.m - C.decalage
  const distantGagne = mR > L!.m || (mR === L!.m && String(R.h) > String(hl))
  if (!distantGagne) {
    if (!(R.k in p.remplace) || p.remplace[R.k] !== R.h) {
      const ce = collectionDe(R.k)!
      const lu = hl === null ? null : await lireElement(ce.c, ce.id)
      noterConflit({ cle: R.k, titre: String(lu?.objet.title ?? lu?.objet.name ?? ce.id).slice(0, 80), gagnant: 'ici', corbeille: null })
    }
    p.remplace[R.k] = R.h // l'envoi remplacera la version du PC (qui ira dans sa corbeille)
    return 'rien'
  }
  return { supprimer: R.h === null, perdante: hl !== null && R.h !== null }
}

/** Fichiers joints cités par un élément du PC : ceux qui manquent ici sont reçus (petits par lots, gros en flux avec
 *  reprise). Trop gros (réglage) ou absents du PC : l'élément garde leur marque. */
async function recevoirFichiers(liste: unknown): Promise<string[]> {
  const fichiers = (Array.isArray(liste) ? (liste as Obj[]) : []).filter((f) => f && typeof f.sha === 'string' && SHA.test(f.sha) && Number.isSafeInteger(f.octets)) as { sha: string; octets: number }[]
  const max = await maxFichierOctets()
  const petits: string[] = []
  const gros: { sha: string; octets: number }[] = []
  for (const f of fichiers) {
    if (await aFichier(f.sha)) continue
    if (f.octets > max) {
      C.trop.add(f.sha)
      continue
    }
    if (f.octets <= PETIT_FICHIER) petits.push(f.sha)
    else gros.push(f)
  }
  for (let i = 0; i < petits.length; ) {
    let lot = petits.slice(i, i + 200)
    while (lot.length) {
      const debut = Date.now()
      const r = await demander('POST', '/v1/synchro/fichiers/lire', { fichiers: lot })
      verifier(r)
      for (const [sha, t] of Object.entries((r.json.fichiers ?? {}) as Obj)) if (typeof t === 'string') await garderFichier(sha, t)
      await brider(r.octets, debut)
      lot = Array.isArray(r.json.suite) ? (r.json.suite as string[]).filter((x) => SHA.test(x)) : []
    }
    i += 200
  }
  for (const f of gros) await telecharger(f.sha, f.octets)
  return fichiers.map((f) => f.sha)
}

/** Gros fichier joint du PC : en flux, à la suite de ce qui est déjà arrivé (reprise après une coupure). */
async function telecharger(sha: string, total: number): Promise<void> {
  let recu = await taillePartielle(sha)
  if (recu > total) {
    await fs.rm(cheminPartiel(sha), { force: true })
    recu = 0
  }
  C.transfert = { sens: 'reception', octets: recu, total }
  try {
    if (recu < total) {
      const ctl = new AbortController()
      let inactif = setTimeout(() => ctl.abort(), 60_000)
      const rep = await requetePcSynchro('GET', `/v1/synchro/fichier?sha=${sha}`, undefined, { signal: ctl.signal, entetes: recu ? { Range: `bytes=${recu}-` } : {} })
      await noterVoie()
      if (rep.statusCode === 404) {
        rep.resume()
        clearTimeout(inactif)
        return // plus chez le PC : l'élément garde sa marque
      }
      if (rep.statusCode !== 200 && rep.statusCode !== 206 && rep.statusCode !== 416) {
        const t = (await lireTout(rep, 1 << 20)).toString('utf8')
        clearTimeout(inactif)
        let message = `Erreur ${rep.statusCode} du PC.`
        try {
          message = String((JSON.parse(t) as Obj).error ?? message)
        } catch {
          /* corps illisible */
        }
        throw new ErreurSynchro(message, 'erreur')
      }
      if (rep.statusCode === 416) rep.resume()
      else {
        await fs.mkdir(path.dirname(cheminPartiel(sha)), { recursive: true, mode: 0o700 })
        // 200 alors qu'une suite était demandée : le PC renvoie tout, on repart de zéro
        if (rep.statusCode === 200) recu = 0
        const ws = createWriteStream(cheminPartiel(sha), { flags: recu ? 'a' : 'w', mode: 0o600 })
        const debut = Date.now()
        let n = 0
        try {
          for await (const c of rep as AsyncIterable<Buffer>) {
            n += c.length
            C.transfert.octets = recu + n
            clearTimeout(inactif)
            inactif = setTimeout(() => ctl.abort(), 60_000)
            if (!ws.write(c)) await new Promise<void>((r) => ws.once('drain', () => r()))
            await brider(n, debut)
          }
        } finally {
          clearTimeout(inactif)
          // ce qui est arrivé reste sur le disque : la prochaine fois, on reprend de là
          await new Promise<void>((r) => ws.end(() => r()))
        }
      }
    }
    if (!(await finirPartiel(sha, total))) throw new ErreurSynchro('Fichier joint incomplet ou altéré en route : il sera repris.', 'erreur')
  } finally {
    C.transfert = null
  }
}

/** Applique une version du PC ; une erreur du disque d'ici (ou une collection que cette version ne garde pas) ne
 *  bloque que cet élément : il est revu au tour suivant (`reportes`), les autres passent. */
async function appliquerDistant(p: Pair, R: Distant, contenu: Obj | undefined, perdante: boolean, reportes: number[], fichiers: string[] = []) {
  const ce = collectionDe(R.k)!
  try {
    await appliquer({ c: ce.c, id: ce.id, h: R.h, m: Math.round(R.m - C.decalage), ext: contenu, fichiers, origine: p.nom, perdante })
  } catch (e) {
    C.erreur = (e as Error).message
    reportes.push(R.s)
    return
  }
  p.bases[R.k] = { h: R.h, s: R.s }
  delete p.remplace[R.k]
  p.recus++
}

async function traiterChangements(j: Obj): Promise<boolean> {
  const p = C.pair!
  const epoque = typeof j.epoque === 'string' ? j.epoque : ''
  if (!epoque || !Number.isSafeInteger(j.seq)) throw new ErreurSynchro('Réponse du PC illisible.', 'erreur')
  if (p.epoque !== epoque) {
    // Journal du PC recommencé : tout est recomparé (empreintes), les numéros ne valent plus
    for (const b of Object.values(p.bases)) b.s = 0
    p.epoque = epoque
    p.curseur = 0
  }
  await analyser(0)
  let jl = await journal()
  const aLire: string[] = []
  const reportes: number[] = []
  for (const x of Array.isArray(j.elements) ? j.elements : []) {
    const R = distantDe(x)
    if (!R) continue
    const d = await decider(R, jl, p)
    if (d === 'rien') continue
    if (d.supprimer) await appliquerDistant(p, R, undefined, d.perdante, reportes)
    else aLire.push(R.k)
  }
  C.attenteReception = aLire.length
  // Contenus, par lots (seuls les éléments changés), puis leurs fichiers joints manquants
  for (let i = 0; i < aLire.length; i += 100) {
    let cles = aLire.slice(i, i + 100)
    while (cles.length) {
      const debut = Date.now()
      const r = await demander('POST', '/v1/synchro/elements', { cles })
      verifier(r)
      await brider(r.octets, debut)
      jl = await journal()
      for (const x of Array.isArray(r.json.elements) ? (r.json.elements as Obj[]) : []) {
        if (x?.indisponible || x?.inconnu) {
          const s = (j.elements as Obj[]).find((y) => y?.k === x.k)?.s
          if (typeof s === 'number') reportes.push(s)
          continue
        }
        const R = distantDe(x)
        if (!R) continue
        const d = await decider(R, jl, p)
        if (d === 'rien') continue
        if (R.h === null) {
          await appliquerDistant(p, R, undefined, d.perdante, reportes)
          continue
        }
        const contenu = x.contenu as Obj
        const ce = collectionDe(R.k)!
        if (!contenu || typeof contenu !== 'object' || contenu.id !== ce.id || empreinte(JSON.stringify(contenu)) !== R.h) throw new ErreurSynchro('Élément altéré en route (empreinte différente).', 'erreur')
        const fichiers = await recevoirFichiers(x.fichiers)
        await appliquerDistant(p, R, contenu, d.perdante, reportes, fichiers)
        C.attenteReception = Math.max(0, C.attenteReception - 1)
      }
      cles = Array.isArray(r.json.suite) ? (r.json.suite as string[]) : []
    }
  }
  C.attenteReception = reportes.length
  p.curseur = reportes.length ? Math.max(p.curseur, Math.min(...reportes) - 1) : (j.seq as number)
  p.derniere = Date.now()
  void sauverPair(p)
  return j.suite === true
}

/** Une demande « quoi de neuf » (attendre : secondes d'attente sans nouveauté), puis son application. */
async function tirer(attendre: number, signal?: AbortSignal): Promise<boolean> {
  const p = C.pair!
  const r = await demander('POST', '/v1/synchro/changements', { epoque: p.epoque, depuis: p.curseur, attendre }, { signal, delai: attendre * 1000 + delaiRequete() })
  verifier(r)
  return enFile(() => traiterChangements(r.json))
}

// ---------- envoi : ce qui a changé ici

type Envoi = { k: string; h: string | null; m: number; base?: string | null; aRemplace: boolean; remplace?: string | null; contenu?: Obj; fichiers: { sha: string; octets: number }[]; taille: number }

function candidats(j: Journal, p: Pair): [string, Journal['elements'][string]][] {
  return Object.entries(j.elements)
    .filter(([k, e]) => {
      if (!collectionDe(k)) return false
      if (k in p.remplace) return true
      const base = p.bases[k]
      return base ? base.h !== e.h : e.h !== null
    })
    .sort((a, b) => a[1].s - b[1].s)
}

/** Gros fichier joint vers le PC, par tranches ; reprend à ce que le PC a déjà reçu. */
async function televerser(sha: string, total: number, recu: number): Promise<'ok' | 'trop' | 'absent'> {
  const t = await texteFichier(sha)
  if (t === null) return 'absent'
  const octets = Buffer.from(t, 'utf8')
  if (octets.length !== total) return 'absent'
  const r0 = await reglages()
  // Une tranche : 4 Mo à la maison ; loin, 20 s au débit réglé (entre 64 Ko et 2 Mo)
  const tranche = C.voie === 'internet' || C.voie === 'tor' ? Math.min(2 << 20, Math.max(64 << 10, r0.debitKoS * 1024 * 20)) : 4 << 20
  let pos = Math.min(Math.max(0, recu), total)
  let essais = 0
  C.transfert = { sens: 'envoi', octets: pos, total }
  try {
    while (pos < total) {
      const fin = Math.min(total, pos + tranche)
      const debut = Date.now()
      const r = await demander('PUT', `/v1/synchro/fichier?sha=${sha}&debut=${pos}&total=${total}`, octets.subarray(pos, fin))
      if (r.statut === 413) return 'trop'
      if (r.statut === 409 || r.statut === 422) {
        if (++essais > 5) throw new ErreurSynchro('Fichier joint refusé par le PC (reprise impossible).', 'erreur')
        if (r.json.occupe) await dormir(2000)
        pos = Number(r.json.recu) || 0
        continue
      }
      verifier(r)
      await brider(fin - pos, debut)
      if (r.json.complet === true) return 'ok'
      pos = Number(r.json.recu) || fin
      C.transfert.octets = pos
    }
    return 'ok'
  } finally {
    C.transfert = null
  }
}

async function envoyerLot(p: Pair, lot: Envoi[]) {
  const max = await maxFichierOctets()
  const tous = new Map<string, number>()
  for (const el of lot) for (const f of el.fichiers) tous.set(f.sha, f.octets)
  const absents = new Set<string>()
  for (const [sha, n] of tous) if (n > max) absents.add(sha)
  for (const sha of absents) C.trop.add(sha)
  const aVerifier = [...tous.keys()].filter((sha) => !absents.has(sha))
  if (aVerifier.length) {
    const r = await demander('POST', '/v1/synchro/manquants', { fichiers: aVerifier })
    verifier(r)
    const manquants = (Array.isArray(r.json.manquants) ? (r.json.manquants as Obj[]) : []).filter((m) => typeof m.sha === 'string' && tous.has(m.sha))
    // petits : par lots de 8 Mo
    let paquet: Record<string, string> = {}
    let taille = 0
    const partir = async () => {
      if (!taille) return
      const debut = Date.now()
      const r2 = await demander('POST', '/v1/synchro/fichiers', { fichiers: paquet })
      verifier(r2)
      for (const sha of Array.isArray(r2.json.refuses) ? (r2.json.refuses as string[]) : []) absents.add(sha)
      await brider(r2.octets, debut)
      paquet = {}
      taille = 0
    }
    for (const m of manquants) {
      const sha = m.sha as string
      const octets = tous.get(sha)!
      if (octets > PETIT_FICHIER) continue
      const t = await texteFichier(sha)
      if (t === null) {
        absents.add(sha)
        continue
      }
      paquet[sha] = t
      taille += octets
      if (taille >= LOT_OCTETS) await partir()
    }
    await partir()
    // gros : en flux, avec reprise
    for (const m of manquants) {
      const sha = m.sha as string
      const octets = tous.get(sha)!
      if (octets <= PETIT_FICHIER) continue
      const e = await televerser(sha, octets, Number(m.recu) || 0)
      if (e !== 'ok') {
        absents.add(sha)
        if (e === 'trop') C.trop.add(sha)
      }
    }
  }
  const debut = Date.now()
  const r = await demander('POST', '/v1/synchro/envoyer', {
    elements: lot.map((el) => ({
      k: el.k,
      h: el.h,
      m: Math.round(el.m + C.decalage),
      ...(el.base !== undefined ? { base: el.base } : {}),
      ...(el.aRemplace ? { remplace: el.remplace ?? null } : {}),
      ...(el.contenu ? { contenu: el.contenu } : {}),
      fichiers: el.fichiers.map((f) => f.sha),
      absents: el.fichiers.filter((f) => absents.has(f.sha)).map((f) => f.sha),
    })),
  })
  verifier(r)
  await brider(r.octets, debut)
  for (const x of Array.isArray(r.json.resultats) ? (r.json.resultats as Obj[]) : []) {
    const el = lot.find((e) => e.k === x?.k)
    if (!el) continue
    if (x.etat === 'ok') {
      p.bases[el.k] = { h: el.h, s: Number(x.s) || 0 }
      delete p.remplace[el.k]
      p.envoyes++
    } else if (x.etat === 'refuse') {
      // Modifié sur le PC plus récemment : sa version arrivera par la réception (et celle d'ici ira à la corbeille)
      C.pullForce = true
      C.attentePull?.abort()
    } else if (x.etat === 'invalide') C.erreur = `Élément refusé par le PC : ${el.k}`
    else if (x.etat === 'erreur') C.erreur = `Le PC n’a pas pu garder ${el.k} : ${String(x.error ?? '')}`
  }
  void sauverPair(p)
}

async function pousser(): Promise<void> {
  const p = C.pair!
  await analyser(0)
  const j = await journal()
  const liste = candidats(j, p)
  C.attenteEnvoi = liste.length
  let lot: Envoi[] = []
  let taille = 0
  for (const [k, e] of liste) {
    const ce = collectionDe(k)!
    const base = p.bases[k]
    const commun = { k, ...(base ? { base: base.h } : {}), aRemplace: k in p.remplace, remplace: p.remplace[k] }
    let el: Envoi
    if (e.h === null) el = { ...commun, h: null, m: e.m, fichiers: [], taille: 200 }
    else {
      const lu = await lireElement(ce.c, ce.id)
      if (!lu) continue // disparu entre-temps : la prochaine analyse le notera
      el = { ...commun, h: lu.h, m: lu.h === e.h ? e.m : Date.now(), contenu: lu.ext, fichiers: [...lu.fichiers].map(([sha, t]) => ({ sha, octets: Buffer.byteLength(t) })), taille: lu.json.length }
    }
    lot.push(el)
    taille += el.taille
    if (lot.length >= 100 || taille >= LOT_OCTETS) {
      await envoyerLot(p, lot)
      lot = []
      taille = 0
    }
  }
  if (lot.length) await envoyerLot(p, lot)
  C.attenteEnvoi = candidats(await journal(), p).length
}

// ---------- les deux tâches

function reussite() {
  C.echecs = 0
  // une erreur d'un élément reporté reste affichée tant qu'il attend
  if (!C.attenteReception) C.erreur = null
  C.etat = C.attenteEnvoi || C.attenteReception ? 'synchro' : 'a-jour'
  if (C.pair) C.pair.derniere = Date.now()
}

function echec(e: unknown) {
  C.echecs++
  const err = e as Error & { code?: string; etat?: EtatClient }
  C.erreur = err.message
  if (err instanceof ErreurSynchro) C.etat = err.etat
  else if (err.code === 'injoignable' || err.code === 'delai' || err.code === 'reseau' || err.code === 'aucun' || err.name === 'AbortError') C.etat = 'hors-ligne'
  else if (err.code === 'revoque') C.etat = 'revoque'
  else C.etat = 'erreur'
}

const relance = () => Math.min(relanceMax(), 2000 * 2 ** Math.min(10, Math.max(0, C.echecs - 1)))

/** Attente après un échec, écourtée dès qu'une autre requête au PC réussit (l'interface relit ses modèles chargés
 *  toutes les 4 s) : au retour du réseau, la synchronisation repart sans attendre la fin de la pause. */
async function attendreRetour(ms: number, gen: number) {
  const debut = Date.now()
  while (Date.now() - debut < ms && gen === C.generation) {
    await dormir(Math.min(1000, ms - (Date.now() - debut)))
    const pc = await etatPcSynchro().catch(() => null)
    if (pc?.connexion.etat === 'ok' && pc.connexion.quand > debut) return
  }
}

async function boucleReception(gen: number) {
  while (gen === C.generation) {
    if (!(await preparer().catch(() => false))) {
      await dormir(3000, gen)
      continue
    }
    if (C.etat === 'permission' && Date.now() - C.permissionVue < 30_000) {
      await dormir(3000, gen)
      continue
    }
    const attendre = C.premierPull && !C.pullForce && C.echecs === 0 ? ATTENTE_S : 0
    C.pullForce = false
    const ctl = new AbortController()
    C.attentePull = ctl
    try {
      if (!C.premierPull) C.etat = 'synchro'
      const suite = await tirer(attendre, ctl.signal)
      if (gen !== C.generation) return
      if (!C.premierPull) {
        C.premierPull = true
        signalerEnvoi(0)
      }
      reussite()
      if (suite) C.pullForce = true
    } catch (e) {
      if (gen !== C.generation) return
      if (ctl.signal.aborted && C.pullForce) continue // réveillée (« Synchroniser maintenant », envoi refusé)
      echec(e)
      await attendreRetour(relance(), gen)
    } finally {
      if (C.attentePull === ctl) C.attentePull = null
    }
  }
}

function signalerEnvoi(delai: number) {
  if (C.minuterieEnvoi) clearTimeout(C.minuterieEnvoi)
  C.minuterieEnvoi = setTimeout(() => {
    C.minuterieEnvoi = null
    C.reveilEnvoi?.()
  }, delai)
  C.minuterieEnvoi.unref?.()
}

async function boucleEnvoi(gen: number) {
  while (gen === C.generation) {
    await new Promise<void>((r) => {
      const t = setTimeout(r, 30_000)
      t.unref?.()
      C.reveilEnvoi = () => {
        clearTimeout(t)
        r()
      }
    })
    if (gen !== C.generation) return
    if (!C.premierPull || !(await preparer().catch(() => false)) || C.permission === false) continue
    try {
      await enFile(() => pousser())
      reussite()
    } catch (e) {
      if (gen !== C.generation) return
      echec(e)
      await attendreRetour(relance(), gen)
      signalerEnvoi(0)
    }
  }
}

/** Démarre (ou redémarre, après un rechargement de Vite) les tâches ; elles restent en veille sans PC ou réglage. */
export function demarrerClient() {
  C.generation++
  C.attentePull?.abort()
  C.reveilEnvoi?.()
  C.pair = null
  C.premierPull = false
  if (C.surLocal) evenements.off('local', C.surLocal)
  // Modification faite ici : petits envois groupés (1,5 s à la maison, 8 s loin)
  C.surLocal = () => signalerEnvoi(C.voie === 'internet' || C.voie === 'tor' ? 8000 : 1500)
  evenements.on('local', C.surLocal)
  surveiller()
  void relireOmbres().catch(() => undefined)
  const gen = C.generation
  void boucleReception(gen)
  void boucleEnvoi(gen)
}

/** « Synchroniser maintenant » : réveille les ordinateurs qui attendent celui-ci (côté PC), et fait un tour complet
 *  avec le PC jumelé (côté Mac). */
export async function synchroniserMaintenant(): Promise<void> {
  await reveiller()
  if (!(await preparer())) return
  C.echecs = 0
  C.permissionVue = 0
  C.pullForce = true
  C.attentePull?.abort()
  try {
    let suite = true
    for (let k = 0; suite && k < 20; k++) suite = await tirer(0)
    C.premierPull = true
    await enFile(() => pousser())
    reussite()
  } catch (e) {
    echec(e)
  }
}

// ---------- page

async function vue() {
  const r = await reglages()
  const j = await journal()
  const pc = await etatPcSynchro().catch(() => null)
  let recus = 0
  let venuesV = 0
  for (const e of Object.values(j.elements)) {
    if (e.r === 1 && e.s > recus) recus = e.s
    if (e.v) venuesV += e.s
  }
  return {
    reglages: r,
    client: {
      jumele: !!pc,
      pc: pc?.nom ?? null,
      actif: r.actif,
      etat: r.actif ? (pc ? C.etat : 'arrete') : 'arrete',
      erreur: C.erreur,
      permission: C.permission,
      voie: C.voie,
      derniere: C.pair?.derniere ?? null,
      attente: { envoi: C.attenteEnvoi, reception: C.attenteReception },
      transfert: C.transfert,
      trop: C.trop.size,
      recus: C.pair?.recus ?? 0,
      envoyes: C.pair?.envoyes ?? 0,
    },
    serveur: { appareils: etatAppareils() },
    conflits: conflitsRecents(),
    recus: { epoque: j.epoque, seq: recus },
    venues: venuesV,
    corbeille: CORBEILLE,
  }
}

const envoyerJson = (res: ServerResponse, statut: number, d: unknown) => repondre(res, statut, d, false)

async function recus(q: URLSearchParams, clesSeules: boolean) {
  const j = await journal()
  const depuis = q.get('epoque') === j.epoque ? Math.max(0, Number(q.get('depuis')) || 0) : 0
  const liste = recusDepuis(j, depuis)
  const objets: Record<string, Obj[]> = {}
  const supprimes: Record<string, string[]> = {}
  const cles: Record<string, string[]> = {}
  let taille = 0
  let seq = depuis
  let suite = false
  for (const [k, e] of liste) {
    const ce = collectionDe(k)!
    if (clesSeules) {
      ;(cles[ce.c.nom] ??= []).push(ce.id)
      continue
    }
    if (taille > 48 * 1024 * 1024) {
      suite = true
      break
    }
    if (e.h === null) (supprimes[ce.c.nom] ??= []).push(ce.id)
    else {
      const t = await fs.readFile(path.join(ce.c.dossier, `${ce.id}.json`), 'utf8').catch(() => null)
      if (t === null) continue
      try {
        ;(objets[ce.c.nom] ??= []).push(JSON.parse(t) as Obj)
        taille += t.length
      } catch {
        continue
      }
    }
    seq = e.s
  }
  if (!suite) seq = Math.max(seq, j.seq)
  return clesSeules ? { epoque: j.epoque, seq: j.seq, cles } : { epoque: j.epoque, seq, suite, objets, supprimes }
}

async function routePage(req: Connect.IncomingMessage, res: ServerResponse) {
  if (!estLocal(req)) return envoyerJson(res, 403, { error: 'Réservé à la page de Lumen sur cet ordinateur.' })
  const [route, qs] = (req.url ?? '/').split('?')
  const q = new URLSearchParams(qs ?? '')
  // la page de Lumen elle-même (lib/synchro.ts) : elle est ouverte, une version reçue attend qu'elle l'ait vue
  if (req.headers['x-lumen-page'] === '1') pageVue()
  try {
    if (req.method === 'GET') {
      if (route === '/etat') return envoyerJson(res, 200, await vue())
      if (route === '/recus') return envoyerJson(res, 200, await recus(q, false))
      if (route === '/recus/cles') return envoyerJson(res, 200, await recus(q, true))
      if (route === '/venues') return envoyerJson(res, 200, await venues())
      return envoyerJson(res, 404, { error: 'Introuvable' })
    }
    if (req.method !== 'POST') return envoyerJson(res, 405, { error: 'Méthode non prise en charge' })
    const b = await lireCorpsJson(req, 1024 * 1024)
    if (route === '/vu') {
      const j = await journal()
      if (b.epoque === j.epoque && Number.isSafeInteger(b.seq)) {
        const conflits = Array.isArray(b.conflits) ? b.conflits.filter((k): k is string => typeof k === 'string' && !!collectionDe(k)).slice(0, 5000) : []
        await accuserReception(b.seq as number, conflits)
      }
      return envoyerJson(res, 200, { ok: true })
    }
    if (route === '/reglages') {
      const avant = (await reglages()).actif
      const r = await changerReglages({
        ...(typeof b.actif === 'boolean' ? { actif: b.actif } : {}),
        ...(typeof b.maxFichierMo === 'number' ? { maxFichierMo: b.maxFichierMo } : {}),
        ...(typeof b.debitKoS === 'number' ? { debitKoS: b.debitKoS } : {}),
      })
      if (r.actif !== avant) {
        C.echecs = 0
        C.erreur = null
        C.pullForce = true
        C.attentePull?.abort()
        if (!r.actif) C.etat = 'arrete'
      }
      return envoyerJson(res, 200, await vue())
    }
    if (route === '/maintenant') {
      await Promise.race([synchroniserMaintenant(), dormir(20_000)])
      return envoyerJson(res, 200, await vue())
    }
    return envoyerJson(res, 404, { error: 'Introuvable' })
  } catch (e) {
    return envoyerJson(res, (e as { statut?: number }).statut ?? 500, { error: (e as Error).message })
  }
}

type ServeurVite = { middlewares: Connect.Server }

/** Monte la synchronisation dans le serveur de Lumen (dev et preview) : routes de la page sous /synchro, tâches avec
 *  le PC jumelé (en veille tant qu'elle n'est pas activée). */
export function synchro(): Plugin {
  const monter = (server: ServeurVite) => {
    server.middlewares.use('/synchro', (req, res) => void routePage(req, res))
    demarrerClient()
  }
  return {
    name: 'lumen-synchro',
    configureServer: (s) => monter(s),
    configurePreviewServer: (s) => monter(s),
  }
}
