// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Recherche web et lecture de pages SANS compte, depuis le pont local (Node). Remplace l'API web d'Ollama (/api/me,
 * /api/experimental/web_search et web_fetch), qui demandait un compte ollama.com : docs/multiplateforme.md, § 6
 * (lignes 12 à 14), § 7 et lot B3.
 *
 * rechercher(question, options) : la chaîne par défaut, sans compte ni clé, interrogée en parallèle (10 s au plus) :
 *  1. Mwmbl (https://api.mwmbl.org/api/v2/search/) : index libre (AGPL-3.0) mais petit. Sans clé : 1 requête par
 *     seconde, 1 000 par mois et par adresse IP. Lumen tient son propre compteur (~/.lumen/web.json, remis à zéro le
 *     1er du mois, comme chez Mwmbl) et le dit clairement quand la limite est atteinte ;
 *  2. Wikipédia dans la langue de la question (l'autre langue seulement si elle donne moins de 3 résultats), avec les
 *     extraits de la recherche, et Wikidata (descriptions courtes). Wikimedia limite les rafales : une requête toutes
 *     les 250 ms au plus, et un 429 met Wikipédia et Wikidata de côté ensemble ;
 *  3. selon l'intention de la question :
 *       météo                                 → Open-Meteo ;
 *       lieu, adresse, horaires d'ouverture   → Nominatim d'OpenStreetMap (1 requête par seconde) ;
 *       code                                  → Stack Exchange (300 requêtes par jour sans clé) ;
 *       technique, logiciels                  → Hacker News (Algolia) et GitHub (10 recherches par minute sans jeton) ;
 *       sciences                              → OpenAlex et arXiv (1 requête toutes les 3 s).
 *  Avec une clé (Réglages → Recherche Internet, ou LUMEN_BRAVE_CLE, LUMEN_MARGINALIA_CLE, LUMEN_MWMBL_CLE) : Brave
 *  Search, Marginalia, et Mwmbl avec clé (2 000 par mois). Sans clé, Brave et Marginalia ne sont jamais appelés.
 *  Les résultats sont fusionnés à tour de rôle (la source propre à l'intention d'abord), sans doublons ; ceux qui ne
 *  partagent aucun mot avec la question sont écartés.
 *
 * lirePage(url) : la page est téléchargée ICI, puis on en tire le titre, le texte principal (extracteur maison, à la
 * façon de Readability : ni menus, ni en-tête, ni pied de page, ni barre latérale, ni bandeau de cookies, ni script)
 * et les liens. Limites : 5 Mo (après décompression), 15 s en tout, HTML ou texte, 5 redirections. Le modèle en lit un
 * passage de ≈ 6 000 caractères (coupé entre deux blocs, blocs de code gardés entiers, entre ``` ```), avec les liens
 * de ce passage, puis la suite à la demande (start, et les sections suivantes avec leur start) ; l'interface montre le
 * texte entier (`complet`). La page lue reste 10 min en mémoire pour ses passages suivants.
 * Refusé, à chaque saut (redirections et <meta refresh> compris) : autre chose que http(s), identifiants dans
 * l'adresse, ports réservés (< 1024 sauf 80 et 443), noms locaux (sans point, .local, .localhost, .internal, .lan,
 * .home.arpa…), et toute adresse IP qui n'est pas publique : locales, privées, partagées (100.64/10), lien local,
 * documentation, multicast, réservées, et les IPv4 cachées dans une IPv6 (::ffff:, NAT64, 6to4, Teredo). Le nom est
 * résolu UNE fois, TOUTES ses adresses doivent être publiques, et la connexion part vers l'adresse vérifiée
 * (épinglée) : un DNS qui change de réponse entre la vérification et la connexion (« DNS rebinding ») ne passe pas.
 *
 * Politesse : User-Agent « Lumen/1.0 (assistant local) », sans e-mail ni donnée personnelle ; cadence et quotas de
 * chaque service respectés ; résultats gardés 10 min. Aucune requête vers DuckDuckGo (seuls les hôtes de HOTES sont
 * appelés), et aucun contournement d'une protection anti-robots : un refus (403, 429, défi anti-robots) est rapporté
 * tel quel, jamais réessayé autrement.
 *
 * Routes du pont (routeWeb ; agent/bridge.ts vérifie le jeton avant l'appel) :
 *   POST /agent/web/search   {"query", "max_results"?, "ville"?}   → {ok, output, resultats, notes, sources, intentions…}
 *   POST /agent/web/fetch    {"url", "start"?, "vue"?}             → {ok, output, complet?, suite, url, titre, texte, liens…}
 *                                                                     ou {ok: false, raison, output}
 *   GET  /agent/web/reglages                                       → {cles: {brave, marginalia, mwmbl: booléens}, mwmbl: {mois, utilisees, limite}}
 *   POST /agent/web/reglages {"cles": {"brave": "…" | null, …}}    → idem ; les clés restent dans ~/.lumen/web.json (lu et
 *                                                                     écrit par l'utilisateur seul) et ne sont jamais renvoyées
 *   POST /agent/web/view     {"url", "defiler"?}                   → hors de routeWeb : la page VUE dans un navigateur sans
 *                                                                     interface (capture et texte visible), agent/navigateur.ts,
 *                                                                     avec les mêmes garde-fous, appliqués par son mandataire
 *                                                                     filtrant (agent/mandataire.ts)
 * Réglages (variables d'environnement ; les tests s'en servent) : LUMEN_ETAT_DIR (dossier de web.json, ~/.lumen),
 * LUMEN_BRAVE_CLE, LUMEN_MARGINALIA_CLE, LUMEN_MWMBL_CLE.
 * Tests hors ligne et banc réel de 20 questions : scripts/test-web.mjs.
 */
import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Readable } from 'node:stream'
import { lookup } from 'node:dns/promises'
import { promises as fs } from 'node:fs'
import http from 'node:http'
import https from 'node:https'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import zlib from 'node:zlib'
import { enteteSource, ficheTechnique } from './technique'

type Obj = Record<string, unknown>

const UA = 'Lumen/1.0 (assistant local)'
/**
 * Limites de lirePage. sortie : caractères de texte par passage lu par le modèle (≈ 1 500 jetons ; avant : 12 000 d'un
 * bloc) ; bloc : un bloc de code (ou le premier bloc du passage) qui dépasse est gardé entier jusque-là ; affichage : ce
 * que montre l'interface (texte entier jusque-là) ; liens : liens donnés au modèle par passage ; liensAffiches : par
 * l'interface.
 */
export const LIMITES = { octets: 5 * 1024 * 1024, delaiMs: 15_000, redirections: 5, sortie: 6000, bloc: 12_000, affichage: 40_000, liens: 15, liensAffiches: 50 }
const DELAI_RECHERCHE_MS = 10_000
const DELAI_SOURCE_MS = 8_000
const GARDE_CACHE_MS = 10 * 60_000

export type Source =
  | 'mwmbl'
  | 'wikipedia-fr'
  | 'wikipedia-en'
  | 'wikidata'
  | 'open-meteo'
  | 'nominatim'
  | 'openalex'
  | 'arxiv'
  | 'hackernews'
  | 'stackexchange'
  | 'github'
  | 'brave'
  | 'marginalia'

export type Intention = 'meteo' | 'lieu' | 'code' | 'technique' | 'science' | 'actualite' | 'prix' | 'sport'

export type Resultat = { titre: string; url: string; extrait: string; source: Source; date?: string }

/** Clés facultatives : sans elles, Brave et Marginalia ne sont jamais appelés, et Mwmbl reste à 1 000 par mois. */
export type Cles = { brave?: string; marginalia?: string; mwmbl?: string }

export type OptionsRecherche = {
  /** Nombre de résultats (1 à 10, 5 par défaut). */
  max?: number
  /** Seulement ces sources (le banc s'en sert) ; sinon la chaîne par défaut, selon l'intention. */
  sources?: Source[]
  /** Ville de l'utilisateur : la météo d'une question sans lieu. */
  ville?: string
  /** Clés à utiliser ; sinon celles de ~/.lumen/web.json et des variables d'environnement. */
  cles?: Cles
  /** Temps accordé à toutes les sources ensemble (10 s). */
  delaiMs?: number
  signal?: AbortSignal
  /** Tests : fausses réponses (et pas de cache). */
  fetch?: typeof fetch
}

export type ReponseRecherche = {
  ok: boolean
  question: string
  /** Mots-clés envoyés aux sources. */
  requete: string
  intentions: Intention[]
  resultats: Resultat[]
  /** Ce que chaque source interrogée a rendu, avant fusion (le banc compare les chaînes avec). */
  parSource: Partial<Record<Source, Resultat[]>>
  /** Sources qui ont donné au moins un résultat (noms lisibles). */
  sources: string[]
  /** Limites atteintes, sources injoignables ou mises de côté. */
  notes: string[]
  /** Le texte que lit le modèle. */
  output: string
}

export const NOMS: Record<Source, string> = {
  mwmbl: 'Mwmbl',
  'wikipedia-fr': 'Wikipédia (fr)',
  'wikipedia-en': 'Wikipédia (en)',
  wikidata: 'Wikidata',
  'open-meteo': 'Open-Meteo',
  nominatim: 'OpenStreetMap',
  openalex: 'OpenAlex',
  arxiv: 'arXiv',
  hackernews: 'Hacker News',
  stackexchange: 'Stack Overflow',
  github: 'GitHub',
  brave: 'Brave Search',
  marginalia: 'Marginalia',
}

/** Les seuls hôtes que la recherche appelle (aucun autre, DuckDuckGo compris). */
export const HOTES = new Set([
  'api.mwmbl.org',
  'fr.wikipedia.org',
  'en.wikipedia.org',
  'www.wikidata.org',
  'geocoding-api.open-meteo.com',
  'api.open-meteo.com',
  'nominatim.openstreetmap.org',
  'api.openalex.org',
  'export.arxiv.org',
  'hn.algolia.com',
  'api.stackexchange.com',
  'api.github.com',
  'api.search.brave.com',
  'api2.marginalia-search.com',
])

// ---------- petits outils

const plier = (s: string) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase()
const espaces = (s: string) => s.replace(/\s+/g, ' ').trim()
const couper = (s: string, n: number) => (s.length > n ? `${s.slice(0, n).trimEnd()}…` : s)
const nombre = (n: number) => n.toLocaleString('fr-FR')
const developper = (p: string) => (p === '~' || p.startsWith('~/') ? path.join(os.homedir(), p.slice(1)) : p)

const ENTITES: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', shy: '', zwnj: '', zwj: '', thinsp: ' ', ensp: ' ', emsp: ' ',
  eacute: 'é', egrave: 'è', ecirc: 'ê', euml: 'ë', agrave: 'à', aacute: 'á', acirc: 'â', auml: 'ä', ccedil: 'ç', icirc: 'î',
  iuml: 'ï', iacute: 'í', ocirc: 'ô', ouml: 'ö', oacute: 'ó', ugrave: 'ù', ucirc: 'û', uuml: 'ü', uacute: 'ú', yuml: 'ÿ',
  ntilde: 'ñ', oelig: 'œ', aelig: 'æ', szlig: 'ß', Eacute: 'É', Egrave: 'È', Ecirc: 'Ê', Agrave: 'À', Ccedil: 'Ç', Ocirc: 'Ô',
  OElig: 'Œ', hellip: '…', mdash: '—', ndash: '–', laquo: '«', raquo: '»', lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”',
  sbquo: '‚', bdquo: '„', copy: '©', reg: '®', trade: '™', deg: '°', euro: '€', pound: '£', yen: '¥', cent: '¢', middot: '·',
  bull: '•', times: '×', divide: '÷', plusmn: '±', sect: '§', para: '¶', micro: 'µ', frac12: '½', frac14: '¼', frac34: '¾',
  sup2: '²', sup3: '³', larr: '←', rarr: '→', uarr: '↑', darr: '↓', harr: '↔', le: '≤', ge: '≥', ne: '≠', minus: '−', prime: '′',
}

/** Décode les entités HTML (&eacute;, &#233;, &#xE9;). Le point-virgule est exigé : « ?a=1&para=2 » reste intact. */
export function decoderEntites(s: string): string {
  if (!s.includes('&')) return s
  return s.replace(/&(#[xX][0-9a-fA-F]{1,6}|#\d{1,7}|[a-zA-Z][a-zA-Z0-9]{1,31});/g, (m, e: string) => {
    if (e[0] === '#') {
      const code = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10)
      return code > 0 && code < 0x110000 && !(code >= 0xd800 && code <= 0xdfff) ? String.fromCodePoint(code) : '�'
    }
    return ENTITES[e] ?? ENTITES[e.toLowerCase()] ?? m
  })
}

/** Texte d'un extrait HTML (balises retirées, entités décodées). */
const sansBalises = (h: string) => espaces(decoderEntites(h.replace(/<[^>]*>/g, '')))

function attendre(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason)
    const t = setTimeout(() => {
      signal?.removeEventListener('abort', annuler)
      resolve()
    }, ms)
    const annuler = () => {
      clearTimeout(t)
      reject(signal?.reason)
    }
    signal?.addEventListener('abort', annuler, { once: true })
  })
}

/** Course entre une promesse et un signal : une fausse réponse (tests) qui ignore le signal ne bloque pas le délai. */
function avant<T>(p: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason)
  return new Promise<T>((resolve, reject) => {
    const annuler = () => reject(signal.reason)
    signal.addEventListener('abort', annuler, { once: true })
    p.then(
      (v) => {
        signal.removeEventListener('abort', annuler)
        resolve(v)
      },
      (e) => {
        signal.removeEventListener('abort', annuler)
        reject(e)
      },
    )
  })
}

// ---------- état gardé sur disque (~/.lumen/web.json) : clés facultatives et compteurs de quotas

type Etat = { cles?: Cles; compteurs?: Record<string, number> }

const fichierEtat = () => path.join(developper(process.env.LUMEN_ETAT_DIR || path.join(os.homedir(), '.lumen')), 'web.json')
let memo: { fichier: string; etat: Etat } | null = null
let ecriture: Promise<void> = Promise.resolve()

async function lireEtat(): Promise<Etat> {
  const fichier = fichierEtat()
  if (memo?.fichier === fichier) return memo.etat
  let etat: Etat = {}
  try {
    const v = JSON.parse(await fs.readFile(fichier, 'utf8')) as unknown
    if (v && typeof v === 'object' && !Array.isArray(v)) etat = v as Etat
  } catch {
    /* absent ou illisible : on repart de zéro */
  }
  memo = { fichier, etat }
  return etat
}

/** Écrit l'état (fichier temporaire puis renommage, lisible par l'utilisateur seul), une écriture à la fois. */
function ecrireEtat(etat: Etat): Promise<void> {
  const fichier = fichierEtat()
  ecriture = ecriture.then(async () => {
    try {
      await fs.mkdir(path.dirname(fichier), { recursive: true })
      const tmp = `${fichier}.${process.pid}.tmp`
      await fs.writeFile(tmp, JSON.stringify(etat, null, 2), { mode: 0o600 })
      await fs.rename(tmp, fichier)
    } catch {
      /* disque en lecture seule : les compteurs restent en mémoire */
    }
  })
  return ecriture
}

const moisUTC = (t = Date.now()) => new Date(t).toISOString().slice(0, 7)
const jourUTC = (t = Date.now()) => new Date(t).toISOString().slice(0, 10)

async function compteur(cle: string): Promise<number> {
  return (await lireEtat()).compteurs?.[cle] ?? 0
}

/** Change un compteur (et oublie ceux des mois et jours passés). */
async function fixerCompteur(cle: string, valeur: (n: number) => number): Promise<number> {
  const etat = await lireEtat()
  const garder = new Set([moisUTC(), jourUTC()])
  const compteurs: Record<string, number> = {}
  for (const [k, v] of Object.entries(etat.compteurs ?? {})) if (garder.has(k.slice(k.indexOf(':') + 1))) compteurs[k] = v
  compteurs[cle] = valeur(compteurs[cle] ?? 0)
  etat.compteurs = compteurs
  await ecrireEtat(etat)
  return compteurs[cle]
}

const CLE_VALIDE = /^[\x21-\x7e]{8,200}$/

function clesEnregistrees(etat: Etat): Cles {
  const choisir = (a: unknown, b: string | undefined) => {
    const v = typeof a === 'string' && a ? a : (b ?? '')
    return CLE_VALIDE.test(v) ? v : undefined
  }
  return {
    brave: choisir(etat.cles?.brave, process.env.LUMEN_BRAVE_CLE),
    marginalia: choisir(etat.cles?.marginalia, process.env.LUMEN_MARGINALIA_CLE),
    mwmbl: choisir(etat.cles?.mwmbl, process.env.LUMEN_MWMBL_CLE),
  }
}

/** Ce que la section « Recherche Internet » des Réglages affiche : quelles clés sont là (jamais leur valeur), et le quota de Mwmbl. */
export async function reglagesWeb() {
  const etat = await lireEtat()
  const cles = clesEnregistrees(etat)
  return {
    cles: { brave: !!cles.brave, marginalia: !!cles.marginalia, mwmbl: !!cles.mwmbl },
    mwmbl: { mois: moisUTC(), utilisees: etat.compteurs?.[`mwmbl:${moisUTC()}`] ?? 0, limite: cles.mwmbl ? 2000 : 1000 },
  }
}

/** Enregistre ou retire des clés : {"brave": "…"} l'ajoute, {"brave": null} ou "" la retire. */
export async function enregistrerCles(nouvelles: Obj): Promise<void> {
  const etat = await lireEtat()
  const cles: Cles = { ...etat.cles }
  for (const k of ['brave', 'marginalia', 'mwmbl'] as const) {
    if (!(k in nouvelles)) continue
    const v = nouvelles[k]
    if (v === null || v === '') delete cles[k]
    else if (typeof v === 'string' && CLE_VALIDE.test(v.trim())) cles[k] = v.trim()
    else throw Object.assign(new Error(`Clé ${k} invalide : 8 à 200 caractères visibles, sans espace.`), { status: 400 })
  }
  etat.cles = cles
  await ecrireEtat(etat)
}

// ---------- cadence et pauses par service

/** Heure de départ permise suivante, par service : les requêtes partent espacées de « pas » ms, dans l'ordre. */
const prochains = new Map<string, number>()
async function tour(service: string, pas: number, signal: AbortSignal): Promise<void> {
  const maintenant = Date.now()
  const depart = Math.max(maintenant, prochains.get(service) ?? 0)
  prochains.set(service, depart + pas)
  if (depart > maintenant) await attendre(depart - maintenant, signal)
}

/** Service qui a demandé de ralentir (429, « backoff », quota horaire) : laissé de côté jusqu'à l'heure dite. */
const pauses = new Map<Source, { jusqua: number; raison: string }>()
const pause = (s: Source, ms: number, raison: string) => pauses.set(s, { jusqua: Date.now() + ms, raison })

const cache = new Map<string, { t: number; r: Resultat[] }>()

/** Source mise de côté (quota, clé absente, refus du service) : le message va dans les notes, tel quel. */
class Refus extends Error {}

// ---------- la question : mots-clés, langue, intention

const VIDES = new Set(
  (
    "a à afin ai aie ait alors après au aucun aucune aujourd'hui auquel aussi autre autres aux avant avec avez avoir avons ayant " +
    'c ça ce ceci cela celle celles celui ces cet cette ceux chaque chez ci combien comme comment d dans de des dois doit donc dont du ' +
    "duquel elle elles en encore es est et étaient était été être eu eux fait faire fais faut il ils j je jusqu l la laquelle le lequel " +
    'les lesquels leur leurs lui m ma mais me même mes moi mon n ne ni nos notre nous on ont ou où par parce pas peu peut peux près ' +
    'peuvent plus pour pourquoi pouvez pourrais pourriez qu quand que quel quelle quelles quels qui quoi s sa sans se sera seront ' +
    'ses si son sont sous suis sur t ta te tes toi ton tous tout toute toutes très tu un une va vais vas vers voici voilà vont vos ' +
    'votre vous y dis dites donne donnez montre montrez trouve trouvez cherche cherchez sais savez connais connaissez explique ' +
    'expliquez merci svp stp dire parler parle savoir gagné gagne gagner remporté remporte remporter ' +
    'an and are as at be been but by can could did do does for from had has have how i if in into is it its me my of on or our ' +
    'please should so than that the their them then there these they this to was we were what when where which who whom why will ' +
    'with would you your tell show find give'
  ).split(/\s+/).map(plier),
)

const ELISION = /^(l|d|j|m|n|s|t|c|qu|jusqu|lorsqu|puisqu|quoiqu)'/i
const PONCTUATION = /^[«»"“”„()[\]{}<>!?;:,.…'*]+|[«»"“”„()[\]{}<>!?;:,.…'*]+$/g

/** Mots-clés d'une question en langage courant : sans mots vides ni formules (« peux-tu », « qu'est-ce que »). */
export function motsCles(question: string): string[] {
  const sortie: string[] = []
  const vus = new Set<string>()
  for (let t of question.replace(/[’`´]/g, "'").split(/\s+/)) {
    t = t.replace(PONCTUATION, '').replace(ELISION, '').replace(PONCTUATION, '')
    if (!t) continue
    // « peux-tu », « est-ce », « dis-moi », « a-t-il » : le verbe seul
    const tiret = t.match(/^(.+?)-(?:t-)?(tu|vous|moi|toi|il|elle|ils|elles|on|ce|je|nous|lui|leur)$/i)
    if (tiret) t = tiret[1]
    const p = plier(t)
    if (VIDES.has(p) || vus.has(p)) continue
    vus.add(p)
    sortie.push(t)
  }
  return sortie
}

const FR = new Set(['le', 'la', 'les', 'des', 'du', 'un', 'une', 'est', 'quel', 'quelle', 'quels', 'quelles', 'comment', 'pourquoi', 'ou', 'combien', 'de', 'et', 'au', 'aux', 'pour', 'sur', 'avec', 'dans', 'qui', 'que', 'meteo', 'prix', 'horaires'])
const EN = new Set(['the', 'is', 'are', 'what', 'how', 'why', 'where', 'which', 'of', 'and', 'to', 'in', 'for', 'with', 'on', 'does', 'do', 'who', 'weather', 'price'])

export function langueDe(question: string): 'fr' | 'en' {
  let fr = /[àâçéèêëîïôûùüÿœ]/i.test(question) ? 1 : 0
  let en = 0
  for (const m of plier(question).split(/[^a-z]+/)) {
    if (FR.has(m)) fr++
    if (EN.has(m)) en++
  }
  return en > fr ? 'en' : 'fr'
}

const INTENTIONS: [Intention, RegExp][] = [
  ['meteo', /\b(meteo|quel temps|temps (qu.il )?(fait|fera|prevu)|il (va )?pleuv\w*|pluie|neige|neiger|temperatures?|canicule|orages?|weather|forecast|raining|snowing)\b/],
  ['lieu', /\b(horaires?|heures? d.ouverture|ouvert|ouverte|ouvre|ferme|fermeture|adresse|ou se trouve|ou est situee?|situee?|pres d[eu]|a proximite|autour d[eu]|itineraire|pharmacie|mairie|prefecture|boulangerie|restaurant|piscine|musee|hopital|cinema|supermarche|bureau de poste|opening hours|address|nearby|near me|where is)\b/],
  ['code', /\b(erreur|error|exception|traceback|stack ?trace|bug|python|javascript|typescript|java|rust|golang|kotlin|swift|php|ruby|sql|bash|shell|regex|npm|pip|docker|git|commit|compil\w*|fonction|function|variable|undefined|nonetype|typeerror|segfault|let|const|async|await|css|react|node\.?js)\b|(^|\s)(c\+\+|c#)(\s|$)|\w\(\)|=>|::/],
  ['technique', /\b(logiciel|logiciels|version|versions|mise a jour|release|linux|windows|macos|android|framework|bibliotheque|library|open.source|github|depot|repository|llm|gpu|nvidia|programmation|developpeur|developer|hacker news|node\.?js|python|rust|javascript|typescript|docker|kubernetes)\b/],
  ['science', /\b(etudes?|articles? scientifiques?|publications? scientifiques?|these|recherches? scientifiques?|scientifiques?|chercheurs?|papers?|study|studies|arxiv|doi|preprints?|meta.analyse|peer.review)\b/],
  ['actualite', /\b(actualites?|actus?|aujourd.hui|hier|cette semaine|ce matin|ce soir|dernieres? (nouvelles|infos?|informations)|recemment|en ce moment|actuellement|news|latest|today|yesterday|breaking)\b/],
  ['prix', /\b(prix|cout|coute|coutent|tarifs?|cours (du|de la|de l)|combien (coute|vaut)|price|cost)\b/],
  ['sport', /\b(match|score|ligue \d|ligue des champions|championnat|coupe du monde|classement|tour de france|formule 1|nba|nfl|jeux olympiques|football|rugby|tennis|roland.garros|wimbledon|vainqueur)\b/],
]

export function intentionsDe(question: string): Intention[] {
  const p = plier(question)
  return INTENTIONS.filter(([, re]) => re.test(p)).map(([i]) => i)
}

/** Les sources propres à chaque intention, dans l'ordre où elles passent devant les autres. */
const SPECIALISEES: Partial<Record<Intention, Source[]>> = {
  meteo: ['open-meteo'],
  lieu: ['nominatim'],
  code: ['stackexchange'],
  technique: ['hackernews', 'github'],
  science: ['openalex', 'arxiv'],
}

/** Mots qui disent l'intention plutôt que le sujet : retirés des requêtes des sources spécialisées. */
const MOTS_METEO = /^(meteo|temps|fera|fait|prevu|pluie|pleuvoir|pleut|neige|neiger|temperature|temperatures|previsions?|demain|soir|matin|semaine|week-?end|aujourd'hui|weather|forecast|tomorrow|today)$/
const MOTS_LIEU = /^(horaires?|heures?|ouverture|ouvert|ouverte|ouvre|fermeture|ferme|fermee|adresse|trouve|situe|situee|pres|proche|proximite|autour|garde|telephone|numero|itineraire|acces|hours|opening|open|address|near|nearby|close|closes|where)$/
const MOTS_GENERIQUES = /^(actualites?|actus?|dernieres?|derniers?|nouvelles|infos?|informations?|recentes?|recemment|actuellement|moment|semaine|cette|aujourd'hui|hier|prix|cout|coute|coutent|tarifs?|cours|combien|classement|saison|resultats?|score|news|latest|today|price)$/

/** Quelques mots techniques traduits : Stack Overflow, GitHub, Hacker News et arXiv sont en anglais. */
const EXPRESSIONS: [RegExp, string][] = [
  [/\b(mise|mettre) a jour\b/g, 'update'],
  [/\bligne de commande\b/g, 'command line'],
  [/\bbase de donnees\b/g, 'database'],
  [/\bmot de passe\b/g, 'password'],
  [/\bapprentissage automatique\b/g, 'machine learning'],
  [/\bintelligence artificielle\b/g, 'artificial intelligence'],
  [/\breseaux? de neurones\b/g, 'neural network'],
  [/\bsans perdre\b/g, 'without losing'],
]
const GLOSSAIRE: Record<string, string> = {
  annuler: 'undo', defaire: 'undo', supprimer: 'delete', effacer: 'delete', retirer: 'remove', ajouter: 'add', creer: 'create',
  installer: 'install', desinstaller: 'uninstall', renommer: 'rename', fusionner: 'merge', copier: 'copy', deplacer: 'move',
  afficher: 'show', lister: 'list', trier: 'sort', convertir: 'convert', lire: 'read', ecrire: 'write', ouvrir: 'open',
  fermer: 'close', lancer: 'run', executer: 'run', demarrer: 'start', arreter: 'stop', comparer: 'compare', entre: 'between',
  difference: 'difference', perdre: 'lose', modifications: 'changes', changements: 'changes', fichier: 'file', fichiers: 'files',
  dossier: 'directory', repertoire: 'directory', chaine: 'string', tableau: 'array', liste: 'list', boucle: 'loop',
  fonction: 'function', classe: 'class', objet: 'object', erreur: 'error', dernier: 'last', derniere: 'latest', nouvelle: 'new',
  nouveau: 'new', utiliser: 'use', marche: 'works', fonctionne: 'works', probleme: 'problem', branche: 'branch',
  depot: 'repository', serveur: 'server', memoire: 'memory', telecharger: 'download', envoyer: 'send', recuperer: 'get',
  obtenir: 'get', nombre: 'number', entier: 'integer', etude: 'study', etudes: 'studies', recherche: 'research', reseau: 'network',
  modele: 'model', modeles: 'models', langage: 'language', logiciel: 'software', bibliotheque: 'library', mise: '', jour: '',
}
function enAnglais(question: string): string {
  let p = plier(question)
  for (const [re, en] of EXPRESSIONS) p = p.replace(re, en)
  return motsCles(p)
    .map((m) => (m in GLOSSAIRE ? GLOSSAIRE[m] : m))
    .filter(Boolean)
    .join(' ')
}

/** Lieu nommé dans la question (« Météo à Strasbourg demain » → Strasbourg) ; à défaut, les mots qui restent. */
export function lieuDe(question: string): string {
  const candidats = [...question.matchAll(/\p{Lu}[\p{L}'’.-]*(?:[ -](?:(?:de|du|des|la|le|les|en|sur|sous|lès|lez)[ -])?\p{Lu}[\p{L}'’.-]*)*/gu)]
    .map((m) => m[0].replace(/['’.-]+$/, ''))
    .filter((c) => {
      const p = plier(c.split(/[ -]/)[0])
      return !VIDES.has(p) && !MOTS_METEO.test(p) && !MOTS_LIEU.test(p) && !INTENTIONS.some(([, re]) => re.test(p))
    })
  if (candidats.length) return candidats[candidats.length - 1]
  return motsCles(question)
    .filter((m) => !MOTS_METEO.test(plier(m)) && !MOTS_LIEU.test(plier(m)))
    .join(' ')
}

// ---------- appels aux services

type Ctx = {
  question: string
  mots: string[]
  requete: string
  anglais: string
  langue: 'fr' | 'en'
  intentions: Intention[]
  max: number
  ville: string
  cles: Cles
  fetch: typeof fetch
  signal: AbortSignal
  notes: string[]
  /** Réponses attendues de chaque source (Wikipédia dans la seconde langue attend celle de la première). */
  encours: Partial<Record<Source, Promise<Resultat[]>>>
}

const noter = (ctx: Ctx, n: string) => {
  if (!ctx.notes.includes(n)) ctx.notes.push(n)
}

async function appeler(ctx: Ctx, url: string, entetes: Record<string, string> = {}): Promise<Response> {
  const u = new URL(url)
  if (!HOTES.has(u.hostname)) throw new Error(`hôte non prévu (${u.hostname})`)
  const r = await ctx.fetch(u.href, {
    headers: { 'User-Agent': UA, Accept: 'application/json', 'Accept-Language': ctx.langue === 'fr' ? 'fr,en;q=0.8' : 'en,fr;q=0.8', ...entetes },
    signal: AbortSignal.any([ctx.signal, AbortSignal.timeout(DELAI_SOURCE_MS)]),
  })
  if (r.url && !HOTES.has(new URL(r.url).hostname)) throw new Error(`redirigé vers un hôte non prévu (${new URL(r.url).hostname})`)
  return r
}

const WIKIMEDIA: Source[] = ['wikipedia-fr', 'wikipedia-en', 'wikidata']

/**
 * Corps JSON d'une réponse ; 429/503 : le service est mis en pause (Retry-After s'il est donné, sinon une minute ;
 * Wikipédia et Wikidata ensemble, c'est le même serveur) ; 403 : refus, rapporté tel quel.
 */
async function lireJson<T>(r: Response, s: Source): Promise<T> {
  if (r.status === 429 || r.status === 503) {
    const ra = Number(r.headers.get('retry-after'))
    const ms = ra > 0 ? Math.min(ra, 600) * 1000 : 60_000
    const nom = WIKIMEDIA.includes(s) ? 'Wikimedia (Wikipédia et Wikidata)' : NOMS[s]
    for (const x of WIKIMEDIA.includes(s) ? WIKIMEDIA : [s]) pause(x, ms, `${nom} a demandé de ralentir (${r.status})`)
    throw new Refus(`${nom} demande de ralentir (${r.status}) : source mise de côté ${Math.round(ms / 1000)} s.`)
  }
  if (r.status === 403) throw new Refus(`${NOMS[s]} refuse la requête (403) : Lumen n'insiste pas.`)
  if (!r.ok) throw new Error(`réponse ${r.status}`)
  return (await r.json()) as T
}

const enc = encodeURIComponent

// Mwmbl : index libre, sans clé 1 requête par seconde et 1 000 par mois et par adresse IP (2 000 avec une clé gratuite)
function messageLimiteMwmbl(limite: number, avecCle: boolean): string {
  const d = new Date()
  const suivant = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1))
  const mois = suivant.toLocaleDateString('fr-FR', { month: 'long', timeZone: 'UTC' })
  return (
    `Mwmbl : la limite ${avecCle ? 'de la clé' : 'gratuite sans clé'} de ${nombre(limite)} recherches par mois est atteinte ` +
    `(compteur de Lumen ; remise à zéro le 1er ${mois}). La recherche continue avec Wikipédia et les sources spécialisées` +
    (avecCle ? '.' : ' ; pour plus de résultats web, ajoutez une clé (Mwmbl gratuite : 2 000 par mois, ou Brave) dans Réglages → Recherche Internet.')
  )
}

async function mwmbl(ctx: Ctx): Promise<Resultat[]> {
  const cle = ctx.cles.mwmbl
  const limite = cle ? 2000 : 1000
  const compte = `mwmbl:${moisUTC()}`
  if ((await compteur(compte)) >= limite) throw new Refus(messageLimiteMwmbl(limite, !!cle))
  await tour('mwmbl', cle ? 250 : 1000, ctx.signal)
  // Comptée dès qu'elle part, comme chez Mwmbl
  const n = await fixerCompteur(compte, (x) => x + 1)
  if (n >= limite * 0.9) noter(ctx, `Mwmbl : ${nombre(n)} recherches sur ${nombre(limite)} utilisées ce mois-ci.`)
  const q = ctx.intentions.includes('code') ? ctx.anglais || ctx.requete : ctx.requete
  const r = await appeler(ctx, `https://api.mwmbl.org/api/v2/search/?q=${enc(q)}`, cle ? { 'X-API-Key': cle } : {})
  if (r.status === 429) {
    const texte = await r.text().catch(() => '')
    if (/monthly|quota/i.test(texte)) {
      await fixerCompteur(compte, () => limite)
      throw new Refus(messageLimiteMwmbl(limite, !!cle))
    }
    pause('mwmbl', 60_000, 'Mwmbl a demandé de ralentir (429)')
    throw new Refus('Mwmbl demande de ralentir (429) : source mise de côté une minute.')
  }
  if (r.status === 401) throw new Refus('Mwmbl : clé refusée (401) ; vérifiez-la dans Réglages → Recherche Internet.')
  const j = await lireJson<{ results?: { url?: string; title?: string; content?: string }[]; monthly_usage?: number | null }>(r, 'mwmbl')
  if (cle && typeof j.monthly_usage === 'number') await fixerCompteur(compte, () => j.monthly_usage as number)
  return (j.results ?? [])
    .filter((x) => x.url && x.title)
    .slice(0, ctx.max)
    .map((x) => ({ titre: sansBalises(x.title ?? ''), url: String(x.url), extrait: sansBalises(x.content ?? ''), source: 'mwmbl' as const }))
}

/** Requête raccourcie : sans les mots d'intention, sinon les noms propres et les nombres seulement. */
function requeteReduite(ctx: Ctx): string {
  const sansIntention = ctx.mots.filter((m) => !MOTS_GENERIQUES.test(plier(m)) && !MOTS_METEO.test(plier(m)) && !MOTS_LIEU.test(plier(m)))
  const r = sansIntention.join(' ')
  if (r && r !== ctx.requete) return r
  return ctx.mots.filter((m) => /^\p{Lu}|\d/u.test(m)).join(' ')
}

// Wikipédia : recherche plein texte (tous les mots exigés), avec l'extrait où ils apparaissent. Les introductions
// (prop=extracts) coûtent 3 à 4 s par requête au serveur : le modèle lit l'article avec web_fetch s'il en a besoin.
// Wikimedia limite les rafales (429) : une requête toutes les 250 ms au plus, pour Wikipédia et Wikidata ensemble.
async function wikipedia(ctx: Ctx, langue: 'fr' | 'en'): Promise<Resultat[]> {
  const source = `wikipedia-${langue}` as const
  // Seconde langue : seulement si la première a donné moins de 3 résultats (moitié moins de requêtes à Wikimedia)
  const premiere = ctx.encours[`wikipedia-${ctx.langue}`]
  if (langue !== ctx.langue && premiere && (await premiere).length >= 3) return []
  const essais = [...new Set([ctx.requete, requeteReduite(ctx)])].filter(Boolean)
  for (const q of essais) {
    await tour('wikimedia', 250, ctx.signal)
    const p = new URLSearchParams({ action: 'query', format: 'json', formatversion: '2', utf8: '1', list: 'search', srsearch: q, srlimit: String(Math.min(ctx.max, 5)), srprop: 'snippet' })
    const r = await appeler(ctx, `https://${langue}.wikipedia.org/w/api.php?${p}`)
    const j = await lireJson<{ query?: { search?: { title?: string; snippet?: string }[] } }>(r, source)
    const pages = (j.query?.search ?? []).filter((x) => x.title)
    if (pages.length)
      return pages.map((x) => ({
        titre: String(x.title),
        url: `https://${langue}.wikipedia.org/wiki/${enc(String(x.title).replace(/ /g, '_')).replace(/%2F/g, '/').replace(/%3A/g, ':')}`,
        extrait: sansBalises(x.snippet ?? ''),
        source,
      }))
  }
  return []
}

// Wikidata : recherche par libellé (utile pour une entité : une personne, un lieu, un objet)
async function wikidata(ctx: Ctx): Promise<Resultat[]> {
  const q = ctx.mots.length > 4 ? requeteReduite(ctx) : ctx.requete
  if (!q || q.split(' ').length > 4) return []
  await tour('wikimedia', 250, ctx.signal)
  const p = new URLSearchParams({ action: 'wbsearchentities', format: 'json', search: q, language: ctx.langue, uselang: ctx.langue, type: 'item', limit: '3' })
  const r = await appeler(ctx, `https://www.wikidata.org/w/api.php?${p}`)
  const j = await lireJson<{ search?: { id?: string; label?: string; description?: string }[] }>(r, 'wikidata')
  return (j.search ?? [])
    .filter((x) => x.id && x.label)
    .map((x) => ({ titre: String(x.label), url: `https://www.wikidata.org/wiki/${x.id}`, extrait: x.description ?? '', source: 'wikidata' as const }))
}

// Open-Meteo : géocodage du lieu, puis conditions actuelles et prévisions sur 3 jours
const WMO: Record<number, string> = {
  0: 'ciel dégagé', 1: 'plutôt dégagé', 2: 'partiellement nuageux', 3: 'couvert', 45: 'brouillard', 48: 'brouillard givrant',
  51: 'bruine légère', 53: 'bruine', 55: 'bruine forte', 56: 'bruine verglaçante', 57: 'bruine verglaçante forte',
  61: 'pluie faible', 63: 'pluie', 65: 'pluie forte', 66: 'pluie verglaçante', 67: 'pluie verglaçante forte',
  71: 'neige faible', 73: 'neige', 75: 'neige forte', 77: 'grains de neige', 80: 'averses faibles', 81: 'averses',
  82: 'averses violentes', 85: 'averses de neige', 86: 'fortes averses de neige', 95: 'orage', 96: 'orage avec grêle', 99: 'orage avec forte grêle',
}
const ciel = (code: unknown) => WMO[Number(code)] ?? `code météo ${String(code)}`

async function openMeteo(ctx: Ctx): Promise<Resultat[]> {
  const lieu = (lieuDe(ctx.question) || ctx.ville).split(',')[0].trim()
  if (!lieu) throw new Refus('Open-Meteo : lieu inconnu (précisez la ville, ou renseignez la vôtre dans Réglages).')
  const g = await lireJson<{ results?: { name: string; latitude: number; longitude: number; country?: string; admin1?: string }[] }>(
    await appeler(ctx, `https://geocoding-api.open-meteo.com/v1/search?${new URLSearchParams({ name: lieu, count: '1', language: ctx.langue, format: 'json' })}`),
    'open-meteo',
  )
  const pl = g.results?.[0]
  if (!pl) return []
  const p = new URLSearchParams({
    latitude: String(pl.latitude), longitude: String(pl.longitude), timezone: 'auto', forecast_days: '3',
    current: 'temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m',
    daily: 'weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max',
  })
  const url = `https://api.open-meteo.com/v1/forecast?${p}`
  const w = await lireJson<{ current?: Record<string, unknown>; daily?: Record<string, unknown[]> }>(await appeler(ctx, url), 'open-meteo')
  const c = w.current ?? {}
  const d = w.daily ?? {}
  const jour = (iso: unknown) => new Date(`${String(iso)}T12:00:00Z`).toLocaleDateString('fr-FR', { weekday: 'long', day: 'numeric', month: 'long', timeZone: 'UTC' })
  const ou = [pl.name, pl.admin1, pl.country].filter(Boolean).join(', ')
  const lignes = [
    `Maintenant (${String(c.time ?? '').slice(11, 16)}, heure locale) : ${ciel(c.weather_code)}, ${c.temperature_2m} °C (ressenti ${c.apparent_temperature} °C), humidité ${c.relative_humidity_2m} %, vent ${c.wind_speed_10m} km/h, précipitations ${c.precipitation} mm.`,
    ...((d.time ?? []) as unknown[]).map(
      (t, i) =>
        `${jour(t)} : ${ciel(d.weather_code?.[i])}, ${d.temperature_2m_min?.[i]} à ${d.temperature_2m_max?.[i]} °C, pluie ${d.precipitation_sum?.[i]} mm (risque ${d.precipitation_probability_max?.[i] ?? '?'} %), vent max ${d.wind_speed_10m_max?.[i]} km/h.`,
    ),
  ]
  return [{ titre: `Météo à ${ou} (Open-Meteo)`, url, extrait: lignes.join(' '), source: 'open-meteo', date: String(c.time ?? '') }]
}

// Nominatim (OpenStreetMap) : lieux, adresses et horaires d'ouverture (étiquette opening_hours), 1 requête par seconde
type LieuOsm = {
  osm_type?: string
  osm_id?: number
  name?: string
  display_name?: string
  category?: string
  type?: string
  extratags?: Record<string, string> | null
}
async function nominatim(ctx: Ctx): Promise<Resultat[]> {
  const mots = ctx.mots.filter((m) => !MOTS_LIEU.test(plier(m)) && !MOTS_METEO.test(plier(m)))
  const complete = mots.join(' ')
  const ville = lieuDe(ctx.question)
  const quoi = mots[0]?.toLowerCase()
  const essais = [...new Set([complete, quoi && ville && plier(quoi) !== plier(ville) ? `${quoi} ${ville}` : ''])].filter(Boolean)
  for (const q of essais.slice(0, 2)) {
    await tour('nominatim', 1100, ctx.signal)
    const p = new URLSearchParams({ q, format: 'jsonv2', limit: String(Math.min(ctx.max, 5)), extratags: '1', addressdetails: '0', 'accept-language': ctx.langue })
    const j = await lireJson<LieuOsm[]>(await appeler(ctx, `https://nominatim.openstreetmap.org/search?${p}`), 'nominatim')
    if (!Array.isArray(j) || !j.length) continue
    return j
      .filter((x) => x.osm_type && x.osm_id)
      .map((x) => {
        const t = x.extratags ?? {}
        const infos = [
          x.display_name,
          t.opening_hours ? `Horaires (OpenStreetMap, à vérifier) : ${t.opening_hours}` : '',
          t.phone || t['contact:phone'] ? `Téléphone : ${t.phone || t['contact:phone']}` : '',
          t.website || t['contact:website'] ? `Site : ${t.website || t['contact:website']}` : '',
        ].filter(Boolean)
        return {
          titre: x.name || String(x.display_name ?? '').split(',')[0],
          url: `https://www.openstreetmap.org/${x.osm_type}/${x.osm_id}`,
          extrait: `${infos.join('. ')}${x.category ? ` (${x.category} : ${x.type})` : ''}`,
          source: 'nominatim' as const,
        }
      })
  }
  return []
}

// OpenAlex : publications scientifiques (sans clé : 10 requêtes par seconde, petit budget quotidien)
async function openalex(ctx: Ctx): Promise<Resultat[]> {
  const p = new URLSearchParams({
    search: ctx.anglais || ctx.requete, 'per-page': String(Math.min(ctx.max, 5)),
    select: 'id,doi,display_name,publication_year,cited_by_count,primary_location,abstract_inverted_index,authorships',
  })
  type Oeuvre = {
    id?: string
    doi?: string | null
    display_name?: string
    publication_year?: number
    cited_by_count?: number
    primary_location?: { landing_page_url?: string | null } | null
    abstract_inverted_index?: Record<string, number[]> | null
    authorships?: { author?: { display_name?: string } }[]
  }
  const j = await lireJson<{ results?: Oeuvre[] }>(await appeler(ctx, `https://api.openalex.org/works?${p}`), 'openalex')
  return (j.results ?? [])
    .filter((x) => x.display_name)
    .map((x) => {
      // Le résumé arrive en index inversé (mot → positions) : on le remet dans l'ordre
      const mots: string[] = []
      for (const [mot, pos] of Object.entries(x.abstract_inverted_index ?? {})) for (const i of pos) if (i < 80) mots[i] = mot
      const auteurs = (x.authorships ?? []).slice(0, 3).map((a) => a.author?.display_name).filter(Boolean).join(', ')
      return {
        titre: sansBalises(String(x.display_name)),
        url: x.doi || x.primary_location?.landing_page_url || String(x.id ?? ''),
        extrait: [auteurs, x.publication_year, x.cited_by_count != null ? `cité ${x.cited_by_count} fois` : '', mots.filter(Boolean).join(' ')].filter(Boolean).join(' · '),
        source: 'openalex' as const,
        date: x.publication_year ? String(x.publication_year) : undefined,
      }
    })
    .filter((x) => x.url)
}

// arXiv : prépublications (une requête toutes les 3 s, comme le demande arXiv), réponse Atom
async function arxiv(ctx: Ctx): Promise<Resultat[]> {
  const termes = (ctx.anglais || ctx.requete).split(' ').filter((m) => m.length > 1).slice(0, 6)
  if (!termes.length) return []
  await tour('arxiv', 3000, ctx.signal)
  const p = new URLSearchParams({ search_query: termes.map((m) => `all:${m}`).join(' AND '), start: '0', max_results: String(Math.min(ctx.max, 5)), sortBy: 'relevance' })
  const r = await appeler(ctx, `https://export.arxiv.org/api/query?${p}`, { Accept: 'application/atom+xml' })
  if (r.status === 429 || r.status === 503) {
    pause('arxiv', 60_000, 'arXiv a demandé de ralentir')
    throw new Refus(`arXiv demande de ralentir (${r.status}) : source mise de côté une minute.`)
  }
  if (!r.ok) throw new Error(`réponse ${r.status}`)
  const xml = await r.text()
  const balise = (e: string, nom: string) => sansBalises(e.match(new RegExp(`<${nom}[^>]*>([\\s\\S]*?)</${nom}>`))?.[1] ?? '')
  return xml
    .split(/<entry>/)
    .slice(1)
    .map((e) => ({
      titre: balise(e, 'title'),
      url: balise(e, 'id').replace(/^http:/, 'https:'),
      extrait: couper(balise(e, 'summary'), 600),
      source: 'arxiv' as const,
      date: balise(e, 'published').slice(0, 10) || undefined,
    }))
    .filter((x) => x.titre && x.url)
}

// Hacker News par Algolia : actualité technique (sans clé)
async function hackernews(ctx: Ctx): Promise<Resultat[]> {
  const p = new URLSearchParams({ query: ctx.anglais || ctx.requete, tags: 'story', hitsPerPage: String(Math.min(ctx.max, 5)) })
  type Hit = { title?: string; url?: string | null; objectID?: string; points?: number; num_comments?: number; created_at?: string; story_text?: string | null }
  const j = await lireJson<{ hits?: Hit[] }>(await appeler(ctx, `https://hn.algolia.com/api/v1/search?${p}`), 'hackernews')
  return (j.hits ?? [])
    .filter((x) => x.title && x.objectID)
    .map((x) => ({
      titre: String(x.title),
      url: x.url || `https://news.ycombinator.com/item?id=${x.objectID}`,
      extrait: [
        `Hacker News : ${x.points ?? 0} points, ${x.num_comments ?? 0} commentaires (https://news.ycombinator.com/item?id=${x.objectID})`,
        x.story_text ? couper(sansBalises(x.story_text), 400) : '',
      ].filter(Boolean).join('. '),
      source: 'hackernews' as const,
      date: x.created_at?.slice(0, 10),
    }))
}

// Stack Exchange : questions de code sur Stack Overflow (300 requêtes par jour sans clé ; « backoff » respecté)
async function stackexchange(ctx: Ctx): Promise<Resultat[]> {
  const compte = `stackexchange:${jourUTC()}`
  if ((await compteur(compte)) >= 300) throw new Refus("Stack Overflow : quota de 300 requêtes par jour sans clé atteint ; reprise demain (minuit UTC).")
  await fixerCompteur(compte, (x) => x + 1)
  const p = new URLSearchParams({ order: 'desc', sort: 'relevance', q: (ctx.anglais || ctx.requete).split(' ').slice(0, 8).join(' '), site: 'stackoverflow', pagesize: String(Math.min(ctx.max, 5)) })
  const r = await appeler(ctx, `https://api.stackexchange.com/2.3/search/excerpts?${p}`)
  type Item = { item_type?: string; question_id?: number; answer_id?: number; title?: string; excerpt?: string; score?: number; is_answered?: boolean; creation_date?: number; tags?: string[] }
  const j = (await r.json().catch(() => ({}))) as { items?: Item[]; quota_remaining?: number; backoff?: number; error_id?: number; error_message?: string }
  if (typeof j.backoff === 'number') pause('stackexchange', j.backoff * 1000, `Stack Overflow a demandé ${j.backoff} s de pause`)
  if (typeof j.quota_remaining === 'number') await fixerCompteur(compte, () => 300 - (j.quota_remaining as number))
  if (!r.ok || j.error_id) {
    if (j.error_id === 502 || r.status === 429) {
      pause('stackexchange', 60_000, 'Stack Overflow a demandé de ralentir')
      throw new Refus('Stack Overflow demande de ralentir : source mise de côté une minute.')
    }
    throw new Error(j.error_message || `réponse ${r.status}`)
  }
  return (j.items ?? [])
    .filter((x) => x.title && x.question_id)
    .map((x) => ({
      titre: sansBalises(String(x.title)),
      url: x.item_type === 'answer' && x.answer_id ? `https://stackoverflow.com/a/${x.answer_id}` : `https://stackoverflow.com/questions/${x.question_id}`,
      extrait: [
        `${x.item_type === 'answer' ? 'Réponse' : 'Question'} · score ${x.score ?? 0}${x.is_answered ? ' · résolue' : ''}${x.tags?.length ? ` · ${x.tags.join(', ')}` : ''}`,
        couper(sansBalises(x.excerpt ?? ''), 500),
      ].join('. '),
      source: 'stackexchange' as const,
      date: x.creation_date ? new Date(x.creation_date * 1000).toISOString().slice(0, 10) : undefined,
    }))
}

// GitHub : dépôts (sans jeton : 10 recherches par minute ; x-ratelimit-* respectés)
async function github(ctx: Ctx): Promise<Resultat[]> {
  const q = (ctx.anglais || ctx.requete)
    .split(' ')
    .filter((m) => !/^(github|repository|depot|repo|library|software|version|versions|latest|last|release|new)$/i.test(m))
    .join(' ')
  if (!q) return []
  await tour('github', 6000, ctx.signal)
  const r = await appeler(ctx, `https://api.github.com/search/repositories?${new URLSearchParams({ q, per_page: String(Math.min(ctx.max, 5)) })}`, {
    Accept: 'application/vnd.github+json',
    'X-GitHub-Api-Version': '2022-11-28',
  })
  const reste = r.headers.get('x-ratelimit-remaining')
  const remise = Number(r.headers.get('x-ratelimit-reset')) * 1000
  if (reste === '0' && remise > Date.now()) {
    const a = new Date(remise).toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })
    pause('github', remise - Date.now(), `GitHub : limite de recherches sans jeton atteinte, reprise vers ${a}`)
  }
  if ((r.status === 403 || r.status === 429) && reste === '0') throw new Refus('GitHub : limite de recherches sans jeton atteinte (10 par minute) ; reprise dans une minute.')
  type Depot = { full_name?: string; html_url?: string; description?: string | null; stargazers_count?: number; pushed_at?: string; language?: string | null }
  const j = await lireJson<{ items?: Depot[] }>(r, 'github')
  return (j.items ?? [])
    .filter((x) => x.full_name && x.html_url)
    .map((x) => ({
      titre: String(x.full_name),
      url: String(x.html_url),
      extrait: [x.description ?? '', `${nombre(x.stargazers_count ?? 0)} étoiles${x.language ? ` · ${x.language}` : ''}${x.pushed_at ? ` · mis à jour le ${x.pushed_at.slice(0, 10)}` : ''}`]
        .filter(Boolean)
        .join('. '),
      source: 'github' as const,
      date: x.pushed_at?.slice(0, 10),
    }))
}

// Brave Search (clé payante, carte bancaire exigée) : jamais appelé sans clé
async function brave(ctx: Ctx): Promise<Resultat[]> {
  const cle = ctx.cles.brave
  if (!cle) throw new Refus('Brave Search : pas de clé (Réglages → Recherche Internet).')
  const p = new URLSearchParams({ q: ctx.requete, count: String(Math.min(ctx.max, 10)), search_lang: ctx.langue, safesearch: 'moderate' })
  const r = await appeler(ctx, `https://api.search.brave.com/res/v1/web/search?${p}`, { 'X-Subscription-Token': cle })
  if (r.status === 401 || r.status === 422) throw new Refus(`Brave Search : clé refusée (${r.status}) ; vérifiez-la dans Réglages → Recherche Internet.`)
  const j = await lireJson<{ web?: { results?: { title?: string; url?: string; description?: string; age?: string }[] } }>(r, 'brave')
  return (j.web?.results ?? [])
    .filter((x) => x.title && x.url)
    .map((x) => ({ titre: sansBalises(String(x.title)), url: String(x.url), extrait: sansBalises(x.description ?? ''), source: 'brave' as const, date: x.age }))
}

// Marginalia (clé gratuite par e-mail, usage non commercial, CC-BY-NC-SA) : jamais appelé sans clé
async function marginalia(ctx: Ctx): Promise<Resultat[]> {
  const cle = ctx.cles.marginalia
  if (!cle) throw new Refus('Marginalia : pas de clé (Réglages → Recherche Internet).')
  const p = new URLSearchParams({ query: ctx.requete, count: String(Math.min(ctx.max, 10)) })
  const r = await appeler(ctx, `https://api2.marginalia-search.com/search?${p}`, { 'API-Key': cle })
  if (r.status === 401) throw new Refus('Marginalia : clé refusée (401) ; vérifiez-la dans Réglages → Recherche Internet.')
  const j = await lireJson<{ results?: { url?: string; title?: string; description?: string }[] }>(r, 'marginalia')
  return (j.results ?? [])
    .filter((x) => x.title && x.url)
    .map((x) => ({ titre: sansBalises(String(x.title)), url: String(x.url), extrait: sansBalises(x.description ?? ''), source: 'marginalia' as const }))
}

const FOURNISSEURS: Record<Source, (ctx: Ctx) => Promise<Resultat[]>> = {
  mwmbl,
  'wikipedia-fr': (c) => wikipedia(c, 'fr'),
  'wikipedia-en': (c) => wikipedia(c, 'en'),
  wikidata,
  'open-meteo': openMeteo,
  nominatim,
  openalex,
  arxiv,
  hackernews,
  stackexchange,
  github,
  brave,
  marginalia,
}

/** Chaîne par défaut : sources propres à l'intention, puis le web (Brave si clé, Mwmbl, Marginalia si clé), puis l'encyclopédie. */
export function chaineParDefaut(intentions: Intention[], langue: 'fr' | 'en', cles: Cles): Source[] {
  const specialisees = [...new Set(intentions.flatMap((i) => SPECIALISEES[i] ?? []))]
  const autre = langue === 'fr' ? 'en' : 'fr'
  return [
    ...specialisees,
    ...(cles.brave ? (['brave'] as const) : []),
    'mwmbl',
    ...(cles.marginalia ? (['marginalia'] as const) : []),
    `wikipedia-${langue}`,
    `wikipedia-${autre}`,
    'wikidata',
  ]
}

async function interroger(ctx: Ctx, s: Source, sansCache: boolean): Promise<Resultat[]> {
  const p = pauses.get(s)
  if (p && p.jusqua > Date.now()) {
    noter(ctx, `${p.raison} : source mise de côté pour l'instant.`)
    return []
  }
  const cle = `${s}|${ctx.langue}|${ctx.max}|${ctx.question}`
  const vu = sansCache ? undefined : cache.get(cle)
  if (vu && Date.now() - vu.t < GARDE_CACHE_MS) return vu.r
  try {
    const r = await FOURNISSEURS[s](ctx)
    if (!sansCache) {
      if (cache.size > 300) cache.delete(cache.keys().next().value as string)
      cache.set(cle, { t: Date.now(), r })
    }
    return r
  } catch (e) {
    if (e instanceof Refus) noter(ctx, e.message)
    else if (ctx.signal.aborted) noter(ctx, `${NOMS[s]} : pas de réponse à temps.`)
    else noter(ctx, `${NOMS[s]} injoignable (${(e as Error).message}).`)
    return []
  }
}

// ---------- fusion

const cleUrl = (u: string) =>
  u.replace(/^https?:\/\/(www\.)?/i, '').replace(/#.*$/, '').replace(/\/+$/, '').toLowerCase()

/** Le résultat parle-t-il de la question ? Au moins un mot-clé (racine de 4 lettres et plus, ou mot entier) dans son texte. */
function parleDe(r: Resultat, mots: string[]): boolean {
  if (!mots.length || r.source === 'open-meteo') return true
  const texte = plier(`${r.titre} ${r.extrait} ${decodeURIComponent(r.url.replace(/%(?![0-9a-f]{2})/gi, '%25'))}`)
  return mots.some((m) => {
    const p = plier(m)
    if (p.length >= 5) return texte.includes(p.slice(0, Math.max(4, p.length - 2)))
    return new RegExp(`(^|[^a-z0-9])${p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}([^a-z0-9]|$)`).test(texte)
  })
}

/**
 * Fusionne plusieurs listes classées, à tour de rôle (poids = nombre de résultats pris par tour), sans doublons, en
 * écartant ce qui ne partage aucun mot avec la question.
 */
export function fusionner(groupes: Resultat[][], max: number, mots: string[] = [], poids: number[] = []): Resultat[] {
  const filtres = mots.map(plier).filter((m) => !MOTS_GENERIQUES.test(m))
  const files = groupes.map((g) => g.filter((r) => parleDe(r, filtres.length ? filtres : mots)))
  const vus = new Set<string>()
  const sortie: Resultat[] = []
  while (sortie.length < max && files.some((f) => f.length)) {
    files.forEach((f, i) => {
      for (let k = 0; k < (poids[i] ?? 1) && sortie.length < max; ) {
        const r = f.shift()
        if (!r) break
        const c = cleUrl(r.url)
        if (vus.has(c)) continue
        vus.add(c)
        sortie.push(r)
        k++
      }
    })
  }
  return sortie
}

// Relu par le modèle après chaque recherche : court, même consigne que l'ancienne phrase (deux fois plus longue)
const AVERTISSEMENT =
  "Sources gratuites à l'index limité : si rien ne répond vraiment à la question, dis-le, lis une page (web_fetch) ou reformule, sans inventer."

export function formaterRecherche(r: Pick<ReponseRecherche, 'question' | 'resultats' | 'notes'>): string {
  const lignes = r.resultats.length ? [`Résultats pour « ${r.question} » :`] : [`Aucun résultat pour « ${r.question} ».`]
  r.resultats.forEach((h, i) => {
    lignes.push('', `[${i + 1}] ${h.titre} (${NOMS[h.source]}${h.date ? `, ${h.date}` : ''})`, h.url)
    if (h.extrait) lignes.push(couper(espaces(h.extrait), 900))
  })
  if (r.notes.length) lignes.push('', 'Remarques :', ...r.notes.map((n) => `- ${n}`))
  lignes.push('', AVERTISSEMENT)
  return lignes.join('\n')
}

/** Recherche sur Internet sans compte : voir l'en-tête du fichier. */
export async function rechercher(question: string, options: OptionsRecherche = {}): Promise<ReponseRecherche> {
  const q = espaces(String(question ?? '')).slice(0, 400)
  const vide = { question: q, requete: '', intentions: [], resultats: [], parSource: {}, sources: [], notes: [] }
  if (!q) return { ok: false, ...vide, output: 'Paramètre « query » manquant.' }
  const cles = options.cles ?? clesEnregistrees(await lireEtat())
  const mots = motsCles(q)
  const intentions = intentionsDe(q)
  const langue = langueDe(q)
  const budget = AbortSignal.timeout(options.delaiMs ?? DELAI_RECHERCHE_MS)
  const ctx: Ctx = {
    question: q,
    mots,
    requete: mots.join(' ') || q,
    anglais: enAnglais(q),
    langue,
    intentions,
    max: Math.min(10, Math.max(1, Math.round(Number(options.max)) || 5)),
    ville: (options.ville ?? '').trim(),
    cles,
    fetch: options.fetch ?? fetch,
    signal: options.signal ? AbortSignal.any([options.signal, budget]) : budget,
    notes: [],
    encours: {},
  }
  const sources = [...new Set(options.sources ?? chaineParDefaut(intentions, langue, cles))].filter((s) => s in FOURNISSEURS)
  for (const s of sources) ctx.encours[s] = interroger(ctx, s, !!options.fetch)
  const parSource: Partial<Record<Source, Resultat[]>> = {}
  await Promise.all(
    sources.map(async (s) => {
      parSource[s] = await (ctx.encours[s] as Promise<Resultat[]>)
    }),
  )
  // Deux résultats par tour pour la première source spécialisée et pour le web général (Brave, Mwmbl)
  const premiere = sources.find((s) => intentions.some((i) => SPECIALISEES[i]?.includes(s)))
  const poids = sources.map((s) => (s === premiere || s === 'brave' || s === 'mwmbl' ? 2 : 1))
  const resultats = fusionner(sources.map((s) => parSource[s] ?? []), ctx.max, mots, poids)
  const r = {
    ok: true,
    question: q,
    requete: ctx.requete,
    intentions,
    resultats,
    parSource,
    sources: [...new Set(resultats.map((x) => NOMS[x.source]))],
    notes: ctx.notes,
  }
  return { ...r, output: formaterRecherche(r) }
}

// ---------- lecture d'une page : garde-fous réseau

const ipv4Interdite = (ip: string): boolean => {
  const [a, b, c] = ip.split('.').map(Number)
  return (
    a === 0 || a === 10 || a === 127 || a >= 224 || // « ce réseau », privé, boucle locale, multicast et réservé (240/4, 255.255.255.255)
    (a === 100 && b >= 64 && b <= 127) || // partagé (CGNAT)
    (a === 169 && b === 254) || // lien local (dont 169.254.169.254, les métadonnées des clouds)
    (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168) ||
    (a === 192 && b === 0 && (c === 0 || c === 2)) || // protocoles IETF, documentation
    (a === 192 && b === 88 && c === 99) || // relais 6to4
    (a === 198 && (b === 18 || b === 19)) || // bancs d'essai
    (a === 198 && b === 51 && c === 100) ||
    (a === 203 && b === 0 && c === 113) // documentation
  )
}

function ipv6EnNombre(ip: string): bigint | null {
  let x = ip.toLowerCase()
  if (x.includes('%')) return null // zone (fe80::1%en0) : refusée
  const v4 = x.match(/^(.*:)(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/)
  if (v4) {
    const o = v4.slice(2).map(Number)
    if (o.some((n) => n > 255)) return null
    x = `${v4[1]}${((o[0] << 8) | o[1]).toString(16)}:${((o[2] << 8) | o[3]).toString(16)}`
  }
  const parts = x.split('::')
  if (parts.length > 2) return null
  const tete = parts[0] ? parts[0].split(':') : []
  const queue = parts.length === 2 ? (parts[1] ? parts[1].split(':') : []) : null
  const groupes = queue === null ? tete : [...tete, ...Array<string>(Math.max(0, 8 - tete.length - queue.length)).fill('0'), ...queue]
  if (groupes.length !== 8) return null
  let n = 0n
  for (const g of groupes) {
    if (!/^[0-9a-f]{1,4}$/.test(g)) return null
    n = (n << 16n) | BigInt(parseInt(g, 16))
  }
  return n
}

const v4De = (n: bigint) => [24n, 16n, 8n, 0n].map((d) => Number((n >> d) & 255n)).join('.')

function ipv6Interdite(ip: string): boolean {
  const n = ipv6EnNombre(ip)
  if (n === null) return true
  const haut = (bits: number) => n >> BigInt(128 - bits)
  // IPv4 cachées : ::ffff:a.b.c.d (mappée), 64:ff9b::a.b.c.d (NAT64), 2002:aabb:ccdd:: (6to4)
  if (haut(96) === 0xffffn) return ipv4Interdite(v4De(n & 0xffffffffn))
  if (haut(96) === 0x64ff9b0000000000000000n) return ipv4Interdite(v4De(n & 0xffffffffn))
  if (haut(16) === 0x2002n) return ipv4Interdite(v4De((n >> 80n) & 0xffffffffn))
  // Seules les adresses publiques (2000::/3) passent : ::, ::1, ::a.b.c.d, fc00::/7, fe80::/10, ff00::/8, 100::/64,
  // 64:ff9b:1::/48… sont refusées d'office
  if (haut(3) !== 1n) return true
  if (haut(23) === 0x2001n << 7n) return true // 2001::/23 : protocoles IETF, dont Teredo (IPv4 cachée) et ORCHID
  if (haut(32) === 0x20010db8n) return true // documentation
  if (haut(20) === 0x3fff0n) return true // documentation (RFC 9637)
  if (haut(16) === 0x5f00n) return true // SRv6
  return false
}

/** Adresse locale, privée ou réservée ? (Une chaîne qui n'est pas une adresse IP est refusée aussi.) */
export function adresseInterdite(ip: string): boolean {
  const x = ip.replace(/^\[|\]$/g, '')
  const v = net.isIP(x)
  return v === 4 ? ipv4Interdite(x) : v === 6 ? ipv6Interdite(x) : true
}

export const memeAdresse = (a: string, b: string) => {
  if (net.isIPv6(a) && net.isIPv6(b)) return ipv6EnNombre(a) === ipv6EnNombre(b)
  return a.replace(/^::ffff:/i, '') === b.replace(/^::ffff:/i, '')
}

/** Noms qui désignent le réseau local (ou rien de public). */
const NOMS_LOCAUX = /(^|\.)(localhost|localdomain|local|internal|intranet|lan|home|corp|private|home\.arpa|arpa|test|invalid|example|onion|alt)$/i

export type IpResolue = { address: string; family: number }
export type ReponseHttp = {
  statut: number
  texteStatut: string
  entetes: Record<string, string>
  /** Lit le corps, décompressé, jusqu'à max octets (au-delà : coupé, tronquee = true). */
  lire: (max: number) => Promise<{ corps: Buffer; tronquee: boolean }>
  abandonner: () => void
}
/** Fait UNE requête GET vers l'adresse IP déjà vérifiée (jamais de nouvelle résolution du nom). */
export type Transport = (u: URL, ip: IpResolue, signal: AbortSignal) => Promise<ReponseHttp>

export type OptionsPage = {
  delaiMs?: number
  maxOctets?: number
  signal?: AbortSignal
  /** Tests : faux DNS. */
  resoudre?: (hote: string) => Promise<IpResolue[]>
  /** Tests : fausses réponses. */
  transport?: Transport
  /**
   * Passage à lire (caractère du texte principal où commencer, 0 par défaut) : la suite d'une page longue. Avec start >
   * 0, la page lue il y a moins de 10 min est reprise de la mémoire (pas retéléchargée).
   */
  start?: number
  /**
   * « texte » (défaut) : le texte principal, nettoyé. « technique » : comment la page ou le script est fait (en-têtes,
   * scripts, appels, adresses : agent/technique.ts). « source » : le code tel que le serveur l'envoie.
   */
  vue?: VuePage
}
export type VuePage = 'texte' | 'technique' | 'source'
export const vueDe = (v: unknown): VuePage => (v === 'technique' || v === 'source' ? v : 'texte')

/**
 * zone : où était le lien. « contenu » = dans le texte principal, « menu » = dans un menu, un en-tête, un pied de page, une
 * barre latérale ou un bandeau (navigation répétée de page en page), « page » = ailleurs.
 */
export type Lien = { url: string; texte: string; zone?: 'contenu' | 'page' | 'menu' }
export type Page = {
  ok: true
  /** Adresse finale, après redirections. */
  url: string
  demandee: string
  titre: string
  description: string
  langue: string
  texte: string
  liens: Lien[]
  type: string
  octets: number
  tronquee: boolean
  /** Autre chose que le texte de la page (voir OptionsPage.vue) : redit dans « la suite », sinon le modèle la perdrait. */
  vue?: 'technique' | 'source'
  /** Longueur du texte avant d'être coupé (pages de plus de 200 000 caractères). */
  longueur?: number
  /** Dit avant le premier passage seulement (les appels d'un script, en vue « source ») : ne décale pas les start. */
  entete?: string
  /**
   * Le texte que lit le modèle : titre, adresse, un passage du texte principal (≈ 6 000 caractères, coupé entre deux
   * blocs, blocs de code entiers), les liens de ce passage, et la façon de lire la suite (start, sections suivantes).
   */
  output: string
  /** Ce qu'affiche l'interface quand c'est plus que `output` : le texte entier (40 000 caractères au plus) et les liens. */
  complet?: string
  /** Où commence la suite (start du passage suivant), null si le passage va jusqu'au bout. */
  suite?: number | null
}
export type RaisonEchec = 'url' | 'adresse' | 'dns' | 'reseau' | 'statut' | 'robots' | 'type' | 'taille' | 'delai' | 'redirections'
export type EchecPage = { ok: false; raison: RaisonEchec; output: string }

const echec = (raison: RaisonEchec, output: string): EchecPage => ({ ok: false, raison, output })

/**
 * Ce qui ne passe pas avant même de résoudre le nom : protocole, identifiants, port, nom local. Exporté (comme
 * adresseVerifiee et memeAdresse) pour le mandataire filtrant de « Voir la page » (agent/mandataire.ts) : le navigateur
 * sans interface suit EXACTEMENT les mêmes règles que lirePage.
 */
export function refusUrl(u: URL): EchecPage | null {
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return echec('url', 'Seules les adresses http(s) sont acceptées.')
  if (u.username || u.password) return echec('url', "Adresse refusée : elle contient un identifiant ou un mot de passe.")
  const port = u.port ? Number(u.port) : u.protocol === 'https:' ? 443 : 80
  if (port !== 80 && port !== 443 && port < 1024) return echec('adresse', `Port ${port} refusé (ports réservés, sauf 80 et 443).`)
  const hote = u.hostname.replace(/^\[|\]$/g, '').replace(/\.$/, '')
  if (!hote) return echec('url', 'Adresse sans nom de site.')
  if (net.isIP(hote)) return adresseInterdite(hote) ? echec('adresse', 'Adresse locale ou privée refusée.') : null
  if (!hote.includes('.') || NOMS_LOCAUX.test(hote)) return echec('adresse', `Nom local refusé (${hote}).`)
  return null
}

export const resoudreDns = async (hote: string): Promise<IpResolue[]> => lookup(hote, { all: true, verbatim: true })

/** Adresse IP à laquelle se connecter : le nom est résolu une fois, et toutes ses adresses doivent être publiques. */
export async function adresseVerifiee(u: URL, resoudre: (h: string) => Promise<IpResolue[]>): Promise<IpResolue | EchecPage> {
  const hote = u.hostname.replace(/^\[|\]$/g, '').replace(/\.$/, '')
  const v = net.isIP(hote)
  if (v) return { address: hote, family: v }
  let ips: IpResolue[]
  try {
    ips = await resoudre(hote)
  } catch {
    return echec('dns', `Adresse introuvable : ${hote}`)
  }
  if (!ips.length) return echec('dns', `Adresse introuvable : ${hote}`)
  if (ips.some((x) => adresseInterdite(x.address))) return echec('adresse', `Adresse locale ou privée refusée (${hote}).`)
  return ips[0]
}

/** Lecture d'un flux HTTP, décompressé (gzip, deflate, br), coupé à max octets APRÈS décompression. */
function lireFlux(res: http.IncomingMessage, max: number): Promise<{ corps: Buffer; tronquee: boolean }> {
  const codage = String(res.headers['content-encoding'] ?? '').toLowerCase().trim()
  let flux: Readable = res
  if (codage === 'gzip' || codage === 'x-gzip') flux = res.pipe(zlib.createGunzip())
  else if (codage === 'deflate') flux = res.pipe(zlib.createInflate())
  else if (codage === 'br') flux = res.pipe(zlib.createBrotliDecompress())
  else if (codage && codage !== 'identity') {
    res.destroy()
    return Promise.reject(new Error(`compression inconnue (${codage})`))
  }
  return new Promise((resolve, reject) => {
    const morceaux: Buffer[] = []
    let taille = 0
    let fini = false
    const finir = (tronquee: boolean) => {
      if (fini) return
      fini = true
      resolve({ corps: Buffer.concat(morceaux), tronquee })
      if (tronquee) {
        flux.destroy()
        res.destroy()
      }
    }
    const rater = (e: Error) => {
      if (fini) return
      fini = true
      reject(e)
    }
    flux.on('data', (d: Buffer) => {
      if (fini) return
      if (taille + d.length > max) {
        morceaux.push(d.subarray(0, max - taille))
        taille = max
        return finir(true)
      }
      morceaux.push(d)
      taille += d.length
    })
    flux.on('end', () => finir(false))
    flux.on('error', rater)
    if (flux !== res) res.on('error', rater)
    res.on('aborted', () => rater(new Error('connexion coupée')))
  })
}

/**
 * Le vrai transport : http(s) vers l'adresse IP vérifiée. Le nom reste celui du site (en-tête Host, certificat TLS
 * vérifié pour ce nom), mais la fonction de résolution ne rend QUE l'adresse vérifiée : pas de seconde résolution,
 * donc pas de « DNS rebinding ». Pas de connexion réutilisée (agent: false), et l'adresse distante est revérifiée.
 */
export const transportEpingle: Transport = (u, ip, signal) =>
  new Promise((resolve, reject) => {
    const securise = u.protocol === 'https:'
    const hote = u.hostname.replace(/^\[|\]$/g, '')
    const resolution = ((_nom: string, o: { all?: boolean } | undefined, rappel: (e: Error | null, a: unknown, f?: number) => void) => {
      if (o?.all) rappel(null, [{ address: ip.address, family: ip.family }])
      else rappel(null, ip.address, ip.family)
    }) as unknown as net.LookupFunction
    const req = (securise ? https : http).request(
      {
        host: hote,
        port: u.port || (securise ? 443 : 80),
        path: `${u.pathname}${u.search}`,
        method: 'GET',
        agent: false,
        signal,
        lookup: resolution,
        ...(securise && !net.isIP(hote) ? { servername: hote } : {}),
        headers: {
          Host: u.host,
          'User-Agent': UA,
          Accept: 'text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1',
          'Accept-Language': 'fr,en;q=0.8',
          'Accept-Encoding': 'gzip, deflate, br',
        },
      },
      (res) => {
        const distante = res.socket?.remoteAddress ?? ''
        if (distante && !memeAdresse(distante, ip.address)) {
          res.destroy()
          return reject(new Error('connexion vers une autre adresse que celle vérifiée'))
        }
        const entetes: Record<string, string> = {}
        for (const [k, v] of Object.entries(res.headers)) if (v !== undefined) entetes[k] = Array.isArray(v) ? v.join(', ') : String(v)
        resolve({
          statut: res.statusCode ?? 0,
          texteStatut: res.statusMessage ?? '',
          entetes,
          lire: (max) => lireFlux(res, max),
          abandonner: () => res.destroy(),
        })
      },
    )
    req.on('error', reject)
    req.end()
  })

/** HTML, texte, ou refusé (null). Sans type annoncé : on regarde le contenu. */
const genreDe = (type: string): 'html' | 'texte' | 'inconnu' | null =>
  !type
    ? 'inconnu'
    : type === 'text/html' || type === 'application/xhtml+xml'
      ? 'html'
      : type.startsWith('text/') || /^application\/(?:([\w.-]+\+)?(json|xml)|(x-)?(javascript|ecmascript|typescript|yaml|sh|sql|toml|graphql)|json5)$/.test(type)
        ? 'texte'
        : null

function decoder(corps: Buffer, typeComplet: string): string {
  let cs = /charset\s*=\s*["']?([\w.:-]+)/i.exec(typeComplet)?.[1]
  if (corps[0] === 0xef && corps[1] === 0xbb && corps[2] === 0xbf) cs = 'utf-8'
  else if (corps[0] === 0xff && corps[1] === 0xfe) cs = 'utf-16le'
  else if (corps[0] === 0xfe && corps[1] === 0xff) cs = 'utf-16be'
  else if (!cs) {
    const tete = corps.subarray(0, 4096).toString('latin1')
    cs = /<meta[^>]+charset\s*=\s*["']?\s*([\w.:-]+)/i.exec(tete)?.[1]
    if (cs && /^utf-?16/i.test(cs)) cs = 'utf-8' // une page lisible en ASCII n'est pas en UTF-16
  }
  try {
    return new TextDecoder(cs || 'utf-8').decode(corps)
  } catch {
    return new TextDecoder('utf-8').decode(corps)
  }
}

/** Défi anti-robots (Cloudflare, DataDome…) : rapporté, jamais contourné. */
const defiAntiRobots = (r: ReponseHttp) =>
  r.entetes['cf-mitigated'] === 'challenge' ||
  ((r.statut === 403 || r.statut === 503 || r.statut === 429) && /cloudflare|ddos-guard|datadome|perimeterx|akamai|sucuri|incapsula/i.test(`${r.entetes.server ?? ''} ${r.entetes['x-datadome'] ? 'datadome' : ''} ${r.entetes['x-sucuri-id'] ? 'sucuri' : ''}`))
export const TITRE_DEFI = /^(just a moment|attention required|un instant|access denied|accès refusé|are you a robot|vérification|verifying you are human|captcha|ddos-guard)/i

/** Lit une page web : voir l'en-tête du fichier (limites et refus). */
export async function lirePage(adresse: string, options: OptionsPage = {}): Promise<Page | EchecPage> {
  const delai = options.delaiMs ?? LIMITES.delaiMs
  const max = options.maxOctets ?? LIMITES.octets
  const minuterie = AbortSignal.timeout(delai)
  const signal = options.signal ? AbortSignal.any([options.signal, minuterie]) : minuterie
  const transport = options.transport ?? transportEpingle
  const resoudre = options.resoudre ?? resoudreDns
  let u: URL
  try {
    u = new URL(String(adresse ?? '').trim())
  } catch {
    return echec('url', `Adresse invalide : ${String(adresse ?? '').slice(0, 200)}`)
  }
  const demandee = u.href
  const start = options.start === undefined ? undefined : Math.max(0, Math.floor(Number(options.start)) || 0)
  // La suite d'une page lue il y a peu : reprise de la mémoire (les tests, avec leur faux transport, la contournent)
  const vue = vueDe(options.vue)
  const cle = vue === 'texte' ? demandee : `${vue} ${demandee}`
  const enMemoire = start && !options.transport ? pagesLues.get(cle) : undefined
  if (enMemoire && Date.now() - enMemoire.a < GARDE_CACHE_MS) return pageLue(enMemoire.page, start)
  const lue = (page: PageBrute): Page => {
    // Au-delà, le texte est coupé, et on le dit : le modèle prenait sinon le début d'un plan de site pour le tout
    const p = page.texte.length > TEXTE_GARDE ? { ...page, texte: page.texte.slice(0, TEXTE_GARDE), longueur: page.texte.length } : page
    if (!options.transport) retenirPage(cle, p)
    return pageLue(p, start)
  }
  try {
    for (let saut = 0; saut <= LIMITES.redirections; saut++) {
      const refus = refusUrl(u)
      if (refus) return refus
      const ip = await avant(adresseVerifiee(u, resoudre), signal)
      if ('ok' in ip) return ip
      const r = await avant(transport(u, ip, signal), signal)
      const location = r.entetes.location
      if (r.statut >= 300 && r.statut < 400 && location) {
        r.abandonner()
        try {
          u = new URL(location, u) // chaque redirection est revérifiée au tour suivant
        } catch {
          return echec('url', `Redirection invalide : ${location.slice(0, 200)}`)
        }
        continue
      }
      if (defiAntiRobots(r)) {
        r.abandonner()
        return echec('robots', `Ce site protège ses pages contre les robots (${r.statut}) : Lumen ne contourne pas cette protection. Ouvrez la page dans votre navigateur, ou cherchez une autre source.`)
      }
      if (r.statut < 200 || r.statut >= 300) {
        r.abandonner()
        return echec('statut', `La page a répondu ${r.statut}${r.texteStatut ? ` ${r.texteStatut}` : ''}.`)
      }
      const typeComplet = r.entetes['content-type'] ?? ''
      const type = typeComplet.split(';')[0].trim().toLowerCase()
      const genre = genreDe(type)
      if (!genre) {
        r.abandonner()
        return echec('type', `Contenu non lisible (${type}) : seules les pages HTML et le texte sont lus.`)
      }
      const annonce = Number(r.entetes['content-length'] ?? 0)
      if (annonce > max) {
        r.abandonner()
        return echec('taille', `Page trop volumineuse (${(annonce / 1048576).toFixed(1)} Mo ; ${max / 1048576} Mo au plus).`)
      }
      const { corps, tronquee } = await avant(r.lire(max), signal)
      const utf16 = (corps[0] === 0xff && corps[1] === 0xfe) || (corps[0] === 0xfe && corps[1] === 0xff)
      if (genre !== 'html' && !utf16 && corps.subarray(0, 2048).includes(0)) return echec('type', 'Contenu binaire : seules les pages HTML et le texte sont lus.')
      const brut = decoder(corps, typeComplet)
      const html = genre === 'html' || (genre === 'inconnu' && /^\s*(<!doctype html|<html|<head|<body|<meta|<title)/i.test(brut.slice(0, 1000)))
      if (vue !== 'texte') {
        const fiche = vue === 'technique' ? ficheTechnique({ url: u.href, statut: r.statut, entetes: r.entetes, type, corps: brut, octets: corps.length, tronquee }) : null
        // Le défi anti-robots se lit dans la page (titre) : refusé dans ces vues aussi
        const titreDefi = html && /<title[^>]*>([^<]{0,200})/i.exec(brut)?.[1]?.trim()
        if (titreDefi && TITRE_DEFI.test(titreDefi) && brut.length < 60_000) return echec('robots', 'Ce site affiche une vérification anti-robots : Lumen ne la contourne pas. Ouvrez la page dans votre navigateur, ou cherchez une autre source.')
        // Ni page ni script (robots.txt, JSON, CSS) : pas de fiche, le contenu lui-même
        const dite = fiche ? 'technique' : 'source'
        const entete = fiche ? null : enteteSource({ url: u.href, type, corps: brut })
        return lue({ url: u.href, demandee, titre: fiche ? 'Fiche technique' : 'Code source', description: '', langue: '', texte: fiche ?? brut.trim(), liens: [], type: type || 'text/plain', octets: corps.length, tronquee: fiche ? false : tronquee, vue: dite, ...(entete ? { entete } : {}) })
      }
      if (!html) return lue({ url: u.href, demandee, titre: '', description: '', langue: '', texte: brut.trim(), liens: [], type: type || 'text/plain', octets: corps.length, tronquee })
      const x = extraire(brut, u.href)
      // <meta http-equiv="refresh" content="0; url=…"> sur une page vide : une redirection de plus, revérifiée
      if (x.rafraichir && x.texte.length < 200 && saut < LIMITES.redirections) {
        try {
          u = new URL(x.rafraichir, u)
          continue
        } catch {
          /* adresse illisible : on garde la page */
        }
      }
      if (TITRE_DEFI.test(x.titre) && x.texte.length < 600) return echec('robots', 'Ce site affiche une vérification anti-robots : Lumen ne la contourne pas. Ouvrez la page dans votre navigateur, ou cherchez une autre source.')
      return lue({ url: u.href, demandee, titre: x.titre, description: x.description, langue: x.langue, texte: x.texte, liens: x.liens, type: type || 'text/html', octets: corps.length, tronquee })
    }
    return echec('redirections', `Trop de redirections (plus de ${LIMITES.redirections}).`)
  } catch (e) {
    if (options.signal?.aborted) return echec('delai', 'Lecture annulée.')
    if (signal.aborted) return echec('delai', `La page n'a pas répondu à temps (${Math.round(delai / 1000)} s au plus).`)
    return echec('reseau', `Page injoignable : ${(e as Error).message}`)
  }
}

/** La page telle qu'extraite, avant le choix d'un passage (gardée 10 min pour en lire la suite). */
export type PageBrute = Omit<Page, 'ok' | 'output' | 'complet' | 'suite'>

const TEXTE_GARDE = 200_000
const pagesLues = new Map<string, { page: PageBrute; a: number }>()
function retenirPage(cle: string, page: PageBrute) {
  pagesLues.delete(cle)
  pagesLues.set(cle, { page: { ...page, texte: page.texte.slice(0, TEXTE_GARDE) }, a: Date.now() })
  // 20 pages au plus, aucune de plus de 10 min (les plus anciennes d'abord)
  for (const [k, v] of pagesLues) {
    if (pagesLues.size > 20 || Date.now() - v.a > GARDE_CACHE_MS) pagesLues.delete(k)
    else break
  }
}

function pageLue(p: PageBrute, start?: number): Page {
  const brute = { ...p, texte: p.texte.slice(0, TEXTE_GARDE) }
  const { output, complet, suite } = pageEnTexte(brute, start)
  return { ok: true, ...brute, output, ...(complet !== output ? { complet } : {}), suite }
}

// ---------- lecture d'une page : le passage que lit le modèle

export type Bloc = { debut: number; fin: number; code: boolean; titre: string; niveau: number }

/** Clôture d'un bloc de code ouvert par `ligne` (« ```python » → « ``` »), '' si ce n'en est pas un. */
const cloture = (ligne: string) => /^(`{3,}|~{3,})/.exec(ligne)?.[1] ?? ''

/**
 * Les blocs du texte rendu par `extraire` (séparés par une ligne vide, sauf dans un bloc de code ```), avec leurs titres
 * (« ## Titre ») : on coupe la page entre deux blocs.
 */
export function blocsDe(texte: string): Bloc[] {
  const blocs: Bloc[] = []
  let pos = 0
  let ferme = ''
  let bloc: Bloc | null = null
  for (const l of texte.split('\n')) {
    const fin = pos + l.length
    if (ferme) {
      if (l.trimEnd() === ferme) ferme = ''
    } else if (!l.trim()) {
      if (bloc) blocs.push(bloc)
      bloc = null
    } else {
      if (!bloc) {
        const t = /^(#{1,6}) (.+)$/.exec(l)
        bloc = { debut: pos, fin, code: false, titre: t ? t[2].trim() : '', niveau: t ? t[1].length : 0 }
      }
      ferme = cloture(l)
      if (ferme && bloc.debut === pos) bloc.code = true
    }
    if (bloc) bloc.fin = fin
    pos = fin + 1
  }
  if (bloc) blocs.push(bloc)
  return blocs
}

export type Passage = {
  debut: number
  fin: number
  /** start du passage suivant, null si celui-ci va jusqu'au bout. */
  suite: number | null
  /** Le passage commence au milieu d'un bloc de code : sa ligne d'ouverture (« ```python »), à remettre devant. */
  ouvrir: string
  /** Le passage s'arrête au milieu d'un bloc de code : la clôture à ajouter. */
  fermer: string
  blocs: Bloc[]
}

/**
 * Le passage du texte qui commence à `start` : des blocs entiers jusqu'à `budget` caractères. Le premier bloc, et un
 * bloc de code à cheval sur la limite, sont gardés entiers jusqu'à `maxBloc` caractères ; au-delà (ou un bloc unique
 * énorme, comme un fichier texte), coupé à une fin de ligne, sinon de phrase ou de mot. petiteFin : s'il reste à
 * peine plus d'un passage (un tiers de plus), tout est donné d'un coup.
 */
export function passage(texte: string, start: number, budget: number = LIMITES.sortie, maxBloc: number = LIMITES.bloc, petiteFin = true): Passage {
  const blocs = blocsDe(texte)
  const i = blocs.findIndex((b) => b.fin > start)
  if (i < 0) return { debut: texte.length, fin: texte.length, suite: null, ouvrir: '', fermer: '', blocs }
  const b = blocs[i]
  // start au milieu d'un bloc (suite d'un bloc coupé, ou nombre donné à la main) : depuis le début de sa ligne
  const debut = start <= b.debut ? b.debut : texte.lastIndexOf('\n', start - 1) + 1
  const nl = texte.indexOf('\n', b.debut)
  const ligneOuverture = b.code ? texte.slice(b.debut, nl < 0 ? texte.length : nl) : ''
  const ouvrir = b.code && debut > b.debut ? ligneOuverture : ''
  let fin = b.fin
  let coupe = false
  const dernier = blocs[blocs.length - 1]
  if (petiteFin && dernier.fin - debut <= budget + budget / 3) {
    // Il reste à peine plus qu'un passage : tout, plutôt qu'une petite suite à redemander
    fin = dernier.fin
  } else if (fin - debut > budget && (debut > b.debut || fin - debut > maxBloc)) {
    const lim = debut + budget
    const ligne = texte.lastIndexOf('\n', lim)
    const phrase = texte.lastIndexOf('. ', lim)
    const mot = texte.lastIndexOf(' ', lim)
    fin = ligne > debut + budget / 2 ? ligne : phrase > debut + budget / 2 ? phrase + 1 : mot > debut + budget / 2 ? mot : lim
    coupe = true
  } else {
    let j = i + 1
    while (j < blocs.length && blocs[j].fin - debut <= budget) fin = blocs[j++].fin
    if (j < blocs.length && blocs[j].code && blocs[j].fin - debut <= maxBloc) fin = blocs[j++].fin
    // Pas de titre seul en fin de passage : il ouvre le suivant
    while (j < blocs.length && j - 1 > i && blocs[j - 1].niveau) fin = blocs[--j - 1].fin
  }
  let suite: number | null = null
  if (coupe) {
    suite = fin
    while (suite < texte.length && /\s/.test(texte[suite])) suite++
    if (suite >= texte.length) suite = null
  } else suite = blocs.find((x) => x.debut >= fin)?.debut ?? null
  return { debut, fin, suite, ouvrir, fermer: coupe && b.code ? cloture(ligneOuverture) : '', blocs }
}

const URL_MAX_MODELE = 300

/**
 * Les liens donnés au modèle avec un passage : ceux du texte principal dont le texte apparaît dans ce passage (pas les
 * menus, ni les liens sans texte, ni les adresses de plus de 300 caractères). Page presque sans texte (moins de 500
 * caractères : accueil, liste, sommaire) : les autres liens aussi (20 au plus), ceux des menus seulement sous 200.
 */
function liensDuPassage(p: PageBrute, lu: string, premier: boolean): Lien[] {
  const plat = lu.replace(/\s+/g, ' ')
  // Le texte du lien, en mots entiers (« Map » ne se trouve pas dans « flatMap() »)
  const present = (t: string) => {
    let k = plat.indexOf(t)
    while (k >= 0) {
      if (!/[\p{L}\p{N}_]/u.test(plat[k - 1] ?? '') && !/[\p{L}\p{N}_]/u.test(plat[k + t.length] ?? '')) return true
      k = plat.indexOf(t, k + 1)
    }
    return false
  }
  const vus = new Set<string>()
  const choisis: Lien[] = []
  const prendre = (l: Lien) => {
    if (l.url.length > URL_MAX_MODELE || vus.has(l.url) || !l.texte.trim() || lu.includes(` : ${l.url}`)) return
    vus.add(l.url)
    choisis.push(l)
  }
  for (const l of p.liens) {
    if (choisis.length >= LIMITES.liens) break
    const t = l.texte.replace(/…$/, '').trim()
    if ((!l.zone || l.zone === 'contenu') && t.length >= 2 && present(t)) prendre(l)
  }
  if (premier && p.texte.length < 500)
    for (const l of p.liens) {
      if (choisis.length >= 20) break
      if (l.zone !== 'menu' || p.texte.length < 200) prendre(l)
    }
  return choisis
}

const ligneLien = (l: Lien) => {
  const t = l.texte.trim()
  return !t || t === l.url || t === l.url.replace(/^https?:\/\//, '').replace(/\/$/, '') ? `- ${l.url}` : `- ${t} : ${l.url}`
}

/** Les sections après `suite` (titres « ## »), pour aller droit à la bonne : les niveaux les plus hauts, 10 au plus. */
function sectionsSuivantes(blocs: Bloc[], suite: number): string {
  const titres = blocs.filter((b) => b.niveau && b.debut >= suite)
  if (!titres.length) return ''
  const niveaux = [...new Set(titres.map((t) => t.niveau))].sort((a, b) => a - b)
  let garde = niveaux[0]
  for (const n of niveaux) if (titres.filter((t) => t.niveau <= n).length <= 10) garde = n
  const choisis = titres.filter((t) => t.niveau <= garde)
  const vus = choisis.slice(0, 10).map((t) => `« ${couper(t.titre, 80)} » (start=${t.debut})`)
  return ` Sections suivantes : ${vus.join(' ; ')}${choisis.length > 10 ? ` ; … (${choisis.length - 10} de plus)` : ''}.`
}

/**
 * Le texte que lit le modèle (`output`) pour le passage qui commence à `start`, et ce qu'affiche l'interface
 * (`complet` : le texte entier depuis ce passage, 40 000 caractères au plus, et 50 liens). Sans `start` (lecteurs
 * qui ne savent pas demander la suite : l'appli du téléphone, agent/distant.ts) : un seul passage de 12 000
 * caractères au plus, comme avant, sans renvoi vers web_fetch.
 */
export function pageEnTexte(p: PageBrute, start?: number): { output: string; complet: string; suite: number | null } {
  const parPassages = start !== undefined
  const hote = (() => {
    try {
      return new URL(p.url).hostname
    } catch {
      return p.url
    }
  })()
  const tete = [`${p.titre || hote}\n${p.url}`]
  if (p.description && p.texte.length < 400) tete.push(p.description)
  const coupee = p.tronquee ? `(Page coupée à ${LIMITES.octets / 1048576} Mo.)` : p.longueur ? `(Page trop longue : seuls les ${nombre(TEXTE_GARDE)} premiers caractères sur ${nombre(p.longueur)} sont lisibles ici. Ne compte rien d'après ce début.)` : ''
  if (!p.texte) {
    const vide = "(Aucun texte lisible : la page est peut-être construite par JavaScript, que Lumen n'exécute pas.)"
    const liens = liensDuPassage(p, '', true)
    const output = [...tete, vide, coupee, liens.length ? `Liens (${liens.length} sur ${p.liens.length}) :\n${liens.map(ligneLien).join('\n')}` : ''].filter(Boolean).join('\n\n')
    return { output, complet: output, suite: null }
  }
  const x = parPassages ? passage(p.texte, start) : passage(p.texte, 0, LIMITES.bloc, LIMITES.bloc, false)
  const total = p.texte.length
  if (x.debut >= total) {
    const output = [...tete, `(Rien après le caractère ${start ?? 0} : le texte de la page fait ${total} caractères.)`].join('\n\n')
    return { output, complet: output, suite: null }
  }
  const lu = p.texte.slice(x.debut, x.fin)
  const reprise = x.debut > 0 ? [`[Suite de la page, à partir du caractère ${x.debut} sur ${total}.]`] : p.entete ? [p.entete] : []
  const liens = liensDuPassage(p, lu, x.debut === 0)
  const note =
    x.suite === null
      ? x.debut > 0 ? '[Fin de la page.]' : ''
      : !parPassages
        ? `(Texte coupé ici : ${total - x.fin} caractères de plus.)`
        : p.vue === 'source'
          ? `[Code lu : caractères ${x.debut} à ${x.fin} sur ${total}. Le reste n'est utile que pour un point précis qui te manque : web_fetch avec la même adresse, vue=source et start=${x.suite} (ou un autre endroit).]`
          : `[Passage lu : caractères ${x.debut} à ${x.fin} sur ${total}. Suite : web_fetch avec la même adresse${p.vue ? `, vue=${p.vue}` : ''} et start=${x.suite}.${sectionsSuivantes(x.blocs, x.suite)}]`
  const output = [
    ...tete,
    ...reprise,
    `${x.ouvrir ? `${x.ouvrir}\n` : ''}${lu}${x.fermer ? `\n${x.fermer}` : ''}`,
    coupee,
    liens.length ? `Liens de ce passage (${liens.length}) :\n${liens.map(ligneLien).join('\n')}` : '',
    note,
  ].filter(Boolean).join('\n\n')
  // L'interface : tout le texte depuis ce passage, et les liens de toute la page (texte principal d'abord)
  const affiche = p.texte.slice(x.debut, x.debut + LIMITES.affichage)
  const reste = total - x.debut - affiche.length
  const tous = p.liens.slice(0, LIMITES.liensAffiches)
  const complet = [
    ...tete,
    ...reprise,
    affiche + (reste > 0 ? `\n\n… (${nombre(reste)} caractères de plus, non affichés)` : ''),
    coupee,
    tous.length ? `Liens (${tous.length} sur ${p.liens.length}) :\n${tous.map((l) => `- ${l.texte || '(sans texte)'} : ${l.url}`).join('\n')}` : '',
  ].filter(Boolean).join('\n\n')
  return { output, complet, suite: x.suite }
}

// ---------- lecture d'une page : l'extracteur maison (titre, texte principal, liens)

type Noeud = { nom: string; attrs: Record<string, string>; enfants: (Noeud | string)[]; parent: Noeud | null; prof: number }

const ELEMENTS_VIDES = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'])
/** Contenu brut, jamais lu comme du HTML : title et textarea gardent leur texte, les autres sont sautés. */
const ELEMENTS_BRUTS = new Set(['script', 'style', 'title', 'textarea', 'xmp', 'iframe', 'noembed', 'noframes', 'noscript', 'template', 'svg', 'math', 'plaintext'])
const FERMENT_P = new Set(['address', 'article', 'aside', 'blockquote', 'details', 'div', 'dl', 'fieldset', 'figcaption', 'figure', 'footer', 'form', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hr', 'main', 'menu', 'nav', 'ol', 'p', 'pre', 'section', 'table', 'ul'])
const ARRET_P = new Set(['html', 'body', 'table', 'td', 'th', 'caption', 'button', 'object', 'template'])
const ARRET_LI = new Set(['ul', 'ol', 'menu', 'td', 'th', 'table', 'body', 'html'])
const ARRET_DL = new Set(['dl', 'table', 'body', 'html'])
const ARRET_TR = new Set(['table', 'body', 'html'])
const ARRET_TD = new Set(['tr', 'table', 'body', 'html'])
const ARRET_OPTION = new Set(['select', 'datalist', 'optgroup', 'body', 'html'])
const RIEN = new Set<string>()

const RE_NOM = /^<([a-zA-Z][a-zA-Z0-9:_-]*)/
const RE_FIN = /^<\/([a-zA-Z][a-zA-Z0-9:_-]*)[^>]*>/
const RE_ATTR = /([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g

function lireAttrs(s: string): Record<string, string> {
  const attrs = Object.create(null) as Record<string, string>
  for (const m of s.matchAll(RE_ATTR)) {
    const nom = m[1].toLowerCase()
    if (!(nom in attrs)) attrs[nom] = decoderEntites(m[2] ?? m[3] ?? m[4] ?? '')
  }
  return attrs
}

const estEspace = (c: number) => c === 32 || c === 9 || c === 10 || c === 12 || c === 13

/**
 * Fin d'une balise ouvrante : le « > » qui n'est pas dans une valeur entre guillemets (Wikipédia met des centaines de
 * kilo-octets de JSON, « > » compris, dans ses attributs data-mw). -1 si un guillemet n'est jamais refermé.
 */
function finDeBalise(html: string, k: number): number {
  const n = html.length
  while (k < n) {
    const c = html.charCodeAt(k)
    if (c === 62 /* > */) return k
    if (c === 61 /* = */) {
      k++
      while (k < n && estEspace(html.charCodeAt(k))) k++
      const q = html.charCodeAt(k)
      if (q === 34 /* " */ || q === 39 /* ' */) {
        const f = html.indexOf(q === 34 ? '"' : "'", k + 1)
        if (f < 0) return -1
        k = f + 1
      }
      continue
    }
    k++
  }
  return -1
}

/** Analyseur HTML tolérant : arbre d'éléments et de textes, fermetures implicites usuelles (p, li, td, tr, dt, dd). */
export function analyserHtml(html: string): Noeud {
  const racine: Noeud = { nom: '#document', attrs: Object.create(null) as Record<string, string>, enfants: [], parent: null, prof: 0 }
  let courant = racine
  const texte = (t: string) => {
    if (t) courant.enfants.push(decoderEntites(t))
  }
  const sortirDe = (nd: Noeud) => {
    courant = nd.parent ?? racine
  }
  const ancetre = (noms: string[], arret: Set<string>): Noeud | null => {
    for (let n: Noeud | null = courant; n && n !== racine; n = n.parent) {
      if (noms.includes(n.nom)) return n
      if (arret.has(n.nom)) return null
    }
    return null
  }
  const ouvrir = (nom: string, attrs: Record<string, string>): Noeud => {
    const fermer = (noms: string[], arret: Set<string>) => {
      const a = ancetre(noms, arret)
      if (a) sortirDe(a)
    }
    if (FERMENT_P.has(nom)) fermer(['p'], ARRET_P)
    if (nom === 'li') fermer(['li'], ARRET_LI)
    else if (nom === 'dt' || nom === 'dd') fermer(['dt', 'dd'], ARRET_DL)
    else if (nom === 'tr') fermer(['tr'], ARRET_TR)
    else if (nom === 'td' || nom === 'th') fermer(['td', 'th'], ARRET_TD)
    else if (nom === 'option') fermer(['option'], ARRET_OPTION)
    else if (nom === 'body') fermer(['head'], RIEN)
    const nd: Noeud = { nom, attrs, enfants: [], parent: courant, prof: courant.prof + 1 }
    courant.enfants.push(nd)
    // Au-delà de 500 niveaux (HTML cassé), les éléments restent à plat : pas de récursion sans fin plus loin
    if (!ELEMENTS_VIDES.has(nom) && courant.prof < 500) courant = nd
    return nd
  }
  const fin = (nom: string) => {
    for (let n: Noeud | null = courant; n && n !== racine; n = n.parent) {
      if (n.nom === nom) return sortirDe(n)
    }
  }
  const n = html.length
  let i = 0
  while (i < n) {
    const lt = html.indexOf('<', i)
    if (lt < 0) {
      texte(html.slice(i))
      break
    }
    if (lt > i) texte(html.slice(i, lt))
    i = lt
    const c = html.charCodeAt(lt + 1)
    if (html.startsWith('<!--', lt)) {
      const f = html.indexOf('-->', lt + 4)
      i = f < 0 ? n : f + 3
      continue
    }
    if (c === 33 /* ! */ || c === 63 /* ? */) {
      const f = html.indexOf('>', lt)
      i = f < 0 ? n : f + 1
      continue
    }
    const morceau = html.slice(lt, lt + 256)
    if (c === 47 /* / */) {
      const m = RE_FIN.exec(morceau)
      if (!m) {
        texte('<')
        i = lt + 1
        continue
      }
      fin(m[1].toLowerCase())
      i = lt + m[0].length
      continue
    }
    const m = RE_NOM.exec(morceau)
    // Guillemet jamais refermé : la balise s'arrête au premier « > », comme le ferait un navigateur pressé
    const f = m ? finDeBalise(html, lt + m[0].length) : -1
    const chevron = f >= 0 ? f : m ? html.indexOf('>', lt) : -1
    if (!m || chevron < 0) {
      texte('<')
      i = lt + 1
      continue
    }
    const nom = m[1].toLowerCase()
    const brut = html.slice(lt + m[0].length, chevron)
    const attrs = lireAttrs(brut)
    i = chevron + 1
    if (ELEMENTS_BRUTS.has(nom)) {
      const re = new RegExp(`</${nom}\\s*>`, 'ig')
      re.lastIndex = i
      const f = re.exec(html)
      const contenu = html.slice(i, f ? f.index : n)
      i = f ? f.index + f[0].length : n
      if (nom === 'title' || nom === 'textarea') {
        const nd = ouvrir(nom, attrs)
        nd.enfants.push(decoderEntites(contenu))
        if (courant === nd) sortirDe(nd)
      }
      continue
    }
    const nd = ouvrir(nom, attrs)
    if (/\/\s*$/.test(brut) && courant === nd) sortirDe(nd) // <div/> en XHTML
  }
  return racine
}

const elements = (nd: Noeud) => nd.enfants.filter((e): e is Noeud => typeof e !== 'string')

/** Texte brut d'un élément (sans parcours récursif profond). */
function texteDe(nd: Noeud, ecartes?: Set<Noeud>): string {
  const morceaux: string[] = []
  const pile: (Noeud | string)[] = [nd]
  while (pile.length) {
    const x = pile.pop() as Noeud | string
    if (typeof x === 'string') morceaux.push(x)
    else if (!ecartes?.has(x)) for (let k = x.enfants.length - 1; k >= 0; k--) pile.push(x.enfants[k])
  }
  return espaces(morceaux.join(' '))
}

type Stats = { long: number; liens: number; virgules: number }

/** Longueur du texte, part dans des liens et virgules de chaque élément, calculées une fois de bas en haut. */
function calculerStats(racine: Noeud, ecartes: Set<Noeud>): Map<Noeud, Stats> {
  const stats = new Map<Noeud, Stats>()
  const pile: [Noeud, boolean][] = [[racine, false]]
  while (pile.length) {
    const [nd, vu] = pile.pop() as [Noeud, boolean]
    if (!vu) {
      pile.push([nd, true])
      for (const e of nd.enfants) if (typeof e !== 'string' && !ecartes.has(e)) pile.push([e, false])
      continue
    }
    let long = 0
    let liens = 0
    let virgules = 0
    for (const e of nd.enfants) {
      if (typeof e === 'string') {
        const t = e.replace(/\s+/g, ' ')
        if (t.trim()) long += t.length
        for (let k = 0; k < t.length; k++) if (t[k] === ',' || t[k] === '，') virgules++
      } else if (!ecartes.has(e)) {
        const s = stats.get(e)
        if (s) {
          long += s.long
          liens += s.liens
          virgules += s.virgules
        }
      }
    }
    stats.set(nd, { long, liens: nd.nom === 'a' ? long : liens, virgules })
  }
  return stats
}

const TOUJOURS_ECARTES = new Set(['nav', 'aside', 'button', 'select', 'input', 'option', 'dialog', 'object', 'embed', 'video', 'audio', 'canvas', 'picture', 'img', 'map', 'head', 'label'])
const ROLES_ECARTES = /^(navigation|banner|contentinfo|complementary|dialog|alertdialog|menu|menubar|search|toolbar|tablist)$/i
const A_ECARTER = /cookie|consent|gdpr|banner|bandeau|popup|modal|newsletter|subscribe|share|sharing|social|sidebar|related|comment|breadcrumb|advert|promo|sponsor|footer|header|navbar|navbox|menu|skip-link|sr-only|visually-hidden|masthead|toolbar|pagination|widget|outbrain|taboola|reflist|reference|mw-editsection|noprint/i
const A_GARDER = /article|body|content|main|post|entry|story|text|prose|markdown|mw-parser-output|h-entry|hentry/i
const POSITIF = /article|body|content|entry|hentry|h-entry|main|page|post|text|blog|story|prose|markdown|mw-parser-output/i
const NEGATIF = /comment|com-|contact|footer|footnote|reference|citation|bibliograph|masthead|media|meta|outbrain|promo|related|scroll|share|shoutbox|sidebar|skyscraper|sponsor|shopping|tags|tool|widget|menu|nav|banner|cookie|social/i

/** Éléments à laisser de côté : menus, boîtes, masqués ; strict = aussi d'après leurs classes (« sidebar », « cookie »…). */
function marquerEcartes(racine: Noeud, strict: boolean): Set<Noeud> {
  const ecartes = new Set<Noeud>()
  const pile: [Noeud, boolean][] = [[racine, false]]
  while (pile.length) {
    const [nd, dansArticle] = pile.pop() as [Noeud, boolean]
    const a = nd.attrs
    const nom = nd.nom
    let ecarter =
      TOUJOURS_ECARTES.has(nom) ||
      ((nom === 'header' || nom === 'footer') && !dansArticle) ||
      'hidden' in a ||
      a['aria-hidden'] === 'true' ||
      /display\s*:\s*none|visibility\s*:\s*hidden/i.test(a.style ?? '') ||
      ROLES_ECARTES.test(a.role ?? '')
    if (!ecarter && strict && !['#document', 'html', 'body', 'main', 'article'].includes(nom)) {
      const marque = `${a.class ?? ''} ${a.id ?? ''}`
      ecarter = A_ECARTER.test(marque) && !A_GARDER.test(marque)
      // Renvois de Sphinx (<a class="reference internal">, documentation Python, Read the Docs) : des mots du texte, pas
      // une liste de références
      if (ecarter && (nom === 'a' || nom === 'code') && !A_ECARTER.test(marque.replace(/references?/gi, ''))) ecarter = false
    }
    if (ecarter) {
      ecartes.add(nd)
      continue
    }
    const dedans = dansArticle || nom === 'article' || nom === 'main' || a.role === 'main'
    for (const e of elements(nd)) pile.push([e, dedans])
  }
  return ecartes
}

/** Ce qui compte comme un paragraphe (comme Readability : pas les <li>, sinon une liste de références l'emporte sur l'article). */
const PARAGRAPHES = new Set(['p', 'pre', 'td', 'blockquote', 'dd'])
const BLOCS = new Set([...FERMENT_P, 'li', 'dd', 'dt', 'tr', 'td', 'th', 'tbody', 'thead', 'tfoot', 'caption', 'body', 'br'])

function poidsClasse(nd: Noeud): number {
  const marque = `${nd.attrs.class ?? ''} ${nd.attrs.id ?? ''}`
  if (!marque.trim()) return 0
  return (POSITIF.test(marque) ? 25 : 0) - (NEGATIF.test(marque) ? 25 : 0)
}

function poidsBalise(nom: string): number {
  if (nom === 'article') return 10
  if (nom === 'main') return 8
  if (nom === 'div') return 5
  if (nom === 'section') return 2
  if (nom === 'pre' || nom === 'td' || nom === 'blockquote') return 3
  if (['address', 'ol', 'ul', 'dl', 'dd', 'dt', 'li', 'form'].includes(nom)) return -3
  if (/^h[1-6]$/.test(nom) || nom === 'th') return -5
  return 0
}

/** Le contenu principal, à la façon de Readability : on note les paragraphes et on remonte leurs points aux ancêtres. */
function contenuPrincipal(racine: Noeud, ecartes: Set<Noeud>, stats: Map<Noeud, Stats>): Noeud[] {
  const scores = new Map<Noeud, number>()
  const ajouter = (nd: Noeud, s: number) => scores.set(nd, (scores.get(nd) ?? poidsBalise(nd.nom) + poidsClasse(nd)) + s)
  const pile: Noeud[] = [racine]
  let corps: Noeud | null = null
  while (pile.length) {
    const nd = pile.pop() as Noeud
    if (nd.nom === 'body') corps ??= nd
    const enfants = elements(nd).filter((e) => !ecartes.has(e))
    for (const e of enfants) pile.push(e)
    const commeParagraphe = PARAGRAPHES.has(nd.nom) || ((nd.nom === 'div' || nd.nom === 'section') && !enfants.some((e) => BLOCS.has(e.nom)))
    if (!commeParagraphe) continue
    const s = stats.get(nd)
    if (!s || s.long < 25) continue
    const points = 1 + s.virgules + Math.min(3, Math.floor(s.long / 100))
    let anc = nd.parent
    for (let niveau = 0; anc && anc !== racine && niveau < 4; niveau++, anc = anc.parent) ajouter(anc, points / (niveau === 0 ? 1 : niveau === 1 ? 2 : niveau * 3))
  }
  let meilleur: Noeud | null = null
  let note = 0
  const finale = (nd: Noeud) => {
    const s = stats.get(nd)
    return (scores.get(nd) ?? 0) * (s && s.long ? 1 - s.liens / s.long : 0)
  }
  for (const nd of scores.keys()) {
    const f = finale(nd)
    if (f > note) {
      note = f
      meilleur = nd
    }
  }
  if (!meilleur) return corps ? [corps] : [racine]
  // Les frères du meilleur qui ont aussi du contenu (articles découpés en plusieurs blocs)
  const parent = meilleur.parent
  if (!parent) return [meilleur]
  const seuil = Math.max(10, note * 0.2)
  return elements(parent).filter((f) => {
    if (f === meilleur) return true
    if (ecartes.has(f)) return false
    const s = stats.get(f)
    if (!s || !s.long) return false
    const densite = s.liens / s.long
    if (finale(f) >= seuil) return true
    return f.nom === 'p' && ((s.long > 80 && densite < 0.25) || (s.long > 0 && densite === 0 && /\.( |$)/.test(texteDe(f))))
  })
}

const BOITES = new Set(['ul', 'ol', 'div', 'section', 'table', 'dl', 'form'])

/**
 * Un tableau de données (ou la boîte qui ne contient que lui) : des cellules d'en-tête <th>, ou au moins deux lignes de
 * deux cellules. Gardé même s'il n'est fait que de liens (la table des convertisseurs de discord.py : des renvois).
 */
function tableauDeDonnees(nd: Noeud): boolean {
  if (nd.nom !== 'table') {
    const seuls = elements(nd)
    return seuls.length === 1 && seuls[0].nom === 'table' && tableauDeDonnees(seuls[0])
  }
  let lignes = 0
  const pile = elements(nd)
  for (let k = 0; pile.length && k < 5000; k++) {
    const x = pile.pop() as Noeud
    if (x.nom === 'th') return true
    if (x.nom === 'tr' && elements(x).filter((c) => c.nom === 'td').length >= 2 && ++lignes >= 2) return true
    if (x.nom !== 'table' && x.nom !== 'tr') pile.push(...elements(x))
    else if (x.nom === 'tr') pile.push(...elements(x).filter((c) => c.nom === 'th'))
  }
  return false
}
const SANS_TEXTE = new Set(['head', 'title', 'meta', 'link', 'base', 'img', 'br', 'hr', 'input', 'textarea'])

const LANGUES_CODE = [/\blanguage-([\w+#-]+)/i, /\blang-([\w+#-]+)/i, /\bhighlight-(?:source|text)-([\w+#-]+)/i, /\bhighlight-([\w+#-]+)/i, /\bbrush:\s*([\w+#-]+)/i]
const SANS_LANGUE = /^(default|none|text|plain|plaintext|nohighlight|notranslate|source|text-plain)$/i

/** Langage d'un bloc <pre> d'après ses classes, celles de son <code> ou de ses parents (Prism, Sphinx, GitHub, MDN). */
function langageCode(pre: Noeud): string {
  const marques = [pre.attrs.class, ...elements(pre).filter((e) => e.nom === 'code').map((e) => e.attrs.class), pre.parent?.attrs.class, pre.parent?.parent?.attrs.class]
  for (const m of marques) {
    if (!m) continue
    for (const re of LANGUES_CODE) {
      const l = re.exec(m)?.[1]
      if (l && !SANS_LANGUE.test(l)) return l.toLowerCase()
    }
  }
  return ''
}

/** Bloc de code entre ``` (ou plus de ` si le code en contient), avec son langage s'il est connu. */
function blocDeCode(code: string, langage: string): string {
  if (!code.trim()) return ''
  let f = '```'
  while (code.includes(f)) f += '`'
  return `${f}${langage}\n${code}\n${f}`
}

/**
 * Le texte des éléments choisis, mis en forme légère : titres « ## », listes « - », cellules « | », blocs de code entre
 * ``` (gardés tels quels).
 */
function rendre(noeuds: Noeud[], ecartes: Set<Noeud>, stats: Map<Noeud, Stats>): string {
  const out: string[] = []
  const blocs: { code: string; langage: string }[] = []
  let dansPre = 0
  // Dans une cellule de tableau, les paragraphes et boîtes (<td><p>…</p></td> de Sphinx) ne coupent pas la ligne
  let cellule = 0
  const saut = () => (cellule ? ' ' : '\n\n')
  const pile: (Noeud | string | { fin: Noeud })[] = [...noeuds].reverse()
  while (pile.length) {
    const x = pile.pop() as Noeud | string | { fin: Noeud }
    if (typeof x === 'string') {
      out.push(dansPre ? x : x.replace(/\s+/g, ' '))
      continue
    }
    if ('fin' in x) {
      const nom = x.fin.nom
      if (nom === 'pre') {
        dansPre--
        const debut = out.lastIndexOf('\u0001')
        const code = out.splice(debut).slice(1).join('')
        // <pre> dans un <pre> : son texte reste dans le bloc qui l'entoure
        if (dansPre) out.push(code)
        else {
          blocs.push({ code: code.replace(/^\n+|\s+$/g, ''), langage: langageCode(x.fin) })
          out.push(`\n\n\u0002${blocs.length - 1}\u0002\n\n`)
        }
      } else if (nom === 'td' || nom === 'th') {
        cellule-- // rien d'autre : la cellule suivante ajoute « | »
      } else if (nom === 'li' || nom === 'dt' || nom === 'dd') out.push('\n')
      else if (nom === 'tr' || nom === 'thead' || nom === 'tbody' || nom === 'tfoot') {
        /* ligne : la suivante commence par un saut de ligne, sans ligne vide entre les deux (le tableau reste un bloc) */
      } else if (BLOCS.has(nom) || /^h[1-6]$/.test(nom)) out.push(saut())
      continue
    }
    const nd = x
    if (ecartes.has(nd)) continue
    const nom = nd.nom
    if (nom === 'br') {
      out.push('\n')
      continue
    }
    if (nom === 'hr') {
      out.push('\n\n')
      continue
    }
    if (SANS_TEXTE.has(nom)) continue
    // Boîtes faites surtout de liens (« Lire aussi », sommaires, menus restés là) : laissées de côté, sauf les tableaux
    // de données (la table des convertisseurs de discord.py n'est faite que de renvois)
    const s = stats.get(nd)
    if (BOITES.has(nom) && s && s.long > 0 && s.liens / s.long > 0.5 && !dansPre && !tableauDeDonnees(nd)) continue
    if (/^h[1-6]$/.test(nom)) out.push(cellule ? ' ' : `\n\n${'#'.repeat(Number(nom[1]))} `)
    else if (nom === 'li') out.push('\n- ')
    else if (nom === 'tr' || nom === 'dt') out.push('\n')
    else if (nom === 'thead' || nom === 'tbody' || nom === 'tfoot') {
      /* rien : les lignes suivent */
    }
    else if (nom === 'dd') out.push('\n  ')
    else if (nom === 'td' || nom === 'th') {
      cellule++
      const freres = nd.parent ? elements(nd.parent) : []
      if (freres.indexOf(nd) > 0) out.push(' | ')
    } else if (nom === 'pre') {
      dansPre++
      out.push('\u0001')
    } else if (BLOCS.has(nom)) out.push(saut())
    pile.push({ fin: nd })
    for (let k = nd.enfants.length - 1; k >= 0; k--) pile.push(nd.enfants[k])
  }
  return out
    .join('')
    .replace(/[\u0001]/g, '')
    .replace(/[ \t\f\v ​]+/g, ' ')
    .replace(/ *\n */g, '\n')
    .replace(/^- *$/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
    // Les blocs de code, tels quels (lignes vides comprises) ; un bloc vide ne laisse pas de trou
    .replace(/\n*\u0002(\d+)\u0002\n*/g, (_m, k: string) => {
      const b = blocs[Number(k)]
      const code = b ? blocDeCode(b.code, b.langage) : ''
      return code ? `\n\n${code}\n\n` : '\n\n'
    })
    // Étiquette de langage affichée juste avant le bloc (« js » chez MDN, « Python » ailleurs) : déjà sur la ligne ```
    .replace(/(^|\n)([\w+#.-]{1,15})\n\n(`{3,})([\w+#.-]+)\n/g, (m, a: string, etiquette: string, f: string, langage: string) =>
      etiquette.toLowerCase() === langage ? `${a}${f}${langage}\n` : m,
    )
    .trim()
}

/**
 * Page d'accueil, catalogue, planning, sommaire : presque tout le texte est dans des liens, que l'extracteur laisse de côté
 * (une boîte de liens ressemble à un menu). Il ne restait qu'un bloc au hasard : 331 caractères sur 27 000 pour l'accueil
 * du Monde, 57 pour un planning de 199 sorties. Mesuré : ces pages gardent moins de 12 % de leur texte visible, les
 * articles plus de 70 %. On ajoute alors les liens eux-mêmes, à la suite du texte (donc lus par passages, comme lui).
 */
function avecListe(texte: string, visible: number, liens: Lien[]): string {
  if (visible < 1200 || texte.length >= visible * 0.25) return texte
  const utiles = liens.filter((l) => l.zone !== 'menu' && l.texte.trim().length >= 3 && l.url.length <= URL_MAX_MODELE)
  if (utiles.length < 15) return texte
  return [
    texte,
    `## Liens de la page (${utiles.length})`,
    "(Page d'accueil ou de liste : l'essentiel est dans ces liens, le texte au-dessus n'en est qu'un bloc.)",
    // Par groupes de 10 (une ligne vide entre deux) : un passage s'arrête entre deux blocs, une liste d'un seul tenant
    // serait renvoyée en entier au passage suivant
    ...Array.from({ length: Math.ceil(utiles.length / 10) }, (_, k) => utiles.slice(k * 10, k * 10 + 10).map((l) => `- ${l.texte.trim()} : ${l.url}`).join('\n')),
  ].filter(Boolean).join('\n\n')
}

export type Extraction = { titre: string; description: string; langue: string; texte: string; liens: Lien[]; rafraichir: string | null }

/** Titre, description, texte principal et liens d'une page HTML (adresses des liens rendues absolues). */
export function extraire(html: string, url: string): Extraction {
  const racine = analyserHtml(html)
  // Une passe sur tout le document : titre, méta, base, langue, liens
  let titre = ''
  let h1 = ''
  let langue = ''
  let base = url
  let rafraichir: string | null = null
  const meta: Record<string, string> = {}
  const ancres: Noeud[] = []
  const pile: Noeud[] = [racine]
  let baseVue = false
  while (pile.length) {
    const nd = pile.pop() as Noeud
    const a = nd.attrs
    if (nd.nom === 'title' && !titre) titre = texteDe(nd)
    else if (nd.nom === 'h1' && !h1) h1 = texteDe(nd)
    else if (nd.nom === 'html' && a.lang) langue = a.lang
    else if (nd.nom === 'base' && a.href && !baseVue) {
      baseVue = true
      try {
        const b = new URL(a.href, url)
        if (b.protocol === 'http:' || b.protocol === 'https:') base = b.href
      } catch {
        /* base illisible : l'adresse de la page */
      }
    } else if (nd.nom === 'meta') {
      const cle = (a.property || a.name || '').toLowerCase()
      if (cle && a.content && !(cle in meta)) meta[cle] = a.content
      if ((a['http-equiv'] ?? '').toLowerCase() === 'refresh') {
        const m = /^\s*(\d+)\s*[;,]\s*url\s*=\s*['"]?([^'"]+)/i.exec(a.content ?? '')
        if (m && Number(m[1]) <= 5) rafraichir = m[2].trim()
      }
    } else if (nd.nom === 'a' && a.href) ancres.push(nd)
    for (let k = nd.enfants.length - 1; k >= 0; k--) {
      const e = nd.enfants[k]
      if (typeof e !== 'string') pile.push(e)
    }
  }
  // Texte principal : nettoyage strict ; s'il donne moins de 250 caractères, nettoyage plus large, puis tout le corps,
  // gardés seulement s'ils donnent nettement plus de texte (une page courte reste propre)
  let texte = ''
  let contenu: Noeud[] = []
  let ecartesContenu = new Set<Noeud>()
  let ecartesStricts = new Set<Noeud>()
  let visible = 0 // tout le texte de la page hors menus et bandeaux, liens compris
  const garder = (t: string, c: Noeud[], e: Set<Noeud>) => {
    if (!texte || t.length > texte.length * 1.5 + 100) {
      texte = t
      contenu = c
      ecartesContenu = e
    }
  }
  for (const strict of [true, false]) {
    const ecartes = marquerEcartes(racine, strict)
    if (strict) ecartesStricts = ecartes
    const stats = calculerStats(racine, ecartes)
    if (strict) visible = stats.get(racine)?.long ?? 0
    const c = contenuPrincipal(racine, ecartes, stats)
    garder(rendre(c, ecartes, stats), c, ecartes)
    if (texte.length >= 250) break
    if (!strict) {
      const corps = elements(racine).flatMap((e) => (e.nom === 'html' ? elements(e) : [e])).filter((e) => e.nom === 'body')
      const tout = corps.length ? corps : [racine]
      garder(rendre(tout, ecartes, stats), tout, ecartes)
    }
  }
  // Liens : ceux du contenu principal d'abord, puis le reste de la page, puis les menus, en-têtes, pieds de page et
  // bandeaux (zone « menu ») ; http(s) seulement, sans ancre, sans doublon
  const dansContenu = new Set<Noeud>()
  for (const c of contenu) {
    const p: Noeud[] = [c]
    while (p.length) {
      const nd = p.pop() as Noeud
      if (nd.nom === 'a') dansContenu.add(nd)
      for (const e of elements(nd)) if (!ecartesContenu.has(e)) p.push(e)
    }
  }
  const dansMenu = new Set<Noeud>()
  const pileMenu: [Noeud, boolean][] = [[racine, false]]
  while (pileMenu.length) {
    const [nd, menu] = pileMenu.pop() as [Noeud, boolean]
    const m = menu || ecartesStricts.has(nd)
    if (m && nd.nom === 'a') dansMenu.add(nd)
    for (const e of elements(nd)) pileMenu.push([e, m])
  }
  const zone = (nd: Noeud): 'contenu' | 'page' | 'menu' => (dansContenu.has(nd) ? 'contenu' : dansMenu.has(nd) ? 'menu' : 'page')
  const page = url.replace(/#.*$/, '')
  const vus = new Set<string>()
  const liens: Lien[] = []
  for (const nd of [...ancres.filter((x) => zone(x) === 'contenu'), ...ancres.filter((x) => zone(x) === 'page'), ...ancres.filter((x) => zone(x) === 'menu')]) {
    const href = nd.attrs.href.trim()
    if (!href || href.startsWith('#') || /^(javascript|mailto|tel|data|blob):/i.test(href)) continue
    let cible: URL
    try {
      cible = new URL(href, base)
    } catch {
      continue
    }
    if (cible.protocol !== 'http:' && cible.protocol !== 'https:') continue
    cible.hash = ''
    if (cible.href === page || vus.has(cible.href)) continue
    vus.add(cible.href)
    liens.push({ url: cible.href, texte: couper(texteDe(nd) || nd.attrs.title || nd.attrs['aria-label'] || '', 120), zone: zone(nd) })
    if (liens.length >= 200) break
  }
  texte = avecListe(texte, visible, liens)
  const choisi = espaces(meta['og:title'] || titre || h1)
  return {
    titre: choisi.length < 3 && h1 ? espaces(h1) : choisi,
    description: espaces(meta.description || meta['og:description'] || ''),
    langue,
    texte,
    liens,
    rafraichir,
  }
}

// ---------- route du pont (agent/bridge.ts)

type Send = (res: ServerResponse, status: number, data: unknown) => void

const objet = (v: unknown): Obj => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {})

/** Routes /agent/web/… (le jeton est vérifié par le pont avant l'appel) : voir l'en-tête du fichier. */
export async function routeWeb(req: IncomingMessage, res: ServerResponse, send: Send, readBody: (req: IncomingMessage) => Promise<unknown>) {
  const u = new URL(req.url ?? '/', 'http://127.0.0.1')
  // « Arrêter » dans Lumen (ou page rechargée) : la recherche ou la lecture s'arrête aussi
  const ctl = new AbortController()
  res.on('close', () => {
    if (!res.writableEnded) ctl.abort()
  })
  try {
    if (u.pathname === '/agent/web/search' && req.method === 'POST') {
      const b = objet(await readBody(req))
      const r = await rechercher(String(b.query ?? ''), {
        max: Number(b.max_results) || 5,
        ville: typeof b.ville === 'string' ? b.ville : undefined,
        signal: ctl.signal,
      })
      return send(res, 200, r)
    }
    if (u.pathname === '/agent/web/fetch' && req.method === 'POST') {
      const b = objet(await readBody(req))
      return send(res, 200, await lirePage(String(b.url ?? ''), { signal: ctl.signal, start: Number(b.start) || 0, vue: vueDe(b.vue) }))
    }
    if (u.pathname === '/agent/web/reglages') {
      if (req.method === 'GET') return send(res, 200, await reglagesWeb())
      if (req.method === 'POST') {
        const b = objet(await readBody(req))
        await enregistrerCles(objet(b.cles))
        return send(res, 200, await reglagesWeb())
      }
    }
    return send(res, 404, { ok: false, output: 'Introuvable' })
  } catch (e) {
    return send(res, (e as { status?: number }).status ?? 500, { ok: false, output: `Recherche web : ${(e as Error).message}` })
  }
}
