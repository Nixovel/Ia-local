// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Modèles en ligne, avec la clé d'API de l'utilisateur : Claude (Anthropic), GPT (OpenAI), Gemini (Google), Mistral,
 * DeepSeek, Grok (xAI), Groq, OpenRouter, ou toute API au format d'OpenAI. À côté des modèles locaux, jamais à leur place.
 *
 * Contrairement au reste de Lumen, ces modèles ne tournent PAS sur cet ordinateur : chaque message (historique, images,
 * résultats des outils compris) part chez le fournisseur choisi, qui le traite selon ses propres conditions et le facture
 * à son tarif. L'interface le dit partout où l'on choisit un de ces modèles. Les outils (mode Agent, Web, Labo) restent
 * ceux de cet ordinateur : le fournisseur ne fait que générer le texte et demander des actions, validées ici comme pour un
 * modèle local. Rien ne part chez un fournisseur tant qu'on n'a pas choisi un de ses modèles et écrit, sauf la demande de
 * la liste de ses modèles (avec sa clé). Jamais de préchauffage (src/chat.ts) : il serait facturé.
 *
 * Moteur « api/ » de l'interface (src/lib/ollama.ts) : les modèles s'appellent « api/<fournisseur>/<modèle> » et passent
 * par /api-en-ligne/api/…, sous la forme de l'API du moteur de Lumen (celle d'Ollama) :
 *   GET  /api-en-ligne/api/tags     modèles des fournisseurs actifs (liste de chacun relue toutes les 10 min)
 *   GET  /api-en-ligne/api/ps       aucun : rien n'est chargé sur cet ordinateur
 *   POST /api-en-ligne/api/show     capacités et taille du contexte
 *   POST /api-en-ligne/api/chat     discussion en flux NDJSON (ou rassemblée si stream false) : texte, réflexion (Claude),
 *                                   appels d'outils, images ; traduite vers l'API Messages d'Anthropic ou vers les
 *                                   « chat completions » d'OpenAI
 *   POST /api-en-ligne/api/generate charger, décharger : sans objet ici, { done: true }
 * Réglages (Réglages → « Modèles en ligne », src/components/ApiEnLigne.tsx), en-tête x-lumen-api obligatoire :
 *   GET  /api-en-ligne/reglages                        fournisseurs connus et configurés (clé masquée : « …abcd »)
 *   POST /api-en-ligne/reglages {id, cle?, url?, nom?, actif?}  ajoute ou modifie ; une nouvelle clé est essayée d'abord
 *   POST /api-en-ligne/retirer {id}                    oublie le fournisseur et sa clé
 * Garde : connexion locale, Host local, Origin exactement celui de Lumen, requêtes qui agissent en JSON seulement : une
 * autre page ne peut ni lire les clés ni lancer une requête payante.
 *
 * Clés : <LUMEN_ETAT_DIR ou ~/.lumen>/api-en-ligne/fournisseurs.json (droits 600). Jamais renvoyées à la page, jamais
 * écrites dans un journal ni dans un message d'erreur.
 */
import type { Plugin } from 'vite'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { ETAT_DIR } from './bibliotheque'

const DOSSIER = path.join(ETAT_DIR, 'api-en-ligne')
const FICHIER = path.join(DOSSIER, 'fournisseurs.json')
const PREFIXE = 'api/'
const MAX_CORPS = 64 * 1024 * 1024
const LISTE_VALIDE_MS = 10 * 60_000
const DELAI_LISTE_MS = 8000
/** Plus de nouvelles du fournisseur pendant ce temps au milieu d'une réponse : on abandonne. */
const SILENCE_MAX_MS = 180_000

type Obj = Record<string, unknown>
type Genre = 'anthropic' | 'openai'

type Fournisseur = {
  /** Identifiant dans le nom des modèles : « api/<id>/… » (lettres, chiffres, tirets). */
  id: string
  genre: Genre
  nom: string
  /** Adresse de l'API (sans « /chat/completions » ni « /v1/messages »). */
  url: string
  cle: string
  actif: boolean
}

type Connu = { id: string; genre: Genre; nom: string; url: string; aide: string; usage?: boolean }

/** Fournisseurs connus ; « usage » : demande le compte des jetons dans le flux (stream_options), qu'ils acceptent. */
const CONNUS: Connu[] = [
  { id: 'anthropic', genre: 'anthropic', nom: 'Anthropic (Claude)', url: 'https://api.anthropic.com', aide: 'console.anthropic.com → API Keys (clé « sk-ant-… »)' },
  { id: 'openai', genre: 'openai', nom: 'OpenAI (GPT)', url: 'https://api.openai.com/v1', aide: 'platform.openai.com → API keys (clé « sk-… »)', usage: true },
  { id: 'google', genre: 'openai', nom: 'Google (Gemini)', url: 'https://generativelanguage.googleapis.com/v1beta/openai', aide: 'aistudio.google.com → Get API key' },
  { id: 'mistral', genre: 'openai', nom: 'Mistral AI', url: 'https://api.mistral.ai/v1', aide: 'console.mistral.ai → API Keys' },
  { id: 'deepseek', genre: 'openai', nom: 'DeepSeek', url: 'https://api.deepseek.com/v1', aide: 'platform.deepseek.com → API keys', usage: true },
  { id: 'xai', genre: 'openai', nom: 'xAI (Grok)', url: 'https://api.x.ai/v1', aide: 'console.x.ai → API Keys', usage: true },
  { id: 'groq', genre: 'openai', nom: 'Groq', url: 'https://api.groq.com/openai/v1', aide: 'console.groq.com → API Keys', usage: true },
  { id: 'openrouter', genre: 'openai', nom: 'OpenRouter', url: 'https://openrouter.ai/api/v1', aide: 'openrouter.ai → Keys (des centaines de modèles, une seule clé)', usage: true },
]
const connu = (id: string) => CONNUS.find((c) => c.id === id)

const ID = /^[a-z0-9][a-z0-9-]{0,30}$/
/** https partout ; http seulement vers cet ordinateur (serveur local au format d'OpenAI, essais). */
function urlValide(u: string): boolean {
  try {
    const x = new URL(u)
    return x.protocol === 'https:' || (x.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(x.hostname))
  } catch {
    return false
  }
}
const sansBarre = (u: string) => u.replace(/\/+$/, '')

// ---------- état sur disque

let fournisseurs: Fournisseur[] = []
let lecture: Promise<void> | null = null

function lireEtat(): Promise<void> {
  lecture ??= fs
    .readFile(FICHIER, 'utf8')
    .then((t) => {
      const j = JSON.parse(t) as { fournisseurs?: Partial<Fournisseur>[] }
      fournisseurs = (j.fournisseurs ?? [])
        .filter((f) => typeof f.id === 'string' && ID.test(f.id) && typeof f.cle === 'string' && typeof f.url === 'string' && urlValide(f.url))
        .map((f) => ({
          id: f.id!,
          genre: f.genre === 'anthropic' ? 'anthropic' : 'openai',
          nom: typeof f.nom === 'string' && f.nom.trim() ? f.nom.trim().slice(0, 60) : f.id!,
          url: sansBarre(f.url!),
          cle: f.cle!,
          actif: f.actif !== false,
        }))
    })
    .catch(() => void (fournisseurs = []))
  return lecture
}

let ecriture: Promise<void> = Promise.resolve()
function ecrireEtat(): Promise<void> {
  const contenu = JSON.stringify({ fournisseurs }, null, 2)
  ecriture = ecriture
    .then(async () => {
      await fs.mkdir(DOSSIER, { recursive: true, mode: 0o700 })
      const tmp = `${FICHIER}.${process.pid}.tmp`
      await fs.writeFile(tmp, contenu, { mode: 0o600 })
      await fs.rename(tmp, FICHIER)
    })
    .catch(() => undefined)
  return ecriture
}

// ---------- appels aux fournisseurs

function entetes(f: Fournisseur): Record<string, string> {
  return f.genre === 'anthropic'
    ? { 'x-api-key': f.cle, 'anthropic-version': '2023-06-01', 'content-type': 'application/json' }
    : { authorization: `Bearer ${f.cle}`, 'content-type': 'application/json' }
}

/** Message d'erreur lisible, sans jamais la clé. */
function erreurDe(f: Fournisseur, statut: number, texte: string): string {
  let detail = ''
  try {
    const j = JSON.parse(texte) as Obj
    const e = (j.error ?? j) as Obj | string
    detail = typeof e === 'string' ? e : String(e.message ?? e.type ?? '')
  } catch {
    detail = texte.slice(0, 200)
  }
  detail = detail.replaceAll(f.cle, '…').trim()
  const quoi =
    statut === 401 || statut === 403
      ? `clé refusée par ${f.nom}`
      : statut === 402 || /credit|balance|billing|quota/i.test(detail)
        ? `crédit épuisé ou facturation à régler chez ${f.nom}`
        : statut === 429
          ? `trop de requêtes, ou limite atteinte chez ${f.nom}`
          : statut === 404
            ? `modèle inconnu de ${f.nom}`
            : `${f.nom} répond ${statut}`
  return detail ? `${quoi[0].toUpperCase()}${quoi.slice(1)} : ${detail}` : `${quoi[0].toUpperCase()}${quoi.slice(1)}.`
}

/** contexte : fenêtre en jetons ; sortie : réponse la plus longue permise (donnés par la liste d'Anthropic, d'OpenRouter). */
const nombre = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)

type Modele = { id: string; titre: string; contexte?: number; sortie?: number }

/** Les appels qui ne servent pas à discuter (images, voix, plongements, modération…) sont écartés. */
const PAS_DISCUSSION = /(embed|tts|whisper|transcri|dall-e|davinci|babbage|moderation|realtime|audio|imagen|image|veo|sora|search|ocr|aqa|rerank|guard|computer-use)/i

async function listerModeles(f: Fournisseur): Promise<Modele[]> {
  const url = f.genre === 'anthropic' ? `${f.url}/v1/models?limit=100` : `${f.url}/models`
  const rep = await fetch(url, { headers: entetes(f), signal: AbortSignal.timeout(DELAI_LISTE_MS) })
  const texte = await rep.text()
  if (!rep.ok) throw new Error(erreurDe(f, rep.status, texte))
  const j = JSON.parse(texte) as { data?: Obj[]; models?: Obj[] }
  const liste = (j.data ?? j.models ?? []).filter((m) => typeof m.id === 'string' || typeof m.name === 'string')
  return liste
    .map((m) => {
      const id = String(m.id ?? m.name).replace(/^models\//, '')
      const titre = String(m.display_name ?? (f.id === 'openrouter' ? m.name : '') ?? '') || id
      const contexte = nombre(m.max_input_tokens) ?? nombre(m.context_length)
      const sortie = nombre(m.max_tokens) ?? nombre((m.top_provider as Obj | undefined)?.max_completion_tokens)
      return { id, titre, contexte, sortie }
    })
    .filter((m) => m.id && !PAS_DISCUSSION.test(m.id))
}

const listes = new Map<string, { quand: number; modeles: Modele[]; erreur: string | null; enCours?: Promise<void> }>()

/** Liste d'un fournisseur, gardée 10 min ; en échec, la dernière bonne reste (avec l'erreur notée). */
async function modelesDe(f: Fournisseur, forcer = false): Promise<Modele[]> {
  const cle = `${f.id}\n${f.url}\n${f.cle}`
  let e = listes.get(cle)
  if (!e) listes.set(cle, (e = { quand: 0, modeles: [], erreur: null }))
  const entree = e
  if (forcer || Date.now() - entree.quand > LISTE_VALIDE_MS) {
    entree.enCours ??= listerModeles(f)
      .then(
        (m) => Object.assign(entree, { modeles: m, erreur: null }),
        (err: Error) => Object.assign(entree, { erreur: err.message }),
      )
      .then(() => {
        entree.quand = Date.now()
        entree.enCours = undefined
      })
    await entree.enCours
  }
  return entree.modeles
}

const erreurListe = (f: Fournisseur) => listes.get(`${f.id}\n${f.url}\n${f.cle}`)?.erreur ?? null

// ---------- capacités (d'après le nom : les API ne les disent pas toutes)

/**
 * Familles de Claude, pour la réflexion et les réglages permis (API Messages, version 2023-06-01) :
 *  - « toujours » : Claude 5 (Opus, Sonnet, Haiku), Fable, Mythos — la réflexion ne se coupe pas (thinking « disabled »
 *    refusé), elle se dose par output_config.effort ; ni temperature ni top_p (refusés) ;
 *  - « adaptative » : Opus et Sonnet 4.6 à 4.9 — thinking { type: adaptive } ; sans le paramètre, pas de réflexion ;
 *    ni temperature ni top_p à partir de 4.7 (on n'en envoie à aucun) ;
 *  - « budget » : 3.7 et les 4.0 à 4.5 — thinking { type: enabled, budget_tokens } (refusé par toutes les autres) ;
 *  - « sans » : Claude 3 et 3.5, sans réflexion.
 */
type Famille = 'toujours' | 'adaptative' | 'budget' | 'sans'
function familleClaude(id: string): Famille {
  const m = id.toLowerCase()
  if (/claude-(fable|mythos)|claude-(opus|sonnet|haiku)-[5-9]|claude-[5-9]/.test(m)) return 'toujours'
  if (/claude-(opus|sonnet|haiku)-4-[6-9]/.test(m)) return 'adaptative'
  if (/claude-3-7|claude-(opus|sonnet|haiku)-4(?!-[6-9])|claude-4/.test(m)) return 'budget'
  return 'sans'
}

function reflechit(f: Fournisseur, id: string): boolean {
  return f.genre === 'anthropic' && familleClaude(id) !== 'sans'
}

function capacites(f: Fournisseur, id: string): string[] {
  const m = id.toLowerCase()
  const c = ['completion', 'tools']
  const vision =
    f.genre === 'anthropic' ||
    /gpt-4o|gpt-4\.1|gpt-5|chatgpt|\bo[134]\b|o[34]-|gemini|pixtral|mistral-(medium|large|small)|grok-(2-vision|4)|vision|-vl|llama-4|claude|qwen.*vl/.test(m)
  if (vision) c.push('vision')
  if (reflechit(f, id)) c.push('thinking')
  return c
}

function contexteDe(f: Fournisseur, m: Modele): number {
  if (m.contexte) return m.contexte
  const id = m.id.toLowerCase()
  if (f.genre === 'anthropic') return familleClaude(id) === 'toujours' ? 1_000_000 : 200_000
  if (f.id === 'google' || /gemini/.test(id)) return 1_048_576
  if (/gpt-4\.1/.test(id)) return 1_047_576
  if (/gpt-5/.test(id)) return 400_000
  if (/\bo[34]/.test(id)) return 200_000
  return 128_000
}

/** « api/<fournisseur>/<modèle> » → le fournisseur et l'identifiant du modèle chez lui (qui peut contenir des « / »). */
function cibler(nom: unknown): { f: Fournisseur; id: string } | null {
  if (typeof nom !== 'string' || !nom.startsWith(PREFIXE)) return null
  const reste = nom.slice(PREFIXE.length)
  const i = reste.indexOf('/')
  if (i <= 0) return null
  const f = fournisseurs.find((x) => x.id === reste.slice(0, i) && x.actif)
  const id = reste.slice(i + 1)
  return f && id ? { f, id } : null
}

// ---------- traduction des messages (forme d'Ollama → forme du fournisseur)

type Appel = { id?: string; function: { name: string; arguments?: unknown } }
type Message = { role: string; content?: string; images?: string[]; tool_calls?: Appel[]; tool_call_id?: string; tool_name?: string }
type Outil = { type: 'function'; function: { name: string; description: string; parameters: Obj } }
type Corps = { model?: string; messages?: Message[]; tools?: Outil[]; think?: boolean | string; options?: Obj; stream?: boolean }

function typeImage(b64: string): string {
  if (b64.startsWith('/9j/')) return 'image/jpeg'
  if (b64.startsWith('R0lGOD')) return 'image/gif'
  if (b64.startsWith('UklGR')) return 'image/webp'
  return 'image/png'
}

const objet = (v: unknown): Obj => {
  if (v && typeof v === 'object' && !Array.isArray(v)) return v as Obj
  if (typeof v === 'string') {
    try {
      const j = JSON.parse(v) as unknown
      return j && typeof j === 'object' && !Array.isArray(j) ? (j as Obj) : {}
    } catch {
      return {}
    }
  }
  return {}
}

/** Chaque appel d'outil a un identifiant, et chaque résultat celui de son appel (pris dans l'ordre s'il manque). */
function identifier(messages: Message[]): Message[] {
  let n = 0
  const enAttente: string[] = []
  return messages.map((m) => {
    if (m.role === 'assistant' && m.tool_calls?.length) {
      const tool_calls = m.tool_calls.map((t) => ({ ...t, id: t.id || `appel_${++n}` }))
      enAttente.push(...tool_calls.map((t) => t.id))
      return { ...m, tool_calls }
    }
    if (m.role === 'tool') {
      const id = m.tool_call_id && enAttente.includes(m.tool_call_id) ? m.tool_call_id : (enAttente[0] ?? `appel_${++n}`)
      const i = enAttente.indexOf(id)
      if (i >= 0) enAttente.splice(i, 1)
      return { ...m, tool_call_id: id }
    }
    return m
  })
}

function corpsOpenAI(c: Connu | undefined, f: Fournisseur, id: string, b: Corps, flux: boolean): Obj {
  const image = (b64: string) => ({ type: 'image_url', image_url: { url: `data:${typeImage(b64)};base64,${b64}` } })
  const sortie: Obj[] = []
  let images: string[] = []
  // Les images d'un résultat d'outil (capture d'écran) : un message de l'utilisateur juste après les résultats
  const viderImages = () => {
    if (!images.length) return
    sortie.push({ role: 'user', content: [{ type: 'text', text: 'Image jointe au résultat de l’outil ci-dessus.' }, ...images.map(image)] })
    images = []
  }
  for (const m of identifier(b.messages ?? [])) {
    if (m.role !== 'tool') viderImages()
    if (m.role === 'system') sortie.push({ role: 'system', content: m.content ?? '' })
    else if (m.role === 'user')
      sortie.push({ role: 'user', content: m.images?.length ? [{ type: 'text', text: m.content ?? '' }, ...m.images.map(image)] : (m.content ?? '') })
    else if (m.role === 'assistant')
      sortie.push({
        role: 'assistant',
        content: m.content || (m.tool_calls?.length ? null : ''),
        ...(m.tool_calls?.length
          ? { tool_calls: m.tool_calls.map((t) => ({ id: t.id, type: 'function', function: { name: t.function.name, arguments: JSON.stringify(objet(t.function.arguments)) } })) }
          : {}),
      })
    else if (m.role === 'tool') {
      sortie.push({ role: 'tool', tool_call_id: m.tool_call_id, content: m.content ?? '' })
      if (m.images?.length) images.push(...m.images)
    }
  }
  viderImages()
  const o = b.options ?? {}
  // Modèles qui raisonnent chez OpenAI (o1, o3, o4, gpt-5) : ni température ni top_p, et max_completion_tokens
  const raisonne = f.id === 'openai' && /^(o\d|gpt-5)/.test(id)
  const max = nombre(o.num_predict)
  return {
    model: id,
    messages: sortie,
    stream: flux,
    ...(flux && c?.usage ? { stream_options: { include_usage: true } } : {}),
    ...(b.tools?.length ? { tools: b.tools } : {}),
    ...(!raisonne && nombre(o.temperature) !== undefined ? { temperature: o.temperature } : {}),
    ...(!raisonne && nombre(o.top_p) !== undefined ? { top_p: o.top_p } : {}),
    ...(max && max > 0 ? (f.id === 'openai' ? { max_completion_tokens: max } : { max_tokens: max }) : {}),
  }
}

/** Réflexion demandée par Lumen (true, ou low / medium / high) : budget des anciens Claude, effort des récents. */
const BUDGETS: Record<string, number> = { low: 2048, medium: 6000, high: 12_000, true: 12_000 }
const EFFORTS: Record<string, string> = { low: 'low', medium: 'medium', high: 'high', true: 'high' }

/** Réponse la plus longue demandée à Claude : de quoi finir (rien n'est facturé au-delà de ce qui est écrit). */
function sortieClaude(id: string, m?: Modele): number {
  const famille = familleClaude(id)
  const prevu = famille === 'sans' ? (/claude-3-5/.test(id) ? 8192 : 4096) : 32_000
  return m?.sortie ? Math.min(prevu, m.sortie) : prevu
}

function corpsAnthropic(id: string, b: Corps, flux: boolean, modele?: Modele): Obj {
  const image = (b64: string) => ({ type: 'image', source: { type: 'base64', media_type: typeImage(b64), data: b64 } })
  const texte = (t?: string) => (t && t.trim() ? [{ type: 'text', text: t }] : [])
  const systeme = (b.messages ?? []).filter((m) => m.role === 'system' && m.content).map((m) => m.content!).join('\n\n')
  // Rôles alternés : deux messages du même rôle se suivent → un seul, avec leurs blocs à la suite
  const tours: { role: 'user' | 'assistant'; content: Obj[] }[] = []
  const ajouter = (role: 'user' | 'assistant', blocs: Obj[]) => {
    if (!blocs.length) return
    const der = tours.at(-1)
    if (der && der.role === role) der.content.push(...blocs)
    else tours.push({ role, content: blocs })
  }
  for (const m of identifier(b.messages ?? [])) {
    if (m.role === 'user') ajouter('user', [...(m.images ?? []).map(image), ...texte(m.content)])
    else if (m.role === 'assistant')
      ajouter('assistant', [
        ...texte(m.content),
        ...(m.tool_calls ?? []).map((t) => ({ type: 'tool_use', id: t.id, name: t.function.name, input: objet(t.function.arguments) })),
      ])
    else if (m.role === 'tool')
      ajouter('user', [{ type: 'tool_result', tool_use_id: m.tool_call_id, content: [...(texte(m.content).length ? texte(m.content) : [{ type: 'text', text: '(résultat vide)' }]), ...(m.images ?? []).map(image)] }])
  }
  if (tours[0]?.role !== 'user') tours.unshift({ role: 'user', content: [{ type: 'text', text: '(suite de la conversation)' }] })
  // Pas de réponse pré-remplie (refusée par les Claude récents) : la conversation finit toujours par l'utilisateur
  if (tours.at(-1)?.role === 'assistant') tours.push({ role: 'user', content: [{ type: 'text', text: 'Continue.' }] })
  // Les blocs de réflexion ne sont jamais renvoyés (Lumen ne garde pas leur signature) : un historique sans aucun bloc
  // de réflexion reste valable pour l'API, même au milieu d'une boucle d'outils. Seuls les anciens Claude (budget) et
  // ceux dont la réflexion se coupe (adaptative) l'exigeraient après un appel d'outil : elle y est coupée à ce moment-là.
  const apresOutil = tours.at(-1)?.content.some((x) => x.type === 'tool_result') ?? false
  const niveau = b.think === true ? 'true' : typeof b.think === 'string' ? b.think : ''
  const famille = familleClaude(id)
  const o = b.options ?? {}
  const demande = nombre(o.num_predict)
  const max = demande && demande > 0 ? demande : sortieClaude(id, modele)
  let reglage: Obj = {}
  if (famille === 'toujours')
    // Réflexion toujours là : affichée (résumée) quand Lumen la demande, sinon dosée au plus bas
    reglage = niveau ? { thinking: { type: 'adaptive', display: 'summarized' }, output_config: { effort: EFFORTS[niveau] } } : { output_config: { effort: 'low' } }
  else if (famille === 'adaptative')
    reglage = niveau && !apresOutil ? { thinking: { type: 'adaptive', display: 'summarized' }, output_config: { effort: EFFORTS[niveau] } } : {}
  else if (famille === 'budget' && niveau && !apresOutil) reglage = { thinking: { type: 'enabled', budget_tokens: BUDGETS[niveau] } }
  const budget = (reglage.thinking as Obj | undefined)?.budget_tokens as number | undefined
  // Température : seulement pour les anciens Claude sans réflexion (refusée par les récents)
  const temperature = (famille === 'sans' || famille === 'budget') && !budget && nombre(o.temperature) !== undefined ? { temperature: Math.min(1, Number(o.temperature)) } : {}
  return {
    model: id,
    max_tokens: budget ? Math.max(max, budget + 4096) : max,
    ...(systeme ? { system: systeme } : {}),
    messages: tours,
    stream: flux,
    ...(b.tools?.length ? { tools: b.tools.map((t) => ({ name: t.function.name, description: t.function.description, input_schema: t.function.parameters })) } : {}),
    ...reglage,
    ...temperature,
  }
}

// ---------- lecture des réponses (flux SSE du fournisseur → morceaux NDJSON du moteur de Lumen)

/** Évènements d'un flux SSE : { event, data } ; une ligne « data: » vide ou « [DONE] » est passée. */
async function* evenements(rep: Response, silence: () => void): AsyncGenerator<{ event: string; data: string }> {
  const lecteur = rep.body!.getReader()
  const dec = new TextDecoder()
  let tampon = ''
  let evenement = ''
  for (;;) {
    const { value, done } = await lecteur.read()
    if (done) break
    silence()
    tampon += dec.decode(value, { stream: true })
    let i: number
    while ((i = tampon.indexOf('\n')) >= 0) {
      const ligne = tampon.slice(0, i).replace(/\r$/, '')
      tampon = tampon.slice(i + 1)
      if (!ligne) {
        evenement = ''
        continue
      }
      if (ligne.startsWith('event:')) evenement = ligne.slice(6).trim()
      else if (ligne.startsWith('data:')) {
        const data = ligne.slice(5).trim()
        if (data && data !== '[DONE]') yield { event: evenement, data }
      }
    }
  }
}

type Sortie = {
  texte: (t: string) => void
  reflexion: (t: string) => void
  appels: (a: { id: string; function: { name: string; arguments: Obj } }[]) => void
}
type Bilan = { raison: string; entree?: number; sortie?: number; premier: number }

async function lireOpenAI(rep: Response, s: Sortie, silence: () => void): Promise<Bilan> {
  const appels = new Map<number, { id: string; name: string; args: string }>()
  const bilan: Bilan = { raison: 'stop', premier: 0 }
  for await (const { data } of evenements(rep, silence)) {
    let j: Obj
    try {
      j = JSON.parse(data) as Obj
    } catch {
      continue
    }
    if (j.error) throw new Error(String((j.error as Obj).message ?? j.error))
    const usage = j.usage as Obj | undefined
    if (usage) {
      bilan.entree = nombre(usage.prompt_tokens) ?? bilan.entree
      bilan.sortie = nombre(usage.completion_tokens) ?? bilan.sortie
    }
    const choix = (j.choices as Obj[] | undefined)?.[0]
    if (!choix) continue
    const delta = (choix.delta ?? choix.message ?? {}) as Obj
    const r = delta.reasoning_content ?? delta.reasoning
    if (typeof r === 'string' && r) {
      bilan.premier ||= Date.now()
      s.reflexion(r)
    }
    if (typeof delta.content === 'string' && delta.content) {
      bilan.premier ||= Date.now()
      s.texte(delta.content)
    }
    for (const t of (delta.tool_calls as Obj[] | undefined) ?? []) {
      const i = nombre(t.index) ?? appels.size
      const fn = (t.function ?? {}) as Obj
      const a = appels.get(i) ?? { id: '', name: '', args: '' }
      if (typeof t.id === 'string' && t.id) a.id = t.id
      if (typeof fn.name === 'string') a.name += fn.name
      if (typeof fn.arguments === 'string') a.args += fn.arguments
      else if (fn.arguments && typeof fn.arguments === 'object') a.args = JSON.stringify(fn.arguments)
      appels.set(i, a)
    }
    if (typeof choix.finish_reason === 'string' && choix.finish_reason) bilan.raison = choix.finish_reason === 'length' ? 'length' : 'stop'
  }
  if (appels.size)
    s.appels([...appels.values()].filter((a) => a.name).map((a, k) => ({ id: a.id || `appel_${k + 1}`, function: { name: a.name, arguments: objet(a.args) } })))
  return bilan
}

async function lireAnthropic(rep: Response, s: Sortie, silence: () => void): Promise<Bilan> {
  const blocs = new Map<number, { type: string; id?: string; name?: string; json: string }>()
  const appels: { id: string; function: { name: string; arguments: Obj } }[] = []
  const bilan: Bilan = { raison: 'stop', premier: 0 }
  for await (const { data } of evenements(rep, silence)) {
    let j: Obj
    try {
      j = JSON.parse(data) as Obj
    } catch {
      continue
    }
    const type = String(j.type ?? '')
    if (type === 'error') throw new Error(String(((j.error ?? {}) as Obj).message ?? 'erreur du fournisseur'))
    if (type === 'message_start') bilan.entree = nombre((((j.message ?? {}) as Obj).usage as Obj | undefined)?.input_tokens)
    else if (type === 'content_block_start') {
      const b = (j.content_block ?? {}) as Obj
      blocs.set(Number(j.index), { type: String(b.type), id: b.id as string | undefined, name: b.name as string | undefined, json: '' })
    } else if (type === 'content_block_delta') {
      const d = (j.delta ?? {}) as Obj
      if (d.type === 'text_delta' && typeof d.text === 'string') {
        bilan.premier ||= Date.now()
        s.texte(d.text)
      } else if (d.type === 'thinking_delta' && typeof d.thinking === 'string') {
        bilan.premier ||= Date.now()
        s.reflexion(d.thinking)
      } else if (d.type === 'input_json_delta' && typeof d.partial_json === 'string') {
        const b = blocs.get(Number(j.index))
        if (b) b.json += d.partial_json
      }
    } else if (type === 'content_block_stop') {
      const b = blocs.get(Number(j.index))
      if (b?.type === 'tool_use' && b.name) appels.push({ id: b.id ?? `appel_${appels.length + 1}`, function: { name: b.name, arguments: objet(b.json || '{}') } })
    } else if (type === 'message_delta') {
      const d = (j.delta ?? {}) as Obj
      if (d.stop_reason === 'max_tokens') bilan.raison = 'length'
      if (d.stop_reason === 'refusal') {
        const categorie = (((d.stop_details ?? j.stop_details ?? {}) as Obj).category as string | undefined) ?? ''
        s.texte(`\n\n[Claude a refusé de répondre à cette demande${categorie ? ` (catégorie : ${categorie})` : ''}.]`)
      }
      bilan.sortie = nombre(((j.usage ?? {}) as Obj).output_tokens) ?? bilan.sortie
    }
  }
  if (appels.length) s.appels(appels)
  return bilan
}

/** Réponse non diffusée (stream false) : un seul objet JSON, lu par les mêmes lecteurs après conversion. */
async function lireEntier(genre: Genre, rep: Response, s: Sortie): Promise<Bilan> {
  const j = (await rep.json()) as Obj
  const bilan: Bilan = { raison: 'stop', premier: Date.now() }
  if (genre === 'anthropic') {
    const appels: { id: string; function: { name: string; arguments: Obj } }[] = []
    for (const b of (j.content as Obj[] | undefined) ?? []) {
      if (b.type === 'text') s.texte(String(b.text ?? ''))
      else if (b.type === 'thinking') s.reflexion(String(b.thinking ?? ''))
      else if (b.type === 'tool_use') appels.push({ id: String(b.id), function: { name: String(b.name), arguments: objet(b.input) } })
    }
    if (appels.length) s.appels(appels)
    if (j.stop_reason === 'refusal') s.texte('\n\n[Claude a refusé de répondre à cette demande.]')
    const u = (j.usage ?? {}) as Obj
    return { ...bilan, raison: j.stop_reason === 'max_tokens' ? 'length' : 'stop', entree: nombre(u.input_tokens), sortie: nombre(u.output_tokens) }
  }
  const choix = ((j.choices as Obj[] | undefined) ?? [])[0] ?? {}
  const m = (choix.message ?? {}) as Obj
  if (typeof m.reasoning_content === 'string') s.reflexion(m.reasoning_content)
  if (typeof m.content === 'string') s.texte(m.content)
  const appels = ((m.tool_calls as Obj[] | undefined) ?? []).map((t, k) => {
    const fn = (t.function ?? {}) as Obj
    return { id: String(t.id ?? `appel_${k + 1}`), function: { name: String(fn.name ?? ''), arguments: objet(fn.arguments) } }
  })
  if (appels.length) s.appels(appels)
  const u = (j.usage ?? {}) as Obj
  return { ...bilan, raison: choix.finish_reason === 'length' ? 'length' : 'stop', entree: nombre(u.prompt_tokens), sortie: nombre(u.completion_tokens) }
}

// ---------- routes

function envoyer(res: ServerResponse, statut: number, donnees: unknown) {
  if (res.headersSent) return void res.end()
  res.writeHead(statut, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' })
  res.end(JSON.stringify(donnees))
}

function lireCorps(req: IncomingMessage, max = MAX_CORPS): Promise<Obj> {
  return new Promise((ok, ko) => {
    const morceaux: Buffer[] = []
    let n = 0
    req.on('data', (c: Buffer) => {
      n += c.length
      if (n > max) {
        ko(Object.assign(new Error('Requête trop volumineuse.'), { statut: 413 }))
        req.destroy()
      } else morceaux.push(c)
    })
    req.on('end', () => {
      try {
        const t = Buffer.concat(morceaux).toString('utf8')
        const v = t ? (JSON.parse(t) as unknown) : {}
        ok(v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {})
      } catch {
        ko(Object.assign(new Error('JSON invalide.'), { statut: 400 }))
      }
    })
    req.on('error', ko)
  })
}

const BOUCLE = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1'])
const HOTE_LOCAL = /^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/

/**
 * La page de Lumen elle-même (ou un outil local sans Origin, comme curl), jamais une autre page : connexion de cet
 * ordinateur, Host local, Origin s'il y en a un exactement celui de Lumen, et toute requête qui agit en JSON (une autre
 * page ne peut pas en envoyer sans pré-vérification CORS, jamais accordée ici).
 */
function requeteLocale(req: IncomingMessage): boolean {
  if (!BOUCLE.has(req.socket.remoteAddress ?? '')) return false
  const hote = req.headers.host ?? ''
  if (!HOTE_LOCAL.test(hote)) return false
  const origine = req.headers.origin
  if (origine) {
    try {
      if (new URL(origine).host !== hote) return false
    } catch {
      return false
    }
  }
  return req.method === 'GET' || req.method === 'HEAD' || /^application\/json\b/i.test(String(req.headers['content-type'] ?? ''))
}

async function tags(res: ServerResponse) {
  const actifs = fournisseurs.filter((f) => f.actif)
  const listesFaites = await Promise.all(actifs.map((f) => modelesDe(f).then((m) => ({ f, m }))))
  const maintenant = new Date().toISOString()
  const models = listesFaites.flatMap(({ f, m }) =>
    m.map((x) => {
      const nom = `${PREFIXE}${f.id}/${x.id}`
      return {
        name: nom,
        model: nom,
        size: 0,
        digest: '',
        modified_at: maintenant,
        details: { family: f.id, format: 'api', context_length: contexteDe(f, x) },
        capabilities: capacites(f, x.id),
        titre: `${f.nom.replace(/ \(.*\)$/, '')} · ${x.titre}`,
        en_ligne: { fournisseur: f.id, nom: f.nom },
      }
    }),
  )
  envoyer(res, 200, { models })
}

async function show(req: IncomingMessage, res: ServerResponse) {
  const b = await lireCorps(req, 64 * 1024)
  const c = cibler(b.model ?? b.name)
  if (!c) return envoyer(res, 404, { error: 'Modèle en ligne inconnu, ou fournisseur désactivé (Réglages → Modèles en ligne).' })
  const m = (await modelesDe(c.f)).find((x) => x.id === c.id) ?? { id: c.id, titre: c.id }
  envoyer(res, 200, {
    capabilities: capacites(c.f, c.id),
    details: { family: c.f.id, format: 'api' },
    model_info: { 'general.architecture': 'api', 'api.context_length': contexteDe(c.f, m) },
    template: '',
    en_ligne: { fournisseur: c.f.id, nom: c.f.nom },
  })
}

async function discuter(req: IncomingMessage, res: ServerResponse) {
  const b = (await lireCorps(req)) as Corps
  const c = cibler(b.model)
  if (!c) return envoyer(res, 404, { error: 'Modèle en ligne inconnu, ou fournisseur désactivé (Réglages → Modèles en ligne).' })
  const { f, id } = c
  const flux = b.stream !== false
  const debut = Date.now()
  const arret = new AbortController()
  res.on('close', () => !res.writableEnded && arret.abort()) // Lumen a arrêté la réponse : la requête payante aussi
  let veille: ReturnType<typeof setTimeout> | undefined
  const silence = () => {
    clearTimeout(veille)
    veille = setTimeout(() => arret.abort(), SILENCE_MAX_MS)
  }
  const url = f.genre === 'anthropic' ? `${f.url}/v1/messages` : `${f.url}/chat/completions`
  const modele = f.genre === 'anthropic' ? (await modelesDe(f).catch(() => [])).find((x) => x.id === id) : undefined
  const corps = f.genre === 'anthropic' ? corpsAnthropic(id, b, flux, modele) : corpsOpenAI(connu(f.id), f, id, b, flux)
  let rep: Response
  try {
    silence()
    rep = await fetch(url, { method: 'POST', headers: entetes(f), body: JSON.stringify(corps), signal: arret.signal })
  } catch (e) {
    clearTimeout(veille)
    return envoyer(res, 502, { error: `${f.nom} injoignable : ${(e as Error).message}. Connexion à Internet coupée ?` })
  }
  if (!rep.ok) {
    clearTimeout(veille)
    return envoyer(res, rep.status >= 500 ? 502 : rep.status, { error: erreurDe(f, rep.status, await rep.text().catch(() => '')) })
  }

  const nom = String(b.model)
  const morceau = (message: Obj, fini = false, extra: Obj = {}) => ({ model: nom, created_at: new Date().toISOString(), message: { role: 'assistant', content: '', ...message }, done: fini, ...extra })
  let texte = ''
  let reflexion = ''
  let appels: { id: string; function: { name: string; arguments: Obj } }[] = []
  const ecrire = (o: Obj) => flux && !res.writableEnded && res.write(`${JSON.stringify(o)}\n`)
  const s: Sortie = {
    texte: (t) => ((texte += t), ecrire(morceau({ content: t }))),
    reflexion: (t) => ((reflexion += t), ecrire(morceau({ thinking: t }))),
    appels: (a) => ((appels = a), ecrire(morceau({ tool_calls: a }))),
  }
  if (flux) res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no' })
  try {
    const bilan = flux ? await (f.genre === 'anthropic' ? lireAnthropic : lireOpenAI)(rep, s, silence) : await lireEntier(f.genre, rep, s)
    clearTimeout(veille)
    const fin = Date.now()
    // Jetons : comptés par le fournisseur, sinon estimés (≈ 4 caractères par jeton)
    const sortie = bilan.sortie ?? Math.max(1, Math.round((texte.length + reflexion.length) / 4))
    const stats = {
      done_reason: bilan.raison,
      total_duration: (fin - debut) * 1e6,
      prompt_eval_count: bilan.entree ?? 0,
      eval_count: sortie,
      eval_duration: Math.max(1, fin - (bilan.premier || debut)) * 1e6,
    }
    if (flux) {
      ecrire(morceau({}, true, stats))
      res.end()
    } else envoyer(res, 200, morceau({ content: texte, ...(reflexion ? { thinking: reflexion } : {}), ...(appels.length ? { tool_calls: appels } : {}) }, true, stats))
  } catch (e) {
    clearTimeout(veille)
    if (arret.signal.aborted && res.writableEnded) return
    const message = `${f.nom} : ${(e as Error).message.replaceAll(f.cle, '…')}`
    if (flux && res.headersSent) {
      ecrire({ error: message })
      res.end()
    } else envoyer(res, 502, { error: message })
  }
}

async function routeMoteur(req: IncomingMessage, res: ServerResponse) {
  if (!requeteLocale(req)) return envoyer(res, 403, { error: 'Réservé à la page de Lumen sur cet ordinateur.' })
  const route = (req.url ?? '/').split('?')[0]
  try {
    await lireEtat()
    if (req.method === 'GET' && route === '/api/tags') return await tags(res)
    if (req.method === 'GET' && route === '/api/ps') return envoyer(res, 200, { models: [] })
    if (req.method === 'GET' && route === '/api/version') return envoyer(res, 200, { version: 'api-en-ligne' })
    if (req.method === 'POST' && route === '/api/show') return await show(req, res)
    if (req.method === 'POST' && route === '/api/chat') return await discuter(req, res)
    if (req.method === 'POST' && route === '/api/generate') return envoyer(res, 200, { done: true, done_reason: 'load' })
    return envoyer(res, 404, { error: 'Route inconnue des modèles en ligne.' })
  } catch (e) {
    return envoyer(res, (e as { statut?: number }).statut ?? 500, { error: (e as Error).message })
  }
}

// ---------- réglages

const masquer = (cle: string) => (cle.length > 8 ? `…${cle.slice(-4)}` : '…')

async function vue() {
  await lireEtat()
  return {
    connus: CONNUS.map(({ id, nom, url, aide }) => ({ id, nom, url, aide })),
    fournisseurs: await Promise.all(
      fournisseurs.map(async (f) => {
        const m = f.actif ? await modelesDe(f).catch(() => []) : []
        return { id: f.id, genre: f.genre, nom: f.nom, url: f.url, cle: masquer(f.cle), actif: f.actif, modeles: m.length, erreur: f.actif ? erreurListe(f) : null }
      }),
    ),
  }
}

async function routeReglages(req: IncomingMessage, res: ServerResponse) {
  if (!requeteLocale(req) || req.headers['x-lumen-api'] !== '1') return envoyer(res, 403, { error: 'Réservé à la page Réglages de Lumen sur cet ordinateur.' })
  const route = (req.url ?? '/').split('?')[0]
  try {
    if (req.method === 'GET' && route === '/reglages') return envoyer(res, 200, await vue())
    if (req.method !== 'POST') return envoyer(res, 405, { error: 'Méthode non prise en charge.' })
    const b = await lireCorps(req, 16 * 1024)
    await lireEtat()
    const id = String(b.id ?? '').trim().toLowerCase()
    if (!ID.test(id)) return envoyer(res, 400, { error: 'Identifiant invalide (lettres minuscules, chiffres, tirets).' })

    if (route === '/retirer') {
      fournisseurs = fournisseurs.filter((f) => f.id !== id)
      await ecrireEtat()
      return envoyer(res, 200, await vue())
    }

    if (route === '/reglages') {
      const c = connu(id)
      const ancien = fournisseurs.find((f) => f.id === id)
      const url = typeof b.url === 'string' && b.url.trim() ? sansBarre(b.url.trim()) : (ancien?.url ?? c?.url ?? '')
      if (!urlValide(url)) return envoyer(res, 400, { error: 'Adresse de l’API invalide : https://… (ou http://127.0.0.1… pour un serveur sur cet ordinateur).' })
      const cle = typeof b.cle === 'string' && b.cle.trim() ? b.cle.trim() : (ancien?.cle ?? '')
      if (!cle || cle.length > 400 || /\s/.test(cle)) return envoyer(res, 400, { error: 'Clé d’API manquante ou invalide.' })
      const f: Fournisseur = {
        id,
        genre: c?.genre ?? (b.genre === 'anthropic' ? 'anthropic' : 'openai'),
        nom: typeof b.nom === 'string' && b.nom.trim() ? b.nom.trim().slice(0, 60) : (ancien?.nom ?? c?.nom ?? id),
        url,
        cle,
        actif: typeof b.actif === 'boolean' ? b.actif : (ancien?.actif ?? true),
      }
      // Nouvelle clé ou nouvelle adresse : essayée d'abord (liste des modèles), refusée si le fournisseur la refuse
      if (!ancien || ancien.cle !== f.cle || ancien.url !== f.url) {
        try {
          const m = await listerModeles(f)
          if (!m.length) return envoyer(res, 400, { error: `${f.nom} ne donne aucun modèle de discussion avec cette clé.` })
        } catch (e) {
          return envoyer(res, 400, { error: (e as Error).message })
        }
      }
      fournisseurs = [...fournisseurs.filter((x) => x.id !== id), f]
      await ecrireEtat()
      await modelesDe(f, true).catch(() => [])
      return envoyer(res, 200, await vue())
    }
    return envoyer(res, 404, { error: 'Introuvable.' })
  } catch (e) {
    return envoyer(res, (e as { statut?: number }).statut ?? 500, { error: (e as Error).message })
  }
}

type ServeurVite = { middlewares: { use: (chemin: string, f: (req: IncomingMessage, res: ServerResponse) => void) => void } }

/** Monte les modèles en ligne dans le serveur de Lumen (dev et preview). */
export function apiEnLigne(): Plugin {
  const monter = (server: ServeurVite) => {
    // Réglages d'abord : « /api-en-ligne/reglages » ne doit pas tomber dans les routes du moteur
    server.middlewares.use('/api-en-ligne', (req, res) => {
      const r = (req.url ?? '/').split('?')[0]
      if (r === '/reglages' || r === '/retirer') void routeReglages(req, res)
      else void routeMoteur(req, res)
    })
  }
  return {
    name: 'lumen-api-en-ligne',
    configureServer: (s) => monter(s as unknown as ServeurVite),
    configurePreviewServer: (s) => monter(s as unknown as ServeurVite),
  }
}
