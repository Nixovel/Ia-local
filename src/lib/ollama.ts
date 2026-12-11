// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Client de l'API des modèles, servie par Lumen lui-même sous /lumen (agent/strata.ts) : tout passe par le moteur de
 * Lumen. Cette API garde la forme de l'API REST d'Ollama comme contrat interne (moteur/docs/multiplateforme.md, § 6,
 * « couche de compatibilité ») : l'interface a ainsi très peu changé quand Lumen s'est passé d'Ollama. Le module garde
 * son nom pour l'instant ; il sera renommé plus tard.
 */

export type ModelDetails = {
  family?: string
  families?: string[]
  parameter_size?: string
  quantization_level?: string
  context_length?: number
  format?: string
}

export type ModelInfo = {
  name: string
  model: string
  size: number
  digest: string
  modified_at: string
  details: ModelDetails
  capabilities?: string[]
  /**
   * Modèles du moteur de Lumen : son réglage de mémoire (agent/moteurs.ts), d'où la mémoire qu'ils occuperont (memoryGB
   * de src/lib/hardware.ts : « auto » compte comme « econome »).
   */
  memoire?: 'auto' | 'rapide' | 'econome'
  /**
   * Nom d'origine du modèle (fiche lumen.json) : son nom dans Ollama pour un modèle repris, ou la source téléchargée.
   * Une ancienne conversation qui porte ce nom retrouve ainsi son modèle (resolveModel de src/lib/models.ts).
   */
  identifiant?: string
  /** Réglages par défaut de sa fiche (temperature, top_p, num_ctx…) et sa consigne système. */
  params?: Record<string, unknown>
  system?: string
  /** Autre nom du même fichier (« mon-ia » sur celui de WhiteRabbitNeo) : le modèle qu'il double. */
  alias_de?: string
  /** Nom à afficher donné par le moteur (modèles en ligne : « Anthropic · Claude Opus 5.5 »). */
  titre?: string
  /** Modèle en ligne (agent/api-en-ligne.ts) : son fournisseur, chez qui partent les messages. */
  en_ligne?: { fournisseur: string; nom: string }
}

export type RunningModel = {
  name: string
  model: string
  size: number
  size_vram: number
  expires_at: string
  context_length?: number
  details?: ModelDetails
  /** Chargé par l'utilisateur (« Charger ») : gardé jusqu'à « Décharger » ou l'arrêt de Lumen (agent/moteurs.ts). */
  lumen_epingle?: boolean
}

/**
 * Pourquoi un moteur a arrêté le processus d'un modèle (GET <chemin>/api/etat, agent/moteurs.ts) : inactivité (sa
 * « veille », keep_alive écoulé), « Décharger », place faite à un autre modèle, changement de mode mémoire, échec de
 * démarrage, mort inattendue (code, signal), modèle supprimé.
 */
export type RaisonArret = 'inactivite' | 'decharge' | 'place' | 'memoire' | 'echec' | 'mort' | 'suppression' | 'sortie'

/** Ce que font les moteurs en ce moment, au-delà des modèles chargés : démarrages en cours et derniers arrêts. */
export type EtatMoteurs = {
  /** Modèles dont le processus démarre (pas encore prêts), depuis quand (ISO), et après quel arrêt (une veille, par exemple). */
  demarrages: { name: string; depuis: string; apres?: RaisonArret }[]
  /** Dernier arrêt de chaque modèle qui n'a pas redémarré depuis, le plus récent d'abord. */
  arrets: { name: string; raison: RaisonArret; texte: string; quand: string; code?: number | null; signal?: string | null }[]
}

export type ApiToolCall = {
  id?: string
  function: { index?: number; name: string; arguments: Record<string, unknown> }
}

export type OutilApi = {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: { type: 'object'; properties: Record<string, { type: string; description: string; enum?: string[] }>; required: string[] }
  }
}

export type ApiMessage = {
  role: 'system' | 'user' | 'assistant' | 'tool'
  content: string
  images?: string[]
  thinking?: string
  tool_calls?: ApiToolCall[]
  tool_name?: string
  tool_call_id?: string
}

export type ChatOptions = {
  temperature?: number
  top_p?: number
  /** Réglages du code (lib/verification.ts) : 20, comme le recommande Qwen ; le moteur de Lumen le lit. */
  top_k?: number
  repeat_penalty?: number
  num_ctx?: number
  /** Décodage spéculatif MTP : tokens proposés par la tête intégrée au modèle, puis vérifiés par lui. */
  draft_num_predict?: number
  /** Nombre maximal de tokens générés. */
  num_predict?: number
}

export type ChatRequest = {
  model: string
  messages: ApiMessage[]
  options?: ChatOptions
  /** true / false, ou un niveau pour les modèles qui en ont (Qwen3.8 : low, medium, true = xhigh). */
  think?: boolean | 'low' | 'medium' | 'high'
  keep_alive?: string | number
  tools?: OutilApi[]
  /**
   * Plafond de réflexion (moteur de Lumen, lib/reflexion.ts) : passé `max` jetons de réflexion, le moteur écrit `fin`
   * dans la réflexion, la referme et le modèle répond à la suite, son brouillon en tête. Ignoré par les autres moteurs.
   */
  lumen_reflexion?: { max: number; fin?: string }
}

export type ChatChunk = {
  message?: { role: string; content?: string; thinking?: string; tool_calls?: ApiToolCall[] }
  done: boolean
  done_reason?: string
  total_duration?: number
  load_duration?: number
  prompt_eval_count?: number
  eval_count?: number
  eval_duration?: number
  error?: string
}

export type PullProgress = {
  status: string
  digest?: string
  total?: number
  completed?: number
  error?: string
  /** agent/telechargement.ts : type d'événement, débit en octets/s, secondes restantes estimées. */
  evenement?: string
  vitesse?: number | null
  restant_s?: number | null
}

/**
 * Moteurs servis par Lumen (agent/strata.ts et agent/moteurs.ts), chacun sous son chemin ; le nom de leurs modèles
 * commence par leur préfixe :
 *  - le moteur de Lumen, « lumen/… » sous /lumen : TOUS les modèles (téléchargés depuis Hugging Face, repris d'une
 *    ancienne installation, rangés à la main) ;
 *  - Strata, « strata/… » sous /strata, seulement s'il est installé à part (modèles géants) ; sa liste peut manquer ;
 *  - un PC distant jumelé (agent/pc-distant.ts), « pc/lumen/… » sous /pc : les modèles du moteur de Lumen d'un autre
 *    ordinateur, par le réseau (à la maison ou par Internet). Sa liste peut manquer (aucun PC jumelé) ; PC injoignable :
 *    sa dernière liste reste, ses requêtes échouent avec un message clair ;
 *  - les modèles en ligne (agent/api-en-ligne.ts), « api/<fournisseur>/… » sous /api-en-ligne : Claude, GPT, Gemini…
 *    avec la clé de l'utilisateur. Ils ne tournent PAS ici : chaque message part chez le fournisseur, qui le facture.
 *    Jamais chargés ni préchauffés (un préchauffage serait facturé). Liste vide sans clé.
 * Lumen démarre leurs processus au premier message et les arrête après inactivité.
 */
export const STRATA_PREFIX = 'strata/'
export const LUMEN_ENGINE_PREFIX = 'lumen/'
export const PC_PREFIX = 'pc/'
export const API_PREFIX = 'api/'
const LUMEN_BASE = '/lumen'
export const LOCAL_ENGINES = [
  { prefix: LUMEN_ENGINE_PREFIX, base: LUMEN_BASE, name: 'le moteur de Lumen' },
  { prefix: STRATA_PREFIX, base: '/strata', name: 'Strata' },
  { prefix: PC_PREFIX, base: '/pc', name: 'le PC distant' },
  { prefix: API_PREFIX, base: '/api-en-ligne', name: 'les modèles en ligne' },
] as const
const engineOf = (model?: string) => LOCAL_ENGINES.find((e) => model?.startsWith(e.prefix))
export const isStrataModel = (model?: string) => !!model?.startsWith(STRATA_PREFIX)
export const isLumenEngineModel = (model?: string) => !!model?.startsWith(LUMEN_ENGINE_PREFIX)
/** Modèle du PC distant (« pc/lumen/… ») : il tourne sur le PC, pas sur cet ordinateur. */
export const isPcModel = (model?: string) => !!model?.startsWith(PC_PREFIX)
/** Modèle en ligne (« api/<fournisseur>/… ») : il tourne chez le fournisseur, les messages partent chez lui. */
export const isApiModel = (model?: string) => !!model?.startsWith(API_PREFIX)
/** Modèle qui ne tourne pas sur cet ordinateur (PC distant, en ligne) : ni sa mémoire, ni son disque ne comptent ici. */
export const isRemoteModel = (model?: string) => isPcModel(model) || isApiModel(model)
/** Chemin du moteur qui sert `model` : le sien d'après son préfixe, sinon celui du moteur de Lumen. */
const baseFor = (model?: string) => engineOf(model)?.base ?? LUMEN_BASE

/**
 * Liste `path` de chaque moteur : celle du moteur de Lumen est obligatoire (s'il ne répond pas, l'erreur remonte et
 * l'interface l'affiche) ; celles de Strata et du PC distant, facultatives, sont vides s'ils ne sont pas là. `ms` : délai
 * de celle du moteur de Lumen. Sans délai, une requête restée sans réponse gardait l'interface sur « Connexion… », et ces
 * requêtes, relancées toutes les 4 s, finissaient par occuper toutes les connexions du navigateur vers Lumen (6 au plus).
 */
const enginesList = <T>(path: string, ms: number): Promise<T[]> =>
  Promise.all(
    LOCAL_ENGINES.map((e) =>
      e.base === LUMEN_BASE
        ? json<{ models?: T[] }>(path, { signal: AbortSignal.timeout(ms) }).then((r) => r.models ?? [])
        : fetch(e.base + path, { signal: AbortSignal.timeout(5000) })
            .then((r) => (r.ok ? (r.json() as Promise<{ models?: T[] }>) : { models: [] }))
            .then((r) => r.models ?? [])
            .catch((): T[] => []),
    ),
  ).then((lists) => lists.flat())

/** Versions de Lumen et de son moteur (GET /lumen/api/version). */
export type Versions = { version: string; lumen?: string; moteur?: { version: string; calcul: string | null; python: string | null; installe: boolean } }

export class ErreurApi extends Error {
  status?: number
  constructor(message: string, status?: number) {
    super(message)
    this.status = status
  }
}

/** `model` : le modèle visé, pour envoyer sa requête au moteur qui le sert (d'après son préfixe). */
async function request(path: string, init?: RequestInit, model?: string): Promise<Response> {
  const base = baseFor(model)
  const engine = engineOf(model) ?? LOCAL_ENGINES[0]
  let res: Response
  try {
    res = await fetch(base + path, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    })
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    if ((e as Error).name === 'TimeoutError') throw new ErreurApi(`Lumen n’a pas répondu à temps (${base}${path}) : il est peut-être très occupé, nouvel essai dans un instant.`)
    throw new ErreurApi(`Impossible de joindre ${engine.name} (${base}). Vérifiez que Lumen tourne : « lumen » ou « npm run dev ».`)
  }
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.error) msg = body.error
    } catch {
      /* corps non JSON */
    }
    throw new ErreurApi(msg, res.status)
  }
  return res
}

async function json<T>(path: string, init?: RequestInit, model?: string): Promise<T> {
  const res = await request(path, init, model)
  try {
    return (await res.json()) as T
  } catch (e) {
    if ((e as Error).name === 'TimeoutError') throw new ErreurApi(`Lumen n’a pas répondu à temps (${baseFor(model)}${path}) : nouvel essai dans un instant.`)
    throw e
  }
}

/** Lit un flux NDJSON (une ligne JSON par événement). */
async function* ndjson<T>(res: Response): AsyncGenerator<T> {
  if (!res.body) return
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let nl: number
    while ((nl = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, nl).trim()
      buffer = buffer.slice(nl + 1)
      if (line) yield JSON.parse(line) as T
    }
  }
  const rest = buffer.trim()
  if (rest) yield JSON.parse(rest) as T
}

export const ollama = {
  /** Versions de Lumen et de son moteur. */
  version: () => json<Versions>('/api/version', { signal: AbortSignal.timeout(20_000) }),
  /**
   * Tous les modèles, même moteur arrêté (Lumen le démarre au premier message) : ceux du moteur de Lumen, puis Strata.
   * 60 s au plus : la première liste attend le listeur du moteur (30 s au plus, agent/moteurs.ts).
   */
  tags: () => enginesList<ModelInfo>('/api/tags', 60_000),
  /** Modèles chargés, ceux du moteur de Lumen puis ceux de Strata. */
  ps: () => enginesList<RunningModel>('/api/ps', 20_000),
  /**
   * Démarrages en cours et derniers arrêts (veille après inactivité, mort inattendue…) du moteur de Lumen et de Strata
   * (GET <chemin>/api/etat) ; vide si Lumen est trop ancien pour le dire ou ne répond pas.
   */
  etat: async (): Promise<EtatMoteurs> => {
    const lus = await Promise.all(
      [LUMEN_BASE, '/strata'].map((base) =>
        fetch(`${base}/api/etat`, { signal: AbortSignal.timeout(5000) })
          .then((r): Promise<Partial<EtatMoteurs>> | Partial<EtatMoteurs> => (r.ok ? (r.json() as Promise<Partial<EtatMoteurs>>) : {}))
          .catch((): Partial<EtatMoteurs> => ({})),
      ),
    )
    const arrets = lus.flatMap((l) => (Array.isArray(l.arrets) ? l.arrets : [])).sort((a, b) => Date.parse(b.quand) - Date.parse(a.quand))
    return { demarrages: lus.flatMap((l) => (Array.isArray(l.demarrages) ? l.demarrages : [])), arrets }
  },

  /**
   * Charge le modèle en mémoire (son processus démarre) sans rien générer, avec le contexte qu'utiliseront les réponses.
   * `epingle` : chargé par l'utilisateur (bouton « Charger ») : le moteur le garde jusqu'à « Décharger » ou l'arrêt de
   * Lumen, quel que soit le keep_alive des messages suivants (agent/moteurs.ts, epingler).
   */
  load: async (model: string, keep_alive: string | number = KEEP_ALIVE, epingle = false) => {
    if (isApiModel(model)) return { done: true } // rien à charger ici
    const t = await traitsOf(model)
    const options = { ...loadOptionsOf(t), num_ctx: await stableCtx(model, STABLE_CTX, t) }
    return json('/api/generate', { method: 'POST', body: JSON.stringify({ model, keep_alive, options, ...(epingle ? { epingle: true } : {}) }) }, model)
  },

  /** Décharge immédiatement le modèle : son processus s'arrête et rend sa mémoire. */
  unload: (model: string) =>
    json('/api/generate', { method: 'POST', body: JSON.stringify({ model, keep_alive: 0 }) }, model),

  remove: (model: string) =>
    request('/api/delete', { method: 'DELETE', body: JSON.stringify({ model }) }, model).then(() => undefined),

  /** `extra` : champs en plus pour le moteur de Lumen (source Hugging Face, empreintes : demandeMoteur de src/lib/hardware.ts). */
  async pull(model: string, onProgress: (p: PullProgress) => void, signal?: AbortSignal, extra?: Record<string, unknown>) {
    const res = await request(
      '/api/pull',
      {
        method: 'POST',
        body: JSON.stringify({ model, stream: true, ...extra }),
        signal,
      },
      model,
    )
    for await (const p of ndjson<PullProgress>(res)) {
      if (p.error) throw new ErreurApi(p.error)
      onProgress(p)
    }
  },

  async chat(req: ChatRequest, onChunk: (c: ChatChunk) => void, signal?: AbortSignal) {
    // Un préchauffage en cours passerait avant (une requête à la fois) : on l'arrête, ce qu'il a déjà lu reste acquis
    warming?.abort()
    const res = await request(
      '/api/chat',
      {
        method: 'POST',
        body: JSON.stringify({ ...(await tuned(req)), stream: true }),
        signal,
      },
      req.model,
    )
    for await (const c of ndjson<ChatChunk>(res)) {
      if (c.error) throw new ErreurApi(c.error)
      onChunk(c)
    }
  },

  /**
   * « Répondre directement » : demande au moteur de refermer TOUT DE SUITE la réflexion de la réponse en cours (il écrit
   * `texte` dans la réflexion, la referme, et le modèle répond à la suite, dans la même génération, son brouillon en
   * tête : rien n'est relu). Rend false si le moteur ne sait pas le faire (Strata, PC distant, modèle en ligne, ancien
   * moteur) ou si rien ne réfléchit en ce moment : chat.ts coupe alors la requête et reprend avec le brouillon.
   */
  async conclure(model: string, texte?: string): Promise<boolean> {
    if (!isLumenEngineModel(model)) return false
    try {
      const r = await json<{ applique?: boolean }>(
        '/api/conclure',
        { method: 'POST', body: JSON.stringify({ model, ...(texte ? { texte } : {}) }), signal: AbortSignal.timeout(5000) },
        model,
      )
      return r.applique === true
    } catch {
      return false
    }
  },

  /**
   * Fait lire au moteur le début d'une requête (consignes, outils, historique) en ne générant qu'un token :
   * la vraie requête, si elle commence pareil, reprend là où la lecture s'est arrêtée. Un seul à la fois ;
   * `chat` l'interrompt. Renvoie false s'il a été interrompu ou a échoué.
   */
  async prewarm(req: ChatRequest): Promise<boolean> {
    if (isApiModel(req.model)) return false // chez un fournisseur en ligne, un préchauffage serait facturé
    warming?.abort()
    const ctl = new AbortController()
    warming = ctl
    try {
      const body = await tuned({ ...req, options: { ...req.options, num_predict: 1 } })
      if (ctl.signal.aborted) return false
      const res = await request('/api/chat', { method: 'POST', body: JSON.stringify({ ...body, stream: false }), signal: ctl.signal }, req.model)
      await res.text()
      return true
    } catch {
      return false
    } finally {
      if (warming === ctl) warming = null
    }
  },
}

let warming: AbortController | null = null

/**
 * Tokens proposés à chaque pas par la tête MTP (« multi-token prediction ») d'un modèle qui en a une (clé GGUF
 * `<architecture>.nextn_predict_layers`, lue dans /api/show). 4 était le meilleur réglage mesuré sur Qwen3.8 27B.
 */
export const MTP_DRAFT_TOKENS = 4

/** Contexte des modes Agent, Web et Labo (TOOLS_MIN_CTX de chat.ts) : Lumen le demande à tous les modèles. */
export const STABLE_CTX = 16384
/** En dessous, l'utilisateur a choisi un petit contexte (mode « mémoire faible ») : on le respecte. */
const SMALL_CTX = 8192

/**
 * Durée pendant laquelle le moteur garde le modèle chargé après une réponse (keep_alive de la requête ; agent/moteurs.ts
 * arrête son processus ensuite). Le décharger fait perdre aussi le prompt déjà lu : au retour d'une pause, il fallait
 * recharger puis relire consignes et outils avant le premier mot.
 */
export const KEEP_ALIVE = '30m'

/** Ce que Lumen lit une fois par modèle dans /api/show pour choisir ses réglages. */
type Traits = {
  /** Tête MTP intégrée (clé GGUF `<architecture>.nextn_predict_layers` > 0). */
  mtp: boolean
  /** Contexte d'entraînement : on ne demande pas plus pour rien. */
  ctxTrain: number
  /**
   * Gabarit à niveaux de réflexion (Qwen3.8) : `think: true` y vaut « xhigh » et ajoute une consigne
   * **en tête** du prompt, avant les outils.
   */
  effortLevels: boolean
}

const NO_TRAITS: Traits = { mtp: false, ctxTrain: 0, effortLevels: false }
const traits = new Map<string, Promise<Traits>>()

function traitsOf(model: string): Promise<Traits> {
  let found = traits.get(model)
  if (!found) {
    found = json<{ model_info?: Record<string, unknown>; template?: string }>('/api/show', { method: 'POST', body: JSON.stringify({ model }) }, model)
      .then((r) => {
        const info = r.model_info ?? {}
        const arch = String(info['general.architecture'] ?? '')
        const template = r.template ?? ''
        const positive = (suffix: string) => Object.entries(info).some(([k, v]) => k.endsWith(suffix) && Number(v) > 0)
        return {
          mtp: positive('.nextn_predict_layers'),
          ctxTrain: Number(info[`${arch}.context_length`]) || 0,
          effortLevels: template.includes('reasoning_effort') && template.includes('xhigh'),
        }
      })
      .catch(() => {
        traits.delete(model) // moteur arrêté ou injoignable : on réessaiera à la prochaine requête
        return NO_TRAITS
      })
    traits.set(model, found)
  }
  return found
}

/** Vrai si le modèle contient une tête MTP. Lu une fois par modèle. */
export const hasMtpHead = (model: string): Promise<boolean> => traitsOf(model).then((t) => t.mtp)

/** Options qui décident de la façon dont le moteur charge le modèle : les mêmes pour toutes ses requêtes. */
type LoadOptions = Pick<ChatOptions, 'draft_num_predict'>

const loadOptionsOf = (t: Traits): LoadOptions => (t.mtp ? { draft_num_predict: MTP_DRAFT_TOKENS } : {})

/** Options de chargement à ajouter à **toutes** les requêtes vers ce modèle (réponse et résumé) ; `ollama.chat` les ajoute déjà. */
export async function draftOptions(model: string): Promise<LoadOptions> {
  return loadOptionsOf(await traitsOf(model))
}

/**
 * Contexte demandé au moteur. On garde un seul contexte d'une requête à l'autre : jamais plus petit que celui du modèle
 * déjà chargé, et au moins celui des modes avec outils ; sinon une bascule « ça va ? » (8 192) puis « crée un fichier »
 * (mode Agent, 16 384) pouvait faire relire tout le prompt.
 */
async function stableCtx(model: string, wanted: number, t: Traits): Promise<number> {
  // Plancher : le contexte des modes avec outils, sauf si l'utilisateur a choisi un petit contexte
  const floor = wanted < SMALL_CTX ? wanted : Math.max(wanted, t.ctxTrain ? Math.min(STABLE_CTX, t.ctxTrain) : STABLE_CTX)
  const loaded = (await ollama.ps().catch((): RunningModel[] => [])).find((r) => r.name === model || r.model === model)
  // Déjà chargé avec au moins autant : on le garde tel quel
  return loaded?.context_length && loaded.context_length >= floor ? loaded.context_length : floor
}

/**
 * Requête réglée pour la vitesse, sans changer ce que voit le modèle :
 *  - mêmes options de chargement et même contexte pour toutes les requêtes ;
 *  - modèle gardé chargé {@link KEEP_ALIVE} ;
 *  - Qwen3.8 : réflexion « medium » au lieu de « xhigh ». La consigne xhigh, placée en tête du prompt, le rendait
 *    différent selon que la réponse réfléchit ou non : le passage de l'un à l'autre faisait relire consignes et outils
 *    (35 s en mode Agent). « medium » n'ajoute rien : avec ou sans réflexion, le début du prompt est identique.
 */
async function tuned(req: ChatRequest): Promise<ChatRequest> {
  const t = await traitsOf(req.model)
  const options: ChatOptions = { ...req.options, ...loadOptionsOf(t) }
  options.num_ctx = await stableCtx(req.model, options.num_ctx ?? STABLE_CTX, t)
  return {
    ...req,
    options,
    keep_alive: req.keep_alive ?? KEEP_ALIVE,
    ...(req.think === true && t.effortLevels ? { think: 'medium' as const } : {}),
  }
}
