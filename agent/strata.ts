// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Moteurs locaux compatibles OpenAI dans Lumen :
 *  - Strata (https://github.com/Niko1221/Strata), http://127.0.0.1:8080, modèles « strata/<id> » sous /strata : les
 *    modèles « mélange d'experts » géants qui gardent en mémoire les experts les plus utilisés et lisent les autres sur
 *    le SSD (Qwen3.8-Flash-Next, 63 Go, sur un Mac de 32 Go) ;
 *  - le moteur de Lumen (dossier moteur/), modèles « lumen/<id> » sous /lumen : un processus par modèle. Les géants
 *    tournent seuls sur http://127.0.0.1:8081 ; les autres chacun sur un port libre, plusieurs à la fois dans un budget
 *    de mémoire (un modèle de discussion et un modèle d'embeddings, par exemple).
 *
 * Tout passe par /lumen (moteur/docs/multiplateforme.md, § 6 et lot U1) : l'interface garde comme contrat interne la forme
 * de l'API REST d'Ollama (/api/tags, ps, show, chat, generate, pull, delete, version, embed), servie ici par Node ; ces
 * moteurs parlent l'API compatible OpenAI (/v1/models, /props, /v1/chat/completions). Ce module traduit l'une vers
 * l'autre sous <chemin>/api/… : src/lib/ollama.ts (nom gardé pour l'instant) y envoie chaque modèle selon son préfixe.
 * Aucune requête ne part vers Ollama.
 *
 * GET <chemin>/api/version : {"version"} ; pour le nôtre {"version", "lumen", "moteur": {version, calcul, python,
 * installe}} (versions de Lumen et du moteur, lues sur le disque sans démarrer le moteur).
 *
 * GET <chemin>/api/tags : pour le nôtre, chaque modèle porte en plus « identifiant » (son nom d'origine : dans Ollama, ou
 * la source téléchargée ; une ancienne conversation y retrouve son modèle), « digest » (SHA-256 de son fichier quand la
 * fiche le donne), « params » et « system » (réglages par défaut et consigne de sa fiche) et, pour un autre nom du même
 * fichier (« mon-ia » sur celui de WhiteRabbitNeo), « alias_de ». Un alias n'a pas de processus à lui : chat, generate et
 * embed vont au processus du modèle qu'il double, avec ses propres réglages et sa propre consigne.
 *
 * Réglages par défaut (comme le Modelfile d'Ollama) : temperature, top_p, top_k, repeat_penalty, seed et num_predict
 * de la fiche s'appliquent quand la requête ne les donne pas ; sa consigne (« system ») quand la requête n'a pas de
 * message système. « stop » n'est pas repris : le moteur s'arrête sur les fins de tour de l'en-tête GGUF.
 *
 * POST <chemin>/api/embed (et /api/embeddings) : plongements, relayés tels quels au processus du modèle (/api/embed de
 * moteur/lumen_moteur/embeddings.py).
 * Démarrage, arrêt, budget de mémoire (les géants seuls, sinon le moins récemment utilisé déchargé), une génération à
 * la fois par modèle (les suivantes attendent leur tour), arrêt après l'inactivité de chaque modèle (son keep_alive) et
 * modèles visibles moteur arrêté : agent/moteurs.ts.
 *
 * GET <chemin>/api/ps : un élément par modèle chargé, à la forme de /api/ps d'Ollama : size (mémoire mesurée du
 * processus : en RAM, plus ce qu'il occupe sur une carte graphique à part), size_vram (sur la carte : mesurée par notre
 * moteur, lumen_carte_octets de /props, 0 sur le processeur seul ; sinon d'après le plan de placement s'il y en a un,
 * sinon tout, comme la mémoire unifiée du Mac), expires_at, context_length ; plus, pour notre moteur, lumen_port (son
 * processus), lumen_attente (requêtes qui attendent leur tour) et lumen_plan (plan de placement, si le moteur le donne
 * dans /props) ; lumen_epingle (les deux moteurs) : chargé par l'utilisateur, gardé jusqu'à « Décharger ».
 *
 * POST <chemin>/api/generate {"model", "keep_alive"} : charger (keep_alive 0 : décharger), comme Ollama ; avec
 * "epingle": true (bouton « Charger » de Lumen), le modèle reste chargé quel que soit le keep_alive des messages
 * suivants, jusqu'à « Décharger » ou l'arrêt de Lumen (agent/moteurs.ts, epingler).
 *
 * GET <chemin>/api/etat → {"demarrages": [{name, depuis, apres?}], "arrets": [{name, raison, texte, quand, code?,
 * signal?}]} : ce que l'interface dit du moteur (src/lib/etatMoteur.ts) ; « apres » et « raison » : inactivite (sa
 * veille : arrêté après son keep_alive), decharge, place, memoire, echec, mort (inattendue : code, signal), suppression.
 * Chaque arrêt est aussi écrit, avec sa raison, dans ~/.lumen/moteur/<moteur>.log.
 *
 * La génération est demandée au processus du modèle SANS délai (posterAuMoteur) : fetch abandonnait une réponse restée
 * muette 300 s, le temps d'une longue lecture de prompt.
 *
 * En plus de l'API d'Ollama, pour notre moteur seulement, son réglage de mémoire (« rapide », « econome » ou « auto » :
 * econome au départ, il grandit jusqu'au mode rapide dans la mémoire vraiment libre du Mac et la rend sous la pression ;
 * par défaut « auto » sous macOS, « rapide » ailleurs, voir agent/moteurs.ts) :
 *   GET  /lumen/api/reglages                       → 200 {"memoire": "rapide"|"econome"|"auto"}
 *   POST /lumen/api/reglages {"memoire": "econome"} → enregistré dans ~/.lumen/moteurs.json, puis :
 *     moteur arrêté                                 → 200 {"memoire", "redemarrage": false}
 *     moteur qui tourne (lancé par Lumen ou non)    → changé À CHAUD (POST /lumen/memoire du moteur, après la réponse
 *                                                     en cours) : 200 {"memoire", "redemarrage": false, "applique": true,
 *                                                     "duree_s"} (« auto » refusé par un moteur trop ancien : passé en
 *                                                     « econome », avec une "note") ; sinon (moteur sans cette route),
 *                                                     en secours :
 *     lancé par Lumen, même mode                    → 200 {"memoire", "redemarrage": false}
 *     lancé par Lumen, autre mode                   → redémarré avec le même modèle ; la réponse attend qu'il soit
 *                                                     prêt (180 s au plus) : 200 {"memoire", "redemarrage": true}, ou
 *                                                     502/503/504 {"error", "memoire", "redemarrage": false} (réglage gardé)
 *     lancé hors de Lumen                           → pas touché : 200 {"memoire", "redemarrage": false, "note"}
 *     mode inconnu ou JSON illisible                → 400 {"error"} (rien d'enregistré)
 * Ses modèles dans /api/tags portent aussi « memoire » (le réglage) : l'interface en déduit la mémoire qu'ils occuperont
 * (src/lib/hardware.ts, memoryGB : « auto » y compte comme « econome », la plus petite empreinte garantie). /api/tags ne
 * liste que les modèles que le moteur sait lire ; les autres (d'une architecture pas encore écrite) sont dans le champ
 * « bientot » : jamais proposés à la discussion, ils ne plantent pas au chargement.
 *
 * Sa bibliothèque (~/.lumen/modeles, agent/bibliotheque.ts et agent/telechargement.ts) :
 *   POST   /lumen/api/pull {"model", "source", "sha256", "vision", "identifiant", "stream"}   téléchargement Hugging Face,
 *                                                    progression NDJSON au format de /api/pull d'Ollama ; client parti → SIGTERM
 *   DELETE /lumen/api/delete {"model": "lumen/<nom>"}   modèle téléchargé : son dossier ; repris d'Ollama : nos liens
 *                                                    seulement, jamais les blobs d'Ollama ; ailleurs (LUMEN_MODELES_DIRS) : 400
 *   DELETE /lumen/api/delete {"identifiant": "<nom dans Ollama>"}   après une suppression dans Ollama : nos liens vers lui
 *   GET    /lumen/api/bibliotheque                   modèles prêts, « bientôt », téléchargements en cours, dernière
 *                                                    reprise d'Ollama, calibration en cours (page Modèles)
 *   POST   /lumen/api/bibliotheque/reprendre         reprend les modèles d'Ollama tout de suite
 * Tout reste sur cet ordinateur (127.0.0.1) : aucun compte, aucune clé, rien de payant (sauf Hugging Face, pour télécharger).
 */
import type { Connect, Plugin } from 'vite'
import http, { type IncomingMessage, type ServerResponse } from 'node:http'
import https from 'node:https'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { Readable } from 'node:stream'
import { BIBLIOTHEQUE, demarrerReprises, enClair, ErreurBibliotheque, etatReprise, lumenInstalle, MOTEUR_DIR, reprendreOllama, supprimer, type Entree } from './bibliotheque'
import {
  adresseServant,
  assurer,
  bibliothequeLumen,
  changerMemoire,
  charges,
  debut,
  decharger,
  enCache,
  epingler,
  ErreurMoteur,
  estModeMemoire,
  etatCalibration,
  etatMoteur,
  fin,
  invaliderListe,
  modeles,
  modelesActifs,
  MOTEURS,
  reglageMemoire,
  resoudre,
  sertMaintenant,
  SUPPRESSION,
  surveillerCalibration,
  surveillerSortie,
  tour,
  type Connu,
  type ModeleMoteur,
  type Moteur,
} from './moteurs'
import { telechargementDe, telechargementsEnCours, tirer, type DemandeTelechargement } from './telechargement'

const MAX_BODY = 64 * 1024 * 1024

type Obj = Record<string, unknown>

type AppelOutil = { id?: string; function: { index?: number; name: string; arguments: unknown } }

type MessageApi = {
  role: string
  content?: string
  images?: string[]
  thinking?: string
  tool_calls?: AppelOutil[]
  tool_name?: string
  tool_call_id?: string
}

type RequeteApi = {
  model?: string
  messages?: MessageApi[]
  options?: { temperature?: number; top_p?: number; top_k?: number; num_predict?: number; repeat_penalty?: number; seed?: number; stop?: string[] }
  think?: boolean | string
  tools?: unknown[]
  stream?: boolean
  keep_alive?: string | number
  prompt?: string
  /** /api/generate (charger) : chargé par l'utilisateur (« Charger »), gardé jusqu'à « Décharger » (agent/moteurs.ts, epingler). */
  epingle?: boolean
  /**
   * Plafond de réflexion (src/lib/reflexion.ts) : passé `max` jetons de réflexion, le moteur de Lumen écrit `fin` dans la
   * réflexion et la referme ; le modèle répond à la suite (reflexion_max, reflexion_fin du moteur). Moteur de Lumen seulement.
   */
  lumen_reflexion?: { max?: unknown; fin?: unknown }
  /** /api/conclure (« Répondre directement ») : phrase écrite dans la réflexion avant de la refermer. */
  texte?: unknown
}

type OpenAIToolCall = { index?: number; id?: string; function?: { name?: string; arguments?: string } }
type OpenAIDelta = { content?: string | null; reasoning_content?: string | null; reasoning?: string | null; tool_calls?: OpenAIToolCall[] }
type OpenAIChoice = { delta?: OpenAIDelta; message?: OpenAIDelta; finish_reason?: string | null }
type OpenAIReply = {
  choices?: OpenAIChoice[]
  usage?: { prompt_tokens?: number; completion_tokens?: number }
  error?: { message?: string } | string
}

// ---------- petits outils

const send = (res: ServerResponse, status: number, data: unknown) => {
  res.statusCode = status
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.end(JSON.stringify(data))
}

/** Seules les pages servies en local (ou un outil sans en-tête Origin, comme curl) peuvent l'appeler. */
function localOrigin(req: IncomingMessage): boolean {
  const origin = req.headers.origin
  if (!origin) return true
  try {
    return ['127.0.0.1', 'localhost', '[::1]'].includes(new URL(origin).hostname)
  } catch {
    return false
  }
}

function readJson(req: IncomingMessage): Promise<RequeteApi> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    let size = 0
    req.on('data', (c: Buffer) => {
      size += c.length
      if (size > MAX_BODY) {
        reject(new Error('Requête trop volumineuse'))
        req.destroy()
      } else chunks.push(c)
    })
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as RequeteApi)
      } catch (e) {
        reject(e)
      }
    })
    req.on('error', reject)
  })
}

const nameOf = (m: Moteur, id: string) => m.prefixe + id
const idOf = (m: Moteur, name = '') => (name.startsWith(m.prefixe) ? name.slice(m.prefixe.length) : name)
const now = () => new Date().toISOString()

/** Erreur de démarrage (moteur absent, trop long, modèle inconnu) : son statut et son message ; sinon 500. */
const sendError = (res: ServerResponse, m: Moteur, e: unknown) => {
  if (res.headersSent) return void res.end()
  if (e instanceof ErreurMoteur) send(res, e.statut, { error: e.message })
  else send(res, 500, { error: `${m.nom} (Lumen) : ${(e as Error).message}` })
}

/** Capacités à la façon d'Ollama : un modèle d'embeddings n'a que « embedding ». */
const capabilities = (x: ModeleMoteur) =>
  x.embeddings
    ? ['embedding']
    : ['completion', ...(x.tools ? ['tools'] : []), ...(x.thinking ? ['thinking'] : []), ...(x.vision ? ['vision'] : [])]

/** Taille en paramètres lue dans le nom (« Qwen3.8-27B » → « 27B », « coder:7b » → « 7B ») ; Flash-Next : ≈ 125 milliards. */
function parametres(x: ModeleMoteur): string {
  // Qwen3.8-Flash-Next : ≈ 125 milliards de paramètres (512 experts par couche, 10 utilisés par mot)
  if (/flash-next/i.test(x.id)) return '125B'
  // DeepSeek V4.1 Flash : ≈ 552 milliards (384 experts par couche, 6 utilisés par mot), sans sa table Engram
  if (/deepseek-v4\.1-flash/i.test(x.id)) return '552B'
  const n = `${x.identifiant ?? ''} ${x.id}`.match(/(?:^|[^a-z0-9.])(\d+(?:\.\d+)?)b(?=$|[^a-z0-9])/i)
  return n ? `${n[1]}B` : ''
}

/** Format des poids lu dans le nom (« …:UD-Q4_K_XL », « …_Q6_K_GGUF », « …-iq3_xxs ») ; '' s'il n'y est pas. */
function quantification(x: ModeleMoteur): string {
  // « _GGUF » qui suit le format dans un nom de dépôt n'en fait pas partie
  const trouves = [...`${x.identifiant ?? ''} ${x.id}`.matchAll(/(?:^|[^a-z0-9])((?:ud-)?i?q\d(?:_(?!gguf)[a-z0-9]+)*|bf16|f16|f32)(?=$|[^a-z0-9])/gi)]
  return (trouves[0]?.[1] ?? '').toUpperCase()
}

function details(m: Moteur, x: ModeleMoteur) {
  return {
    format: 'gguf',
    family: x.architecture ?? m.famille,
    families: [x.architecture ?? m.cle],
    parameter_size: parametres(x),
    quantization_level: quantification(x),
    context_length: x.ctx,
  }
}

/** Réglages de la fiche au format texte de /api/show d'Ollama (« temperature 0.4 », une ligne par valeur). */
const parametresTexte = (params?: Obj) =>
  Object.entries(params ?? {})
    .flatMap(([k, v]) => (Array.isArray(v) ? v.map((x) => `${k} ${JSON.stringify(x)}`) : [`${k} ${typeof v === 'string' ? JSON.stringify(v) : String(v)}`]))
    .join('\n')

// ---------- versions (GET /lumen/api/version)

const lireTexte = (p: string) => {
  try {
    return readFileSync(p, 'utf8')
  } catch {
    return ''
  }
}

/**
 * Versions de Lumen et de son moteur, lues sur le disque (rien n'est démarré) : celle de Lumen (package.json) ; le moteur
 * est dans le même dépôt et porte la même ; son calcul (MLX figé dans requirements-mac.txt sur Mac, ggml figé dans
 * moteur/ggml/VERSION.txt ailleurs) et la version de Python de son environnement (moteur/.venv/pyvenv.cfg).
 */
function versions() {
  let lumen = ''
  try {
    lumen = String((JSON.parse(lireTexte(path.join(MOTEUR_DIR, '..', 'package.json'))) as Obj).version ?? '')
  } catch {
    /* package.json illisible */
  }
  const mlx = lireTexte(path.join(MOTEUR_DIR, 'requirements-mac.txt')).match(/^mlx==(\S+)/m)?.[1]
  const ggml = lireTexte(path.join(MOTEUR_DIR, 'ggml', 'VERSION.txt')).match(/^etiquette\s*=\s*(\S+)/m)?.[1]
  const python = lireTexte(path.join(MOTEUR_DIR, '.venv', 'pyvenv.cfg')).match(/^version(?:_info)?\s*=\s*(\S+)/m)?.[1]
  const mac = process.platform === 'darwin' && process.arch === 'arm64'
  return {
    version: lumen || '?',
    lumen: lumen || '?',
    moteur: {
      version: lumen || '?',
      calcul: mac && mlx ? `MLX ${mlx}` : ggml ? `ggml ${ggml}` : null,
      python: python ?? null,
      installe: lumenInstalle(),
    },
  }
}

// ---------- traduction de l'API de Lumen (forme de celle d'Ollama) vers celle d'OpenAI

/** Image du champ `images` d'Ollama (base64 nu) → data URL ; le type vient des premiers octets (PNG par défaut).
 *  Le moteur de Lumen lit le format dans les octets eux-mêmes (moteur/lumen_moteur/vision/commun.py). */
export function dataUrlImage(b: string): string {
  if (b.startsWith('data:')) return b
  const type = b.startsWith('/9j/') ? 'jpeg' : b.startsWith('UklGR') ? 'webp' : b.startsWith('R0lGOD') ? 'gif' : 'png'
  return `data:image/${type};base64,${b}`
}

/** Contenu OpenAI d'un message : son texte seul, ou, s'il porte des images, une liste « texte d'abord, puis les images ». */
function contenuAvecImages(msg: MessageApi): string | Obj[] {
  const images = msg.images ?? []
  if (!images.length) return msg.content ?? ''
  return [{ type: 'text', text: msg.content ?? '' }, ...images.map((b) => ({ type: 'image_url', image_url: { url: dataUrlImage(b) } }))]
}

/**
 * Requête de l'interface → requête OpenAI pour le processus qui sert `id` (le modèle lui-même, ou celui qu'un alias double) ;
 * `connu` : ce qu'on sait du modèle demandé (ses réglages par défaut et sa consigne, voir l'en-tête).
 */
/**
 * Socle intermédiaire (moteur de Lumen, « lumen_socle » de moteur/lumen_moteur/serveur.py) : le début STABLE des
 * consignes, jusqu'à la liste des souvenirs de l'utilisateur (src/lib/memoire.ts, rendre : « Ce que tu sais de
 * l'utilisateur » en début de ligne), en points de code. Le moteur y garde un état, en mémoire et sur le disque : un
 * souvenir retenu ne fait plus relire les consignes et les outils d'une nouvelle conversation (4 749 jetons).
 */
export const TETE_SOUVENIRS = "\nCe que tu sais de l'utilisateur"
export function debutStable(system: unknown): number | undefined {
  if (typeof system !== 'string') return undefined
  const i = system.indexOf(TETE_SOUVENIRS)
  return i > 0 ? Array.from(system.slice(0, i)).length : undefined
}

/** Plafond de réflexion demandé, nettoyé : 64 à 65 536 jetons, phrase de fin de 400 caractères au plus. */
function plafondReflexion(v: RequeteApi['lumen_reflexion']): Obj {
  const max = Number(v?.max)
  if (!Number.isFinite(max) || max < 64) return {}
  const fin = typeof v?.fin === 'string' ? v.fin.slice(0, 400) : ''
  return { reflexion_max: Math.min(65_536, Math.round(max)), ...(fin ? { reflexion_fin: fin } : {}) }
}

/**
 * « Répondre directement » : demande au processus qui sert `id` de refermer tout de suite la réflexion de la réponse en
 * cours (POST /lumen/conclure du moteur de Lumen). Jamais d'erreur : {applique: false} si le moteur ne sait pas le faire
 * (ancienne version, Strata), si le modèle n'est pas chargé ou si rien ne réfléchit ; l'interface coupe alors la requête
 * et reprend avec le brouillon (src/chat.ts).
 */
async function conclure(m: Moteur, res: ServerResponse, body: RequeteApi, id: string) {
  if (m.cle !== 'lumen') return send(res, 200, { applique: false })
  const adresse = await adresseServant(m, id).catch(() => null)
  if (!adresse) return send(res, 200, { applique: false })
  const texte = typeof body.texte === 'string' ? body.texte.slice(0, 400) : ''
  try {
    const r = await fetch(`${adresse}/lumen/conclure`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(texte ? { texte } : {}),
      signal: AbortSignal.timeout(4000),
    })
    const j = r.ok ? ((await r.json()) as Obj) : {}
    return send(res, 200, { applique: j.applique === true })
  } catch {
    return send(res, 200, { applique: false })
  }
}

/**
 * Gabarit à niveaux de réflexion (Qwen3.8 : « reasoning_effort », « xhigh ») : sans niveau, think: true y vaut
 * « xhigh », dont la consigne (38 jetons) s'écrit EN TÊTE du prompt, avant les outils ; sans réflexion, rien. Passer
 * d'une requête qui réfléchit à une qui ne réfléchit pas changeait donc le tout premier jeton : le moteur relisait tout
 * (« 4410 jetons dont 0 repris » puis « 4371 dont 0 repris » au journal du 08/12/2026, scripts/test-prefixe.mjs).
 */
export const aNiveauxDeReflexion = (gabarit?: string) => !!gabarit && gabarit.includes('reasoning_effort') && gabarit.includes('xhigh')

/** Gabarit du modèle que sert un processus du moteur de Lumen (adresse) : connu du pont, sinon lu dans son /props. */
const gabarits = new Map<string, string>()
/** Dernier essai resté sans gabarit, par processus et modèle : on réessaie plus tard, pas à chaque requête. */
const essaisGabarit = new Map<string, number>()
const REESSAI_GABARIT = 20_000
async function gabaritServi(m: Moteur, id: string, adresse: string): Promise<string> {
  const cle = `${adresse}|${id}`
  const garde = gabarits.get(cle)
  if (garde) return garde
  // Lu quand il tournait (moteurs.json) : un /props muet ne l'efface plus (agent/moteurs.ts, lire)
  const enMemoire = async () => (await enCache(m, id).catch(() => undefined))?.template || ''
  // Inconnu au dernier essai (jamais lu, moteur occupé ou qui démarre) : on ne redemande qu'au bout de 20 s. Avant,
  // chaque requête interrogeait le moteur (jusqu'à 3 s + 2 s) pendant qu'il était trop occupé pour répondre
  if (Date.now() - (essaisGabarit.get(cle) ?? 0) < REESSAI_GABARIT) return enMemoire()
  let gabarit = ((await modelesActifs(m).catch(() => null)) ?? []).find((y) => y.id === id)?.template || (await enMemoire())
  if (!gabarit) {
    const props: Obj = await fetch(`${adresse}/props`, { signal: AbortSignal.timeout(2000) })
      .then((r): Promise<Obj> | Obj => (r.ok ? (r.json() as Promise<Obj>) : {}))
      .catch((): Obj => ({}))
    gabarit = String(props.chat_template ?? '')
  }
  if (gabarit) {
    gabarits.set(cle, gabarit)
    essaisGabarit.delete(cle)
  } else essaisGabarit.set(cle, Date.now())
  return gabarit
}

/**
 * `niveaux` : le gabarit du modèle a des niveaux de réflexion (aNiveauxDeReflexion) ; think: true y devient « medium »,
 * qui n'ajoute rien au prompt (moteur de Lumen seulement : l'interface le fait déjà, mais un autre client, ou une page
 * qui n'a pas pu lire le gabarit, envoyait true tel quel).
 */
export function toOpenAI(id: string, body: RequeteApi, connu: Connu | null = null, lumen = false, niveaux = false): Obj {
  const messages: Obj[] = []
  // Consigne de la fiche, comme le SYSTEM d'un Modelfile : seulement si la requête n'en donne pas
  if (connu?.system && !(body.messages ?? []).some((x) => x.role === 'system')) messages.push({ role: 'system', content: connu.system })
  // L'interface relie un résultat d'outil à son appel par le nom de l'outil (comme l'API d'Ollama), OpenAI par un identifiant : on en donne un à chaque appel
  const pending: { id: string; name: string }[] = []
  let n = 0
  for (const msg of body.messages ?? []) {
    if (msg.role === 'assistant') {
      const calls = (msg.tool_calls ?? []).map((c) => {
        const id = c.id || `call_${++n}`
        pending.push({ id, name: c.function.name })
        const args = typeof c.function.arguments === 'string' ? c.function.arguments : JSON.stringify(c.function.arguments ?? {})
        return { id, type: 'function', function: { name: c.function.name, arguments: args } }
      })
      messages.push({
        role: 'assistant',
        content: msg.content ?? '',
        ...(msg.thinking ? { reasoning_content: msg.thinking } : {}),
        ...(calls.length ? { tool_calls: calls } : {}),
      })
    } else if (msg.role === 'tool') {
      const match = pending.find((p) => (msg.tool_call_id ? p.id === msg.tool_call_id : p.name === msg.tool_name)) ?? pending[0]
      const id = msg.tool_call_id || match?.id || `call_${++n}`
      if (match) pending.splice(pending.indexOf(match), 1)
      // Un résultat d'outil peut porter des images (capture d'écran, « Voir la page ») : elles suivent son texte, comme
      // pour un message de l'utilisateur ; le gabarit de Qwen3.8 les écrit dans <tool_response>
      messages.push({ role: 'tool', tool_call_id: id, content: contenuAvecImages(msg) })
    } else {
      messages.push({ role: msg.role, content: contenuAvecImages(msg) })
    }
  }

  // Réglages de la fiche pour ce que la requête ne donne pas
  const o: NonNullable<RequeteApi['options']> = { ...body.options }
  for (const k of ['temperature', 'top_p', 'top_k', 'repeat_penalty', 'seed', 'num_predict'] as const) {
    const v = connu?.params?.[k]
    if (o[k] === undefined && typeof v === 'number') o[k] = v
  }
  // Réflexion : false = aucune ; true = celle du modèle ; « low » / « medium » / « high » = ce niveau (gabarit Qwen3.8).
  // preserve_thinking n'est PAS forcé à false : avec false, le gabarit réécrit les anciens tours de l'assistant sans leur
  // bloc <think> dès qu'une nouvelle question arrive ; le texte du prompt change alors juste avant les résultats d'outils
  // et le moteur doit tout relire depuis là (3 000 jetons, 29 s mesurées). Par défaut, le gabarit garde ces blocs :
  // chaque tour se réécrit à l'identique et la conversation se reprend là où elle s'était arrêtée.
  const kwargs: Obj = {}
  if (body.think === false) kwargs.enable_thinking = false
  else if (body.think !== undefined) {
    kwargs.enable_thinking = true
    if (typeof body.think === 'string') kwargs.reasoning_effort = body.think
    else if (lumen && niveaux) kwargs.reasoning_effort = 'medium'
  }
  const streaming = body.stream !== false
  const socle = lumen && messages[0]?.role === 'system' ? debutStable(messages[0].content) : undefined
  return {
    model: id,
    messages,
    stream: streaming,
    ...(streaming ? { stream_options: { include_usage: true } } : {}),
    ...(o.num_predict && o.num_predict > 0 ? { max_tokens: o.num_predict } : {}),
    ...(o.temperature !== undefined ? { temperature: o.temperature } : {}),
    ...(o.top_p !== undefined ? { top_p: o.top_p } : {}),
    ...(o.top_k !== undefined ? { top_k: o.top_k } : {}),
    ...(o.repeat_penalty !== undefined ? { repeat_penalty: o.repeat_penalty } : {}),
    ...(o.seed !== undefined ? { seed: o.seed } : {}),
    ...(o.stop?.length ? { stop: o.stop } : {}),
    ...(body.tools?.length ? { tools: body.tools } : {}),
    // Plafond de réflexion : moteur de Lumen seulement (un autre serveur pourrait refuser ces champs)
    ...(lumen && body.think !== false ? plafondReflexion(body.lumen_reflexion) : {}),
    // Moteur de Lumen seulement : place du socle intermédiaire (voir debutStable)
    ...(socle ? { lumen_socle: socle } : {}),
    chat_template_kwargs: kwargs,
  }
}

/** Arguments d'un appel arrivés en entier : un objet JSON complet (aucun début d'objet ne l'est). */
export function objetJsonComplet(raw: string): boolean {
  if (!raw.trim().endsWith('}')) return false
  try {
    const v = JSON.parse(raw) as unknown
    return !!v && typeof v === 'object' && !Array.isArray(v)
  } catch {
    return false
  }
}

function parseArgs(raw: string): Record<string, unknown> {
  try {
    const v = JSON.parse(raw || '{}') as unknown
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : { value: v }
  } catch {
    return { _texte: raw }
  }
}

const errorText = (e: OpenAIReply['error']) => (typeof e === 'string' ? e : e?.message) ?? 'erreur inconnue'

/**
 * Lit un flux SSE d'OpenAI (« data: {…} » par ligne, « data: [DONE] » à la fin). `lu.fini` : « [DONE] » reçu. Le moteur
 * de Lumen termine son flux en fermant la connexion : sans « [DONE] » (ni raison de fin), le flux a été coupé.
 */
async function* sse(res: Response, lu: { fini: boolean } = { fini: false }): AsyncGenerator<OpenAIReply> {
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
      if (!line.startsWith('data:')) continue
      const data = line.slice(5).trim()
      if (data === '[DONE]') {
        lu.fini = true
        return
      }
      try {
        yield JSON.parse(data) as OpenAIReply
      } catch {
        /* commentaire ou ligne coupée : ignorée */
      }
    }
  }
}

/**
 * POST JSON au processus d'un moteur, SANS délai, et sa réponse (corps en flux) ; `signal` coupe la connexion. fetch
 * (undici) abandonne une réponse restée muette 300 s (headersTimeout, bodyTimeout ; vérifié : « terminated »,
 * UND_ERR_BODY_TIMEOUT après 301 s). Or le moteur se tait pendant qu'il lit le prompt : 226 s mesurées sur Flash-Next
 * (~/.lumen/moteur/lumen.log), davantage après un redémarrage (cache vide : toute la conversation à relire) ou derrière
 * la lecture d'un préchauffage abandonné, que le moteur finit d'abord. La réponse s'arrêtait alors en « Le moteur de
 * Lumen : terminated », comme si le moteur était mort, alors qu'il travaillait.
 */
function posterAuMoteur(url: string, corps: unknown, signal: AbortSignal): Promise<Response> {
  return new Promise((resolve, reject) => {
    const donnees = Buffer.from(JSON.stringify(corps))
    const envoi = (url.startsWith('https:') ? https : http).request(
      url,
      // agent: false : une connexion par requête, jamais une connexion gardée vers un processus arrêté entre-temps
      { method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': donnees.length }, signal, agent: false },
      (r) => {
        const entetes = new Headers()
        for (const [k, v] of Object.entries(r.headers)) if (v !== undefined) entetes.set(k, Array.isArray(v) ? v.join(', ') : v)
        const statut = r.statusCode && r.statusCode >= 200 && r.statusCode <= 599 ? r.statusCode : 502
        resolve(new Response(Readable.toWeb(r) as unknown as ReadableStream<Uint8Array>, { status: statut, statusText: r.statusMessage ?? '', headers: entetes }))
      },
    )
    envoi.on('error', reject)
    envoi.end(donnees)
  })
}

/**
 * Message d'une réponse coupée : si le processus du modèle n'est plus là (mort pendant la réponse : noté dans son journal
 * par agent/moteurs.ts, et oublié), on le dit, et qu'il redémarrera au prochain message ; sinon `detail` tel quel.
 */
async function perdu(m: Moteur, id: string, detail: string): Promise<string> {
  // Le temps que la fin du processus soit constatée (son code et son signal vont au journal)
  await new Promise((r) => setTimeout(r, 300))
  const parti = !(await sertMaintenant(m, id).catch(() => true))
  return parti
    ? `${m.nom} s'est arrêté pendant la réponse${detail.startsWith(':') ? ` (${detail.slice(1).trim()})` : ''} : il redémarrera tout seul au prochain message.`
    : `${m.nom} ${detail}`
}

// ---------- routes

async function chat(m: Moteur, req: IncomingMessage, res: ServerResponse, body: RequeteApi, r: { id: string; connu: Connu | null }) {
  const ctl = new AbortController()
  // « Arrêter » dans Lumen (ou page rechargée) : on coupe aussi le moteur, sinon il continue d'écrire pour personne
  res.on('close', () => {
    if (!res.writableEnded) ctl.abort()
  })
  req.on('aborted', () => ctl.abort())
  const started = process.hrtime.bigint()
  // Un alias passe par le processus du modèle qu'il double
  const id = r.id
  debut(m, id)
  let passer: (() => void) | undefined
  try {
    // Modèle pas chargé : Lumen démarre son processus et la requête attend (l'interface affiche « Génération… »). Un
    // message de l'utilisateur est urgent (une calibration en cours est arrêtée) ; un préchauffage (stream false,
    // num_predict 1, src/lib/ollama.ts) attend qu'elle finisse
    const prechauffage = body.stream === false && body.options?.num_predict === 1
    const demande = { urgent: !prechauffage, signal: ctl.signal }
    let adresse: string
    try {
      adresse = await assurer(m, id, demande)
    } catch (e) {
      if (!ctl.signal.aborted) sendError(res, m, e)
      return
    }
    if (ctl.signal.aborted) return
    const loaded = process.hrtime.bigint()
    // Une génération à la fois par modèle : une requête arrivée pendant celle d'une autre attend ici son tour. Le sien
    // venu, le modèle est-il toujours chargé (arrêté entre-temps pour faire de la place) ? Sinon il redémarre
    try {
      passer = await tour(m, id, ctl.signal)
      adresse = await assurer(m, id, demande)
    } catch (e) {
      if (!ctl.signal.aborted) sendError(res, m, e)
      return
    }
    if (ctl.signal.aborted) return
    let upstream: Response
    try {
      // Sans délai : une longue lecture de prompt (plusieurs minutes) n'est pas une panne (voir posterAuMoteur)
      const niveaux = m.cle === 'lumen' && body.think === true && aNiveauxDeReflexion(await gabaritServi(m, id, adresse))
      upstream = await posterAuMoteur(`${adresse}/v1/chat/completions`, toOpenAI(id, body, r.connu, m.cle === 'lumen', niveaux), ctl.signal)
    } catch {
      if (!ctl.signal.aborted) send(res, 502, { error: await perdu(m, id, `ne répond pas (${adresse})`) })
      return
    }
    if (!upstream.ok) {
      const text = await upstream.text().catch(() => '')
      let msg = text || upstream.statusText
      try {
        msg = errorText((JSON.parse(text) as OpenAIReply).error)
      } catch {
        /* corps non JSON */
      }
      return send(res, upstream.status === 404 ? 404 : 502, { error: `${m.nom} : ${msg.slice(0, 500)}` })
    }

    const base = { model: body.model, created_at: now() }

    if (body.stream === false) {
      const j = (await upstream.json()) as OpenAIReply
      if (j.error) return send(res, 502, { error: `${m.nom} : ${errorText(j.error)}` })
      const choice = j.choices?.[0]
      const msg = choice?.message ?? {}
      const thinking = msg.reasoning_content ?? msg.reasoning
      const calls = (msg.tool_calls ?? []).map((c, index) => ({
        ...(c.id ? { id: c.id } : {}),
        function: { index, name: c.function?.name ?? '', arguments: parseArgs(c.function?.arguments ?? '') },
      }))
      return send(res, 200, {
        ...base,
        message: { role: 'assistant', content: msg.content ?? '', ...(thinking ? { thinking } : {}), ...(calls.length ? { tool_calls: calls } : {}) },
        done: true,
        done_reason: choice?.finish_reason === 'length' ? 'length' : 'stop',
        total_duration: Number(process.hrtime.bigint() - started),
        load_duration: Number(loaded - started),
        prompt_eval_count: j.usage?.prompt_tokens ?? 0,
        eval_count: j.usage?.completion_tokens ?? 0,
      })
    }

    res.statusCode = 200
    res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8')
    res.setHeader('Cache-Control', 'no-cache')
    const write = (o: Obj) => res.write(`${JSON.stringify({ ...base, created_at: now(), ...o })}\n`)

    // Les appels d'outils arrivent en morceaux (nom, puis arguments par bouts) : on les assemble, et chacun part dès qu'il
    // est complet (ses arguments forment un objet JSON entier ; le moteur de Lumen les envoie d'un bloc), dans l'ordre :
    // l'interface lance une lecture pendant que le modèle écrit encore les appels suivants (src/chat.ts, precoces).
    // Les autres partent à la fin, comme avant.
    const calls = new Map<number, { id: string; name: string; args: string }>()
    let envoyes = 0 // appels déjà envoyés : les `envoyes` premiers, par ordre d'index
    const ordre = () => [...calls.entries()].sort(([a], [b]) => a - b)
    const envoyer = (liste: [number, { id: string; name: string; args: string }][]) => {
      if (!liste.length) return
      const toolCalls = liste.map(([index, c]) => ({ ...(c.id ? { id: c.id } : {}), function: { index, name: c.name, arguments: parseArgs(c.args) } }))
      write({ message: { role: 'assistant', content: '', tool_calls: toolCalls }, done: false })
      envoyes += liste.length
    }
    const complets = () => {
      const prets: [number, { id: string; name: string; args: string }][] = []
      for (const e of ordre().slice(envoyes)) {
        if (!e[1].name || !objetJsonComplet(e[1].args)) break
        prets.push(e)
      }
      envoyer(prets)
    }
    let firstAt: bigint | null = null
    let usage: OpenAIReply['usage'] | null = null
    let finish = 'stop'
    let pieces = 0
    // Fin annoncée (« [DONE] », ou une raison de fin) : sans elle, le moteur a fermé la connexion au milieu (il est mort)
    const lu = { fini: false }
    let raisonVue = false
    try {
      for await (const ev of sse(upstream, lu)) {
        if (ev.error) throw new Error(errorText(ev.error))
        if (ev.usage) usage = ev.usage
        for (const choice of ev.choices ?? []) {
          const d = choice.delta ?? {}
          const thinking = d.reasoning_content ?? d.reasoning
          if (d.content || thinking) {
            firstAt ??= process.hrtime.bigint()
            pieces++
            write({ message: { role: 'assistant', content: d.content ?? '', ...(thinking ? { thinking } : {}) }, done: false })
          }
          for (const tc of d.tool_calls ?? []) {
            firstAt ??= process.hrtime.bigint()
            const i = tc.index ?? 0
            const cur = calls.get(i) ?? { id: '', name: '', args: '' }
            if (tc.id) cur.id = tc.id
            if (tc.function?.name) cur.name += tc.function.name
            if (tc.function?.arguments) cur.args += tc.function.arguments
            calls.set(i, cur)
          }
          if (d.tool_calls?.length) complets()
          if (choice.finish_reason) {
            finish = choice.finish_reason
            raisonVue = true
          }
        }
      }
      if (!lu.fini && !raisonVue && !ctl.signal.aborted) throw new Error('réponse coupée avant la fin')
    } catch (e) {
      if (ctl.signal.aborted) return
      write({ error: await perdu(m, id, `: ${(e as Error).message}`), done: true })
      return res.end()
    }
    if (ctl.signal.aborted) return
    envoyer(ordre().slice(envoyes))
    const end = process.hrtime.bigint()
    write({
      message: { role: 'assistant', content: '' },
      done: true,
      done_reason: finish === 'length' ? 'length' : 'stop',
      total_duration: Number(end - started),
      load_duration: Number(loaded - started),
      prompt_eval_count: usage?.prompt_tokens ?? 0,
      eval_count: usage?.completion_tokens ?? pieces,
      eval_duration: Number(end - (firstAt ?? end)),
    })
    res.end()
  } finally {
    // Au suivant ; puis arrêt programmé après keep_alive (30 min par défaut) si Lumen a lancé le processus du modèle
    passer?.()
    fin(m, id, body.keep_alive)
  }
}

async function handler(m: Moteur, req: Connect.IncomingMessage, res: ServerResponse) {
  if (!localOrigin(req)) return send(res, 403, { error: 'Origine refusée' })
  const url = (req.url ?? '/').split('?')[0]
  try {
    if (req.method === 'GET' && url === '/api/version') return send(res, 200, m.cle === 'lumen' ? versions() : { version: m.cle })

    // Tous ses modèles, même moteur arrêté : Lumen le démarrera au premier message. Pour le nôtre, à part : ceux qu'il
    // ne sait pas encore lire (« bientot »), jamais proposés à la discussion
    if (req.method === 'GET' && url === '/api/tags') {
      const [{ tous }, mode, biblio] = await Promise.all([
        modeles(m),
        m.cle === 'lumen' ? reglageMemoire() : undefined,
        m.cle === 'lumen' ? bibliothequeLumen() : undefined,
      ])
      return send(res, 200, {
        models: tous.map((x) => ({
          name: nameOf(m, x.id),
          model: nameOf(m, x.id),
          size: x.size,
          digest: x.sha256 ?? `${m.cle}-${x.id}`,
          modified_at: x.modified,
          details: details(m, x),
          capabilities: capabilities(x),
          // Notre moteur : son réglage de mémoire (src/lib/hardware.ts en déduit ce qu'il occupera ; « auto » : comme econome)
          ...(mode ? { memoire: mode } : {}),
          // Nom d'origine, réglages et consigne de la fiche, modèle doublé par un alias (voir l'en-tête)
          ...(x.identifiant ? { identifiant: x.identifiant } : {}),
          ...(x.params ? { params: x.params } : {}),
          ...(x.system ? { system: x.system } : {}),
          ...(x.alias ? { alias_de: nameOf(m, x.alias) } : {}),
        })),
        ...(biblio ? { bientot: biblio.bientot.map((e) => vueEntree(m, e)) } : {}),
      })
    }

    // Bibliothèque de notre moteur, pour la page Modèles (voir l'en-tête)
    if (m.cle === 'lumen' && url === '/api/bibliotheque' && req.method === 'GET') {
      const [{ entrees, bientot }, calibration] = await Promise.all([bibliothequeLumen(), etatCalibration()])
      return send(res, 200, {
        dossier: enClair(BIBLIOTHEQUE),
        modeles: entrees.filter((e) => e.pris_en_charge).map((e) => vueEntree(m, e)),
        bientot: bientot.map((e) => vueEntree(m, e)),
        telechargements: telechargementsEnCours(),
        reprise: etatReprise(),
        calibration,
      })
    }
    if (m.cle === 'lumen' && url === '/api/bibliotheque/reprendre' && req.method === 'POST') {
      const etat = await reprendreOllama(true)
      invaliderListe()
      return send(res, 200, etat)
    }

    // Réglage de mémoire de notre moteur (voir l'en-tête et changerMemoire dans agent/moteurs.ts)
    if (url === '/api/reglages' && m.cle === 'lumen') {
      if (req.method === 'GET') return send(res, 200, { memoire: await reglageMemoire() })
      if (req.method !== 'POST') return send(res, 405, { error: 'Méthode non prise en charge' })
      let corps: unknown
      try {
        corps = await readJson(req)
      } catch {
        return send(res, 400, { error: 'Réglages illisibles : JSON attendu, par exemple {"memoire": "econome"}.' })
      }
      const mode = (corps as { memoire?: unknown } | null)?.memoire
      if (!estModeMemoire(mode)) {
        const lu = mode === undefined ? '' : ` : « ${String(typeof mode === 'string' ? mode : JSON.stringify(mode)).slice(0, 40)} »`
        return send(res, 400, { error: `Mode de mémoire inconnu${lu}. Choisissez « auto », « rapide » ou « econome ».` })
      }
      try {
        return send(res, 200, await changerMemoire(m, mode))
      } catch (e) {
        if (!(e instanceof ErreurMoteur)) throw e
        return send(res, e.statut, { error: `${e.message}\n(Le mode « ${mode} » est enregistré.)`, memoire: mode, redemarrage: false })
      }
    }

    // Ce que fait le moteur au-delà des modèles chargés : démarrages en cours, dernier arrêt de chaque modèle et sa
    // raison (veille après inactivité, mort inattendue…), pour que l'interface le dise (src/lib/etatMoteur.ts)
    if (req.method === 'GET' && url === '/api/etat') {
      const e = etatMoteur(m)
      return send(res, 200, {
        demarrages: e.demarrages.map((d) => ({ name: nameOf(m, d.modele), depuis: d.depuis, ...(d.apres ? { apres: d.apres } : {}) })),
        arrets: e.arrets.map(({ modele, ...a }) => ({ name: nameOf(m, modele), ...a })),
      })
    }

    // Seulement ceux qui tournent, un élément par modèle (voir l'en-tête)
    if (req.method === 'GET' && url === '/api/ps') {
      return send(res, 200, {
        models: (await charges(m)).map((c) => ({
          name: nameOf(m, c.modele.id),
          model: nameOf(m, c.modele.id),
          // Mémoire vraiment occupée (experts gardés + reste du modèle), pas les 63 Go du fichier : le reste est lu sur le SSD
          size: c.size,
          size_vram: c.size_vram,
          // Arrêt programmé si Lumen a lancé son processus, sinon il garde le modèle tant qu'il tourne
          expires_at: c.expires_at,
          context_length: c.modele.ctx,
          details: details(m, c.modele),
          ...(m.cle === 'lumen' ? { lumen_port: c.port, lumen_attente: c.attente } : {}),
          // Chargé par l'utilisateur (« Charger ») : gardé jusqu'à « Décharger » (expires_at : jamais)
          ...(c.epingle ? { lumen_epingle: true } : {}),
          ...(c.plan ? { lumen_plan: c.plan } : {}),
        })),
      })
    }

    if (req.method !== 'POST' && req.method !== 'DELETE') return send(res, 405, { error: 'Méthode non prise en charge' })
    const body = await readJson(req)
    // Un alias (« mon-ia ») est servi par le processus du modèle dont il partage le fichier : `id` est celui de ce processus
    const r = await resoudre(m, idOf(m, body.model))
    const id = r.id

    if (url === '/api/chat') return await chat(m, req, res, body, r)

    // « Répondre directement » : la réflexion en cours se referme et la réponse s'écrit à la suite (voir conclure)
    if (url === '/api/conclure') return await conclure(m, res, body, id)

    // Plongements (modèle d'embeddings) : relayés tels quels au processus du modèle
    if (url === '/api/embed' || url === '/api/embeddings') return await embed(m, res, body, id)

    // Téléchargement depuis Hugging Face (agent/telechargement.ts) ; une fois prêt, la liste est relue avant « success »
    if (m.cle === 'lumen' && url === '/api/pull') {
      return await tirer(body as DemandeTelechargement, res, async () => {
        invaliderListe()
        await bibliothequeLumen()
      })
    }

    if (m.cle === 'lumen' && url === '/api/delete') {
      if (r.connu?.alias) {
        return send(res, 400, {
          error: `« ${r.connu.identifiant ?? body.model} » est un autre nom du fichier de « ${nameOf(m, r.connu.alias)} » : il n'occupe aucune place à lui. Supprimez celui-ci pour libérer le disque.`,
        })
      }
      return await supprimerModele(m, res, body as RequeteApi & { identifiant?: string })
    }

    if (url === '/api/show') {
      // Moteur arrêté : ce qu'on en a gardé la dernière fois qu'il tournait (sans le démarrer pour si peu)
      const lu = ((await modelesActifs(m)) ?? []).find((y) => y.id === id) ?? (await enCache(m, id))
      const { tous } = await modeles(m)
      const demande = tous.find((y) => y.id === idOf(m, body.model))
      if (!lu) {
        return demande
          ? send(res, 503, { error: `${m.nom} est arrêté : les capacités de « ${demande.id} » seront connues après son premier démarrage.` })
          : send(res, 404, { error: `Modèle « ${body.model} » introuvable dans ${m.nom}` })
      }
      // Ce qu'on sait du modèle demandé (alias compris : ses réglages, sa consigne), capacités et gabarit lus quand il tournait
      const x: ModeleMoteur = { ...lu, ...(demande ?? {}), template: lu.template, tools: lu.tools, thinking: lu.thinking, vision: lu.vision }
      const arch = x.architecture ?? m.cle
      return send(res, 200, {
        // Le vrai gabarit : Lumen y lit les niveaux de réflexion (« reasoning_effort », « xhigh ») pour choisir « medium »
        template: x.template,
        details: details(m, x),
        // Comme Ollama : le contexte d'ENTRAÎNEMENT ici (src/lib/ollama.ts, ctxTrain) ; celui du moteur dans details
        model_info: { 'general.architecture': arch, [`${arch}.context_length`]: x.ctxEntrainement || x.ctx },
        capabilities: capabilities(x),
        modified_at: x.modified,
        ...(x.params ? { parameters: parametresTexte(x.params) } : {}),
        ...(x.system ? { system: x.system } : {}),
        ...(x.identifiant ? { identifiant: x.identifiant } : {}),
      })
    }

    if (url === '/api/generate') {
      // « Décharger » : le processus de ce modèle s'arrête et rend sa mémoire
      if (body.keep_alive === 0 || body.keep_alive === '0') {
        await decharger(m, id)
        return send(res, 200, { model: body.model, created_at: now(), response: '', done: true, done_reason: 'unload' })
      }
      if (body.prompt) return send(res, 400, { error: `${m.nom} : seule la discussion (/api/chat) est prise en charge.` })
      // « Charger » : démarre son processus s'il le faut (l'utilisateur attend : une calibration en cours est arrêtée),
      // puis arrêt programmé selon keep_alive. {"epingle": true} (bouton « Charger » de Lumen) : épinglé, gardé jusqu'à
      // « Décharger » ou l'arrêt de Lumen. Les chargements de l'accès distant (téléphone, autre ordinateur) n'envoient pas
      // ce champ (agent/distant.ts) : ils gardent leur keep_alive
      debut(m, id)
      try {
        await assurer(m, id, { urgent: true })
        if (body.epingle === true) epingler(m, id)
      } finally {
        fin(m, id, body.keep_alive)
      }
      return send(res, 200, { model: body.model, created_at: now(), response: '', done: true, done_reason: 'load', ...(body.epingle === true ? { epingle: true } : {}) })
    }

    if (['/api/delete', '/api/pull', '/api/copy', '/api/create', '/api/push'].includes(url)) return send(res, 400, { error: m.geres })
    return send(res, 404, { error: `Route inconnue pour ${m.nom} : ${url}` })
  } catch (e) {
    sendError(res, m, e)
  }
}

/** POST /api/embed : démarre le processus du modèle s'il le faut, puis lui relaie la requête et rend sa réponse. */
async function embed(m: Moteur, res: ServerResponse, body: RequeteApi, id: string) {
  debut(m, id)
  try {
    const adresse = await assurer(m, id, { urgent: true })
    const amont = await fetch(`${adresse}/api/embed`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...body, model: id }),
    })
    const texte = await amont.text()
    res.statusCode = amont.status
    res.setHeader('Content-Type', 'application/json; charset=utf-8')
    res.end(texte)
  } finally {
    fin(m, id, body.keep_alive)
  }
}

/** Un modèle de la bibliothèque de notre moteur, tel que la page Modèles le montre. */
const vueEntree = (m: Moteur, e: Entree) => ({
  name: nameOf(m, e.nom),
  identifiant: e.identifiant,
  titre: e.titre,
  architecture: e.architecture,
  size: e.taille,
  origine: e.origine,
  dossier: enClair(e.dossier),
  pris_en_charge: e.pris_en_charge,
  raison: e.raison,
  vision: !!e.vision,
  // Téléchargé ou repris d'Ollama : se supprime depuis Lumen ; ailleurs (LUMEN_MODELES_DIRS) : à la main
  supprimable: e.origine !== 'dossier',
  calibration: e.calibration,
})

/**
 * DELETE /lumen/api/delete. {"model": "lumen/<nom>"} : l'utilisateur supprime ce modèle de la bibliothèque (téléchargé :
 * son dossier ; repris d'Ollama : nos liens, et il n'est plus repris). {"identifiant": "<nom dans Ollama>"} : Ollama
 * vient de supprimer ce modèle, on retire nos liens vers lui (sinon ses octets resteraient sur le disque).
 */
async function supprimerModele(m: Moteur, res: ServerResponse, corps: RequeteApi & { identifiant?: string }) {
  const { entrees } = await bibliothequeLumen()
  const id = corps.model ? idOf(m, corps.model) : ''
  const visees = id
    ? entrees.filter((e) => e.nom === id)
    : entrees.filter((e) => e.origine === 'ollama' && !!corps.identifiant && e.identifiant === corps.identifiant)
  if (!visees.length) {
    if (!id) return send(res, 200, { supprimes: [] }) // rien de repris d'Ollama sous ce nom : rien à faire
    return send(res, 404, { error: `Modèle « ${corps.model} » introuvable dans ${m.nom}` })
  }
  if (id && telechargementDe(nameOf(m, id))) {
    return send(res, 409, { error: `« ${id} » est en cours de téléchargement : annulez-le d'abord.` })
  }
  // Dans la bibliothèque seulement ; un fichier du même nom rangé ailleurs (LUMEN_MODELES_DIRS) reste où il est
  const aEffacer = visees.filter((e) => e.origine !== 'dossier')
  try {
    if (!aEffacer.length) await supprimer(visees[0]) // refusé, avec le message qui dit où il est rangé
    if (id && (await sertMaintenant(m, id))) await decharger(m, id, SUPPRESSION) // il tourne : on rend sa mémoire avant d'effacer
    const supprimes: string[] = []
    for (const e of aEffacer) supprimes.push(...(await supprimer(e, !!id)))
    invaliderListe()
    return send(res, 200, { supprimes: supprimes.map(enClair) })
  } catch (e) {
    if (e instanceof ErreurBibliotheque) return send(res, e.statut, { error: e.message })
    throw e
  }
}

/** Monte le traducteur de chaque moteur sous son chemin (/strata, /lumen) dans le serveur Vite (dev et preview). */
export function localEngines(): Plugin {
  const mount = (server: { middlewares: Connect.Server }) => {
    surveillerSortie()
    // Calibration automatique quand la puce graphique est libre, reprise des modèles d'Ollama (au démarrage de Lumen,
    // puis toutes les heures) : agent/moteurs.ts et agent/bibliotheque.ts
    surveillerCalibration()
    demarrerReprises(() => invaliderListe())
    for (const m of MOTEURS) server.middlewares.use(m.chemin, (req, res) => void handler(m, req, res))
  }
  return { name: 'lumen-moteurs', configureServer: mount, configurePreviewServer: mount }
}
