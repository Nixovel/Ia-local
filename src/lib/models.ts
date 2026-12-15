// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { API_PREFIX, PC_PREFIX, type ModelInfo } from './ollama'

export type Tone = 'neutral' | 'accent' | 'success' | 'info' | 'violet' | 'danger'

// ---------- Noms des modèles

/** Étiquette qui ne dit que le format des poids (« Q4_K_M », « UD-Q4_K_XL », « bf16 ») : inutile à l'écran. */
const QUANT = /^(?:ud-)?(?:i?q\d|f16|f32|bf16)/i

/**
 * Nom lisible d'un nom d'origine (identifiant de la fiche lumen.json, ou nom d'une ancienne conversation) :
 *  - dépôt Hugging Face (« hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q4_K_XL ») : sans l'hôte, l'auteur,
 *    « GGUF » ni le format des poids, mots séparés par des espaces → « Qwen3.8 27B abliterated » ;
 *  - autre nom (« qwen2.5-coder:7b », « mon-ia:latest », un nom de fichier) : tel quel, sans « :latest » ni format.
 */
function lisible(id: string): string {
  const hf = /^hf\.co\//i.test(id)
  const parts = id.replace(/^hf\.co\//i, '').split('/')
  const auteur = parts.length > 1 ? parts[0].toLowerCase() : ''
  const [brut, tag] = parts[parts.length - 1].split(':')
  let base = brut.replace(/[-_.]i1[-_.]GGUF$/i, '').replace(/[-_.]GGUF$/i, '')
  const etiquette = !tag || tag === 'latest' || QUANT.test(tag) ? '' : tag
  if (!hf) return etiquette ? `${base}:${etiquette}` : base
  base = base.replace(/[-_.](?:ud[-_])?i?q\d(?:_[a-z0-9]+)*$/i, '') // « …_LLM_Q6_K » : le format en fin de nom
  // L'auteur en tête (« huihui-ai/Huihui-Qwen… ») ou au milieu (« …-Uncensored-HauhauCS-Balanced ») ne dit rien du modèle
  const court = auteur.replace(/[-_]?ai$/, '')
  let mots = base.split(/[-_]/).filter(Boolean)
  if (mots.length > 1 && mots[0].toLowerCase() === court && /^[a-z]/i.test(mots[1])) mots = mots.slice(1)
  mots = mots.filter((m, i) => i === 0 || m.toLowerCase() !== auteur)
  const texte = mots.join(' ').replace(/\b(\d+(?:\.\d+)?B) (A\d+(?:\.\d+)?B)\b/gi, '$1-$2')
  return etiquette ? `${texte} ${etiquette}` : texte
}

/** Repli sans fiche connue : « lumen/lumen-qwen3.8-flash-next-…-q2_0 » → « Qwen3.8 flash next … Q2_0 ». */
function depuisNomMoteur(name: string): string {
  const n = name
    .replace(/^(?:lumen|strata)\//, '')
    .replace(/^lumen-/, '')
    .replace(/^hf\.co-/, '')
    .replace(/-latest$/, '')
    .replace(/-gguf(?:-(?:ud-)?(?:i?q\d[a-z0-9_]*|f16|bf16|f32))?$/, '')
  const mots = n.split('-').map((m) => (/^\d+(?:\.\d+)?b$/.test(m) ? m.toUpperCase() : /^(?:i?q\d|bf16|f16)/.test(m) ? m.toUpperCase() : m))
  const texte = mots.join(' ')
  return texte.charAt(0).toUpperCase() + texte.slice(1)
}

/** Titres du catalogue du moteur (src/lib/hardware.ts) et noms d'origine des modèles installés (/lumen/api/tags). */
const titres = new Map<string, string>()
const ORIGINES = 'lumen.origines'
const origines = new Map<string, string>(
  (() => {
    // Gardés d'une visite à l'autre : les noms s'affichent bien dès l'ouverture, avant la première liste des modèles
    try {
      return Object.entries(JSON.parse(localStorage.getItem(ORIGINES) ?? '{}') as Record<string, string>)
    } catch {
      return []
    }
  })(),
)

export function retenirTitres(liste: { name: string; titre: string }[]) {
  for (const m of liste) titres.set(m.name, m.titre)
}

/** Retient le nom d'origine de chaque modèle installé (appelé à chaque liste des modèles). */
export function retenirModeles(models: ModelInfo[]) {
  let change = false
  for (const m of models) {
    if (m.titre) titres.set(m.name, m.titre) // nom donné par le moteur (modèles en ligne)
    if (m.identifiant && origines.get(m.name) !== m.identifiant) {
      origines.set(m.name, m.identifiant)
      change = true
    }
  }
  if (!change) return
  try {
    localStorage.setItem(ORIGINES, JSON.stringify(Object.fromEntries(origines)))
  } catch {
    /* stockage indisponible : les noms se relisent à chaque liste */
  }
}

/**
 * Nom à afficher : le titre du catalogue (« Qwen3.5 4B »), sinon le nom d'origine rendu lisible
 * (« lumen/lumen-hf.co-huihui-ai-huihui-qwen3.8-27b-… » → « Qwen3.8 27B abliterated »), sinon le nom lui-même.
 */
export function prettyName(name: string): string {
  // Modèle du PC distant (« pc/lumen/… ») : « PC · » et le nom du même modèle ici (titre du catalogue d'abord), sinon
  // son nom d'origine donné par le PC (gardé sous « pc/… »)
  if (name.startsWith(PC_PREFIX)) {
    const interne = name.slice(PC_PREFIX.length)
    const origine = origines.get(name)
    return `PC · ${titres.get(interne) ?? (origine ? lisible(origine) : prettyName(interne))}`
  }
  const titre = titres.get(name)
  if (titre) return titre
  // Modèle en ligne pas encore listé : son identifiant chez le fournisseur
  if (name.startsWith(API_PREFIX)) return `En ligne · ${name.slice(API_PREFIX.length).split('/').slice(1).join('/') || name}`
  const origine = origines.get(name)
  if (origine) return lisible(origine)
  return /^(?:lumen|strata)\//.test(name) ? depuisNomMoteur(name) : lisible(name)
}

/** Nom d'origine sans « :latest » ni casse : « mon-ia » et « mon-ia:latest » désignent le même modèle. */
const cleOrigine = (n: string) => n.trim().toLowerCase().replace(/:latest$/, '')

/**
 * Le modèle installé que désigne `name` : lui-même, ou celui dont le nom d'origine (identifiant de sa fiche) est `name`.
 * Une conversation commencée avec un ancien nom (« hf.co/huihui-ai/…:UD-Q4_K_XL », « mon-ia:latest ») retrouve ainsi
 * son modèle, sans que l'historique soit réécrit : la correspondance se fait à la lecture.
 */
export function resolveModel(name: string | undefined, models: ModelInfo[]): ModelInfo | undefined {
  if (!name) return undefined
  const exact = models.find((m) => m.name === name)
  if (exact) return exact
  const cle = cleOrigine(name)
  return models.find((m) => !!m.identifiant && cleOrigine(m.identifiant) === cle)
}

/** Les deux noms désignent-ils le même modèle (directement ou par son nom d'origine) ? */
export function sameModel(a: string | undefined, b: string | undefined, models: ModelInfo[]): boolean {
  if (!a || !b) return false
  if (a === b) return true
  const ra = resolveModel(a, models)
  return !!ra && ra === resolveModel(b, models)
}

export const hasCap = (m: ModelInfo | undefined, cap: string) => !!m?.capabilities?.includes(cap)

/** Sans liste de capacités (moteur qui ne les donne pas), on suppose le cas le plus permissif. */
export const supportsVision = (m: ModelInfo | undefined) => !m?.capabilities || m.capabilities.includes('vision')
export const supportsThinking = (m: ModelInfo | undefined) => hasCap(m, 'thinking')
export const supportsTools = (m: ModelInfo | undefined) => !m?.capabilities || m.capabilities.includes('tools')

/**
 * Modèle géant (experts lus sur le SSD) : architecture qwen4exp (Qwen3.8-Flash-Next et ses dérivés) ou deepseek41
 * (DeepSeek V4.1 Flash, sur un PC à carte graphique). Le réglage de mémoire
 * du moteur (« auto », « rapide » ou « econome ») ne vaut que pour eux.
 */
export const isGiantModel = (m: ModelInfo | undefined) => m?.details?.family === 'qwen4exp' || m?.details?.family === 'deepseek41'

export const isChatModel = (m: ModelInfo) => {
  if (m.capabilities?.length) return m.capabilities.includes('completion')
  return !/embed/i.test(m.name)
}

const TONES: Tone[] = ['violet', 'info', 'accent', 'success', 'danger']
/** Nom affiché sans « PC · » : le même modèle, ici ou sur le PC distant, a la même couleur et la même lettre. */
const nomSansPc = (name: string) => prettyName(name).replace(/^PC · /, '')
export function toneFor(name: string): Tone {
  const key = nomSansPc(name).toLowerCase().replace(/[^a-z]/g, '').slice(0, 6)
  let h = 0
  for (const c of key) h = (h * 31 + c.charCodeAt(0)) >>> 0
  return TONES[h % TONES.length]
}

export const letterFor = (name: string) =>
  (nomSansPc(name).replace(/[^A-Za-z0-9]/g, '')[0] ?? '?').toUpperCase()

export const formatCtx = (n?: number) => (!n ? '—' : n >= 1024 ? `${Math.round(n / 1024)}k` : String(n))

export function capabilityTags(m: ModelInfo): { label: string; tone: Tone }[] {
  const caps = m.capabilities ?? []
  const out: { label: string; tone: Tone }[] = []
  if (caps.includes('vision')) out.push({ label: 'Vision', tone: 'violet' })
  if (caps.includes('thinking')) out.push({ label: 'Réflexion', tone: 'info' })
  if (caps.includes('tools')) out.push({ label: 'Outils', tone: 'neutral' })
  if (caps.includes('insert') || /coder|code/i.test(m.name)) out.push({ label: 'Code', tone: 'accent' })
  if (caps.includes('embedding')) out.push({ label: 'Embeddings', tone: 'neutral' })
  return out
}

export function modelSubtitle(m: ModelInfo): string {
  const d = m.details ?? {}
  return [d.family, d.parameter_size, d.context_length ? `${formatCtx(d.context_length)} ctx` : null]
    .filter(Boolean)
    .join(' · ')
}
