// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Profil matériel et conseils de modèles adaptés à la machine (logique réutilisable par l'installateur).
import { useEffect, useState } from 'react'
import { agentInfo, resetAgentInfo } from './agent'
import { retenirTitres, type Tone } from './models'
import { isStrataModel, type ModelInfo } from './ollama'
import catalogueMoteur from './catalogue-moteur.json'

export type Gpu = { kind: 'apple' | 'nvidia' | 'amd' | 'intel' | 'none'; name: string; vramGB?: number; cores?: number; unified?: boolean }
export type SystemInfo = { platform: string; arch: string; cpu: string; cores: number; ramGB: number; gpu: Gpu; diskFreeGB: number | null }
export type Fit = 'fluide' | 'possible' | 'lourd'

const nf = (v: number) => v.toLocaleString('fr-FR', { maximumFractionDigits: v < 10 ? 1 : 0 })

/**
 * Mémoire disponible pour les poids d'un modèle :
 *  - fast : le modèle tient entièrement sur le GPU / en mémoire unifiée → fluide ;
 *  - max  : il tourne encore, mais en partie sur le processeur ou avec une mémoire très juste → plus lent.
 */
export function budget(hw: SystemInfo): { fast: number; max: number; mode: 'unified' | 'gpu' | 'cpu' } {
  const ram = hw.ramGB
  if (hw.gpu.kind === 'apple') return { fast: ram * 0.65 - 1, max: ram * 0.8 - 1, mode: 'unified' }
  if ((hw.gpu.kind === 'nvidia' || hw.gpu.kind === 'amd') && (hw.gpu.vramGB ?? 0) >= 4)
    return { fast: hw.gpu.vramGB! - 0.8, max: hw.gpu.vramGB! + ram * 0.45, mode: 'gpu' }
  // Processeur seul : ~40 % de la RAM (le système et le navigateur gardent le reste ; contexte réduit sur petites machines)
  return { fast: Math.min(ram * 0.4, 6.5), max: ram * 0.6, mode: 'cpu' }
}

/** Mémoire réellement utilisée ≈ taille du fichier + cache de contexte (~10 % à 8k tokens) + marge. */
const OVERHEAD = 1.1
const MARGIN = 0.3
const needOf = (sizeGB: number) => sizeGB * OVERHEAD + MARGIN

export function fitOf(sizeGB: number, hw: SystemInfo): Fit {
  const b = budget(hw)
  const need = needOf(sizeGB)
  return need <= b.fast ? 'fluide' : need <= b.max ? 'possible' : 'lourd'
}

export const FIT_INFO: Record<Fit, { label: string; tone: Tone }> = {
  fluide: { label: 'Fluide', tone: 'success' },
  possible: { label: 'Possible', tone: 'accent' },
  lourd: { label: 'Trop lourd', tone: 'danger' },
}

export function fitHint(fit: Fit, hw: SystemInfo): string {
  const mode = budget(hw).mode
  if (fit === 'fluide') return mode === 'cpu' ? 'Tourne bien sur le processeur.' : 'Tient entièrement en mémoire vidéo : réponses rapides.'
  if (fit === 'possible')
    return mode === 'gpu'
      ? 'Dépasse la mémoire vidéo : une partie tourne sur le processeur, plus lent.'
      : mode === 'unified'
        ? 'Mémoire juste : fonctionne, mais peut ralentir le reste de la machine.'
        : 'Sur le processeur : fonctionne, mais lentement.'
  return 'Trop gros pour cette machine : risque de blocage ou de lenteur extrême.'
}

/** Plus gros modèle « fluide », en Go de fichier, et équivalent approximatif en paramètres (Q4 ≈ 0,6 Go par milliard). */
export function fluidLimit(hw: SystemInfo): { sizeGB: number; paramsB: number } {
  const sizeGB = Math.max(0, (budget(hw).fast - MARGIN) / OVERHEAD)
  return { sizeGB, paramsB: sizeGB / 0.6 }
}

export function describeMachine(hw: SystemInfo): string {
  const parts = [hw.gpu.kind === 'apple' ? hw.gpu.name : hw.cpu]
  parts.push(hw.gpu.unified ? `${nf(hw.ramGB)} Go de mémoire unifiée` : `${nf(hw.ramGB)} Go de RAM`)
  if (hw.gpu.kind === 'apple' && hw.gpu.cores) parts.push(`GPU ${hw.gpu.cores} cœurs`)
  else if (hw.gpu.kind !== 'none') parts.push(`${hw.gpu.name}${hw.gpu.vramGB ? ` (${nf(hw.gpu.vramGB)} Go)` : ''}`)
  else parts.push('pas de carte graphique dédiée')
  return parts.join(' · ')
}

// ---------- Catalogue : les modèles que le moteur de Lumen sait lire, téléchargés depuis Hugging Face ----------
export type Category = 'general' | 'office' | 'code' | 'reasoning' | 'vision' | 'image' | 'embeddings'
export const CATEGORY_LABEL: Record<Category, string> = {
  general: 'Généraliste',
  office: 'Bureautique',
  code: 'Code',
  reasoning: 'Raisonnement',
  vision: 'Vision',
  image: 'Images',
  embeddings: 'Embeddings',
}
/** Ce que la catégorie apporte, en une ligne (affiché quand le modèle est conseillé pour un usage secondaire). */
export const CATEGORY_HINT: Record<Category, string> = {
  general: 'Discussion, questions, idées',
  office: 'Mails, rédaction, résumés, traduction',
  code: 'Programmes, sites, scripts, débogage',
  reasoning: 'Maths, logique, problèmes pas à pas',
  vision: 'Lit les images, captures et documents scannés',
  image: 'Dessine logos, icônes et illustrations (SVG)',
  embeddings: 'Recherche par le sens dans vos documents (pas de discussion)',
}

/** standard = version officielle (avec garde-fous) ; uncensored = version modifiée (« abliterated », Dolphin) qui refuse beaucoup moins. */
export type Variant = 'standard' | 'uncensored'
export const VARIANT_LABEL: Record<Variant, string> = { standard: 'Standard', uncensored: 'Non censuré' }

const V = { label: 'Vision', tone: 'violet' as Tone }
const R = { label: 'Réflexion', tone: 'info' as Tone }
const C = { label: 'Code', tone: 'accent' as Tone }
const O = { label: 'Outils', tone: 'neutral' as Tone }
const U = { label: 'Non censuré', tone: 'danger' as Tone }
const E = { label: 'Embeddings', tone: 'neutral' as Tone }
const MOE = { label: 'MoE', tone: 'accent' as Tone }

/**
 * Le catalogue de téléchargement (moteur/docs/multiplateforme.md, lot B2) : seulement des modèles d'architectures que
 * le moteur de Lumen lit (llama, qwen2, qwen35, gemma4, inkling2_loop, qwen4exp, nomic-bert ; les autres familles sont
 * dans BIENTOT_MOTEUR). « Télécharger » passe par /lumen/api/pull (agent/telechargement.ts) : rangé dans
 * ~/.lumen/modeles, vérifié par SHA-256, préparé de lui-même, le modèle est prêt sans rien régler.
 *
 * Les données sont dans catalogue-moteur.json : un seul fichier pour l'interface, les installateurs (install.sh,
 * install.ps1) et le diagnostic (scripts/doctor.mjs), ces trois-là par scripts/conseil-modele.mjs. Chaque entrée :
 * dépôt, révision figée, fichier, SHA-256 (champ lfs.oid de l'API de Hugging Face), taille, fichier de vision (mmproj)
 * s'il sert, architecture (gguf.architecture de l'API), étiquettes (clés de ETIQUETTES). Valeurs relevées sur l'API de
 * Hugging Face le 27/11/2026, sans rien télécharger ; les empreintes des modèles déjà repris d'une ancienne
 * installation (Qwen3.8 27B abliterated, Qwen3.8 9B heretic, Gemma 4 HauhauCS, Inkling 2 Mini uncensored, BaronLLM)
 * sont celles de leurs fichiers sur cet ordinateur. Le fichier de vision n'est pris que pour qwen35, la seule
 * architecture dont le moteur lit déjà les images (gemma4 et inkling2_loop : lots V2 et V3) ; c'est celui que
 * choisirait aussi le module de téléchargement (F16, sinon BF16).
 * Modèles géants (« geant » dans le fichier ; qwen4exp : experts lus sur le SSD, Mac à puce Apple) : Flash-Next Q2_0,
 * le modèle qu'install.sh proposait avant ; IQ3_XXS : même dépôt, même révision, chemins et empreintes de l'arbre du
 * dépôt (API de Hugging Face, 26/11/2026), tailles égales à celles du fichier vérifié de ~/modeles-geants
 * (moteur/docs/formats.md, annexe C) ; CYBER-FROST : le seul dépôt public dont ce fichier a exactement la taille de
 * celui de ~/modeles-ia. Sans fichier de vision.
 * Palier de mémoire : `ramMinGB` (il tourne, un peu juste) et `ramRapideGB` (fluide), tirés de sa taille comme fitOf
 * le juge sur un Mac ; pour les modèles géants, ceux du champ « geants » du fichier : 24 Go en mode « econome » du
 * moteur, 32 Go en mode « rapide ».
 */
export type FichierHF = { chemin: string; octets: number; sha256: string }
export type ModeleMoteurHF = {
  /** Nom dans Lumen une fois téléchargé : celui qu'annonce le moteur (« lumen/lumen-<fichier en minuscules> »). */
  name: string
  titre: string
  desc: string
  depot: string
  revision: string
  fichiers: FichierHF[]
  /** Fichier de vision (mmproj), téléchargé avec le modèle. */
  mmproj?: FichierHF
  architecture: string
  /** Taille du téléchargement (poids et vision), en Go. */
  sizeGB: number
  ramMinGB: number
  ramRapideGB: number
  /** Modèle géant (experts lus sur le SSD) : Mac à puce Apple seulement, jamais dans les conseils automatiques. */
  geant?: boolean
  category: Category
  /** Catégories secondaires où le modèle peut aussi être conseillé (ex. un petit modèle à réflexion). */
  alsoFor?: Category[]
  variant?: Variant // standard par défaut
  licence?: string
  tags: { label: string; tone: Tone }[]
}
/** Un modèle du catalogue (ancien nom du type, gardé pour les vues). */
export type CatalogModel = ModeleMoteurHF
export const variantOf = (m: CatalogModel): Variant => m.variant ?? 'standard'

/**
 * Identifiant du modèle téléchargé : le nom de son fichier sans « .gguf » ni « -0000k-of-0000N », comme pour un fichier
 * rangé à la main (ou par install.sh) : le même modèle garde le même nom où qu'il soit.
 */
const identifiantMoteur = (chemin: string) => (chemin.split('/').pop() ?? chemin).replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/, '')
/** Nom annoncé par le moteur : « lumen- » + identifiant (nom_lumen de moteur/lumen_moteur/catalogue.py). */
const nomMoteur = (identifiant: string) => `lumen/lumen-${identifiant.toLowerCase().replace(/[^a-z0-9._-]/g, '-')}`

const PALIERS = [4, 8, 16, 24, 32, 48, 64, 96, 128]
/** Plus petite mémoire (Go) où un modèle de `sizeGB` tient dans la part `part` de la RAM (moins 1 Go), comme budget(). */
const palier = (sizeGB: number, part: number) => PALIERS.find((t) => needOf(sizeGB) <= t * part - 1) ?? PALIERS[PALIERS.length - 1]

type Entree = Omit<ModeleMoteurHF, 'name' | 'sizeGB' | 'ramMinGB' | 'ramRapideGB'>
const tailleDe = (m: Entree) => (m.fichiers.reduce((n, f) => n + f.octets, 0) + (m.mmproj?.octets ?? 0)) / 1e9
const avecNom = (m: Entree) => ({ ...m, name: nomMoteur(identifiantMoteur(m.fichiers[0].chemin)), sizeGB: Math.round(tailleDe(m) * 10) / 10 })
/** Modèle dense (ou MoE qui tient en mémoire) : palier tiré de sa taille, sur Mac comme sur PC. */
const dense = (m: Entree): ModeleMoteurHF => ({ ...avecNom(m), ramMinGB: palier(tailleDe(m), 0.8), ramRapideGB: palier(tailleDe(m), 0.65) })
/** Modèle géant (qwen4exp) : paliers du mode « econome » et du mode « rapide » du moteur, sur Mac à puce Apple. */
const geant = (m: Entree): ModeleMoteurHF => ({ ...avecNom(m), ramMinGB: catalogueMoteur.geants.memoireMinGo, ramRapideGB: catalogueMoteur.geants.memoireRapideGo, geant: true })

/** Étiquettes du fichier (clés) → pastilles de l'interface ; « Non censuré » est ajoutée d'office aux versions non censurées. */
const ETIQUETTES: Record<string, { label: string; tone: Tone }> = { vision: V, reflexion: R, code: C, outils: O, embeddings: E, moe: MOE }
/** Une entrée telle qu'elle est écrite dans catalogue-moteur.json. */
type EntreeJson = Omit<Entree, 'category' | 'alsoFor' | 'variant' | 'tags'> & { category: string; alsoFor?: string[]; variant?: string; tags: string[] }

const ENTREES: ModeleMoteurHF[] = (catalogueMoteur.modeles as EntreeJson[]).map(({ geant: estGeant, ...e }) => {
  const m = { ...e, tags: e.tags.map((t) => ETIQUETTES[t] ?? { label: t, tone: 'neutral' as Tone }) } as Entree
  return estGeant ? geant(m) : dense(m)
})

export const CATALOGUE_MOTEUR: ModeleMoteurHF[] = ENTREES.map((m) => (variantOf(m) === 'uncensored' ? { ...m, tags: [U, ...m.tags] } : m))
/** Le catalogue que parcourent les conseils et la page Découvrir : le même. */
export const CATALOG: CatalogModel[] = CATALOGUE_MOTEUR
// Les titres du catalogue servent aussi de noms à l'écran une fois les modèles installés (prettyName)
retenirTitres(CATALOGUE_MOTEUR)

export const tailleMoteurGB = (m: ModeleMoteurHF) => m.sizeGB

/**
 * Le modèle installé qui correspond à cette entrée du catalogue : même nom, ou même fichier (même SHA-256 : un modèle
 * repris d'une ancienne installation porte un autre nom, mais c'est le même fichier).
 */
export const catalogueInstalle = <T extends { name: string; digest?: string }>(m: ModeleMoteurHF, models: T[]): T | undefined =>
  models.find((x) => x.name === m.name || x.digest === m.fichiers[0].sha256)

/**
 * Ce que /lumen/api/pull reçoit en plus du nom : la source figée (révision comprise), les empreintes attendues (modèle
 * et fichier de vision), s'il faut prendre ce fichier de vision, et l'identifiant (sinon le moteur nommerait le modèle
 * d'après l'adresse de la source).
 */
export const demandeMoteur = (m: ModeleMoteurHF) => ({
  source: `https://huggingface.co/${m.depot}/resolve/${m.revision}/${m.fichiers[0].chemin}`,
  sha256: Object.fromEntries([...m.fichiers, ...(m.mmproj ? [m.mmproj] : [])].map((f) => [f.chemin.split('/').pop() ?? f.chemin, f.sha256])),
  vision: !!m.mmproj,
  identifiant: identifiantMoteur(m.fichiers[0].chemin),
})

/** Les modèles géants (qwen4exp) tournent sur Mac à puce Apple (MLX) ; les autres partout (ggml sur PC). */
export const moteurSurCetteMachine = (hw: SystemInfo, m?: ModeleMoteurHF) => !m?.geant || hw.gpu.kind === 'apple'

/** Fluide : mode « rapide » ; possible : mode « econome » ; trop lourd : en dessous du palier (ou pas sur cette machine). */
export function fitMoteur(m: ModeleMoteurHF, hw: SystemInfo): Fit {
  if (!moteurSurCetteMachine(hw, m)) return 'lourd'
  if (!m.geant) return fitOf(m.sizeGB, hw)
  return hw.ramGB >= m.ramRapideGB ? 'fluide' : hw.ramGB >= m.ramMinGB ? 'possible' : 'lourd'
}

export function fitMoteurHint(fit: Fit, m: ModeleMoteurHF, hw: SystemInfo): string {
  if (!moteurSurCetteMachine(hw, m)) return 'Les modèles géants tournent pour l’instant sur Mac à puce Apple seulement.'
  if (!m.geant) return fitHint(fit, hw)
  if (fit === 'fluide') return 'Mode « rapide » du moteur : les experts les plus utilisés restent en mémoire, le reste est lu sur le SSD.'
  if (fit === 'possible') return `Mode « econome » du moteur (≈ 12 Go) : un peu plus lent. ${m.ramRapideGB} Go conseillés pour le mode « rapide ».`
  return `Il faut au moins ${m.ramMinGB} Go de mémoire pour ce modèle, même en mode « econome ».`
}

/**
 * Familles que le moteur ne lit pas encore, dans l'ordre où elles arrivent (moteur/docs/multiplateforme.md, § 8 et
 * § 11) : elles ne sont pas proposées au téléchargement d'ici là.
 */
export const BIENTOT_MOTEUR: { familles: string; architectures: string; lot: string }[] = [
  { familles: 'Qwen3, Qwen3-MoE et Qwen3-Coder', architectures: 'qwen3, qwen3moe', lot: 'A4' },
  { familles: 'Gemma 3', architectures: 'gemma3', lot: 'A4' },
  { familles: 'Images pour Gemma 4 et Inkling 2', architectures: 'gemma4, inkling2_loop (vision)', lot: 'V2, V3' },
  { familles: 'Phi-3 et Phi-4', architectures: 'phi3', lot: 'A7' },
  { familles: 'gpt-oss', architectures: 'gpt-oss', lot: 'A7' },
  { familles: 'Mistral Small 3.x, Magistral', architectures: 'mistral3', lot: 'A7' },
  { familles: 'DeepSeek V2, V3 et R1 complets', architectures: 'deepseek2', lot: 'A7' },
]

const FIT_RANK: Record<Fit, number> = { fluide: 0, possible: 1, lourd: 2 }

export type Reco = { category: Category; model: CatalogModel; fit: Fit; primary: boolean }

/**
 * Pour chaque usage, le plus capable des modèles qui restent fluides (sinon « possibles », sinon le plus léger),
 * sans proposer deux fois le même modèle : même une machine de 4 Go reçoit ainsi plusieurs modèles différents.
 * `variant` : la version demandée passe avant les autres tant qu'elle tourne sur la machine ; sinon (aucune version
 * non censurée qui tienne, par exemple), la version standard prend le relais.
 * Les usages sont remplis par priorité puis affichés dans l'ordre habituel.
 */
export function recommend(hw: SystemInfo, variant: Variant = 'standard'): Reco[] {
  const used = new Set<string>()
  const picks = new Map<Category, Reco>()
  for (const category of ['general', 'code', 'office', 'reasoning', 'vision', 'image'] as Category[]) {
    // Jamais un modèle géant (téléchargement de 60 à 80 Go) : il se choisit à la main dans « Découvrir »
    const options = CATALOG.filter((m) => !m.geant && !used.has(m.name) && (m.category === category || m.alsoFor?.includes(category)))
      .map((m) => ({ model: m, fit: fitMoteur(m, hw), primary: m.category === category, other: variantOf(m) !== variant }))
      .sort(
        (a, b) =>
          Number(a.fit === 'lourd') - Number(b.fit === 'lourd') ||
          Number(a.other) - Number(b.other) ||
          FIT_RANK[a.fit] - FIT_RANK[b.fit] ||
          // fluide : le plus gros (le plus capable) ; sinon le plus léger (le plus susceptible de tourner)
          (a.fit === 'fluide' ? Number(b.primary) - Number(a.primary) || b.model.sizeGB - a.model.sizeGB : a.model.sizeGB - b.model.sizeGB),
      )
    const best = options[0]
    if (!best) continue
    used.add(best.model.name)
    picks.set(category, { category, model: best.model, fit: best.fit, primary: best.primary })
  }
  return (Object.keys(CATEGORY_LABEL) as Category[]).filter((c) => picks.has(c)).map((c) => picks.get(c)!)
}

/** Petites machines : contexte par défaut réduit pour limiter la mémoire utilisée par chaque modèle. */
export const isLowMemory = (hw: SystemInfo) => hw.ramGB <= 6.5

// ---------- Récupération (une fois par session) ----------
let cache: Promise<SystemInfo> | null = null

export function fetchHardware(): Promise<SystemInfo> {
  cache ??= agentInfo()
    .then((i) => fetch('/agent/system', { headers: { 'x-lumen-token': i.token }, cache: 'no-store' }))
    .then((r) => {
      if (!r.ok) throw new Error(`Profil matériel indisponible (${r.status})`)
      return r.json() as Promise<SystemInfo>
    })
    .catch((e) => {
      cache = null
      throw e
    })
  return cache
}

export function useHardware(): SystemInfo | null {
  const [hw, setHw] = useState<SystemInfo | null>(null)
  useEffect(() => {
    let alive = true
    fetchHardware().then(
      (h) => alive && setHw(h),
      () => {},
    )
    return () => {
      alive = false
    }
  }, [])
  return hw
}

export const GiB = (bytes: number) => bytes / 2 ** 30

/**
 * Mémoire nécessaire pour faire tourner un modèle, en Go : c'est elle que juge fitOf.
 * Les modèles géants (qwen4exp : Qwen3.8-Flash-Next et ses dérivés ; deepseek41) ne gardent en mémoire que la partie
 * dense et les experts les plus utilisés, et lisent le reste sur le SSD : pour eux, ce n'est pas la taille du fichier
 * (63 Go pour Flash-Next) qui compte, mais ce socle. Moteur de Lumen : partie dense ≈ 5 Go + cache d'experts de 12 Go,
 * soit ≈ 17 Go en mode « rapide » ; ≈ 13 Go en mode « econome » et en mode « auto » (le mode vient de /lumen/api/tags ;
 * auto ne grandit vers le mode rapide que dans de la mémoire libre, et la rend dès qu'elle manque : ses 13 Go sont tout ce
 * qu'il garde, la plus petite empreinte garantie). Strata : 11 à 14 Go mesurés sur un Mac M5 de 32 Go, le 2026-11-26.
 * Tous les autres modèles : la taille de leur fichier.
 */
export const STRATA_MEMORY_GB = 12
export const LUMEN_ENGINE_MEMORY_GB = 17
export const LUMEN_ENGINE_ECO_MEMORY_GB = 13
export const memoryGB = (m: Pick<ModelInfo, 'name' | 'size' | 'memoire' | 'details'>) =>
  isStrataModel(m.name)
    ? STRATA_MEMORY_GB
    : m.details?.family === 'qwen4exp' || m.details?.family === 'deepseek41'
      ? m.memoire === 'econome' || m.memoire === 'auto'
        ? LUMEN_ENGINE_ECO_MEMORY_GB
        : LUMEN_ENGINE_MEMORY_GB
      : GiB(m.size)

// ---------- Utilisation en direct (mémoire, processeur, GPU) ----------
export type Usage = {
  ramTotalGB: number
  ramUsedGB: number
  cpuPct: number
  gpuPct: number | null // Mac (Apple Silicon) et NVIDIA
  gpuMemUsedGB: number | null
  gpuMemTotalGB: number | null // carte NVIDIA seulement (mémoire unifiée sur Mac)
}

export async function fetchUsage(): Promise<Usage> {
  const i = await agentInfo()
  const r = await fetch('/agent/usage', { headers: { 'x-lumen-token': i.token }, cache: 'no-store' })
  if (r.status === 401) resetAgentInfo() // serveur redémarré : nouveau jeton à la prochaine mesure
  if (!r.ok) throw new Error(`Mesure indisponible (${r.status})`)
  return (await r.json()) as Usage
}

/** Mesure en direct toutes les `ms` millisecondes, seulement quand la page est visible ; null : aucune mesure. */
export function useLiveUsage(ms: number | null = 2000): Usage | null {
  const [u, setU] = useState<Usage | null>(null)
  useEffect(() => {
    if (ms === null) return
    let alive = true
    const tick = () => {
      if (!document.hidden) fetchUsage().then((x) => alive && setU(x), () => {})
    }
    tick()
    const id = setInterval(tick, ms)
    return () => {
      alive = false
      clearInterval(id)
    }
  }, [ms])
  return u
}
