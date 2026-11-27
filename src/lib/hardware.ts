// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Profil matériel et conseils de modèles adaptés à la machine (logique réutilisable par l'installateur).
import { useEffect, useState } from 'react'
import { agentInfo, resetAgentInfo } from './agent'
import { retenirTitres, type Tone } from './models'
import { isStrataModel, type ModelInfo } from './ollama'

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
 * Chaque entrée : dépôt, révision figée, fichier, SHA-256 (champ lfs.oid de l'API de Hugging Face), taille, fichier de
 * vision (mmproj) s'il sert, architecture (gguf.architecture de l'API). Valeurs relevées sur l'API de Hugging Face le
 * 27/11/2026, sans rien télécharger ; les empreintes des modèles déjà repris d'une ancienne installation (Qwen3.8 27B
 * abliterated, Qwen3.8 9B heretic, Gemma 4 HauhauCS, Inkling 2 Mini uncensored, BaronLLM) sont celles de leurs fichiers
 * sur cet ordinateur. Le fichier de vision n'est pris que pour qwen35, la seule architecture dont le moteur lit déjà les
 * images (gemma4 et inkling2_loop : lots V2 et V3) ; c'est celui que choisirait aussi le module de téléchargement (F16,
 * sinon BF16).
 * Palier de mémoire : `ramMinGB` (il tourne, un peu juste) et `ramRapideGB` (fluide), tirés de sa taille comme fitOf
 * le juge sur un Mac ; pour les modèles géants (qwen4exp), ceux d'install.sh : 24 Go en mode « econome » du moteur, 32 Go
 * en mode « rapide ».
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
const geant = (m: Entree): ModeleMoteurHF => ({ ...avecNom(m), ramMinGB: 24, ramRapideGB: 32, geant: true })

const SC117 = 'SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF'
const SC117_REVISION = '90a3350cd800ec1fe0d1660a38414ad9e985782f'
/** Morceau 2 commun aux versions de Flash-Next de ce dépôt (même empreinte sous Q2_0/ et IQ3_XXS/). */
const FLASH_NEXT_2 = { octets: 28800138432, sha256: '316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113' }

const ENTREES: ModeleMoteurHF[] = [
  dense({
    titre: 'Qwen3.5 0.8B',
    desc: 'Minuscule, avec réflexion et vision : tourne partout',
    depot: 'unsloth/Qwen3.5-0.8B-GGUF',
    revision: '6ab461498e2023f6e3c1baea90a8f0fe38ab64d0',
    fichiers: [{ chemin: 'Qwen3.5-0.8B-Q4_K_M.gguf', octets: 532517120, sha256: 'bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517' }],
    mmproj: { chemin: 'mmproj-F16.gguf', octets: 204987232, sha256: '56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453' },
    architecture: 'qwen35',
    category: 'general',
    alsoFor: ['reasoning', 'vision'],
    tags: [R, V, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.5 2B',
    desc: 'Léger, avec réflexion et vision',
    depot: 'unsloth/Qwen3.5-2B-GGUF',
    revision: 'f6d5376be1edb4d416d56da11e5397a961aca8ae',
    fichiers: [{ chemin: 'Qwen3.5-2B-Q4_K_M.gguf', octets: 1280835840, sha256: 'aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223' }],
    mmproj: { chemin: 'mmproj-F16.gguf', octets: 668227264, sha256: '7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7' },
    architecture: 'qwen35',
    category: 'general',
    alsoFor: ['reasoning', 'vision', 'image'],
    tags: [R, V, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.5 4B',
    desc: 'Lit images, captures et documents ; réfléchit avant de répondre',
    depot: 'unsloth/Qwen3.5-4B-GGUF',
    revision: 'e87f176479d0855a907a41277aca2f8ee7a09523',
    fichiers: [{ chemin: 'Qwen3.5-4B-Q4_K_M.gguf', octets: 2740937888, sha256: '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4' }],
    mmproj: { chemin: 'mmproj-F16.gguf', octets: 672423616, sha256: 'cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864' },
    architecture: 'qwen35',
    category: 'vision',
    alsoFor: ['general', 'reasoning', 'image'],
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.5 9B',
    desc: 'Généraliste équilibré : vision, réflexion, outils',
    depot: 'unsloth/Qwen3.5-9B-GGUF',
    revision: '3885219b6810b007914f3a7950a8d1b469d598a5',
    fichiers: [{ chemin: 'Qwen3.5-9B-Q4_K_M.gguf', octets: 5680522464, sha256: '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8' }],
    mmproj: { chemin: 'mmproj-F16.gguf', octets: 918166080, sha256: 'f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f' },
    architecture: 'qwen35',
    category: 'vision',
    alsoFor: ['general', 'reasoning', 'image', 'code'],
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.8 9B Distill',
    desc: 'Qwen3.8 distillé en 9B (communautaire, sur Qwen3.5 9B) : raisonnement',
    depot: 'empero-ai/Qwen3.8-9B-Distill-GGUF',
    revision: '760121cd70bb4c36b2b5ec58eb765e0df5987efe',
    fichiers: [{ chemin: 'Qwen3.8-9B-Q4_K_M.gguf', octets: 5780090176, sha256: 'df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a' }],
    architecture: 'qwen35',
    category: 'reasoning',
    alsoFor: ['general'],
    tags: [R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.8 27B compact',
    desc: 'Qwen3.8 27B en version un peu plus légère (UD-Q4_K_S) : tient sur 24 Go',
    depot: 'unsloth/Qwen3.8-27B-GGUF',
    revision: '4af51b3542f775b0a8e4b310bfb3f17e01c306c9',
    fichiers: [{ chemin: 'Qwen3.8-27B-UD-Q4_K_S.gguf', octets: 15358213024, sha256: '75bc9c8adba2842e72f0ab5201aaa07133c5010b566305c09187fcbdcd364017' }],
    mmproj: { chemin: 'mmproj-F16.gguf', octets: 927607488, sha256: 'cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e' },
    architecture: 'qwen35',
    category: 'general',
    alsoFor: ['reasoning', 'vision', 'code', 'image'],
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.8 27B',
    desc: 'Le plus capable des modèles denses : code, raisonnement, vision, outils',
    depot: 'unsloth/Qwen3.8-27B-GGUF',
    revision: '4af51b3542f775b0a8e4b310bfb3f17e01c306c9',
    fichiers: [{ chemin: 'Qwen3.8-27B-UD-Q4_K_M.gguf', octets: 16564259744, sha256: '1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529' }],
    mmproj: { chemin: 'mmproj-F16.gguf', octets: 927607488, sha256: 'cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e' },
    architecture: 'qwen35',
    category: 'general',
    alsoFor: ['reasoning', 'vision', 'code', 'image'],
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Llama 3.2 1B',
    desc: 'Très léger (Meta) : réponses simples, résumés courts',
    depot: 'bartowski/Llama-3.2-1B-Instruct-GGUF',
    revision: '067b946cf014b7c697f3654f621d577a3e3afd1c',
    fichiers: [{ chemin: 'Llama-3.2-1B-Instruct-Q4_K_M.gguf', octets: 807694464, sha256: '6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83' }],
    architecture: 'llama',
    category: 'general',
    alsoFor: ['office'],
    tags: [O],
    licence: 'llama3.2',
  }),
  dense({
    titre: 'Llama 3.2 3B',
    desc: 'Rédaction, résumés et reformulation, léger (Meta)',
    depot: 'bartowski/Llama-3.2-3B-Instruct-GGUF',
    revision: '5ab33fa94d1d04e903623ae72c95d1696f09f9e8',
    fichiers: [{ chemin: 'Llama-3.2-3B-Instruct-Q4_K_M.gguf', octets: 2019377696, sha256: '6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff' }],
    architecture: 'llama',
    category: 'office',
    alsoFor: ['general'],
    tags: [O],
    licence: 'llama3.2',
  }),
  dense({
    titre: 'Llama 3.1 8B',
    desc: 'Mails, rédaction et outils (Meta), contexte 128k',
    depot: 'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF',
    revision: 'bf5b95e96dac0462e2a09145ec66cae9a3f12067',
    fichiers: [{ chemin: 'Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf', octets: 4920739232, sha256: '7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c' }],
    architecture: 'llama',
    category: 'office',
    alsoFor: ['general'],
    tags: [O],
    licence: 'llama3.1',
  }),
  dense({
    titre: 'Qwen2.5 Coder 1.5B',
    desc: 'Code, très léger',
    depot: 'Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF',
    revision: 'f86cb2c1fa58255f8052cc32aeede1b7482d4361',
    fichiers: [{ chemin: 'qwen2.5-coder-1.5b-instruct-q4_k_m.gguf', octets: 1117320768, sha256: 'cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    tags: [C],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen2.5 Coder 3B',
    desc: 'Code, léger (licence qwen-research : usage non commercial)',
    depot: 'Qwen/Qwen2.5-Coder-3B-Instruct-GGUF',
    revision: 'f74adce6aa16316c625447af059dbebe4983757c',
    fichiers: [{ chemin: 'qwen2.5-coder-3b-instruct-q4_k_m.gguf', octets: 2104932800, sha256: '724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    tags: [C],
    licence: 'qwen-research',
  }),
  dense({
    titre: 'Qwen2.5 Coder 7B',
    desc: 'Code, rapide et polyvalent',
    depot: 'Qwen/Qwen2.5-Coder-7B-Instruct-GGUF',
    revision: '13fb94bfda8c8cf22497dc57b78f391a9acb426a',
    fichiers: [{ chemin: 'qwen2.5-coder-7b-instruct-q4_k_m.gguf', octets: 4683073536, sha256: '509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    tags: [C, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen2.5 Coder 14B',
    desc: 'Code, plus précis',
    depot: 'Qwen/Qwen2.5-Coder-14B-Instruct-GGUF',
    revision: 'd0a692ef765eefbf2fabb130b3cb2e8917e3d225',
    fichiers: [{ chemin: 'qwen2.5-coder-14b-instruct-q4_k_m.gguf', octets: 8988110272, sha256: 'c1e659736d89ac1065fb495330fb824d94001974a4bfa78e7270e43476a8d940' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    tags: [C, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen2.5 Coder 32B',
    desc: 'Code, le plus fort de la famille',
    depot: 'Qwen/Qwen2.5-Coder-32B-Instruct-GGUF',
    revision: '9d3053fce650fe1cdbdb75998c2a87add9d178ef',
    fichiers: [{ chemin: 'qwen2.5-coder-32b-instruct-q4_k_m.gguf', octets: 19851335872, sha256: '4d64b316b5e6319d9613e0d97935d9ebd631fc7e334da400d00085eca749d085' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    tags: [C, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'DeepSeek R1 Distill Qwen 7B',
    desc: 'Raisonne pas à pas, léger',
    depot: 'bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF',
    revision: '361004151d4f4f6b446dc5e6d46fbf4422a80d5f',
    fichiers: [{ chemin: 'DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf', octets: 4683073504, sha256: '731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b' }],
    architecture: 'qwen2',
    category: 'reasoning',
    tags: [R],
    licence: 'mit',
  }),
  dense({
    titre: 'DeepSeek R1 Distill Qwen 14B',
    desc: 'Raisonne pas à pas',
    depot: 'bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF',
    revision: '9f5d77d401799416e0702290a691038b44012e0c',
    fichiers: [{ chemin: 'DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf', octets: 8988110240, sha256: '0b319bd0572f2730bfe11cc751defe82045fad5085b4e60591ac2cd2d9633181' }],
    architecture: 'qwen2',
    category: 'reasoning',
    tags: [R],
    licence: 'mit',
  }),
  dense({
    titre: 'DeepSeek R1 Distill Qwen 32B',
    desc: 'Raisonnement poussé',
    depot: 'bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF',
    revision: '1dc8cf9ffa5dd333057ea1b09ccf4772d8726dec',
    fichiers: [{ chemin: 'DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf', octets: 19851335840, sha256: 'bed9b0f551f5b95bf9da5888a48f0f87c37ad6b72519c4cbd775f54ac0b9fc62' }],
    architecture: 'qwen2',
    category: 'reasoning',
    tags: [R],
    licence: 'mit',
  }),
  dense({
    titre: 'Gemma 4 E2B',
    desc: 'Google, léger et multilingue, très bon en français',
    depot: 'unsloth/gemma-4-E2B-it-GGUF',
    revision: '0314792d7f1f7e229411f620751375812bb9faf2',
    fichiers: [{ chemin: 'gemma-4-E2B-it-Q4_K_M.gguf', octets: 3106738272, sha256: '740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8' }],
    architecture: 'gemma4',
    category: 'office',
    alsoFor: ['general'],
    tags: [],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Gemma 4 E4B',
    desc: 'Google : rédaction, résumés, traduction',
    depot: 'unsloth/gemma-4-E4B-it-GGUF',
    revision: 'bfc15c382204943c3a8fff0c750b94ae2364d7a3',
    fichiers: [{ chemin: 'gemma-4-E4B-it-Q4_K_M.gguf', octets: 4977171584, sha256: '85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87' }],
    architecture: 'gemma4',
    category: 'office',
    alsoFor: ['general'],
    tags: [],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Gemma 4 12B',
    desc: 'Google : très bon rédacteur, multilingue',
    depot: 'unsloth/gemma-4-12b-it-GGUF',
    revision: 'fc034cfff751157913579611efad8462ac1be606',
    fichiers: [{ chemin: 'gemma-4-12b-it-Q4_K_M.gguf', octets: 7121861440, sha256: '0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42' }],
    architecture: 'gemma4',
    category: 'office',
    alsoFor: ['general'],
    tags: [],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Gemma 4 26B A4B',
    desc: 'Google, MoE (4 milliards actifs par mot) : rapide et capable ; version QAT officielle',
    depot: 'google/gemma-4-26B-A4B-it-qat-q4_0-gguf',
    revision: 'd1c082be9cf3c8a514acf63b8761f4b41935842e',
    fichiers: [{ chemin: 'gemma-4-26B_q4_0-it.gguf', octets: 14439363584, sha256: '3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d' }],
    architecture: 'gemma4',
    category: 'general',
    alsoFor: ['office'],
    tags: [MOE],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Gemma 4 31B',
    desc: 'Le plus grand Gemma 4 : rédaction et connaissances',
    depot: 'unsloth/gemma-4-31B-it-GGUF',
    revision: 'c1ac76e99d5513b141e8adde7288b85c3f9c32ec',
    fichiers: [{ chemin: 'gemma-4-31B-it-Q4_K_M.gguf', octets: 18323733440, sha256: '38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84' }],
    architecture: 'gemma4',
    category: 'general',
    alsoFor: ['office'],
    tags: [],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Inkling 2 Mini',
    desc: "MoE à couches bouclées, contexte d'un million de jetons, réflexion",
    depot: 'unsloth/Inkling-2-Mini-GGUF',
    revision: '8078d149286eec7193795413b9e0643da6d11fa1',
    fichiers: [{ chemin: 'Inkling-2-Mini-UD-Q4_K_M.gguf', octets: 16610544608, sha256: '78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae' }],
    architecture: 'inkling2_loop',
    category: 'general',
    alsoFor: ['reasoning'],
    tags: [MOE, R],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Nomic Embed Text v1.5',
    desc: 'Embeddings : recherche par le sens dans vos documents (pas de discussion)',
    depot: 'nomic-ai/nomic-embed-text-v1.5-GGUF',
    revision: '0188c9bf409793f810680a5a431e7b899c46104c',
    fichiers: [{ chemin: 'nomic-embed-text-v1.5.f16.gguf', octets: 274290560, sha256: 'f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb' }],
    architecture: 'nomic-bert',
    category: 'embeddings',
    tags: [E],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.5 2B abliterated',
    desc: 'Qwen3.5 sans refus, léger, avec vision',
    depot: 'mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF',
    revision: '7f5aee7d2dc4df18bd67eab85ea81e0bc2e98a2c',
    fichiers: [{ chemin: 'Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf', octets: 1270809024, sha256: 'aa25eea787afe56a097268f7ed3460cb623e1901d2e89cd2b654cabb42f80636' }],
    mmproj: { chemin: 'Huihui-Qwen3.5-2B-abliterated.mmproj-f16.gguf', octets: 668227200, sha256: 'ca72dabcfb10c4954d533dd73e1365f790df0b9fe4941d9030b6a0d2c46abb7c' },
    architecture: 'qwen35',
    category: 'general',
    alsoFor: ['reasoning', 'vision', 'image'],
    variant: 'uncensored',
    tags: [R, V, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.5 4B abliterated',
    desc: 'Qwen3.5 sans refus : vision et réflexion',
    depot: 'mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF',
    revision: '9d3aebb998fcf084086a3d1c60c31035fcfbf8e1',
    fichiers: [{ chemin: 'Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf', octets: 2707514688, sha256: '423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c' }],
    mmproj: { chemin: 'Huihui-Qwen3.5-4B-abliterated.mmproj-f16.gguf', octets: 672423552, sha256: 'f14643c11f1e8244c59bca670e2a4c843be4234aa6bb88d0647dae7297798686' },
    architecture: 'qwen35',
    category: 'vision',
    alsoFor: ['general', 'reasoning', 'image'],
    variant: 'uncensored',
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.5 9B abliterated',
    desc: 'Qwen3.5 sans refus, équilibré : vision, réflexion, outils',
    depot: 'mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF',
    revision: '419ca34f424adbd9276c09e0271cb6b718e8da1d',
    fichiers: [{ chemin: 'Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf', octets: 5627045248, sha256: 'ea1858ef4dc4b648b8dbb44612962a0333e945060dd0545ac0f28d7c4416e4b3' }],
    mmproj: { chemin: 'Huihui-Qwen3.5-9B-abliterated.mmproj-f16.gguf', octets: 918166016, sha256: '56f07ff42fc9ab24fc06a93dce5a48fb2dbe08bff1a1c6e519d50af450820148' },
    architecture: 'qwen35',
    category: 'vision',
    alsoFor: ['general', 'reasoning', 'image', 'code'],
    variant: 'uncensored',
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.5 27B abliterated compact',
    desc: 'Qwen3.5 27B sans refus, version légère (Q4_K_S) : tient sur 24 Go',
    depot: 'mradermacher/Huihui-Qwen3.5-27B-abliterated-GGUF',
    revision: '0cf9d491184819b8fc150c09ab20fcfb1410561d',
    fichiers: [{ chemin: 'Huihui-Qwen3.5-27B-abliterated.Q4_K_S.gguf', octets: 15568619584, sha256: '222f537eb6b62cdb192e422650d35d0b91b55afc1600cd1b7a735ca3371f635c' }],
    mmproj: { chemin: 'Huihui-Qwen3.5-27B-abliterated.mmproj-f16.gguf', octets: 927607424, sha256: '776ac4fbe5ec11f96b695c42ec4bf14577279e73b31ca7776a1b9ecf5140437c' },
    architecture: 'qwen35',
    category: 'general',
    alsoFor: ['reasoning', 'vision', 'code', 'image'],
    variant: 'uncensored',
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.8 27B abliterated',
    desc: 'Qwen3.8 27B sans refus (huihui-ai) : code, raisonnement, vision, outils',
    depot: 'huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
    revision: 'c4b90228246aef7ecc6cb2be9d80575a911a0f3a',
    fichiers: [{ chemin: 'Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf', octets: 17378626464, sha256: 'ebbc66b45cf36bf47dc052d560337ff047a8b4eef851c8919d83d623703b6aa4' }],
    mmproj: { chemin: 'mmproj-model-bf16.gguf', octets: 931145888, sha256: 'c9a09064683620bea3d3bfed5d4462e1a97a7d2fff7e5045d6862a0a85eeb5b5' },
    architecture: 'qwen35',
    category: 'general',
    alsoFor: ['reasoning', 'vision', 'code', 'image'],
    variant: 'uncensored',
    tags: [V, R, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen3.8 9B Distill heretic',
    desc: 'Qwen3.8 9B sans refus : raisonnement et vision',
    depot: 'mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF',
    revision: 'a5938404d09d736ce4cfcd8548f02f61209e30c4',
    fichiers: [{ chemin: 'Qwen3.8-9B-Distill-uncensored-heretic.Q6_K.gguf', octets: 7558902112, sha256: '49d470957cebe56aee450cda02f5d0c46b9c48a8212481a9338ec668a1938bbc' }],
    mmproj: { chemin: 'Qwen3.8-9B-Distill-uncensored-heretic.mmproj-f16.gguf', octets: 918166080, sha256: 'e7533699652986a036394cf905d7babc0dd89bac8c6a99b24b1742e3d7c65a08' },
    architecture: 'qwen35',
    category: 'reasoning',
    alsoFor: ['general', 'vision'],
    variant: 'uncensored',
    tags: [R, V, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen2.5 Coder 1.5B abliterated',
    desc: 'Code sans refus, très léger',
    depot: 'bartowski/Qwen2.5-Coder-1.5B-Instruct-abliterated-GGUF',
    revision: '823ab8183896816dec7d29899310b556e655ad73',
    fichiers: [{ chemin: 'Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf', octets: 1117321696, sha256: '389b8172028c874b79a11358d258222dbce272b56ab3512ccc743893a25e06b4' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    variant: 'uncensored',
    tags: [C],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen2.5 Coder 3B abliterated',
    desc: 'Code sans refus, léger (licence qwen-research : usage non commercial)',
    depot: 'bartowski/Qwen2.5-Coder-3B-Instruct-abliterated-GGUF',
    revision: 'd3030e6c3380c87316eeb6b35cdf5c94a68f1986',
    fichiers: [{ chemin: 'Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf', octets: 1929903488, sha256: 'd5c108dfbdac44c738e45a84d5624716cfb8522d1410f46a7108167ee4bd0cac' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    variant: 'uncensored',
    tags: [C],
    licence: 'qwen-research',
  }),
  dense({
    titre: 'Qwen2.5 Coder 7B abliterated',
    desc: 'Code sans refus, rapide',
    depot: 'bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF',
    revision: 'a416f57ecabe9841551055493e6945895e54e135',
    fichiers: [{ chemin: 'Qwen2.5-Coder-7B-Instruct-abliterated-Q4_K_M.gguf', octets: 4683074400, sha256: 'fdf02c16fb654ff60b2c30f1e91573ebc603a7084df3449df89120dca2b18170' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    variant: 'uncensored',
    tags: [C, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Qwen2.5 Coder 14B abliterated',
    desc: 'Code sans refus, précis',
    depot: 'bartowski/Qwen2.5-Coder-14B-Instruct-abliterated-GGUF',
    revision: '91e7d17796389c79de80776bbd947afa81c1e34d',
    fichiers: [{ chemin: 'Qwen2.5-Coder-14B-Instruct-abliterated-Q4_K_M.gguf', octets: 8988111200, sha256: 'e89a7ae4e2b456bf33c75cff35664751df20ff273e551d7cf7640aa9e84d3b79' }],
    architecture: 'qwen2',
    category: 'code',
    alsoFor: ['image'],
    variant: 'uncensored',
    tags: [C, O],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'Llama 3.2 3B abliterated',
    desc: 'Llama 3.2 sans refus : rédaction, résumés',
    depot: 'mradermacher/Llama-3.2-3B-Instruct-abliterated-GGUF',
    revision: '0b0fc4afe030af5b9bf106fe61b64967e3de67be',
    fichiers: [{ chemin: 'Llama-3.2-3B-Instruct-abliterated.Q4_K_M.gguf', octets: 2241004512, sha256: '3a8ad1732ca90048bc5ecf44dcb3b789469e8a68d389ab79516853bf0d27ad34' }],
    architecture: 'llama',
    category: 'office',
    alsoFor: ['general'],
    variant: 'uncensored',
    tags: [O],
    licence: 'llama3.2',
  }),
  dense({
    titre: 'Llama 3.1 8B abliterated',
    desc: 'Llama 3.1 sans refus, équilibré',
    depot: 'mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF',
    revision: '9a44c6b2a6e355dfd5beea6f5d5ad47412b632da',
    fichiers: [{ chemin: 'meta-llama-3.1-8b-instruct-abliterated.Q4_K_M.gguf', octets: 4920734784, sha256: 'c4735f9efaba8eb2c30113291652e3ffe13bf940b675ed61f6be749608b4f266' }],
    architecture: 'llama',
    category: 'general',
    alsoFor: ['office'],
    variant: 'uncensored',
    tags: [O],
    licence: 'llama3.1',
  }),
  dense({
    titre: 'Dolphin 3.0 Llama 3.1 8B',
    desc: 'Dolphin 3 : assistant sans filtre qui suit vos consignes',
    depot: 'bartowski/Dolphin3.0-Llama3.1-8B-GGUF',
    revision: 'a6274707ba8c5f12d4521eabbce1b318bb2f27f5',
    fichiers: [{ chemin: 'Dolphin3.0-Llama3.1-8B-Q4_K_M.gguf', octets: 4920749472, sha256: '268390e07edd407ad93ea21a868b7ae995b5950e01cad0db9e1802ae5049d405' }],
    architecture: 'llama',
    category: 'general',
    alsoFor: ['office'],
    variant: 'uncensored',
    tags: [O],
    licence: 'llama3.1',
  }),
  dense({
    titre: 'DeepSeek R1 Distill Qwen 7B abliterated',
    desc: 'Raisonnement sans refus, léger',
    depot: 'mradermacher/DeepSeek-R1-Distill-Qwen-7B-abliterated-v2-GGUF',
    revision: 'f9607eaf3f221f68fe93994e65aaa42ae62d026f',
    fichiers: [{ chemin: 'DeepSeek-R1-Distill-Qwen-7B-abliterated-v2.Q4_K_M.gguf', octets: 4683074176, sha256: '0a8577adae8180a505bdcc8adb468ed7a5d227a4990d38c040689ea485f3aa39' }],
    architecture: 'qwen2',
    category: 'reasoning',
    variant: 'uncensored',
    tags: [R],
  }),
  dense({
    titre: 'DeepSeek R1 Distill Qwen 14B abliterated',
    desc: 'Raisonnement sans refus',
    depot: 'mradermacher/DeepSeek-R1-Distill-Qwen-14B-abliterated-v2-GGUF',
    revision: '39e97fd1a97e3e4b5be8ba92d6640a95f2757d29',
    fichiers: [{ chemin: 'DeepSeek-R1-Distill-Qwen-14B-abliterated-v2.Q4_K_M.gguf', octets: 8988110912, sha256: '5bc6f9ce7fbc305c4eeb06253c251e69d9920a5fbac352d73654b63ea8d17e70' }],
    architecture: 'qwen2',
    category: 'reasoning',
    variant: 'uncensored',
    tags: [R],
  }),
  dense({
    titre: 'WhiteRabbitNeo 2.5 Coder 7B',
    desc: 'Code et cybersécurité offensive, sans refus',
    depot: 'bartowski/WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B-GGUF',
    revision: '4874da7ad5fa4da4f2584ae64ddc21f5a8e7dfce',
    fichiers: [{ chemin: 'WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B-Q4_K_M.gguf', octets: 4683072032, sha256: '3790b0bf2c505fcbd144b6b69354fe45a83ac09238a87469db0082027c127de4' }],
    architecture: 'qwen2',
    category: 'code',
    variant: 'uncensored',
    tags: [C],
    licence: 'apache-2.0',
  }),
  dense({
    titre: 'BaronLLM 8B',
    desc: 'Cybersécurité offensive (Llama 3.1), sans refus',
    depot: 'AlicanKiraz0/Cybersecurity-BaronLLM_Offensive_Security_LLM_Q6_K_GGUF',
    revision: '0e17b7ba798ff0c94b5a5c5e27996ed338a2bd3a',
    fichiers: [{ chemin: 'baronllm-llama3.1-v1-q6_k.gguf', octets: 6596011008, sha256: 'a83740b3417dcc247e31437fb3982a0424221d7656b9a5d5fb74276cc0729d38' }],
    architecture: 'llama',
    category: 'code',
    alsoFor: ['general'],
    variant: 'uncensored',
    tags: [O],
    licence: 'mit',
  }),
  dense({
    titre: 'Gemma 4 12B uncensored',
    desc: 'Gemma 4 12B sans refus (HauhauCS) : rédaction libre',
    depot: 'HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced',
    revision: 'ae8045ac2bd216293ca49a3065da2c942dde4b68',
    fichiers: [{ chemin: 'Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf', octets: 7381381760, sha256: '59656d7494d6376ca97e9e20b64ea2e16cd97f12ec6d47bfccba91cb785b5134' }],
    architecture: 'gemma4',
    category: 'office',
    alsoFor: ['general'],
    variant: 'uncensored',
    tags: [],
    licence: 'gemma',
  }),
  dense({
    titre: 'Gemma 4 26B A4B uncensored',
    desc: 'Gemma 4 MoE sans refus (HauhauCS) : rapide et capable',
    depot: 'HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP',
    revision: 'f9093662a2e7ae0503f637088bc96f77a1a70c83',
    fichiers: [{ chemin: 'Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf', octets: 16796015520, sha256: '3c13133469e431312fffb8b1d9c85ae42199e6bb5746ea1da84e8ddf2097d73c' }],
    architecture: 'gemma4',
    category: 'general',
    alsoFor: ['office'],
    variant: 'uncensored',
    tags: [MOE],
    licence: 'gemma',
  }),
  dense({
    titre: 'Inkling 2 Mini uncensored',
    desc: "Inkling 2 Mini sans refus : contexte d'un million de jetons, réflexion",
    depot: 'AtomicChat/Inkling-2-Mini-Uncensored-GGUF',
    revision: 'c311009ce2b34e35c07a0f374b7eeff24a8d95c6',
    fichiers: [{ chemin: 'Inkling-2-Mini-Uncensored-AD-Q4_K.gguf', octets: 16525559776, sha256: '36e99f1f56ca33cb356f19d7e3822938f65af1cde978ad13170238928d4c955f' }],
    architecture: 'inkling2_loop',
    category: 'general',
    alsoFor: ['reasoning'],
    variant: 'uncensored',
    tags: [MOE, R],
    licence: 'apache-2.0',
  }),

  // Modèles géants (qwen4exp : experts lus sur le SSD, Mac à puce Apple). Flash-Next Q2_0 : le modèle d'install.sh ;
  // IQ3_XXS : même dépôt, même révision, chemins et empreintes de l'arbre du dépôt (API de Hugging Face, 26/11/2026),
  // tailles égales à celles du fichier vérifié de ~/modeles-geants (moteur/docs/formats.md, annexe C) ; CYBER-FROST :
  // le seul dépôt public dont ce fichier a exactement la taille de celui de ~/modeles-ia. Sans fichier de vision.
  geant({
    titre: 'Qwen3.8-Flash-Next Q2_0',
    desc: '125 milliards de paramètres (MoE) sur 32 Go : le modèle sur lequel le moteur est construit et mesuré, 15 à 16 mots/s',
    depot: SC117,
    revision: SC117_REVISION,
    fichiers: [
      { chemin: 'Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf', octets: 38021379872, sha256: '1620faf21c845524cbe38dcbbaf850b8d155c2299df05d8b7bfb43b642c4647e' },
      { chemin: 'Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00002-of-00002.gguf', ...FLASH_NEXT_2 },
    ],
    architecture: 'qwen4exp',
    category: 'general',
    alsoFor: ['reasoning', 'code'],
    variant: 'uncensored',
    tags: [MOE, R, O],
  }),
  geant({
    titre: 'Qwen3.8-Flash-Next IQ3_XXS',
    desc: 'La même en 3 bits : plus précise, un peu plus lente (12 à 14 mots/s)',
    depot: SC117,
    revision: SC117_REVISION,
    fichiers: [
      { chemin: 'IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf', octets: 47342144896, sha256: '03b11926b41a3d7f7a008882b1bc7a6330a3c9c43d3cad4598d31dc73042fdc5' },
      { chemin: 'IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00002-of-00002.gguf', ...FLASH_NEXT_2 },
    ],
    architecture: 'qwen4exp',
    category: 'general',
    alsoFor: ['reasoning', 'code'],
    variant: 'uncensored',
    tags: [MOE, R, O],
  }),
  geant({
    titre: 'CYBER-FROST 3.8 Q2_K_S',
    desc: 'Dérivé de Qwen3.8-Flash-Next, ≈ 180 milliards de paramètres (MoE), 15 à 16 mots/s',
    depot: 'freakyskittle/CYBER-FROST-3.8-GGUF',
    revision: '3653d81a87ec580d63dbe32fac4a8e87d7156930',
    fichiers: [{ chemin: 'CYBER-FROST-3.8-Q2_K_S.gguf', octets: 82852665632, sha256: 'acdd15133ce36146b66de86a899760231ed13b9c258a56fa244be113e97b1faa' }],
    architecture: 'qwen4exp',
    category: 'general',
    alsoFor: ['reasoning', 'code'],
    tags: [MOE, R, O],
  }),
]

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
 * Les modèles géants (architecture qwen4exp, Qwen3.8-Flash-Next et ses dérivés) ne gardent en mémoire que la partie
 * dense et les experts les plus utilisés, et lisent le reste sur le SSD : pour eux, ce n'est pas la taille du fichier
 * (63 Go pour Flash-Next) qui compte, mais ce socle. Moteur de Lumen : partie dense ≈ 5 Go + cache d'experts de 12 Go,
 * soit ≈ 17 Go en mode « rapide » ; ≈ 13 Go en mode « econome » (le mode vient de /lumen/api/tags). Strata : 11 à 14 Go
 * mesurés sur un Mac M5 de 32 Go, le 2026-11-26. Tous les autres modèles : la taille de leur fichier.
 */
export const STRATA_MEMORY_GB = 12
export const LUMEN_ENGINE_MEMORY_GB = 17
export const LUMEN_ENGINE_ECO_MEMORY_GB = 13
export const memoryGB = (m: Pick<ModelInfo, 'name' | 'size' | 'memoire' | 'details'>) =>
  isStrataModel(m.name)
    ? STRATA_MEMORY_GB
    : m.details?.family === 'qwen4exp'
      ? m.memoire === 'econome'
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

/** Mesure en direct toutes les `ms` millisecondes, seulement quand la page est visible. */
export function useLiveUsage(ms = 2000): Usage | null {
  const [u, setU] = useState<Usage | null>(null)
  useEffect(() => {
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
