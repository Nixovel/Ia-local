// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { create } from 'zustand'
import { persist, type PersistStorage, type StorageValue } from 'zustand/middleware'
import { del as idbDel, get as idbGet, set as idbSet } from 'idb-keyval'
import { ollama, type EtatMoteurs, type ModelInfo, type RunningModel, type Versions } from './lib/ollama'
import { isChatModel, resolveModel, retenirModeles } from './lib/models'
import type { Poste } from './lib/agent'
import type { Strength } from './lib/strengths'
import type { Variant } from './lib/hardware'
import { modeReflexionDe, type ModeReflexion, type NiveauReflexion } from './lib/reflexion'
import { DEFAULT_VOICE_PREFS, type VoicePrefs } from './voice/catalog'
import { uid } from './lib/format'
import { demarrerSauvegarde, sauvegarderServeur, type Donnees } from './lib/sauvegarde'
import type { Depot, EffetMemoire, Souvenir } from './lib/memoire'

export type Attachment = {
  id: string
  kind: 'image' | 'file'
  name: string
  mime: string
  size: number
  dataUrl?: string // images
  text?: string // fichiers texte / code
  width?: number
  height?: number
  // Ni image ni petit texte (.apk, .exe, archive, PDF, gros journal…) : rangé dans le labo par le pont, qui le décrit
  // (agent/joints.ts). Le contenu n'est jamais dans la conversation : seulement où il est, et sa fiche
  chemin?: string // sur l'ordinateur
  labo?: string // dans le labo Linux (/workspace/joints/…)
  android?: boolean // aussi dans le labo Android, au même endroit
  etiquette?: string // « Application Android »
  genre?: string // icône (lib/files.ts, tonFichier)
  fiche?: string // ce que Lumen y a lu, envoyé au modèle
  enCours?: boolean // copie en cours : le message attend
}

/** ctx : mémoire (contexte) réellement utilisée pour cette réponse, parfois plus grande que le réglage (outils). */
export type Stats = { evalCount: number; promptCount: number; tps: number; seconds: number; loadSeconds?: number; ctx?: number }

export type ToolCall = {
  id: string
  name: string
  args: Record<string, unknown>
  status: 'pending' | 'running' | 'done' | 'error' | 'denied'
  needsApproval?: boolean
  output?: string // ce que lit le modèle (sorties de commandes raccourcies : agent/sortie.ts)
  sortieComplete?: string // ce qu'affiche l'interface quand le modèle a lu une version raccourcie (la sortie entière)
  contenuApres?: string // edit_file / lab_edit_file : le fichier entier après la modification (panneau de fichiers, aperçu)
  image?: string // capture d'écran (data URL)
  page?: { url: string; titre: string } // web_view : adresse finale et titre de la page vue (affichés sous sa capture)
  memoire?: EffetMemoire // remember / forget / update_memory : souvenir touché (carte « Retenu », bouton Annuler)
  accord?: string // browser_* : action sensible sur un site (achat, connexion, publication…) qui attend l'accord de l'utilisateur
}

export type Message = {
  id: string
  role: 'user' | 'assistant'
  content: string
  thinking?: string
  thinkingSeconds?: number
  attachments?: Attachment[]
  model?: string
  stats?: Stats
  error?: string
  stopped?: boolean
  streaming?: boolean
  toolCalls?: ToolCall[]
  agentStep?: boolean // suite d'un tour d'agent (pas de nouvel en-tête)
  midTurn?: boolean // écrit par l'utilisateur pendant que l'IA travaillait, remis entre deux étapes (sans l'arrêter)
  /**
   * Message caché de Lumen (pas de l'utilisateur, jamais affiché) : relance le modèle qui a fini sa réponse en annonçant
   * une action sans la faire (mode Agent ou Labo, lib/brouillon.ts). Gardé dans la conversation : l'historique se
   * réécrit à l'identique et le moteur garde son cache.
   */
  relance?: boolean
  /**
   * Ce que le modèle a reçu en contexte : historique complet, résumé, ou seulement la fin (« trim » : mémoire pleine,
   * les plus anciens messages oubliés) ; et depuis quel modèle il prend le relais.
   */
  context?: { from?: string; mode: 'full' | 'summary' | 'trim'; count: number }
  phase?: 'summarizing'
  /** Mémoire du modèle pleine : la carte propose de compacter ou de continuer (`ctx` : mémoire réelle, en jetons). */
  overflow?: { ctx: number }
  /**
   * Réflexion (lib/reflexion.ts). Message de l'utilisateur : niveau retenu à l'envoi ; « poussee » y joint la consigne
   * de vérification (NOTE_POUSSEE), à chaque tour, pour que l'historique se réécrive à l'identique. Réponse : niveau
   * avec lequel elle a été demandée (affiché en tête de sa réflexion).
   */
  reflexion?: NiveauReflexion
  /** Réponse : pourquoi ce niveau (étape de l'agent : « étape suivante », « après un échec », « demandée par le modèle »). */
  raisonReflexion?: string
  /** Réponse : sa réflexion a été refermée avant la fin, plafond de l'étape atteint ou « Répondre directement ». */
  reflexionCoupee?: 'budget' | 'utilisateur'
  /** Réponse : niveau que le modèle a demandé pour l'étape suivante (« [réflexion : poussée] », lib/reflexion.ts). */
  reflexionDemandee?: NiveauReflexion
  /**
   * Réponse : notes compactes de sa réflexion (lib/brouillon.ts), fixées à la fin de la réponse et renvoyées au moteur
   * avec elle dans les requêtes suivantes : l'étape suivante, le message suivant et les corrections du code gardent les
   * décisions prises en réfléchissant. Absentes des réponses d'avant cette version (historique inchangé pour elles).
   */
  notesReflexion?: string
  /**
   * Message de l'utilisateur : l'avait précédé une annulation (ou un rétablissement) d'un changement de la mémoire depuis
   * la carte « Retenu ». La note (lib/memoire.ts, noteAnnulations) est gardée ici : l'historique se réécrit à l'identique.
   */
  noteMemoire?: string
  /**
   * Message de l'utilisateur : dossier de travail à son envoi (« » = le dossier personnel), repris dans ses repères à
   * chaque tour (lib/historique.ts) : un set_working_dir ne réécrit plus les messages déjà envoyés.
   */
  dossier?: string
  /**
   * Message de l'utilisateur : système de l'ordinateur où il l'a écrit, donc où agissent les outils (lib/agent.ts, Poste).
   * Conversation synchronisée entre un Mac et un PC : le modèle est prévenu quand il change (lib/historique.ts).
   */
  poste?: Poste
  createdAt: number
}

export type Conversation = {
  id: string
  title: string
  model: string
  messages: Message[]
  createdAt: number
  updatedAt: number
  allowedTools?: string[] // outils autorisés « toujours » dans cette conversation
  cwd?: string // dossier de travail de l'agent pour cette conversation (set_working_dir) : à lire par lib/agent.ts, dossierDe
  cwds?: Partial<Record<Poste, string>> // le même, ordinateur par ordinateur (conversation synchronisée entre un Mac et un PC)
  /** Résumé des messages jusqu'à `uptoId` (inclus), envoyé à la place de ces messages. */
  summary?: { text: string; uptoId: string; model: string; count: number }
  /** Projet auquel appartient la conversation (ses consignes et ses documents vont au modèle). */
  projectId?: string
  /**
   * Mémoire du modèle pleine, choix de l'utilisateur retenu pour la conversation : « compact » résume le début (étapes de
   * l'agent comprises), « trim » n'envoie que la fin qui tient (les plus anciens messages sont oubliés).
   */
  overflow?: 'compact' | 'trim'
  /**
   * Une demande de calcul, de maths, de dates ou de données y est passée : l'outil « Calculer » (run_python) reste
   * proposé pour la suite de la conversation (outils identiques d'un message à l'autre : le moteur garde son cache).
   */
  calcul?: boolean
}

/** Projet : un espace qui regroupe des conversations, avec des consignes et des documents lus par le modèle. */
export type Project = {
  id: string
  name: string
  description: string
  /** Consignes envoyées au modèle dans chaque conversation du projet. */
  instructions: string
  /** Connaissances : fichiers texte (notes, code, données…) donnés au modèle dans chaque conversation du projet. */
  files: Attachment[]
  createdAt: number
  updatedAt: number
}

export type HandoffMode = 'full' | 'summary'

/**
 * auto : Lumen juge chaque demande (aucune, rapide, moyenne, poussée) ; off : jamais ; rapide / moyenne / poussée :
 * niveau choisi à la main (passe avant le jugement) ; on : « toujours » des premières versions (au moins moyenne).
 */
export type ThinkMode = ModeReflexion

export type ModelSettings = {
  temperature: number
  top_p: number
  repeat_penalty: number
  num_ctx: number
  system: string
  think: ThinkMode
  keepLoaded: boolean
}

export const DEFAULT_SETTINGS: ModelSettings = {
  temperature: 0.7,
  top_p: 0.9,
  repeat_penalty: 1.1,
  num_ctx: 8192,
  system: '',
  think: 'auto',
  keepLoaded: false,
}

/** Les premières versions stockaient un booléen (true = ancien défaut → auto) ; auto / on / off restent valables. */
export const thinkModeOf = (v: unknown): ThinkMode => modeReflexionDe(v)

// artifact : aperçu en direct d'une page HTML ou d'un SVG de la conversation (components/ArtifactPanel.tsx)
export type Panel = { type: 'code'; key: string } | { type: 'image'; id: string } | { type: 'artifact'; key: string } | null
/** projects : liste des projets ; project : la page du projet `activeProjectId`. */
export type View = 'chat' | 'models' | 'library' | 'vpn' | 'projects' | 'project' | 'memoire'
export type ToastItem = { id: string; text: string; tone: 'neutral' | 'success' | 'danger' }
export type PullState = { status: string; completed?: number; total?: number; error?: string }

type Runtime = {
  /** Le moteur de Lumen répond (/lumen). */
  connected: boolean | null
  /** Version de Lumen, et celle de son moteur (calcul, Python). */
  version?: string
  moteur?: Versions['moteur']
  models: ModelInfo[]
  running: RunningModel[]
  /** Démarrages en cours et derniers arrêts des moteurs (veille, mort inattendue…) : l'interface dit ce qui se passe. */
  etat?: EtatMoteurs
  error?: string
}

type Persisted = {
  conversations: Record<string, Conversation>
  order: string[]
  projects: Record<string, Project>
  activeId: string | null
  selectedModel: string
  modelSettings: Record<string, ModelSettings>
  tpsHistory: number[]
  sidebarOpen: boolean
  agentMode: boolean
  agentCwd: string // '' = dossier personnel
  suggestModels: boolean
  handoffMode: HandoffMode
  modelVariant: Variant // modèles conseillés : versions standard ou non censurées
  webSearch: boolean // recherche Internet / météo pour les modèles (désactivée par défaut)
  labMode: boolean // labos isolés Linux / Windows / Android où l'IA teste des programmes (option « Labo »)
  userCity: string // ville par défaut pour la météo ('' = demander)
  autoTools: boolean // active tout seul Agent / Web selon la demande (« ouvre… », « cherche… »)
  notifyDone: boolean // notification du système quand une réponse est prête (ou une action attend), Lumen pas au premier plan
  autoStart: boolean // à l'ouverture de Lumen, le moteur démarre et charge le modèle choisi (chat.ts, preparerALOuverture)
  approveAll: boolean // « Tout autoriser » : les actions de l'agent passent sans validation (désactivé par défaut)
  voice: VoicePrefs // conversation vocale : voix, reconnaissance, débit, langue
  draft: { text: string; attachments: Attachment[] } // le texte en cours survit à un rechargement (pas les pièces jointes)
  modelStrengths: Record<string, Strength[]>
  onboarded: boolean // accueil du premier lancement déjà vu
  /** Mémoire de l'utilisateur (lib/memoire.ts) : ce qu'il a appris à l'IA, envoyé dans toutes les conversations. */
  souvenirs: Record<string, Souvenir>
  memoireActive: boolean // la mémoire est envoyée au modèle et il peut y écrire (activée par défaut)
  memoireEnLigne: boolean // aussi aux modèles en ligne (« api/… », chez un fournisseur) : coupé par défaut
  robotMini: boolean // petit robot 3D pendant les conversations (components/Robot.tsx), affiché par défaut
}

export type State = Persisted & {
  view: View
  panel: Panel
  streaming: Record<string, boolean>
  runtime: Runtime
  toasts: ToastItem[]
  pulls: Record<string, PullState>
  settingsOpen: boolean
  searchTick: number
  composerTick: number
  hydrated: boolean
  /** Projet affiché (vue « project ») : une conversation lancée depuis sa page lui appartient. */
  activeProjectId: string | null

  newChat: () => void
  createProject: (p: { name: string; description?: string }) => string
  updateProject: (id: string, patch: Partial<Omit<Project, 'id' | 'createdAt'>>) => void
  /** Ses conversations sont gardées et redeviennent des conversations sans projet. */
  deleteProject: (id: string) => void
  openProject: (id: string) => void
  openConversation: (id: string) => void
  createConversation: (model: string) => string
  updateConversation: (id: string, patch: Partial<Conversation>) => void
  deleteConversation: (id: string) => void
  clearAll: () => void
  appendMessage: (convId: string, msg: Message) => void
  patchMessage: (convId: string, msgId: string, patch: Partial<Message>) => void
  removeMessage: (convId: string, msgId: string) => void
  setModel: (name: string) => void
  /** Réglages d'un modèle : ceux de l'utilisateur (sous son nom, ou sous son ancien nom), sinon defaultsFor. */
  settingsFor: (model: string) => ModelSettings
  /** Réglages par défaut d'un modèle : ceux de Lumen, puis ceux de sa fiche (température, top_p, contexte…). */
  defaultsFor: (model: string) => ModelSettings
  updateSettings: (model: string, patch: Partial<ModelSettings>) => void
  resetSettings: (model: string) => void
  setView: (v: View) => void
  openPanel: (p: Panel) => void
  toggleSidebar: () => void
  setDraft: (patch: Partial<State['draft']>) => void
  addDraftAttachments: (a: Attachment[]) => void
  majDraftAttachment: (id: string, a: Partial<Attachment>) => void
  removeDraftAttachment: (id: string) => void
  setStreaming: (convId: string, on: boolean) => void
  pushTps: (tps: number) => void
  refreshRuntime: (full?: boolean) => Promise<void>
  setPull: (name: string, s: PullState | null) => void
  setSettingsOpen: (open: boolean) => void
  focusSearch: () => void
  focusComposer: () => void
  setAgentMode: (on: boolean) => void
  setAgentCwd: (cwd: string) => void
  setSuggestModels: (on: boolean) => void
  setHandoffMode: (mode: HandoffMode) => void
  setModelVariant: (v: Variant) => void
  setWebSearch: (on: boolean) => void
  setLabMode: (on: boolean) => void
  setUserCity: (city: string) => void
  setAutoTools: (on: boolean) => void
  setNotifyDone: (on: boolean) => void
  setAutoStart: (on: boolean) => void
  setApproveAll: (on: boolean) => void
  setRobotMini: (on: boolean) => void
  setVoicePrefs: (patch: Partial<VoicePrefs>) => void
  setModelStrengths: (model: string, list: Strength[] | null) => void
  onboardingOpen: boolean
  setOnboarding: (open: boolean) => void
  /** Machine ≤ 6 Go : contexte par défaut réduit à 4k pour que les petits modèles tiennent en mémoire. */
  lowMemory: boolean
  setLowMemory: (low: boolean) => void
  defaultSettings: () => ModelSettings
  patchToolCall: (convId: string, msgId: string, callId: string, patch: Partial<ToolCall>) => void
  /** Mémoire : ajout, remplacement (même identifiant), suppression (copie du disque : corbeille 30 jours). */
  ajouterSouvenir: (s: Souvenir) => void
  remplacerSouvenir: (s: Souvenir) => void
  supprimerSouvenir: (id: string) => void
  effacerMemoire: () => void
  setMemoireActive: (on: boolean) => void
  setMemoireEnLigne: (on: boolean) => void
}

// --- Persistance IndexedDB, avec une copie sur le disque par le serveur (lib/sauvegarde.ts → ~/.lumen/donnees) :
// conversations, projets, réglages. Chaque écriture recopie tout l'état (IndexedDB) et la conversation modifiée entière
// (disque) : on écrit donc le moins souvent possible, sans jamais perdre la fin d'une réponse.
//  - rien n'est écrit si rien de ce qui est gardé n'a changé (les relectures de l'état du moteur, toutes les quelques
//    secondes, ne changent que `runtime`, qui n'est pas gardé) ;
//  - hors génération : 600 ms après le dernier changement, au plus 3 s après le premier ;
//  - pendant une génération, les jetons seuls n'écrivent qu'au plus toutes les 10 s, et seulement dans IndexedDB (filet
//    en cas de panne) ; un changement qui compte (nouveau message, fin d'une étape, outil lancé ou fini, erreur) repasse
//    à 600 ms / 3 s, disque compris ;
//  - fin de la génération : écriture immédiate ;
//  - onglet caché ou fermé : écriture immédiate, et la réponse en cours est aussi copiée dans le localStorage
//    (écriture synchrone, garantie même si l'onglet se ferme avant la fin de l'écriture IndexedDB) : reprise au
//    démarrage suivant si elle est plus avancée que ce qu'IndexedDB et le disque ont gardé (reprendreSecours).
const STORE_KEY = 'lumen'
/** Copie de secours de la réponse en cours, écrite quand l'onglet est caché ou fermé pendant une génération. */
const SECOURS_KEY = 'lumen-secours'
const DEBOUNCE_MS = 600
const MAX_MS = 3000
const MAX_FLUX_MS = 10_000
/** Réglages copiés sur le disque et repris par une page qui n'a encore rien (autre port, navigateur nettoyé). */
const REGLAGES = [
  'selectedModel', 'modelSettings', 'sidebarOpen', 'agentMode', 'agentCwd', 'suggestModels', 'handoffMode', 'modelVariant',
  'webSearch', 'labMode', 'userCity', 'autoTools', 'approveAll', 'voice', 'modelStrengths', 'onboarded', 'notifyDone', 'autoStart',
  'memoireActive', 'memoireEnLigne',
  'robotMini',
] as const satisfies readonly (keyof Persisted)[]
const donneesDe = (s: Persisted): Donnees => ({
  conversations: s.conversations,
  order: s.order,
  projects: s.projects ?? {},
  souvenirs: s.souvenirs ?? {},
  reglages: Object.fromEntries(REGLAGES.map((k) => [k, s[k]])),
})
let pending: StorageValue<Persisted> | null = null
/** Dernier état confié à IndexedDB (ou lu au démarrage) : un état identique n'est pas réécrit. */
let ecrit: Persisted | null = null
let pendingSince = 0
/** Un changement qui compte attend d'être écrit (sinon, pendant une génération, ce ne sont que des jetons). */
let important = false
let timer: ReturnType<typeof setTimeout> | undefined
/** IndexedDB n'avait rien pour cette page au démarrage. */
let pageVide = false
/** État complet du store (connu une fois le store créé) : générations en cours, pour le rythme des écritures. */
let lireEtat: (() => State) | null = null
let signaturePrecedente = ''
let fluxPrecedent = false

/** Mêmes données gardées (les objets du store sont immuables : même référence = même contenu). */
function memeEtat(a: Persisted, b: Persisted): boolean {
  for (const k of Object.keys(a) as (keyof Persisted)[]) {
    if (k === 'draft') {
      if (a.draft.text !== b.draft?.text) return false
    } else if (a[k] !== b[k]) return false
  }
  return true
}

/**
 * Ce qui compte dans les générations en cours, sans le texte : nombre de messages, fin d'une étape, état des outils,
 * erreur. Un changement de cette signature est écrit vite ; des jetons en plus ne la changent pas.
 */
function signatureFlux(s: State): string {
  let sig = ''
  for (const id in s.streaming) {
    const msgs = s.conversations[id]?.messages
    if (!msgs) continue
    const der = msgs[msgs.length - 1]
    sig += `${id}:${msgs.length}:${der?.streaming ? 1 : 0}:${der?.error ? 1 : 0}:${der?.phase ?? ''}:${der?.toolCalls?.map((t) => t.status).join(',') ?? ''};`
  }
  return sig
}

/** La copie du disque attend la dernière écriture d'IndexedDB (écrite pendant une génération, sans le disque). */
let disqueEnRetard = false

/**
 * `disque` : envoyer aussi au serveur la copie du disque. Pendant une génération, l'écriture périodique des jetons ne
 * va qu'à IndexedDB : l'envoi d'une conversation entière au serveur coûte, lui, ~25 ms à la page par mégaoctet. Le
 * disque reçoit tout à chaque changement qui compte et à la fin de la génération (et IndexedDB, plus avancé, repart
 * vers le disque au démarrage suivant si la page s'est arrêtée entre-temps).
 */
const flush = (disque = true) => {
  clearTimeout(timer)
  if (!pending) {
    if (disque && disqueEnRetard && ecrit) {
      disqueEnRetard = false
      sauvegarderServeur(donneesDe(ecrit))
    }
    return
  }
  const v = pending
  pending = null
  pendingSince = 0
  important = false
  ecrit = v.state
  idbSet(STORE_KEY, v).then(
    () => {
      // Écrit pour de bon : la copie de secours ne sert plus, sauf si une génération continue (onglet caché)
      if (!lireEtat || !Object.keys(lireEtat().streaming).length) retirerSecours()
    },
    (e) => console.error('Sauvegarde impossible', e),
  )
  if (disque) {
    disqueEnRetard = false
    sauvegarderServeur(donneesDe(v.state))
  } else disqueEnRetard = true
}

/** `changement` : l'état gardé vient de changer (sinon : seulement voir si la génération vient de finir). */
function planifier(changement: boolean) {
  const s = lireEtat?.()
  const flux = !!s && Object.keys(s.streaming).length > 0
  // Fin de la génération : la réponse complète est écrite tout de suite
  if (fluxPrecedent && !flux) {
    fluxPrecedent = false
    signaturePrecedente = ''
    return flush()
  }
  fluxPrecedent = flux
  if (!changement) return
  if (flux) {
    const sig = signatureFlux(s!)
    if (sig !== signaturePrecedente) important = true
    signaturePrecedente = sig
  }
  const now = Date.now()
  pendingSince ||= now
  const jetons = flux && !important
  const limite = jetons ? MAX_FLUX_MS : MAX_MS
  if (now - pendingSince >= limite) return flush(!jetons)
  clearTimeout(timer)
  timer = setTimeout(() => flush(!jetons), jetons ? pendingSince + limite - now : DEBOUNCE_MS)
}

const storage: PersistStorage<Persisted> = {
  getItem: async (name) => {
    const v = await idbGet<StorageValue<Persisted>>(name)
    pageVide = !v
    ecrit = v?.state ?? null
    return v ?? null
  },
  setItem: (_name, value) => {
    // Rien de ce qui est gardé n'a changé (état du moteur relu, panneau ouvert…) : rien à écrire
    const base = pending?.state ?? ecrit
    const meme = !!base && memeEtat(value.state, base)
    if (meme && !pending) {
      fluxPrecedent = !!lireEtat && Object.keys(lireEtat().streaming).length > 0
      return
    }
    pending = value
    planifier(!meme)
  },
  removeItem: (name) => idbDel(name),
}

// ---------- Copie de secours de la réponse en cours (onglet caché ou fermé pendant une génération)

type Secours = { at: number; conversations: { convId: string; messages: Message[] }[] }

function retirerSecours() {
  try {
    localStorage.removeItem(SECOURS_KEY)
  } catch {
    /* stockage indisponible */
  }
}

/** Les messages du tour en cours de chaque génération (depuis le dernier message de l'utilisateur), sans les images lourdes. */
function ecrireSecours() {
  const s = lireEtat?.()
  if (!s) return
  const conversations: Secours['conversations'] = []
  for (const convId in s.streaming) {
    const msgs = s.conversations[convId]?.messages
    if (!msgs?.length) continue
    let i = msgs.length - 1
    while (i > 0 && !(msgs[i].role === 'user' && !msgs[i].midTurn && !msgs[i].relance)) i--
    conversations.push({
      convId,
      messages: msgs.slice(i).map((m) =>
        m.attachments?.some((a) => a.dataUrl && a.dataUrl.length > 200_000)
          ? { ...m, attachments: m.attachments.map((a) => (a.dataUrl && a.dataUrl.length > 200_000 ? { ...a, dataUrl: undefined } : a)) }
          : m,
      ),
    })
  }
  try {
    if (conversations.length) localStorage.setItem(SECOURS_KEY, JSON.stringify({ at: Date.now(), conversations } satisfies Secours))
    else localStorage.removeItem(SECOURS_KEY)
  } catch {
    /* plein ou indisponible : IndexedDB reste la copie principale */
  }
}

const tailleTexte = (m: Message) => m.content.length + (m.thinking?.length ?? 0) + (m.toolCalls?.length ?? 0)

/**
 * Au démarrage : une réponse copiée en secours (onglet fermé pendant qu'elle s'écrivait) plus avancée que celle
 * d'IndexedDB la remplace ; un message qui manque à la fin de sa conversation est ajouté. La conversation, plus avancée,
 * part ensuite vers le disque comme toute modification.
 */
function reprendreSecours() {
  let brut: string | null = null
  try {
    brut = localStorage.getItem(SECOURS_KEY)
  } catch {
    return
  }
  if (!brut) return
  let sec: Secours
  try {
    sec = JSON.parse(brut) as Secours
  } catch {
    return retirerSecours()
  }
  const s = useStore.getState()
  const conversations = { ...s.conversations }
  let change = false
  for (const { convId, messages } of sec.conversations ?? []) {
    const c = conversations[convId]
    if (!c || !Array.isArray(messages)) continue
    const msgs = [...c.messages]
    let modifie = false
    for (const m of messages) {
      if (!m?.id) continue
      const k = msgs.findIndex((x) => x.id === m.id)
      if (k >= 0) {
        const x = msgs[k]
        if (tailleTexte(m) > tailleTexte(x)) {
          msgs[k] = { ...m, attachments: x.attachments ?? m.attachments }
          modifie = true
        }
      } else if (msgs.length && messages.indexOf(m) > 0 && msgs[msgs.length - 1].id === messages[messages.indexOf(m) - 1]?.id) {
        msgs.push(m)
        modifie = true
      }
    }
    if (modifie) {
      conversations[convId] = { ...c, messages: msgs, updatedAt: Math.max(c.updatedAt ?? 0, sec.at ?? 0) }
      change = true
    }
  }
  if (change) useStore.setState({ conversations })
  // Retirée après la prochaine écriture réussie (flush) ; rien à reprendre : retirée tout de suite
  else retirerSecours()
}

if (typeof window !== 'undefined') {
  const cacher = () => {
    ecrireSecours()
    flush(true)
  }
  window.addEventListener('pagehide', cacher)
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') cacher()
    // La page est toujours là : sa copie de secours ne sert plus (elle sera réécrite si l'onglet est de nouveau caché)
    else if (lireEtat && !Object.keys(lireEtat().streaming).length) retirerSecours()
  })
}

const mapConv = (s: State, id: string, fn: (c: Conversation) => Conversation) => {
  const c = s.conversations[id]
  return c ? { conversations: { ...s.conversations, [id]: fn(c) } } : {}
}

/** Relectures de l'état des moteurs en cours (refreshRuntime). */
let relectures = 0
const memeJson = (a: unknown, b: unknown) => a === b || JSON.stringify(a) === JSON.stringify(b)

export const useStore = create<State>()(
  persist(
    (set, get) => ({
      conversations: {},
      order: [],
      projects: {},
      activeProjectId: null,
      activeId: null,
      selectedModel: '',
      modelSettings: {},
      tpsHistory: [],
      sidebarOpen: true,
      agentMode: false,
      agentCwd: '',
      suggestModels: true,
      handoffMode: 'full',
      modelVariant: 'standard',
      webSearch: false,
      labMode: false,
      userCity: '',
      autoTools: true,
      notifyDone: true,
      autoStart: true,
      approveAll: false,
      voice: DEFAULT_VOICE_PREFS,
      modelStrengths: {},
      onboarded: false,
      souvenirs: {},
      memoireActive: true,
      memoireEnLigne: false,
      robotMini: true,
      onboardingOpen: false,
      lowMemory: false,

      view: 'chat',
      panel: null,
      streaming: {},
      runtime: { connected: null, models: [], running: [] },
      draft: { text: '', attachments: [] },
      toasts: [],
      pulls: {},
      settingsOpen: false,
      searchTick: 0,
      composerTick: 0,
      hydrated: false,

      newChat: () => set({ activeId: null, activeProjectId: null, view: 'chat', panel: null, composerTick: get().composerTick + 1 }),

      createProject: ({ name, description = '' }) => {
        const id = uid()
        const now = Date.now()
        set((s) => ({
          projects: { ...s.projects, [id]: { id, name: name.trim() || 'Projet sans nom', description: description.trim(), instructions: '', files: [], createdAt: now, updatedAt: now } },
          activeProjectId: id,
          activeId: null,
          view: 'project',
          panel: null,
        }))
        return id
      },

      updateProject: (id, patch) =>
        set((s) => (s.projects[id] ? { projects: { ...s.projects, [id]: { ...s.projects[id], ...patch, updatedAt: Date.now() } } } : {})),

      deleteProject: (id) =>
        set((s) => {
          const projects = { ...s.projects }
          delete projects[id]
          const conversations = { ...s.conversations }
          for (const [cid, c] of Object.entries(conversations))
            if (c.projectId === id) conversations[cid] = { ...c, projectId: undefined, updatedAt: Date.now() }
          return {
            projects,
            conversations,
            ...(s.activeProjectId === id ? { activeProjectId: null, ...(s.view === 'project' ? { view: 'projects' as const } : {}) } : {}),
          }
        }),

      // Sa page sert aussi à démarrer une conversation : aucune conversation ouverte, sinon l'envoi y irait
      openProject: (id) => get().projects[id] && set({ activeProjectId: id, activeId: null, view: 'project', panel: null, composerTick: get().composerTick + 1 }),

      openConversation: (id) => {
        const c = get().conversations[id]
        if (!c) return
        // Son modèle, retrouvé aussi sous son ancien nom (la conversation n'est pas réécrite pour autant)
        const installed = resolveModel(c.model, get().runtime.models)
        set({ activeId: id, view: 'chat', panel: null, ...(installed ? { selectedModel: installed.name } : {}) })
      },

      createConversation: (model) => {
        const id = uid()
        const now = Date.now()
        set((s) => {
          // Lancée depuis la page d'un projet : elle lui appartient, et la discussion s'ouvre
          const projectId = s.view === 'project' && s.activeProjectId && s.projects[s.activeProjectId] ? s.activeProjectId : undefined
          return {
            conversations: {
              ...s.conversations,
              [id]: { id, title: 'Nouvelle conversation', model, messages: [], createdAt: now, updatedAt: now, ...(projectId ? { projectId } : {}) },
            },
            order: [id, ...s.order],
            activeId: id,
            ...(projectId ? { view: 'chat' as const } : {}),
          }
        })
        return id
      },

      updateConversation: (id, patch) => set((s) => mapConv(s, id, (c) => ({ ...c, ...patch }))),

      deleteConversation: (id) =>
        set((s) => {
          const conversations = { ...s.conversations }
          delete conversations[id]
          return {
            conversations,
            order: s.order.filter((x) => x !== id),
            ...(s.activeId === id ? { activeId: null, panel: null } : {}),
          }
        }),

      clearAll: () => set({ conversations: {}, order: [], activeId: null, panel: null }),

      appendMessage: (convId, msg) =>
        set((s) => {
          const res = mapConv(s, convId, (c) => ({ ...c, messages: [...c.messages, msg], updatedAt: Date.now() }))
          return msg.role === 'user' && !msg.relance ? { ...res, order: [convId, ...s.order.filter((x) => x !== convId)] } : res
        }),

      patchMessage: (convId, msgId, patch) =>
        set((s) =>
          mapConv(s, convId, (c) => ({
            ...c,
            messages: c.messages.map((m) => (m.id === msgId ? { ...m, ...patch } : m)),
          })),
        ),

      removeMessage: (convId, msgId) =>
        set((s) => mapConv(s, convId, (c) => ({ ...c, messages: c.messages.filter((m) => m.id !== msgId) }))),

      setModel: (choisi) => {
        // Un ancien nom (« hf.co/…:UD-Q4_K_XL », « mon-ia:latest ») désigne le modèle du moteur qui porte cet identifiant
        const name = resolveModel(choisi, get().runtime.models)?.name ?? choisi
        set({ selectedModel: name })
        const id = get().activeId
        if (id && get().conversations[id]) get().updateConversation(id, { model: name })
      },

      settingsFor: (model) => {
        const { modelSettings } = get()
        if (modelSettings[model]) return modelSettings[model]
        // Réglés avant le passage au moteur : gardés sous le nom d'origine du modèle (« mon-ia:latest » ou « mon-ia »)
        const origine = resolveModel(model, get().runtime.models)?.identifiant
        const ancien = origine && (modelSettings[origine] ?? modelSettings[origine.replace(/:latest$/, '')])
        return ancien || get().defaultsFor(model)
      },

      defaultsFor: (model) => {
        const base = get().defaultSettings()
        const p = resolveModel(model, get().runtime.models)?.params ?? {}
        const num = (k: string) => (typeof p[k] === 'number' ? (p[k] as number) : undefined)
        return {
          ...base,
          temperature: num('temperature') ?? base.temperature,
          top_p: num('top_p') ?? base.top_p,
          repeat_penalty: num('repeat_penalty') ?? base.repeat_penalty,
          // Petite machine : son contexte réduit passe avant celui de la fiche
          num_ctx: get().lowMemory ? base.num_ctx : (num('num_ctx') ?? base.num_ctx),
        }
      },

      defaultSettings: () => (get().lowMemory ? { ...DEFAULT_SETTINGS, num_ctx: 4096 } : DEFAULT_SETTINGS),
      setLowMemory: (lowMemory) => set({ lowMemory }),

      updateSettings: (model, patch) => set((s) => ({ modelSettings: { ...s.modelSettings, [model]: { ...s.settingsFor(model), ...patch } } })),

      resetSettings: (model) =>
        set((s) => {
          const modelSettings = { ...s.modelSettings }
          delete modelSettings[model]
          return { modelSettings }
        }),

      setView: (view) => set({ view, panel: view === 'chat' ? get().panel : null }),
      openPanel: (panel) => set({ panel }),

      toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),
      setDraft: (patch) => set((s) => ({ draft: { ...s.draft, ...patch } })),
      addDraftAttachments: (a) => set((s) => ({ draft: { ...s.draft, attachments: [...s.draft.attachments, ...a] } })),
      majDraftAttachment: (id, a) =>
        set((s) => ({ draft: { ...s.draft, attachments: s.draft.attachments.map((x) => (x.id === id ? { ...x, ...a } : x)) } })),
      removeDraftAttachment: (id) =>
        set((s) => ({ draft: { ...s.draft, attachments: s.draft.attachments.filter((a) => a.id !== id) } })),

      setStreaming: (convId, on) =>
        set((s) => {
          const streaming = { ...s.streaming }
          if (on) streaming[convId] = true
          else delete streaming[convId]
          return { streaming }
        }),

      pushTps: (tps) => set((s) => ({ tpsHistory: [...s.tpsHistory, Math.round(tps * 10) / 10].slice(-40) })),

      refreshRuntime: async (full = false) => {
        // Une relecture à la fois (sauf la liste complète) : relancées toutes les 4 s, des relectures lentes
        // s'empilaient et prenaient toutes les connexions du navigateur vers Lumen
        if (relectures > 0 && !full) return
        relectures++
        try {
          const avant = get().runtime
          // La version ne change qu'avec un redémarrage de Lumen : relue avec la liste complète, pas à chaque relecture
          const leger = !full && avant.connected === true && !!avant.version
          const [v, running, etat] = await Promise.all([leger ? null : ollama.version(), ollama.ps(), ollama.etat()])
          let models = avant.models
          if (full || !models.length) {
            const lus = await ollama.tags()
            if (!memeJson(lus, models)) models = lus
          }
          if (models !== avant.models) retenirModeles(models)
          // Mêmes valeurs : mêmes objets (les composants abonnés ne se redessinent pas), et rien du tout si rien n'a changé
          const runtime: Runtime = {
            connected: true,
            version: v ? v.version : avant.version,
            moteur: v && !memeJson(v.moteur, avant.moteur) ? v.moteur : avant.moteur,
            models,
            running: memeJson(running, avant.running) ? avant.running : running,
            etat: memeJson(etat, avant.etat) ? avant.etat : etat,
          }
          const inchange =
            avant.connected === true && !avant.error && runtime.version === avant.version && runtime.moteur === avant.moteur &&
            runtime.models === avant.models && runtime.running === avant.running && runtime.etat === avant.etat
          if (!inchange) set({ runtime })
          if (get().hydrated) {
            const chat = models.filter(isChatModel)
            const choisi = get().selectedModel
            if (chat.length && !chat.some((m) => m.name === choisi)) {
              // Choisi sous un ancien nom : le même modèle, sous son nom dans le moteur ; sinon un modèle chargé, sinon le 1er
              const meme = resolveModel(choisi, chat)
              const loaded = running.find((r) => chat.some((c) => c.name === r.name))
              set({ selectedModel: meme?.name ?? loaded?.name ?? chat[0].name })
            }
          }
        } catch (e) {
          set((s) => ({ runtime: { ...s.runtime, connected: false, running: [], error: (e as Error).message } }))
        } finally {
          relectures--
        }
      },

      setPull: (name, st) =>
        set((s) => {
          const pulls = { ...s.pulls }
          if (st) pulls[name] = st
          else delete pulls[name]
          return { pulls }
        }),

      setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
      focusSearch: () => set((s) => ({ searchTick: s.searchTick + 1, sidebarOpen: true })),
      focusComposer: () => set((s) => ({ composerTick: s.composerTick + 1 })),
      setAgentMode: (agentMode) => set({ agentMode }),
      setAgentCwd: (agentCwd) => set({ agentCwd: agentCwd.trim() }),
      setSuggestModels: (suggestModels) => set({ suggestModels }),
      // Fermer l'accueil le marque comme vu ; il reste accessible depuis Réglages et Modèles locaux.
      setOnboarding: (open) => set(open ? { onboardingOpen: true } : { onboardingOpen: false, onboarded: true }),
      setHandoffMode: (handoffMode) => set({ handoffMode }),
      setModelVariant: (modelVariant) => set({ modelVariant }),
      setWebSearch: (webSearch) => set({ webSearch }),
      setLabMode: (labMode) => set({ labMode }),
      setUserCity: (userCity) => set({ userCity: userCity.trim() }),
      setAutoTools: (autoTools) => set({ autoTools }),
      setNotifyDone: (notifyDone) => set({ notifyDone }),
      setAutoStart: (autoStart) => set({ autoStart }),
      setApproveAll: (approveAll) => set({ approveAll }),
      setRobotMini: (robotMini) => set({ robotMini }),
      setVoicePrefs: (patch) => set((s) => ({ voice: { ...s.voice, ...patch } })),
      setModelStrengths: (model, list) =>
        set((s) => {
          const modelStrengths = { ...s.modelStrengths }
          if (list) modelStrengths[model] = list
          else delete modelStrengths[model]
          return { modelStrengths }
        }),
      patchToolCall: (convId, msgId, callId, patch) =>
        set((s) =>
          mapConv(s, convId, (c) => ({
            ...c,
            messages: c.messages.map((m) =>
              m.id === msgId && m.toolCalls ? { ...m, toolCalls: m.toolCalls.map((t) => (t.id === callId ? { ...t, ...patch } : t)) } : m,
            ),
          })),
        ),
      ajouterSouvenir: (souvenir) => set((s) => ({ souvenirs: { ...s.souvenirs, [souvenir.id]: souvenir } })),
      remplacerSouvenir: (souvenir) => set((s) => (s.souvenirs[souvenir.id] ? { souvenirs: { ...s.souvenirs, [souvenir.id]: souvenir } } : {})),
      supprimerSouvenir: (id) =>
        set((s) => {
          if (!s.souvenirs[id]) return {}
          const souvenirs = { ...s.souvenirs }
          delete souvenirs[id]
          return { souvenirs }
        }),
      effacerMemoire: () => set({ souvenirs: {} }),
      setMemoireActive: (memoireActive) => set({ memoireActive }),
      setMemoireEnLigne: (memoireEnLigne) => set({ memoireEnLigne }),
    }),
    {
      name: STORE_KEY,
      version: 1,
      storage,
      partialize: (s): Persisted => ({
        conversations: s.conversations,
        order: s.order,
        projects: s.projects,
        activeId: s.activeId,
        selectedModel: s.selectedModel,
        modelSettings: s.modelSettings,
        tpsHistory: s.tpsHistory,
        sidebarOpen: s.sidebarOpen,
        agentMode: s.agentMode,
        agentCwd: s.agentCwd,
        suggestModels: s.suggestModels,
        handoffMode: s.handoffMode,
        modelVariant: s.modelVariant,
        webSearch: s.webSearch,
        labMode: s.labMode,
        userCity: s.userCity,
        autoTools: s.autoTools,
        notifyDone: s.notifyDone,
        autoStart: s.autoStart,
        approveAll: s.approveAll,
        voice: s.voice,
        draft: { text: s.draft.text, attachments: [] },
        modelStrengths: s.modelStrengths,
        onboarded: s.onboarded,
        souvenirs: s.souvenirs,
        memoireActive: s.memoireActive,
        memoireEnLigne: s.memoireEnLigne,
        robotMini: s.robotMini,
      }),
    },
  ),
)

/** Copie du disque relue et fusionnée (lib/sauvegarde.ts) ; les réglages seulement si la page n'avait rien. */
function appliquerDisque(d: Partial<Donnees>) {
  const s = useStore.getState()
  const patch: Partial<Persisted> = {}
  if (d.conversations) {
    patch.conversations = d.conversations
    patch.order = d.order ?? s.order
  }
  if (d.projects) patch.projects = d.projects
  if (d.souvenirs) patch.souvenirs = d.souvenirs
  if (d.reglages) for (const k of REGLAGES) if (k in d.reglages) Object.assign(patch, { [k]: d.reglages[k] })
  useStore.setState({
    ...patch,
    ...(s.activeId && patch.conversations && !patch.conversations[s.activeId] ? { activeId: null } : {}),
    ...(s.activeProjectId && patch.projects && !patch.projects[s.activeProjectId] ? { activeProjectId: null } : {}),
  })
  stopInterrupted()
}

/** Une génération interrompue (page rechargée, serveur relancé) ne doit pas rester « en cours ». */
function stopInterrupted() {
  const s = useStore.getState()
  const conversations = { ...s.conversations }
  const interrupted = (t: ToolCall) => t.status === 'pending' || t.status === 'running'
  let changed = false
  for (const [id, c] of Object.entries(conversations)) {
    if (s.streaming[id]) continue // en cours pour de vrai dans cette page
    if (c.messages.some((m) => m.streaming || m.toolCalls?.some(interrupted))) {
      changed = true
      conversations[id] = {
        ...c,
        messages: c.messages.map((m) => ({
          ...m,
          ...(m.streaming ? { streaming: false, stopped: true } : {}),
          ...(m.toolCalls?.some(interrupted)
            ? { toolCalls: m.toolCalls.map((t) => (interrupted(t) ? { ...t, status: 'error' as const, output: 'Interrompu (page rechargée).' } : t)) }
            : {}),
        })),
      }
    }
  }
  if (changed) useStore.setState({ conversations })
}

lireEtat = useStore.getState

async function onHydrated() {
  // Réponse en cours quand l'onglet s'est fermé : sa copie de secours, si elle est plus avancée, avant la fusion
  reprendreSecours()
  // Copie du disque d'abord (2,5 s au plus : sinon la page démarre avec IndexedDB et fusionne dès que le serveur répond)
  const disque = demarrerSauvegarde({ lire: () => donneesDe(useStore.getState()), appliquer: appliquerDisque }, pageVide)
  await Promise.race([disque, new Promise((r) => setTimeout(r, 2500))])
  stopInterrupted()
  useStore.setState({ hydrated: true })
  void useStore.getState().refreshRuntime(true)
}
if (useStore.persist.hasHydrated()) void onHydrated()
else useStore.persist.onFinishHydration(() => void onHydrated())

export function toast(text: string, tone: ToastItem['tone'] = 'neutral') {
  const id = uid()
  useStore.setState((s) => ({ toasts: [...s.toasts, { id, text, tone }].slice(-4) }))
  setTimeout(() => useStore.setState((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })), 2800)
}

/** Mémoire de l'utilisateur vue par les outils de l'IA (lib/memoire.ts) : les souvenirs du store. */
export const depotMemoire = (): Depot => ({
  liste: () => Object.values(useStore.getState().souvenirs),
  ajouter: (s) => useStore.getState().ajouterSouvenir(s),
  modifier: (s) => useStore.getState().remplacerSouvenir(s),
  supprimer: (id) => useStore.getState().supprimerSouvenir(id),
})
