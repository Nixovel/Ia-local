// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { depotMemoire, thinkModeOf, toast, useStore, type Attachment, type Conversation, type Message, type Project, type Stats, type ToolCall } from './store'
import { draftOptions, isApiModel, isPcModel, isRemoteModel, ollama, type ApiMessage, type ApiToolCall, type ChatOptions, type ModelInfo, type OutilApi } from './lib/ollama'
import { notifier } from './lib/notifications'
import { formatCtx, isChatModel, isGiantModel, prettyName, sameModel, supportsThinking, supportsTools, supportsVision } from './lib/models'
import {
  agentInfo, CALC_TOOL_NAMES, calculInfo, callTool, CLIENT_TOOLS, corrigerChoix, dossierDe, envoyerFichier, JOINT_TOOL_NAMES, LAB_TOOL_NAMES, needsApproval, noterDossier, PLAN_TOOL_NAMES, parseTextToolCalls, posteIci, TOOL_NAMES, WEB_TOOL_NAMES,
  type ToolResult,
} from './lib/agent'
import { navigateur, weather, webFetch, webSearch, webView } from './lib/web'
import { customToolDefs, dynamicKind, isDynamicTool, META_TOOLS, runCustomTool, runMetaTool, toolboxSystemPrompt } from './lib/toolbox'
import {
  CATALOG, catalogueInstalle, CATEGORY_HINT, CATEGORY_LABEL, describeMachine, FIT_INFO, fetchHardware, fitMoteur, fitOf, fluidLimit, GiB, memoryGB, recommend, VARIANT_LABEL, variantOf, type Variant,
} from './lib/hardware'
import { entreeCatalogue, startPull } from './lib/pull'
import { formatTime, uid } from './lib/format'
import { captureScreen, isTextFile, normalizeImage, readAsDataUrl } from './lib/files'
import { voiceActive } from './voice/state'
import { asksForUpdate, wantsCalc, wantsHostAction, wantsLab, wantsWeb } from './lib/intent'
import {
  demandeDeReflexion, FIN_REFLEXION_BUDGET, FIN_REFLEXION_UTILISATEUR, niveauEtape, niveauReflexion, niveauSelonMode, plusHaut,
  thinkPour, type Jugement, type NiveauReflexion,
} from './lib/reflexion'
import { annonceSansAction, noteBrouillon, noteRelance, notesPourReponse, RELANCES_MAX } from './lib/brouillon'
import { cutShort, pasDuTour } from './lib/historique'
import {
  ANSWER_RESERVE, contextFor, dejaCoupee, estimateRequest, estimateTokens, finSeule, historiqueAllege, historiquePrevu, outilsDeLaRequete, preparerPrompt, projectPrompt, tailStart,
  type Modes,
} from './lib/requete'
import { useLabScreen } from './lib/labScreen'
import { enqueue, takeQueue, type Queued } from './lib/queue'
import { executerAppels, lecturesWeb, OUTILS_LECTURE, rappelLectures, type Prepare } from './lib/executionOutils'
import { executerPlan } from './lib/plan'
import { tokensOf } from './lib/jetons'
import {
  appliquerCorrections, blocsAVerifier, contientDuCode, demandeDeCode, echantillonnagePour, erreursDe, etatFinal, fichiersVerifies,
  langageVerifiable, noteCorrection, noteFichierEcrit, texteErreur, verifierBlocs, type RapportVerif,
} from './lib/verification'
import { useVerif } from './lib/verifEtat'
import {
  blocMemoire, creerSouvenir, devinerCategorie, donneeSensible, doublon, executerOutilMemoire, MEMOIRE_TOOL_NAMES, nettoyerTexte,
  noteAnnulations, souvenirsPour, type EffetMemoire, type Souvenir,
} from './lib/memoire'

const controllers = new Map<string, AbortController>()
const runs = new Map<string, Promise<void>>()
const MAX_TEXT_BYTES = 512 * 1024

/** Noms des fichiers texte joints (un .csv compte comme des données à calculer). */
const nomsFichiers = (atts?: Attachment[]) => (atts ?? []).filter((a) => a.kind === 'file').map((a) => a.name)

/**
 * Réflexion automatique : niveau que mérite un message (aucune, moyenne, poussée) et sa raison, d'après son texte et ses
 * pièces jointes (lib/reflexion.ts : motifs locaux, sans modèle). Sert à l'envoi, au préchauffage et à la puce du composer.
 */
export function jugerMessage(m?: Pick<Message, 'content' | 'attachments'>): Jugement {
  if (!m) return { niveau: 'aucune', raison: '' }
  return niveauReflexion(m.content, { images: (m.attachments ?? []).filter((a) => a.kind === 'image').length, fichiers: nomsFichiers(m.attachments) })
}

/** Niveau retenu pour un message qui part : le réglage du modèle passe avant (Réflexion toujours / jamais). */
function niveauAEnvoyer(model: string, m: Pick<Message, 'content' | 'attachments'>, think?: boolean): NiveauReflexion {
  if (think === false) return 'aucune'
  const jugement = jugerMessage(m)
  // Écrire du code (jeu, programme…) : réflexion poussée pour tous les modèles, avec sa consigne de vérification
  // (NOTE_POUSSEE) : le modèle relit son code avant de répondre, c'est là qu'il fait le moins d'erreurs
  const auto = jugement.raison === 'code' ? plusHaut(jugement.niveau, 'poussee') : jugement.niveau
  return think === true ? plusHaut('moyenne', auto) : niveauSelonMode(thinkModeOf(useStore.getState().settingsFor(model).think), auto)
}

const estImage = (f: File) => f.type.startsWith('image/') && f.type !== 'image/svg+xml'
const estTexte = (f: File) => isTextFile(f) || f.type === 'image/svg+xml'

/** Images et petits textes en pièces jointes, lus ici même (les autres fichiers passent par le pont : voir addFiles). */
export async function filesToAttachments(files: File[]): Promise<Attachment[]> {
  const out: Attachment[] = []
  for (const f of files) {
    try {
      if (estImage(f)) {
        const img = await normalizeImage(await readAsDataUrl(f))
        out.push({ id: uid(), kind: 'image', name: f.name || `image-${formatTime(Date.now())}.png`, mime: img.mime, size: f.size, dataUrl: img.dataUrl, width: img.width, height: img.height })
      } else if (estTexte(f)) {
        if (f.size > MAX_TEXT_BYTES) {
          toast(`« ${f.name} » dépasse 512 Ko`, 'danger')
          continue
        }
        out.push({ id: uid(), kind: 'file', name: f.name, mime: f.type || 'text/plain', size: f.size, text: await f.text() })
      } else {
        toast(`« ${f.name} » n'est pas du texte : joignez-le plutôt à un message.`, 'danger')
      }
    } catch {
      toast(`Lecture impossible : ${f.name}`, 'danger')
    }
  }
  return out
}

/**
 * Joint des fichiers au message en cours, quel que soit leur type. Images et textes de 512 Ko au plus : dans le message,
 * comme avant. Tout le reste (.apk, .exe, archives, PDF, Word, gros journaux…) : copié dans le labo par le pont, qui en
 * fait une fiche (agent/joints.ts) ; la puce apparaît tout de suite, le message part quand la copie est finie.
 */
export async function addFiles(files: File[]) {
  const ici = files.filter((f) => estImage(f) || (estTexte(f) && f.size <= MAX_TEXT_BYTES))
  const autres = files.filter((f) => !ici.includes(f)).map((f) => ({ f, id: uid() }))
  const { addDraftAttachments, majDraftAttachment, removeDraftAttachment } = useStore.getState()
  if (autres.length)
    addDraftAttachments(autres.map(({ f, id }) => ({ id, kind: 'file' as const, name: f.name, mime: f.type || 'application/octet-stream', size: f.size, enCours: true })))
  const atts = await filesToAttachments(ici)
  if (atts.length) addDraftAttachments(atts)
  for (const { f, id } of autres) {
    try {
      const r = await envoyerFichier(f)
      majDraftAttachment(id, {
        size: r.taille, chemin: r.chemin, labo: r.labo, ...(r.android ? { android: true } : {}), etiquette: r.etiquette, genre: r.genre, fiche: r.fiche, enCours: undefined,
      })
    } catch (e) {
      removeDraftAttachment(id)
      toast(`« ${f.name} » n'a pas pu être joint : ${(e as Error).message}`, 'danger')
    }
  }
}

/** La conversation (ou le message en préparation) a un fichier à lire avec inspect_file. */
const aUnJoint = (msgs?: Message[], atts?: Attachment[]) => !!atts?.some((a) => a.chemin) || !!msgs?.some((m) => m.attachments?.some((a) => a.chemin))

export async function addScreenCapture() {
  try {
    const img = await captureScreen()
    const name = `Capture ${formatTime(Date.now()).replace(':', 'h')}.png`
    const size = Math.round((img.dataUrl.length * 3) / 4)
    useStore.getState().addDraftAttachments([
      { id: uid(), kind: 'image', name, mime: img.mime, size, dataUrl: img.dataUrl, width: img.width, height: img.height },
    ])
    useStore.getState().focusComposer()
  } catch (e) {
    if ((e as Error).name !== 'NotAllowedError') toast("Capture d'écran impossible", 'danger')
  }
}

function makeTitle(text: string, atts: Attachment[]): string {
  const line = text.split('\n').find((l) => l.trim())?.trim() ?? ''
  if (line) return line.length > 52 ? line.slice(0, 50).trimEnd() + '…' : line
  if (atts.some((a) => a.kind === 'image')) return "Analyse d'image"
  if (atts[0]) return `Fichier ${atts[0].name}`
  return 'Nouvelle conversation'
}

// Jetons estimés, mémoire réellement utilisée, historique raccourci : lib/requete.ts.

/** Le moteur refuse la requête : elle dépasse sa mémoire (« … exceeds the available context size (N tokens) … »). */
const CTX_REFUSED = /exceeds the available context size/i
/**
 * Appel d'outil arrivé en JSON incomplet : la mémoire s'est remplie pendant que le modèle l'écrivait, ou le modèle a mal
 * écrit son JSON. On ne conclut à la mémoire pleine que si la requête en occupait déjà une bonne part.
 */
const CUT_TOOL_CALL = /invalid tool call arguments|unexpected end of JSON/i

/**
 * Mémoire réelle des moteurs. Le moteur de Lumen et Strata gardent la mémoire avec laquelle ils ont démarré, quel que
 * soit num_ctx : Lumen la lit sur le modèle chargé (/api/ps), sinon reprend celle qu'un refus lui a apprise
 * (« … context size (32768 tokens) »), gardée d'une session à l'autre. Sans cela, Lumen comptait sur 128K (réglage du
 * modèle) face à un moteur à 32K : rien n'était allégé ni résumé à temps, et la conversation se bloquait.
 */
const REAL_CTX_KEY = 'lumen-memoire-reelle'
const learnedCtx: Record<string, number> = (() => {
  try {
    return JSON.parse(localStorage.getItem(REAL_CTX_KEY) ?? '{}') as Record<string, number>
  } catch {
    return {}
  }
})()
function learnCtx(model: string, ctx: number) {
  if (!(ctx > 0) || learnedCtx[model] === ctx) return
  learnedCtx[model] = ctx
  try {
    localStorage.setItem(REAL_CTX_KEY, JSON.stringify(learnedCtx))
  } catch {
    /* stockage indisponible : apprise pour cette session seulement */
  }
}
function engineCtx(model: string): number | undefined {
  const running = useStore.getState().runtime.running.find((r) => r.name === model || r.model === model)?.context_length
  if (running) learnCtx(model, running)
  return running || learnedCtx[model]
}
const ctxFromError = (e: unknown): number | undefined => {
  const m = /available context size \((\d+) tokens?\)/i.exec((e as Error)?.message ?? '')
  return m ? Number(m[1]) : undefined
}

/** Résume des messages (et un éventuel résumé précédent) pour qu'un autre modèle puisse reprendre le fil. */
async function summarize(
  msgs: Message[],
  previous: string | undefined,
  model: string,
  info: ModelInfo | undefined,
  numCtx: number,
  signal: AbortSignal,
): Promise<string> {
  const parts: string[] = previous ? [`[Résumé précédent]\n${previous}`] : []
  for (const m of msgs) {
    if (m.relance) continue // relance cachée de Lumen : rien à résumer
    const who = m.role === 'user' ? 'Utilisateur' : `Assistant (${prettyName(m.model ?? '')})`
    const text = m.content.length > 3000 ? `${m.content.slice(0, 3000)} […]` : m.content
    // Décisions prises en réfléchissant (lib/brouillon.ts) : elles ne doivent pas se perdre au résumé
    const notes = m.notesReflexion ? `\n(sa réflexion : ${m.notesReflexion.slice(0, 1500).replace(/\s+/g, ' ')})` : ''
    const files = m.attachments?.map((a) => (a.labo ? `${a.name} [${a.labo}]` : a.name)).join(', ')
    const tools = m.toolCalls
      ?.map((t) => `${t.name} ${JSON.stringify(t.args).slice(0, 140)} → ${t.status}${t.output ? ` : ${t.output.slice(0, 200).replace(/\s+/g, ' ')}` : ''}`)
      .join(' ; ')
    parts.push(`${who} : ${text}${notes}${files ? `\n(pièces jointes : ${files})` : ''}${tools ? `\n(actions : ${tools})` : ''}`)
  }
  // Garde la fin si le texte à résumer dépasse lui-même la mémoire du modèle
  let transcript = parts.join('\n\n')
  const maxChars = Math.floor(numCtx * 0.6 * 3.5)
  if (transcript.length > maxChars) transcript = `[…]\n${transcript.slice(-maxChars)}`
  let out = ''
  await ollama.chat(
    {
      model,
      messages: [
        { role: 'system', content: 'Tu résumes fidèlement des conversations, en français.' },
        {
          role: 'user',
          content:
            "Résume cette conversation pour qu'un autre assistant puisse la reprendre sans rien perdre d'important : " +
            "objectif de l'utilisateur, faits et décisions (celles prises en réfléchissant comprises), fichiers et code (noms, chemins, points clés), actions déjà faites " +
            'et leurs résultats (pour ne pas les refaire), tâches en cours ou à faire. ' +
            "N'ajoute rien qui ne soit pas écrit dans la conversation : pas de supposition, pas de détail inventé. " +
            `Liste à puces, 500 mots maximum.\n\n---\n${transcript}`,
        },
      ],
      // Mêmes options de décodage spéculatif que la réponse : le modèle reste chargé tel quel
      options: { temperature: 0.2, num_ctx: numCtx, ...(await draftOptions(model)) },
      ...(supportsThinking(info) ? { think: false } : {}),
    },
    (c) => {
      out += c.message?.content ?? ''
    },
    signal,
  )
  return out.trim()
}

/** Sortie des actions mises de côté : le modèle les a lancées sans répondre à la question posée après un arrêt. */
export const HELD_TOOL =
  "Pas lancé : l'utilisateur t'a posé une question. Réponds-lui d'abord en texte (ce qui est fait, ce qui était en cours, " +
  "ce qui reste), puis reprends la tâche s'il ne t'a pas demandé d'arrêter."

/**
 * Premier pas après un arrêt, ou après un message écrit pendant le travail : l'utilisateur a posé une question
 * (« t'en es où ? ») et le modèle n'a répondu que par des actions, sans un mot. Elles ne partent pas : il répond
 * d'abord, au pas suivant, puis peut reprendre.
 */
function mustAnswerFirst(convId: string, msgId: string) {
  const msgs = useStore.getState().conversations[convId]?.messages ?? []
  const i = msgs.findIndex((m) => m.id === msgId)
  if (i < 2) return false
  const [before, ask, reply] = [msgs[i - 2], msgs[i - 1], msgs[i]]
  return ask.role === 'user' && cutShort(before) && !reply.content.trim() && asksForUpdate(ask.content)
}

/**
 * « Ouvre… » → mode Agent ; « cherche… », « météo… » → Web ; « teste ce programme », « compile », « sous Windows… » → Labo :
 * activés tout seuls (option, activée par défaut). Tester du code passe par le labo, pas par l'ordinateur.
 */
function autoEnableTools(text: string, model: string) {
  const s = useStore.getState()
  if (!s.autoTools || !text) return
  const labWanted = wantsLab(text)
  // L'utilisateur regarde l'écran du labo : « ouvre-moi le fichier » s'y fait, pas sur son Mac
  const action = wantsHostAction(text, s.labMode && useLabScreen.getState().open) && !labWanted && !s.agentMode
  const web = wantsWeb(text) && !s.webSearch
  const lab = labWanted && !s.labMode
  if (!action && !web && !lab) return
  if (!supportsTools(s.runtime.models.find((m) => m.name === model))) {
    toast(`${prettyName(model)} ne sait pas utiliser d'outils : choisissez un modèle avec la capacité « Outils » pour ${action ? 'agir sur l’ordinateur' : lab ? 'tester dans le labo' : 'chercher sur Internet'}.`, 'danger')
    return
  }
  if (action) s.setAgentMode(true)
  if (web) s.setWebSearch(true)
  if (lab) s.setLabMode(true)
  const on = [action && 'Mode Agent', web && 'Recherche web', lab && 'Labo'].filter(Boolean) as string[]
  toast(`${on.length > 1 ? `${on.slice(0, -1).join(', ')} et ${on[on.length - 1]}` : on[0]} activé${on.length > 1 ? 's' : ''} pour cette demande.`, 'success')
}

/** Envoie le brouillon, ou `text` (conversation vocale : le brouillon tapé n'est alors pas touché). */
export async function send(text_?: string, opts?: { think?: boolean }) {
  const s = useStore.getState()
  const text = (text_ ?? s.draft.text).trim()
  const attachments = text_ === undefined ? s.draft.attachments : []
  if (!text && !attachments.length) return
  if (attachments.some((a) => a.enCours)) {
    toast('Un fichier est encore en cours de copie : le message pourra partir dans un instant.')
    return
  }
  // « /retiens … » : rangé tout de suite dans la mémoire de l'utilisateur, sans passer par le modèle
  const commande = COMMANDE_RETIENS.exec(text)
  if (commande && !attachments.length) {
    if (retenirDirect(commande[1], { conversationId: s.activeId ?? undefined }) && text_ === undefined) s.setDraft({ text: '', attachments: [] })
    return
  }
  const model = s.selectedModel
  if (!model) {
    toast('Aucun modèle disponible — installez-en un dans « Modèles locaux ».', 'danger')
    return
  }
  let convId = s.activeId && s.conversations[s.activeId] ? s.activeId : null
  // L'IA travaille : le message attend dans la file et lui est remis à sa prochaine étape, sans l'arrêter (voir generate)
  if (convId && s.streaming[convId]) {
    autoEnableTools(text, model)
    enqueue(convId, { id: uid(), text, attachments })
    if (text_ === undefined) s.setDraft({ text: '', attachments: [] })
    return
  }
  autoEnableTools(text, model)
  if (!convId) convId = s.createConversation(model)
  const conv = useStore.getState().conversations[convId]
  if (conv.messages.length === 0) s.updateConversation(convId, { title: makeTitle(text, attachments), model })
  else if (conv.model !== model) s.updateConversation(convId, { model })

  // Calcul, maths, dates ou données : l'outil « Calculer » est proposé, pour cette demande et la suite de la conversation
  if (wantsCalc(text, nomsFichiers(attachments)) && !useStore.getState().conversations[convId]?.calcul) s.updateConversation(convId, { calcul: true })
  const reflexion = niveauAEnvoyer(model, { content: text, attachments }, opts?.think)
  const noteMemoire = noteMemoirePendante(convId)
  const msgId = uid()
  s.appendMessage(convId, {
    id: msgId, role: 'user', content: text, attachments: attachments.length ? attachments : undefined, createdAt: Date.now(),
    ...(reflexion !== 'aucune' ? { reflexion } : {}),
    ...(noteMemoire ? { noteMemoire } : {}),
    dossier: dossierActuel(convId),
    poste: posteIci(),
  })
  if (text_ === undefined) s.setDraft({ text: '', attachments: [] })
  // « Retiens que … » à un modèle qui ne peut pas écrire dans la mémoire (sans outils) : Lumen le range lui-même
  const retiens = RETIENS_QUE.exec(text)
  if (retiens && s.memoireActive && !memoirePour(model, s.runtime.models.find((m) => m.name === model)).outils)
    retenirDirect(retiens[1], { conversationId: convId, messageId: msgId })
  await generate(convId, opts)
}

/**
 * Régénérer / Réessayer / Relancer : par défaut, on REPREND. Le travail déjà fait (étapes d'agent dont des outils ont
 * abouti : fichiers écrits, programmes compilés, commandes lancées) est gardé, et seule la dernière étape est refaite
 * (celle qui a échoué ou a été interrompue, ou la réponse finale) : le modèle repart des résultats déjà obtenus.
 * `restart` : tout recommencer (toute la dernière réponse est retirée) ; `onlyLast` : refaire la dernière étape.
 */
export async function regenerate(convId: string, opts?: { think?: boolean; onlyLast?: boolean; restart?: boolean }) {
  const s = useStore.getState()
  const conv = s.conversations[convId]
  if (!conv || s.streaming[convId]) return
  const msgs = conv.messages
  if (opts?.restart) {
    for (let i = msgs.length - 1; i >= 0 && msgs[i].role === 'assistant'; i--) s.removeMessage(convId, msgs[i].id)
  } else {
    const last = msgs[msgs.length - 1]
    if (last?.role === 'assistant') {
      // Une étape dont des outils ont vraiment tourné est gardée, même s'ils ont échoué (erreur de compilation, test
      // raté : c'est un résultat) ; le modèle continue à partir de là. Une étape coupée (génération en erreur ou
      // interrompue, outils interrompus ou non lancés) ou la réponse finale est refaite.
      const ran = (t: ToolCall) =>
        t.status === 'done' || (t.status === 'error' && !/^(Interrompu|Pont de l'agent injoignable|Outil (non activé|inconnu))/.test(t.output ?? ''))
      const keep = !opts?.onlyLast && !last.error && !last.stopped && !!last.toolCalls?.some(ran)
      if (!keep) s.removeMessage(convId, last.id)
      else
        for (const t of last.toolCalls ?? [])
          if (t.status === 'pending' || t.status === 'running')
            s.patchToolCall(convId, last.id, t.id, { status: 'error', needsApproval: false, output: 'Interrompu avant la fin : à refaire si besoin.' })
    }
  }
  // « Sans réflexion » d'une étape refaite (answerWithoutThinking) : pour cette étape seulement, pas pour la suite du tour
  await generate(convId, { think: opts?.think, ...(opts?.onlyLast && opts.think === false ? { etapeSeule: true } : {}) })
}

export const stop = (convId: string) => controllers.get(convId)?.abort()

/** Réponse en cours qui réfléchit : « Répondre directement » la fait conclure (voir runGeneration). */
const conclusions = new Map<string, () => Promise<void>>()

/**
 * « Répondre directement » : la réflexion en cours s'arrête et la réponse s'écrit À PARTIR du brouillon déjà produit,
 * au lieu de repartir de zéro. Le moteur de Lumen referme la réflexion dans la même génération (rien n'est relu) ;
 * sinon la requête est coupée et la réponse demandée à part, avec le brouillon (borné) en dernier message : tout ce qui
 * précède reste identique, le moteur reprend son cache. Ne vaut que pour cette étape : les suivantes réfléchissent de
 * nouveau selon le besoin.
 */
export async function answerWithoutThinking(convId: string) {
  const conclure = conclusions.get(convId)
  if (conclure) return conclure()
  // Rien qui réfléchit en ce moment (entre deux requêtes) : ancienne manière, l'étape est refaite sans réflexion
  const waiting = takeQueue(convId)
  stop(convId)
  await runs.get(convId)
  for (const q of waiting) enqueue(convId, q)
  await regenerate(convId, { think: false, onlyLast: true })
}

// ---------- Validation des actions de l'agent ----------
/** « all » : tout autoriser, désormais sans rien demander (réglage approveAll, comme le mode auto de Claude Code). */
type Decision = 'allow' | 'always' | 'all' | 'deny'
const approvals = new Map<string, (d: Decision) => void>()
/**
 * Validations que « Tout autoriser » ne règle pas : actions sensibles sur un site (achat, connexion, publication, envoi
 * de formulaire, conditions : browser_*, agent/navigation.ts). Seuls Autoriser et Refuser sur la carte y répondent.
 */
const strictes = new Set<string>()

/** Appelé par la carte d'outil (Autoriser / Toujours / Tout autoriser / Refuser). */
export const decideTool = (callId: string, d: Decision) => approvals.get(callId)?.(strictes.has(callId) && d !== 'deny' ? 'allow' : d)

// « Tout autoriser » activé (carte, composer ou Réglages) : les actions qui attendaient une validation partent aussi.
useStore.subscribe((s, prev) => {
  if (s.approveAll && !prev.approveAll) for (const [id, done] of [...approvals]) if (!strictes.has(id)) done('allow')
})

/** Carte « Mémoire pleine » : retient le choix pour la conversation et reprend là où le modèle s'était arrêté. */
export async function resolveOverflow(convId: string, choice: 'compact' | 'trim') {
  useStore.getState().updateConversation(convId, { overflow: choice })
  await regenerate(convId)
}

function waitDecision(callId: string, signal: AbortSignal, stricte = false): Promise<Decision> {
  return new Promise((resolve) => {
    const done = (d: Decision) => {
      approvals.delete(callId)
      strictes.delete(callId)
      signal.removeEventListener('abort', onAbort)
      resolve(d)
    }
    const onAbort = () => done('deny')
    approvals.set(callId, done)
    if (stricte) strictes.add(callId)
    if (signal.aborted) done('deny')
    else signal.addEventListener('abort', onAbort)
  })
}

/**
 * Pas de limite d'étapes : l'agent travaille jusqu'au bout (l'utilisateur l'arrête ou lui écrit quand il veut).
 * Contre les boucles, on ne l'arrête pas : à la 3e fois de suite qu'il relance exactement les mêmes actions avec les
 * mêmes résultats, il en est prévenu dans le résultat.
 */
const LOOP_AFTER = 3
const loopNote = (n: number) =>
  `\n\n(Note de Lumen : c'est la ${n}e fois de suite que tu lances exactement cette action et que tu obtiens le même résultat. ` +
  "Ne la relance pas telle quelle : change d'approche, ou explique à l'utilisateur ce qui bloque et demande-lui comment continuer.)"

/** Ce qu'une étape a fait (actions et résultats) : deux étapes identiques à la suite = le modèle tourne en rond. */
function stepSignature(convId: string, msgId: string): string {
  const calls = useStore.getState().conversations[convId]?.messages.find((m) => m.id === msgId)?.toolCalls ?? []
  return JSON.stringify(calls.map((c) => [c.name, c.args, c.status, c.output]))
}

/**
 * Ce qu'un outil de l'interface peut avoir besoin de savoir : la conversation (browser_* : son onglet gardé) et le jeton
 * d'accord d'une action sensible que l'utilisateur vient d'autoriser.
 */
type ContexteOutil = { convId?: string; accord?: string }

/** Outils exécutés par l'interface : profil matériel, installation de modèles, accès Internet. */
async function runClientTool(name: string, args: Record<string, unknown>, ctx: ContexteOutil = {}): Promise<ToolResult> {
  // Liste d'étapes d'une tâche longue (lib/plan.ts) : rien ne touche l'ordinateur
  if (name === 'plan') return executerPlan(args)
  if (name === 'system_info') {
    const hw = await fetchHardware()
    // Les modèles du PC distant et ceux en ligne ne tournent pas ici : listés à part, sans les juger d'après la mémoire
    // de cet ordinateur
    const tous = useStore.getState().runtime.models.filter((m) => !isRemoteModel(m.name))
    const models = tous.filter(isChatModel)
    const surPc = useStore.getState().runtime.models.filter((m) => isPcModel(m.name) && isChatModel(m))
    const enLigne = useStore.getState().runtime.models.filter((m) => isApiModel(m.name) && isChatModel(m))
    const lim = fluidLimit(hw)
    const pref = useStore.getState().modelVariant
    const deja = (c: (typeof CATALOG)[number]) => (catalogueInstalle(c, tous) ? ' — déjà installé' : '')
    const lines = [
      `Machine : ${describeMachine(hw)}${hw.diskFreeGB != null ? ` · ${Math.round(hw.diskFreeGB)} Go libres sur le disque des modèles (~/.lumen/modeles)` : ''}`,
      `Limite pour un modèle fluide : ≈ ${lim.sizeGB.toFixed(1)} Go (≈ ${Math.round(lim.paramsB)} milliards de paramètres en Q4)`,
      'Tous les modèles tournent dans le moteur de Lumen ; ils se téléchargent depuis Hugging Face, vérifiés par SHA-256.',
      '',
      'Modèles installés :',
      ...(models.length
        ? models.map((m) => `- ${prettyName(m.name)} [${m.name}] (${GiB(m.size).toFixed(1)} Go) : ${FIT_INFO[fitOf(memoryGB(m), hw)].label}`)
        : ['- aucun']),
      ...(surPc.length ? ['', 'Sur le PC distant jumelé (ils tournent sur le PC, pas sur cette machine) :', ...surPc.map((m) => `- ${prettyName(m.name)} [${m.name}] (${GiB(m.size).toFixed(1)} Go)`)] : []),
      ...(enLigne.length
        ? ['', 'En ligne, avec la clé d’API de l’utilisateur (ils tournent chez le fournisseur, qui reçoit les messages et les facture) :', ...enLigne.slice(0, 40).map((m) => `- ${prettyName(m.name)} [${m.name}]`)]
        : []),
      '',
      `Préférence de l'utilisateur : versions ${VARIANT_LABEL[pref].toLowerCase()}s.`,
      ...(['standard', 'uncensored'] as Variant[]).flatMap((v) => [
        '',
        `Conseillés pour cette machine — versions ${VARIANT_LABEL[v].toLowerCase()}s (le plus capable qui reste fluide, par usage) :`,
        ...recommend(hw, v).map(
          (r) =>
            `- ${CATEGORY_LABEL[r.category]} (${CATEGORY_HINT[r.category]}) : ${r.model.titre} [${r.model.name}] (≈ ${r.model.sizeGB} Go, ${FIT_INFO[r.fit].label}${variantOf(r.model) !== v ? ', pas de version non censurée qui tienne' : ''})${deja(r.model)}`,
        ),
      ]),
      '',
      'Tout le catalogue (nom pour install_model entre crochets) :',
      ...CATALOG.map(
        (c) =>
          `- ${c.titre} [${c.name}] (≈ ${c.sizeGB} Go, ${[c.category, ...(c.alsoFor ?? [])].map((k) => CATEGORY_LABEL[k]).join(' / ')}, ${VARIANT_LABEL[variantOf(c)].toLowerCase()}) : ${FIT_INFO[fitMoteur(c, hw)].label}${deja(c)}`,
      ),
      '',
      "Images : Lumen ne génère pas d'images de type photo. Il fait dessiner les images en SVG (logos, icônes, illustrations) : les modèles « Images » (Code, Qwen) dessinent le mieux.",
    ]
    return { ok: true, output: lines.join('\n') }
  }
  if (name === 'web_search') return webSearch(String(args.query ?? ''), Number(args.max_results) || 5)
  if (name === 'web_fetch') return webFetch(String(args.url ?? ''), Number(args.start) || 0, String(args.vue ?? ''))
  if (name === 'web_view') return webView(String(args.url ?? ''), Number(args.defiler) || 0)
  if (name.startsWith('browser_')) {
    if (!ctx.convId) return { ok: false, output: 'Navigateur : conversation inconnue.' }
    return navigateur(ctx.convId, name, args, ctx.accord)
  }
  if (name === 'weather') return weather(String(args.location ?? '').trim() || useStore.getState().userCity, Number(args.days) || 3)
  if (name === 'install_model') {
    const demande = String(args.name ?? '').trim()
    if (!demande) return { ok: false, output: 'Paramètre « name » manquant.' }
    // Seulement le catalogue du moteur : source Hugging Face figée et empreintes vérifiées
    const entree = entreeCatalogue(demande)
    if (!entree) return { ok: false, output: `« ${demande} » n'est pas dans le catalogue du moteur de Lumen : appelle system_info et reprends un nom donné entre crochets.` }
    const la = catalogueInstalle(entree, useStore.getState().runtime.models)
    if (la) return { ok: true, output: `Déjà installé : ${entree.titre} (${la.name}).` }
    const r = await startPull(entree.name)
    return r.ok ? { ok: true, output: `Installé : ${entree.titre} (${entree.name})` } : { ok: false, output: `Échec de l'installation de ${entree.titre} : ${r.error}` }
  }
  return { ok: false, output: `Outil inconnu : ${name}` }
}

/**
 * Messages écrits pendant le travail : remis au modèle entre deux étapes, réunis en un seul message de l'utilisateur
 * (certains gabarits refusent deux messages de l'utilisateur à la suite). Rend vrai s'il y en avait.
 */
function deliverQueued(convId: string): boolean {
  const q = takeQueue(convId)
  if (!q.length) return false
  const attachments = q.flatMap((m) => m.attachments)
  const content = q.map((m) => m.text).filter(Boolean).join('\n\n')
  const s = useStore.getState()
  if (wantsCalc(content, nomsFichiers(attachments)) && !s.conversations[convId]?.calcul) s.updateConversation(convId, { calcul: true })
  const reflexion = niveauAEnvoyer(s.selectedModel, { content, attachments })
  const noteMemoire = noteMemoirePendante(convId)
  s.appendMessage(convId, {
    id: uid(),
    role: 'user',
    content,
    attachments: attachments.length ? attachments : undefined,
    createdAt: Date.now(),
    midTurn: true,
    ...(reflexion !== 'aucune' ? { reflexion } : {}),
    ...(noteMemoire ? { noteMemoire } : {}),
    dossier: dossierActuel(convId),
    poste: posteIci(),
  })
  return true
}

/**
 * Dossier de travail d'une conversation au moment où l'utilisateur écrit (« » : son dossier personnel, que le pont
 * donne). Gardé sur le message (Message.dossier) : ses repères ne changent plus quand l'agent change de dossier.
 */
function dossierActuel(convId: string): string {
  const s = useStore.getState()
  return dossierDe(s.conversations[convId]) || s.agentCwd || ''
}

/** Remet des messages pas encore lus par le modèle dans la zone de saisie, avant ce qui y est déjà : rien ne se perd. */
export function backToDraft(q: Queued[]) {
  if (!q.length) return
  const s = useStore.getState()
  s.setDraft({
    text: [...q.map((m) => m.text), s.draft.text].filter((t) => t.trim()).join('\n\n'),
    attachments: [...q.flatMap((m) => m.attachments), ...s.draft.attachments],
  })
}

/** `etapeSeule` : `think` ne vaut que pour la première étape (la voix, elle, le garde pour tout le tour). */
async function generate(convId: string, opts?: { think?: boolean; etapeSeule?: boolean }) {
  let release!: () => void
  runs.set(convId, new Promise<void>((r) => (release = r)))
  const ctrl = new AbortController()
  controllers.set(convId, ctrl)
  useStore.getState().setStreaming(convId, true)
  try {
    // Boucle d'agent : le modèle répond, demande des outils, reçoit les résultats, et continue, sans limite d'étapes,
    // jusqu'à sa réponse finale. Entre deux étapes, il reçoit les messages écrits pendant ce temps (comme dans Claude Code).
    let lastStep = ''
    let repeats = 1
    let lectures = 0 // recherches et pages web lues pour cette demande (rappelLectures)
    let relances = 0 // relances après une annonce sans action, ce tour-ci (RELANCES_MAX au plus)
    // Mémoire de l'utilisateur figée pour tout le tour (étapes de l'agent et messages écrits pendant le travail compris) :
    // un souvenir corrigé ou oublié en pleine tâche ne change le début du prompt qu'au prochain message de l'utilisateur
    const debut = useStore.getState()
    const memoireFigee = souvenirsPour(Object.values(debut.souvenirs), debut.conversations[convId])
    for (;;) {
      const { msgId, calls, outils, precoces } = await runGeneration(convId, ctrl.signal, opts, memoireFigee)
      if (opts?.etapeSeule) opts = undefined
      if (ctrl.signal.aborted) break
      // Mémoire pleine (carte de choix) ou erreur : on s'arrête là, les messages en attente reviennent dans la saisie
      const reply = useStore.getState().conversations[convId]?.messages.find((m) => m.id === msgId)
      if (!reply || reply.error || reply.overflow) break
      if (calls.length) {
        // Question posée (après un arrêt ou pendant le travail) : les actions lancées sans répondre attendent
        if (mustAnswerFirst(convId, msgId)) {
          for (const c of calls)
            useStore.getState().patchToolCall(convId, msgId, c.id, { status: 'denied', needsApproval: false, output: HELD_TOOL })
        } else {
          await executeTools(convId, msgId, ctrl.signal, precoces)
          if (ctrl.signal.aborted) break
          // Mêmes actions, mêmes résultats qu'à l'étape d'avant : à la 3e fois, il est prévenu (sans être arrêté)
          const sig = stepSignature(convId, msgId)
          repeats = sig === lastStep ? repeats + 1 : 1
          lastStep = sig
          const last = useStore.getState().conversations[convId]?.messages.find((m) => m.id === msgId)?.toolCalls?.at(-1)
          if (repeats >= LOOP_AFTER && last)
            useStore.getState().patchToolCall(convId, msgId, last.id, { output: (last.output ?? '') + loopNote(repeats) })
          else if (last) {
            const avant = lectures
            lectures += lecturesWeb(calls)
            const rappel = rappelLectures(avant, lectures)
            if (rappel) useStore.getState().patchToolCall(convId, msgId, last.id, { output: (last.output ?? '') + rappel })
          }
        }
      }
      if (deliverQueued(convId)) {
        lastStep = ''
        lectures = 0
        opts = undefined // « sans réflexion » valait pour l'étape relancée, pas pour la suite
        continue
      }
      if (!calls.length) {
        // Mode Agent ou Labo : la réponse finit en annonçant une action (« J'écris maintenant le fichier, puis je le
        // teste… ») sans appeler d'outil. Son tour serait fini sans rien faire : Lumen le relance, par un message caché
        // (pas affiché, gardé dans l'historique), deux fois au plus par tour
        if (outils && relances < RELANCES_MAX && annonceSansAction(reply.content)) {
          relances++
          useStore.getState().appendMessage(convId, { id: uid(), role: 'user', content: noteRelance(reply.content), createdAt: Date.now(), relance: true })
          lastStep = ''
          continue
        }
        break
      }
    }
  } finally {
    controllers.delete(convId)
    // Réponse finie (ou arrêtée par une erreur) alors que Lumen n'est pas sous les yeux : notification du système
    if (!ctrl.signal.aborted) {
      const fin = useStore.getState().conversations[convId]?.messages.at(-1)
      notifier(convId, fin?.error || fin?.overflow ? 'erreur' : 'prete')
    }
    // Arrêté avant d'avoir lu des messages en attente : ils reviennent dans la zone de saisie
    const unread = takeQueue(convId)
    if (unread.length) {
      backToDraft(unread)
      toast(unread.length > 1 ? 'Vos messages en attente n’ont pas été lus : ils sont revenus dans la zone de saisie.' : 'Votre message en attente n’a pas été lu : il est revenu dans la zone de saisie.')
    }
    useStore.getState().setStreaming(convId, false)
    runs.delete(convId)
    release()
    void useStore.getState().refreshRuntime()
  }
}

/**
 * Exécute les appels d'outils d'une étape. Lectures sans validation en parallèle, le reste dans l'ordre, un par un
 * (lib/executionOutils.ts). `precoces` : lectures déjà lancées pendant que le modèle écrivait encore sa réponse (voir
 * runGeneration), par position dans la réponse : leur résultat est repris au lieu de les relancer.
 */
async function executeTools(convId: string, msgId: string, signal: AbortSignal, precoces?: Map<number, Promise<ToolResult>>) {
  const s = useStore.getState()
  const calls = s.conversations[convId]?.messages.find((m) => m.id === msgId)?.toolCalls ?? []
  const patch = (id: string, p: Partial<ToolCall>) => useStore.getState().patchToolCall(convId, msgId, id, p)
  // Le pont local sert à tous les outils, sauf ceux de la mémoire (gardée dans la page) : sans lui, eux seuls marchent
  let info: Awaited<ReturnType<typeof agentInfo>> | null = null
  let sansPont = ''
  try {
    info = await agentInfo()
  } catch (e) {
    sansPont = (e as Error).message
  }
  let cwd = dossierDe(s.conversations[convId]) || s.agentCwd || info?.home || ''
  await executerAppels(calls, {
    signal,
    arreter: (call) => patch(call.id, { status: 'denied', needsApproval: false, output: "Arrêté par l'utilisateur." }),
    preparer: async (call): Promise<Prepare> => {
      // Mémoire de l'utilisateur : dans toutes les conversations, sans validation (elle ne quitte pas cet ordinateur)
      if (MEMOIRE_TOOL_NAMES.has(call.name)) {
        patch(call.id, executerMemoire(convId, msgId, call))
        return null
      }
      if (!info) {
        patch(call.id, { status: 'error', output: sansPont })
        return null
      }
      const mode = await modeOutil(convId, call, cwd, info.home, info.sorties)
      if (typeof mode === 'string') {
        patch(call.id, { status: 'error', output: mode })
        return null
      }
      const { approve, parallele, allowed } = mode
      // Déjà lancée pendant la réponse (même décision : lecture sans validation) : son résultat est repris
      const deja = parallele ? precoces?.get(calls.indexOf(call)) : undefined
      return {
        parallele,
        lancer: async (vivant) => {
          if (approve) {
            patch(call.id, { status: 'pending', needsApproval: true })
            notifier(convId, 'accord')
            const d = await waitDecision(call.id, signal)
            if (d === 'deny') {
              patch(call.id, { status: 'denied', needsApproval: false, output: signal.aborted ? "Arrêté par l'utilisateur." : "Refusé par l'utilisateur." })
              return
            }
            if (d === 'always') useStore.getState().updateConversation(convId, { allowedTools: [...new Set([...allowed, call.name])] })
            if (d === 'all') useStore.getState().setApproveAll(true)
          }
          patch(call.id, { status: 'running', needsApproval: false })
          try {
            let r = await (deja ?? executerOutil(call, cwd, { convId }))
            // Action sensible sur un site (browser_* : achat, connexion, publication, formulaire) : pas faite par le pont.
            // L'utilisateur la valide ici, même avec « Tout autoriser », puis elle est relancée avec le jeton d'accord.
            for (let tour = 0; r.accord && tour < 3 && vivant(); tour++) {
              const accord = r.accord
              patch(call.id, { status: 'pending', needsApproval: true, accord: accord.texte, ...(r.image ? { image: r.image } : {}), ...(r.page ? { page: r.page } : {}) })
              notifier(convId, 'accord')
              const d = await waitDecision(call.id, signal, true)
              if (d === 'deny') {
                patch(call.id, {
                  status: 'denied',
                  needsApproval: false,
                  accord: undefined,
                  output: signal.aborted
                    ? "Arrêté par l'utilisateur."
                    : `Refusé par l'utilisateur : ${accord.texte} n'a pas été fait. N'insiste pas : continue autrement ou demande-lui comment faire.`,
                })
                return
              }
              patch(call.id, { status: 'running', needsApproval: false, accord: undefined })
              r = await executerOutil(call, cwd, { convId, accord: accord.jeton })
            }
            // Fichier de code écrit (write_file, lab_write_file) ou modifié (edit_file, lab_edit_file : le fichier ENTIER obtenu) :
            // vérifié aussitôt, le modèle lit le résultat avec la sortie
            const edite = call.name === 'edit_file' || call.name === 'lab_edit_file'
            const verif =
              r.ok && (call.name === 'write_file' || call.name === 'lab_write_file') ? await verifierFichierEcrit(call.args, call.name)
              : r.ok && edite && typeof r.contenu === 'string' ? await verifierFichierEcrit({ path: call.args.path, content: r.contenu }, call.name)
              : ''
            if (!vivant()) return // lecture abandonnée (arrêt) : déjà marquée arrêtée
            patch(call.id, {
              status: r.ok ? 'done' : 'error',
              output: r.output + verif,
              // Sortie raccourcie pour le modèle : l'interface garde la sortie entière ; fichier modifié : gardé pour le panneau
              ...(r.complet ? { sortieComplete: r.complet + verif } : {}),
              ...(edite && typeof r.contenu === 'string' && r.contenu.length <= MAX_TEXT_BYTES ? { contenuApres: r.contenu } : {}),
              ...(r.image ? { image: r.image } : {}),
              ...(r.page ? { page: r.page } : {}),
            })
            if (call.name === 'set_working_dir' && r.ok && r.cwd) {
              cwd = r.cwd
              useStore.getState().updateConversation(convId, noterDossier(useStore.getState().conversations[convId], cwd))
            }
          } catch (e) {
            if (vivant()) patch(call.id, { status: 'error', output: `Pont de l'agent injoignable : ${(e as Error).message}` })
          }
        },
      }
    },
  })
}

/**
 * Ce qu'il faut pour lancer un appel : un texte d'erreur s'il ne peut pas l'être (outil inconnu, option coupée), sinon
 * s'il demande une validation et s'il peut partir en parallèle (lecture seule sans validation, lib/executionOutils.ts).
 */
async function modeOutil(convId: string, call: Pick<ToolCall, 'name' | 'args'>, cwd: string, home: string, sorties = ''): Promise<string | { approve: boolean; parallele: boolean; allowed: string[] }> {
  // Outils dynamiques : méta-outils (fabriquer/lister/retirer) et outils installés dans la boîte.
  const dyn = dynamicKind(call.name)
  if (!TOOL_NAMES.has(call.name) && !dyn) return `Outil inconnu : ${call.name}`
  // Un outil n'est utilisable que si son option est activée (mode Agent, Recherche Internet, ou Labo).
  // Les méta-outils ne touchent pas l'ordinateur (ils éditent la boîte) : toujours permis.
  const st = useStore.getState()
  const kind: 'agent' | 'web' | 'lab' | 'calc' | 'joint' | 'meta' | 'plan' =
    dyn === 'command' ? 'agent'
    : dyn === 'web' ? 'web'
    : dyn === 'meta' ? 'meta'
    : WEB_TOOL_NAMES.has(call.name) ? 'web'
    : LAB_TOOL_NAMES.has(call.name) ? 'lab'
    : CALC_TOOL_NAMES.has(call.name) ? 'calc'
    : JOINT_TOOL_NAMES.has(call.name) ? 'joint'
    : PLAN_TOOL_NAMES.has(call.name) ? 'plan'
    : 'agent'
  // « Calculer » : proposé avec Agent ou Web, ou dans une conversation où un calcul a été demandé
  const calcOn = st.agentMode || st.webSearch || !!st.conversations[convId]?.calcul
  // Lire dans un fichier joint : proposé dans les conversations qui en ont un, quels que soient les modes
  if (kind === 'joint' && !aUnJoint(st.conversations[convId]?.messages)) return `Outil non activé : ${call.name}. Aucun fichier de ce genre n'est joint à cette conversation.`
  // « Plan » : proposé en mode Agent comme en mode Labo
  if (kind !== 'meta' && kind !== 'joint' && (kind === 'web' ? !st.webSearch : kind === 'lab' ? !st.labMode : kind === 'calc' ? !calcOn : kind === 'plan' ? !(st.agentMode || st.labMode) : !st.agentMode)) {
    const why =
      kind === 'web' ? 'La recherche Internet est désactivée.' : kind === 'lab' ? 'Le labo est désactivé.' : kind === 'calc' ? "L'outil Calculer n'est pas proposé dans cette conversation." : kind === 'plan' ? 'Les modes Agent et Labo sont désactivés.' : 'Le mode Agent est désactivé.'
    return `Outil non activé : ${call.name}. ${why}`
  }
  const allowed = st.conversations[convId]?.allowedTools ?? []
  // « Calculer » : sans validation si le Python tourne dans un vrai bac à sable (macOS, Linux avec bwrap), sinon comme run_command
  const calcIsole = kind === 'calc' && (await calculInfo().catch(() => null))?.isole === true
  // Un outil custom « command » s'exécute sur l'ordinateur : il se valide comme run_command. Web et méta : sans validation.
  const approve =
    !st.approveAll && (dyn === 'command' ? !allowed.includes(call.name) : dyn ? false : needsApproval(call.name, call.args, cwd, home, allowed, calcIsole, sorties))
  return { approve, parallele: !approve && (OUTILS_LECTURE.has(call.name) || dyn === 'web'), allowed }
}

/** Exécute un appel (validation déjà réglée) : méta-outil, outil de la boîte, outil de l'interface ou du pont local. */
function executerOutil(call: Pick<ToolCall, 'name' | 'args'>, cwd: string, ctx: ContexteOutil = {}): Promise<ToolResult> {
  const dyn = dynamicKind(call.name)
  return dyn === 'meta' ? runMetaTool(call.name, call.args)
    : dyn ? runCustomTool(call.name, call.args, cwd)
    : CLIENT_TOOLS.has(call.name) ? runClientTool(call.name, call.args, ctx)
    : callTool(call.name, call.args, cwd)
}

// ---------- Vérification du code avant de le rendre (lib/verification.ts, agent/verif-code.ts) ----------
/** Tours de correction au plus : au-delà, la réponse part avec les erreurs qui restent, affichées sous elle. */
const TOURS_CORRECTION = 2

/**
 * Vérifie les fichiers de code d'une réponse finie (analyse statique par le pont, rien n'est exécuté). S'il y a des
 * erreurs, elles repartent au modèle avec la réponse (même début de requête : le moteur reprend son cache), sans
 * réflexion : il renvoie seulement les fichiers corrigés, qui remplacent les fautifs dans la réponse. Puis on revérifie,
 * deux tours au plus. L'état (en cours, « Code vérifié », erreurs restantes) s'affiche sous la réponse (lib/verifEtat.ts).
 * Un arrêt (bouton Arrêter) garde la dernière version complète ; un pont injoignable laisse partir la réponse telle quelle.
 */
async function verifierReponse(o: {
  msgId: string
  content: string
  history: ApiMessage[]
  model: string
  info: ModelInfo | undefined
  tools: OutilApi[]
  options: ChatOptions
  keepLoaded: boolean
  signal: AbortSignal
  patch: (p: Partial<Message>) => void
  majContenu: (content: string) => void
  /** Notes de réflexion de la réponse (lib/brouillon.ts) : les corrections gardent les décisions prises en réfléchissant. */
  notes?: string
}) {
  let content = o.content
  let blocs = blocsAVerifier(content)
  if (!blocs.length) return
  const poser = useVerif.getState().poser
  poser(o.msgId, { etat: 'verification', fichiers: blocs.length, corrections: 0, debut: Date.now() })
  let rapport: RapportVerif
  try {
    rapport = await verifierBlocs(blocs)
  } catch {
    poser(o.msgId, null)
    return
  }
  const trouvees = erreursDe(rapport).length
  let corrections = 0
  let verifie = content // le texte que décrit `rapport`
  try {
    while (erreursDe(rapport).length && corrections < TOURS_CORRECTION && !o.signal.aborted) {
      const erreurs = erreursDe(rapport)
      const fautifs = blocs.filter((_, i) => erreurs.some((e) => e.position === i))
      poser(o.msgId, {
        etat: 'correction', fichiers: fichiersVerifies(rapport), corrections, trouvees, restantes: erreurs.slice(0, 20).map(texteErreur), debut: Date.now(),
      })
      let reponse = ''
      let appel = false
      await ollama.chat(
        {
          model: o.model,
          messages: [...o.history, { role: 'assistant', content, ...(o.notes ? { thinking: o.notes } : {}) }, { role: 'user', content: noteCorrection(rapport, blocs) }],
          options: o.options,
          ...(supportsThinking(o.info) ? { think: false } : {}),
          ...(o.keepLoaded ? { keep_alive: -1 } : {}),
          ...(o.tools.length ? { tools: o.tools } : {}),
        },
        (c) => {
          reponse += c.message?.content ?? ''
          if (c.message?.tool_calls?.length) appel = true
        },
        o.signal,
      )
      // Un appel d'outil au lieu des fichiers, ou rien d'utilisable : la réponse reste telle quelle
      if (appel) break
      const r = appliquerCorrections(content, fautifs, reponse)
      if (!r.remplaces) break
      corrections++
      content = r.contenu
      o.majContenu(content)
      o.patch({ content })
      blocs = blocsAVerifier(content)
      rapport = await verifierBlocs(blocs)
      verifie = content
    }
  } catch (e) {
    // Arrêt, moteur ou pont en erreur : l'état affiché ne décrit que la version vérifiée
    poser(o.msgId, verifie === content ? etatFinal(rapport, corrections, trouvees) : null)
    if (o.signal.aborted || (e as Error).name === 'AbortError') throw e
    return // moteur ou pont en erreur pendant la correction : la dernière version complète part
  }
  poser(o.msgId, etatFinal(rapport, corrections, trouvees))
}

/** Fichier écrit par l'agent : vérifié aussitôt, le résultat est ajouté à la sortie de l'outil (le modèle corrige lui-même). */
async function verifierFichierEcrit(args: Record<string, unknown>, outil = 'write_file'): Promise<string> {
  const chemin = typeof args.path === 'string' ? args.path : ''
  const code = typeof args.content === 'string' ? args.content : ''
  const langage = langageVerifiable('', chemin)
  if (!langage || !code.trim()) return ''
  try {
    return noteFichierEcrit(await verifierBlocs([{ nom: chemin, langage, code, complet: true }]), outil)
  } catch {
    return ''
  }
}

/**
 * Consignes système, outils, contexte et repères (date, dossier) d'une requête. La réponse et le préchauffage passent
 * tous deux par ici : le préchauffage ne sert que s'il envoie exactement le même début de prompt. Ce qui est lu ici
 * (réglages, pont, mémoire, projet) est assemblé par lib/requete.ts, mesuré sans navigateur (scripts/test-prefixe.mjs).
 */
async function promptSetup(
  model: string,
  info: ModelInfo | undefined,
  want: Modes,
  conv: Conversation | undefined,
  onAgentError?: (e: Error) => void,
  memoireFigee?: Souvenir[],
) {
  const s = useStore.getState()
  const settings = s.settingsFor(model)
  // Mode agent : outils + consignes système décrivant l'ordinateur ; Recherche Internet : outils web (option)
  const outils = supportsTools(info)
  let agent = want.agent && outils
  const web = want.web && outils
  // Labos isolés (Linux, Windows, Android) : l'IA y compile et teste pour de vrai
  const lab = want.lab && outils
  let cwd: string | undefined
  let pont: Awaited<ReturnType<typeof agentInfo>> | null = null
  if (agent) {
    try {
      pont = await agentInfo()
      cwd = dossierDe(conv) || s.agentCwd || pont.home
    } catch (e) {
      agent = false
      onAgentError?.(e as Error)
    }
  }
  if (lab && !pont) pont = await agentInfo().catch(() => null)
  // Calculer : seulement si le pont a trouvé un Python (isolé ou non : la consigne le dit au modèle)
  const etatCalcul = want.calc && outils ? await calculInfo().catch(() => null) : null
  const calc = !!etatCalcul?.disponible
  // Mémoire de l'utilisateur (lib/memoire.ts) : figée pour tout le tour par generate
  const memoire = memoirePour(model, info)
  const entrees = {
    modes: { agent, web, lab, calc, joint: !!want.joint && outils },
    pont,
    reflexion: supportsThinking(info),
    vision: supportsVision(info),
    consignesUtilisateur: settings.system,
    ficheSystem: info?.system,
    calculIsole: !!etatCalcul?.isole,
    ville: s.userCity,
    boite: { meta: META_TOOLS, perso: agent || web ? customToolDefs({ agent, web }) : [], consigne: toolboxSystemPrompt({ agent, web }) },
    memoire: memoire.bloc
      ? { texte: blocMemoire(memoireFigee ?? souvenirsPour(Object.values(s.souvenirs), conv), { outils: memoire.outils }).texte, outils: memoire.outils }
      : null,
    voix: voiceActive(),
  }
  // Jamais plus que la mémoire réelle du moteur (voir engineCtx). Moteur chargé : TOUT son contexte, pour tous les modèles
  // (petits comme géants) : ses caches sont déjà réservés au chargement, s'en servir ne coûte rien de plus, et la
  // conversation n'est plus raccourcie (résumée) à 8 192 jetons alors que le moteur en tient 32 768 ou plus. Machine à
  // peu de mémoire (sauf gros modèle) : l'ancien calcul (réglage num_ctx, plancher des outils)
  const realCtx = engineCtx(model)
  const wantedCtx = realCtx && (isGiantModel(info) || !s.lowMemory)
    ? realCtx
    : contextFor(settings.num_ctx, outilsDeLaRequete(entrees).length > 0, info?.details?.context_length, s.lowMemory)
  const numCtx = realCtx ? Math.min(wantedCtx, realCtx) : wantedCtx
  // Projet : ses consignes et ses documents, dans chaque conversation qui lui appartient
  const project = projectOf(conv)
  // Demande d'image, passage de relais : joints à leur message (lib/historique.ts), jamais aux consignes, qui restent
  // les mêmes d'un message à l'autre
  const { system, tools, context } = preparerPrompt(entrees, { projet: project ? projectPrompt(project, numCtx) : '', cwd })
  return { system, tools, numCtx, context }
}

// ---------- Mémoire de l'utilisateur ----------
/**
 * Mémoire pour ce modèle : `bloc` = les souvenirs vont dans ses consignes ; `outils` = il peut les modifier (remember,
 * forget, update_memory). Modèle en ligne (« api/… ») : rien sans l'accord de l'utilisateur (réglage à part, coupé par
 * défaut) ; le PC distant jumelé est le sien : il compte comme local.
 */
export function memoirePour(model: string, info: ModelInfo | undefined): { bloc: boolean; outils: boolean } {
  const s = useStore.getState()
  const bloc = s.memoireActive && (!isApiModel(model) || s.memoireEnLigne)
  return { bloc, outils: bloc && supportsTools(info) }
}

/** Bloc exact que recevrait maintenant une nouvelle conversation avec ce modèle (page Mémoire : aperçu et taille). */
export function apercuMemoire(model = useStore.getState().selectedModel) {
  const s = useStore.getState()
  const info = s.runtime.models.find((m) => m.name === model)
  return blocMemoire(Object.values(s.souvenirs), { outils: memoirePour(model, info).outils })
}

/** remember / forget / update_memory, appelés par le modèle : exécutés ici, sur la mémoire du store. */
function executerMemoire(convId: string, msgId: string, call: ToolCall): Partial<ToolCall> {
  const s = useStore.getState()
  const conv = s.conversations[convId]
  const model = conv?.messages.find((m) => m.id === msgId)?.model ?? s.selectedModel
  if (!memoirePour(model, s.runtime.models.find((m) => m.name === model)).outils)
    return {
      status: 'error',
      needsApproval: false,
      output: s.memoireActive ? "La mémoire n'est pas partagée avec les modèles en ligne (réglage de l'utilisateur)." : "La mémoire est désactivée par l'utilisateur.",
    }
  const r = executerOutilMemoire(call.name, call.args, depotMemoire(), { conversationId: convId, messageId: msgId, titre: conv?.title })
  return { status: r.ok ? 'done' : 'error', needsApproval: false, output: r.output, ...(r.memoire ? { memoire: r.memoire } : {}) }
}

/** « /retiens … » (aussi « /retenir », « /memoire ») : l'utilisateur range lui-même un souvenir. */
const COMMANDE_RETIENS = /^\/(?:retiens|retenir|m[ée]moire)\s+([\s\S]+)$/i
/** Le brouillon est une commande « /retiens … » (composer : indication, pas de préchauffage). */
export const estCommandeRetiens = (text: string) => COMMANDE_RETIENS.test(text.trim())
/** « Retiens que … », « Souviens-toi que … », « N'oublie pas que … » */
const RETIENS_QUE = /^\s*(?:retiens(?:\s+bien)?|souviens[- ]toi|rappelle[- ]toi|n['’]oublie\s+pas)\s+(?:que\s+|qu['’]\s*)([\s\S]+)/i

/**
 * Souvenir écrit par l'utilisateur lui-même (« /retiens … », ou « Retiens que … » à un modèle sans outils), sans passer par
 * le modèle. `messageId` : le message qui le contient (sa conversation l'a déjà : il n'est pas ajouté à son bloc).
 */
export function retenirDirect(texte: string, o: { conversationId?: string; messageId?: string } = {}): Souvenir | null {
  const s = useStore.getState()
  const propre = nettoyerTexte(texte).replace(/^(?:que\s+|qu['’]\s*)/i, '').replace(/[.\s]+$/, '')
  if (!propre) return null
  if (propre.length > 300) {
    toast('Trop long pour un souvenir : une phrase de 300 caractères au plus.', 'danger')
    return null
  }
  const souvenirs = Object.values(s.souvenirs)
  const deja = doublon(propre, souvenirs)
  if (deja) {
    toast(`Déjà dans la mémoire : ${deja.texte}`)
    return deja
  }
  const conv = o.conversationId ? s.conversations[o.conversationId] : undefined
  const sv = creerSouvenir(propre, devinerCategorie(propre), souvenirs, {
    auteur: 'utilisateur',
    ctx: { conversationId: conv?.id, messageId: o.messageId, titre: conv?.title },
  })
  if (!o.messageId) delete sv.ecritDans // pas dans l'historique : il va aussi dans le bloc de cette conversation
  s.ajouterSouvenir(sv)
  const sensible = donneeSensible(propre)
  toast(`Retenu : ${sv.texte}${sensible ? ` (${sensible} : gardé sur cet ordinateur, à votre demande)` : ''}`, 'success')
  return sv
}

/**
 * Changements de la mémoire annulés (ou rétablis) depuis une carte « Retenu » de la conversation, pas encore signalés au
 * modèle : la note part avec le prochain message de l'utilisateur (Message.noteMemoire).
 */
function noteMemoirePendante(convId: string): string {
  const conv = useStore.getState().conversations[convId]
  const effets: EffetMemoire[] = []
  for (const m of conv?.messages ?? [])
    for (const t of m.toolCalls ?? []) {
      const e = t.memoire
      if (!e || !!e.annule === !!e.signale) continue
      effets.push(e)
      useStore.getState().patchToolCall(convId, m.id, t.id, { memoire: { ...e, signale: !!e.annule } })
    }
  return noteAnnulations(effets)
}

// ---------- Projets ----------
/** Jetons estimés d'un texte (mêmes règles que le reste de Lumen). */
export const textTokens = (s: string) => tokensOf(s)

/** Projet de la conversation ; sans conversation, celui dont la page est ouverte (le 1er message y crée la conversation). */
function projectOf(conv: Conversation | undefined): Project | undefined {
  const s = useStore.getState()
  const id = conv ? conv.projectId : s.view === 'project' ? s.activeProjectId : null
  return id ? s.projects[id] : undefined
}

// ---------- Préchauffage ----------
let warmedKey = '' // dernier préchauffage terminé
let warmingKey = '' // préchauffage en cours

/**
 * Préchauffage pendant la saisie : le moteur charge le modèle et lit dès maintenant consignes, outils et historique du mode
 * qui sera utilisé (celui que l'envoi activera tout seul compris). Le message parti, seule la question reste à lire.
 * Mesuré sur Qwen3.8 27B (Mac M5) : 1er message en mode Agent 34 s → 0,8 s si la saisie a laissé le temps de tout lire ;
 * envoyé plus tôt, le préchauffage est interrompu et ce qu'il a déjà lu reste acquis.
 */
export async function prewarm(text: string, o: { ouverture?: boolean } = {}) {
  const s = useStore.getState()
  const model = s.selectedModel
  const info = s.runtime.models.find((m) => m.name === model)
  const conv = s.activeId ? s.conversations[s.activeId] : undefined
  if (!model || !info || (!text.trim() && !o.ouverture) || (conv && s.streaming[conv.id])) return
  if (estCommandeRetiens(text)) return // « /retiens … » ne part pas au modèle
  if (isApiModel(model)) return // modèle en ligne : un préchauffage serait facturé
  // Mêmes modes que ceux qu'activera l'envoi (autoEnableTools)
  const auto = s.autoTools && supportsTools(info)
  const lab = s.labMode || (auto && wantsLab(text))
  const agent = s.agentMode || (auto && wantsHostAction(text, s.labMode && useLabScreen.getState().open) && !wantsLab(text))
  const web = s.webSearch || (auto && wantsWeb(text))
  const want = { agent, web, lab, calc: agent || web || !!conv?.calcul || wantsCalc(text, nomsFichiers(s.draft.attachments)), joint: aUnJoint(conv?.messages, s.draft.attachments) }
  const setup = await promptSetup(model, info, want, conv)
  // Un nouveau message vide à la fin : le moteur garde un point de reprise juste avant lui, là où arrivera la question
  // Avec les repères de chaque message (setup.context) : le préchauffage lit exactement le début de la vraie requête
  // Notes de réflexion des réponses comprises (moteurs locaux : ici toujours, un modèle en ligne n'est pas préchauffé)
  // Le même historique que la requête (allégé, compacté ou coupé quand la mémoire est pleine : lib/requete.ts)
  const messages: ApiMessage[] = [
    ...historiquePrevu({
      messages: conv?.messages ?? [], system: setup.system, vision: supportsVision(info), summary: conv?.summary, context: setup.context, pensees: true,
      tools: setup.tools, budget: setup.numCtx * (1 - ANSWER_RESERVE), coupee: !!conv && conv.overflow === 'trim' && dejaCoupee(conv.messages),
    }),
    { role: 'user', content: '' },
  ]
  const settings = s.settingsFor(model)
  const key = JSON.stringify([model, messages, setup.tools.map((t) => t.function.name), setup.numCtx])
  const loaded = useStore.getState().runtime.running.some((r) => r.name === model)
  // Déjà en cours, ou déjà lu et le modèle est toujours chargé
  if (key === warmingKey || (key === warmedKey && loaded)) return
  warmingKey = key
  // Même choix de réflexion que l'envoi : sur certains modèles, il change le début du prompt
  const think = thinkPour(niveauAEnvoyer(model, { content: text, attachments: s.draft.attachments }))
  const ok = await ollama.prewarm({
    model,
    messages,
    options: { num_ctx: setup.numCtx },
    ...(supportsThinking(info) ? { think } : {}),
    ...(settings.keepLoaded ? { keep_alive: -1 } : {}),
    ...(setup.tools.length ? { tools: setup.tools } : {}),
  })
  if (warmingKey === key) warmingKey = ''
  if (ok) warmedKey = key // interrompu ou en erreur : sera refait à la prochaine frappe
}

/**
 * Lumen s'ouvre (la page devient visible pour la première fois, ou l'application de bureau ramène sa fenêtre : évènement
 * « lumen:ouverture ») : le moteur démarre et charge le modèle choisi, consignes et conversation ouverte déjà lues, pour
 * que le premier message parte tout de suite. Réglage store.autoStart (« Préparer le modèle dès l'ouverture de Lumen »,
 * activé par défaut). Rien si un modèle est déjà en mémoire (jamais deux à la fois), si le modèle choisi est sur le PC
 * distant ou n'est pas installé, ou s'il est trop lourd pour cette machine. Il se décharge ensuite comme d'habitude
 * (30 min sans servir, sauf « Toujours prêt »).
 */
export async function preparerALOuverture() {
  const s = useStore.getState()
  if (!s.autoStart || s.runtime.connected !== true || s.runtime.running.length) return
  const info = s.runtime.models.find((m) => m.name === s.selectedModel)
  if (!info || isRemoteModel(info.name) || !isChatModel(info)) return
  try {
    if (fitOf(memoryGB(info), await fetchHardware()) === 'lourd') return
  } catch {
    return
  }
  await prewarm('', { ouverture: true })
}

async function runGeneration(convId: string, signal: AbortSignal, opts?: { think?: boolean }, memoireFigee?: Souvenir[]): Promise<{ msgId: string; calls: ToolCall[]; outils: boolean; precoces?: Map<number, Promise<ToolResult>> }> {
  const s = useStore.getState()
  const model = s.selectedModel
  const info = s.runtime.models.find((m) => m.name === model)
  const settings = s.settingsFor(model)
  const conv = s.conversations[convId]
  const vision = supportsVision(info)
  // Les relances cachées de Lumen ne sont pas des demandes de l'utilisateur
  const lastUser = conv.messages.findLast((m) => m.role === 'user' && !m.relance)
  // La demande en cours : un message écrit pendant le travail ne la remplace pas (mêmes consignes, cache du moteur intact)
  const task = lastUser?.midTurn ? (conv.messages.findLast((m) => m.role === 'user' && !m.midTurn && !m.relance) ?? lastUser) : lastUser
  const prev = conv.messages[conv.messages.length - 1]
  // Étape de l'agent : après un résultat d'outil, ou après une relance cachée (annonce sans action)
  const isStep = prev?.role === 'assistant' || !!prev?.relance
  // Code (lib/verification.ts) : d'après la demande, ses fichiers, ou la réponse précédente qui contenait du code (« ajoute
  // une commande !ban ») ; réflexion au moins moyenne et réglages d'échantillonnage du code
  const iTask = task ? conv.messages.indexOf(task) : -1
  const avant = iTask > 0 ? conv.messages.slice(0, iTask).findLast((m) => m.role === 'assistant' && m.content.trim()) : undefined
  const code = !!task && demandeDeCode(task.content, { fichiers: nomsFichiers(task.attachments), precedentAvecCode: contientDuCode(avant?.content) })
  const echantillonnage = echantillonnagePour(settings, s.defaultsFor(model), code)
  // Réflexion, comme un humain (reflexion.ts, niveauEtape) : la réponse au message reçu réfléchit selon sa difficulté (« t'en
  // es où ? » écrit pendant le travail : vite) ; les étapes suivantes de l'agent partent d'une réflexion rapide, suivent ce
  // que demande le modèle et montent d'un cran après un échec. Le réglage de l'utilisateur (jamais, toujours, ou un niveau
  // choisi à la main) et la voix (opts.think) passent avant
  const mode = opts?.think === false ? 'off' : opts?.think === true ? 'on' : thinkModeOf(settings.think)
  const premier = niveauSelonMode(mode, plusHaut(jugerMessage(isStep ? task : lastUser).niveau, code ? 'poussee' : 'aucune'))
  const etape = niveauEtape(mode, premier, isStep ? pasDuTour(conv.messages) : { etape: 0 })
  const niveau: NiveauReflexion = etape.niveau
  const think = thinkPour(niveau, isApiModel(model))
  const enReflexion = supportsThinking(info) && niveau !== 'aucune'
  // Aucun plafond de réflexion, pour aucun modèle (petits comme géants) : il réfléchit autant qu'il veut, seulement borné
  // par le contexte du moteur. Avec 0, ni `seuil` ni lumen_reflexion ne partent (plus bas). Pour réactiver un plafond :
  // enReflexion ? BUDGET_REFLEXION[niveau] : 0 (lib/reflexion.ts)
  const plafond: number = 0
  // Moteurs locaux : les notes de réflexion des réponses passées repartent avec elles (lib/brouillon.ts)
  const pensees = !isApiModel(model)
  if (!vision && lastUser?.attachments?.some((a) => a.kind === 'image') && prev?.role === 'user')
    toast("Ce modèle ne lit pas les images : elles ne lui sont pas envoyées.", 'danger')

  // Demande de calcul d'une conversation commencée avant l'outil « Calculer » (régénérée) : il y est proposé désormais
  if (task && !conv.calcul && wantsCalc(task.content, nomsFichiers(task.attachments))) s.updateConversation(convId, { calcul: true })
  const calc = s.agentMode || s.webSearch || !!useStore.getState().conversations[convId]?.calcul
  const setup = await promptSetup(model, info, { agent: s.agentMode, web: s.webSearch, lab: s.labMode, calc, joint: aUnJoint(conv.messages) }, conv, (e) =>
    toast(`Mode agent indisponible : ${e.message}`, 'danger'),
  memoireFigee)
  const { tools, context } = setup
  let numCtx = setup.numCtx
  const system = setup.system
  // Mode Agent ou Labo : une réponse qui annonce une action sans la faire sera relancée (generate)
  const outils = (s.agentMode || s.labMode) && supportsTools(info)

  const assistant: Message = {
    id: uid(), role: 'assistant', content: '', model, createdAt: Date.now(), streaming: true,
    ...(isStep ? { agentStep: true } : {}),
    // Niveau demandé (et pourquoi, pour une étape de l'agent), affiché en tête de la réflexion
    ...(enReflexion ? { reflexion: niveau, ...(etape.raison ? { raisonReflexion: etape.raison } : {}) } : {}),
  }
  s.appendMessage(convId, assistant)
  const patch = (p: Partial<Message>) => useStore.getState().patchMessage(convId, assistant.id, p)

  // ---------- Passage de relais entre modèles / mémoire trop pleine ----------
  let summary = conv.summary
  let marked = false // un repère (relais, résumé, fin seule) est déjà posé sur ce message
  // Passage de relais : sa note est jointe au message de l'utilisateur (lib/historique.ts), jamais aux consignes (elle
  // n'aurait été envoyée qu'avec cette requête : l'étape et le message suivants auraient tout relu)
  let relais: { id: string; de: string; resume: boolean } | undefined
  if (!isStep) {
    const prevModel = [...conv.messages].reverse().find((m) => m.role === 'assistant' && m.model)?.model
    // Même modèle sous son ancien nom (conversation commencée avant le passage au moteur) : pas un passage de relais
    const handoff = !!prevModel && !sameModel(prevModel, model, s.runtime.models)
    const lastUserIdx = conv.messages.length - 1 // le message de l'utilisateur qu'on traite
    const start = summary ? conv.messages.findIndex((m) => m.id === summary!.uptoId) + 1 : 0
    // Consignes et définitions d'outils comptent aussi : avec l'agent, elles prennent à elles seules une bonne part de la mémoire.
    const fixed = tokensOf(system) + (tools.length ? tokensOf(JSON.stringify(tools)) : 0)
    // Les derniers échanges restent mot pour mot (la moitié de la place laissée à l'historique) : seul ce qui précède est
    // résumé. Avant, tout sauf le dernier message partait au résumé, et le modèle « oubliait » ce qu'il venait de dire
    const garde = tailStart(conv.messages, Math.max(0, start), Math.max(0, (numCtx * 0.7 - fixed) * 0.5))
    const older = conv.messages.slice(Math.max(0, start), Math.min(garde, lastUserIdx))
    const tooLong = fixed + estimateTokens(conv.messages.slice(Math.max(0, start)), summary?.text) > numCtx * 0.7
    // « Continuer » choisi pour cette conversation (mémoire pleine) : pas de résumé, seule la fin est envoyée
    const wantSummary = older.length >= 2 && ((handoff && s.handoffMode === 'summary') || (tooLong && conv.overflow !== 'trim'))
    if (wantSummary) {
      patch({ phase: 'summarizing' })
      try {
        // Même mémoire que la réponse qui suit : le moteur garde le même contexte
        const text = await summarize(older, summary?.text, model, info, numCtx, signal)
        if (text) {
          summary = { text, uptoId: older[older.length - 1].id, model, count: (summary?.count ?? 0) + older.length }
          useStore.getState().updateConversation(convId, { summary })
        }
      } catch (e) {
        if ((e as Error).name === 'AbortError') {
          patch({ phase: undefined, streaming: false, stopped: true })
          return { msgId: assistant.id, calls: [], outils }
        }
        toast(`Résumé impossible, envoi de l'historique complet : ${(e as Error).message}`, 'danger')
      }
      patch({ phase: undefined })
    }
    const summarized = !!summary && conv.messages.some((m) => m.id === summary!.uptoId)
    if (handoff || wantSummary) {
      patch({ context: { from: handoff ? prevModel : undefined, mode: summarized ? 'summary' : 'full', count: lastUserIdx } })
      marked = true
    }
    if (handoff) relais = { id: conv.messages[lastUserIdx].id, de: prevModel!, resume: summarized }
  }

  // Avant chaque requête (étapes de l'agent comprises) : si l'historique ne laisse pas assez de place pour la réponse,
  // les étapes passées sont allégées. Sans cela, un long fichier écrit par un outil est coupé net au bout de la mémoire.
  // S'il ne tient toujours pas : la conversation est compactée (résumé, étapes de l'agent comprises) ou réduite à sa fin,
  // selon le choix de l'utilisateur, demandé la première fois (carte « Mémoire pleine », voir resolveOverflow).
  let squeeze = 1 // part de la mémoire visée, réduite quand le moteur refuse malgré l'estimation
  const fit = async (): Promise<ApiMessage[] | null> => {
    const budget = numCtx * (1 - ANSWER_RESERVE) * squeeze
    const entrees = { messages: conv.messages, system, vision, summary, context, pensees, tools, budget, relais }
    const lightest = () => historiqueAllege(entrees)
    // Déjà réduite à sa fin (« continuer ») : elle le reste, par paliers fixes (voir finSeule)
    if (conv.overflow === 'trim' && dejaCoupee(conv.messages)) return finSeule(entrees)
    let h = lightest()
    if (estimateRequest(h, tools) <= budget) return h
    const choice = useStore.getState().conversations[convId]?.overflow
    if (!choice) return null
    if (choice === 'compact') {
      const msgs = conv.messages
      const start = summary ? msgs.findIndex((m) => m.id === summary!.uptoId) + 1 : 0
      // La fin gardée telle quelle : une part de ce qui reste après consignes, outils et résumé à venir (≈ 1 000 jetons)
      const fixed = tokensOf(system) + (tools.length ? tokensOf(JSON.stringify(tools)) : 0)
      const cut = tailStart(msgs, start, Math.max(0, (budget - fixed - 1000) * 0.6))
      if (cut > start) {
        patch({ phase: 'summarizing' })
        try {
          const text = await summarize(msgs.slice(start, cut), summary?.text, model, info, numCtx, signal)
          if (text) {
            summary = { text, uptoId: msgs[cut - 1].id, model, count: (summary?.count ?? 0) + (cut - start) }
            useStore.getState().updateConversation(convId, { summary })
            // Le relais reste dit (sa note se lit sur ce repère aux tours suivants)
            if (relais) relais = { ...relais, resume: true }
            patch({ context: { ...(relais ? { from: relais.de } : {}), mode: 'summary', count: summary.count } })
            marked = true
          }
        } catch (e) {
          if ((e as Error).name === 'AbortError') throw e
          learnCtx(model, ctxFromError(e) ?? 0)
          toast(`Résumé impossible, seule la fin de la conversation est envoyée : ${(e as Error).message}`, 'danger')
        }
        patch({ phase: undefined })
        h = historiqueAllege({ ...entrees, summary, relais })
        if (estimateRequest(h, tools) <= budget) return h
      }
    }
    if (!marked && !dejaCoupee(conv.messages)) {
      patch({ context: { mode: 'trim', count: 0 } })
      marked = true
    }
    return finSeule({ ...entrees, summary, relais })
  }
  let history: ApiMessage[] = []
  const native: ApiToolCall[] = []
  // Lectures lancées dès que leur appel est complet dans le flux (le pont envoie chaque appel fini, agent/strata.ts) :
  // le modèle écrit peut-être encore les suivants. Seulement tant que tous les appels d'avant en sont aussi (lecture
  // sans validation : sinon l'ordre compte, executeTools s'en charge). Reprises par executeTools, par position ;
  // ignorées si la réponse est refaite (restart) ou si les appels ne partent pas.
  const precoces = new Map<number, Promise<ToolResult>>()
  let suitePrecoce: Promise<void> = Promise.resolve()
  let tentative = 0
  const lancerPrecoces = (debut: number) => {
    const t = tentative
    suitePrecoce = suitePrecoce.then(async () => {
      for (let k = debut; k < native.length; k++) {
        if (t !== tentative || signal.aborted || precoces.size !== k) return
        const call = { name: native[k].function.name, args: corrigerChoix(native[k].function.name, native[k].function.arguments ?? {}) }
        if (MEMOIRE_TOOL_NAMES.has(call.name)) return
        const pont = await agentInfo().catch(() => null)
        if (!pont) return
        const st = useStore.getState()
        const cwd = dossierDe(st.conversations[convId]) || st.agentCwd || pont.home
        const mode = await modeOutil(convId, call, cwd, pont.home, pont.sorties)
        if (typeof mode === 'string' || !mode.parallele || t !== tentative || signal.aborted) return
        const r = executerOutil(call, cwd, { convId })
        r.catch(() => {}) // son erreur est lue par executeTools ; une lecture jamais reprise ne doit pas en laisser
        precoces.set(k, r)
      }
    })
  }
  let content = ''
  let thinking = ''
  let thinkStart: number | null = null
  let thinkEnd: number | null = null
  let stats: Stats | undefined
  let cutByLength = false // réponse arrêtée au bout de la mémoire
  let raf = 0
  const flushNow = () => {
    raf = 0
    patch({ content, thinking: thinking || undefined })
  }
  // Le texte reçu passe dans le store une fois par image. Onglet caché, les images s'arrêtent : il y passe alors 4 fois
  // par seconde (minuterie, numéro négatif), pour que l'écriture faite à la fermeture de l'onglet ait toute la réponse.
  const programmer = () => {
    if (raf > 0 && document.hidden) annuler()
    if (!raf) raf = document.hidden ? -window.setTimeout(flushNow, 250) : requestAnimationFrame(flushNow)
  }
  const annuler = () => {
    if (raf < 0) clearTimeout(-raf)
    else cancelAnimationFrame(raf)
    raf = 0
  }
  const thinkingSeconds = () =>
    thinkStart === null ? undefined : ((thinkEnd ?? performance.now()) - thinkStart) / 1000

  // Tête MTP du modèle, s'il en a une (Qwen3.8 par exemple) : génération environ 2 fois plus rapide
  const draft = await draftOptions(model)
  const options = (): ChatOptions => ({
    temperature: echantillonnage.temperature,
    top_p: echantillonnage.top_p,
    ...(echantillonnage.top_k !== undefined ? { top_k: echantillonnage.top_k } : {}),
    repeat_penalty: settings.repeat_penalty,
    num_ctx: numCtx,
    ...draft,
  })
  // ---------- Réflexion coupée : plafond de l'étape, ou « Répondre directement »
  // Le moteur de Lumen referme lui-même la réflexion au plafond (lumen_reflexion) ou à la demande (ollama.conclure) : le
  // modèle écrit sa réponse à la suite, dans la même génération, son brouillon en tête. Un moteur qui ne sait pas le faire
  // (Strata, PC distant d'une ancienne version…) est coupé ici, un peu au-delà du plafond (`seuil`, estimé en jetons) ou
  // au clic, et la réponse est demandée à part avec le brouillon (noteBrouillon, voir `reprendre`).
  const local = !isApiModel(model)
  const seuil = plafond && local ? Math.round(plafond * 1.3) + 256 : 0
  let coupe: 'budget' | 'utilisateur' | null = null // coupée ici : la réponse est à demander à part
  let conclue = false // refermée par le moteur à la demande de l'utilisateur
  let penseeJetons = 0
  let requete: AbortController | null = null
  const request = (messages: ApiMessage[], sansReflexion = false) => {
    // Une requête à la fois, annulable seule (réflexion coupée) ou avec tout le tour (signal : bouton Arrêter)
    const ctl = new AbortController()
    requete = ctl
    const relayer = () => ctl.abort()
    if (signal.aborted) ctl.abort()
    else signal.addEventListener('abort', relayer)
    return ollama.chat(
      {
        model,
        messages,
        options: options(),
        ...(supportsThinking(info) ? { think: sansReflexion ? false : think } : {}),
        ...(settings.keepLoaded ? { keep_alive: -1 } : {}),
        ...(tools.length ? { tools } : {}),
        ...(plafond && local && !sansReflexion ? { lumen_reflexion: { max: plafond, fin: FIN_REFLEXION_BUDGET } } : {}),
      },
      (c) => {
        const t = c.message?.thinking
        const d = c.message?.content
        if (c.message?.tool_calls?.length) {
          const debut = native.length
          native.push(...c.message.tool_calls)
          if (tools.length) lancerPrecoces(debut)
        }
        if (t) {
          thinkStart ??= performance.now()
          thinking += t
          if (seuil && !content && !coupe) {
            penseeJetons += tokensOf(t)
            if (penseeJetons > seuil) {
              coupe = 'budget'
              ctl.abort()
            }
          }
        }
        if (d) {
          if (thinkStart !== null && thinkEnd === null) thinkEnd = performance.now()
          content += d
        }
        if (c.done) {
          cutByLength = c.done_reason === 'length'
          const evalCount = c.eval_count ?? 0
          stats = {
            evalCount,
            promptCount: c.prompt_eval_count ?? 0,
            tps: evalCount && c.eval_duration ? evalCount / (c.eval_duration / 1e9) : 0,
            seconds: (c.total_duration ?? 0) / 1e9,
            loadSeconds: (c.load_duration ?? 0) / 1e9,
            ctx: numCtx,
          }
        }
        programmer()
      },
      ctl.signal,
    ).finally(() => signal.removeEventListener('abort', relayer))
  }

  // « Répondre directement » (answerWithoutThinking) pendant que cette réponse réfléchit
  const conclure = async () => {
    if (thinkStart === null || thinkEnd !== null || content || coupe || conclue) return
    conclue = true
    patch({ reflexionCoupee: 'utilisateur' })
    if (local && (await ollama.conclure(model, FIN_REFLEXION_UTILISATEUR))) return
    conclue = false
    if (thinkEnd !== null || content || coupe || signal.aborted) {
      if (!coupe) patch({ reflexionCoupee: undefined }) // finie d'elle-même entre-temps
      return
    }
    coupe = 'utilisateur'
    requete?.abort()
  }
  conclusions.set(convId, conclure)
  // Réflexion coupée ici : la réponse est demandée à part, sans réflexion, avec le brouillon dans un dernier message.
  // Tout ce qui précède est identique à la requête coupée : le moteur reprend son cache et ne lit que la note.
  const reprendre = async (base: ApiMessage[]) => {
    const raison = coupe!
    coupe = null
    thinkEnd ??= performance.now()
    patch({ thinking: thinking || undefined, reflexionCoupee: raison })
    await request([...base, { role: 'user', content: noteBrouillon(thinking, raison) }], true)
  }

  const restart = () => {
    annuler()
    content = ''
    thinking = ''
    native.length = 0
    tentative++
    precoces.clear()
    thinkStart = thinkEnd = null
    stats = undefined
    cutByLength = false
    penseeJetons = 0
    patch({ content: '', thinking: undefined })
  }

  try {
    for (let attempt = 0; ; attempt++) {
      const fitted = await fit()
      if (!fitted) {
        // Mémoire pleine, première fois dans cette conversation : l'utilisateur choisit (compacter ou continuer)
        annuler()
        patch({ content: '', thinking: undefined, streaming: false, phase: undefined, overflow: { ctx: numCtx } })
        return { msgId: assistant.id, calls: [], outils }
      }
      history = fitted
      try {
        await request(history)
      } catch (e) {
        // Réflexion coupée ici (plafond, « Répondre directement ») : la réponse s'écrit à partir du brouillon
        if (coupe && !signal.aborted && (e as Error).name === 'AbortError') {
          await reprendre(history)
          break
        }
        // Mémoire pleine malgré l'estimation : le moteur dit souvent sa vraie taille ; sinon on vise moins grand.
        const real = ctxFromError(e)
        const full = CTX_REFUSED.test((e as Error)?.message ?? '') || (CUT_TOOL_CALL.test((e as Error)?.message ?? '') && estimateRequest(history, tools) > numCtx * 0.5)
        if (!full || signal.aborted || attempt >= 3) throw e
        if (real && real < numCtx) {
          learnCtx(model, real)
          numCtx = real
        } else squeeze *= 0.7
        restart()
        continue
      }
      // Travail de l'agent coupé au bout de la mémoire (appel d'outil inachevé) : plus de place pour la réponse, et on refait
      if (cutByLength && tools.length && !native.length && attempt < 3 && estimateRequest(history, tools) > numCtx * 0.4) {
        squeeze *= 0.6
        restart()
        continue
      }
      break
    }
    annuler()

    // Appels d'outils natifs, sinon écrits en JSON dans le texte par les modèles qui ne les gèrent pas nativement.
    let calls: ToolCall[] = native.map((tc) => ({
      id: tc.id || uid(),
      name: tc.function.name,
      args: corrigerChoix(tc.function.name, tc.function.arguments ?? {}),
      status: 'pending' as const,
    }))
    if (tools.length && !calls.length) {
      // Conversation sans mode (seuls les outils de la mémoire) : on ne cherche que leurs appels, pas un JSON d'exemple
      const offerts = new Set(tools.map((t) => t.function.name))
      const autres = tools.some((t) => !MEMOIRE_TOOL_NAMES.has(t.function.name))
      const parsed = parseTextToolCalls(content, (n) => (MEMOIRE_TOOL_NAMES.has(n) ? offerts.has(n) : autres && (TOOL_NAMES.has(n) || isDynamicTool(n))))
      if (parsed.calls.length) {
        calls = parsed.calls.map((c) => ({ id: uid(), name: c.name, args: corrigerChoix(c.name, c.args), status: 'pending' as const }))
        content = parsed.cleaned
      }
    }
    // « [réflexion : poussée] » : niveau demandé par le modèle pour l'étape suivante (retiré du texte)
    const demande = demandeDeReflexion(content)
    if (demande.niveau) content = demande.texte
    // Plafond atteint et réflexion refermée par le moteur : sa phrase de fin est dans la réflexion
    const refermee = !conclue && thinking.includes(FIN_REFLEXION_BUDGET.slice(0, 40)) ? 'budget' : undefined
    // Notes compactes de la réflexion (finie normalement ou coupée) : elles repartent avec cette réponse (buildMessages)
    const notes = notesPourReponse(thinking, !isStep)

    // Réponse finale avec du code : vérifiée avant d'être rendue (le message reste « en cours » jusque-là) ; les erreurs
    // trouvées repartent au modèle, qui corrige (2 tours au plus). Pas en conversation vocale (la réponse est déjà lue).
    // Les tours de correction reçoivent la réponse avec ses notes de réflexion : ils gardent les décisions prises
    if (!calls.length && !cutByLength && !voiceActive() && content.includes('```')) {
      patch({ content, thinking: thinking || undefined, thinkingSeconds: thinkingSeconds() })
      await verifierReponse({
        msgId: assistant.id, content, history, model, info, tools, options: options(), keepLoaded: settings.keepLoaded, signal, patch,
        majContenu: (c) => (content = c), notes: pensees ? notes : '',
      })
    }

    patch({
      content,
      thinking: thinking || undefined,
      thinkingSeconds: thinkingSeconds(),
      streaming: false,
      stats,
      ...(calls.length ? { toolCalls: calls } : {}),
      ...(notes ? { notesReflexion: notes } : {}),
      ...(demande.niveau ? { reflexionDemandee: demande.niveau } : {}),
      ...(refermee ? { reflexionCoupee: refermee } : {}),
      ...(!content.trim() && !thinking.trim() && !calls.length ? { error: 'Le modèle a renvoyé une réponse vide.' } : {}),
    })
    if (stats?.tps) useStore.getState().pushTps(stats.tps)
    // Appels natifs (pas lus dans le texte) : les lectures déjà lancées sont à leur place
    await suitePrecoce
    return { msgId: assistant.id, calls, outils, ...(native.length && calls.length === native.length ? { precoces } : {}) }
  } catch (e) {
    annuler()
    const aborted = (e as Error).name === 'AbortError'
    const notes = notesPourReponse(thinking, !isStep)
    patch({
      content,
      thinking: thinking || undefined,
      thinkingSeconds: thinkingSeconds(),
      streaming: false,
      // Arrêtée en pleine réflexion : son brouillon reste dans l'historique (notes), le message suivant le retrouve
      ...(notes ? { notesReflexion: notes } : {}),
      ...(aborted
        ? { stopped: true }
        : {
            error: CTX_REFUSED.test((e as Error).message ?? '')
              ? `Mémoire du modèle pleine (${formatCtx(numCtx)} jetons) : même réduite à sa dernière demande, la conversation ne tient pas. ` +
                'Demandez un fichier plus court, ou continuez dans une nouvelle conversation.'
              : CUT_TOOL_CALL.test((e as Error).message ?? '')
                ? "Le modèle a envoyé une action incomplète (JSON coupé). Reprenez : il la réécrira."
                : (e as Error).message,
          }),
    })
    return { msgId: assistant.id, calls: [], outils }
  } finally {
    if (conclusions.get(convId) === conclure) conclusions.delete(convId)
  }
}
