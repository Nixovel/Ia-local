// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Construction des requêtes envoyées au modèle : consignes, outils, historique allégé ou raccourci quand la mémoire
 * déborde (sortie de chat.ts pour être mesurée sans navigateur ni modèle : scripts/test-prefixe.mjs).
 *
 * Règle d'or : le moteur ne relit que ce qui diffère du début de la requête précédente (cache de préfixe, instantanés à
 * chaque frontière de message). Tout ce qui est construit ici doit donc se réécrire À L'IDENTIQUE d'une requête à
 * l'autre, sauf ce qui est vraiment nouveau.
 *
 * Aucune dépendance au navigateur : chat.ts lit les réglages, le pont, la mémoire et le projet, et passe ici des valeurs.
 */
import type { Conversation, Message, Project } from '../store'
import type { ApiMessage, OutilApi } from './ollama'
import {
  agentSystemPrompt, CALC_TOOLS, calcSystemPrompt, consigneAction, LAB_TOOLS, labSystemPrompt, TOOLS, turnContext, WEB_TOOLS, webSystemPrompt,
  type AgentInfo,
} from './agent'
import { MEMOIRE_TOOLS } from './memoire'
import { CONSIGNE_CODE } from './verification'
import { tokensOf } from './jetons'
import { buildMessages, clip } from './historique'

/** calc : outil « Calculer » (run_python) proposé : avec Agent ou Web, ou pour une conversation où un calcul a été demandé. */
export type Modes = { agent: boolean; web: boolean; lab: boolean; calc: boolean }

export const VOICE_PROMPT = [
  "Conversation vocale : tu t'appelles Lumen et ta réponse est lue à voix haute, comme un assistant vocal (à la manière de Jarvis).",
  '- Réponds en phrases courtes et naturelles, à l’oral : en général 1 à 4 phrases, plus seulement si on te le demande.',
  "- Pas de tableau, pas de longue liste, pas d'emoji ni de symbole ; écris les nombres et unités simplement.",
  "- Si du code ou un long contenu est utile, mets-le dans un bloc et annonce-le en une phrase (il s'affiche à l'écran).",
  "- Ce que tu reçois est la transcription de la voix de l'utilisateur : des mots peuvent être mal compris, devine le sens.",
].join('\n')

export const IMAGE_PROMPT = [
  "L'utilisateur veut une image. Tu la crées en dessinant un SVG, que l'interface affiche directement comme une image (téléchargeable en SVG et PNG).",
  "- Réponds par une phrase courte, puis un seul bloc ```svg contenant un SVG complet et autonome : <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 L H\" width=\"L\" height=\"H\"> (512 × 512 par défaut, 1200 × 630 pour une bannière).",
  '- Soigne le rendu : composition centrée et équilibrée, palette harmonieuse, dégradés et ombres douces dans <defs>, formes et chemins précis, fond adapté.',
  "- Pas de script, pas d'image ni de police externes ; le texte éventuel utilise font-family=\"sans-serif\".",
  '- Après le bloc, une ou deux lignes : ce que montre le dessin et des variantes possibles (couleurs, style, format).',
  "Ne dis pas que tu ne peux pas créer d'image : dessine-la.",
].join('\n')

/** Consigne d'une demande d'image (avec le mode Agent : dessiner sans outil). */
export function consigneImage(agent: boolean): string {
  return [
    IMAGE_PROMPT,
    agent ? "Pour dessiner, n'utilise aucun outil : écris le bloc svg dans ta réponse. Seulement si l'utilisateur demande d'enregistrer l'image, écris aussi ce SVG avec write_file." : '',
  ].filter(Boolean).join('\n\n')
}

/** Passage de relais entre modèles : consigne pour le modèle qui reprend la conversation. */
export function noteRelais(ancien: string, resume: boolean): string {
  return (
    `Tu prends le relais dans une conversation commencée avec un autre modèle (${ancien}). ` +
    (resume ? 'Le résumé et les derniers messages ci-dessous' : "Tout l'historique ci-dessous") +
    ' te donnent le contexte : tiens-en compte et garde la continuité (fichiers, décisions, ton).'
  )
}

/**
 * Ce dont dépendent les consignes et les outils d'une requête, lu par chat.ts (réglages du modèle, pont local, outil
 * Calculer, boîte à outils, mémoire, voix). `modes` : ceux qui s'appliquent vraiment (le modèle sait utiliser des
 * outils, le pont répond pour Agent, un Python est là pour Calculer).
 */
export type EntreesPrompt = {
  modes: Modes
  /** Pont local (agentInfo) : dossier personnel, système, processeur ; null s'il est injoignable. */
  pont: AgentInfo | null
  /** Le modèle sait réfléchir (consigne de réflexion d'une étape à l'autre). */
  reflexion: boolean
  /** Le modèle lit les images (consigne de web_view). */
  vision: boolean
  /** Consignes de l'utilisateur pour ce modèle (réglages). */
  consignesUtilisateur: string
  /** Consigne de la fiche du modèle (agent/strata.ts), gardée si rien d'autre n'en donne. */
  ficheSystem?: string
  /** Le Python de « Calculer » tourne dans un vrai bac à sable. */
  calculIsole: boolean
  ville: string
  /** Boîte à outils (Agent ou Web) : méta-outils et outils fabriqués par l'IA, et sa consigne. */
  boite: { meta: OutilApi[]; perso: OutilApi[]; consigne: string }
  /** Bloc de la mémoire de l'utilisateur (lib/memoire.ts), et s'il peut la modifier (ses outils). */
  memoire: { texte: string; outils: boolean } | null
  voix: boolean
}

/** Outils de la requête, dans un ordre fixe. */
export function outilsDeLaRequete(e: EntreesPrompt): OutilApi[] {
  const { agent, web, lab, calc } = e.modes
  // AppleScript n'existe que sur macOS : inutile de le proposer au modèle ailleurs
  const platform = agent ? e.pont?.platform : undefined
  const agentTools = TOOLS.filter((t) => t.function.name !== 'applescript' || platform === 'darwin')
  // Méta-outils (fabriquer / lister / retirer) et outils déjà installés, disponibles dès qu'Agent ou Web est actif.
  const metaTools = agent || web ? [...e.boite.meta, ...e.boite.perso] : []
  // Outils de la mémoire en dernier : ceux des modes gardent leur place
  return [
    ...(agent ? agentTools : []), ...(lab ? LAB_TOOLS : []), ...(web ? WEB_TOOLS : []), ...(calc ? CALC_TOOLS : []), ...metaTools,
    ...(e.memoire?.outils ? MEMOIRE_TOOLS : []),
  ]
}

/** Consignes système de la requête (sans le projet ni ce qui dépend de la demande en cours). */
export function consignesDeLaRequete(e: EntreesPrompt): string {
  const { agent, web, lab, calc } = e.modes
  let system = e.consignesUtilisateur
  if (agent && e.pont) {
    const extra = e.consignesUtilisateur.trim() ? `\n\nConsignes de l'utilisateur :\n${e.consignesUtilisateur.trim()}` : ''
    system = agentSystemPrompt(e.pont) + extra
  }
  const joindre = (...parts: string[]) => (system = [system.trim(), ...parts].filter(Boolean).join('\n\n'))
  // La consigne de web_view dépend de la vision du modèle : capture regardée, ou texte seul (voir webSystemPrompt)
  if (web) joindre(webSystemPrompt(e.ville, e.vision))
  // Labos isolés (Linux, Windows, Android) : l'IA y compile et teste pour de vrai
  if (lab) joindre(labSystemPrompt(e.pont?.arch))
  if (calc) joindre(calcSystemPrompt(e.calculIsole))
  // Boîte à outils : l'IA peut fabriquer et réutiliser ses propres outils (« command » → mode Agent, « web » → Recherche Internet).
  if (agent || web) joindre(e.boite.consigne)
  // Agent et Labo : agir tout de suite au lieu d'annoncer, prendre des initiatives, régler sa réflexion d'une étape à l'autre
  if (agent || lab) joindre(consigneAction(e.reflexion))
  // Code : consigne courte (lib/verification.ts), toujours la même, quelle que soit la demande : le début du prompt reste
  // identique d'un message à l'autre et le moteur garde sa lecture. Sans consigne, le moteur aurait mis celle de la fiche
  // du modèle (agent/strata.ts) : on la garde, en tête
  if (!system.trim() && e.ficheSystem) system = e.ficheSystem
  joindre(CONSIGNE_CODE)
  // Mémoire de l'utilisateur (lib/memoire.ts) : juste après les consignes fixes, toujours à la même place, texte identique
  // tant que la mémoire ne change pas. Ce qui suit (voix, projet, image, relais, résumé) peut changer sans la faire relire.
  if (e.memoire) joindre(e.memoire.texte)
  if (e.voix) joindre(VOICE_PROMPT)
  return system
}

/**
 * Consignes, outils et repères d'une requête (réponse comme préchauffage : ils doivent envoyer le même début de prompt).
 * `projet` : consignes et documents du projet de la conversation ; `ask` : la demande en cours ; `cwd` : dossier de
 * travail (mode Agent).
 */
export function preparerPrompt(
  e: EntreesPrompt,
  o: { projet?: string; ask?: { content: string; images: boolean }; demandeImage?: boolean; cwd?: string } = {},
): { system: string; tools: OutilApi[]; context: ((quand: Date) => string) | null } {
  const { agent, web, calc } = e.modes
  const tools = outilsDeLaRequete(e)
  let system = consignesDeLaRequete(e)
  // Projet : ses consignes et ses documents, dans chaque conversation qui lui appartient
  if (o.projet) system = [system.trim(), o.projet].filter(Boolean).join('\n\n')
  // Demande d'image : Lumen ne génère pas de photo, le modèle dessine en SVG (affiché comme une image dans le fil)
  if (o.demandeImage) system = [system.trim(), consigneImage(agent)].filter(Boolean).join('\n\n')
  // Date et dossier de travail : avec chaque message de l'utilisateur (son heure d'envoi), pas dans les consignes (voir turnContext).
  // Avec « Calculer » aussi : « combien de jours avant Noël ? » demande la date du jour
  const context = agent || web || calc ? (quand: Date) => turnContext(agent ? o.cwd : undefined, quand) : null
  return { system, tools, context }
}

// ---------- Projets
/** Part de la mémoire du modèle laissée aux documents d'un projet : le reste va aux consignes et à la conversation. */
const PROJECT_DOCS_SHARE = 0.4

/** Consignes système d'un projet : son nom, ses consignes, puis ses documents tant qu'ils tiennent dans la mémoire. */
export function projectPrompt(p: Project, numCtx: number): string {
  const parts = [
    [`Cette conversation fait partie du projet « ${p.name} ».`, p.description.trim() ? `Description du projet : ${p.description.trim()}` : '']
      .filter(Boolean)
      .join('\n'),
  ]
  if (p.instructions.trim()) parts.push(`Consignes du projet (à suivre dans toute la conversation) :\n${p.instructions.trim()}`)
  let budget = Math.floor(numCtx * PROJECT_DOCS_SHARE)
  const docs: string[] = []
  const skipped: string[] = []
  for (const f of p.files) {
    if (!f.text) continue
    const head = `<document nom="${f.name.replace(/"/g, "'")}">\n`
    const tail = '\n</document>'
    const cost = tokensOf(f.text) + tokensOf(head + tail)
    if (cost <= budget) {
      docs.push(head + f.text + tail)
      budget -= cost
    } else if (budget > 400) {
      // Le début seulement, au prorata de la place qui reste
      const keep = Math.floor((f.text.length * (budget - tokensOf(head + tail) - 40)) / tokensOf(f.text))
      docs.push(`${head}${f.text.slice(0, Math.max(0, keep))}\n[… suite non lue : la mémoire du modèle est trop petite pour ce document entier]${tail}`)
      budget = 0
    } else skipped.push(f.name)
  }
  if (docs.length)
    parts.push(`Documents du projet (fournis par l'utilisateur : appuie-toi dessus et cite le nom du document quand tu t'en sers) :\n\n${docs.join('\n\n')}`)
  if (skipped.length) parts.push(`Documents du projet non lus, faute de mémoire : ${skipped.join(', ')}.`)
  return parts.join('\n\n')
}

// ---------- Taille et mémoire
/** Mémoire minimale quand le modèle a des outils : consignes de l'agent et définitions des outils pèsent déjà ≈ 3 700 jetons. */
export const TOOLS_MIN_CTX = 16384
/** Part de la mémoire gardée libre pour la réponse : un fichier écrit par un outil (lab_write_file…) passe tout entier dans l'appel. */
export const ANSWER_RESERVE = 0.3

/** Mémoire (contexte) réellement utilisée : jamais moins de 16 K avec des outils, sauf sur les petites machines. */
export function contextFor(numCtx: number, withTools: boolean, contextLength: number | undefined, lowMemory: boolean): number {
  if (!withTools || lowMemory) return numCtx
  return Math.max(numCtx, Math.min(TOOLS_MIN_CTX, contextLength || TOOLS_MIN_CTX))
}

/** Taille estimée de messages enregistrés (~800 jetons par image), notes de réflexion comprises. */
export function estimateTokens(msgs: Message[], summaryText?: string): number {
  let tokens = tokensOf(summaryText ?? '')
  for (const m of msgs) {
    tokens += tokensOf(m.content) + tokensOf(m.notesReflexion ?? '')
    for (const a of m.attachments ?? []) tokens += a.kind === 'file' ? tokensOf(a.text ?? '') : 800
    for (const t of m.toolCalls ?? []) tokens += tokensOf(t.output ?? '') + tokensOf(JSON.stringify(t.args))
  }
  return tokens
}

/** Taille estimée de la requête complète (consignes, définitions d'outils, historique), en jetons. */
export function estimateRequest(history: ApiMessage[], tools: unknown[]): number {
  let tokens = tools.length ? tokensOf(JSON.stringify(tools)) : 0
  for (const m of history)
    tokens += tokensOf(m.content) + tokensOf(m.thinking ?? '') + (m.tool_calls ? tokensOf(JSON.stringify(m.tool_calls)) : 0) + (m.images?.length ?? 0) * 800
  return tokens
}

/**
 * Compaction : début de la fin de conversation gardée telle quelle, ce qui tient dans `room` jetons (au moins le dernier
 * message). Les messages de `start` à ce point sont résumés ; rien à résumer si le résultat ne dépasse pas `start`.
 */
export function tailStart(msgs: Message[], start: number, room: number): number {
  let cut = msgs.length - 1
  let used = estimateTokens(msgs.slice(cut))
  while (cut - 1 > start && used + estimateTokens([msgs[cut - 1]]) <= room) used += estimateTokens([msgs[--cut]])
  return cut
}

/**
 * « Continuer » quand la mémoire est pleine : seule la fin de l'historique qui tient est envoyée, les plus anciens messages
 * sont oubliés. Une demande de l'utilisateur reste en tête (la dernière, remise si besoin : certains gabarits, dont celui
 * de Qwen, l'exigent) ; en dernier recours, les très longs contenus sont raccourcis.
 */
export function trimToFit(history: ApiMessage[], tools: unknown[], budget: number): ApiMessage[] {
  const head = history[0]?.role === 'system' ? history[0].content : ''
  let rest = head ? history.slice(1) : history.slice()
  const ask = rest.findLast((m) => m.role === 'user' && m.content.trim() !== '')
  const note: ApiMessage = {
    role: 'system',
    content: [head, '[Mémoire pleine : les plus anciens messages de cette conversation ne te sont plus envoyés. Continue à partir de ce qui suit.]']
      .filter(Boolean)
      .join('\n\n'),
  }
  const size = (r: ApiMessage[]) => estimateRequest([note, ...r], tools)
  // Par groupes : un appel d'outil ne se sépare jamais de ses résultats (un résultat seul n'aurait plus de sens)
  const groups: ApiMessage[][] = []
  for (const m of rest) {
    if (m.role === 'tool' && groups.length) groups[groups.length - 1].push(m)
    else groups.push([m])
  }
  while (groups.length > 1 && size(groups.flat()) > budget) groups.shift()
  rest = groups.flat()
  if (rest[0]?.role !== 'user') {
    const i = rest.findIndex((m) => m.role === 'user')
    if (i > 0) rest = rest.slice(i)
    else if (ask) rest = [ask, ...rest]
  }
  if (size(rest) > budget) {
    const max = Math.max(1500, Math.floor((budget * 3) / Math.max(1, rest.length)))
    rest = rest.map((m) => (m.content.length > max ? { ...m, content: clip(m.content, max) } : m))
  }
  return [note, ...rest]
}

/**
 * Historique de la requête, allégé juste assez pour tenir dans `budget` jetons (voir buildMessages, `compact`) ; peut
 * encore dépasser (mémoire pleine : résumé ou fin seule, au choix de l'utilisateur).
 */
export function historiqueAllege(o: {
  messages: Message[]
  system: string
  vision: boolean
  summary?: Conversation['summary']
  context: ((quand: Date) => string) | null
  pensees: boolean
  tools: unknown[]
  budget: number
}): ApiMessage[] {
  let h = buildMessages(o.messages, o.system, o.vision, o.summary, 0, o.context, o.pensees)
  for (let lvl = 1; lvl <= 3 && estimateRequest(h, o.tools) > o.budget; lvl++) h = buildMessages(o.messages, o.system, o.vision, o.summary, lvl, o.context, o.pensees)
  return h
}
