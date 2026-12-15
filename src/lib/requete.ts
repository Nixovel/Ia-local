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
  agentSystemPrompt, CALC_TOOLS, calcSystemPrompt, consigneAction, JOINT_TOOLS, LAB_TOOLS, labSystemPrompt, PHONE_TOOLS, phoneSystemPrompt, PLAN_TOOLS, TOOLS, turnContext, WEB_TOOLS, webSystemPrompt,
  type AgentInfo,
} from './agent'
import { MEMOIRE_TOOLS } from './memoire'
import { CONSIGNE_CODE, CONSIGNE_HONNETETE } from './verification'
import { tokensOf } from './jetons'
import { buildMessages, clip, type OptionsHistorique } from './historique'

/**
 * calc : outil « Calculer » (run_python) proposé : avec Agent ou Web, ou pour une conversation où un calcul a été demandé.
 * joint : la conversation a un fichier joint à lire avec inspect_file (.apk, .exe, archive, PDF…).
 */
export type Modes = { agent: boolean; web: boolean; lab: boolean; calc: boolean; joint?: boolean }

export const VOICE_PROMPT = [
  "Conversation vocale : tu t'appelles Lumen et ta réponse est lue à voix haute, comme un assistant vocal (à la manière de Jarvis).",
  '- Réponds en phrases courtes et naturelles, à l’oral : en général 1 à 4 phrases, plus seulement si on te le demande.',
  "- Pas de tableau, pas de longue liste, pas d'emoji ni de symbole ; écris les nombres et unités simplement.",
  "- Si du code ou un long contenu est utile, mets-le dans un bloc et annonce-le en une phrase (il s'affiche à l'écran).",
  "- Ce que tu reçois est la transcription de la voix de l'utilisateur : des mots peuvent être mal compris, devine le sens.",
].join('\n')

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

/**
 * Outils de la requête, dans un ordre fixe : les plus communs d'abord (mémoire : presque toutes les conversations ;
 * Calculer et la boîte à outils : avec Agent ou Web), puis ceux des modes, puis les outils fabriqués par l'IA (ils
 * changent quand elle en crée un). Le gabarit écrit la liste des outils EN TÊTE du prompt, avant les consignes : un
 * outil ajouté ne change ainsi le prompt qu'à partir de lui (Recherche Internet activée en cours de route : avant,
 * ses outils se glissaient entre ceux de l'Agent et Calculer).
 */
export function outilsDeLaRequete(e: EntreesPrompt): OutilApi[] {
  const { agent, web, lab, calc, joint } = e.modes
  // AppleScript n'existe que sur macOS : inutile de le proposer au modèle ailleurs
  const platform = agent ? e.pont?.platform : undefined
  const agentTools = TOOLS.filter((t) => t.function.name !== 'applescript' || platform === 'darwin')
  const boite = agent || web
  return [
    ...(e.memoire?.outils ? MEMOIRE_TOOLS : []),
    ...(calc ? CALC_TOOLS : []),
    // Méta-outils (fabriquer / lister / retirer), disponibles dès qu'Agent ou Web est actif
    ...(boite ? e.boite.meta : []),
    ...(agent ? agentTools : []),
    // Vrai téléphone branché en USB : seulement si adb est installé (fixe pour une machine, branché ou non)
    ...(agent && e.pont?.telephone ? PHONE_TOOLS : []),
    ...(web ? WEB_TOOLS : []),
    ...(lab ? LAB_TOOLS : []),
    // Plan des tâches longues (Agent ou Labo) : avant les outils perso, qu'un outil installé en route ne le décale pas
    ...(agent || lab ? PLAN_TOOLS : []),
    ...(boite ? e.boite.perso : []),
    // En dernier : un fichier joint en cours de route ne change pas les outils d'avant
    ...(joint ? JOINT_TOOLS : []),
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
  if (agent && e.pont?.telephone) joindre(phoneSystemPrompt())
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
  joindre(CONSIGNE_CODE, CONSIGNE_HONNETETE)
  // Mémoire de l'utilisateur (lib/memoire.ts) : juste après les consignes fixes, toujours à la même place, texte identique
  // tant que la mémoire ne change pas, ses souvenirs à la fin. Ce qui suit (voix, projet, résumé) peut changer sans la
  // faire relire. Tout ce qui précède les souvenirs ne dépend que des modes : le même pour toutes les conversations.
  if (e.memoire) joindre(e.memoire.texte)
  if (e.voix) joindre(VOICE_PROMPT)
  return system
}

/**
 * Consignes, outils et repères d'une requête (réponse comme préchauffage : ils doivent envoyer le même début de prompt).
 * `projet` : consignes et documents du projet de la conversation ; `cwd` : dossier de travail actuel (mode Agent), pour
 * les messages envoyés avant cette version (sans Message.dossier). Ce qui dépend d'une demande (image, relais) est joint
 * à son message (lib/historique.ts), jamais aux consignes : elles restent les mêmes d'un message à l'autre.
 */
export function preparerPrompt(
  e: EntreesPrompt,
  o: { projet?: string; cwd?: string } = {},
): { system: string; tools: OutilApi[]; context: ((quand: Date, dossier?: string) => string) | null } {
  const { agent, web, calc } = e.modes
  const tools = outilsDeLaRequete(e)
  let system = consignesDeLaRequete(e)
  // Projet : ses consignes et ses documents, dans chaque conversation qui lui appartient
  if (o.projet) system = [system.trim(), o.projet].filter(Boolean).join('\n\n')
  // Date et dossier de travail : avec chaque message de l'utilisateur (son heure d'envoi, son dossier d'alors), pas dans
  // les consignes (voir turnContext). Avec « Calculer » aussi : « combien de jours avant Noël ? » demande la date du jour
  const home = e.pont?.home
  const dossierDe = (dossier?: string) => (dossier === undefined ? o.cwd : dossier || home || o.cwd)
  const context = agent || web || calc ? (quand: Date, dossier?: string) => turnContext(agent ? dossierDe(dossier) : undefined, quand) : null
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
    for (const a of m.attachments ?? []) tokens += a.kind === 'file' ? tokensOf(a.text ?? a.fiche ?? '') : 800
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
 * Écart entre deux paliers, en part de la place laissée à l'historique (budget moins consignes et outils) : l'allègement
 * et la fin seule ne bougent que par blocs de cette taille.
 * Le moteur ne reprend qu'aux frontières qu'il a gardées (fin des consignes, début des derniers messages) : un message
 * réécrit au milieu de l'historique lui fait tout relire depuis les consignes. Mieux vaut donc alléger ou oublier un
 * gros bloc de temps en temps qu'un peu à chaque étape.
 */
export const PALIER = 0.4

/**
 * Paliers fixes : chaque palier commence au premier indice où au moins `pas` jetons de `tailles` se sont accumulés depuis
 * le précédent. Ils ne dépendent que de ce qui les précède, donc ne bougent pas quand la conversation s'allonge (seule la
 * fin change). Avant, un palier tombait à chaque multiple de `pas` compté depuis le début : un message plus gros qu'un
 * bloc (fichier lu, page web, fichier écrit) en faisait deux de suite, et l'historique bougeait deux étapes de suite
 * (scripts/test-prefixe.mjs, séance « bot » : 4 relectures de moins sur 40 étapes).
 */
export function paliers(tailles: number[], pas: number, debut = 0): number[] {
  const out: number[] = []
  let depuis = 0
  for (let i = Math.max(0, debut); i < tailles.length; i++) {
    if (depuis >= pas) {
      out.push(i)
      depuis = 0
    }
    depuis += tailles[i]
  }
  return out
}

/**
 * « Continuer » quand la mémoire est pleine : seule la fin de l'historique qui tient est envoyée, les plus anciens messages
 * sont oubliés. Une demande de l'utilisateur reste en tête (la dernière, remise si besoin : certains gabarits, dont celui
 * de Qwen, l'exigent) ; en dernier recours, les très longs contenus sont raccourcis.
 * La coupe se fait à un palier fixe (le plus proche du début qui fait tenir le reste) : elle ne bouge que quand la
 * conversation a grandi d'un bloc (PALIER de la place de l'historique). Avant, un groupe de plus était oublié à chaque
 * étape : le début de l'historique changeait à chaque requête et le moteur relisait tout (12 étapes sur 14 mesurées,
 * scripts/test-prefixe.mjs). Voir finSeule : la fin gardée l'est telle quelle, sans allègement qui bougerait aussi.
 */
export function trimToFit(history: ApiMessage[], tools: unknown[], budget: number): ApiMessage[] {
  const head = history[0]?.role === 'system' ? history[0].content : ''
  const tout = head ? history.slice(1) : history.slice()
  const ask = tout.findLast((m) => m.role === 'user' && m.content.trim() !== '')
  const note: ApiMessage = {
    role: 'system',
    content: [head, '[Mémoire pleine : les plus anciens messages de cette conversation ne te sont plus envoyés. Continue à partir de ce qui suit.]']
      .filter(Boolean)
      .join('\n\n'),
  }
  const size = (r: ApiMessage[]) => estimateRequest([note, ...r], tools)
  // Par groupes : un appel d'outil ne se sépare jamais de ses résultats (un résultat seul n'aurait plus de sens)
  const groups: ApiMessage[][] = []
  for (const m of tout) {
    if (m.role === 'tool' && groups.length) groups[groups.length - 1].push(m)
    else groups.push([m])
  }
  const depuis = (k: number) => {
    let rest = groups.slice(k).flat()
    if (rest[0]?.role !== 'user') {
      const i = rest.findIndex((m) => m.role === 'user')
      if (i > 0) rest = rest.slice(i)
      else if (ask) rest = [ask, ...rest]
    }
    return rest
  }
  const place = budget - size([])
  const pas = Math.max(300, Math.floor(place * PALIER))
  const coupes = [0, ...paliers(groups.map((g) => estimateRequest(g, [])), pas)]
  // Avec la place d'un bloc devant elle si possible : sinon la coupe suivante viendrait dès l'étape d'après
  const palier = coupes.find((k) => size(depuis(k)) + pas <= budget) ?? coupes.find((k) => size(depuis(k)) <= budget)
  let k = palier ?? 0
  // Aucun palier ne suffit (un dernier bloc énorme) : on retire au début jusqu'à tenir, comme avant
  if (palier === undefined) while (k < groups.length - 1 && size(depuis(k)) > budget) k++
  let rest = depuis(k)
  if (size(rest) > budget) {
    const max = Math.max(1500, Math.floor((budget * 3) / Math.max(1, rest.length)))
    rest = rest.map((m) => (m.content.length > max ? { ...m, content: clip(m.content, max) } : m))
  }
  return [note, ...rest]
}

/**
 * Historique de la requête, allégé juste assez pour tenir dans `budget` jetons (voir buildMessages, `compact`) ; peut
 * encore dépasser (mémoire pleine : résumé ou fin seule, au choix de l'utilisateur).
 * Par gros blocs stables : on allège tout ce qui précède le dernier palier fixe (PALIER de la place, compté depuis le début
 * de la conversation), la partie récente reste entière. Le palier, donc la partie allégée, ne bouge que quand la
 * conversation a grandi d'un bloc : d'une étape à l'autre l'historique se réécrit à l'identique. Avant, l'étape d'avant
 * était allégée à chaque nouvelle étape (notes retirées, sortie raccourcie) et le moteur relisait tout depuis les
 * consignes. Historique plus court qu'un palier : l'allègement d'avant (tout sauf la dernière étape).
 */
export function historiqueAllege(o: {
  messages: Message[]
  system: string
  vision: boolean
  summary?: Conversation['summary']
  context: ((quand: Date, dossier?: string) => string) | null
  pensees: boolean
  tools: unknown[]
  budget: number
  relais?: OptionsHistorique['relais']
}): ApiMessage[] {
  const construire = (lvl: number, limite?: number) =>
    buildMessages(o.messages, o.system, o.vision, o.summary, lvl, o.context, o.pensees, { relais: o.relais, limite })
  let h = construire(0)
  if (estimateRequest(h, o.tools) <= o.budget) return h
  const debut = o.summary ? o.messages.findIndex((m) => m.id === o.summary!.uptoId) + 1 : 0
  const derniere = o.messages.findLastIndex((m) => m.role === 'assistant')
  const place = o.budget - estimateRequest(h.filter((m) => m.role === 'system'), o.tools)
  const pas = Math.max(300, Math.floor(place * PALIER))
  const grille = paliers(o.messages.map((m) => estimateTokens([m])), pas, debut)
  // Niveaux 1 et 2 : jamais la dernière étape ; niveau 3 : tout (la partie récente garde des sorties plus longues).
  // Le niveau se choisit au palier : le plus bas qui laisse après lui la place d'un bloc et demi (la partie récente
  // entière, jusqu'au palier suivant, plus la dernière étape). Il ne dépend que de ce
  // qui précède le palier, donc ne change qu'avec lui, et ne redescend jamais (plus de messages à alléger, jamais moins).
  // Si rien ne tient (une dernière étape énorme), c'est le plus allégé de ces historiques qui est rendu.
  if (grille.length) {
    let choisi: [number, number] | undefined
    for (let lvl = 1; lvl <= 3 && !choisi; lvl++) {
      const limite = grille.filter((p) => lvl === 3 || p <= derniere).at(-1)
      if (limite === undefined) continue
      const avant = buildMessages(o.messages.slice(0, limite), o.system, o.vision, o.summary, lvl, o.context, o.pensees, { limite })
      if (estimateRequest(avant, o.tools) + 1.5 * pas <= o.budget || lvl === 3) choisi = [lvl, limite]
    }
    if (choisi) {
      for (let lvl = choisi[0]; lvl <= 3; lvl++) {
        const limite = lvl === choisi[0] ? choisi[1] : grille.filter((p) => lvl === 3 || p <= derniere).at(-1)!
        h = construire(lvl, limite)
        if (estimateRequest(h, o.tools) <= o.budget) return h
      }
      return h
    }
  }
  // Historique plus court qu'un palier (petite mémoire) : tout, sauf la dernière étape, comme avant
  for (let lvl = 1; lvl <= 3; lvl++) {
    h = construire(lvl)
    if (estimateRequest(h, o.tools) <= o.budget) return h
  }
  return h
}

/**
 * « Continuer » (mémoire pleine, choix de l'utilisateur) : la fin de la conversation, entière, à partir d'un palier fixe
 * (trimToFit). Une fois la conversation coupée, elle le reste (`coupee`), même si un historique allégé tiendrait de
 * nouveau : passer de l'un à l'autre changerait les consignes (note « Mémoire pleine ») et tout serait relu.
 */
export function finSeule(o: {
  messages: Message[]
  system: string
  vision: boolean
  summary?: Conversation['summary']
  context: ((quand: Date, dossier?: string) => string) | null
  pensees: boolean
  tools: unknown[]
  budget: number
  relais?: OptionsHistorique['relais']
}): ApiMessage[] {
  return trimToFit(buildMessages(o.messages, o.system, o.vision, o.summary, 0, o.context, o.pensees, { relais: o.relais }), o.tools, o.budget)
}

/** La conversation est déjà réduite à sa fin (repère « trim » de la dernière réponse qui en porte un, voir chat.ts). */
export const dejaCoupee = (msgs: Message[]) => msgs.findLast((m) => m.context)?.context?.mode === 'trim'

/**
 * Historique qu'enverra la prochaine requête (sans résumé ni carte « Mémoire pleine » : ceux-là changent tout de toute
 * façon) : celui du préchauffage. Avant, le préchauffage envoyait l'historique entier, jamais allégé : une conversation
 * passée aux paliers (ou coupée, « continuer ») était relue deux fois à chaque message, pendant la saisie puis à l'envoi.
 */
export function historiquePrevu(o: Parameters<typeof historiqueAllege>[0] & { coupee: boolean }): ApiMessage[] {
  return o.coupee ? finSeule(o) : historiqueAllege(o)
}
