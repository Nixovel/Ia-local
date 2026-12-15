// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Compaction des vieux résultats d'outils (mode Agent, longues conversations) : dans les paliers anciens, une longue
 * sortie est remplacée par une ligne courte, faite par des règles, sans appel au modèle (il est lent et occupé) :
 * « [sortie de `pip install …` : réussi, 312 lignes omises] », « [fichier lu : bot.py, 420 lignes ; relis-le si besoin] ».
 *
 * QUAND : seulement aux sauts de palier de requete.ts (historiqueAllege), jamais entre deux. Le moteur ne reprend son
 * cache qu'aux frontières qu'il a gardées (fin des consignes, début des derniers messages) : à un saut de palier, il
 * relit déjà TOUT l'historique depuis la fin des consignes (mesuré : 5 136 jetons repris, la fin des consignes, à chaque
 * saut de scripts/test-prefixe.mjs, quelle que soit la place de la première différence). Compacter à ce moment-là ne
 * coûte donc aucune relecture : la relecture du saut est même plus courte.
 *
 * LE SEUIL, CALCULÉ (Flash-Next, chiffres mesurés : relecture ≈ 55 jetons/s ; écriture 15,6 jetons/s vers 5 000 jetons
 * de contexte, 9 vers 13 500, soit ≈ 5,5 µs de plus par jeton écrit et par jeton de contexte, b) :
 *  - coût d'une compaction = une relecture de l'historique compacté, R jetons : R / 55 s ;
 *  - gain = S jetons de contexte en moins pour toute la suite : S × b par jeton écrit, plus S jetons de moins à
 *    chaque relecture d'un saut suivant.
 *  1. À un saut de palier, la relecture a lieu de toute façon : coût supplémentaire nul (négatif, même : R diminue).
 *     Compacter y est toujours gagnant, d'où : à chaque saut, tout ce qui précède le palier.
 *  2. Avant le premier saut (mémoire pas encore pleine), compacter AJOUTERAIT une relecture. Elle ne se rembourse
 *     qu'après G* = R / (55 × b × S) jetons écrits : en 32 K, au premier palier (≈ 7 000 jetons d'historique), R ≈ 2 000
 *     et S ≈ 5 000 donnent G* ≈ 1 300 jetons écrits, 4 à 5 étapes. Rentable pour une longue séance, perdu pour une
 *     séance qui s'arrête avant : c'est une relecture de plus qu'avant, ce qui est exclu. Le seuil est donc le premier
 *     saut de palier (historique à 70 % de la mémoire, ANSWER_RESERVE).
 *  3. Écart entre deux sauts (PALIER, 40 % de la place) : garder entière une partie récente qui grandit jusqu'à Δ coûte
 *     ≈ b × g × Δ² / 2 (g : jetons écrits par jeton d'historique, ≈ 0,4 pour une étape de ≈ 700 jetons et ≈ 300 écrits) ;
 *     un saut coûte R / 55. L'optimum, Δ* = √(2R / (55 × b × g)), vaut ≈ 7 000 jetons pour R ≈ 3 000 : les 40 % de la
 *     place en 32 K (≈ 7 100). Gardé.
 *  4. Une sortie n'est remplacée que si elle dépasse ce que l'allègement coupait déjà (seuilSortie) : la ligne fait
 *     ≈ 30 à 60 jetons et en économise au moins ≈ 400 à chaque étape qui suit et à chaque relecture.
 * Mesuré par scripts/test-prefixe.mjs (moteur simulé, vrai tokeniseur), séances longues avant / après : moins d'étapes
 * relues (16 → 13 et 6 → 4), moins de jetons lus (−15 % et −36 %), contexte moyen plus court (−12 % et −11 %).
 *
 * CE QUI RESTE ENTIER : les messages de l'utilisateur et les textes de l'assistant (ses décisions) ne passent jamais
 * par ici ; le dernier palier (tout ce qui suit le dernier palier fixe, notes de réflexion comprises) n'est pas
 * compacté ; ni les fichiers écrits par l'agent (contenu et résultat, sauf une version remplacée plus loin par une
 * nouvelle écriture du même fichier : seul le contenu final compte), ni les erreurs encore non résolues, ni les fiches
 * techniques de sites (raccourcies au niveau 2 seulement).
 *
 * STABILITÉ : tout ce qui est décidé ici ne dépend que des messages d'avant le palier (`analyser` les reçoit seuls) :
 * d'une étape à l'autre, tant que le palier ne bouge pas, la partie compactée se réécrit à l'identique.
 *
 * Aucune dépendance au navigateur : testé par scripts/test-compaction.mjs et scripts/test-prefixe.mjs.
 */
import type { Message, ToolCall } from '../store'

/** Outils qui écrivent un fichier : leur contenu (arguments) et leur résultat restent entiers. */
export const OUTILS_ECRITURE = new Set(['write_file', 'lab_write_file', 'edit_file'])
/** Écritures d'un fichier entier : une nouvelle écriture du même fichier remplace la précédente. */
const ECRITURE_ENTIERE = new Set(['write_file', 'lab_write_file'])

/**
 * Taille (caractères) au-delà de laquelle une vieille sortie est remplacée par sa ligne : celle où l'allègement d'avant
 * la coupait déjà (1 500 au niveau 1, 600 au niveau 2, voir historique.ts). Plus courte, elle reste entière : elle tient
 * en quelques lignes et c'est souvent le résultat lui-même (« Bonjour », « Créé : … », un calcul).
 */
export const seuilSortie = (niveau: number) => (niveau >= 2 ? 600 : 1500)
/** Une fiche technique (agent/technique.ts) tient en 300 à 3 000 caractères : gardée entière jusque-là. */
const FICHE_GARDEE = 4000

/** Ce que l'analyse des messages d'avant le palier décide pour leurs appels d'outils. */
export type Garde = {
  /** Appels en erreur corrigés plus loin (même outil, même cible, réussi ensuite) : ils peuvent être compactés. */
  resolues: Set<string>
  /** Écritures d'un fichier refaites plus loin (même fichier) : leur contenu, périmé, n'est plus renvoyé. */
  remplacees: Set<string>
}

const texte = (v: unknown) => (typeof v === 'string' ? v : v === undefined || v === null ? '' : JSON.stringify(v))

/** Ce sur quoi porte un appel : deux appels de même outil et de même cible font la même chose. */
function cible(t: ToolCall): string {
  const a = t.args ?? {}
  const norm = (v: unknown) => texte(v).trim().replace(/\s+/g, ' ')
  switch (t.name) {
    case 'run_command':
      return norm(a.command)
    case 'lab_run':
      return `${norm(a.lab)}|${norm(a.command)}`
    case 'read_file': case 'list_dir': case 'write_file': case 'edit_file':
      return norm(a.path)
    case 'lab_read_file': case 'lab_write_file':
      return `${norm(a.lab)}|${norm(a.path)}`
    case 'web_fetch': case 'web_view':
      return a.vue && a.vue !== 'texte' ? `${norm(a.url)}|${norm(a.vue)}` : norm(a.url)
    case 'web_search':
      return norm(a.query)
    case 'inspect_file':
      return [a.path, a.vue, a.entree, a.chercher, a.debut].map(norm).join('|')
    case 'grep':
      return [a.pattern, a.path, a.glob, a.ignore_case].map(norm).join('|')
    case 'glob':
      return [a.pattern, a.path].map(norm).join('|')
    case 'plan':
      return 'plan'
    default:
      return JSON.stringify(a)
  }
}

/**
 * Analyse des messages d'AVANT le palier (et d'eux seuls : le résultat ne change pas tant que le palier ne bouge pas).
 * Une erreur est résolue si le même outil réussit plus loin sur la même cible (la même commande relancée avec succès,
 * le même fichier enfin écrit…) ; une écriture est remplacée si le même fichier est réécrit plus loin, avec succès.
 */
export function analyser(msgs: Message[]): Garde {
  const appels = msgs.flatMap((m) => (m.role === 'assistant' ? (m.toolCalls ?? []) : []))
  const resolues = new Set<string>()
  const remplacees = new Set<string>()
  // Du plus récent au plus ancien : ce qui a réussi plus loin, par outil et cible
  const reussis = new Set<string>()
  for (let k = appels.length - 1; k >= 0; k--) {
    const t = appels[k]
    const cle = `${t.name}|${cible(t)}`
    if (t.status === 'error' && reussis.has(cle)) resolues.add(t.id)
    if (t.status === 'done' && ECRITURE_ENTIERE.has(t.name) && reussis.has(cle)) remplacees.add(t.id)
    if (t.status === 'done') reussis.add(cle)
  }
  return { resolues, remplacees }
}

/** L'appel doit rester entier (fichier écrit, erreur encore non résolue). */
export const protege = (t: ToolCall, g: Garde) =>
  (OUTILS_ECRITURE.has(t.name) && !g.remplacees.has(t.id)) || (t.status === 'error' && !g.resolues.has(t.id))

/** Texte sur une ligne, raccourci (« … ») au-delà de `max` caractères. */
function enLigne(v: unknown, max = 70): string {
  const s = texte(v).replace(/\s+/g, ' ').trim()
  return s.length > max ? `${s.slice(0, max - 1)}…` : s
}

const nbLignes = (s: string) => (s ? s.split('\n').length : 0)
/** « [code de sortie : 1] », « [labo Linux · code de sortie : 1] », « [téléphone virtuel · code de sortie : 1] » (pont) */
const CODE_SORTIE = /code de sortie : (-?\d+)\]\s*$/

/** Dernière ligne parlante d'une sortie de commande (avant « [code de sortie : N] ») : souvent le bilan. */
function derniereLigne(s: string): string {
  const lignes = s.split('\n').map((l) => l.trim()).filter((l) => l && !/^\[[^\]]*code de sortie : -?\d+\]$/.test(l) && !/^\[arrêtée : /.test(l))
  return enLigne(lignes.at(-1) ?? '', 80)
}

/** Issue d'une commande : « réussi », ou « échec (code 1), corrigé plus loin ». */
function issue(t: ToolCall, sortie: string): string {
  const code = sortie.match(CODE_SORTIE)?.[1]
  if (t.status !== 'error') return 'réussi'
  return `échec${code && code !== '0' ? ` (code ${code})` : ''}, corrigé plus loin`
}

/**
 * Ligne qui remplace la sortie d'un vieil appel d'outil. Elle dit ce qui a été fait et sur quoi, son issue, la taille
 * omise, et comment retrouver le contenu (relire, relancer) : le modèle sait qu'il peut le redemander.
 */
export function ligneCompacte(t: ToolCall, sortie: string): string {
  const a = t.args ?? {}
  const n = nbLignes(sortie)
  const omises = `${n} ligne${n > 1 ? 's' : ''} omise${n > 1 ? 's' : ''}`
  const commande = (cmd: unknown, ou = '') => {
    const fin = t.status === 'error' ? '' : derniereLigne(sortie)
    return `[sortie de \`${enLigne(cmd)}\`${ou} : ${issue(t, sortie)}, ${omises}${fin ? ` ; fin : « ${fin} »` : ''}]`
  }
  switch (t.name) {
    case 'read_file':
      return `[fichier lu : ${enLigne(a.path)}, ${n} lignes ; relis-le si besoin]`
    case 'lab_read_file':
      return `[fichier lu dans le labo ${enLigne(a.lab, 20)} : ${enLigne(a.path)}, ${n} lignes ; relis-le si besoin]`
    case 'list_dir':
      return `[contenu du dossier ${enLigne(a.path || '.')} : ${Math.max(0, n - 1)} entrées ; relance list_dir si besoin]`
    case 'grep':
      return `[recherche de « ${enLigne(a.pattern, 60)} »${a.glob ? ` dans ${enLigne(a.glob, 30)}` : ''}${a.path ? ` sous ${enLigne(a.path)}` : ''} : ${omises} ; relance grep si besoin]`
    case 'glob':
      return `[fichiers « ${enLigne(a.pattern, 60)} »${a.path ? ` sous ${enLigne(a.path)}` : ''} : ${omises} ; relance glob si besoin]`
    case 'plan':
      return `[ancienne version du plan : ${omises} ; seule la dernière compte]`
    case 'run_command':
      return commande(a.command)
    case 'lab_run':
      return commande(a.command, ` dans le labo ${enLigne(a.lab, 20)}`)
    case 'android_adb':
      return commande(`adb ${texte(a.args)}`)
    case 'phone_run':
      return commande(a.command, ' sur le téléphone')
    case 'phone_screen':
      return `[écran du téléphone vu, ${omises} ; il a pu changer depuis, rappelle phone_screen si besoin]`
    case 'phone_file':
      return `[fichier du téléphone (${enLigne(a.action, 20)}) : ${enLigne(a.path)}, ${omises} ; relis-le si besoin]`
    case 'applescript':
      return `[résultat de l'AppleScript : ${t.status === 'error' ? 'échec, corrigé plus loin' : 'réussi'}, ${omises}]`
    case 'run_python':
      return `[sortie du calcul Python : ${t.status === 'error' ? 'erreur, corrigée plus loin' : 'réussi'}, ${omises}${t.status === 'error' ? '' : ` ; fin : « ${derniereLigne(sortie)} »`}]`
    case 'web_search':
      return `[résultats de la recherche « ${enLigne(a.query)} » : ${omises} ; relance-la si besoin]`
    case 'web_fetch':
      return `[${a.vue === 'technique' ? 'fiche technique lue' : a.vue === 'source' ? 'code source lu' : 'page lue'} : ${enLigne(a.url, 100)}, ${n} lignes ; relis-la si besoin]`
    case 'web_view':
      return `[page vue : ${enLigne(a.url, 100)}, ${n} lignes de texte omises ; revois-la si besoin]`
    case 'browser_open': case 'browser_click': case 'browser_type': case 'browser_key': case 'browser_scroll': case 'browser_back': case 'browser_read':
      return `[écran de ton onglet après ${t.name.slice(8)}${t.status === 'error' ? ' (échec)' : ''} : ${omises} ; la page a pu changer depuis, browser_read pour la revoir]`
    case 'inspect_file':
      return `[lu dans ${enLigne(a.path)}${a.entree ? ` › ${enLigne(a.entree)}` : ''}${a.vue ? `, vue ${enLigne(a.vue, 20)}` : ''}${a.chercher ? `, « ${enLigne(a.chercher, 40)} »` : ''} : ${omises} ; relis-le si besoin]`
    case 'system_info':
      return `[analyse de l'ordinateur et catalogue des modèles : ${omises} ; relance system_info si besoin]`
    case 'build_exe':
      return `[compilation de ${enLigne(a.name || a.language || 'programme', 40)} : ${t.status === 'error' ? 'échec, corrigé plus loin' : 'réussie'}, ${omises}]`
    default:
      return `[résultat de ${t.name} : ${t.status === 'error' ? 'échec, corrigé plus loin' : 'réussi'}, ${omises} ; relance l'outil si besoin]`
  }
}

/** Arguments d'une écriture remplacée plus loin : le chemin reste, le contenu périmé devient une ligne. */
export function argsRemplaces(t: ToolCall): Record<string, unknown> {
  const contenu = texte(t.args?.content)
  return { ...t.args, content: `[ancienne version de ${enLigne(t.args?.path)} (${nbLignes(contenu)} lignes) : réécrite plus loin, seule la dernière version compte]` }
}

/**
 * Sortie d'un appel des paliers anciens, au niveau d'allègement `niveau` (1 ou 2 ; 3 : comme 2) : entière si l'appel
 * est protégé (au niveau 2, raccourcie comme avant), entière si elle est courte, sinon sa ligne.
 */
export function sortieCompactee(t: ToolCall, sortie: string, niveau: number, g: Garde, clip: (s: string, max: number) => string): string {
  const seuil = seuilSortie(niveau)
  if (protege(t, g)) return niveau >= 2 ? clip(sortie, seuil) : sortie
  if (sortie.length <= seuil) return sortie
  // Fiche technique d'un site (web_fetch, vue « technique ») : déjà un résumé, et le résultat même de l'enquête. Jetée,
  // le modèle la redemandait, puis la reperdait (Flash-Next, 2026-12-12 : 25 étapes sans jamais conclure)
  if (t.name === 'web_fetch' && t.status === 'done' && t.args?.vue === 'technique' && sortie.length <= FICHE_GARDEE) return niveau >= 2 ? clip(sortie, 1500) : sortie
  return ligneCompacte(t, sortie)
}
