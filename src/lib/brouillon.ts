// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Brouillons de réflexion : ce que le modèle a décidé en réfléchissant ne doit pas se perdre.
 *
 *  - notesDeReflexion : version compacte et bornée d'une réflexion (notes, décisions, plan). Une réflexion courte est
 *    gardée entière ; une longue est réduite à ses passages utiles : le début (la tâche comprise), les phrases de
 *    décision ou de plan (« je vais », « il faut », « fichier », listes…) et surtout la fin (ses dernières décisions).
 *    Sans modèle (relire 14 000 jetons de brouillon pour les résumer coûterait 90 s au moins) et déterministe : la même
 *    réflexion donne toujours les mêmes notes, donc l'historique se réécrit à l'identique et le moteur garde son cache.
 *    chat.ts les range sur chaque réponse (Message.notesReflexion) et les renvoie au moteur avec elle (champ « thinking »
 *    → reasoning_content : le gabarit les replace dans le bloc <think> de cette réponse). Ainsi l'étape suivante de
 *    l'agent, le message suivant et les tours de correction du code ont encore les décisions prises en réfléchissant,
 *    que la réflexion ait fini normalement ou qu'elle ait été coupée.
 *  - noteBrouillon : réflexion coupée (plafond atteint, ou « Répondre directement ») sur un moteur qui ne sait pas la
 *    refermer lui-même : la réponse est demandée à part, avec le brouillon (borné) dans un dernier message ajouté à la
 *    fin. Tout ce qui précède est identique à la requête coupée : le moteur reprend son cache, il ne lit que la note.
 *  - annonceSansAction : en mode Agent ou Labo, une réponse qui finit en annonçant une action (« J'écris maintenant le
 *    fichier, puis je le teste… ») sans appeler d'outil. chat.ts relance alors le modèle (noteRelance), deux fois au plus.
 *  - etapeEchouee : une étape dont un outil a échoué (erreur, test raté, vérification du code qui trouve des erreurs) :
 *    la réflexion de l'étape suivante monte d'un cran (reflexion.ts, niveauEtape).
 *
 * Aucune dépendance au navigateur : testé par scripts/test-brouillon.mjs.
 */
import { tokensOf } from './jetons'

/** Plafond des notes d'une réponse : la première d'un tour (le plan) en garde plus que les étapes suivantes. */
export const NOTES_PREMIERE = 1500
export const NOTES_ETAPE = 400
/** Plafond du brouillon joint quand une réflexion coupée est reprise à part (noteBrouillon). */
export const NOTES_BROUILLON = 2000

const ENTETE_NOTES = '[Notes de ta réflexion, condensées par Lumen : extraits]'

const sansAccents = (s: string) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase()

// Phrases qui portent une décision, un plan, un choix, un fait à retenir (français et anglais)
const DECISION =
  /\b(?:je vais|on va|il faut|il faudra|je dois|je devrai|j'ai decide|decid\w*|decision|choisi\w*|choix|plan|etapes?|d'abord|ensuite|puis|enfin|finalement|conclusion|donc|resume|structure|architecture|fichiers?|dossiers?|fonctions?|classes?|commandes?|modules?|bibliotheques?|dependances?|j'utilise|utiliser|utilise|retenu|garder|eviter|attention|important|ne pas|piege|erreur|bug|corrig\w*|tester|teste|version|configuration|parametres?|variables?|intents?|token|api|base de donnees|i'll|i will|let's|plan|step|first|then|next|finally|decid\w*|choose|chose|use|using|need to|must|should|file|folder|structure|approach|therefore|so the|conclusion|important|note|avoid|careful|bug|error|fix|test)\b/
// Hésitations : « Hmm », « Wait », « Actually », « Mais attendez »… (moins utiles que les décisions)
const HESITATION = /^(?:hmm+|hm+|wait|actually|but wait|oh|ah|euh|bon,|mais attends|attends|attendez|hmm,|ok so|okay so|alternatively)\b/

/** Découpe une réflexion en unités : lignes, et phrases des longs paragraphes. */
function unites(texte: string): string[] {
  const out: string[] = []
  for (const ligne of texte.split('\n')) {
    const l = ligne.replace(/\s+/g, ' ').trim()
    if (!l) continue
    if (l.length <= 360) out.push(l)
    else for (const p of l.split(/(?<=[.!?…])\s+(?=[A-ZÀ-ÖØ-Ý«"'(\-*0-9])/)) if (p.trim()) out.push(p.trim())
  }
  return out
}

function score(u: string): number {
  const n = sansAccents(u)
  let s = 0
  if (DECISION.test(n)) s += 3
  if (/^(?:[-*•]|\d+[.)])\s/.test(u)) s += 2 // élément de liste : souvent un plan
  if (/`[^`]+`|\b[\w-]+\.(?:py|js|ts|tsx|json|toml|ya?ml|md|txt|env|sh|html|css|rs|go|java|c|cpp|h)\b|\b\w+_\w+\b|\b[a-z]+[A-Z]\w+\b/.test(u)) s += 2 // noms de fichiers, de fonctions
  if (/:\s*$/.test(u)) s += 1 // titre d'une liste
  if (HESITATION.test(n)) s -= 2
  if (u.length < 18) s -= 2
  if (/\?\s*$/.test(u)) s -= 1 // question qu'il se pose
  return s
}

const cle = (u: string) => sansAccents(u).replace(/[^a-z0-9]+/g, '')

/**
 * Notes compactes d'une réflexion, `max` jetons au plus (estimation de lib/jetons.ts). Une réflexion qui tient est
 * rendue telle quelle (sans blancs aux bords) ; sinon : début, décisions du milieu, et fin, dans l'ordre, les passages
 * non contigus séparés par « … ».
 */
export function notesDeReflexion(texte: string | undefined, max: number): string {
  const propre = (texte ?? '').trim()
  if (!propre || max <= 0) return ''
  if (tokensOf(propre) <= max) return propre
  const us = unites(propre)
  const cout = us.map((u) => tokensOf(u) + 3) // + son retour à la ligne et un « … » éventuel avant lui
  const place = max - tokensOf(ENTETE_NOTES) - 8
  const pris = new Set<number>()
  let utilise = 0
  const prendre = (i: number, limite: number) => {
    if (pris.has(i) || utilise + cout[i] > limite) return false
    pris.add(i)
    utilise += cout[i]
    return true
  }
  // 1. la fin (dernières décisions) : 45 % de la place, depuis la dernière unité
  for (let i = us.length - 1; i >= 0 && utilise < place * 0.45; i--) if (!prendre(i, place * 0.45) && utilise > 0) break
  // 2. le début (la tâche comprise) : 12 %
  for (let i = 0; i < us.length && utilise < place * 0.57; i++) if (!prendre(i, place * 0.57)) break
  // 3. les décisions du milieu, les mieux notées d'abord, jusqu'à la place qui reste (sans doublons)
  const vus = new Set([...pris].map((i) => cle(us[i])))
  const candidats = us
    .map((u, i) => ({ i, s: score(u) }))
    .filter((c) => !pris.has(c.i) && c.s > 0)
    .sort((a, b) => b.s - a.s || b.i - a.i)
  for (const c of candidats) {
    const k = cle(us[c.i])
    if (vus.has(k)) continue
    if (prendre(c.i, place)) vus.add(k)
  }
  const ordre = [...pris].sort((a, b) => a - b)
  const morceaux: string[] = []
  ordre.forEach((i, k) => {
    if (k > 0 && i !== ordre[k - 1] + 1) morceaux.push('…')
    morceaux.push(us[i])
  })
  if (ordre[0] > 0) morceaux.unshift('…')
  return `${ENTETE_NOTES}\n${morceaux.join('\n')}`
}

/** Notes à ranger sur une réponse : la première d'un tour (le plan) en garde plus que les étapes de l'agent. */
export const notesPourReponse = (thinking: string | undefined, premiere: boolean) => notesDeReflexion(thinking, premiere ? NOTES_PREMIERE : NOTES_ETAPE)

/**
 * Réflexion coupée, reprise à part (moteur qui ne sait pas la refermer lui-même) : dernier message de la requête, avec
 * le brouillon borné. `raison` : plafond de l'étape atteint, ou « Répondre directement ».
 */
export function noteBrouillon(brouillon: string, raison: 'budget' | 'utilisateur'): string {
  const notes = notesDeReflexion(brouillon, NOTES_BROUILLON)
  const pourquoi =
    raison === 'budget'
      ? 'ton temps de réflexion pour cette étape est écoulé'
      : "l'utilisateur a arrêté ta réflexion : il veut la réponse maintenant"
  return (
    `(Note de Lumen, pas de l'utilisateur : ${pourquoi}. ` +
    (notes ? `Voici ton brouillon :\n<brouillon>\n${notes}\n</brouillon>\n` : '') +
    'Réponds maintenant à partir de ce brouillon, sans tout repenser ni recommencer : garde les décisions déjà prises. ' +
    "S'il reste du travail, fais tout de suite l'action suivante avec tes outils au lieu de l'annoncer.)"
  )
}

// ---------- Annonce sans action

// « je vais… », « j'écris maintenant… », « puis je le teste », « je commence par… », « let me… », « I'll… »
const ANNONCE = new RegExp(
  [
    "\\bje (?:vais|m'en vais|commence|continue|passe|lance|relance|teste|cree|ecris|reecris|corrige|verifie|m'occupe|m'attaque|installe|compile|ajoute|mets|modifie|recommence|demarre|prepare|redige|genere|enregistre|cherche|regarde|lis|copie|execute|ouvre|construis|termine|finis)\\b",
    "\\bj'(?:ecris|ecrirai|installe|ajoute|enchaine|attaque|execute|ouvre|enregistre)\\b",
    "\\b(?:je|j') ?(?:le|la|les|l'|y|en) (?:teste|lance|ecris|corrige|verifie|cree|compile|installe|ajoute|execute|relance|reecris)\\b",
    '\\blaisse[- ]moi\\b',
    "\\b(?:maintenant|ensuite|puis|desormais|a present),? (?:je|j'|on)\\b",
    '\\bprochaine etape\\b',
    "\\b(?:let me|i'll|i will|i'm going to|i am going to|now i|next,? i|i'm now|going to (?:write|create|run|test|fix|install))\\b",
  ].join('|'),
)
// Pas une action en suspens : une offre, une question, une proposition à l'utilisateur
const OFFRE =
  /\b(?:je peux|je pourrais|je pourrai|si tu (?:veux|le souhaites|preferes)|si vous (?:voulez|le souhaitez|preferez)|voulez-vous|veux-tu|souhaitez-vous|souhaites-tu|dites-moi|dis-moi|n'hesite[sz]? pas|let me know|if you (?:want|like|need)|would you like|shall i|should i|do you want)\b/
// Fin de tâche annoncée
const FINI =
  /\b(?:c'est (?:fait|termine|pret|bon)|j'ai (?:termine|fini)|tout (?:fonctionne|marche|est pret)|(?:la tache|le travail) est (?:terminee?|finie?)|voila,? (?:c'est|tout|le)|en resume|pour resumer|done|finished|completed|all set|is ready)\b/

/** Les deux dernières phrases (ou lignes) d'un texte, sans les blocs de code. */
function fin(texte: string): string {
  const sans = texte.replace(/```[\s\S]*?(?:```|$)/g, ' ').trim()
  const phrases = sans.split(/(?<=[.!?…:])\s+|\n+/).map((p) => p.trim()).filter(Boolean)
  return phrases.slice(-2).join(' ')
}

/**
 * La réponse finit-elle en annonçant une action qu'elle ne fait pas (mode Agent ou Labo, réponse sans appel d'outil) ?
 * Non si elle finit par une question ou une offre à l'utilisateur, ou si elle dit que la tâche est finie.
 */
export function annonceSansAction(texte: string): boolean {
  const t = texte.trim()
  if (!t) return false
  const f = sansAccents(fin(t)).replace(/[’`]/g, "'")
  if (!f || /\?\s*$/.test(f)) return false
  if (OFFRE.test(f)) return false
  if (!ANNONCE.test(f)) return false
  // « C'est fait. Je vais maintenant résumer » : l'annonce l'emporte seulement si elle est dans la toute dernière phrase
  const derniere = sansAccents(fin(t).split(/(?<=[.!?…])\s+/).pop() ?? '').replace(/[’`]/g, "'")
  if (FINI.test(f) && !ANNONCE.test(derniere)) return false
  return true
}

/** Relances au plus d'un même tour après une annonce sans action. */
export const RELANCES_MAX = 2

/** Message caché (Message.relance) qui relance le modèle : il cite l'annonce, pour qu'il sache de quoi il s'agit. */
export function noteRelance(annonce: string): string {
  const cite = fin(annonce).slice(0, 220)
  return (
    `(Note de Lumen, pas de l'utilisateur : ta réponse annonce une action${cite ? ` (« ${cite} »)` : ''} mais tu n'as appelé aucun outil : ` +
    "rien n'a été fait. Fais-la maintenant : appelle directement l'outil, sans la réannoncer. " +
    "Si la tâche est en fait finie, ou s'il te faut une réponse de l'utilisateur, dis-le en une phrase.)"
  )
}

// ---------- Échec d'une étape

/** Ce qu'il faut savoir d'un appel d'outil pour juger l'étape (forme de store.ToolCall). */
type Appel = { status: string; output?: string }

/** Sorties qui ne disent rien du travail du modèle (arrêt, pont absent, outil coupé) : pas un échec de sa part. */
const PAS_UN_ECHEC = /^(?:Interrompu|Arrêté par l'utilisateur|Refusé par l'utilisateur|Pas lancé|Pont de l'agent injoignable|Outil (?:non activé|inconnu))/

/** L'étape a-t-elle échoué : outil en erreur (commande ou test raté), ou fichier écrit où la vérification trouve des erreurs ? */
export function etapeEchouee(appels: readonly Appel[] | undefined): boolean {
  return (appels ?? []).some(
    (a) =>
      (a.status === 'error' && !PAS_UN_ECHEC.test(a.output ?? '')) ||
      /Vérification de Lumen \(analyse statique, sans exécuter\) : \d+ erreurs?/.test(a.output ?? ''),
  )
}
