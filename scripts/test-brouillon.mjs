// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Brouillons de réflexion et relance (src/lib/brouillon.ts, src/lib/historique.ts, src/lib/reflexion.ts) :
 *
 *   node scripts/test-brouillon.mjs
 *
 *  1. Notes compactes : une réflexion courte est gardée entière ; une longue (14 000 jetons, comme le bot Discord du
 *     08/12/2026) tient dans son plafond, garde le début, les décisions du milieu et la fin ; toujours le même texte.
 *  2. Réflexion finie NORMALEMENT : ses notes repartent avec la réponse dans les requêtes suivantes (étape suivante de
 *     l'agent, message suivant), au même endroit, identiques d'une requête à l'autre (historique qui ne fait que
 *     s'allonger : le moteur garde son cache) ; rien pour les anciennes réponses ni pour un modèle en ligne ; retirées
 *     des étapes passées quand la mémoire est allégée ; une réponse arrêtée en pleine réflexion garde son brouillon.
 *  3. « Répondre directement » (ou plafond atteint) sur un moteur qui ne sait pas refermer la réflexion : la requête de
 *     reprise commence EXACTEMENT comme la requête coupée (cache), puis porte le brouillon, borné.
 *  4. Annonce sans action : « J'écris maintenant le fichier complet, puis je le teste… » est relancée ; une question,
 *     une offre ou une tâche finie ne le sont pas ; la relance cachée part dans l'historique sans repères.
 *  5. Étapes ratées (outil en erreur, test raté, vérification qui trouve des erreurs) et où en est le tour (pasDuTour).
 * Aucun modèle n'est appelé.
 */
import './ts-ext.mjs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (f) => import(pathToFileURL(path.join(RACINE, 'src', 'lib', f)).href)
const b = await imp('brouillon.ts')
const h = await imp('historique.ts')
const r = await imp('reflexion.ts')
const { tokensOf } = await imp('jetons.ts')

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) ok++
  else echecs.push(`${nom}${detail ? ` — ${detail}` : ''}`)
  console.log(`${cond ? '✓' : '✗'} ${nom}${!cond && detail ? `\n    ${detail}` : ''}`)
}
const titre = (t) => console.log(`\n— ${t}`)

// ---------- Une longue réflexion, comme celle du bot Discord (≈ 14 000 jetons)
const HESITE = [
  "Hmm, let me think about how the user wants the moderation to work, maybe they also want logs in a channel.",
  'Wait, actually the warnings could be stored per guild, or maybe globally, I am not sure yet which one is better here.',
  "Alternatively I could use a JSON file, but concurrent writes might be a problem if two commands run at the same time.",
  "Let me reconsider the slash commands versus prefix commands question, both have pros and cons for this kind of bot.",
  "Hmm, the rate limits of the Discord API might matter for mass actions, but probably not for a small server like this.",
]
const DECISIONS = [
  'Je vais utiliser discord.py 2.x avec les intents message_content et members activés.',
  'Structure : bot.py, cogs/moderation.py, cogs/musique.py, config.json, requirements.txt.',
  "Décision : les avertissements sont stockés dans SQLite (fichier warns.db), une table par serveur.",
  'Il faut charger le token depuis la variable DISCORD_TOKEN, jamais en dur dans le code.',
  'Attention : sans intents.message_content, les commandes à préfixe ne voient pas le texte des messages.',
]
const parties = ["The user wants a very complete Discord bot: moderation, music, levels, tickets, logs."]
for (let i = 0; parties.join('\n').length < 52_000; i++) {
  parties.push(HESITE[i % HESITE.length] + ` (variante ${i})`)
  if (i % 37 === 18) parties.push(DECISIONS[((i / 37) | 0) % DECISIONS.length])
}
parties.push(
  'Plan final :',
  '1. Écrire requirements.txt puis bot.py avec le chargement des cogs.',
  '2. Écrire cogs/moderation.py (warn, kick, ban, mute) avec SQLite.',
  '3. Tester dans le labo linux : pip install -r requirements.txt puis python -m py_compile sur chaque fichier.',
  "Je commence par requirements.txt, puis j'écris bot.py en entier.",
)
const LONGUE = parties.join('\n')

titre('1. Notes compactes de la réflexion')
const courte = 'Je vais écrire bot.py avec la commande !ping.\nPuis je teste dans le labo.'
verifier('réflexion courte : gardée entière', b.notesDeReflexion(`\n${courte}\n`, 400) === courte)
verifier('réflexion vide : pas de notes', b.notesDeReflexion('', 400) === '' && b.notesDeReflexion(undefined, 400) === '')
const nl = b.notesDeReflexion(LONGUE, b.NOTES_PREMIERE)
verifier(`la longue réflexion fait plus de 12 000 jetons (${Math.round(tokensOf(LONGUE))} estimés)`, tokensOf(LONGUE) > 12_000 && tokensOf(LONGUE) < 17_000)
verifier(`notes bornées : ${Math.round(tokensOf(nl))} ≤ ${b.NOTES_PREMIERE} jetons`, tokensOf(nl) <= b.NOTES_PREMIERE && tokensOf(nl) > b.NOTES_PREMIERE * 0.6)
verifier('notes : la tâche comprise (début)', nl.includes('The user wants a very complete Discord bot'))
verifier('notes : le plan final et la dernière décision (fin)', nl.includes('Plan final :') && nl.includes("Je commence par requirements.txt, puis j'écris bot.py en entier."))
const gardees = DECISIONS.filter((d) => nl.includes(d))
verifier(`notes : les décisions du milieu (${gardees.length}/${DECISIONS.length})`, gardees.length >= 4, DECISIONS.filter((d) => !nl.includes(d)).join(' | '))
verifier('notes : extraits signalés au modèle', nl.startsWith('[Notes de ta réflexion, condensées par Lumen'))
verifier('notes : toujours le même texte (cache du moteur)', b.notesDeReflexion(LONGUE, b.NOTES_PREMIERE) === nl)
const ne = b.notesPourReponse(LONGUE, false)
verifier(`étape suivante de l'agent : plafond plus bas (${Math.round(tokensOf(ne))} ≤ ${b.NOTES_ETAPE})`, tokensOf(ne) <= b.NOTES_ETAPE && ne.includes('Plan final'))
const t0 = performance.now()
for (let k = 0; k < 20; k++) b.notesDeReflexion(LONGUE, b.NOTES_PREMIERE)
const ms = (performance.now() - t0) / 20
verifier(`rapide : ${ms.toFixed(1)} ms pour 14 000 jetons`, ms < 150)

titre('2. Réflexion finie normalement : gardée dans les requêtes suivantes')
const T = 1_700_000_000_000
const appel = (id, name, args, status, output) => ({ id, name, args, status, output })
const tour1 = [
  { id: 'u1', role: 'user', content: 'Fais-moi un bot Discord très complet et teste-le dans le labo.', createdAt: T, reflexion: 'poussee' },
  {
    id: 'a1', role: 'assistant', content: "J'installe d'abord les dépendances.", createdAt: T + 1, thinking: LONGUE, notesReflexion: nl,
    toolCalls: [appel('c1', 'lab_run', { lab: 'linux', command: 'pip install discord.py' }, 'done', 'Successfully installed discord.py-2.4.0\n[labo Linux · code de sortie : 0]')],
  },
]
const etape2 = { id: 'a2', role: 'assistant', content: '', createdAt: T + 2, agentStep: true, thinking: courte, notesReflexion: courte,
  toolCalls: [appel('c2', 'lab_write_file', { lab: 'linux', path: 'bot.py', content: 'import discord\n' }, 'done', 'Écrit : bot.py')] }
const req1 = h.buildMessages(tour1, 'consignes', false, undefined, 0, null, true)
const req2 = h.buildMessages([...tour1, etape2], 'consignes', false, undefined, 0, null, true)
const a1 = req1.find((m) => m.role === 'assistant')
verifier("étape suivante de l'agent : la réflexion de l'étape 1 repart avec elle (champ thinking)", a1?.thinking === nl)
verifier('… placée sur la réponse elle-même (le gabarit la remet dans son bloc <think>)', req1.indexOf(a1) === 2 && req1[3].role === 'tool')
verifier('requête suivante = la précédente + la nouvelle étape (cache du moteur intact)', JSON.stringify(req2.slice(0, req1.length)) === JSON.stringify(req1))
verifier("les deux étapes du même tour ont leurs notes", req2.filter((m) => m.role === 'assistant').map((m) => m.thinking).join('|') === `${nl}|${courte}`)
const tour2 = [...tour1, etape2, { id: 'a3', role: 'assistant', content: 'Le bot est prêt et testé.', createdAt: T + 3, agentStep: true },
  { id: 'u2', role: 'user', content: 'Ajoute une commande !ban', createdAt: T + 4 }]
const req3 = h.buildMessages(tour2, 'consignes', false, undefined, 0, null, true)
verifier('message suivant : les décisions du tour précédent sont toujours là', req3.some((m) => m.thinking === nl))
verifier('… et la requête ne fait que s\'allonger', JSON.stringify(req3.slice(0, req2.length)) === JSON.stringify(req2))
const ancien = [{ id: 'u0', role: 'user', content: 'Salut', createdAt: T }, { id: 'a0', role: 'assistant', content: 'Bonjour !', thinking: 'Il dit bonjour.', createdAt: T + 1 }]
verifier("anciennes réponses (sans notes) : historique inchangé", !h.buildMessages(ancien, '', false, undefined, 0, null, true).find((m) => m.role === 'assistant').thinking)
verifier('modèle en ligne : pas de notes envoyées', h.buildMessages(tour2, '', false, undefined, 0, null, false).every((m) => !m.thinking))
const allege = h.buildMessages([...tour1, etape2], '', false, undefined, 1, null, true).filter((m) => m.role === 'assistant')
verifier('mémoire allégée : notes des étapes passées retirées, la dernière gardée', !allege[0].thinking && allege[1].thinking === courte)
const arretee = [tour1[0], { id: 'a9', role: 'assistant', content: '', createdAt: T + 1, thinking: LONGUE, notesReflexion: nl, stopped: true },
  { id: 'u9', role: 'user', content: "Continue", createdAt: T + 2 }]
const reqArret = h.buildMessages(arretee, '', false, undefined, 0, null, true)
verifier('arrêtée en pleine réflexion, sans un mot : son brouillon reste dans l\'historique', reqArret[1]?.role === 'assistant' && reqArret[1].thinking === nl &&
  reqArret[1].content === "[Réponse interrompue par l'utilisateur avant la fin.]")
verifier('… et le message suivant porte la consigne de reprise', reqArret[2].content.includes(h.RESUME_NOTE))
verifier('consigne du niveau rapide jointe au message (historique identique)', h.buildMessages([{ id: 'u', role: 'user', content: 'Explique X', createdAt: T, reflexion: 'rapide' }], '', false)[0].content.endsWith(r.NOTE_RAPIDE))

titre('3. « Répondre directement » / plafond : reprise à partir du brouillon')
const coupee = h.buildMessages(tour1.slice(0, 1), 'consignes', false, undefined, 0, null, true)
const note = b.noteBrouillon(LONGUE.slice(0, 40_000), 'utilisateur')
const reprise = [...coupee, { role: 'user', content: note }]
verifier('la reprise commence exactement comme la requête coupée (rien à relire)', JSON.stringify(reprise.slice(0, coupee.length)) === JSON.stringify(coupee))
verifier(`brouillon joint borné : ${Math.round(tokensOf(note))} jetons ≤ ${b.NOTES_BROUILLON + 150}`, tokensOf(note) <= b.NOTES_BROUILLON + 150)
verifier('le brouillon garde les décisions déjà prises', DECISIONS.filter((d) => note.includes(d)).length >= 3 && note.includes('<brouillon>'))
verifier("consigne : répondre sans tout repenser, agir au lieu d'annoncer", note.includes('sans tout repenser') && note.includes("au lieu de l'annoncer"))
verifier('plafond : la raison est dite', b.noteBrouillon('x', 'budget').includes('temps de réflexion pour cette étape est écoulé'))
verifier("phrase du moteur au plafond : dans la voix du modèle, sans balise", !r.FIN_REFLEXION_BUDGET.includes('<') && r.FIN_REFLEXION_BUDGET.length < 200)

titre('4. Annonce sans action → relance')
const ANNONCES = [
  "J'écris maintenant le fichier complet, puis je le teste…",
  "Les dépendances sont installées. J'écris maintenant le fichier complet, puis je le teste…",
  'Je vais créer le fichier bot.py.',
  'Je commence par installer discord.py.',
  'Maintenant, je lance les tests.',
  'Ensuite je corrige la ligne 12.',
  'Parfait. Je le teste dans le labo.',
  'Let me write the full file now.',
  "I'll run the tests next.",
  "Voici le plan :\n1. bot.py\n2. tests\n\nJe vais écrire bot.py.",
]
for (const a of ANNONCES) verifier(`relancée : ${JSON.stringify(a.slice(-50))}`, b.annonceSansAction(a))
const PAS = [
  '',
  'Voulez-vous que je teste aussi la commande !ban ?',
  'Je peux aussi ajouter des tests si tu veux.',
  "C'est fait : le bot démarre et répond à !ping.",
  "J'ai écrit bot.py et les tests passent. Voici comment le lancer : python bot.py",
  'Dis-moi si tu veux que je continue avec la musique.',
  'Let me know if you want more features.',
  'Le bot est prêt. En résumé : bot.py, cogs/, config.json.',
  "Il te faut un token Discord : crée une application sur le portail développeur et colle-le dans config.json.",
  'Je vais bien, merci !?',
]
for (const a of PAS) verifier(`pas relancée : ${JSON.stringify(a.slice(-50))}`, !b.annonceSansAction(a))
const rel = b.noteRelance("Les dépendances sont installées. J'écris maintenant le fichier complet, puis je le teste…")
verifier('relance : cite l\'annonce et dit d\'agir', rel.includes("J'écris maintenant le fichier complet") && rel.includes("appelle directement l'outil"))
verifier('2 ou 3 relances au plus', b.RELANCES_MAX >= 2 && b.RELANCES_MAX <= 3)
const avecRelance = [tour1[0], { id: 'a1', role: 'assistant', content: "J'écris maintenant le fichier complet, puis je le teste…", createdAt: T + 1, notesReflexion: courte },
  { id: 'r1', role: 'user', content: rel, createdAt: T + 2, relance: true }]
const reqRel = h.buildMessages(avecRelance, '', false, undefined, 0, () => '[Repères : X]', true)
verifier('relance cachée : sa note seule, sans repères ni consigne de reprise', reqRel.at(-1).content === rel)
verifier('… la demande de l\'utilisateur garde ses repères', reqRel[0].content.startsWith('[Repères : X]'))
verifier('… et la réponse annoncée garde ses notes', reqRel[1].thinking === courte)

titre('5. Étapes ratées et où en est le tour')
verifier('outil en erreur (test raté) : échec', b.etapeEchouee([{ status: 'error', output: 'AssertionError\n[labo Linux · code de sortie : 1]' }]))
verifier('vérification du code qui trouve des erreurs : échec', b.etapeEchouee([{ status: 'done', output: 'Écrit.\n\nVérification de Lumen (analyse statique, sans exécuter) : 2 erreurs dans ce fichier :' }]))
verifier('refus ou arrêt de l\'utilisateur : pas un échec du modèle', !b.etapeEchouee([{ status: 'denied', output: "Refusé par l'utilisateur." }, { status: 'error', output: 'Interrompu avant la fin.' }]))
verifier('tout réussi : pas un échec', !b.etapeEchouee([{ status: 'done', output: 'ok\n\nVérification de Lumen (analyse statique) : aucune erreur trouvée.' }]))
const rate = (id) => ({ id, role: 'assistant', content: '', createdAt: T, toolCalls: [appel(id, 'lab_run', {}, 'error', 'Traceback\n[labo Linux · code de sortie : 1]')] })
const reussi = (id, extra = {}) => ({ id, role: 'assistant', content: '', createdAt: T, toolCalls: [appel(id, 'lab_run', {}, 'done', 'ok')], ...extra })
const pas1 = h.pasDuTour([tour1[0], reussi('s1'), rate('s2'), rate('s3')])
verifier('deux échecs de suite après une réussite', pas1.etape === 3 && pas1.echecs === 2)
verifier('… donc réflexion poussée à l\'étape suivante', r.niveauEtape('auto', 'poussee', pas1).niveau === 'poussee')
const pas2 = h.pasDuTour([tour1[0], rate('s1'), reussi('s2', { reflexionDemandee: 'moyenne' })])
verifier('réussite : compteur remis à zéro, demande du modèle lue', pas2.echecs === 0 && pas2.demande === 'moyenne' && pas2.etape === 2)
const pas3 = h.pasDuTour([tour1[0], rate('s1'), { id: 'x', role: 'assistant', content: 'Je vais corriger.', createdAt: T }, { id: 'r', role: 'user', content: rel, relance: true, createdAt: T }])
verifier('relance cachée : le tour continue (étapes comptées, échec gardé)', pas3.etape === 2 && pas3.echecs === 1)
verifier('nouveau message de l\'utilisateur : nouveau tour', h.pasDuTour([...tour1, { id: 'u3', role: 'user', content: 'ok', createdAt: T }]).etape === 0)

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
for (const e of echecs) console.log(`  ✗ ${e}`)
process.exit(echecs.length ? 1 : 0)
