// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outil « plan » de l'agent (src/lib/plan.ts) + branchements (src/lib/agent.ts, src/lib/requete.ts).
 *
 *   node scripts/test-plan.mjs
 *
 *  1. Lecture tolérante : cases [ ] [>] [x], puces et numéros, symboles ☐ ▶ ☑ ✅, lignes sans marque, titre ignoré.
 *  2. Formats d'autres agents : tableau JSON d'objets (content/status), le même écrit en texte, tableau de textes.
 *  3. Sortie : « Plan (n/N faites) », symboles, notes (tout fait, plusieurs en cours, coupé à 30), plan vide refusé.
 *  4. Branchements : outil connu, exécuté dans l'interface, sans validation, consigne présente, proposé en mode Agent
 *     et en mode Labo (pas en Web seul), placé après les outils du labo et avant les outils perso.
 * Aucun modèle n'est appelé.
 */
import './ts-ext.mjs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (...p) => import(pathToFileURL(path.join(RACINE, ...p)).href)
const pl = await imp('src', 'lib', 'plan.ts')
const ag = await imp('src', 'lib', 'agent.ts')
const rq = await imp('src', 'lib', 'requete.ts')

let reussis = 0
let echecs = 0
const ok = (cond, msg, detail = '') => {
  if (cond) reussis++
  else {
    echecs++
    console.error(`  ✗ ${msg}${detail ? ` → ${detail}` : ''}`)
  }
}
const etats = (e) => e.map((x) => x.etat).join(',')
const textes = (e) => e.map((x) => x.texte).join('|')

// ---------- 1. Lecture tolérante ----------
{
  const e = pl.etapesDe({ items: '[x] Lire le code\n[>] Écrire la fonction\n[ ] Tester' })
  ok(etats(e) === 'faite,en_cours,a_faire' && textes(e) === 'Lire le code|Écrire la fonction|Tester', 'cases [x] [>] [ ]', JSON.stringify(e))
}
{
  const e = pl.etapesDe({ items: 'Plan :\n- [x] a\n1. [ ] b\n2) [>] c\n\n* [~] d\n+ [/] e\n[] f' })
  ok(etats(e) === 'faite,a_faire,en_cours,en_cours,en_cours,a_faire' && textes(e) === 'a|b|c|d|e|f', 'puces, numéros, [~] [/] [], titre « Plan : » ignoré', JSON.stringify(e))
}
{
  const e = pl.etapesDe({ items: '☑ a\n▶ b\n☐ c\n✅ d\nsans marque' })
  ok(etats(e) === 'faite,en_cours,a_faire,faite,a_faire' && textes(e) === 'a|b|c|d|sans marque', 'symboles ☑ ▶ ☐ ✅ et ligne sans marque', JSON.stringify(e))
}
{
  const e = pl.etapesDe({ items: '[X] Majuscule\r\n[✓] coche\r\n' })
  ok(etats(e) === 'faite,faite', 'fins de ligne CRLF, [X] et [✓]', JSON.stringify(e))
}

// ---------- 2. Formats d'autres agents ----------
{
  const tableau = [
    { content: 'Lire', status: 'completed' },
    { content: 'Écrire', status: 'in_progress' },
    { content: 'Tester', status: 'pending' },
  ]
  const e = pl.etapesDe({ items: tableau })
  ok(etats(e) === 'faite,en_cours,a_faire' && textes(e) === 'Lire|Écrire|Tester', 'tableau JSON d’objets (format todowrite)', JSON.stringify(e))
  const e2 = pl.etapesDe({ items: JSON.stringify(tableau) })
  ok(etats(e2) === 'faite,en_cours,a_faire', 'le même tableau écrit en texte', JSON.stringify(e2))
  const e3 = pl.etapesDe({ todos: [{ task: 'x', done: true }, { title: 'y' }] })
  ok(etats(e3) === 'faite,a_faire' && textes(e3) === 'x|y', 'clé « todos », champs task/title/done', JSON.stringify(e3))
  const e4 = pl.etapesDe({ items: ['[x] un', 'deux'] })
  ok(etats(e4) === 'faite,a_faire' && textes(e4) === 'un|deux', 'tableau de textes', JSON.stringify(e4))
}

// ---------- 3. Sortie ----------
{
  const r = pl.executerPlan({ items: '[x] a\n[>] b\n[ ] c' })
  ok(r.ok && r.output.startsWith('Plan (1/3 faite) :\n☑ a\n▶ b\n☐ c'), 'sortie « Plan (1/3 faite) » et symboles', r.output)
  ok(!/\(.*Toutes/.test(r.output), 'pas de note quand tout va bien', r.output)
  const fini = pl.executerPlan({ items: '[x] a\n[x] b' })
  ok(fini.ok && /Plan \(2\/2 faites\)/.test(fini.output) && /Toutes les étapes sont faites/.test(fini.output), 'tout fait : note pour vérifier et résumer', fini.output)
  const deux = pl.executerPlan({ items: '[>] a\n[>] b' })
  ok(deux.ok && /Une seule étape devrait être en cours/.test(deux.output), 'plusieurs en cours : note', deux.output)
  const vide = pl.executerPlan({ items: '\n  \n' })
  ok(!vide.ok && /Plan vide/.test(vide.output), 'plan vide refusé avec le format attendu', vide.output)
  const rien = pl.executerPlan({})
  ok(!rien.ok, 'sans items : refusé')
  const long = pl.executerPlan({ items: Array.from({ length: 40 }, (_, i) => `[ ] étape ${i + 1}`).join('\n') })
  ok(long.ok && /Plan \(0\/30/.test(long.output) && /coupé à 30 étapes/.test(long.output), 'plus de 30 étapes : coupé et dit', long.output.slice(0, 80))
  ok(pl.avancementPlan({ items: '[x] a\n[>] b\n[ ] c' }) === '1/3 · b', 'avancement : « 1/3 · b »', pl.avancementPlan({ items: '[x] a\n[>] b\n[ ] c' }))
  ok(pl.avancementPlan({ items: '[x] a\n[x] b' }) === '2/2 · terminé', 'avancement : terminé')
  const longue = pl.etapesDe({ items: `[ ] ${'x'.repeat(500)}` })
  ok(longue[0].texte.length <= 201, 'étape trop longue coupée')
}

// ---------- 4. Branchements ----------
{
  ok(ag.TOOL_NAMES.has('plan'), 'plan dans TOOL_NAMES')
  ok(ag.CLIENT_TOOLS.has('plan'), 'plan exécuté dans l’interface (CLIENT_TOOLS)')
  ok(ag.needsApproval('plan', { items: '[ ] a' }, '/Users/u/projet', '/Users/u', []) === false, 'plan sans validation')
  const desc = ag.PLAN_TOOLS[0].function.description
  ok(/3 étapes ou plus/.test(desc) && /au début/.test(desc) && /\[>\]/.test(desc), 'description : quand l’appeler et le format [ ] [>] [x]', desc)
  ok(!/plan/.test(ag.consigneAction(true)), 'pas de consigne en plus dans le prompt (la description suffit, chaque jeton compte)')
  const entrees = (modes, perso = []) => ({ modes, pont: { platform: 'darwin' }, boite: { meta: [], perso, consigne: '' } })
  const noms = (l) => l.map((t) => t.function.name)
  const agent = noms(rq.outilsDeLaRequete(entrees({ agent: true })))
  ok(agent.includes('plan'), 'proposé en mode Agent', agent.join(','))
  const labo = noms(rq.outilsDeLaRequete(entrees({ lab: true })))
  ok(labo.includes('plan') && labo.indexOf('plan') > labo.indexOf('lab_edit_file'), 'proposé en mode Labo, après les outils du labo', labo.join(','))
  const web = noms(rq.outilsDeLaRequete(entrees({ web: true })))
  ok(!web.includes('plan'), 'pas proposé en Web seul', web.join(','))
  const perso = { type: 'function', function: { name: 'mon_outil', description: 'x', parameters: { type: 'object', properties: {}, required: [] } } }
  const avecPerso = noms(rq.outilsDeLaRequete(entrees({ agent: true, lab: true }, [perso])))
  ok(avecPerso.indexOf('plan') < avecPerso.indexOf('mon_outil'), 'placé avant les outils perso', avecPerso.join(','))
  ok(avecPerso.filter((n) => n === 'plan').length === 1, 'une seule fois en Agent + Labo')
}

console.log(`plan ${reussis}/${echecs}`)
process.exit(echecs ? 1 : 0)
