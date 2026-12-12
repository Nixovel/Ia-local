// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Compaction des vieux résultats d'outils (src/lib/compaction.ts, historique.ts, requete.ts), sans modèle :
 *
 *   node scripts/test-compaction.mjs
 *
 *  1. Lignes courtes : fichier lu, dossier, commande (réussie, avec son bilan ; échouée puis corrigée), recherche,
 *     page web, labo, calcul, outil inconnu.
 *  2. Ce qui reste entier : messages de l'utilisateur, textes de l'assistant, dernier palier (notes comprises),
 *     fichiers écrits (sauf une version réécrite plus loin), erreurs non résolues, sorties courtes. Niveau 2 : ce qui
 *     était protégé est raccourci comme avant.
 *  3. Stabilité : la partie compactée ne dépend que des messages d'avant le palier (une erreur corrigée, un fichier
 *     réécrit APRÈS le palier n'y changent rien) ; elle se réécrit à l'identique d'une étape à l'autre.
 *  4. Paliers : un message plus gros qu'un bloc n'en fait plus deux de suite ; un palier ne bouge jamais quand la
 *     conversation s'allonge ; compaction seulement aux paliers (historique qui tient : rien ne change).
 *  5. Préchauffage : le même historique que la requête (allégé, ou coupé quand la conversation l'est).
 * La mesure de la relecture (moteur simulé, vrai tokeniseur) est dans scripts/test-prefixe.mjs.
 */
import './ts-ext.mjs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

globalThis.indexedDB ??= { open: () => ({}) }
const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (f) => import(pathToFileURL(path.join(RACINE, 'src', 'lib', f)).href)
const c = await imp('compaction.ts')
const h = await imp('historique.ts')
const rq = await imp('requete.ts')

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) ok++
  else echecs.push(`${nom}${detail ? ` — ${detail}` : ''}`)
  console.log(`${cond ? '✓' : '✗'} ${nom}${!cond && detail ? `\n    ${detail}` : ''}`)
}
const titre = (t) => console.log(`\n— ${t}`)
const lignes = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n')
const T = Date.parse('2026-12-11T14:00:00')
let n = 0
const appel = (name, args, output, status = 'done') => ({ id: `t${++n}`, name, args, output, status })
const etape = (calls, extra = {}) => ({ id: `a${++n}`, role: 'assistant', content: '', createdAt: T, toolCalls: calls, ...extra })
const user = (content) => ({ id: `u${++n}`, role: 'user', content, createdAt: T })
const LONG = lignes(80, (i) => `ligne ${i} : une sortie assez longue pour dépasser le seuil de la compaction`)
const garde0 = { resolues: new Set(), remplacees: new Set() }

// ======================================================================================================================
titre('Lignes courtes')
{
  const L = (t) => c.ligneCompacte(t, t.output)
  verifier('fichier lu', L(appel('read_file', { path: 'bot.py' }, lignes(420, (i) => `x = ${i}`))) === '[fichier lu : bot.py, 420 lignes ; relis-le si besoin]')
  verifier('dossier', L(appel('list_dir', { path: '~/bot' }, `/Users/a/bot\n${lignes(12, (i) => `f${i}.py`)}`)) === '[contenu du dossier ~/bot : 12 entrées ; relance list_dir si besoin]')
  const pip = appel('run_command', { command: 'pip install -r requirements.txt' }, `${lignes(311, (i) => `Collecting p${i}`)}\nSuccessfully installed discord.py-2.4.0\n[code de sortie : 0]`)
  verifier('commande réussie : bilan (dernière ligne avant le code de sortie)', L(pip) === '[sortie de `pip install -r requirements.txt` : réussi, 313 lignes omises ; fin : « Successfully installed discord.py-2.4.0 »]', L(pip))
  const echec = appel('run_command', { command: 'python -m pytest -q' }, `${LONG}\n[code de sortie : 1]`, 'error')
  verifier('commande échouée puis corrigée : code de sortie, sans bilan', L(echec) === '[sortie de `python -m pytest -q` : échec (code 1), corrigé plus loin, 81 lignes omises]', L(echec))
  const longue = appel('run_command', { command: `echo ${'a'.repeat(200)}` }, `${LONG}\n[code de sortie : 0]`)
  verifier('longue commande raccourcie sur une ligne', L(longue).startsWith('[sortie de `echo aaaa') && L(longue).includes('…`') && !L(longue).includes('\n'))
  verifier('labo : son nom et son code de sortie', L(appel('lab_run', { lab: 'linux', command: 'make' }, `${LONG}\nok fini\n[labo Linux · code de sortie : 0]`)) === '[sortie de `make` dans le labo linux : réussi, 82 lignes omises ; fin : « ok fini »]')
  verifier('recherche', L(appel('web_search', { query: 'discord.py intents' }, LONG)) === '[résultats de la recherche « discord.py intents » : 80 lignes omises ; relance-la si besoin]')
  verifier('page lue', L(appel('web_fetch', { url: 'https://exemple.fr/doc' }, LONG)) === '[page lue : https://exemple.fr/doc, 80 lignes ; relis-la si besoin]')
  const fiche = appel('web_fetch', { url: 'https://exemple.fr', vue: 'technique' }, 'Fiche\n'.repeat(400))
  const clip = (s, max) => `${s.slice(0, max)}…`
  const rien = { resolues: new Set(), remplacees: new Set() }
  verifier('fiche technique : gardée entière (niveau 1), raccourcie au niveau 2', c.sortieCompactee(fiche, fiche.output, 1, rien, clip) === fiche.output && c.sortieCompactee(fiche, fiche.output, 2, rien, clip) === clip(fiche.output, 1500))
  const code = appel('web_fetch', { url: 'https://exemple.fr/a.js', vue: 'source' }, LONG)
  verifier('code source d’une page : toujours allégé', c.sortieCompactee(code, code.output, 1, rien, clip) === '[code source lu : https://exemple.fr/a.js, 80 lignes ; relis-la si besoin]', c.sortieCompactee(code, code.output, 1, rien, clip))
  verifier('page vue', L(appel('web_view', { url: 'https://exemple.fr' }, LONG)).startsWith('[page vue : https://exemple.fr, 80 lignes de texte omises'))
  verifier('calcul : son résultat reste', L(appel('run_python', { code: 'print(1)' }, `${LONG}\n351.0`)).endsWith('; fin : « 351.0 »]'))
  verifier('outil inconnu (boîte à outils) : ligne générique', L(appel('mon_outil', {}, LONG)) === "[résultat de mon_outil : réussi, 80 lignes omises ; relance l'outil si besoin]")
  verifier('toujours une seule ligne, bien plus courte', [pip, echec, longue].every((t) => !L(t).includes('\n') && L(t).length < 200))
}

// ======================================================================================================================
titre('Erreurs résolues, écritures remplacées')
{
  const e1 = appel('run_command', { command: 'python -m pytest -q' }, LONG, 'error')
  const e2 = appel('run_command', { command: 'python  -m pytest -q ' }, 'ok', 'done') // mêmes mots, espaces différents
  const e3 = appel('run_command', { command: 'pip install foo' }, LONG, 'error')
  const e4 = appel('run_command', { command: 'pip install foo==2' }, 'ok', 'done') // autre commande : pas une correction sûre
  const w1 = appel('write_file', { path: 'a.py', content: 'v1' }, 'Créé')
  const w2 = appel('write_file', { path: 'b.py', content: 'b' }, 'Créé')
  const w3 = appel('write_file', { path: 'a.py', content: 'v2' }, 'Remplacé')
  const w4 = appel('write_file', { path: 'c.py', content: 'x' }, 'Permission refusée', 'error')
  const w5 = appel('write_file', { path: 'c.py', content: 'y' }, 'Créé')
  const g = c.analyser([user('go'), etape([e1, w1]), etape([e2, w2, e3]), etape([e4, w3, w4]), etape([w5])])
  verifier('erreur corrigée plus loin (même commande réussie)', g.resolues.has(e1.id))
  verifier('erreur d’une autre commande : non résolue', !g.resolues.has(e3.id))
  verifier('écriture refaite plus loin : remplacée ; la dernière ne l’est pas', g.remplacees.has(w1.id) && !g.remplacees.has(w3.id) && !g.remplacees.has(w2.id))
  verifier('écriture ratée puis réussie : erreur résolue', g.resolues.has(w4.id))
  verifier('protégés : fichier écrit, erreur non résolue ; pas une erreur résolue ni une version remplacée', c.protege(w3, g) && c.protege(e3, g) && !c.protege(e1, g) && !c.protege(w1, g))
  const ancienne = c.argsRemplaces(appel('write_file', { path: 'a.py', content: lignes(30, (i) => `l${i}`) }, ''))
  verifier('ancienne version : chemin gardé, contenu en une ligne', ancienne.path === 'a.py' && ancienne.content === '[ancienne version de a.py (30 lignes) : réécrite plus loin, seule la dernière version compte]')
}

// ======================================================================================================================
titre('Historique compacté (paliers)')
const lu = appel('read_file', { path: 'bot.py' }, lignes(420, (i) => `x = ${i}`))
const court = appel('run_command', { command: 'python3 hello.py' }, 'Bonjour\n[code de sortie : 0]')
const pip = appel('run_command', { command: 'pip install -r r.txt' }, `${LONG}\nSuccessfully installed x\n[code de sortie : 0]`)
const rate = appel('run_command', { command: 'python -m pytest' }, `${LONG}\n[code de sortie : 1]`, 'error')
const jamais = appel('run_command', { command: 'python bot.py' }, `${LONG}\nLoginFailure\n[code de sortie : 1]`, 'error')
const v1 = appel('write_file', { path: 'bot.py', content: lignes(300, (i) => `v1 ${i}`) }, 'Remplacé : bot.py')
const v2 = appel('write_file', { path: 'bot.py', content: lignes(300, (i) => `v2 ${i}`) }, 'Remplacé : bot.py\n\nVérification de Lumen : aucune erreur trouvée.')
const reussi = appel('run_command', { command: 'python -m pytest' }, `${LONG}\n[code de sortie : 0]`)
const recent = appel('web_fetch', { url: 'https://exemple.fr' }, LONG)
const IMAGE = 'data:image/png;base64,iVBORw0KGgo='
const msgs = [
  user('Répare mon bot : installe, teste, corrige.'),
  etape([lu], { content: 'Je commence par lire le bot.', notesReflexion: 'Notes : lire avant de toucher.' }),
  etape([court, pip]),
  etape([rate, jamais], { notesReflexion: 'Notes : les tests cassent.' }),
  etape([v1]),
  etape([appel('screenshot', {}, 'Capture.', 'done')].map((t) => ({ ...t, image: IMAGE }))),
  etape([v2, reussi]),
  // ---- palier (indice 7) : la suite reste entière
  etape([recent], { notesReflexion: 'Notes récentes : la doc dit X.' }),
  user('Et maintenant ?'),
]
const LIMITE = 7
const build = (lvl, m = msgs, limite = LIMITE, vision = true) => h.buildMessages(m, 'consignes', vision, undefined, lvl, null, true, { limite })
const sortie = (hist, t) => hist.find((m) => m.role === 'tool' && m.tool_call_id === t.id)?.content
const args = (hist, t) => hist.flatMap((m) => m.tool_calls ?? []).find((a) => a.id === t.id)?.function.arguments
{
  const h1 = build(1)
  const u = h1.filter((m) => m.role === 'user').map((m) => m.content)
  verifier('messages de l’utilisateur entiers', u.length === 2 && u[0] === 'Répare mon bot : installe, teste, corrige.' && u[1].startsWith('Et maintenant ?'))
  verifier('texte de l’assistant (ses décisions) gardé', h1.some((m) => m.role === 'assistant' && m.content === 'Je commence par lire le bot.'))
  verifier('vieux fichier lu → une ligne', sortie(h1, lu) === '[fichier lu : bot.py, 420 lignes ; relis-le si besoin]')
  verifier('vieille sortie courte : entière', sortie(h1, court) === court.output)
  verifier('vieille commande longue → une ligne avec son bilan', sortie(h1, pip) === '[sortie de `pip install -r r.txt` : réussi, 82 lignes omises ; fin : « Successfully installed x »]', sortie(h1, pip))
  verifier('erreur corrigée plus loin (avant le palier) → une ligne', sortie(h1, rate)?.startsWith('[sortie de `python -m pytest` : échec (code 1), corrigé plus loin'))
  verifier('erreur jamais corrigée : entière (niveau 1)', sortie(h1, jamais) === jamais.output)
  verifier('version réécrite plus loin : contenu remplacé par une ligne', String(args(h1, v1)?.content).startsWith('[ancienne version de bot.py (300 lignes)'))
  verifier('dernière version écrite : entière, résultat compris', args(h1, v2)?.content === v2.args.content && sortie(h1, v2) === v2.output)
  verifier('dernier palier entier (sortie, notes)', sortie(h1, recent) === LONG && h1.some((m) => m.thinking === 'Notes récentes : la doc dit X.'))
  verifier('notes des paliers anciens retirées (comme l’allègement d’avant)', !h1.some((m) => m.thinking?.startsWith('Notes : ')))
  verifier('captures des paliers anciens plus jointes, leur texte reste', !h1.some((m) => m.images?.length) && h1.some((m) => m.content === 'Capture.'))
  const h2 = build(2)
  verifier('niveau 2 : erreur non résolue raccourcie comme avant (600)', sortie(h2, jamais) === h.clip(jamais.output, 600))
  verifier('niveau 2 : dernière version écrite réduite à son début comme avant', String(args(h2, v2)?.content).includes('suite déjà envoyée'))
  verifier('niveau 2 : version réécrite plus loin toujours en une ligne', String(args(h2, v1)?.content).startsWith('[ancienne version de bot.py'))
  verifier('niveau 2 : sortie de plus de 600 caractères → une ligne', sortie(h2, lu).startsWith('[fichier lu'))
  const sans = h.buildMessages(msgs, 'consignes', true, undefined, 1, null, true)
  verifier('sans palier (petite mémoire) : l’allègement d’avant, pas de ligne', sortie(sans, lu) === h.clip(lu.output, 1500))
  verifier('historique complet (niveau 0) : rien ne change', sortie(h.buildMessages(msgs, 'consignes', true, undefined, 0, null, true, { limite: LIMITE }), lu) === lu.output)
}

// ======================================================================================================================
titre('Stabilité : la partie compactée ne dépend que de ce qui précède le palier')
{
  const prefixe = (hist) => JSON.stringify(hist.slice(0, hist.findIndex((m) => m.role === 'tool' && m.tool_call_id === recent.id)))
  const avant = build(1)
  // Après le palier : l'erreur jamais corrigée l'est enfin, le fichier est réécrit encore une fois
  const suite = [...msgs, etape([appel('run_command', { command: 'python bot.py' }, 'ok\n[code de sortie : 0]'), appel('write_file', { path: 'bot.py', content: 'v3' }, 'Remplacé')])]
  const apres = build(1, suite)
  verifier('erreur corrigée, fichier réécrit APRÈS le palier : la partie compactée est identique (cache du moteur intact)', prefixe(avant) === prefixe(apres))
  verifier('… et l’erreur reste entière jusqu’au palier suivant', sortie(apres, jamais) === jamais.output)
  verifier('mêmes messages, même historique (déterministe)', JSON.stringify(build(1)) === JSON.stringify(build(1)))
}

// ======================================================================================================================
titre('Paliers')
{
  const p = rq.paliers([100, 100, 900, 100, 100, 100, 100, 100], 300)
  verifier('un palier dès qu’un bloc est atteint depuis le précédent', p[0] === 3, JSON.stringify(p))
  verifier('un message plus gros qu’un bloc n’en fait plus deux de suite', JSON.stringify(rq.paliers([100, 100, 900, 100, 900, 100], 300)) === '[3,5]', JSON.stringify(rq.paliers([100, 100, 900, 100, 900, 100], 300)))
  const tailles = Array.from({ length: 60 }, (_, i) => 50 + ((i * 37) % 400))
  const p1 = rq.paliers(tailles.slice(0, 40), 1000)
  const p2 = rq.paliers(tailles, 1000)
  verifier('un palier ne bouge jamais quand la conversation s’allonge', JSON.stringify(p2.slice(0, p1.length)) === JSON.stringify(p1))
  verifier('début après un résumé respecté', rq.paliers([500, 500, 500, 500], 400, 2)[0] === 3)
}

// ======================================================================================================================
titre('Compaction seulement aux paliers')
{
  // Longue séance : 40 étapes de lecture ; mémoire de 16 K (budget 70 %)
  const seance = [user('Lis tous les journaux.')]
  for (let k = 0; k < 40; k++) seance.push(etape([appel('run_command', { command: `cat j${k}.log` }, `${lignes(30, (i) => `j${k} ligne ${i} : message du serveur`)}\n[code de sortie : 0]`)]))
  const entrees = (m) => ({ messages: m, system: 'consignes', vision: false, context: null, pensees: true, tools: [], budget: 16384 * 0.7 })
  const debut = rq.historiqueAllege(entrees(seance.slice(0, 6)))
  verifier('l’historique tient : envoyé tel quel, sans compaction', JSON.stringify(debut) === JSON.stringify(h.buildMessages(seance.slice(0, 6), 'consignes', false, undefined, 0, null, true)))
  const tout = rq.historiqueAllege(entrees(seance))
  const outils = tout.filter((m) => m.role === 'tool').map((m) => m.content)
  verifier('mémoire pleine : les paliers anciens sont compactés', outils.filter((o) => o.startsWith('[sortie de `cat j')).length > 10)
  verifier('… et la dernière étape est entière', outils.at(-1).startsWith('j39 ligne 0'))
  verifier('… et ça tient', rq.estimateRequest(tout, []) <= 16384 * 0.7)
  // D'une étape à l'autre, l'historique ne bouge qu'aux paliers : préfixe commun = tout sauf la fin, hors sauts
  let sauts = 0
  let prec = null
  for (let k = 10; k <= seance.length; k++) {
    const hist = rq.historiqueAllege(entrees(seance.slice(0, k)))
    if (prec && JSON.stringify(hist.slice(0, prec.length)) !== JSON.stringify(prec)) sauts++
    prec = hist
  }
  verifier('l’historique ne se réécrit qu’aux sauts de palier (quelques-uns sur 30 étapes)', sauts > 0 && sauts <= 8, `${sauts} sauts`)
}

// ======================================================================================================================
titre('Préchauffage : le même historique que la requête')
{
  const seance = [user('Lis tous les journaux.')]
  for (let k = 0; k < 40; k++) seance.push(etape([appel('run_command', { command: `cat j${k}.log` }, `${lignes(30, (i) => `j${k} ligne ${i}`)}\n[code de sortie : 0]`)]))
  const e = { messages: seance, system: 'consignes', vision: false, context: null, pensees: true, tools: [], budget: 16384 * 0.7 }
  verifier('conversation aux paliers : historiquePrevu = historiqueAllege', JSON.stringify(rq.historiquePrevu({ ...e, coupee: false })) === JSON.stringify(rq.historiqueAllege(e)))
  verifier('conversation coupée (« continuer ») : historiquePrevu = finSeule', JSON.stringify(rq.historiquePrevu({ ...e, coupee: true })) === JSON.stringify(rq.finSeule(e)))
  const envoi = rq.historiqueAllege({ ...e, messages: [...seance, user('Et ensuite ?')] })
  const pre = rq.historiquePrevu({ ...e, coupee: false })
  verifier('l’envoi qui suit commence exactement par le préchauffage', JSON.stringify(envoi.slice(0, pre.length)) === JSON.stringify(pre))
}

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
for (const e of echecs) console.log(`  ✗ ${e}`)
process.exit(echecs.length ? 1 : 0)
