// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mesure avant / après des jetons que web_fetch et web_search envoient au modèle (agent/web.ts) :
 *
 *   node scripts/mesure-web.mjs                  mesure sur les copies déjà téléchargées
 *   node scripts/mesure-web.mjs --telecharger    télécharge d'abord les pages manquantes (une requête par seconde,
 *                                                User-Agent générique de Lumen, rien de personnel)
 *   node scripts/mesure-web.mjs --recherche      ajoute 3 vraies recherches (Mwmbl, Wikipédia, Stack Exchange…), une
 *                                                fois : leurs résultats sont gardés avec les pages
 *   --voir                                       affiche ce que lit le modèle, après
 *
 * Pages types : article de presse (BBC, franceinfo), documentation (MDN, discord.py), GitHub (dépôt, ticket), forum
 * (Discourse de Python). Les copies vivent dans LUMEN_PAGES_WEB (par défaut <tmp>/lumen-pages-web), jamais dans le
 * dépôt (contenu de tiers). « Avant » : agent/web.ts au commit LUMEN_REF_AVANT (844d904 : avant la lecture par
 * passages), lu par `git show` ; « après » : le fichier actuel, premier passage (start=0). Tokeniseur réel : celui du
 * GGUF de Flash-Next, comme scripts/mesure-outils.mjs (LUMEN_GGUF, LUMEN_TEST_PY) ; sinon une estimation.
 */
import './ts-ext.mjs'
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-mesure-web-'))
const CACHE = process.env.LUMEN_PAGES_WEB || path.join(os.tmpdir(), 'lumen-pages-web')
const REF = process.env.LUMEN_REF_AVANT || '844d904'
mkdirSync(CACHE, { recursive: true })
// Rien ne touche à ~/.lumen (compteurs des recherches)
process.env.LUMEN_ETAT_DIR = path.join(TMP, 'etat')
mkdirSync(process.env.LUMEN_ETAT_DIR, { recursive: true })
for (const k of ['LUMEN_BRAVE_CLE', 'LUMEN_MARGINALIA_CLE', 'LUMEN_MWMBL_CLE']) delete process.env[k]

const apres = await import(pathToFileURL(path.join(RACINE, 'agent', 'web.ts')).href)
const fichierAvant = path.join(TMP, 'web-avant.ts')
writeFileSync(fichierAvant, execFileSync('git', ['show', `${REF}:agent/web.ts`], { cwd: RACINE, encoding: 'utf8', maxBuffer: 1 << 24 }))
const avant = await import(pathToFileURL(fichierAvant).href)
const { tokensOf } = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'jetons.ts')).href)

const PAGES = [
  ['Presse : BBC News', 'presse-bbc', 'https://www.bbc.com/news/articles/ckreglqz01e2o'],
  ['Presse : franceinfo (podcast)', 'presse-franceinfo', 'https://www.franceinfo.fr/elections/edouard-philippe-le-syndrome-juppe-ou-chirac-on-off-episode-13_8324883.html'],
  ['Doc : MDN Array.map (fr)', 'doc-mdn', 'https://developer.mozilla.org/fr/docs/Web/JavaScript/Reference/Global_Objects/Array/map'],
  ['Doc : discord.py, introduction', 'doc-discordpy-intro', 'https://discordpy.readthedocs.io/en/stable/intro.html'],
  ['Doc : discord.py, commandes', 'doc-discordpy-commandes', 'https://discordpy.readthedocs.io/en/stable/ext/commands/commands.html'],
  ['GitHub : dépôt (README)', 'github-depot', 'https://github.com/vitejs/vite'],
  ['GitHub : ticket', 'github-ticket', 'https://github.com/vitejs/vite/issues/2003'],
  ['Forum : question d’aide', 'forum-aide', 'https://discuss.python.org/t/file-not-found-error-despite-file-just-been-created/110582'],
  ['Forum : longue discussion', 'forum-pep', 'https://discuss.python.org/t/pep-849-more-expressive-type-expressions/109189'],
]
const RECHERCHES = ['population de Mulhouse', 'python asyncio TaskGroup exception handling', 'discord.py slash commands hybrid']

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
if (process.argv.includes('--telecharger')) {
  for (const [, nom, url] of PAGES) {
    if (existsSync(path.join(CACHE, `${nom}.html`))) continue
    const r = await fetch(url, { headers: { 'User-Agent': 'Lumen/1.0 (assistant local)', Accept: 'text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1', 'Accept-Language': 'fr,en;q=0.8' } })
    console.log(`${nom} : ${r.status}`)
    if (r.ok) writeFileSync(path.join(CACHE, `${nom}.html`), await r.text())
    await sleep(1000)
  }
}

// ---------- Pages ----------
const cas = []
for (const [titre, nom, url] of PAGES) {
  const f = path.join(CACHE, `${nom}.html`)
  if (!existsSync(f)) continue
  const html = readFileSync(f, 'utf8')
  const page = (w) => {
    const x = w.extraire(html, url)
    return { url, demandee: url, titre: x.titre, description: x.description, langue: x.langue, texte: x.texte.slice(0, 200_000), liens: x.liens, type: 'text/html', octets: html.length, tronquee: false }
  }
  const pa = page(avant)
  const pb = page(apres)
  const lu = apres.pageEnTexte(pb, 0)
  // Toute la page, passage après passage (avant : impossible au-delà de 12 000 caractères)
  const passages = [lu.output]
  for (let s = lu.suite; s !== null && passages.length < 50; ) {
    const r = apres.pageEnTexte(pb, s)
    passages.push(r.output)
    s = r.suite
  }
  cas.push({ titre, html: html.length, avant: avant.pageEnTexte(pa), apres: lu.output, passages, texteAvant: pa.texte.length, texteApres: pb.texte.length })
}
if (!cas.length) {
  console.log(`Aucune page dans ${CACHE} : lancez d'abord « node scripts/mesure-web.mjs --telecharger ».`)
  process.exit(1)
}

// ---------- Recherches (gardées dans le cache : une seule série de vraies requêtes) ----------
const recherches = []
const fichierRecherches = path.join(CACHE, 'recherches.json')
if (process.argv.includes('--recherche') && !existsSync(fichierRecherches)) {
  const r = []
  for (const q of RECHERCHES) {
    const x = await apres.rechercher(q, { max: 5 })
    r.push({ question: x.question, resultats: x.resultats, notes: x.notes })
    await sleep(2000)
  }
  writeFileSync(fichierRecherches, JSON.stringify(r))
}
if (existsSync(fichierRecherches))
  for (const r of JSON.parse(readFileSync(fichierRecherches, 'utf8'))) recherches.push({ titre: `web_search « ${r.question} » (${r.resultats.length} résultats)`, avant: avant.formaterRecherche(r), apres: apres.formaterRecherche(r) })

// ---------- Compter ----------
const textes = [...cas.flatMap((c) => [c.avant, c.apres, c.passages.join('\n')]), ...recherches.flatMap((r) => [r.avant, r.apres])]
let reels = null
const py = process.env.LUMEN_TEST_PY || path.join(os.homedir(), 'Documents', 'projet', 'Ia-local', 'moteur', '.venv', 'bin', 'python')
const gguf = process.env.LUMEN_GGUF || path.join(os.homedir(), 'modeles-geants', 'flash-next-iq3_xxs', 'Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf')
if (existsSync(py) && existsSync(gguf)) {
  const entree = path.join(TMP, 'textes.json')
  writeFileSync(entree, JSON.stringify(textes))
  // En-tête du GGUF seulement (métadonnées et liste des tenseurs, pas les poids ; aucun moteur lancé)
  const prog = [
    'import json, sys',
    'from lumen_moteur.gguf import ouvrir',
    'from lumen_moteur.tokeniseur import Tokeniseur',
    'm = ouvrir(sys.argv[1])',
    't = Tokeniseur(m.meta)',
    'print(json.dumps({"famille": t.famille, "n": [len(t.encoder(x, speciaux=True)) for x in json.load(open(sys.argv[2]))]}))',
  ].join('\n')
  try {
    reels = JSON.parse(execFileSync(py, ['-c', prog, gguf, entree], { env: { ...process.env, PYTHONPATH: path.join(RACINE, 'moteur') }, encoding: 'utf8', maxBuffer: 1 << 24 }))
  } catch (e) {
    console.log(`(tokeniseur réel indisponible : ${String(e.message).split('\n')[0]})`)
  }
}
const n = (i) => (reels ? reels.n[i] : Math.round(tokensOf(textes[i])))
const sec = (t) => `${(t / 50).toFixed(t / 50 < 10 ? 1 : 0)} s`
const gain = (a, b) => `${b <= a ? '−' : '+'}${Math.abs(Math.round((1 - b / a) * 100))} %`
console.log(`Jetons : ${reels ? `tokeniseur réel (${reels.famille}, ${path.basename(gguf)})` : 'estimation (src/lib/jetons.ts)'}. Relecture à 50 jetons/s.`)
console.log(`Avant : agent/web.ts de ${REF} (12 000 caractères de texte d'un bloc, 20 liens, rien au-delà). Après : premier passage (start=0).\n`)
console.log('| Page | HTML (Ko) | Avant (car. / jetons) | Après, 1er passage (car. / jetons) | Gain | Relecture | Toute la page après (passages / jetons) |')
console.log('|---|---:|---:|---:|---:|---|---:|')
let totA = 0
let totB = 0
cas.forEach((c, k) => {
  const a = n(3 * k)
  const b = n(3 * k + 1)
  const t = n(3 * k + 2)
  totA += a
  totB += b
  console.log(`| ${c.titre} | ${Math.round(c.html / 1024)} | ${c.avant.length} / ${a} | ${c.apres.length} / ${b} | ${gain(a, b)} | ${sec(a)} → ${sec(b)} | ${c.passages.length} / ${t}${c.texteAvant > 12_000 ? ` (avant : ${c.texteAvant - 12_000} car. illisibles)` : ''} |`)
})
console.log(`| **Total** | | ${totA} | ${totB} | ${gain(totA, totB)} | ${sec(totA)} → ${sec(totB)} | |`)
if (recherches.length) {
  console.log('\n| Recherche | Avant (car. / jetons) | Après (car. / jetons) | Gain |')
  console.log('|---|---:|---:|---:|')
  const i0 = cas.length * 3
  recherches.forEach((r, k) => {
    const a = n(i0 + 2 * k)
    const b = n(i0 + 2 * k + 1)
    console.log(`| ${r.titre} | ${r.avant.length} / ${a} | ${r.apres.length} / ${b} | ${gain(a, b)} |`)
  })
}
if (process.argv.includes('--voir')) for (const c of cas) console.log(`\n===== ${c.titre} (après, 1er passage) =====\n${c.apres}`)
rmSync(TMP, { recursive: true, force: true })
