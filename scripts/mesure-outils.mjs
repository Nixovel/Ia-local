// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mesure avant / après des jetons envoyés au modèle par les outils de l'agent (agent/sortie.ts, agent/edition.ts,
 * agent/fichiers.ts) :
 *
 *   node scripts/mesure-outils.mjs            (estimations seules si le tokeniseur n'est pas trouvé)
 *
 * Tokeniseur réel : celui du GGUF de Flash-Next, lu dans son en-tête par lumen_moteur (aucun poids chargé, aucun moteur
 * lancé). LUMEN_GGUF : le GGUF (morceau 1) ; LUMEN_TEST_PY : le Python du moteur (avec « regex »).
 * Cas : pip install bavard, npm install (échec de node-gyp), trace d'erreur Python (réelle, Python lancé ici), pytest -v
 * avec 2 échecs, fichier de 1 500 lignes, dossier avec node_modules, correction d'une ligne dans un fichier de 400
 * lignes (write_file contre edit_file). « Avant » : ce que le pont envoyait (20 000 caractères de sortie, 200 Ko de
 * lecture, 300 entrées) ; « après » : ce qu'il envoie maintenant.
 */
import './ts-ext.mjs'
import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (...p) => import(pathToFileURL(path.join(RACINE, ...p)).href)
const so = await imp('agent', 'sortie.ts')
const ed = await imp('agent', 'edition.ts')
const fi = await imp('agent', 'fichiers.ts')
const { tokensOf } = await imp('src', 'lib', 'jetons.ts')
const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-mesure-outils-'))

// Avant : agent/bridge.ts et agent/proc.ts d'origine (40 000 premiers caractères collectés, 20 000 envoyés)
const MAX_OUT = 20_000
const clipAvant = (s) => (s.length > MAX_OUT ? `${s.slice(0, MAX_OUT)}\n… (${s.length - MAX_OUT} caractères tronqués)` : s)
const commandeAvant = (brut, code) => `${clipAvant(brut.slice(0, MAX_OUT * 2).trim() || '(aucune sortie)')}\n[code de sortie : ${code}]`
const commandeApres = async (brut, code) =>
  (await so.sortiePourOutil(brut, { pied: `\n[code de sortie : ${code}]`, enregistrer: (t) => fi.enregistrerSortie(t, path.join(TMP, 'sorties')), outil: 'read_file', shell: 'posix' })).output

// ---------- Sorties (formats fidèles aux vraies ; rien n'est téléchargé) ----------
const lettres = (n) => {
  let t = ''
  do {
    t += String.fromCharCode(97 + (n % 26))
    n = Math.floor(n / 26)
  } while (n)
  return t
}
const paquets = ['numpy', 'pandas', 'scipy', 'matplotlib', 'pillow', 'requests', 'urllib3', 'idna', 'certifi', 'charset-normalizer', 'python-dateutil', 'pytz', 'tzdata', 'six', 'packaging', 'pyparsing', 'kiwisolver', 'cycler', 'fonttools', 'contourpy', 'scikit-learn', 'joblib', 'threadpoolctl', 'jinja2', 'markupsafe', 'flask', 'werkzeug', 'click', 'itsdangerous', 'blinker']

function pipInstall() {
  const l = ['Using pip 25.3 from /workspace/.venv/lib/python3.13/site-packages/pip (python 3.13)', 'Looking in indexes: https://pypi.org/simple']
  paquets.forEach((p, i) => {
    const v = `${1 + (i % 4)}.${(i * 7) % 30}.${i % 5}`
    l.push(`Collecting ${p}`, `  Obtaining dependency information for ${p} from https://files.pythonhosted.org/packages/${lettres(i * 977)}/${p}-${v}-cp313-cp313-macosx_14_0_arm64.whl.metadata`)
    l.push(`  Downloading ${p}-${v}-cp313-cp313-macosx_14_0_arm64.whl.metadata (${(2 + i) * 1.3} kB)`)
    for (let k = 0; k < 6; k++) l.push(`  Created temporary directory: /tmp/pip-unpack-${lettres(i * 31 + k * 7)}${k}`)
    const mb = (1 + (i % 9) * 3.7).toFixed(1)
    // Barre réécrite sur place (« \r ») comme dans un terminal
    const barre = Array.from({ length: 12 }, (_, k) => `   ${'━'.repeat(k * 3)}${'╺'.repeat(36 - k * 3)} ${((mb * k) / 11).toFixed(1)}/${mb} MB ${(3 + k * 0.4).toFixed(1)} MB/s eta 0:00:${String(11 - k).padStart(2, '0')}`).join('\r')
    l.push(`Downloading ${p}-${v}-cp313-cp313-macosx_14_0_arm64.whl (${mb} MB)`, barre)
    for (let k = 0; k < 18; k++) l.push(`  Found link https://files.pythonhosted.org/packages/${lettres(i * 131 + k * 17)}/${p}-${1 + (k % 3)}.${k}.0.tar.gz (from https://pypi.org/simple/${p}/) (requires-python:>=3.${8 + (k % 4)}), version: ${1 + (k % 3)}.${k}.0`)
    l.push(`  Skipping link: none of the wheel's tags (cp313-cp313-manylinux_2_17_x86_64) are compatible (run pip debug --verbose to show compatible tags): https://files.pythonhosted.org/packages/${lettres(i * 7)}/${p}-${v}-cp313-cp313-manylinux_2_17_x86_64.whl`)
    if (i % 5 === 0) l.push(`Requirement already satisfied: ${paquets[(i + 3) % paquets.length]}>=1.0 in ./.venv/lib/python3.13/site-packages (from ${p}) (2.1.0)`)
  })
  l.push('WARNING: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) after connection broken by \'ReadTimeoutError("HTTPSConnectionPool(host=\'files.pythonhosted.org\', port=443): Read timed out. (read timeout=15)")\': /packages/scipy/')
  l.push('Building wheels for collected packages: kiwisolver', '  Running command Building wheel for kiwisolver (pyproject.toml)')
  for (let k = 0; k < 120; k++) l.push(`  clang -fno-strict-overflow -Wsign-compare -DNDEBUG -O3 -Wall -fPIC -I/workspace/.venv/include -c src/${lettres(k * 13)}.cpp -o build/temp.macosx-14.0-arm64-cpython-313/src/${lettres(k * 13)}.o -std=c++17`)
  l.push('  error: command \'/usr/bin/clang++\' failed with exit code 1', '  ERROR: Failed building wheel for kiwisolver', 'Failed to build kiwisolver')
  l.push('ERROR: Failed to build installable wheels for some pyproject.toml based projects (kiwisolver)')
  return l.join('\n')
}

function npmInstall() {
  const l = []
  const dep = ['inflight@1.0.6: This module is not supported, and leaks memory. Do not use it. Check out lru-cache if you want a good and tested way to coalesce async requests by a key value, which is much more comprehensive and powerful.', 'glob@7.2.3: Glob versions prior to v9 are no longer supported', 'rimraf@3.0.2: Rimraf versions prior to v4 are no longer supported', 'npmlog@6.0.2: This package is no longer supported.', 'are-we-there-yet@3.0.1: This package is no longer supported.', 'gauge@4.0.4: This package is no longer supported.', '@humanwhocodes/config-array@0.13.0: Use @eslint/config-array instead', 'eslint@8.57.1: This version is no longer supported. Please see https://eslint.org/version-support for other options.']
  for (const d of dep) l.push(`npm warn deprecated ${d}`)
  l.push('npm warn cleanup Failed to remove some directories [', "npm warn cleanup   [ '/projet/node_modules/sqlite3', [Error: ENOTEMPTY: directory not empty, rmdir '/projet/node_modules/sqlite3/build/Release'] ]", 'npm warn cleanup ]')
  l.push('npm error code 1', 'npm error path /projet/node_modules/sqlite3', 'npm error command failed', 'npm error command sh -c prebuild-install -r napi || node-gyp rebuild')
  l.push('npm error prebuild-install warn install No prebuilt binaries found (target=6 runtime=napi arch=arm64 libc= platform=darwin)')
  const infos = ['it worked if it ends with ok', 'using node-gyp@11.2.0', 'using node@26.14.0 | darwin | arm64', 'find Python using Python version 3.15.2 found at "/opt/homebrew/bin/python3"']
  for (const i of infos) l.push(`npm error gyp info ${i}`)
  for (let k = 0; k < 140; k++) l.push(`npm error gyp info spawn args [ '${['-f', 'make', '-I', '--depth=.', '-Goutput_dir=.', '--generator-output', 'build', '-Dlibrary=shared_library', '-Dvisibility=default'][k % 8]}', '/projet/node_modules/sqlite3/build/config.gypi${lettres(k)}' ]`)
  for (let k = 0; k < 160; k++) l.push(`npm error   CC(target) Release/obj.target/sqlite3/gyp/sqlite-autoconf-3500200/${lettres(k * 37)}.o`)
  l.push("npm error ../src/statement.cc:58:22: error: no matching function for call to 'Napi::Function::New'", "npm error    58 |     Napi::Function t = DefineClass(env, \"Statement\", {", 'npm error       |                      ^~~~~~~~~~~')
  for (let k = 0; k < 40; k++) l.push(`npm error ../node_modules/node-addon-api/napi.h:${1200 + k}:3: note: candidate function template not viable: requires ${k % 4} arguments, but 3 were provided`)
  l.push('npm error 1 error generated.', 'npm error make: *** [Release/obj.target/node_sqlite3/src/statement.o] Error 1', 'npm error gyp ERR! build error', 'npm error gyp ERR! stack Error: `make` failed with exit code: 2', 'npm error gyp ERR! stack at ChildProcess.<anonymous> (/opt/homebrew/lib/node_modules/npm/node_modules/node-gyp/lib/build.js:216:23)', 'npm error gyp ERR! System Darwin 27.2.0', 'npm error gyp ERR! node -v v26.14.0', 'npm error gyp ERR! not ok')
  l.push('npm error A complete log of this run can be found in: /Users/u/.npm/_logs/2026-12-11T10_00_00_000Z-debug-0.log')
  return l.join('\n')
}

function tracePython() {
  // Une vraie trace : Python lancé ici sur un petit programme (journal puis exception chaînée dans une pile d'appels)
  const f = path.join(TMP, 'traitement.py')
  writeFileSync(
    f,
    [
      'import json, logging, sys',
      'logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(name)s: %(message)s")',
      'log = logging.getLogger("import")',
      'def lire(t, i):',
      '    return json.loads(t)',
      'def normaliser(lot, i):',
      '    try:',
      '        return [lire(x, i) for x in lot]',
      '    except json.JSONDecodeError as e:',
      '        raise ValueError(f"lot {i} illisible") from e',
      'def etape(lots, i):',
      '    return normaliser(lots[i], i)',
      'def pipeline(lots):',
      '    out = []',
      '    for i in range(len(lots)):',
      '        log.info("lot %d : %d enregistrements, colonnes %s", i, len(lots[i]), ",".join(sorted(["id", "nom", "prix", "stock"])))',
      '        out += etape(lots, i)',
      '    return out',
      'def main():',
      '    lots = [["{\\"id\\": %d}" % k for k in range(3)] for _ in range(400)]',
      '    lots[397] = ["{\\"id\\": 1}", "pas du json"]',
      '    return pipeline(lots)',
      'if __name__ == "__main__":',
      '    main()',
    ].join('\n'),
  )
  const r = spawnSync('python3', [f], { encoding: 'utf8', cwd: TMP })
  return { texte: (r.stdout + r.stderr).replaceAll(TMP, '/workspace'), code: r.status ?? 1 }
}

function pytestVerbeux() {
  const l = ['============================= test session starts ==============================', 'platform darwin -- Python 3.13.1, pytest-8.4.2, pluggy-1.6.0 -- /projet/.venv/bin/python', 'cachedir: .pytest_cache', 'rootdir: /projet', 'configfile: pyproject.toml', 'plugins: cov-6.0.0, anyio-4.8.0', 'collecting ... collected 240 items', '']
  const modules = ['test_api', 'test_auth', 'test_calcul', 'test_export', 'test_import', 'test_modeles', 'test_panier', 'test_utils']
  const echecs = new Set([57, 203])
  for (let k = 0; k < 240; k++) {
    const m = modules[Math.floor(k / 30)]
    const nom = `test_${['creer', 'lire', 'modifier', 'supprimer', 'lister', 'valider', 'refuser', 'convertir'][k % 8]}_${lettres(k * 11)}`
    l.push(`tests/${m}.py::${nom} ${echecs.has(k) ? 'FAILED' : 'PASSED'}${' '.repeat(Math.max(1, 60 - m.length - nom.length))}[${String(Math.round(((k + 1) / 240) * 100)).padStart(3)}%]`)
  }
  l.push('', '=================================== FAILURES ===================================', '__________________________ test_modifier_ciup ___________________________', '', '    def test_modifier_ciup():', '        panier = Panier()', '        panier.ajouter("pomme", 3)', '>       assert panier.total(remise=0.1) == 2.7', 'E       AssertionError: assert 3.0 == 2.7', 'E        +  where 3.0 = <bound method Panier.total of <app.panier.Panier object at 0x10b2c3d90>>(remise=0.1)', 'E        +    where <bound method Panier.total ...> = <app.panier.Panier object at 0x10b2c3d90>.total', '', 'tests/test_calcul.py:42: AssertionError')
  l.push('__________________________ test_lister_ghmb ___________________________', '', '    def test_lister_ghmb():', '        r = client.get("/api/produits?page=2")', '>       assert r.json()["suivant"] is None', "E       KeyError: 'suivant'", '', 'tests/test_panier.py:88: KeyError')
  l.push('=========================== short test summary info ============================', 'FAILED tests/test_calcul.py::test_modifier_ciup - AssertionError: assert 3.0 == 2.7', "FAILED tests/test_panier.py::test_lister_ghmb - KeyError: 'suivant'", '======================== 2 failed, 238 passed in 4.31s =========================')
  return l.join('\n')
}

// ---------- Les cas ----------
const cas = []
for (const [nom, brut, code] of [['pip install -v (bavard)', pipInstall(), 1], ['npm install (échec node-gyp)', npmInstall(), 1], ['pytest -v, 2 échecs', pytestVerbeux(), 1]])
  cas.push({ nom, avant: commandeAvant(brut, code), apres: await commandeApres(brut, code), brut: brut.length })
{
  const t = tracePython()
  cas.splice(2, 0, { nom: 'trace d\'erreur Python (réelle)', avant: commandeAvant(t.texte, t.code), apres: await commandeApres(t.texte, t.code), brut: t.texte.length })
}
{
  // Fichier de 1 500 lignes : les 1 500 premières de src/chat.ts
  const f = path.join(TMP, 'chat-1500.ts')
  writeFileSync(f, readFileSync(path.join(RACINE, 'src', 'chat.ts'), 'utf8').split('\n').slice(0, 1500).join('\n') + '\n')
  const r = await fi.lireFichier(f, {})
  cas.push({ nom: 'read_file, fichier de 1 500 lignes', avant: r.complet ?? r.output, apres: r.output })
}
for (const [nom, d] of [['list_dir, projet avec node_modules', RACINE], ['list_dir, dans node_modules', path.join(RACINE, 'node_modules')]]) {
  const r = await fi.listerDossier(d, {})
  cas.push({ nom, avant: (r.complet ?? r.output).replaceAll(RACINE, '/projet/'), apres: r.output.replaceAll(RACINE, '/projet/') })
}

// Correction d'une ligne dans un fichier de 400 lignes : ce que le modèle ÉCRIT (l'appel) et ce qu'il RELIT (le résultat)
const appel = (nom, args) =>
  `<tool_call>\n<function=${nom}>\n${Object.entries(args).map(([k, v]) => `<parameter=${k}>\n${v}\n</parameter>`).join('\n')}\n</function>\n</tool_call>`
const source = readFileSync(path.join(RACINE, 'agent', 'bridge.ts'), 'utf8').split('\n').slice(0, 400).join('\n') + '\n'
const fichier = path.join(TMP, 'bridge.ts')
writeFileSync(fichier, source)
const ancienne = "      const timeout = Math.min(300, Math.max(1, Number(a.timeout) || 60)) * 1000"
const nouvelle = "      const timeout = Math.min(600, Math.max(1, Number(a.timeout) || 120)) * 1000"
if (!source.includes(ancienne)) throw new Error('ligne de référence introuvable dans agent/bridge.ts')
const ecritAvant = appel('write_file', { path: 'agent/bridge.ts', content: source.replace(ancienne, nouvelle) })
const luAvant = `Remplacé : ${fichier.replace(TMP, '/projet/agent')} (${Buffer.byteLength(source)} octets)`
const args = { path: 'agent/bridge.ts', old_string: ancienne, new_string: nouvelle }
const ecritApres = appel('edit_file', args)
const luApres = (await fi.editerFichier(fichier, args)).output.replace(TMP, '/projet/agent')

// ---------- Compter ----------
const textes = [...cas.flatMap((c) => [c.avant, c.apres]), ecritAvant, luAvant, ecritApres, luApres]
let reels = null
const py = process.env.LUMEN_TEST_PY || path.join(os.homedir(), 'Documents', 'projet', 'Ia-local', 'moteur', '.venv', 'bin', 'python')
const gguf = process.env.LUMEN_GGUF || path.join(os.homedir(), 'modeles-geants', 'flash-next-iq3_xxs', 'Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf')
if (existsSync(py) && existsSync(gguf)) {
  const entree = path.join(TMP, 'textes.json')
  writeFileSync(entree, JSON.stringify(textes))
  // En-tête du GGUF seulement (lumen_moteur.gguf.ouvrir lit les métadonnées et la liste des tenseurs, pas les poids)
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
const est = (s) => Math.round(s.length / 3.5)
const sec = (t, debit) => `${(t / debit).toFixed(t / debit < 10 ? 1 : 0)} s`
console.log(`Jetons : ${reels ? `tokeniseur réel (${reels.famille}, ${path.basename(gguf)})` : 'estimation (src/lib/jetons.ts)'} ; « car./3,5 » pour comparaison. Relecture à 50 jetons/s, écriture à 9 jetons/s.\n`)
console.log('| Cas | Avant (car.) | Après (car.) | Avant (jetons) | Après (jetons) | Gain | Relecture avant → après |')
console.log('|---|---:|---:|---:|---:|---:|---|')
cas.forEach((c, k) => {
  const a = n(2 * k)
  const b = n(2 * k + 1)
  console.log(`| ${c.nom} | ${c.avant.length} | ${c.apres.length} | ${a} (≈${est(c.avant)}) | ${b} (≈${est(c.apres)}) | ${b <= a ? '−' : '+'}${Math.abs(Math.round((1 - b / a) * 100))} % | ${sec(a, 50)} → ${sec(b, 50)} |`)
})
const i0 = cas.length * 2
const [wA, rA, wB, rB] = [n(i0), n(i0 + 1), n(i0 + 2), n(i0 + 3)]
console.log(`\nCorrection d'une ligne dans un fichier de 400 lignes (${source.length} caractères) :`)
console.log('| | Écrit par le modèle (jetons) | Relu (jetons) | Temps (écriture 9/s + relecture 50/s) |')
console.log('|---|---:|---:|---:|')
console.log(`| write_file | ${wA} (≈${est(ecritAvant)}) | ${rA} | ${sec(wA / 9 + rA / 50, 1)} |`)
console.log(`| edit_file | ${wB} (≈${est(ecritApres)}) | ${rB} | ${sec(wB / 9 + rB / 50, 1)} |`)
if (process.argv.includes('--voir')) for (const c of cas) console.log(`\n===== ${c.nom} (après) =====\n${c.apres}`)
if (process.argv.includes('--voir')) console.log(`\n===== edit_file (relu) =====\n${luApres}`)
rmSync(TMP, { recursive: true, force: true })
