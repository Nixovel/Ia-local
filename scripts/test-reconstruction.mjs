// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Essais de la mise à jour au lancement (scripts/reconstruction.mjs, agent/reconstruction.ts), dans un dossier
 * temporaire avec un faux projet : faux Vite (vite build écrit un index.html), faux npm (npm ci installe un faux Vite
 * à la version du package-lock.json), faux Python du moteur. Rien n'est téléchargé ni construit pour de vrai, aucun
 * port de Lumen n'est touché (ports libres pris au hasard).
 *
 *   node scripts/test-reconstruction.mjs
 */
import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import * as R from './reconstruction.mjs'

const ICI = path.dirname(fileURLToPath(import.meta.url))
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lumen-reconstruction-'))
const outils = path.join(tmp, 'outils')
const APPELS = path.join(tmp, 'appels.log')
const WIN = process.platform === 'win32'
const sha256 = (x) => createHash('sha256').update(x).digest('hex')
const lire = (f) => fs.readFileSync(f, 'utf8')
const appels = () => (fs.existsSync(APPELS) ? lire(APPELS).trim().split('\n').filter(Boolean) : [])
const attendre = (ms) => new Promise((r) => setTimeout(r, ms))

// ── Faux outils ──────────────────────────────────────────────────────────────────────────────────────────────────

fs.mkdirSync(outils, { recursive: true })
// Faux Vite : « vite build --outDir X » écrit X/index.html (version des sources et du Vite installé)
fs.writeFileSync(
  path.join(outils, 'vite.js'),
  `import fs from 'node:fs'
import path from 'node:path'
const args = process.argv.slice(2)
fs.appendFileSync(process.env.FAUX_APPELS, 'vite ' + args.join(' ') + '\\n')
if (args[0] !== 'build') process.exit(2)
if (process.env.FAUX_VITE_LENT) await new Promise((r) => setTimeout(r, Number(process.env.FAUX_VITE_LENT)))
if (fs.existsSync('ECHEC-CONSTRUCTION')) { console.error('erreur de construction simulée'); process.exit(1) }
const i = args.indexOf('--outDir')
const sortie = path.resolve(i >= 0 ? args[i + 1] : 'dist')
fs.rmSync(sortie, { recursive: true, force: true })
fs.mkdirSync(sortie, { recursive: true })
const sources = fs.readFileSync('src/main.ts', 'utf8').trim()
const vite = fs.readFileSync(path.join('node_modules', 'vite', 'VERSION'), 'utf8').trim()
fs.writeFileSync(path.join(sortie, 'index.html'), '<!-- ' + sources + ' | vite ' + vite + ' -->')
console.log('construit dans ' + sortie)
`,
)
// Faux npm : « npm ci » installe le faux Vite à la version de package-lock.json, et un lien « file: » comme npm
// (relatif ; absolu, comme une jonction Windows, avec FAUX_LIEN_ABSOLU)
const NPM = path.join(outils, 'npm-cli.js')
fs.writeFileSync(
  NPM,
  `import fs from 'node:fs'
import path from 'node:path'
const args = process.argv.slice(2)
fs.appendFileSync(process.env.FAUX_APPELS, 'npm ' + args.join(' ') + ' | dossier=' + path.basename(process.cwd()) + ' | NODE_ENV=' + (process.env.NODE_ENV ?? '') + '\\n')
if (args[0] !== 'ci') process.exit(2)
if (process.env.FAUX_NPM_ECHEC) { console.error('npm ERR! réseau injoignable (simulé)'); process.exit(1) }
const lock = JSON.parse(fs.readFileSync('package-lock.json', 'utf8'))
const version = lock.packages['node_modules/vite'].version
fs.rmSync('node_modules', { recursive: true, force: true })
fs.mkdirSync('node_modules/vite/bin', { recursive: true })
fs.writeFileSync('node_modules/vite/package.json', JSON.stringify({ name: 'vite', version }))
fs.writeFileSync('node_modules/vite/VERSION', version)
fs.copyFileSync(${JSON.stringify(path.join(outils, 'vite.js'))}, 'node_modules/vite/bin/vite.js')
fs.symlinkSync(process.env.FAUX_LIEN_ABSOLU ? path.resolve('stubs/sharp') : path.join('..', 'stubs', 'sharp'), 'node_modules/sharp', 'junction')
fs.writeFileSync('node_modules/.package-lock.json', JSON.stringify({ name: 'faux-lumen', lockfileVersion: 3, packages: {
  'node_modules/vite': { version, dev: true },
  'node_modules/sharp': { resolved: 'stubs/sharp', link: true },
} }))
console.log('installé : vite ' + version)
`,
)

function ecrireVerrou(racine, version) {
  const lock = {
    name: 'faux-lumen',
    lockfileVersion: 3,
    requires: true,
    packages: {
      '': { name: 'faux-lumen', devDependencies: { vite: version } },
      'node_modules/vite': { version, dev: true },
      'node_modules/sharp': { resolved: 'stubs/sharp', link: true },
      // paquet facultatif d'un autre système : jamais installé ici, ne doit pas rendre node_modules « périmé »
      'node_modules/@rolldown/binding-autre': { version: '1.0.0', optional: true, os: ['aix'], cpu: ['ppc64'] },
      'stubs/sharp': {},
    },
  }
  fs.writeFileSync(path.join(racine, 'package-lock.json'), JSON.stringify(lock, null, 2))
}

process.env.FAUX_APPELS = APPELS // aussi pour le plugin Vite, qui lit process.env
const envBase = { ...process.env, LUMEN_NPM_CLI: NPM, FAUX_APPELS: APPELS, LUMEN_RECONSTRUCTION: '', LUMEN_RECONSTRUCTION_RELANCE: '', LUMEN_HOME: '' }

function creerProjet(nom) {
  const racine = path.join(tmp, nom)
  for (const d of ['src', 'public', 'agent', 'stubs/sharp']) fs.mkdirSync(path.join(racine, d), { recursive: true })
  fs.writeFileSync(path.join(racine, 'package.json'), JSON.stringify({ name: 'faux-lumen', private: true, type: 'module' }))
  ecrireVerrou(racine, '1.0.0')
  fs.writeFileSync(path.join(racine, 'index.html'), '<div id="root"></div>')
  fs.writeFileSync(path.join(racine, 'vite.config.ts'), 'export default {}\n')
  fs.writeFileSync(path.join(racine, 'src', 'main.ts'), 'version 1\n')
  fs.writeFileSync(path.join(racine, 'stubs', 'sharp', 'index.js'), 'export default null\n')
  execFileSync(process.execPath, [NPM, 'ci'], { cwd: racine, env: envBase, stdio: 'ignore' }) // installation de départ
  fs.writeFileSync(APPELS, '')
  return racine
}

function portLibre() {
  return new Promise((resolve) => {
    const s = net.createServer()
    s.listen(0, '127.0.0.1', () => {
      const { port } = s.address()
      s.close(() => resolve(port))
    })
  })
}

async function lancer(racine, { env = {}, ...options } = {}) {
  const messages = []
  const r = await R.preparer({
    racine,
    log: (m) => messages.push(m),
    avertir: (m) => messages.push(`ATTENTION ${m}`),
    pauseEchecMs: 0,
    ...options,
    env: { ...envBase, ...env },
  })
  await r.nettoyage
  return { ...r, messages }
}

let reussis = 0
let sautes = 0
async function essai(nom, fn) {
  try {
    const r = await fn()
    if (r === 'saute') {
      sautes++
      console.log(`  - ${nom} (sauté sur ce système)`)
    } else {
      reussis++
      console.log(`  ✓ ${nom}`)
    }
  } catch (e) {
    console.error(`  ✗ ${nom}\n${e?.stack ?? e}`)
    process.exitCode = 1
  }
}

console.log('\nMise à jour au lancement (scripts/reconstruction.mjs)\n')
const racine = creerProjet('projet')
const dist = path.join(racine, 'dist')

try {
  await essai('dist/ absent → construction, puis marque de dist/ ; dépendances reconnues sans npm ci', async () => {
    const r = await lancer(racine)
    assert.deepEqual(r.fait, ['interface'])
    assert.deepEqual(r.echecs, [])
    assert.match(lire(path.join(dist, 'index.html')), /version 1 \| vite 1\.0\.0/)
    const marque = JSON.parse(lire(path.join(dist, R.MARQUE)))
    assert.equal(marque.empreinte, R.diagnostiquer(racine).interface.empreinte)
    assert.deepEqual(appels(), ['vite build --outDir .lumen-dist-nouveau --emptyOutDir'])
    // node_modules jugé d'après le verrou caché de npm, puis tamponné
    assert.equal(JSON.parse(lire(path.join(racine, 'node_modules', '.lumen-dependances.json'))).empreinte, sha256(fs.readFileSync(path.join(racine, 'package-lock.json'))))
    assert.ok(!fs.existsSync(path.join(racine, '.lumen-dist-nouveau')) && !fs.existsSync(path.join(racine, '.lumen-corbeille')))
    assert.ok(fs.existsSync(path.join(racine, 'build.log')))
  })

  await essai('dist/ à jour → rien (un « touch » sans changement non plus)', async () => {
    const avant = appels().length
    const maintenant = new Date()
    fs.utimesSync(path.join(racine, 'src', 'main.ts'), maintenant, maintenant)
    fs.writeFileSync(path.join(racine, 'src', '.DS_Store'), 'bruit du Finder')
    const r = await lancer(racine)
    assert.deepEqual(r.fait, [])
    assert.deepEqual(r.messages, [])
    assert.equal(appels().length, avant)
    assert.equal(R.diagnostiquer(racine).travail, false)
  })

  await essai('source modifiée → reconstruction, page « Lumen se met à jour » sur le port pendant ce temps', async () => {
    fs.writeFileSync(path.join(racine, 'src', 'main.ts'), 'version 2\n')
    const port = await portLibre()
    const enCours = lancer(racine, { port, env: { FAUX_VITE_LENT: '1500' } })
    let page = null
    for (let i = 0; i < 40 && !page; i++) {
      await attendre(50)
      try {
        page = await fetch(`http://127.0.0.1:${port}/`)
      } catch {
        /* pas encore */
      }
    }
    assert.ok(page, 'la page d’attente ne répond pas')
    assert.equal(page.status, 200)
    assert.equal(page.headers.get('x-lumen-attente'), '1')
    assert.match(decodeURIComponent(page.headers.get('x-lumen-etape') ?? ''), /Construction/)
    assert.match(await page.text(), /Lumen se met à jour/)
    const autre = await fetch(`http://127.0.0.1:${port}/lumen/api/version`)
    assert.equal(autre.status, 503)
    const r = await enCours
    assert.deepEqual(r.fait, ['interface'])
    assert.match(lire(path.join(dist, 'index.html')), /version 2/)
    // le port est rendu : Vite pourra s'y installer (--strictPort)
    await new Promise((resolve, reject) => {
      const s = net.createServer().once('error', reject)
      s.listen(port, '127.0.0.1', () => s.close(resolve))
    })
  })

  await essai('construction en échec → ancien dist/ gardé et servi, avertissement clair, pas de nouvel essai aussitôt', async () => {
    const marqueAvant = lire(path.join(dist, R.MARQUE))
    fs.writeFileSync(path.join(racine, 'src', 'main.ts'), 'version 3\n')
    fs.writeFileSync(path.join(racine, 'ECHEC-CONSTRUCTION'), '')
    let r = await lancer(racine)
    assert.deepEqual(r.echecs, ['interface'])
    assert.match(lire(path.join(dist, 'index.html')), /version 2/)
    assert.equal(lire(path.join(dist, R.MARQUE)), marqueAvant)
    assert.ok(r.messages.some((m) => m.startsWith('ATTENTION') && m.includes("l'ancienne version est servie") && m.includes('build.log')))
    assert.ok(!fs.existsSync(path.join(racine, '.lumen-dist-nouveau')))
    assert.match(lire(path.join(racine, 'build.log')), /erreur de construction simulée/)
    // relancé aussitôt : pas d'attente pour un essai voué à échouer (ni page d'attente, ni journal effacé)
    const avant = appels().length
    const port = await portLibre()
    let pageOuverte = false
    const sonde = setInterval(() => fetch(`http://127.0.0.1:${port}/`).then(() => (pageOuverte = true), () => {}), 5)
    r = await lancer(racine, { port })
    clearInterval(sonde)
    assert.equal(appels().length, avant)
    assert.equal(pageOuverte, false)
    assert.ok(r.messages.some((m) => /a échoué il y a \d+ min/.test(m)))
    assert.ok(!r.messages.some((m) => m.startsWith('Nouvelle version')))
    assert.match(lire(path.join(racine, 'build.log')), /erreur de construction simulée/)
    // corrigé, et LUMEN_RECONSTRUCTION=forcer : nouvel essai tout de suite
    fs.rmSync(path.join(racine, 'ECHEC-CONSTRUCTION'))
    r = await lancer(racine, { env: { LUMEN_RECONSTRUCTION: 'forcer' } })
    assert.deepEqual(r.fait, ['interface'])
    assert.match(lire(path.join(dist, 'index.html')), /version 3/)
  })

  await essai('package-lock.json changé → npm ci (simulé) à part, node_modules échangé, puis reconstruction et relance', async () => {
    ecrireVerrou(racine, '2.0.0')
    const r = await lancer(racine, { dansVite: true, env: { NODE_ENV: 'production' } })
    assert.deepEqual(r.fait, ['dependances', 'interface'])
    assert.equal(r.relancer, true)
    const npm = appels().find((a) => a.startsWith('npm '))
    assert.match(npm, /^npm ci --include=dev .*\| dossier=\.lumen-installation \| NODE_ENV=$/)
    assert.equal(lire(path.join(racine, 'node_modules', 'vite', 'VERSION')), '2.0.0')
    assert.match(lire(path.join(dist, 'index.html')), /version 3 \| vite 2\.0\.0/)
    assert.equal(JSON.parse(lire(path.join(racine, 'node_modules', '.lumen-dependances.json'))).empreinte, sha256(fs.readFileSync(path.join(racine, 'package-lock.json'))))
    assert.equal(fs.realpathSync(path.join(racine, 'node_modules', 'sharp')), fs.realpathSync(path.join(racine, 'stubs', 'sharp')))
    // ancien node_modules et ancien dist/ supprimés après coup, sans faire attendre Lumen
    for (const reste of ['.lumen-installation', '.lumen-corbeille', '.lumen-reconstruction.verrou']) assert.ok(!fs.existsSync(path.join(racine, reste)), reste)
    assert.equal(R.diagnostiquer(racine).travail, false)
  })

  await essai('npm ci en échec → node_modules intact, ancien dist/ servi, pas de nouvel essai aussitôt', async () => {
    ecrireVerrou(racine, '3.0.0')
    const avantDist = lire(path.join(dist, 'index.html'))
    const constructions = appels().filter((a) => a.startsWith('vite')).length
    let r = await lancer(racine, { env: { FAUX_NPM_ECHEC: '1' } })
    assert.deepEqual(r.echecs, ['dependances'])
    assert.equal(lire(path.join(racine, 'node_modules', 'vite', 'VERSION')), '2.0.0')
    assert.equal(lire(path.join(dist, 'index.html')), avantDist)
    assert.equal(appels().filter((a) => a.startsWith('vite')).length, constructions) // l'interface suit les dépendances installées
    assert.ok(r.messages.some((m) => m.includes('npm ci a échoué')))
    assert.ok(!fs.existsSync(path.join(racine, '.lumen-installation')))
    const avant = appels().length
    r = await lancer(racine, { env: { FAUX_NPM_ECHEC: '1' } })
    assert.equal(appels().length, avant)
    assert.ok(r.messages.some((m) => m.includes("l'installation des nouvelles dépendances a échoué il y a")))
  })

  await essai('lien « file: » absolu (jonction Windows) refait vers le dossier de Lumen après l’échange', async () => {
    ecrireVerrou(racine, '4.0.0')
    const r = await lancer(racine, { env: { FAUX_LIEN_ABSOLU: '1', LUMEN_RECONSTRUCTION: 'forcer' } })
    assert.deepEqual(r.fait, ['dependances', 'interface'])
    const cible = fs.readlinkSync(path.join(racine, 'node_modules', 'sharp'))
    assert.ok(path.isAbsolute(cible) && !cible.includes('.lumen-installation'), cible)
    assert.equal(fs.realpathSync(path.join(racine, 'node_modules', 'sharp')), fs.realpathSync(path.join(racine, 'stubs', 'sharp')))
  })

  await essai('Windows : bibliothèques natives en service déplacées avant l’échange, remises si l’échange est abandonné', async () => {
    const natif = path.join(racine, 'node_modules', '@rolldown', 'binding-win32-x64-msvc', 'rolldown-binding.win32-x64-msvc.node')
    fs.mkdirSync(path.dirname(natif), { recursive: true })
    fs.writeFileSync(natif, 'binaire')
    const deplaces = R.deplacerBibliotheques(racine, [natif])
    assert.equal(deplaces.length, 1)
    assert.ok(!fs.existsSync(natif) && fs.existsSync(deplaces[0].vers))
    R.remettreBibliotheques(deplaces)
    assert.equal(lire(natif), 'binaire')
    assert.equal(R.deplacerBibliotheques(racine, [path.join(racine, 'introuvable.node')]), null)
    // dans la mise à jour : déplacé, puis node_modules échangé
    ecrireVerrou(racine, '5.0.0')
    const r = await lancer(racine, { bibliotheques: [natif] })
    assert.deepEqual(r.fait, ['dependances', 'interface'])
    assert.ok(!fs.existsSync(natif))
    assert.equal(lire(path.join(racine, 'node_modules', 'vite', 'VERSION')), '5.0.0')
    // processus réel : rien de chargé depuis node_modules par ce Node (pas de Vite)
    assert.deepEqual(R.bibliothequesChargees(path.join(racine, 'node_modules')), [])
  })

  await essai('moteur : exigences changées → contrôle, pip install (simulé) si besoin, puis tampon', async () => {
    if (WIN) return 'saute'
    const systeme = process.platform === 'darwin' ? 'mac' : 'linux'
    const moteur = path.join(racine, 'moteur')
    fs.mkdirSync(path.join(moteur, 'outils'), { recursive: true })
    fs.mkdirSync(path.join(moteur, '.venv', 'bin'), { recursive: true })
    fs.writeFileSync(path.join(moteur, 'outils', 'controle_installation.py'), '# faux\n')
    fs.writeFileSync(path.join(moteur, `requirements-${systeme}.txt`), 'numpy==2.5.5\n')
    const aJour = path.join(tmp, 'venv-a-jour')
    const python = path.join(moteur, '.venv', 'bin', 'python')
    fs.writeFileSync(
      python,
      `#!/bin/sh
echo "python $*" >> "${APPELS}"
case "$1" in
  *controle_installation.py) if [ -f "${aJour}" ]; then echo "Python 3.13, NumPy 2.5.5"; exit 0; else echo "numpy 2.5.4 au lieu de 2.5.5"; exit 1; fi ;;
  -m) touch "${aJour}"; exit 0 ;;
esac
exit 3
`,
    )
    fs.chmodSync(python, 0o755)
    let r = await lancer(racine)
    assert.deepEqual(r.fait, ['moteur'])
    assert.ok(appels().some((a) => /^python -m pip install --disable-pip-version-check --no-input --only-binary=:all: -r .*requirements-/.test(a)))
    assert.ok(fs.existsSync(path.join(moteur, '.venv', '.lumen-exigences.json')))
    // ensuite : plus aucun appel à Python tant que les exigences ne changent pas
    const avant = appels().length
    r = await lancer(racine)
    assert.equal(appels().length, avant)
    // exigences changées mais paquets déjà bons : contrôle seulement, pas de pip
    fs.appendFileSync(path.join(moteur, `requirements-${systeme}.txt`), 'regex==2026.11.25\n')
    r = await lancer(racine)
    assert.deepEqual(r.fait, [])
    const nouveaux = appels().slice(avant)
    assert.equal(nouveaux.length, 1)
    assert.match(nouveaux[0], /controle_installation\.py --exigences/)
  })

  await essai('ggml : fichier différent de SHA256SUMS → avertissement ; conforme → tamponné', async () => {
    const systeme = WIN ? 'windows' : process.platform === 'darwin' ? 'darwin' : 'linux'
    const arch = process.arch === 'arm64' ? 'arm64' : 'x64'
    const dossier = path.join(racine, 'moteur', 'ggml', `build-${systeme}-${arch}`)
    fs.mkdirSync(dossier, { recursive: true })
    fs.writeFileSync(path.join(dossier, 'ggml-base.dll'), 'ancienne version')
    fs.writeFileSync(path.join(dossier, 'SHA256SUMS'), `${sha256('nouvelle version')}  ggml-base.dll\n`)
    let r = await lancer(racine)
    assert.ok(r.messages.some((m) => m.includes(`moteur/ggml/build-${systeme}-${arch}`) && m.includes('ggml-base.dll')))
    fs.writeFileSync(path.join(dossier, 'ggml-base.dll'), 'nouvelle version')
    r = await lancer(racine)
    assert.deepEqual(r.messages, [])
    assert.ok(JSON.parse(lire(path.join(racine, 'node_modules', '.lumen-ggml.json')))[`build-${systeme}-${arch}`])
  })

  await essai('verrou : un second lancement attend la fin du premier', async () => {
    fs.writeFileSync(path.join(racine, 'src', 'main.ts'), 'version 4\n')
    const occupant = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { stdio: 'ignore' })
    fs.writeFileSync(path.join(racine, '.lumen-reconstruction.verrou'), JSON.stringify({ pid: occupant.pid }))
    setTimeout(() => {
      occupant.kill()
      fs.rmSync(path.join(racine, '.lumen-reconstruction.verrou'), { force: true })
    }, 1200)
    const t = Date.now()
    const r = await lancer(racine)
    assert.ok(Date.now() - t >= 1000)
    assert.ok(r.messages.some((m) => m.includes('Une autre mise à jour de Lumen est en cours')))
    assert.deepEqual(r.fait, ['interface'])
  })

  await essai('plugin Vite : rien en développement, marque à chaque vite build, préparation en mode aperçu', async () => {
    let plugin
    try {
      plugin = (await import(pathToFileURL(path.join(ICI, '..', 'agent', 'reconstruction.ts')).href)).reconstruction()
    } catch {
      return 'saute' // Node sans lecture directe du TypeScript (avant 22.18)
    }
    fs.writeFileSync(path.join(racine, 'src', 'main.ts'), 'version 5\n')
    const avant = appels().length
    const cfg = (port) => ({ root: racine, build: { outDir: 'dist' }, preview: { port, host: '127.0.0.1' } })
    // `vite` (développement) : rien, même avec dist/ périmé
    plugin.config({}, { command: 'serve', mode: 'development' })
    await plugin.configResolved(cfg(await portLibre()))
    plugin.buildStart()
    assert.equal(appels().length, avant)
    assert.equal(R.diagnostiquer(racine).interface.aConstruire, true)
    // `vite build` : marque du dossier construit
    const p2 = (await import(pathToFileURL(path.join(ICI, '..', 'agent', 'reconstruction.ts')).href)).reconstruction()
    const sortie = path.join(racine, 'sortie-essai')
    fs.mkdirSync(sortie, { recursive: true })
    fs.writeFileSync(path.join(sortie, 'index.html'), '<!-- essai -->')
    p2.config({}, { command: 'build', mode: 'production' })
    await p2.configResolved({ ...cfg(0), build: { outDir: 'sortie-essai' } })
    p2.buildStart()
    p2.writeBundle()
    assert.equal(JSON.parse(lire(path.join(sortie, R.MARQUE))).empreinte, R.diagnostiquer(racine).interface.empreinte)
    // `vite preview` : préparé avant de servir
    const p3 = (await import(pathToFileURL(path.join(ICI, '..', 'agent', 'reconstruction.ts')).href)).reconstruction()
    p3.config({}, { command: 'serve', mode: 'production', isPreview: true })
    const [journal, avertissement] = [console.log, console.warn]
    console.log = console.warn = () => {}
    try {
      await p3.configResolved(cfg(await portLibre())) // le plugin lit process.env (FAUX_APPELS pour le faux Vite)
    } finally {
      console.log = journal
      console.warn = avertissement
    }
    assert.match(lire(path.join(dist, 'index.html')), /version 5/)
  })

  await essai('relance après un nouveau node_modules : le nouveau serveur sert, le premier le suit et transmet Ctrl-C', async () => {
    if (WIN) return 'saute'
    const script = path.join(tmp, 'serveur-relais.mjs')
    fs.writeFileSync(
      script,
      `import http from 'node:http'
import { relancerServeur } from ${JSON.stringify(pathToFileURL(path.join(ICI, 'reconstruction.mjs')).href)}
if (process.env.LUMEN_RECONSTRUCTION_RELANCE !== '1') {
  console.log('PARENT ' + process.pid)
  await relancerServeur()
} else {
  const s = http.createServer((q, r) => r.end(String(process.pid)))
  s.listen(Number(process.argv[2]), '127.0.0.1', () => console.log('PRET ' + process.pid))
  process.on('SIGINT', () => { console.log('ARRET'); process.exit(130) })
}
`,
    )
    const port = await portLibre()
    const parent = spawn(process.execPath, [script, String(port)], { env: { ...envBase }, stdio: ['ignore', 'pipe', 'inherit'] })
    let sortie = ''
    parent.stdout.on('data', (d) => (sortie += d))
    for (let i = 0; i < 100 && !sortie.includes('PRET'); i++) await attendre(50)
    assert.match(sortie, /PARENT \d+/)
    const pidEnfant = Number(/PRET (\d+)/.exec(sortie)?.[1])
    assert.ok(pidEnfant && pidEnfant !== parent.pid)
    assert.equal(await (await fetch(`http://127.0.0.1:${port}/`)).text(), String(pidEnfant))
    const fin = new Promise((resolve) => parent.on('exit', (code) => resolve(code)))
    parent.kill('SIGINT')
    assert.equal(await fin, 130)
    assert.match(sortie, /ARRET/)
  })

  await essai('port déjà pris par un autre Lumen → rien n’est changé sous ses pieds', async () => {
    fs.writeFileSync(path.join(racine, 'src', 'main.ts'), 'version 7\n')
    const autre = net.createServer()
    const port = await new Promise((resolve) => autre.listen(0, '127.0.0.1', () => resolve(autre.address().port)))
    try {
      const avant = appels().length
      const r = await lancer(racine, { port })
      assert.deepEqual(r.fait, [])
      assert.equal(appels().length, avant)
      assert.ok(r.messages.some((m) => m.includes(`Le port ${port} est déjà pris`)))
    } finally {
      autre.close()
    }
  })

  await essai('LUMEN_RECONSTRUCTION=0 : rien du tout', async () => {
    fs.writeFileSync(path.join(racine, 'src', 'main.ts'), 'version 6\n')
    const avant = appels().length
    const r = await lancer(racine, { env: { LUMEN_RECONSTRUCTION: '0' } })
    assert.deepEqual([r.fait, r.messages, appels().length], [[], [], avant])
  })

  await essai('dossier de Lumen installé : journal dans build.log à côté de app/', async () => {
    const home = path.join(tmp, 'Lumen')
    fs.mkdirSync(path.join(home, 'app'), { recursive: true })
    fs.writeFileSync(path.join(home, 'lumen.ps1'), '')
    assert.equal(R.dossierLumen(path.join(home, 'app'), {}), home)
    assert.equal(R.dossierLumen(racine, {}), null)
    assert.equal(R.dossierLumen(racine, { LUMEN_HOME: home }), home)
  })
} finally {
  fs.rmSync(tmp, { recursive: true, force: true })
}

console.log(`\n${reussis} essais réussis${sautes ? `, ${sautes} sautés` : ''}${process.exitCode ? ', des échecs (voir plus haut)' : ''}.\n`)
