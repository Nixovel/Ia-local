#!/usr/bin/env node
// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Vérifie que Lumen est prêt sur cette machine (macOS, Windows, Linux) : l'interface, le moteur de Lumen et ses modèles.
//   npm run doctor        (ou « lumen doctor »)      --quiet : résumé court
// Ne modifie rien et ne démarre rien : le moteur n'est pas lancé (sa liste de modèles ne lit que les en-têtes des
// fichiers, sans MLX ni puce graphique). Sous Windows et Linux, les bibliothèques de calcul ggml sont vérifiées (SHA-256)
// et chargées un instant sur le processeur par moteur/outils/controle_installation.py, pour connaître la variante retenue.
// Modèles : au moins un prêt pour le moteur (~/.lumen/modeles, où Lumen les télécharge, et ~/modeles-geants,
// ~/modeles-ia) ; sinon, le modèle conseillé pour cette machine (scripts/conseil-modele.mjs, le même conseil que les
// installateurs, d'après le catalogue src/lib/catalogue-moteur.json) et la commande qui le télécharge : « lumen modele ».
// Code de sortie 1 si un élément indispensable manque.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { BIBLIOTHEQUE, conseiller, placeLibre } from './conseil-modele.mjs'
import { diagnostiquer } from './reconstruction.mjs'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const MOTEUR = path.join(ROOT, 'moteur')
const MOTEUR_URL = (process.env.LUMEN_MOTEUR_URL || 'http://127.0.0.1:8081').replace(/\/+$/, '')
const quiet = process.argv.includes('--quiet')
const tty = process.stdout.isTTY
const c = (code, s) => (tty ? `\x1b[${code}m${s}\x1b[0m` : s)
let failed = 0

const ok = (label, detail = '') => console.log(`  ${c(32, '✓')} ${label}${detail ? c(2, ` — ${detail}`) : ''}`)
const warn = (label, fix) => console.log(`  ${c(33, '!')} ${label}${fix ? `\n      ${c(2, fix)}` : ''}`)
const dim = (label, detail) => console.log(`  ${c(2, '·')} ${label}${detail ? c(2, ` — ${detail}`) : ''}`)
const fail = (label, fix) => {
  failed++
  console.log(`  ${c(31, '✗')} ${label}${fix ? `\n      ${c(2, `→ ${fix}`)}` : ''}`)
}
const get = (url, init = {}) => fetch(url, { ...init, signal: AbortSignal.timeout(init.timeout ?? 4000) })
const gb = (b) => (b / 2 ** 30).toFixed(1).replace('.', ',')
const home = os.homedir()
const enClair = (p) => (p === home || p.startsWith(home + path.sep) ? `~${p.slice(home.length)}` : p)
const sortie = (cmd, args, opts = {}) => execFileSync(cmd, args, { encoding: 'utf8', timeout: 10_000, stdio: ['ignore', 'pipe', 'ignore'], ...opts }).trim()

const osName = { darwin: 'macOS', win32: 'Windows', linux: 'Linux' }[process.platform] ?? process.platform
const ramGB = Math.round(os.totalmem() / 2 ** 30)
console.log(`\n${c('1;38;5;215', 'Lumen — vérification')} ${c(2, `${osName} · ${process.arch} · ${ramGB} Go de mémoire · ${os.cpus().length} cœurs`)}\n`)

// 1. Node.js
const [major, minor] = process.versions.node.split('.').map(Number)
if (major > 22 || (major === 22 && minor >= 12) || (major === 20 && minor >= 19)) ok(`Node.js ${process.version}`)
else fail(`Node.js ${process.version} trop ancien (20.19+ ou 22.12+ requis)`, 'Relancez l’installateur : il installe une version récente sans droits administrateur.')

// 2. Dépendances et build
const need = ['vite', 'react', '@huggingface/transformers', 'onnxruntime-web', '@ricky0123/vad-web', '@diffusionstudio/piper-wasm']
const missing = need.filter((p) => !existsSync(path.join(ROOT, 'node_modules', p, 'package.json')))
// Après un « git pull » : ce que Lumen refera tout seul à son prochain lancement (scripts/reconstruction.mjs)
let version = null
try {
  version = diagnostiquer(ROOT)
} catch {
  /* vérification impossible : les contrôles simples suffisent */
}
if (missing.length) fail(`Dépendances manquantes : ${missing.join(', ')}`, 'npm ci (dans le dossier de Lumen)')
else if (version && !version.dependances.aJour) warn(`Dépendances installées, mais pas celles de package-lock.json (${version.dependances.raison})`, 'Lumen les réinstalle tout seul à son prochain lancement (npm ci), ou : lumen update')
else ok('Dépendances installées')
if (!existsSync(path.join(ROOT, 'dist', 'index.html'))) fail('Application pas encore construite', 'npm run build')
else if (version?.interface.aConstruire) warn(`Application construite, mais pas à jour (${version.interface.raison})`, 'Lumen la reconstruit tout seul à son prochain lancement, ou : npm run build')
else {
  const commit = typeof version?.interface.marque?.commit === 'string' ? version.interface.marque.commit.slice(0, 7) : null
  ok('Application construite et à jour', commit ? `dist/, commit ${commit}` : 'dist/')
}

// 3. Moteurs vocaux servis en local (la voix fonctionne ensuite hors ligne)
const voiceFiles = [
  'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
  'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm',
  'node_modules/@diffusionstudio/piper-wasm/build/piper_phonemize.data',
  'node_modules/@ricky0123/vad-web/dist/silero_vad_v5.onnx',
]
const voiceMissing = voiceFiles.filter((f) => !existsSync(path.join(ROOT, f)))
if (voiceMissing.length) fail('Fichiers des moteurs vocaux manquants', 'npm ci')
else if (!quiet) ok('Moteurs vocaux présents', 'reconnaissance, voix et détection de parole')

// 4. Le moteur de Lumen (il fait tourner les modèles d'IA)
let puceApple = process.platform === 'darwin' && process.arch === 'arm64'
if (process.platform === 'darwin' && !puceApple) {
  try {
    puceApple = sortie('sysctl', ['-in', 'sysctl.proc_translated']) === '1' // Node Intel lancé par Rosetta sur une puce Apple
  } catch {
    /* sysctl indisponible */
  }
}
let macos = 0
if (process.platform === 'darwin') {
  try {
    macos = parseInt(sortie('sw_vers', ['-productVersion']), 10) || 0
  } catch {
    /* version inconnue */
  }
}
const dossiers = (process.env.LUMEN_MODELES_DIRS || ['~/modeles-geants', '~/modeles-ia'].join(path.delimiter))
  .split(path.delimiter)
  .map((d) => d.trim())
  .filter(Boolean)
  .map((d) => path.resolve(d === '~' || d.startsWith('~/') ? path.join(home, d.slice(1)) : d))
let modelesPrets = 0

// Linux : glibc 2.28 ou plus (roues de NumPy, bibliothèques ggml livrées) ; sans glibc (Alpine, musl), pas de moteur
const glibc = process.platform === 'linux' ? process.report?.getReport?.()?.header?.glibcVersionRuntime : undefined
const [gMaj, gMin] = String(glibc ?? '0.0').split('.').map(Number)
// Où tourne le moteur : MLX sur un Mac à puce Apple ; ggml sur le processeur sous Windows et Linux (x64 ou ARM64)
const pc = (process.platform === 'win32' || process.platform === 'linux') && ['x64', 'arm64'].includes(process.arch)
const plateforme = puceApple ? (macos && macos < 14 ? 'mac-ancien' : 'mac')
  : process.platform === 'darwin' ? 'mac-intel'
    : !pc ? 'autre'
      : process.platform === 'win32' ? 'windows'
        : !glibc ? 'linux-sans-glibc'
          : gMaj < 2 || (gMaj === 2 && gMin < 28) ? 'linux-ancien'
            : 'linux'
const surPc = plateforme === 'windows' || plateforme === 'linux'
// Sur PC, la bibliothèque de Lumen (~/.lumen/modeles) passe avant les autres dossiers, comme dans agent/moteurs.ts
const dossiersPc = [...new Set([path.join(home, '.lumen', 'modeles'), ...dossiers])]
// Python écrit en UTF-8 (accents des noms de modèles et des messages), même sous Windows
const envPy = { ...process.env, PYTHONUTF8: '1' }
// Le modèle que proposerait « lumen modele » ici (calculé une fois, à la demande ; jamais d'exception)
let conseilIci
const conseil = () => {
  if (conseilIci === undefined) {
    try {
      conseilIci = conseiller({ systeme: plateforme === 'mac' ? 'mac' : plateforme === 'windows' ? 'windows' : 'linux', memoireGo: os.totalmem() / 2 ** 30 })
    } catch (e) {
      conseilIci = { erreur: String(e.message ?? e), conseil: null, messages: [], disque: [] }
    }
  }
  return conseilIci
}
const machineIci = () => (plateforme === 'mac' ? 'ce Mac' : 'ce PC')
const conseilCourt = () => {
  const r = conseil()
  if (r.erreur) return `conseil de modèle indisponible (${r.erreur})`
  return r.conseil ? `modèle conseillé : ${r.conseil.titre} (${r.conseil.taille})` : r.conseilMemoire ? `modèle conseillé : ${r.conseilMemoire}` : 'aucun modèle du catalogue ne tient ici'
}

if (plateforme === 'mac-intel') {
  dim('Moteur de Lumen : demande un Mac à puce Apple (M1 ou plus récent)', 'pas pris en charge sur ce Mac pour l’instant')
} else if (plateforme === 'autre') {
  dim(`Moteur de Lumen : pas pris en charge sur ${osName} ${process.arch}`, 'il demande Windows ou Linux (x64 ou ARM64), ou un Mac à puce Apple')
} else if (plateforme === 'linux-sans-glibc') {
  dim('Moteur de Lumen : demande une distribution Linux à glibc (Ubuntu, Debian, Fedora…)', 'pas pris en charge sous Alpine ou musl pour l’instant')
} else if (plateforme === 'linux-ancien') {
  fail(`Moteur de Lumen : glibc ${glibc} trop ancienne`, 'Il faut glibc 2.28 ou plus récente (Ubuntu 20.04, Debian 10, Fedora 29…).')
} else if (plateforme === 'mac-ancien') {
  fail(`Moteur de Lumen : macOS ${macos} trop ancien`, 'Mettez macOS à jour (14 Sonoma ou plus récent), puis relancez l’installateur.')
} else {
  // Mac à puce Apple, Windows ou Linux : moteur/.venv aux versions de requirements-<système>.txt
  const py = plateforme === 'windows' ? path.join(MOTEUR, '.venv', 'Scripts', 'python.exe') : path.join(MOTEUR, '.venv', 'bin', 'python')
  const exigences = path.join(MOTEUR, `requirements-${plateforme}.txt`)
  const installateur = plateforme === 'windows' ? 'install.ps1' : './install.sh'
  if (!existsSync(py)) {
    fail('Moteur de Lumen pas installé', `Relancez l’installateur (« lumen update », ou ${installateur} dans le dossier de Lumen) : il prépare moteur/.venv.`)
  } else {
    // Versions des paquets lues sans charger MLX (la puce graphique n'est pas touchée)
    let ecarts = null
    let infos = ''
    try {
      const attendu = existsSync(exigences) ? readFileSync(exigences, 'utf8') : ''
      const j = JSON.parse(
        sortie(py, ['-c', [
          'import importlib.metadata as md, json, platform, sys',
          'ecarts = []',
          'for l in sys.argv[1].splitlines():',
          '    l = l.split("#")[0].strip()',
          '    if not l: continue',
          '    n, v = (x.strip() for x in l.split("=="))',
          '    try: a = md.version(n)',
          '    except md.PackageNotFoundError: a = None',
          '    if a != v: ecarts.append(f"{n} {a or \'absent\'} au lieu de {v}")',
          'try: mlx = md.version("mlx")',
          'except md.PackageNotFoundError: mlx = None',
          'print(json.dumps({"ecarts": ecarts, "python": platform.python_version(), "mlx": mlx}))',
        ].join('\n'), attendu], { env: envPy }),
      )
      ecarts = j.ecarts
      infos = `Python ${j.python}${j.mlx ? `, MLX ${j.mlx}` : ''}`
    } catch {
      ecarts = null
    }
    if (ecarts === null) fail('Le Python du moteur ne démarre pas', 'Relancez l’installateur : il recrée moteur/.venv.')
    else if (ecarts.length) warn(`Moteur de Lumen : paquets à remettre à niveau (${ecarts.slice(0, 3).join(', ')})`, 'Relancez l’installateur (« lumen update »).')
    else ok('Moteur de Lumen installé', infos)

    // Windows et Linux : les bibliothèques de calcul ggml livrées avec Lumen (empreintes SHA-256, chargement sur le
    // processeur seulement, variante retenue pour ce processeur), par moteur/outils/controle_installation.py
    if (surPc && ecarts !== null) {
      let g = null
      try {
        g = JSON.parse(sortie(py, [path.join(MOTEUR, 'outils', 'controle_installation.py'), '--ggml', '--json'], { cwd: MOTEUR, timeout: 30_000, env: envPy })).ggml
      } catch (e) {
        // Code 2 ou 3 : la sortie JSON est quand même là
        try {
          g = JSON.parse(String(e.stdout ?? '')).ggml
        } catch {
          fail('Bibliothèques de calcul (ggml) : contrôle impossible', `${String(e.message ?? e).split('\n')[0].slice(0, 160)} — relancez l’installateur.`)
        }
      }
      if (g?.etat === 'ok') ok('Calcul sur le processeur', `${g.variante ? `variante « ${g.variante} » (${g.description})` : g.description} ; cartes graphiques : bientôt`)
      else if (g?.etat === 'absent') warn(`Bibliothèques de calcul (ggml) pas encore livrées pour ${g.systeme}`, 'Le moteur reconnaît vos modèles mais ne peut pas encore les faire tourner ici ; « lumen update » les apportera.')
      else if (g) fail(g.phrase || 'Bibliothèques de calcul (ggml) abîmées ou pas chargeables', 'Relancez l’installateur : il revérifie tout.')
    }

    // Modèles que le moteur sait lire : sa propre liste (en-têtes seulement, ≈ 0,3 s). Elle comprend toujours
    // ~/.lumen/modeles, où Lumen et les installateurs les téléchargent ; c'est donc là qu'on les cherche d'abord.
    const ouChercher = dossiersPc
    const presents = ouChercher.filter((d) => existsSync(d))
    if (ecarts !== null) {
      let liste = null
      const vide = presents.length ? null : mkdtempSync(path.join(os.tmpdir(), 'lumen-doctor-'))
      try {
        liste = JSON.parse(sortie(py, ['-m', 'lumen_moteur', '--lister', ...(presents.length ? presents : [vide])], { cwd: MOTEUR, timeout: 30_000, env: envPy })).modeles ?? []
      } catch (e) {
        fail('Le moteur ne sait pas lister ses modèles', `${String(e.message ?? e).split('\n')[0].slice(0, 160)} — relancez l’installateur.`)
      } finally {
        if (vide) rmSync(vide, { recursive: true, force: true })
      }
      if (liste) {
        const prets = liste.filter((m) => m.pris_en_charge)
        const refuses = liste.filter((m) => !m.pris_en_charge)
        modelesPrets = prets.length
        const ou = ouChercher.map(enClair).join(' ou ')
        if (prets.length) ok(`${prets.length} modèle(s) prêt(s) pour le moteur`, prets.slice(0, 3).map((m) => `lumen/${m.nom}`).join(', ') + (prets.length > 3 ? '…' : ''))
        else {
          // Aucun : le modèle conseillé pour cette machine, et la commande qui le télécharge (après un « oui »)
          const r = conseil()
          const conseilTexte = r.erreur
            ? `« lumen modele » propose un modèle adapté à ${machineIci()} et le télécharge après votre « oui » (conseil indisponible ici : ${r.erreur}).`
            : r.conseil
              ? `« lumen modele » propose ${r.conseil.titre} (${r.conseil.taille}), conseillé pour ${machineIci()} de ${ramGB} Go, et le télécharge après votre « oui » ; ou dans Lumen, page Modèles.`
              : `${r.messages.map(([, t]) => t).join(' ')} Ensuite : « lumen modele ».`
          warn(`Aucun modèle prêt pour le moteur (dans ${ou})`, conseilTexte)
        }
        if (!quiet) for (const m of refuses.slice(0, 3)) dim(`${path.basename(m.chemin)} : pas lisible par le moteur`, m.raison ?? 'raison inconnue')
      }
    }
  }
  // La mémoire décide du modèle conseillé (les mêmes seuils que Lumen pour juger un modèle « Fluide ») ; sur Mac, aussi
  // du mode de mémoire du moteur pour les modèles géants. Sur PC, le moteur ne fait pas encore tourner les géants (P4).
  if (!quiet && surPc) {
    dim(`${ramGB} Go de mémoire`, `${conseilCourt()} ; les autres tenant dans cette mémoire : « lumen modele », ou Lumen, page Modèles`)
  } else if (!quiet) {
    if (ramGB >= 32) ok(`${ramGB} Go de mémoire`, `${conseilCourt()} ; modèles géants : mode Rapide du moteur (≈ 20 Go)`)
    else if (ramGB >= 24) ok(`${ramGB} Go de mémoire`, `${conseilCourt()} ; modèles géants : mode Économe du moteur (≈ 11 à 14 Go), Réglages → Mémoire du moteur de Lumen`)
    else dim(`${ramGB} Go de mémoire`, `${conseilCourt()} ; les modèles géants demandent 24 Go au moins`)
  }
  // Le moteur tourne-t-il déjà ? (simple question à son adresse : rien n'est démarré)
  try {
    const r = await get(`${MOTEUR_URL}/v1/models`, { timeout: 1500 })
    const ids = ((await r.json()).data ?? []).map((m) => m.id)
    ok('Le moteur tourne', ids.length ? ids.join(', ') : MOTEUR_URL)
  } catch {
    if (!quiet) dim('Le moteur est arrêté', 'il démarre tout seul quand vous choisissez un de ses modèles dans Lumen')
  }
}

// 5. Espace disque (le modèle conseillé tient-il ? un modèle géant pèse de 67 à 83 Go) : celui où vont les modèles,
// ~/.lumen/modeles, jonction ou lien suivi (il peut être sur un autre disque que le dossier personnel)
const place = placeLibre(BIBLIOTHEQUE)
if (place) {
  const free = place.octets
  const ou = `disque des modèles, ${enClair(place.dossier)}`
  if (free < 5 * 2 ** 30) warn(`Seulement ${gb(free)} Go libres (${ou})`, 'Libérez de l’espace disque : Lumen et ses modèles ont besoin de place.')
  else if ((plateforme === 'mac' || surPc) && !modelesPrets && conseil().disque?.length) warn(`${gb(free)} Go libres (${ou})`, conseil().disque.join(' '))
  else if (!quiet) ok(`${gb(free)} Go libres sur le disque des modèles`, enClair(place.dossier))
}

// 6. Labos isolés (facultatif) : Docker pour Linux / Windows / Android, émulateur Android pour le téléphone virtuel
if (!quiet) {
  let docker = null
  try {
    docker = execFileSync('docker', ['info', '--format', '{{.ServerVersion}}|{{.OperatingSystem}}'], { encoding: 'utf8', timeout: 10_000, stdio: ['ignore', 'pipe', 'ignore'] }).trim()
  } catch (e) {
    docker = e.code === 'ENOENT' ? null : ''
  }
  if (docker) ok(`Labos : Docker ${docker.split('|')[0]} prêt`, docker.split('|')[1])
  else if (docker === '') dim('Labos : Docker est installé mais arrêté', 'démarrez-le pour les labos Linux, Windows et Android')
  else dim('Labos (facultatif) : Docker absent', 'https://docs.docker.com/get-started/get-docker/')
  const sdkDefault =
    process.platform === 'darwin' ? path.join(home, 'Library', 'Android', 'sdk')
      : process.platform === 'win32' ? path.join(process.env.LOCALAPPDATA ?? path.join(home, 'AppData', 'Local'), 'Android', 'Sdk')
        : path.join(home, 'Android', 'Sdk')
  const sdk = [process.env.ANDROID_HOME, process.env.ANDROID_SDK_ROOT, sdkDefault].find((p) => p && existsSync(path.join(p, 'emulator')))
  if (sdk) ok('Labo Android : émulateur présent (téléphone virtuel)', sdk)
  else dim('Labo Android : pas d’émulateur', 'installez Android Studio pour tester les applis sur un téléphone virtuel')
}

// 7. Lumen déjà lancé ? (4173 : version installée ; 5173 : développement)
let running = null
for (const url of ['http://127.0.0.1:4173', 'http://127.0.0.1:5173']) {
  try {
    if ((await (await get(url, { timeout: 1500 })).text()).includes('Lumen')) {
      running = url
      break
    }
  } catch {
    /* pas sur ce port */
  }
}
if (running) ok('Lumen tourne', running)
else if (!quiet) console.log(`  ${c(2, '·')} Lumen n’est pas lancé ${c(2, '— « lumen » pour le démarrer')}`)

console.log(failed ? `\n${c(31, `${failed} problème(s) à corriger.`)}\n` : `\n${c(32, 'Tout est prêt.')}\n`)
process.exit(failed ? 1 : 0)
