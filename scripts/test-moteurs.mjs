// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vérifie le démarrage et l'arrêt automatiques des moteurs locaux (agent/moteurs.ts, agent/strata.ts) SANS modèle réel
 * ni puce graphique : deux faux moteurs (moteur/tests/faux_moteur.py : le vrai serveur, un générateur qui récite) jouent
 * Strata et le moteur de Lumen sur des ports libres, et un serveur Vite de test les pilote. La liste des modèles de notre
 * moteur vient d'un faux listeur (LUMEN_MOTEUR_LISTER_CMD : un fichier JSON comme celui de « lumen_moteur --lister »).
 * Rien ne touche aux vrais ports 8080 / 8081, ni à ~/.lumen, ni à ~/.ollama, ni aux préréglages de Strata, ni aux
 * dossiers de modèles : tout vit dans un dossier temporaire, et chaque serveur de test a son propre dossier personnel
 * (HOME) temporaire.
 *
 * Bibliothèque du moteur (agent/bibliotheque.ts, agent/telechargement.ts, sections 16 à 18) : un faux arbre ~/.ollama
 * (manifests/ et manifests-v2/, liens symboliques compris) repris par le vrai module de préparation, un faux Hugging Face
 * local (API de l'arbre, /resolve/ qui redirige vers un faux CDN qui gère Range, coupe une connexion au milieu d'un
 * fichier ou ralentit l'envoi) pour le vrai module de téléchargement, et une fausse calibration (un script Python qui tient
 * le verrou ~/.lumen/moteur/calibration.verrou comme le vrai) : jamais de vraie calibration ni de puce graphique. Les faux
 * GGUF viennent des aides de moteur/tests/test_telechargement.py (en-têtes seulement).
 *
 * Plusieurs processus de notre moteur (lot B4, section 19) : un faux moteur par modèle, chacun sur le port que Lumen lui
 * donne ({port}), des faux modèles de tailles choisies (listeur), un faux planificateur de placement (LUMEN_PLACEMENT_CMD)
 * et un budget de 10 Go (LUMEN_BUDGET_MEMOIRE). Windows, Linux et macOS simulés (section 20) : une copie
 * d'agent/moteurs.ts chargée par Node (types effacés) avec process.platform changé, un faux moteur « installé » (faux
 * python.exe dans moteur/.venv/Scripts, faux python dans .venv/bin, un __main__.py qui connaît ou non le réglage
 * « auto ») et de faux cmd.exe et taskkill, dans des chemins à espaces. Réglage de mémoire (section 15) : « auto » par
 * défaut sous macOS, « rapide » ailleurs ; changé à chaud, donné au démarrage, et « econome » à sa place pour un moteur
 * qui ne le connaît pas.
 *
 *   node scripts/test-moteurs.mjs
 *   LUMEN_TEST_PY=…/moteur/.venv/bin/python LUMEN_MODELE=…/un-modele.gguf node scripts/test-moteurs.mjs
 *
 * LUMEN_TEST_PY : le Python d'un autre environnement du moteur, pour une copie de travail sans moteur/.venv (les sections
 * 16 à 18 sont alors ignorées). LUMEN_MODELE : le GGUF dont le faux moteur lit l'en-tête (jamais les poids).
 * Le cycle de vie seul (veille, relance, mort inattendue, préréglage périmé) : scripts/test-cycle-moteur.mjs.
 */
import { spawn, execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { copyFileSync, existsSync, lstatSync, mkdtempSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
// LUMEN_TEST_PY : le Python d'un autre environnement du moteur (une copie de travail sans moteur/.venv à elle)
const PY = process.env.LUMEN_TEST_PY || path.join(RACINE, 'moteur', '.venv', 'bin', 'python')
const FAUX = path.join(RACINE, 'moteur', 'tests', 'faux_moteur.py')
const MODELE = (process.env.LUMEN_MODELE || '~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf').replace(/^~/, os.homedir())
// Le nom que le moteur annonce pour ce fichier (nomLumen d'agent/moteurs.ts) : la section 13 l'attend pour LUMEN_MOTEUR_MODELE
const ID_LUMEN = `lumen-${path.basename(MODELE).replace(/\.gguf$/, '').replace(/-\d{5}-of-\d{5}$/, '').toLowerCase()}`
const ID_STRATA = 'qwen3.8-flash-next-q2_0'
const LUMEN = `lumen/${ID_LUMEN}`
const STRATA = `strata/${ID_STRATA}`

/** Sections 16 à 18 (bibliothèque, téléchargements, calibration) : le vrai moteur/.venv de cette copie (lumenInstalle). */
const MOTEUR_INSTALLE = existsSync(path.join(RACINE, 'moteur', '.venv'))
const SANS_VENV = '  ignoré : cette section demande moteur/.venv dans cette copie (le serveur de test y lance le vrai module de préparation)'

if (!existsSync(PY) || !existsSync(MODELE)) {
  console.log(`Ignoré : il faut ${PY} et ${MODELE} (le faux moteur lit l'en-tête du GGUF pour ses jetons).`)
  process.exit(0)
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const portLibre = () =>
  new Promise((resolve) => {
    const s = net.createServer().listen(0, '127.0.0.1', () => {
      const { port } = s.address()
      s.close(() => resolve(port))
    })
  })

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${detail}` : ''}`)
  }
}

const enLigne = async (port) => {
  try {
    return (await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(800) })).ok
  } catch {
    return false
  }
}
async function attendre(cond, ms, pas = 200) {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(pas)) if (await cond()) return true
  return cond()
}

// ---------- serveur Vite de test

const procs = []
/**
 * Pour chaque serveur de test : un dossier personnel temporaire (la reprise d'Ollama et la bibliothèque lisent ~), le
 * fichier du faux moteur donné en entier, aucune adresse réelle de Hugging Face (port 9 : refusé tout de suite), et son
 * propre cache de Vite (LUMEN_VITE_CACHE, lu par vite.config.ts) : sans lui, chaque serveur de test réoptimisait les
 * dépendances dans node_modules/.vite, le cache du Lumen de l'utilisateur, dont la page se retrouvait avec deux copies
 * de React (page noire).
 */
const baseEnv = () => ({
  HOME: path.join(tmp, 'home'),
  LUMEN_VITE_CACHE: path.join(tmp, 'vite-cache'),
  LUMEN_MODELE: MODELE,
  OLLAMA_MODELS: '',
  LUMEN_HF_URL: 'http://127.0.0.1:9',
  HF_TOKEN: '', // jamais un vrai jeton vers le faux Hugging Face
  NO_PROXY: '127.0.0.1,localhost',
  no_proxy: '127.0.0.1,localhost',
})
async function lancerVite(env) {
  const port = await portLibre()
  const vite = spawn(process.execPath, [path.join(RACINE, 'node_modules', 'vite', 'bin', 'vite.js'), '--port', String(port), '--strictPort'], {
    cwd: RACINE,
    env: { ...process.env, ...baseEnv(), ...env },
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  let journal = ''
  vite.stdout.on('data', (d) => (journal += d))
  vite.stderr.on('data', (d) => (journal += d))
  procs.push(vite)
  const base = `http://127.0.0.1:${port}`
  const pret = await attendre(async () => {
    try {
      return (await fetch(`${base}/lumen/api/version`, { signal: AbortSignal.timeout(1000) })).ok
    } catch {
      return false
    }
  }, 30_000, 300)
  if (!pret) throw new Error(`Vite ne démarre pas :\n${journal}`)
  return { base, vite, journal: () => journal }
}

const getJson = async (url) => {
  const r = await fetch(url, { signal: AbortSignal.timeout(10_000) })
  return { status: r.status, body: await r.json() }
}
const postJson = async (url, body, signal) => {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })
  return { status: r.status, body: await r.json() }
}

/** Discussion en flux (NDJSON comme Ollama) : texte, réflexion, erreur, durée. */
async function discuter(base, model, opts = {}) {
  const t0 = Date.now()
  const r = await fetch(`${base}${model.startsWith('strata/') ? '/strata' : '/lumen'}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages: [{ role: 'user', content: 'Salut' }], stream: true, ...opts.body }),
    signal: opts.signal,
  })
  if (!r.ok) return { status: r.status, error: (await r.json()).error, ms: Date.now() - t0 }
  let content = ''
  let thinking = ''
  let error = ''
  let done = null
  for (const ligne of (await r.text()).split('\n').filter(Boolean)) {
    const c = JSON.parse(ligne)
    content += c.message?.content ?? ''
    thinking += c.message?.thinking ?? ''
    if (c.error) error = c.error
    if (c.done) done = c
  }
  return { status: r.status, content, thinking, error, done, ms: Date.now() - t0 }
}

/** Discussion en flux avec notre moteur, chronométrée : texte, heure de la première ligne reçue et de la dernière (done). */
async function discuterChrono(base, model, body = {}) {
  const r = await fetch(`${base}/lumen/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages: [{ role: 'user', content: 'Salut' }], stream: true, think: false, keep_alive: '30m', ...body }),
  })
  let texte = ''
  let premier = 0
  let fin = 0
  let tampon = ''
  const dec = new TextDecoder()
  for await (const morceau of r.body) {
    tampon += dec.decode(morceau, { stream: true })
    for (let nl; (nl = tampon.indexOf('\n')) >= 0; ) {
      const l = tampon.slice(0, nl).trim()
      tampon = tampon.slice(nl + 1)
      if (!l) continue
      const c = JSON.parse(l)
      premier ||= Date.now()
      texte += c.message?.content ?? ''
      if (c.done) fin = Date.now()
    }
  }
  return { status: r.status, texte, premier, fin }
}

// ---------- bibliothèque du moteur : faux GGUF, faux Hugging Face, faux Ollama, fausse calibration

const sha256 = (b) => createHash('sha256').update(b).digest('hex')

/**
 * Écrit des faux GGUF (en-têtes de moteur/tests/test_telechargement.py, puis `octets` aléatoires sans rôle) :
 * « flash » (qwen4exp à experts : pris en charge, calibration à planifier), « llama » (pas encore pris en charge),
 * « clip » (fichier de vision). `liste` : [[genre, chemin, octets], …].
 */
function ecrireGguf(liste) {
  for (const [, f] of liste) mkdirSync(path.dirname(f), { recursive: true })
  const code = [
    'import json, os, sys',
    'from tests.test_telechargement import faux_gguf, llama, qwen4exp_moe',
    "genres = {'flash': qwen4exp_moe, 'llama': lambda: llama('Faux Llama'), 'clip': lambda: faux_gguf({'general.architecture': 'clip'})}",
    'for genre, chemin, octets in json.loads(sys.argv[1]):',
    "    open(chemin, 'wb').write(genres[genre]() + os.urandom(octets))",
  ].join('\n')
  execFileSync(PY, ['-c', code, JSON.stringify(liste)], { cwd: path.join(RACINE, 'moteur') })
  return liste.map(([, f]) => readFileSync(f))
}

/** Faux Hugging Face : depots[depot] = Map(chemin → octets) ; coupures (chemin → nombre), debit (octets/s), proteges. */
async function fauxHF() {
  const f = { depots: new Map(), coupures: new Map(), debit: 0, proteges: new Set(), requetes: [] }
  const erreur = (res, code, codeHf, message) => {
    res.writeHead(code, { 'Content-Type': 'application/json', 'X-Error-Message': message, ...(codeHf ? { 'X-Error-Code': codeHf } : {}) })
    res.end(JSON.stringify({ error: message }))
  }
  const serveur = http.createServer((req, res) => {
    const chemin = decodeURIComponent(new URL(req.url, 'http://x').pathname)
    f.requetes.push({ chemin, range: req.headers.range ?? null })
    let m
    if ((m = chemin.match(/^\/api\/models\/([^/]+\/[^/]+)\/tree\/[^/]+$/))) {
      if (f.proteges.has(m[1])) return erreur(res, 401, 'GatedRepo', `Access to model ${m[1]} is restricted.`)
      const fichiers = f.depots.get(m[1])
      if (!fichiers) return erreur(res, 404, 'RepoNotFound', 'Repository not found')
      const liste = [...fichiers].map(([p, b]) => ({ type: 'file', oid: '0'.repeat(40), size: b.length, path: p, ...(p.endsWith('.gguf') ? { lfs: { oid: sha256(b), size: b.length } } : {}) }))
      res.writeHead(200, { 'Content-Type': 'application/json' })
      return res.end(JSON.stringify(liste))
    }
    if ((m = chemin.match(/^\/([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/))) {
      if (f.proteges.has(m[1])) return erreur(res, 401, 'GatedRepo', `Access to model ${m[1]} is restricted.`)
      if (!f.depots.get(m[1])?.has(m[2])) return erreur(res, 404, 'EntryNotFound', 'Entry not found')
      res.writeHead(302, { Location: `/cdn/${m[1]}/${encodeURI(m[2])}`, 'Content-Length': '0' })
      return res.end()
    }
    if ((m = chemin.match(/^\/cdn\/([^/]+\/[^/]+)\/(.+)$/))) {
      const b = f.depots.get(m[1])?.get(m[2])
      if (!b) return erreur(res, 404, 'EntryNotFound', 'Entry not found')
      const r = /^bytes=(\d+)-$/.exec(req.headers.range ?? '')
      const debut = r ? Number(r[1]) : 0
      if (r && debut >= b.length) {
        res.writeHead(416, { 'Content-Range': `bytes */${b.length}`, 'Content-Length': '0' })
        return res.end()
      }
      res.writeHead(r ? 206 : 200, { 'Content-Length': String(b.length - debut), 'Accept-Ranges': 'bytes', ...(r ? { 'Content-Range': `bytes ${debut}-${b.length - 1}/${b.length}` } : {}) })
      const reste = b.subarray(debut)
      const couper = (f.coupures.get(m[2]) ?? 0) > 0
      if (couper) f.coupures.set(m[2], f.coupures.get(m[2]) - 1)
      const limite = couper ? Math.max(1, Math.floor(reste.length / 2)) : reste.length
      let i = 0
      const envoyer = () => {
        if (res.destroyed) return
        if (i >= limite) return couper ? res.socket?.end() : res.end() // coupure au milieu, comme sur une ligne fragile
        const morceau = reste.subarray(i, Math.min(limite, i + 64 * 1024))
        i += morceau.length
        res.write(morceau)
        if (f.debit) setTimeout(envoyer, (morceau.length / f.debit) * 1000)
        else setImmediate(envoyer)
      }
      return envoyer()
    }
    erreur(res, 404, null, 'not found')
  })
  await new Promise((r) => serveur.listen(0, '127.0.0.1', r))
  procs.push({ exitCode: null, kill: () => serveur.close() })
  return Object.assign(f, { base: `http://127.0.0.1:${serveur.address().port}`, cdn: () => f.requetes.filter((q) => q.chemin.startsWith('/cdn/')) })
}

/**
 * Faux Ollama : seulement /api/ps (un modèle chargé, ou aucun). Il compte les requêtes reçues : Lumen ne doit plus en
 * envoyer aucune (lot U1 : tout passe par le moteur de Lumen).
 */
async function fauxOllama() {
  const o = { charge: true, requetes: 0 }
  const serveur = http.createServer((req, res) => {
    o.requetes++
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ models: o.charge ? [{ name: 'faux:7b', size: 1, size_vram: 1 }] : [] }))
  })
  await new Promise((r) => serveur.listen(0, '127.0.0.1', r))
  procs.push({ exitCode: null, kill: () => serveur.close() })
  o.url = `http://127.0.0.1:${serveur.address().port}`
  return o
}

/** Téléchargement par /lumen/api/pull : les lignes NDJSON reçues ; `surLigne` peut annuler en route (signal). */
async function tirer(base, corps, { signal, surLigne } = {}) {
  const r = await fetch(`${base}/lumen/api/pull`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ stream: true, ...corps }), signal })
  if (!r.ok) return { status: r.status, lignes: [], error: (await r.json()).error }
  const lignes = []
  const lecteur = r.body.getReader()
  const dec = new TextDecoder()
  let tampon = ''
  try {
    for (;;) {
      const { value, done } = await lecteur.read()
      if (done) break
      tampon += dec.decode(value, { stream: true })
      for (let nl; (nl = tampon.indexOf('\n')) >= 0; ) {
        const l = tampon.slice(0, nl).trim()
        tampon = tampon.slice(nl + 1)
        if (!l) continue
        const ev = JSON.parse(l)
        lignes.push(ev)
        surLigne?.(ev)
      }
    }
  } catch (e) {
    if (!signal?.aborted) throw e
  }
  return { status: r.status, lignes, error: lignes.find((l) => l.error)?.error ?? '' }
}

const du = (d) => Number(execFileSync('du', ['-sk', d]).toString().split(/\s+/)[0]) * 1024
const pgrep = (motif) => {
  try {
    return execFileSync('pgrep', ['-f', motif]).toString().trim().split('\n').filter(Boolean).length
  } catch {
    return 0
  }
}
const lireJsonF = (p) => {
  try {
    return JSON.parse(readFileSync(p, 'utf8'))
  } catch {
    return null
  }
}

/** Tient-on le verrou de calibration ? Le même essai que preparation.py (fcntl.flock sans attendre). */
const VERROU_PY = [
  'import fcntl, sys, time',
  "f = open(sys.argv[1], 'a+b')",
  'try:',
  '    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)',
  "    etat = 'libre'",
  '    fcntl.flock(f, fcntl.LOCK_UN)',
  'except OSError:',
  "    etat = 'tenu'",
  "print(f'{etat} {time.time():.3f}', flush=True)",
].join('\n')

/**
 * Fausse calibration, à la place de « preparation --tout D… --calibrer-maintenant » : pour la première fiche qui attend
 * une calibration, lance à part (chef de son groupe) un processus qui prend le verrou, note « en_cours » et son numéro
 * dans la fiche, attend la durée lue dans FAUX_CALIB_DUREE, puis note « finie » ; arrêté par SIGTERM, il note
 * « interrompue ». Chaque étape est écrite avec l'heure dans FAUX_CALIB_JOURNAL.
 */
const CALIBRATION_PY = `
import json, os, signal, subprocess, sys, time
from pathlib import Path
def noter(m):
    with open(os.environ['FAUX_CALIB_JOURNAL'], 'a') as f:
        f.write(f'{m} {time.time():.3f}\\n')
if '--executer-calibration' in sys.argv:
    import fcntl
    fiche = Path(sys.argv[sys.argv.index('--executer-calibration') + 1])
    verrou = Path.home() / '.lumen' / 'moteur' / 'calibration.verrou'
    verrou.parent.mkdir(parents=True, exist_ok=True)
    v = open(verrou, 'a+b')
    fcntl.flock(v, fcntl.LOCK_EX)
    def maj(**c):
        d = json.loads(fiche.read_text())
        d['calibration'] = {**(d.get('calibration') or {}), **c}
        tmp = fiche.with_name('.lumen.json.faux.tmp')
        tmp.write_text(json.dumps(d))
        os.replace(tmp, fiche)
    def arret(*_):
        noter('interrompue')
        os._exit(0)
    signal.signal(signal.SIGTERM, arret)
    maj(etat='en_cours', pid=os.getpid())
    noter('commencee')
    time.sleep(float(Path(os.environ['FAUX_CALIB_DUREE']).read_text()))
    maj(etat='finie', pid=None)
    noter('finie')
    sys.exit(0)
for d in [a for a in sys.argv[1:] if not a.startswith('--')]:
    for base, _, noms in os.walk(d):
        if 'lumen.json' not in noms:
            continue
        p = Path(base) / 'lumen.json'
        fiche = json.loads(p.read_text())
        if (fiche.get('calibration') or {}).get('etat') in ('planifiee', 'reportee', 'lancee', 'en_cours'):
            e = subprocess.Popen([sys.executable, __file__, '--executer-calibration', str(p)], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            noter('lancee')
            print(json.dumps({'modeles': [{'nom': fiche.get('nom'), 'calibration': {'etat': 'lancee', 'pid': e.pid}}]}))
            sys.exit(0)
print(json.dumps({'modeles': []}))
`

/**
 * Faux planificateur, à la place de « lumen_moteur.placement FICHIER --memoire MODE --json » : le plan du fichier lu
 * dans un JSON (fichier → plan), sinon une erreur comme PlacementImpossible ; chaque appel noté (ses arguments).
 */
const PLACEMENT_PY = `
import json, sys
plans, appels, fichier, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[5]
with open(appels, 'a', encoding='utf-8') as f:
    f.write(json.dumps(sys.argv[3:]) + '\\n')
plan = json.load(open(plans, encoding='utf-8')).get(fichier)
print(json.dumps({mode: plan or {'erreur': 'aucun plan pour ce faux modèle'}}))
`

// Section 20 (Windows et Linux simulés) : faux programmes, en sh, rangés là où Lumen les cherche
/**
 * Faux python de l'environnement du moteur : chaque appel noté ([argument] par argument, puis {utf8=PYTHONUTF8,
 * PYTHONIOENCODING}), puis listeur, planificateur ou faux moteur.
 */
const FAUX_PYTHON_SH = [
  '#!/bin/sh',
  'for a in "$@"; do printf "[%s]" "$a"; done >> "$FAUX_JOURNAL"',
  'printf "{utf8=%s,%s}\\n" "$PYTHONUTF8" "$PYTHONIOENCODING" >> "$FAUX_JOURNAL"',
  'case "$2" in',
  '  lumen_moteur.placement) echo "{}"; exit 0 ;;',
  '  lumen_moteur)',
  '    if [ "$3" = "--lister" ]; then cat "$FAUX_LISTE"; exit 0; fi',
  '    port=; nom=; mem=rapide',
  '    while [ $# -gt 0 ]; do',
  '      case "$1" in --port) port=$2; shift ;; --nom) nom=$2; shift ;; --memoire) mem=$2; shift ;; esac',
  '      shift',
  '    done',
  '    exec "$REAL_PY" "$FAUX" --port "$port" --nom "$nom" --memoire "$mem" --delai 0.3 ;;',
  'esac',
  'echo "faux python : appel inattendu" >&2; exit 2',
  '',
].join('\n')
/** Faux cmd.exe : « /d /s /c "commande" » ; comme cmd /s, les guillemets extérieurs ôtés, le reste tel quel (ici pour sh). */
const FAUX_CMD_SH = ['#!/bin/sh', 'printf "%s\\n" "$4" >> "$FAUX_CMD"', 'c=${4#\\"}; c=${c%\\"}', 'exec /bin/sh -c "$c"', ''].join('\n')
/** Faux taskkill : noté, puis tout le groupe du processus tué (comme /T /F). */
const FAUX_TASKKILL_SH = [
  '#!/bin/sh',
  'printf "%s\\n" "$*" >> "$FAUX_TASKKILL"',
  'pid=',
  'while [ $# -gt 0 ]; do [ "$1" = "/PID" ] && pid=$2; shift; done',
  '[ -n "$pid" ] && { kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null; }',
  'exit 0',
  '',
].join('\n')
/**
 * Essai d'agent/moteurs.ts sous un autre système (SIMULE=win32, linux ou darwin) : process.platform changé avant de charger
 * le module (Node efface lui-même les types), chaque signal envoyé noté ; deux modèles démarrés puis déchargés, le second
 * par une commande de réglage (LUMEN_MOTEUR_CMD), avec le mode mémoire que chacun annonce (/props) et le réglage par
 * défaut. Imprime le résultat en JSON sur sa dernière ligne.
 */
const ESSAI_MJS = [
  "Object.defineProperty(process, 'platform', { value: process.env.SIMULE })",
  'const signaux = []',
  'const tuer = process.kill.bind(process)',
  'process.kill = (pid, signal) => {',
  '  if (signal !== 0) signaux.push(String(signal ?? "SIGTERM"))',
  '  return tuer(pid, signal)',
  '}',
  "const { registerHooks } = await import('node:module')",
  "registerHooks({ resolve: (spec, ctx, suite) => suite(/^\\.\\.?\\//.test(spec) && !/\\.[cm]?[jt]s$/.test(spec) ? spec + '.ts' : spec, ctx) })",
  "const b = await import('./agent/bibliotheque.ts')",
  "const mo = await import('./agent/moteurs.ts')",
  "const lumen = mo.MOTEURS.find((m) => m.cle === 'lumen')",
  'const sortie = { python: b.MOTEUR_PY, estWin: b.estWin, essais: [], reglage: await mo.reglageMemoire() }',
  'sortie.modeles = (await mo.modeles(lumen)).tous.map((x) => x.id).sort()',
  'async function essayer(id) {',
  '  const url = await mo.assurer(lumen, id, { urgent: true })',
  "  const annonce = (await (await fetch(url + '/v1/models')).json()).data.map((x) => x.id).join()",
  "  const memoire = (await (await fetch(url + '/props')).json()).lumen_memoire ?? null",
  '  const ps = (await mo.charges(lumen)).map((c) => ({ id: c.modele.id, port: c.port }))',
  '  await mo.decharger(lumen, id)',
  "  const apres = await fetch(url + '/v1/models', { signal: AbortSignal.timeout(2000) }).then(() => 'repond', () => 'arrete')",
  '  sortie.essais.push({ id, url, annonce, memoire, ps, apres })',
  '}',
  "await essayer('lumen-petit-a')",
  `process.env.LUMEN_MOTEUR_CMD = 'echo modele={modele} >> "$FAUX_ECHO"; exec "$REAL_PY" "$FAUX" --port {port} --nom {nom} --memoire {memoire} --delai 0.3'`,
  "await essayer('lumen-petit-b')",
  'sortie.signaux = signaux',
  'console.log(JSON.stringify(sortie))',
  'process.exit(0)',
  '',
].join('\n')

/** Lignes « mot heure » d'un journal (fausse calibration, contrôle du verrou au démarrage du faux moteur). */
const journalDe = (f) =>
  (existsSync(f) ? readFileSync(f, 'utf8') : '')
    .split('\n')
    .filter(Boolean)
    .map((l) => ({ mot: l.split(' ')[0], t: Number(l.split(' ')[1]) * 1000 }))

const tmp = mkdtempSync(path.join(os.tmpdir(), 'lumen-test-moteurs-'))
const nettoyer = () => {
  for (const p of procs) if (p.exitCode === null) p.kill('SIGKILL')
  try {
    execFileSync('pkill', ['-f', `faux_moteur.py.*${tmp}`])
  } catch {
    /* plus rien */
  }
}
process.on('exit', nettoyer)

try {
  const [pS, pL] = [await portLibre(), await portLibre()]
  const etat = path.join(tmp, 'etat')
  const config = path.join(tmp, 'config', 'strata', 'launch-presets')
  const launch = path.join(tmp, 'state', 'strata', 'launch')
  mkdirSync(config, { recursive: true })
  mkdirSync(launch, { recursive: true })
  // Faux préréglage Strata (comme ~/.config/strata/launch-presets) et son état (comme ~/.local/state/strata/launch)
  writeFileSync(path.join(config, 'flash-next-lumen.json'), JSON.stringify({ name: 'Flash-Next Lumen', port: pS, model: 'Q2_0' }))
  writeFileSync(path.join(config, 'autre-port.json'), JSON.stringify({ name: 'Autre', port: 9999 }))
  writeFileSync(path.join(launch, 'flash-next-lumen.json'), JSON.stringify({ model_name: ID_STRATA, port: pS, args: ['--native', MODELE] }))
  writeFileSync(path.join(launch, 'autre-port.json'), JSON.stringify({ model_name: 'ne-doit-pas-apparaitre', port: 9999 }))
  const pidStrata = path.join(tmp, 'strata.pid')
  // Faux listeur : ce qu'imprimerait « lumen_moteur --lister » (sans taille : Lumen la lit alors sur le disque), et un
  // compteur de ses lancements (la liste est gardée 30 s)
  const liste = path.join(tmp, 'liste.json')
  const appels = path.join(tmp, 'appels-listeur')
  writeFileSync(liste, JSON.stringify({ modeles: [{ nom: ID_LUMEN, chemin: MODELE, fichiers: [MODELE], pris_en_charge: true, raison: null }] }))
  const env = {
    LUMEN_ETAT_DIR: etat,
    XDG_CONFIG_HOME: path.join(tmp, 'config'),
    XDG_STATE_HOME: path.join(tmp, 'state'),
    STRATA_URL: `http://127.0.0.1:${pS}`,
    // Strata : un lanceur qui rend la main une fois le serveur prêt, et une commande d'arrêt (comme strata launch --no-tui / --stop)
    STRATA_CMD: `${PY} ${FAUX} --port ${pS} --nom ${ID_STRATA} --delai 2 --detache --fichier-pid ${pidStrata}`,
    STRATA_STOP_CMD: `kill $(cat ${pidStrata}) 2>/dev/null; true`,
    // Notre moteur : un processus qui reste au premier plan, arrêté par Lumen lui-même
    LUMEN_MOTEUR_URL: `http://127.0.0.1:${pL}`,
    LUMEN_MOTEUR_CMD: `exec ${PY} ${FAUX} --port ${pL} --nom ${ID_LUMEN} --delai 2 --pause 0.03 --fichier-pid ${path.join(tmp, 'lumen.pid')}`,
    LUMEN_MOTEUR_LISTER_CMD: `echo x >> '${appels}'; cat '${liste}'`,
    // Déjà trouvé par le listeur : pas de doublon
    LUMEN_MOTEUR_MODELE: MODELE,
    // Tant que ce fichier existe, /props du faux moteur ne répond pas (moteur trop occupé)
    LUMEN_FAUX_PROPS_MUET: path.join(tmp, 'props-muet'),
  }
  console.log(`Faux Strata : ${pS}, faux moteur de Lumen : ${pL}, dossier : ${tmp}`)
  const { base, vite } = await lancerVite(env)
  console.log(`Vite de test : ${base}`)
  const journalLumen = () => (existsSync(path.join(etat, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat, 'moteur', 'lumen.log'), 'utf8') : '')
  const demarrages = () => journalLumen().split('\n').filter((l) => /^=== .* : Lumen démarre /.test(l)).length

  console.log('\n1. Moteurs arrêtés : modèles visibles')
  {
    const l = await getJson(`${base}/lumen/api/tags`)
    const s = await getJson(`${base}/strata/api/tags`)
    verifier('lumen : modèle du listeur listé moteur arrêté (sans doublon avec LUMEN_MOTEUR_MODELE)', l.body.models?.map((m) => m.name).join() === LUMEN, JSON.stringify(l.body))
    verifier('strata : modèle du préréglage listé (pas celui d’un autre port)', s.body.models?.map((m) => m.name).join() === STRATA, JSON.stringify(s.body))
    verifier('taille lue sur le fichier', l.body.models?.[0]?.size > 1e9)
    verifier('ps vide', (await getJson(`${base}/lumen/api/ps`)).body.models.length === 0 && (await getJson(`${base}/strata/api/ps`)).body.models.length === 0)
    const show = await postJson(`${base}/lumen/api/show`, { model: LUMEN })
    verifier('show sans cache : 503 (Lumen réessaiera)', show.status === 503, JSON.stringify(show))
    verifier('ports libres', !(await enLigne(pS)) && !(await enLigne(pL)))
  }

  console.log('\n2. Démarrage automatique (moteur de Lumen) au premier message')
  {
    const r = await discuter(base, LUMEN, { body: { think: true, keep_alive: '30m' } })
    verifier('réponse reçue', r.status === 200 && r.content === `Bonjour de ${ID_LUMEN} !`, JSON.stringify(r))
    verifier('réflexion séparée', r.thinking === 'Je réfléchis.')
    verifier('la requête a attendu le chargement (≥ 2 s)', r.ms >= 2000, `${r.ms} ms`)
    verifier('load_duration rapporté', r.done?.load_duration > 1.5e9, String(r.done?.load_duration))
    const ps = await getJson(`${base}/lumen/api/ps`)
    const exp = Date.parse(ps.body.models?.[0]?.expires_at) - Date.now()
    verifier('ps : chargé, arrêt programmé dans ~30 min', ps.body.models?.[0]?.name === LUMEN && exp > 29 * 60e3 && exp <= 30 * 60e3, JSON.stringify(ps.body))
    const cache = JSON.parse(readFileSync(path.join(etat, 'moteurs.json'), 'utf8'))
    verifier('cache moteurs.json rempli (gabarit)', cache.modeles?.[LUMEN]?.template?.includes('reasoning_effort'))
    const show = await postJson(`${base}/lumen/api/show`, { model: LUMEN })
    verifier('show : gabarit et capacités', show.status === 200 && show.body.capabilities.includes('thinking') && show.body.model_info['lumen.context_length'] === 32768)
    const r2 = await discuter(base, LUMEN, { body: { think: false, keep_alive: '30m' } })
    verifier('2e message : pas de redémarrage', r2.content === `Bonjour de ${ID_LUMEN} !` && r2.thinking === '' && demarrages() === 1, `${demarrages()} démarrages`)
    const n = readFileSync(appels, 'utf8').split('\n').filter(Boolean).length
    verifier('listeur lancé une seule fois (liste gardée 30 s)', n === 1, `${n} lancements`)
    // /props muet (moteur occupé) : ce que Lumen sait du modèle reste (avant : gabarit vide, sans réflexion, écrit dans
    // moteurs.json par-dessus le bon)
    const muet = path.join(tmp, 'props-muet')
    writeFileSync(muet, '')
    const psMuet = await getJson(`${base}/lumen/api/ps`)
    const tagsMuet = await getJson(`${base}/lumen/api/tags`)
    const cacheMuet = JSON.parse(readFileSync(path.join(etat, 'moteurs.json'), 'utf8')).modeles?.[LUMEN]
    verifier('/props muet : modèle toujours listé comme chargé', psMuet.body.models?.[0]?.name === LUMEN && tagsMuet.body.models?.some((m) => m.name === LUMEN), JSON.stringify(psMuet.body))
    verifier('/props muet : gabarit et capacités gardés dans moteurs.json', cacheMuet?.template?.includes('reasoning_effort') && cacheMuet?.thinking === true, JSON.stringify(cacheMuet).slice(0, 200))
    const showMuet = await postJson(`${base}/lumen/api/show`, { model: LUMEN })
    verifier('/props muet : show garde la réflexion et le gabarit', showMuet.status === 200 && showMuet.body.capabilities.includes('thinking') && String(showMuet.body.template ?? '').includes('reasoning_effort'), JSON.stringify(showMuet.body).slice(0, 200))
    rmSync(muet, { force: true })
    // Appels d'outils en flux : chacun part dès qu'il est complet (l'interface lance une lecture pendant que le modèle
    // écrit les suivants, src/chat.ts), dans l'ordre, une seule fois
    const t0 = Date.now()
    const rf = await fetch(`${base}/lumen/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: LUMEN, stream: true, think: false, keep_alive: '30m',
        messages: [{ role: 'user', content: 'Lis ces fichiers. [[outil read_file {"path": "a.py"}]] [[outil web_fetch {"url": "https://exemple.fr/une-page-assez-longue"}]] [[outil list_dir {"path": "."}]]' }],
        tools: ['read_file', 'web_fetch', 'list_dir'].map((name) => ({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {}, required: [] } } })),
      }),
    })
    const recus = []
    let finFlux = 0
    let tampon = ''
    const dec = new TextDecoder()
    for await (const morceau of rf.body) {
      tampon += dec.decode(morceau, { stream: true })
      for (let nl; (nl = tampon.indexOf('\n')) >= 0; ) {
        const l = tampon.slice(0, nl).trim()
        tampon = tampon.slice(nl + 1)
        if (!l) continue
        const c = JSON.parse(l)
        for (const a of c.message?.tool_calls ?? []) recus.push({ nom: a.function.name, args: a.function.arguments, ms: Date.now() - t0 })
        if (c.done) finFlux = Date.now() - t0
      }
    }
    verifier('appels d’outils : les trois, dans l’ordre, une seule fois', recus.map((a) => a.nom).join() === 'read_file,web_fetch,list_dir' && recus[0].args.path === 'a.py', JSON.stringify(recus))
    verifier('appels d’outils : chacun envoyé dès qu’il est complet, bien avant la fin de la réponse', recus.length === 3 && recus[0].ms + 300 < recus[1].ms && recus[0].ms + 300 < finFlux, JSON.stringify({ recus, finFlux }))
  }

  console.log('\n3. Bascule : démarrer Strata arrête le moteur de Lumen')
  {
    const r = await postJson(`${base}/strata/api/chat`, { model: STRATA, messages: [{ role: 'user', content: 'Salut' }], stream: false, think: false, keep_alive: '30m' })
    verifier('Strata a répondu (lanceur détaché)', r.status === 200 && r.body.message?.content === `Bonjour de ${ID_STRATA} !`, JSON.stringify(r))
    verifier('moteur de Lumen arrêté, Strata en marche', !(await enLigne(pL)) && (await enLigne(pS)))
    const l = await getJson(`${base}/lumen/api/tags`)
    verifier('modèle Lumen toujours listé (capacités du cache)', l.body.models?.[0]?.name === LUMEN && l.body.models[0].capabilities.includes('thinking'))
    const show = await postJson(`${base}/lumen/api/show`, { model: LUMEN })
    verifier('show moteur arrêté : depuis le cache', show.status === 200 && show.body.template.includes('reasoning_effort'))
    const ps = await getJson(`${base}/strata/api/ps`)
    verifier('ps Strata : mémoire mesurée', ps.body.models?.[0]?.size > 0, JSON.stringify(ps.body))
  }

  console.log('\n4. Retour au moteur de Lumen : Strata arrêté par sa commande d’arrêt')
  {
    const r = await discuter(base, LUMEN, { body: { keep_alive: '2s' } })
    verifier('réponse', r.content === `Bonjour de ${ID_LUMEN} !`, JSON.stringify(r))
    verifier('Strata arrêté', !(await enLigne(pS)) && (await attendre(() => !existsSync(pidStrata), 2000)))
  }

  console.log('\n5. Arrêt après inactivité (keep_alive 2 s)')
  {
    await sleep(1000)
    verifier('encore en marche après 1 s', await enLigne(pL))
    verifier('arrêté après ~2 s', await attendre(async () => !(await enLigne(pL)), 4000))
    verifier('ps vide, modèle toujours listé', (await getJson(`${base}/lumen/api/ps`)).body.models.length === 0 && (await getJson(`${base}/lumen/api/tags`)).body.models.length === 1)
  }

  console.log('\n6. Chargement avec keep_alive -1, puis « Décharger »')
  {
    const r = await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: -1 })
    verifier('chargé', r.status === 200 && r.body.done_reason === 'load' && (await enLigne(pL)), JSON.stringify(r))
    await sleep(2500)
    verifier('keep_alive -1 : toujours en marche', await enLigne(pL))
    const ps = await getJson(`${base}/lumen/api/ps`)
    verifier('ps : pas d’échéance', ps.body.models?.[0]?.expires_at.startsWith('2999'), JSON.stringify(ps.body))
    const u = await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: 0 })
    verifier('« Décharger » arrête le moteur', u.status === 200 && u.body.done_reason === 'unload' && !(await enLigne(pL)), JSON.stringify(u))
  }

  console.log('\n7. Requêtes simultanées, moteur arrêté : un seul démarrage')
  {
    const avant = demarrages()
    const rs = await Promise.all([1, 2, 3].map(() => discuter(base, LUMEN, { body: { keep_alive: '30m' } })))
    verifier('trois réponses', rs.every((r) => r.content === `Bonjour de ${ID_LUMEN} !`), JSON.stringify(rs))
    verifier('un seul démarrage', demarrages() === avant + 1, `${demarrages() - avant}`)
    await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: 0 })
  }

  console.log('\n8. Requête abandonnée pendant le démarrage')
  {
    const ctl = new AbortController()
    const p = discuter(base, LUMEN, { body: { keep_alive: '2s' }, signal: ctl.signal }).catch((e) => e)
    await sleep(500)
    ctl.abort()
    await p
    verifier('le démarrage continue', await attendre(() => enLigne(pL), 6000))
    verifier('puis arrêt après le keep_alive de la requête abandonnée', await attendre(async () => !(await enLigne(pL)), 5000))
  }

  console.log('\n9. Moteur lancé hors de Lumen : jamais arrêté pour inactivité')
  {
    const ext = spawn(PY, [FAUX, '--port', String(pL), '--nom', ID_LUMEN, '--modele', MODELE], { stdio: 'ignore' })
    procs.push(ext)
    await attendre(() => enLigne(pL), 10_000)
    const avant = demarrages()
    const r = await discuter(base, LUMEN, { body: { keep_alive: '1s' } })
    verifier('réponse sans démarrage', r.content === `Bonjour de ${ID_LUMEN} !` && demarrages() === avant)
    const ps = await getJson(`${base}/lumen/api/ps`)
    verifier('ps : pas d’échéance', ps.body.models?.[0]?.expires_at.startsWith('2999'), JSON.stringify(ps.body))
    await sleep(2500)
    verifier('toujours en marche après keep_alive', await enLigne(pL))
    await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: 0 })
    verifier('« Décharger » l’arrête quand même', await attendre(async () => ext.exitCode !== null && !(await enLigne(pL)), 5000))
  }

  console.log('\n10. Routes refusées')
  {
    const d = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ model: LUMEN }) })
    verifier('suppression refusée (400)', d.status === 400)
    const g = await postJson(`${base}/strata/api/generate`, { model: STRATA, prompt: 'x' })
    verifier('generate avec prompt refusé (400)', g.status === 400)
    const i = await discuter(base, 'lumen/inconnu')
    verifier('modèle inconnu : 404, rien de démarré', i.status === 404 && !(await enLigne(pL)), JSON.stringify(i))
  }

  console.log('\n11. Arrêt de Lumen : il arrête le moteur qu’il a lancé')
  {
    await discuter(base, LUMEN, { body: { keep_alive: -1 } })
    verifier('en marche', await enLigne(pL))
    vite.kill('SIGTERM')
    verifier('arrêté avec Lumen', await attendre(async () => vite.exitCode !== null && !(await enLigne(pL)), 10_000))
  }

  console.log('\n12. Échecs de démarrage')
  {
    const { base: b2, vite: v2 } = await lancerVite({ ...env, LUMEN_MOTEUR_CMD: 'echo "modèle illisible"; exit 3', STRATA_CMD: 'sleep 37.25', LUMEN_DEMARRAGE_S: '3' })
    const e = await discuter(b2, LUMEN)
    verifier('commande en échec : 502 avec la fin du journal', e.status === 502 && e.error.includes('code 3') && e.error.includes('modèle illisible'), JSON.stringify(e))
    const t = await discuter(b2, STRATA)
    verifier('trop long : 504 après 3 s', t.status === 504 && t.ms >= 3000 && t.ms < 30_000, JSON.stringify(t))
    const reste = () => {
      try {
        return execFileSync('pgrep', ['-f', 'sleep 37.25']).toString().trim()
      } catch {
        return ''
      }
    }
    verifier('le lanceur bloqué est arrêté après le délai', await attendre(() => !reste(), 3000))
    v2.kill('SIGTERM')
  }

  console.log('\n13. Plusieurs modèles pour notre moteur : chacun le démarre avec son fichier')
  // Hors du bloc : la section 14 relance Lumen avec les mêmes réglages
  const [pS2, pL2] = [await portLibre(), await portLibre()]
  const etat2 = path.join(tmp, 'etat2')
  const dossier = path.join(tmp, 'modeles')
  mkdirSync(dossier, { recursive: true })
  const fA = path.join(dossier, 'Faux-A-00001-of-00002.gguf')
  const fB = path.join(dossier, "faux b l'autre.gguf") // espace et apostrophe : {modele} doit être bien cité pour le shell
  for (const f of [fA, fB]) writeFileSync(f, 'GGUF')
  const liste2 = path.join(tmp, 'liste2.json')
  const panne = path.join(tmp, 'listeur-en-panne')
  const pid2 = path.join(tmp, 'lumen2.pid')
  const [A, B] = ['lumen/lumen-faux-a', 'lumen/lumen-faux-b']
  const ecrireListe2 = (modeles) => writeFileSync(liste2, JSON.stringify({ modeles }))
  const fiche = (nom, chemin, taille, modifie, extra = {}) => ({
    nom, chemin, fichiers: [chemin], taille, modifie, architecture: 'qwen35moe', titre: nom, contexte: 262144, pris_en_charge: true, raison: null, ...extra,
  })
  const ficheA = fiche('lumen-faux-a', fA, 1111111111, '2026-11-25T20:47:00Z', { fichiers: [fA, fA.replace('-00001-of-', '-00002-of-')] })
  const ficheB = fiche('lumen-faux-b', fB, 2222222222, '2026-11-24T08:00:00Z')
  const ficheNon = fiche('lumen-pas-pour-nous', path.join(dossier, 'llama.gguf'), 5, '2026-11-24T08:00:00Z', {
    architecture: 'llama', pris_en_charge: false, raison: 'architecture « llama » non prise en charge',
  })
  ecrireListe2([ficheA, ficheB, ficheNon])
  const env2 = {
    LUMEN_ETAT_DIR: etat2,
    XDG_CONFIG_HOME: path.join(tmp, 'sans-strata'),
    XDG_STATE_HOME: path.join(tmp, 'sans-strata'),
    STRATA_URL: `http://127.0.0.1:${pS2}`,
    STRATA_CMD: 'exit 1',
    LUMEN_MOTEUR_URL: `http://127.0.0.1:${pL2}`,
    // Liste valable 1 s ; « en panne » tant que le fichier témoin existe
    LUMEN_MOTEUR_LISTER_CMD: `[ -e '${panne}' ] && { echo "listeur en panne" >&2; exit 4; }; cat '${liste2}'`,
    LUMEN_CATALOGUE_S: '1',
    // Absent de la liste : ajouté (compatibilité avec l'ancien réglage)
    LUMEN_MOTEUR_MODELE: MODELE,
    // Le modèle choisi : {modele} et {nom} dans la commande, LUMEN_MODELE_CHOISI et LUMEN_NOM_CHOISI dans l'environnement
    LUMEN_MOTEUR_CMD: `echo "choisi=$LUMEN_MODELE_CHOISI nom=$LUMEN_NOM_CHOISI modele=" {modele}; exec ${PY} ${FAUX} --port ${pL2} --nom {nom} --delai 1 --fichier-pid '${pid2}'`,
  }
  const noms = (r) => (r.body.models ?? []).map((m) => m.name).sort().join()
  /** Ids annoncés par le moteur qui écoute sur ce port ('' s'il n'y en a pas). */
  const annonceSur = async (port) => {
    try {
      return (await getJson(`http://127.0.0.1:${port}/v1/models`)).body.data.map((x) => x.id).join()
    } catch {
      return ''
    }
  }
  /** Nombre de faux moteurs vivants sur ce port. */
  const fauxSur = (port) => {
    try {
      return execFileSync('pgrep', ['-f', `faux_moteur.py --port ${port} `]).toString().trim().split('\n').filter(Boolean).length
    } catch {
      return 0
    }
  }
  const vivant = (pid) => {
    try {
      process.kill(pid, 0)
      return true
    } catch {
      return false
    }
  }
  {
    const { base: b3, vite: v3 } = await lancerVite(env2)
    const journal2 = () => (existsSync(path.join(etat2, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat2, 'moteur', 'lumen.log'), 'utf8') : '')
    const demarrages2 = () => journal2().split('\n').filter((l) => /^=== .* : Lumen démarre /.test(l)).length
    const annonce = () => annonceSur(pL2)

    const t = await getJson(`${b3}/lumen/api/tags`)
    verifier('tags : les deux modèles du listeur et LUMEN_MOTEUR_MODELE, pas celui non pris en charge', noms(t) === [A, B, LUMEN].sort().join(), JSON.stringify(t.body))
    const mA = t.body.models?.find((m) => m.name === A)
    verifier('tags : taille et date données par le listeur', mA?.size === 1111111111 && mA?.modified_at === '2026-11-25T20:47:00Z', JSON.stringify(mA))

    const a = await discuter(b3, A, { body: { keep_alive: '30m' } })
    verifier('discussion sur A : le moteur démarre avec A et répond', a.status === 200 && a.content === 'Bonjour de lumen-faux-a !' && (await annonce()) === 'lumen-faux-a', JSON.stringify(a))
    verifier('A lancé avec son fichier ({modele}, {nom}, LUMEN_MODELE_CHOISI, LUMEN_NOM_CHOISI)', journal2().includes(`choisi=${fA} nom=lumen-faux-a modele= ${fA}`), journal2())
    const pidA = Number(readFileSync(pid2, 'utf8'))

    const b = await discuter(b3, B, { body: { keep_alive: '30m' } })
    verifier('discussion sur B : réponse de B', b.status === 200 && b.content === 'Bonjour de lumen-faux-b !', JSON.stringify(b))
    verifier('même port : le moteur annonce maintenant B', (await annonce()) === 'lumen-faux-b')
    verifier('A arrêté : un seul faux moteur vivant', !vivant(pidA) && fauxSur(pL2) === 1, `A vivant : ${vivant(pidA)}, faux moteurs : ${fauxSur(pL2)}`)
    verifier('B lancé avec son fichier (espace et apostrophe bien cités)', journal2().includes(`choisi=${fB} nom=lumen-faux-b modele= ${fB}`), journal2())
    verifier('deux démarrages en tout', demarrages2() === 2, `${demarrages2()}`)
    const ps = await getJson(`${b3}/lumen/api/ps`)
    verifier('ps : seul B est chargé', noms(ps) === B, JSON.stringify(ps.body))

    const c = await discuter(b3, LUMEN, { body: { keep_alive: '30m' } })
    verifier(
      'LUMEN_MOTEUR_MODELE : démarré avec ce fichier, à la place de B',
      c.content === `Bonjour de ${ID_LUMEN} !` && journal2().includes(`choisi=${MODELE} nom=${ID_LUMEN}`) && fauxSur(pL2) === 1,
      JSON.stringify(c),
    )

    // Listeur en panne : la dernière liste reste ; réparé, sa nouvelle liste est prise une fois l'ancienne périmée (1 s)
    writeFileSync(panne, '')
    await sleep(1300)
    verifier('listeur en panne : dernière liste gardée', noms(await getJson(`${b3}/lumen/api/tags`)) === [A, B, LUMEN].sort().join())
    rmSync(panne)
    ecrireListe2([ficheB, ficheNon])
    await sleep(1300)
    verifier('fichier A retiré : liste rafraîchie', noms(await getJson(`${b3}/lumen/api/tags`)) === [B, LUMEN].sort().join())
    const i = await discuter(b3, A)
    verifier('A retiré : 404, le moteur en marche n’est pas arrêté', i.status === 404 && (await annonce()) === ID_LUMEN, JSON.stringify(i))

    v3.kill('SIGTERM')
    verifier('arrêt de Lumen : moteur arrêté', await attendre(async () => v3.exitCode !== null && !(await enLigne(pL2)), 10_000))
  }

  console.log('\n14. Lumen relancé, listeur en panne : dernière liste gardée sur disque')
  {
    writeFileSync(panne, '')
    const { base: b4, vite: v4 } = await lancerVite(env2)
    const t = await getJson(`${b4}/lumen/api/tags`)
    verifier('liste reprise de moteurs.json', noms(t) === [B, LUMEN].sort().join(), JSON.stringify(t.body))
    v4.kill('SIGTERM')
    await attendre(() => v4.exitCode !== null, 5000)
  }

  console.log('\n15. Réglage de mémoire du moteur de Lumen (auto / rapide / econome)')
  {
    const pL3 = await portLibre()
    const etat3 = path.join(tmp, 'etat3')
    const pid3 = path.join(tmp, 'lumen3.pid')
    const echec3 = path.join(tmp, 'memoire-a-chaud-en-panne')     // présent : le faux moteur refuse le réglage à chaud
    const sansAuto3 = path.join(tmp, 'moteur-sans-auto')          // présent : le faux moteur refuse « auto » (400)
    rmSync(panne, { force: true })
    ecrireListe2([ficheA, ficheB, ficheNon])
    const env3 = {
      ...env2,
      LUMEN_ETAT_DIR: etat3,
      LUMEN_MOTEUR_URL: `http://127.0.0.1:${pL3}`,
      // Le mode : {memoire} dans la commande (annoncé par le faux moteur dans /props) et LUMEN_MEMOIRE dans l'environnement
      LUMEN_MOTEUR_CMD: `echo "memoire_env=$LUMEN_MEMOIRE"; LUMEN_FAUX_MEMOIRE_ECHEC='${echec3}' LUMEN_FAUX_SANS_AUTO='${sansAuto3}' exec ${PY} ${FAUX} --port ${pL3} --nom {nom} --memoire {memoire} --delai 1 --fichier-pid '${pid3}'`,
    }
    const cache3 = () => {
      try {
        return JSON.parse(readFileSync(path.join(etat3, 'moteurs.json'), 'utf8'))
      } catch {
        return {}
      }
    }
    const journal3 = () => (existsSync(path.join(etat3, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat3, 'moteur', 'lumen.log'), 'utf8') : '')
    const modeAnnonce = async () => {
      try {
        return (await getJson(`http://127.0.0.1:${pL3}/props`)).body.lumen_memoire ?? null
      } catch {
        return null
      }
    }
    const lirePid = () => Number(readFileSync(pid3, 'utf8'))

    let { base: b5, vite: v5 } = await lancerVite(env3)
    const reglages = (corps) => (corps === undefined ? getJson(`${b5}/lumen/api/reglages`) : postJson(`${b5}/lumen/api/reglages`, corps))
    const g = await reglages()
    // Rien d'enregistré : « auto » sous macOS, « rapide » ailleurs (sur PC, « auto » vaudrait econome : un recul)
    const defaut = process.platform === 'darwin' ? 'auto' : 'rapide'
    verifier(`GET par défaut : ${defaut} (auto sous macOS, rapide ailleurs)`, g.status === 200 && g.body.memoire === defaut, JSON.stringify(g))
    const inv = await reglages({ memoire: 'turbo' })
    const illisible = await fetch(`${b5}/lumen/api/reglages`, { method: 'POST', body: 'pas du JSON' })
    verifier(
      'POST invalide : 400 avec un message, rien d’enregistré',
      inv.status === 400 && inv.body.error.includes('turbo') && inv.body.error.includes('econome') && inv.body.error.includes('auto') && illisible.status === 400 && cache3().memoire === undefined,
      JSON.stringify(inv),
    )
    const r1 = await reglages({ memoire: 'econome' })
    verifier('POST econome, moteur arrêté : enregistré, pas de redémarrage', r1.status === 200 && r1.body.memoire === 'econome' && r1.body.redemarrage === false && cache3().memoire === 'econome', JSON.stringify(r1))
    const t = await getJson(`${b5}/lumen/api/tags`)
    verifier('tags : chaque modèle lumen porte le réglage (estimation de l’interface)', t.body.models?.length === 3 && t.body.models.every((m) => m.memoire === 'econome'), JSON.stringify(t.body))
    verifier(
      'moteurs.json : la liste écrite ensuite garde le réglage (rien d’écrasé)',
      await attendre(() => cache3().memoire === 'econome' && cache3().listes?.lumen?.length === 2, 3000),
      JSON.stringify(cache3()),
    )

    v5.kill('SIGTERM')
    await attendre(() => v5.exitCode !== null, 5000)
    ;({ base: b5, vite: v5 } = await lancerVite(env3))
    verifier('relu après relance de Lumen', (await reglages()).body.memoire === 'econome')

    const a = await discuter(b5, A, { body: { keep_alive: '30m' } })
    verifier(
      'démarrage suivant : le moteur reçoit econome ({memoire} et LUMEN_MEMOIRE)',
      a.content === 'Bonjour de lumen-faux-a !' && (await modeAnnonce()) === 'econome' && journal3().includes("--memoire 'econome'") && journal3().includes('memoire_env=econome'),
      `${JSON.stringify(a)}\n${journal3()}`,
    )

    const avant = lirePid()
    const r2 = await reglages({ memoire: 'rapide' })
    verifier(
      'POST rapide pendant qu’il tourne (lancé par Lumen) : appliqué à chaud, sans redémarrage',
      r2.status === 200 && r2.body.memoire === 'rapide' && r2.body.applique === true && r2.body.redemarrage === false && (await modeAnnonce()) === 'rapide',
      JSON.stringify(r2),
    )
    verifier('à chaud : même processus, toujours un seul faux moteur', lirePid() === avant && vivant(avant) && fauxSur(pL3) === 1, `${avant} → ${lirePid()}`)

    // En secours, si le moteur ne sait pas changer à chaud : redémarré avec le même modèle, réponse une fois prêt
    writeFileSync(echec3, '')
    const t0 = Date.now()
    const r2b = await reglages({ memoire: 'econome' })
    rmSync(echec3, { force: true })
    verifier(
      'réglage à chaud en panne : redémarré, réponse une fois prêt',
      r2b.status === 200 && r2b.body.memoire === 'econome' && r2b.body.redemarrage === true && !r2b.body.applique && Date.now() - t0 >= 1000 && (await modeAnnonce()) === 'econome',
      JSON.stringify(r2b),
    )
    verifier(
      'nouveau processus avec le même modèle, l’ancien arrêté, un seul faux moteur',
      lirePid() !== avant && !vivant(avant) && fauxSur(pL3) === 1 && (await annonceSur(pL3)) === 'lumen-faux-a' && journal3().includes('memoire_env=econome'),
      `${avant} → ${lirePid()}, ${fauxSur(pL3)} faux moteur(s)`,
    )
    const ps = await getJson(`${b5}/lumen/api/ps`)
    const exp = Date.parse(ps.body.models?.[0]?.expires_at) - Date.now()
    verifier('après le redémarrage : arrêt pour inactivité toujours programmé (~30 min)', exp > 29 * 60e3 && exp <= 30 * 60e3, JSON.stringify(ps.body))
    const apres = lirePid()
    const r3 = await reglages({ memoire: 'econome' })
    verifier('même mode : pas de redémarrage', r3.status === 200 && r3.body.redemarrage === false && lirePid() === apres && vivant(apres), JSON.stringify(r3))

    // Réglage « auto » (le moteur de cette copie le connaît : choices de --memoire dans lumen_moteur/__main__.py)
    const r5 = await reglages({ memoire: 'auto' })
    verifier(
      'POST auto pendant qu’il tourne : appliqué à chaud, même processus, enregistré',
      r5.status === 200 && r5.body.memoire === 'auto' && r5.body.applique === true && r5.body.redemarrage === false && !r5.body.note && (await modeAnnonce()) === 'auto' && lirePid() === apres && cache3().memoire === 'auto',
      JSON.stringify(r5),
    )
    // Moteur d'avant « auto » (le faux répond 400 à « auto ») : passé en econome à chaud, avec une note ; le réglage reste auto
    await reglages({ memoire: 'rapide' })
    writeFileSync(sansAuto3, '')
    const r6 = await reglages({ memoire: 'auto' })
    rmSync(sansAuto3, { force: true })
    verifier(
      'moteur qui ne connaît pas « auto » : econome appliqué à chaud, avec une note, sans redémarrage',
      r6.status === 200 && r6.body.memoire === 'auto' && r6.body.applique === true && r6.body.redemarrage === false && /econome/.test(r6.body.note ?? '') && (await modeAnnonce()) === 'econome' && lirePid() === apres && (await reglages()).body.memoire === 'auto',
      JSON.stringify(r6),
    )
    // Démarrage avec le réglage « auto » : le moteur le reçoit tel quel ({memoire} et LUMEN_MEMOIRE)
    await postJson(`${b5}/lumen/api/generate`, { model: A, keep_alive: 0 })
    const a5 = await discuter(b5, A, { body: { keep_alive: '30m' } })
    verifier(
      'démarrage suivant en auto : le moteur reçoit auto ({memoire} et LUMEN_MEMOIRE)',
      a5.content === 'Bonjour de lumen-faux-a !' && (await modeAnnonce()) === 'auto' && journal3().includes("--memoire 'auto'") && journal3().includes('memoire_env=auto') && lirePid() !== apres,
      `${JSON.stringify(a5)}\n${journal3().slice(-1500)}`,
    )

    // Lancé hors de Lumen : jamais tué ni redémarré ; le réglage s'applique à chaud
    await postJson(`${b5}/lumen/api/generate`, { model: A, keep_alive: 0 })
    const ext = spawn(PY, [FAUX, '--port', String(pL3), '--nom', 'lumen-faux-a', '--memoire', 'rapide', '--modele', MODELE], { stdio: 'ignore' })
    procs.push(ext)
    await attendre(() => enLigne(pL3), 10_000)
    const r4 = await reglages({ memoire: 'econome' })
    await sleep(500)
    verifier(
      'lancé hors de Lumen : pas redémarré, réglage appliqué à chaud',
      r4.status === 200 && r4.body.memoire === 'econome' && r4.body.redemarrage === false && r4.body.applique === true && ext.exitCode === null && (await modeAnnonce()) === 'econome',
      JSON.stringify(r4),
    )
    ext.kill('SIGTERM')
    await attendre(() => ext.exitCode !== null, 5000)
    v5.kill('SIGTERM')
  }

  /** Réglages communs des sections 16 à 18 : le vrai listeur et la vraie préparation, dans un dossier personnel à part. */
  const envBiblio = async (home, extra = {}) => ({
    HOME: home,
    XDG_CONFIG_HOME: path.join(home, '.config'),
    XDG_STATE_HOME: path.join(home, '.local', 'state'),
    STRATA_URL: `http://127.0.0.1:${await portLibre()}`,
    STRATA_CMD: 'exit 1',
    LUMEN_MOTEUR_URL: `http://127.0.0.1:${await portLibre()}`,
    LUMEN_MOTEUR_LISTER_CMD: '',
    LUMEN_MOTEUR_MODELE: '',
    LUMEN_MODELES_DIRS: path.join(home, 'pas-de-modeles'),
    // Jamais de vraie calibration : la fausse ne fait que noter qu'elle a été demandée
    LUMEN_CALIBRATION_CMD: `${PY} -c "import sys; open(sys.argv[1], 'a').write('demandee\\n'); print('{}')" '${path.join(home, 'calibrations-demandees')}'`,
    LUMEN_CALIBRATION_ATTENTE_S: '3600',
    ...extra,
  })
  const biblio = async (base) => (await getJson(`${base}/lumen/api/bibliotheque`)).body
  const BIB = (home) => path.join(home, '.lumen', 'modeles')

  console.log('\n16. Reprise des modèles d’Ollama (faux ~/.ollama dans un dossier personnel temporaire)')
  if (!MOTEUR_INSTALLE) console.log(SANS_VENV)
  else {
    const home = path.join(tmp, 'home16')
    const ollama = path.join(home, '.ollama', 'models')
    const blobs = path.join(ollama, 'blobs')
    mkdirSync(blobs, { recursive: true })
    const brut = path.join(tmp, 'gguf16')
    const [flash, llama, llamaVision, clip] = ecrireGguf([
      ['flash', path.join(brut, 'flash'), 1_500_000],
      ['llama', path.join(brut, 'llama'), 3_000_000],
      ['llama', path.join(brut, 'llama-vision'), 1_000_000],
      ['clip', path.join(brut, 'clip'), 500_000],
    ])
    const blob = (b) => {
      const p = path.join(blobs, `sha256-${sha256(b)}`)
      writeFileSync(p, b)
      return { p, digest: `sha256:${sha256(b)}`, size: b.length }
    }
    const [bFlash, bLlama, bLlamaVision, bClip] = [flash, llama, llamaVision, clip].map(blob)
    const bGabarit = blob(Buffer.from('{{ .System }}<|im_start|>user\n{{ .Prompt }}<|im_end|>'))
    const bParams = blob(Buffer.from(JSON.stringify({ temperature: 0.4, num_ctx: 8192 })))
    const couche = (b, type) => ({ mediaType: `application/vnd.ollama.image.${type}`, digest: b.digest, size: b.size })
    const manifeste = (...couches) => JSON.stringify({ schemaVersion: 2, layers: couches })
    const ecrireManifeste = (rel, contenu) => {
      const p = path.join(ollama, rel)
      mkdirSync(path.dirname(p), { recursive: true })
      writeFileSync(p, contenu)
    }
    // Ancien format (JSON) : un modèle et son alias (même fichier de poids)
    ecrireManifeste('manifests/registry.ollama.ai/library/faux-llama/7b', manifeste(couche(bLlama, 'model'), couche(bGabarit, 'template'), couche(bParams, 'params')))
    ecrireManifeste('manifests/registry.ollama.ai/library/mon-faux/latest', manifeste(couche(bLlama, 'model'), couche(bParams, 'params')))
    // Un alias d'un modèle pris en charge (comme « mon-ia » sur le fichier de WhiteRabbitNeo) : un modèle à part dans Lumen
    ecrireManifeste('manifests/registry.ollama.ai/library/mon-flash/latest', manifeste(couche(bFlash, 'model'), couche(bParams, 'params')))
    // Nouveau format : liens symboliques vers un manifeste rangé dans blobs/ ; l'un avec un projecteur (vision)
    for (const [rel, contenu] of [
      ['manifests-v2/hf.co/test/Faux-Flash-GGUF/Q2_0', manifeste(couche(bFlash, 'model'))],
      ['manifests-v2/hf.co/test/Faux-Vision-GGUF/Q4_K_M', manifeste(couche(bLlamaVision, 'model'), couche(bClip, 'projector'))],
    ]) {
      const b = blob(Buffer.from(contenu))
      mkdirSync(path.dirname(path.join(ollama, rel)), { recursive: true })
      symlinkSync(b.p, path.join(ollama, rel))
    }
    const avant = du(home)
    const empreintesAvant = readdirSync(blobs).map((n) => `${n}:${statSync(path.join(blobs, n)).size}`).sort().join()

    const env16 = await envBiblio(home)
    let { base, vite } = await lancerVite(env16)
    const fait = await attendre(async () => (await biblio(base)).reprise?.etat === 'fait', 30_000, 300)
    const b1 = await biblio(base)
    verifier('reprise lancée seule au démarrage de Lumen', fait && b1.reprise.vus === 5 && b1.reprise.nouveaux === 3, JSON.stringify(b1.reprise))
    verifier('aucun octet copié (du à peu près inchangé : < 200 ko de fiches)', du(home) - avant < 200_000, `${du(home) - avant} octets de plus`)
    const dossierFlash = path.join(BIB(home), 'faux-flash-q2_0')
    const lien = path.join(dossierFlash, 'modele.gguf')
    verifier('lien physique vers le blob (même inode, 2 noms)', existsSync(lien) && statSync(lien).ino === statSync(bFlash.p).ino && statSync(bFlash.p).nlink === 2)
    const t = await getJson(`${base}/lumen/api/tags`)
    const nomFlash = b1.modeles.find((e) => e.identifiant === 'hf.co/test/Faux-Flash-GGUF:Q2_0')?.name
    verifier('modèle repris pris en charge : dans /api/tags (avec son identifiant d’Ollama)', !!nomFlash && t.body.models.map((m) => m.name).includes(nomFlash), JSON.stringify(t.body))
    const ids = (t.body.bientot ?? []).map((e) => e.identifiant).sort()
    verifier(
      'modèles « bientôt » absents de /api/tags, listés à part (alias regroupé)',
      t.body.models.length === 2 && ids.join() === ['faux-llama:7b', 'hf.co/test/Faux-Vision-GGUF:Q4_K_M'].join() && t.body.bientot.every((e) => e.raison && e.origine === 'ollama'),
      JSON.stringify(t.body),
    )
    // Lot U1 : l'interface retrouve un ancien nom par l'identifiant, un modèle du catalogue par l'empreinte de son fichier
    const mFlash = t.body.models.find((m) => m.name === nomFlash)
    verifier(
      'identifiant d’origine et empreinte du fichier dans /api/tags',
      mFlash?.identifiant === 'hf.co/test/Faux-Flash-GGUF:Q2_0' && mFlash?.digest === sha256(flash),
      JSON.stringify(mFlash),
    )
    const alias = t.body.models.find((m) => m.identifiant === 'mon-flash:latest')
    verifier(
      'alias repris : un modèle à part, sur le même fichier, avec ses réglages (température, contexte)',
      alias?.name === 'lumen/lumen-mon-flash-latest' && alias.alias_de === nomFlash && alias.params?.temperature === 0.4 && alias.params?.num_ctx === 8192 && alias.digest === mFlash?.digest,
      JSON.stringify(alias),
    )
    const sa = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ model: alias?.name }) })
    verifier('supprimer un alias : refusé (400), il n’occupe aucune place à lui', sa.status === 400 && existsSync(lien), await sa.text())
    const v16 = await getJson(`${base}/lumen/api/version`)
    verifier(
      '/lumen/api/version : versions de Lumen et du moteur',
      v16.status === 200 && !!v16.body.version && v16.body.lumen === v16.body.version && typeof v16.body.moteur?.installe === 'boolean',
      JSON.stringify(v16.body),
    )
    verifier('vision : le projecteur est rattaché au modèle', t.body.bientot.find((e) => e.identifiant.includes('Vision'))?.vision === true)
    const fiche = path.join(dossierFlash, 'lumen.json')
    const mtime = statSync(fiche).mtimeMs
    const r = await postJson(`${base}/lumen/api/bibliotheque/reprendre`, {})
    verifier('relancer la reprise ne réécrit rien', r.status === 200 && r.body.nouveaux === 0 && statSync(fiche).mtimeMs === mtime, JSON.stringify(r.body))

    // Au plus une fois par heure : Lumen relancé ne refait pas la reprise
    vite.kill('SIGTERM')
    await attendre(() => vite.exitCode !== null, 5000)
    ;({ base, vite } = await lancerVite(env16))
    await sleep(1500)
    const b2 = await biblio(base)
    verifier('Lumen relancé moins d’une heure après : pas de nouvelle reprise', b2.reprise.etat === 'fait' && b2.reprise.date === r.body.date, JSON.stringify(b2.reprise))

    // Suppression d'un modèle repris : nos liens seulement, jamais les blobs ; et il n'est plus repris ensuite
    const d = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ model: nomFlash }) })
    verifier('suppression d’un modèle repris : 200, notre dossier retiré', d.status === 200 && !existsSync(dossierFlash), await d.text())
    verifier(
      'blobs d’Ollama intacts (mêmes fichiers, mêmes tailles, empreinte juste, un seul nom de nouveau)',
      readdirSync(blobs).map((n) => `${n}:${statSync(path.join(blobs, n)).size}`).sort().join() === empreintesAvant &&
        sha256(readFileSync(bFlash.p)) === sha256(flash) &&
        statSync(bFlash.p).nlink === 1 &&
        lstatSync(path.join(ollama, 'manifests-v2/hf.co/test/Faux-Flash-GGUF/Q2_0')).isSymbolicLink(),
    )
    const t2 = await getJson(`${base}/lumen/api/tags`)
    verifier('plus dans /api/tags', !t2.body.models.some((m) => m.name === nomFlash), JSON.stringify(t2.body))
    await postJson(`${base}/lumen/api/bibliotheque/reprendre`, {})
    verifier('reprise suivante : il ne revient pas', !existsSync(path.join(dossierFlash, 'modele.gguf')) && !(await getJson(`${base}/lumen/api/tags`)).body.models.some((m) => m.name === nomFlash))

    // Ollama supprime lui-même un modèle : Lumen retire ses liens (sinon les octets resteraient sur le disque)
    const dossierLlama = (await biblio(base)).bientot.find((e) => e.identifiant === 'faux-llama:7b')?.dossier.replace(/^~/, home)
    const o = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ identifiant: 'faux-llama:7b' }) })
    verifier(
      'après une suppression dans Ollama : nos liens retirés (alias compris), blob intact',
      o.status === 200 && !!dossierLlama && !existsSync(dossierLlama) && existsSync(bLlama.p) && statSync(bLlama.p).nlink === 1 && sha256(readFileSync(bLlama.p)) === sha256(llama),
      `${o.status} ${dossierLlama}`,
    )
    const z = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ model: 'lumen/inconnu' }) })
    verifier('suppression d’un modèle inconnu : 404', z.status === 404)
    vite.kill('SIGTERM')
    await attendre(() => vite.exitCode !== null, 5000)
  }

  console.log('\n17. Téléchargements depuis un faux Hugging Face : coupure, annulation, reprise, suppression')
  if (!MOTEUR_INSTALLE) console.log(SANS_VENV)
  else {
    const home = path.join(tmp, 'home17')
    mkdirSync(home, { recursive: true })
    const hf = await fauxHF()
    const brut = path.join(tmp, 'gguf17')
    const [petit, gros, vision, autre] = ecrireGguf([
      ['flash', path.join(brut, 'petit'), 2_000_000],
      ['llama', path.join(brut, 'gros'), 6_000_000],
      ['clip', path.join(brut, 'vision'), 100_000],
      ['llama', path.join(brut, 'autre'), 50_000],
    ])
    const REV = 'abc1234def'
    hf.depots.set('test/Faux-Flash-GGUF', new Map([['Q2_0/Faux-Flash-Q2_0.gguf', petit], ['mmproj-Faux-F16.gguf', vision], ['README.md', Buffer.from('# Faux')]]))
    hf.depots.set('test/Gros-GGUF', new Map([['Gros-Q4_K_M.gguf', gros]]))
    hf.depots.set('test/Autre-GGUF', new Map([['Autre-Q4_K_M.gguf', autre]]))
    hf.depots.set('test/Protege-GGUF', new Map([['Protege-Q4_K_M.gguf', autre]]))
    hf.proteges.add('test/Protege-GGUF')
    const { base, vite } = await lancerVite(await envBiblio(home, { LUMEN_HF_URL: hf.base }))

    // Comme le catalogue de src/lib/hardware.ts : source figée (…/resolve/<révision>/…), empreintes, sans vision
    const NOM = 'lumen/lumen-faux-flash-q2_0'
    hf.coupures.set('Q2_0/Faux-Flash-Q2_0.gguf', 1)
    const a = await tirer(base, {
      model: NOM,
      source: `https://huggingface.co/test/Faux-Flash-GGUF/resolve/${REV}/Q2_0/Faux-Flash-Q2_0.gguf`,
      sha256: { 'Faux-Flash-Q2_0.gguf': sha256(petit) },
      vision: false,
      identifiant: 'Faux-Flash-Q2_0',
    })
    const prog = a.lignes.filter((l) => l.evenement === 'progression')
    verifier('téléchargement réussi malgré une coupure (nouvel essai, puis Range)', a.status === 200 && !a.error && a.lignes.at(-1)?.status === 'success' && a.lignes.some((l) => l.evenement === 'nouvel_essai'), JSON.stringify(a.lignes.slice(-3)))
    const ranges = hf.cdn().map((q) => q.range)
    const repriseA = Number(/^bytes=(\d+)-$/.exec(ranges[1] ?? '')?.[1])
    verifier('reprise par Range après la coupure', ranges.length === 2 && ranges[0] === null && repriseA > 0 && repriseA <= Math.floor(petit.length / 2), JSON.stringify(hf.cdn()))
    verifier(
      'progression au format d’Ollama (status partout, total, completed croissant jusqu’au total)',
      a.lignes.every((l) => typeof l.status === 'string') &&
        a.lignes[0].status === 'pulling manifest' &&
        prog.length > 0 &&
        prog.every((p, i) => p.total === petit.length && (i === 0 || p.completed >= prog[i - 1].completed)) &&
        prog.at(-1).completed === petit.length &&
        a.lignes.some((l) => l.status === 'verifying sha256 digest'),
      JSON.stringify(prog.slice(-2)),
    )
    const dossier = path.join(BIB(home), 'faux-flash-q2_0')
    const fiche = lireJsonF(path.join(dossier, 'lumen.json'))
    verifier('fichier rangé dans ~/.lumen/modeles, SHA-256 juste, sans le fichier de vision', sha256(readFileSync(path.join(dossier, 'Faux-Flash-Q2_0.gguf'))) === sha256(petit) && !existsSync(path.join(dossier, 'mmproj-Faux-F16.gguf')))
    verifier('préparé de lui-même (fiche « pret », calibration planifiée)', fiche?.etat === 'pret' && fiche?.calibration?.etat === 'planifiee', JSON.stringify(fiche))
    const t = await getJson(`${base}/lumen/api/tags`)
    verifier('aussitôt dans /api/tags', t.body.models.some((m) => m.name === NOM), JSON.stringify(t.body))

    // Annulation : le client coupe, le téléchargement reçoit SIGTERM et garde son .part ; relancé, il reprend
    hf.debit = 1_500_000
    const ctl = new AbortController()
    const sourceGros = 'hf.co/test/Gros-GGUF:Q4_K_M'
    const b = await tirer(base, { model: 'lumen/lumen-gros-q4_k_m', source: sourceGros }, { signal: ctl.signal, surLigne: (l) => l.completed > 1_000_000 && ctl.abort() })
    const part = path.join(BIB(home), 'gros-q4_k_m', 'Gros-Q4_K_M.gguf.part')
    const arrete = await attendre(() => pgrep(`lumen_moteur.telechargement ${sourceGros}`) === 0, 8000)
    const taillePart = existsSync(part) ? statSync(part).size : 0
    verifier('annulation : processus arrêté (SIGTERM), .part gardé, pas de fichier final', arrete && taillePart > 1_000_000 && taillePart < gros.length && !existsSync(part.slice(0, -5)), `${b.lignes.length} lignes, .part ${taillePart}`)
    hf.debit = 0
    hf.requetes.length = 0
    const c = await tirer(base, { model: 'lumen/lumen-gros-q4_k_m', source: sourceGros, identifiant: 'Gros-Q4_K_M' })
    const reprise = c.lignes.find((l) => l.evenement === 'reprise')
    verifier(
      'relancé : reprise du .part (Range), SHA-256 juste',
      c.lignes.at(-1)?.status === 'success' && reprise?.octets_fichier === taillePart && hf.cdn()[0]?.range === `bytes=${taillePart}-` && sha256(readFileSync(part.slice(0, -5))) === sha256(gros),
      JSON.stringify({ reprise, cdn: hf.cdn(), fin: c.lignes.at(-1) }),
    )
    const tg = await getJson(`${base}/lumen/api/tags`)
    verifier('modèle non pris en charge téléchargé : « bientôt », pas dans /api/tags', !tg.body.models.some((m) => m.name.includes('gros')) && tg.body.bientot.some((e) => e.name === 'lumen/lumen-gros-q4_k_m' && e.origine === 'telecharge'), JSON.stringify(tg.body))

    // Empreinte du catalogue différente de celle du fichier : refusé ; dépôt protégé : message clair
    const e1 = await tirer(base, { model: 'lumen/lumen-autre-q4_k_m', source: 'hf.co/test/Autre-GGUF:Q4_K_M', sha256: { 'Autre-Q4_K_M.gguf': 'f'.repeat(64) } })
    verifier('empreinte différente du catalogue : erreur, pas de « success »', e1.error.includes('SHA-256') && !e1.lignes.some((l) => l.status === 'success'), JSON.stringify(e1.lignes.at(-1)))
    const e2 = await tirer(base, { model: 'lumen/hf.co/test/Protege-GGUF:Q4_K_M' })
    verifier('dépôt protégé : refusé avec un message clair', e2.error.includes('protégé') && e2.error.includes('HF_TOKEN'), e2.error)

    // Suppression d'un modèle téléchargé : son dossier
    const d = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ model: NOM }) })
    verifier('suppression : dossier effacé, plus dans /api/tags', d.status === 200 && !existsSync(dossier) && !(await getJson(`${base}/lumen/api/tags`)).body.models.some((m) => m.name === NOM), await d.text())
    const dg = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ model: 'lumen/lumen-gros-q4_k_m' }) })
    verifier('suppression d’un modèle « bientôt » téléchargé', dg.status === 200 && !existsSync(path.join(BIB(home), 'gros-q4_k_m')))
    vite.kill('SIGTERM')
    await attendre(() => vite.exitCode !== null, 5000)
  }

  console.log('\n18. Calibration automatique : jamais pendant qu’un moteur tourne, jamais de moteur pendant une calibration')
  if (!MOTEUR_INSTALLE) console.log(SANS_VENV)
  else {
    const home = path.join(tmp, 'home18')
    const fichier = path.join(BIB(home), 'faux-flash', 'Faux-Flash-Q2_0.gguf')
    ecrireGguf([['flash', fichier, 100_000]])
    // La vraie préparation (sans --calibrer-maintenant) : fiche « pret », calibration « planifiee »
    execFileSync(PY, ['-m', 'lumen_moteur.preparation', fichier], { cwd: path.join(RACINE, 'moteur'), env: { ...process.env, HOME: home } })
    const ficheP = path.join(path.dirname(fichier), 'lumen.json')
    verifier('fiche préparée : calibration planifiée', lireJsonF(ficheP)?.calibration?.etat === 'planifiee')
    const verrou = path.join(home, '.lumen', 'moteur', 'calibration.verrou')
    mkdirSync(path.dirname(verrou), { recursive: true })
    const script = path.join(tmp, 'faux_calibration.py')
    const verrouPy = path.join(tmp, 'verrou.py')
    writeFileSync(script, CALIBRATION_PY)
    writeFileSync(verrouPy, VERROU_PY)
    const jCal = path.join(tmp, 'calibration18.log')
    const jMot = path.join(tmp, 'verrou-au-demarrage18.log')
    const duree = path.join(tmp, 'duree18')
    writeFileSync(duree, '60')
    const tenu = () => execFileSync(PY, [verrouPy, verrou]).toString().startsWith('tenu')
    const lancees = () => journalDe(jCal).filter((l) => l.mot === 'lancee')
    const ollama = await fauxOllama()
    const pL = await portLibre()
    const NOM = 'lumen/lumen-faux-flash-q2_0'
    const { base, vite } = await lancerVite(
      await envBiblio(home, {
        LUMEN_MOTEUR_URL: `http://127.0.0.1:${pL}`,
        // Avant de démarrer, le faux moteur note si le verrou de calibration est tenu (il ne doit jamais l'être)
        LUMEN_MOTEUR_CMD: `${PY} '${verrouPy}' '${verrou}' >> '${jMot}'; exec ${PY} ${FAUX} --port ${pL} --nom {nom} --delai 1 --fichier-pid '${path.join(tmp, 'lumen18.pid')}'`,
        LUMEN_CALIBRATION_CMD: `${PY} '${script}'`,
        LUMEN_CALIBRATION_ATTENTE_S: '4',
        // Un faux Ollama avec un modèle chargé : Lumen ne doit plus jamais l'interroger (lot U1)
        OLLAMA_URL: ollama.url,
        FAUX_CALIB_JOURNAL: jCal,
        FAUX_CALIB_DUREE: duree,
      }),
    )
    // Le moteur démarre tout de suite (avant les 4 s de puce libre) : la calibration attend qu'il s'arrête
    const r1 = await discuter(base, NOM, { body: { keep_alive: '30m' } })
    const t = await getJson(`${base}/lumen/api/tags`)
    verifier('modèle à calibrer listé', t.body.models.some((m) => m.name === NOM), JSON.stringify(t.body))
    await sleep(5000)
    verifier('le moteur de Lumen tourne : pas de calibration', r1.content === 'Bonjour de lumen-faux-flash-q2_0 !' && lancees().length === 0, JSON.stringify(r1))

    const t0 = Date.now()
    await postJson(`${base}/lumen/api/generate`, { model: NOM, keep_alive: 0 })
    verifier('moteur arrêté : calibration lancée après 4 s sans moteur', (await attendre(() => lancees().length === 1, 10_000)) && lancees()[0].t - t0 >= 3900, `${lancees()[0]?.t - t0} ms`)
    verifier('elle tient le verrou ; la page Modèles le sait', (await attendre(() => tenu(), 3000)) && (await biblio(base)).calibration.etat === 'en_cours')

    // Un message de l'utilisateur : la calibration est arrêtée avant que le moteur démarre
    const r2 = await discuter(base, NOM, { body: { keep_alive: '30m' } })
    const j = journalDe(jCal)
    verifier('message pendant la calibration : arrêtée (SIGTERM), puis réponse', r2.content === 'Bonjour de lumen-faux-flash-q2_0 !' && j.some((l) => l.mot === 'interrompue') && !tenu(), JSON.stringify({ r2, j }))
    await sleep(3500)
    verifier('pas de nouvelle calibration tant que le moteur tourne', lancees().length === 1)

    // Puce de nouveau libre : la calibration interrompue est relancée ; un préchauffage attend qu'elle finisse
    writeFileSync(duree, '4')
    await postJson(`${base}/lumen/api/generate`, { model: NOM, keep_alive: 0 })
    verifier('calibration interrompue : relancée quand la puce est de nouveau libre', await attendre(() => lancees().length === 2 && tenu(), 10_000))
    const tP = Date.now()
    const pre = postJson(`${base}/lumen/api/chat`, { model: NOM, messages: [{ role: 'user', content: 'Sal' }], stream: false, options: { num_predict: 1 }, keep_alive: '30m' })
    await sleep(1500)
    verifier('préchauffage pendant la calibration : il attend, elle continue', tenu() && !journalDe(jCal).some((l) => l.mot === 'interrompue' && l.t > tP) && !(await enLigne(pL)))
    const rp = await pre
    const finie = journalDe(jCal).find((l) => l.mot === 'finie')
    const demarrages18 = journalDe(jMot)
    verifier('préchauffage servi une fois la calibration finie', rp.status === 200 && !!finie && demarrages18.at(-1).t >= finie.t, JSON.stringify({ rp: rp.status, finie, demarrages18 }))
    verifier('aucun moteur démarré pendant que le verrou était tenu', demarrages18.length === 3 && demarrages18.every((l) => l.mot === 'libre'), JSON.stringify(demarrages18))
    verifier('fiche : calibration finie', lireJsonF(ficheP)?.calibration?.etat === 'finie')
    await postJson(`${base}/lumen/api/generate`, { model: NOM, keep_alive: 0 })
    await sleep(6500)
    verifier('calibration finie : plus relancée', lancees().length === 2)
    verifier('aucune requête vers Ollama pendant tout ce temps (même avec un modèle chargé chez lui)', ollama.requetes === 0, `${ollama.requetes} requête(s)`)
    vite.kill('SIGTERM')
    await attendre(() => vite.exitCode !== null, 5000)
  }

  console.log('\n19. Plusieurs modèles de notre moteur à la fois : ports libres, budget de mémoire, file par modèle')
  {
    const GO = 1e9
    const pM = await portLibre() // adresse principale : celle des modèles géants
    const p0 = await portLibre() // dans la plage des ports (au début si possible), déjà pris par un autre programme
    const plage = p0 + 40 <= 65535 ? [p0, p0 + 40] : [p0 - 40, p0]
    const occupant = net.createServer().listen(p0, '127.0.0.1')
    procs.push({ exitCode: null, kill: () => occupant.close() })
    // Faux modèles de tailles choisies (Go), dans un dossier à espace et accent
    const d19 = path.join(tmp, 'modèles 19')
    const f19 = (n) => path.join(d19, `${n}.gguf`)
    const tailles = { 'lumen-petit-a': 2, 'lumen-petit-b': 3, 'lumen-petit-c': 4, 'lumen-embed': 0.3, 'lumen-geant': 50, 'lumen-experts-ssd': 6 }
    const liste19 = path.join(tmp, 'liste19.json')
    writeFileSync(liste19, JSON.stringify({ modeles: Object.entries(tailles).map(([n, t]) => fiche(n, f19(n), t * GO, '2026-11-26T10:00:00Z', { fichiers: [f19(n)] })) }))
    // Plans de placement (ce qu'imprimerait « lumen_moteur.placement --json ») : la mémoire de chaque modèle ; aucun
    // pour l'embedding (taille estimée : 0,3 Go + 256 Mio + 512 Mio ≈ 1,1 Go)
    const plan = (ram, extra = {}) => ({ repartition: 'carte', memoire: 'rapide', type_carte: 'integree', octets_ram: ram, octets_carte: ram, contexte: 32768, ...extra })
    const plans = {
      [f19('lumen-petit-a')]: plan(3 * GO, { octets_carte: 2.5 * GO }),
      [f19('lumen-petit-b')]: plan(4 * GO),
      [f19('lumen-petit-c')]: plan(5 * GO),
      [f19('lumen-experts-ssd')]: plan(6 * GO, { repartition: 'ssd' }),
    }
    const plans19 = path.join(tmp, 'plans19')
    mkdirSync(plans19, { recursive: true })
    writeFileSync(path.join(plans19, 'plans.json'), JSON.stringify(plans))
    // Le moteur de A annonce lui-même son plan dans /props (« lumen_plan »), comme le fera le vrai moteur sur PC
    writeFileSync(path.join(plans19, 'lumen-petit-a.json'), JSON.stringify(plans[f19('lumen-petit-a')]))
    const placementPy = path.join(tmp, 'faux_placement.py')
    writeFileSync(placementPy, PLACEMENT_PY)
    const appelsPlacement = path.join(tmp, 'placement19.log')
    const etat19 = path.join(tmp, 'etat19')
    const env19 = {
      ...env2,
      LUMEN_ETAT_DIR: etat19,
      LUMEN_MOTEUR_URL: `http://127.0.0.1:${pM}`,
      LUMEN_MOTEUR_LISTER_CMD: `cat '${liste19}'`,
      LUMEN_CATALOGUE_S: '30',
      LUMEN_MOTEUR_MODELE: '',
      LUMEN_MOTEUR_PORTS: `${plage[0]}-${plage[1]}`,
      LUMEN_BUDGET_MEMOIRE: '10G',
      LUMEN_PLACEMENT_CMD: `${PY} '${placementPy}' '${path.join(plans19, 'plans.json')}' '${appelsPlacement}'`,
      // {port} : un processus par modèle, chacun sur le port que Lumen lui donne
      LUMEN_MOTEUR_CMD: `exec ${PY} ${FAUX} --port {port} --nom {nom} --memoire {memoire} --delai 0.5 --pause 0.08 --plan '${plans19}/'{nom}'.json'`,
    }
    const { base: b19, vite: v19 } = await lancerVite(env19)
    const L = (n) => `lumen/${n}`
    const parler = (n, keepAlive = '30m') => discuter(b19, L(n), { body: { keep_alive: keepAlive, think: false } })
    const bonjour = (r, n) => r.status === 200 && r.content === `Bonjour de ${n} !`
    const charges19 = async () => Object.fromEntries(((await getJson(`${b19}/lumen/api/ps`)).body.models ?? []).map((m) => [m.name.replace(/^lumen\//, ''), m]))
    const noms19 = async () => Object.keys(await charges19()).sort().join()
    const journal19 = () => (existsSync(path.join(etat19, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat19, 'moteur', 'lumen.log'), 'utf8') : '')
    const demarrages19 = () => journal19().split('\n').filter((l) => /^=== .* : Lumen démarre /.test(l)).length
    const appels = () => (existsSync(appelsPlacement) ? readFileSync(appelsPlacement, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [])
    /** Faux moteurs vivants qui servent ce modèle, quel que soit leur port (un port libéré peut resservir aussitôt). */
    const fauxPour = (nom) => {
      try {
        return execFileSync('pgrep', ['-f', `faux_moteur.py --port [0-9]+ --nom ${nom} `]).toString().trim().split('\n').filter(Boolean).length
      } catch {
        return 0
      }
    }

    const a = await parler('lumen-petit-a')
    const b = await parler('lumen-petit-b')
    let c = await charges19()
    const portA = c['lumen-petit-a']?.lumen_port
    const portB = c['lumen-petit-b']?.lumen_port
    verifier('deux petits modèles ensemble : A et B répondent, tous deux chargés', bonjour(a, 'lumen-petit-a') && bonjour(b, 'lumen-petit-b') && Object.keys(c).sort().join() === 'lumen-petit-a,lumen-petit-b', JSON.stringify({ a, b, c }))
    verifier(
      'ports libres sans collision : distincts, dans la plage, ni le port déjà pris ni l’adresse principale',
      portA !== portB && [portA, portB].every((p) => p >= plage[0] && p <= plage[1] && p !== p0 && p !== pM) && (await enLigne(portA)) && (await enLigne(portB)) && !(await enLigne(pM)),
      `${portA}, ${portB} (pris : ${p0}, principal : ${pM})`,
    )
    verifier('un processus par modèle', fauxSur(portA) === 1 && fauxSur(portB) === 1 && (await annonceSur(portA)) === 'lumen-petit-a' && (await annonceSur(portB)) === 'lumen-petit-b')
    verifier(
      'ps : lumen_plan seulement si le moteur le donne (A), size_vram d’après ce plan',
      JSON.stringify(c['lumen-petit-a']?.lumen_plan) === JSON.stringify(plans[f19('lumen-petit-a')]) &&
        !('lumen_plan' in (c['lumen-petit-b'] ?? {})) &&
        c['lumen-petit-a'].size_vram <= Math.min(c['lumen-petit-a'].size, 2.5 * GO) &&
        c['lumen-petit-b'].size_vram === c['lumen-petit-b'].size,
      JSON.stringify(c),
    )
    verifier(
      'ps : size, context_length, expires_at (~30 min) et lumen_attente pour chacun',
      ['lumen-petit-a', 'lumen-petit-b'].every((n) => {
        const exp = Date.parse(c[n]?.expires_at) - Date.now()
        return c[n].size > 0 && c[n].context_length === 32768 && exp > 29 * 60e3 && exp <= 30 * 60e3 && c[n].lumen_attente === 0
      }),
      JSON.stringify(c),
    )
    // Réglage par défaut : « auto » sous macOS, dont le plan est celui d'« econome » (le planificateur ne connaît pas
    // « auto », et auto ne garantit que l'empreinte d'econome) ; « rapide » ailleurs
    const modePlan = process.platform === 'darwin' ? 'econome' : 'rapide'
    verifier(
      `taille tirée du plan de placement (FICHIER --memoire ${modePlan} --json, --sans-ggml sous macOS), chemin à espace intact`,
      appels().length === 2 &&
        appels()[0][0] === f19('lumen-petit-a') &&
        appels().every((x) => x[1] === '--memoire' && x[2] === modePlan && x[3] === '--json' && (process.platform !== 'darwin' || x[4] === '--sans-ggml')),
      JSON.stringify(appels()),
    )

    const e = await parler('lumen-embed')
    c = await charges19()
    verifier(
      'un modèle d’embeddings en plus (sans plan : estimé ≈ 1,1 Go) : les trois tiennent dans 10 Go',
      bonjour(e, 'lumen-embed') && Object.keys(c).sort().join() === 'lumen-embed,lumen-petit-a,lumen-petit-b' && (await enLigne(portA)) && (await enLigne(portB)),
      JSON.stringify(c),
    )

    await parler('lumen-petit-a') // A redevient le plus récent : B est maintenant le moins récemment utilisé
    const cc = await parler('lumen-petit-c')
    c = await charges19()
    verifier(
      'budget plein (3 + 4 + 1,1 + 5 Go) : le moins récemment utilisé (B) déchargé, A et l’embedding gardés',
      bonjour(cc, 'lumen-petit-c') &&
        Object.keys(c).sort().join() === 'lumen-embed,lumen-petit-a,lumen-petit-c' &&
        fauxPour('lumen-petit-b') === 0 &&
        (await annonceSur(portB)) !== 'lumen-petit-b' &&
        fauxPour('lumen-petit-a') === 1 &&
        (await annonceSur(portA)) === 'lumen-petit-a',
      JSON.stringify(c),
    )

    await parler('lumen-embed', '2s')
    c = await charges19()
    const portE = c['lumen-embed']?.lumen_port
    const expE = Date.parse(c['lumen-embed']?.expires_at) - Date.now()
    const expA = Date.parse(c['lumen-petit-a']?.expires_at) - Date.now()
    verifier('keep_alive par modèle : l’embedding s’arrêtera dans ~2 s, A toujours dans ~30 min', expE > 0 && expE <= 2000 && expA > 29 * 60e3, JSON.stringify(c))
    await sleep(800)
    verifier('l’embedding est encore là avant son échéance', await enLigne(portE))
    verifier('puis il s’arrête seul ; A et C restent', (await attendre(async () => !(await enLigne(portE)), 5000)) && (await noms19()) === 'lumen-petit-a,lumen-petit-c')

    const avantFile = demarrages19()
    const p1 = discuterChrono(b19, L('lumen-petit-a'))
    await sleep(150)
    const p2 = discuterChrono(b19, L('lumen-petit-a'))
    await sleep(350)
    const pendant = (await charges19())['lumen-petit-a']?.lumen_attente
    const [r1, r2] = await Promise.all([p1, p2])
    verifier('deux demandes au même modèle : la 2e attend son tour (lumen_attente = 1 pendant la 1re)', pendant === 1, `lumen_attente : ${pendant}`)
    verifier(
      '… elle ne commence qu’après la fin de la 1re, et les deux répondent',
      r1.texte === 'Bonjour de lumen-petit-a !' && r2.texte === r1.texte && r2.premier >= r1.fin - 20,
      JSON.stringify({ r1, r2 }),
    )
    verifier('… sans redémarrage', demarrages19() === avantFile, `${demarrages19() - avantFile} démarrage(s)`)

    const g = await parler('lumen-geant')
    c = await charges19()
    verifier(
      'un gros (50 Go > budget) chasse les autres : seul, sur l’adresse principale',
      bonjour(g, 'lumen-geant') && Object.keys(c).join() === 'lumen-geant' && c['lumen-geant'].lumen_port === pM && (await annonceSur(pM)) === 'lumen-geant' && !(await enLigne(portA)) && fauxSur(portA) === 0,
      JSON.stringify(c),
    )
    verifier('plus gros que tout le budget : pas de plan demandé', !appels().some((x) => x[0] === f19('lumen-geant')))
    const a2 = await parler('lumen-petit-a')
    c = await charges19()
    const portA2 = c['lumen-petit-a']?.lumen_port
    verifier('un petit après lui : le gros s’arrête (il ne cohabite pas), A sur un port libre', bonjour(a2, 'lumen-petit-a') && Object.keys(c).join() === 'lumen-petit-a' && portA2 !== pM && !(await enLigne(pM)), JSON.stringify(c))
    const h = await parler('lumen-experts-ssd')
    c = await charges19()
    verifier(
      'plan « ssd » (experts lus sur le SSD, 6 Go seulement) : seul aussi, sur l’adresse principale',
      bonjour(h, 'lumen-experts-ssd') && Object.keys(c).join() === 'lumen-experts-ssd' && c['lumen-experts-ssd'].lumen_port === pM && !(await enLigne(portA2)),
      JSON.stringify(c),
    )

    await postJson(`${b19}/lumen/api/generate`, { model: L('lumen-experts-ssd'), keep_alive: 0 })
    const [x, y] = await Promise.all([parler('lumen-petit-a'), parler('lumen-petit-b')])
    c = await charges19()
    const [pa, pb] = [c['lumen-petit-a']?.lumen_port, c['lumen-petit-b']?.lumen_port]
    verifier(
      'deux démarrages simultanés : deux ports différents, chacun son modèle',
      bonjour(x, 'lumen-petit-a') && bonjour(y, 'lumen-petit-b') && !!pa && !!pb && pa !== pb && (await annonceSur(pa)) === 'lumen-petit-a' && (await annonceSur(pb)) === 'lumen-petit-b',
      JSON.stringify(c),
    )

    const r = await postJson(`${b19}/lumen/api/reglages`, { memoire: 'econome' })
    const modes = await Promise.all([pa, pb].map(async (p) => (await getJson(`http://127.0.0.1:${p}/props`)).body.lumen_memoire))
    verifier('mode econome appliqué à chaque processus, à chaud', r.status === 200 && r.body.applique === true && r.body.redemarrage === false && modes.join() === 'econome,econome', JSON.stringify({ r: r.body, modes }))
    const rAuto = await postJson(`${b19}/lumen/api/reglages`, { memoire: 'auto' })
    const modesAuto = await Promise.all([pa, pb].map(async (p) => (await getJson(`http://127.0.0.1:${p}/props`)).body.lumen_memoire))
    verifier(
      'mode auto appliqué à chaque processus, à chaud',
      rAuto.status === 200 && rAuto.body.memoire === 'auto' && rAuto.body.applique === true && rAuto.body.redemarrage === false && modesAuto.join() === 'auto,auto',
      JSON.stringify({ r: rAuto.body, modes: modesAuto }),
    )
    await postJson(`${b19}/lumen/api/reglages`, { memoire: 'rapide' })

    const u = await postJson(`${b19}/lumen/api/generate`, { model: L('lumen-petit-a'), keep_alive: 0 })
    verifier('« Décharger » A : seul son processus s’arrête', u.body.done_reason === 'unload' && !(await enLigne(pa)) && (await enLigne(pb)) && (await noms19()) === 'lumen-petit-b')

    const ext = spawn(PY, [FAUX, '--port', String(pM), '--nom', 'lumen-petit-c', '--modele', MODELE], { stdio: 'ignore' })
    procs.push(ext)
    await attendre(() => enLigne(pM), 10_000)
    const avantExt = demarrages19()
    const rc = await parler('lumen-petit-c')
    c = await charges19()
    verifier(
      'moteur lancé hors de Lumen sur l’adresse principale : servi tel quel, à côté de B, sans échéance',
      bonjour(rc, 'lumen-petit-c') && demarrages19() === avantExt && c['lumen-petit-c']?.lumen_port === pM && c['lumen-petit-c'].expires_at.startsWith('2999') && !!c['lumen-petit-b'],
      JSON.stringify(c),
    )

    v19.kill('SIGTERM')
    verifier(
      'arrêt de Lumen : ses processus s’arrêtent, pas celui lancé hors de Lumen',
      (await attendre(async () => v19.exitCode !== null && !(await enLigne(pb)), 10_000)) && (await enLigne(pM)),
    )
    ext.kill('SIGTERM')
    await attendre(() => ext.exitCode !== null, 5000)
    occupant.close()
  }

  console.log('\n20. Windows, Linux et macOS simulés (process.platform) : Scripts\\python.exe, taskkill /T /F, chemins à espaces, mode mémoire par défaut')
  {
    // Chemin réel (macOS : /private/var/…), comme MOTEUR_DIR, tiré de import.meta.url
    const win = path.join(realpathSync(tmp), 'Lumen simulé')
    // Une copie du code des moteurs à côté d'un faux moteur « installé » : MOTEUR_DIR est le dossier moteur/ voisin
    mkdirSync(path.join(win, 'agent'), { recursive: true })
    for (const n of ['moteurs.ts', 'bibliotheque.ts', 'proc.ts', 'sortie.ts']) copyFileSync(path.join(RACINE, 'agent', n), path.join(win, 'agent', n))
    writeFileSync(path.join(win, 'package.json'), JSON.stringify({ type: 'module' }))
    mkdirSync(path.join(win, 'moteur', 'lumen_moteur'), { recursive: true })
    for (const n of ['__main__.py', 'catalogue.py', 'placement.py']) writeFileSync(path.join(win, 'moteur', 'lumen_moteur', n), n === '__main__.py' ? '# --memoire\n' : '')
    const pyWin = path.join(win, 'moteur', '.venv', 'Scripts', 'python.exe')
    const pyLinux = path.join(win, 'moteur', '.venv', 'bin', 'python')
    const bin = path.join(win, 'bin')
    for (const [f, s] of [[pyWin, FAUX_PYTHON_SH], [pyLinux, FAUX_PYTHON_SH], [path.join(bin, 'cmd.exe'), FAUX_CMD_SH], [path.join(bin, 'taskkill'), FAUX_TASKKILL_SH]]) {
      mkdirSync(path.dirname(f), { recursive: true })
      writeFileSync(f, s, { mode: 0o755 })
    }
    const modelesW = path.join(win, 'mes modèles')
    mkdirSync(modelesW, { recursive: true })
    const fA = path.join(modelesW, 'petit a.gguf')
    const fB = path.join(modelesW, "petit b l'autre.gguf")
    for (const f of [fA, fB]) writeFileSync(f, 'GGUF')
    const listeW = path.join(win, 'liste.json')
    writeFileSync(listeW, JSON.stringify({ modeles: [['lumen-petit-a', fA], ['lumen-petit-b', fB]].map(([n, f]) => fiche(n, f, 1e9, '2026-11-26T10:00:00Z', { fichiers: [f] })) }))
    const essai = path.join(win, 'essai.mjs')
    writeFileSync(essai, ESSAI_MJS)
    const j = (n) => path.join(win, `${n}.log`)
    const lireJ = (n) => (existsSync(j(n)) ? readFileSync(j(n), 'utf8') : '')
    const pPrincipal = await portLibre()
    const lancerEssai = async (systeme) => {
      for (const n of ['python', 'taskkill', 'cmd', 'echo']) rmSync(j(n), { force: true })
      // Rien d'enregistré d'un essai à l'autre (moteurs.json garde le réglage de mémoire : chaque système a son défaut)
      rmSync(path.join(win, 'état'), { recursive: true, force: true })
      // Sans PYTHONUTF8 ni PYTHONIOENCODING : ceux que voit le faux python viennent de Lumen
      const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^(LUMEN_|STRATA_|XDG_|OLLAMA_|PYTHONUTF8$|PYTHONIOENCODING$)/.test(k)))
      Object.assign(env, baseEnv(), {
        HOME: path.join(win, 'maison'),
        LUMEN_ETAT_DIR: path.join(win, 'état'),
        LUMEN_MOTEUR_URL: `http://127.0.0.1:${pPrincipal}`,
        STRATA_URL: `http://127.0.0.1:${await portLibre()}`,
        LUMEN_MODELES_DIRS: modelesW,
        PATH: `${bin}${path.delimiter}${process.env.PATH}`,
        SIMULE: systeme,
        REAL_PY: PY,
        FAUX,
        FAUX_LISTE: listeW,
        FAUX_JOURNAL: j('python'),
        FAUX_TASKKILL: j('taskkill'),
        FAUX_CMD: j('cmd'),
        FAUX_ECHO: j('echo'),
      })
      mkdirSync(env.HOME, { recursive: true })
      try {
        const out = execFileSync(process.execPath, [essai], { cwd: win, env, timeout: 120_000, stdio: ['ignore', 'pipe', 'pipe'] }).toString()
        return JSON.parse(out.trim().split('\n').at(-1))
      } catch (err) {
        return { erreur: `${err.message}\n${err.stderr ?? ''}${err.stdout ?? ''}`.slice(-2000) }
      }
    }

    const w = await lancerEssai('win32')
    const [jPy, jTk, jCmd, jEcho] = ['python', 'taskkill', 'cmd', 'echo'].map(lireJ)
    const [wa, wb] = w.essais ?? []
    verifier('Windows : l’environnement du moteur est moteur\\.venv\\Scripts\\python.exe', w.estWin === true && w.python === pyWin, JSON.stringify(w))
    verifier(
      'Windows : listeur lancé par lui, dossier à espace intact',
      w.modeles?.join() === 'lumen-petit-a,lumen-petit-b' && jPy.includes(`[-m][lumen_moteur][--lister][${modelesW}]`),
      `${JSON.stringify(w)}\n${jPy}`,
    )
    verifier(
      'Windows : moteur lancé par lui, fichier à espace intact, sur un port libre',
      jPy.includes(`[--modele][${fA}][--nom][lumen-petit-a]`) && wa?.annonce === 'lumen-petit-a' && Number(new URL(wa.url).port) !== pPrincipal && wa.ps?.[0]?.port === Number(new URL(wa.url).port),
      `${JSON.stringify(wa)}\n${jPy}`,
    )
    verifier('Windows : plan demandé sans --sans-ggml (réservé à macOS)', jPy.includes(`[-m][lumen_moteur.placement][${fA}][--memoire][rapide][--json]`) && !jPy.includes('--sans-ggml'), jPy)
    const appelsPy = jPy.trim().split('\n')
    verifier(
      'Windows : chaque Python lancé en UTF-8 (PYTHONUTF8=1, PYTHONIOENCODING=utf-8 : listeur, plan, moteur), sans quoi les accents arrivent en cp1252',
      ['[--lister]', '[lumen_moteur.placement]', '[--modele]'].every((a) => appelsPy.some((l) => l.includes(a))) && appelsPy.every((l) => l.endsWith('{utf8=1,utf-8}')),
      jPy,
    )
    verifier('Windows : arrêt par taskkill /PID … /T /F (tout l’arbre), puis plus personne', /^\/PID \d+ \/T \/F$/m.test(jTk) && wa?.apres === 'arrete', jTk)
    verifier(
      'Windows : commande de réglage par cmd.exe /d /s /c "…", guillemets et apostrophe intacts',
      jCmd.startsWith('"echo modele=') && jCmd.includes('--nom "lumen-petit-b"') && jEcho.trim() === `modele=${fB}` && wb?.annonce === 'lumen-petit-b' && wb?.apres === 'arrete' && jTk.trim().split('\n').length === 2,
      `${jCmd}\n${jEcho}\n${jTk}\n${JSON.stringify(wb)}`,
    )
    verifier('Windows : jamais de SIGINT, de SIGTERM ni de SIGKILL', Array.isArray(w.signaux) && w.signaux.length === 0, JSON.stringify(w.signaux))

    const l = await lancerEssai('linux')
    const jPyL = lireJ('python')
    verifier(
      'Linux : le même code que macOS (.venv/bin/python, SIGTERM au groupe, ni taskkill ni cmd.exe)',
      l.estWin === false && l.python === pyLinux && l.essais?.length === 2 && l.essais.every((x) => x.apres === 'arrete') && l.signaux?.includes('SIGTERM') && !lireJ('taskkill') && !lireJ('cmd') && lireJ('echo').trim() === `modele=${fB}`,
      JSON.stringify(l),
    )
    verifier('Linux : plan demandé sans --sans-ggml', jPyL.includes(`[-m][lumen_moteur.placement][${fA}][--memoire][rapide][--json]`) && !jPyL.includes('--sans-ggml'), jPyL)
    verifier(
      'Windows et Linux : rapide par défaut (« auto » y vaudrait econome), donné au moteur et à la commande de réglage',
      w.reglage === 'rapide' && l.reglage === 'rapide' && [...(w.essais ?? []), ...(l.essais ?? [])].map((x) => x.memoire).join() === 'rapide,rapide,rapide,rapide' && jPyL.includes('[--memoire][rapide]'),
      JSON.stringify({ w: w.essais, l: l.essais }),
    )

    // macOS : « auto » par défaut. Ce faux moteur ne le connaît pas (« # --memoire » seul dans __main__.py) : il reçoit
    // « econome », lui comme la commande de réglage ({memoire}) ; plan d'econome
    const m1 = await lancerEssai('darwin')
    const jPyM1 = lireJ('python')
    const lancementM1 = jPyM1.split('\n').find((x) => x.includes('[--modele]')) ?? ''
    verifier(
      'macOS, moteur qui ne connaît pas « auto » : réglage auto par défaut, econome donné au moteur et à {memoire}',
      m1.reglage === 'auto' && lancementM1.includes('[--memoire][econome]') && m1.essais?.map((x) => x.memoire).join() === 'econome,econome' && m1.essais.every((x) => x.apres === 'arrete'),
      `${JSON.stringify(m1)}\n${jPyM1}`,
    )
    verifier('macOS : plan d’econome pour « auto », avec --sans-ggml', jPyM1.includes(`[-m][lumen_moteur.placement][${fA}][--memoire][econome][--json][--sans-ggml]`), jPyM1)

    // Le même, une fois le moteur à jour (« auto » dans les choix de --memoire) : auto donné tel quel
    writeFileSync(path.join(win, 'moteur', 'lumen_moteur', '__main__.py'), '    p.add_argument("--memoire", choices=("rapide", "econome", "auto"), default=None)\n')
    const m2 = await lancerEssai('darwin')
    const jPyM2 = lireJ('python')
    const lancementM2 = jPyM2.split('\n').find((x) => x.includes('[--modele]')) ?? ''
    verifier(
      'macOS, moteur qui connaît « auto » : auto donné au moteur et à {memoire}, plan toujours d’econome',
      m2.reglage === 'auto' && lancementM2.includes('[--memoire][auto]') && m2.essais?.map((x) => x.memoire).join() === 'auto,auto' && jPyM2.includes(`[--memoire][econome][--json][--sans-ggml]`),
      `${JSON.stringify(m2)}\n${jPyM2}`,
    )
  }
} catch (e) {
  echecs.push(String(e))
  console.log(`  ERREUR ${e?.stack ?? e}`)
} finally {
  nettoyer()
  await sleep(300)
  rmSync(tmp, { recursive: true, force: true })
}

console.log(`\n${ok} vérifications réussies, ${echecs.length} échec(s)${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
process.exit(echecs.length ? 1 : 0)
