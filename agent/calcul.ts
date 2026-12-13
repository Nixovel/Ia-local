// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outil « Calculer » (run_python) : le modèle fait exécuter un court programme Python au lieu de calculer « de tête »
 * (arithmétique, dates, statistiques, comptages, données). Appelé par le pont (agent/bridge.ts, POST /agent/tool),
 * état lu par l'interface (GET /agent/calcul : isolement disponible ou non).
 *
 * Isolement réel, et c'est lui qui permet de ne PAS demander de validation à l'utilisateur :
 *  - macOS : sandbox-exec, profil maison écrit pour chaque appel (profilMac) : tout est refusé sauf
 *      · lancer l'interpréteur lui-même (pas d'autre programme : ni shell, ni sous-processus, ni fork) ;
 *      · lire sa bibliothèque standard (son dossier d'installation, et pour Homebrew ses Cellar/opt : bibliothèques
 *        partagées comme mpdecimal ou xz), les bibliothèques et frameworks du système, les fuseaux horaires ;
 *      · lire et écrire dans un dossier temporaire créé pour l'appel et supprimé ensuite (le dossier de travail).
 *    Ni réseau (aucune règle network : même pas 127.0.0.1 ni le DNS), ni dossier personnel, ni /tmp, ni services du
 *    système (aucun mach-lookup), ni presse-papiers.
 *  - Linux : bwrap (bubblewrap), s'il est installé et autorisé par le noyau : espaces de noms neufs (réseau compris),
 *    /usr en lecture seule, dossier temporaire monté en /calcul, environnement vidé.
 *  - Windows, et Linux sans bwrap : pas d'isolement fiable sans droits d'administrateur. L'outil marche quand même
 *    (mêmes limites de temps et de sortie), mais l'interface demande alors la validation, comme pour run_command.
 *
 * Limites de chaque appel : délai (10 s par défaut, 60 s au plus ; RLIMIT_CPU en secours), sortie (≈ 20 Ko montrés,
 * arrêt au-delà de 2 Mo), mémoire (512 Mo : RLIMIT_AS sous Linux ; macOS n'applique aucune limite de mémoire aux
 * processus ordinaires, setrlimit y échoue, d'où une surveillance de la mémoire résidente toutes les 20 ms qui tue le
 * processus au-delà), fichiers écrits (16 Mo chacun, RLIMIT_FSIZE), 64 fichiers ouverts, pas de nouveau processus
 * (RLIMIT_NPROC, en plus du bac à sable).
 *
 * Python : l'interpréteur du système (Homebrew d'abord, puis python.org, puis celui des outils Xcode), lancé avec
 * -I -S -B (isolé : ni variables PYTHON*, ni site-packages, ni dossier du script dans le chemin ; rien d'écrit) :
 * bibliothèque standard seulement. Jamais un Python installé dans le dossier personnel (pyenv, conda…), sauf sous
 * Windows où c'est l'emplacement normal. LUMEN_CALCUL_PYTHON choisit un autre interpréteur (tests).
 *
 * Testé par scripts/test-calcul.mjs (refus : ~/.ssh, ~/Documents, écriture hors du dossier, réseau, sous-processus,
 * boucle infinie, bombe mémoire ; calculs normaux : math, fractions, datetime, statistics, itertools, json, decimal).
 */
import { execFile, spawn } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export const DELAI_DEFAUT_S = 10
export const DELAI_MAX_S = 60
/** Mémoire résidente au-delà de laquelle le calcul est arrêté. */
export const MEMOIRE_MAX = 512 * 2 ** 20
/** Caractères de sortie montrés au modèle (début et fin gardés). */
export const SORTIE_MONTREE = 20_000
/** Octets de sortie au-delà desquels le programme est arrêté (une boucle qui imprime sans fin). */
const SORTIE_ARRET = 2 * 2 ** 20
const FICHIER_MAX = 16 * 2 ** 20
const CODE_MAX = 200_000
/** Intervalle de la surveillance de la mémoire (macOS, Windows) : un `ps` coûte ≈ 1 ms. */
const SURVEILLANCE_MS = process.platform === 'win32' ? 200 : 20

const isMac = process.platform === 'darwin'
const isWin = process.platform === 'win32'
const isLinux = process.platform === 'linux'

export type MoyenIsolement = 'sandbox-exec' | 'bwrap'
/** Ce que l'interface sait de l'outil : disponible (un Python trouvé), isolé (sinon : validation demandée). */
export type EtatCalcul = {
  disponible: boolean
  isole: boolean
  moyen: MoyenIsolement | null
  python: string | null
  version: string | null
  /** Explication en français (affichée dans Réglages et renvoyée au modèle si l'outil ne peut pas tourner). */
  raison: string
}
type InfoPython = { exe: string; prefixe: string; version: string; avant: string[] }

// ---------- Recherche de l'interpréteur ----------

/** Petit programme de confiance, lancé SANS bac à sable une fois par session, pour situer l'interpréteur. */
const SONDE = 'import sys,os,json;print(json.dumps({"exe":os.path.realpath(sys.executable),"prefixe":os.path.realpath(sys.base_prefix),"version":sys.version.split()[0]}))'

function executer(cmd: string, args: string[], delaiMs: number, env?: NodeJS.ProcessEnv): Promise<{ code: number | null; out: string; err: string }> {
  return new Promise((resolve) => {
    execFile(cmd, args, { timeout: delaiMs, env: env ?? envMinimal(os.tmpdir()), windowsHide: true, maxBuffer: 1 << 20 }, (e, out, err) =>
      resolve({ code: e ? (typeof (e as { code?: unknown }).code === 'number' ? ((e as { code: number }).code) : -1) : 0, out: String(out), err: String(err) }),
    )
  })
}

const dansDossierPerso = (p: string) => {
  const home = os.homedir()
  return !!home && (p === home || p.startsWith(home.endsWith(path.sep) ? home : home + path.sep))
}

async function candidats(): Promise<{ cmd: string; avant: string[] }[]> {
  const liste: { cmd: string; avant: string[] }[] = []
  if (process.env.LUMEN_CALCUL_PYTHON) liste.push({ cmd: process.env.LUMEN_CALCUL_PYTHON, avant: [] })
  if (isWin) return [...liste, { cmd: 'py', avant: ['-3'] }, { cmd: 'python', avant: [] }, { cmd: 'python3', avant: [] }]
  const fixes = isMac
    ? ['/opt/homebrew/bin/python3', '/usr/local/bin/python3', '/Library/Frameworks/Python.framework/Versions/Current/bin/python3']
    : ['/usr/bin/python3', '/usr/local/bin/python3', '/bin/python3']
  for (const c of fixes) if (existsSync(c)) liste.push({ cmd: c, avant: [] })
  // macOS : /usr/bin/python3 n'est qu'un relais vers les outils Xcode ; sans eux, il ouvrirait la fenêtre d'installation
  if (isMac && existsSync('/usr/bin/python3') && (await executer('/usr/bin/xcode-select', ['-p'], 5000)).code === 0)
    liste.push({ cmd: '/usr/bin/python3', avant: [] })
  return liste
}

async function trouverPython(): Promise<InfoPython | null> {
  for (const c of await candidats()) {
    const r = await executer(c.cmd, [...c.avant, '-I', '-S', '-c', SONDE], 10_000)
    if (r.code !== 0) continue
    try {
      const j = JSON.parse(r.out.trim().split('\n').pop() ?? '') as { exe: string; prefixe: string; version: string }
      const [maj, min] = j.version.split('.').map(Number)
      if (maj !== 3 || min < 8) continue
      // Jamais un Python du dossier personnel (il faudrait ouvrir ce dossier au bac à sable), sauf sous Windows
      if (!isWin && (dansDossierPerso(j.exe) || dansDossierPerso(j.prefixe))) continue
      return { exe: isWin ? c.cmd : j.exe, prefixe: j.prefixe, version: j.version, avant: isWin ? c.avant : [] }
    } catch {
      /* sortie inattendue : candidat suivant */
    }
  }
  return null
}

// ---------- macOS : profil sandbox-exec ----------

/** Chaîne SBPL (même échappement que JSON pour « " » et « \ »). */
const q = (s: string) => JSON.stringify(s)

/** Préfixe Homebrew de l'interpréteur (ses bibliothèques partagées sont dans Cellar, atteintes par opt). */
function prefixeHomebrew(p: string): string | null {
  for (const b of ['/opt/homebrew', '/usr/local']) if (p.startsWith(`${b}/Cellar/`) || p.startsWith(`${b}/opt/`)) return b
  return null
}

/**
 * Profil du bac à sable macOS pour un appel. Refus par défaut ; seulement ce dont Python a besoin pour calculer.
 * `dossier` : chemin réel (realpath) du dossier temporaire de l'appel.
 */
export function profilMac(py: Pick<InfoPython, 'exe' | 'prefixe'>, dossier: string): string {
  const brew = prefixeHomebrew(py.prefixe) ?? prefixeHomebrew(py.exe)
  const interpreteur = [`(subpath ${q(py.prefixe)})`, `(literal ${q(py.exe)})`, ...(brew ? [`(subpath ${q(`${brew}/Cellar`)})`, `(subpath ${q(`${brew}/opt`)})`] : [])]
  const app = `${py.prefixe}/Resources/Python.app/Contents/MacOS/Python` // les Python « framework » s'y relancent
  return [
    '(version 1)',
    '(deny default)',
    // Seul l'interpréteur se lance : ni shell, ni autre programme ; pas de fork (process-fork n'est pas permis)
    `(allow process-exec (literal ${q(py.exe)}) (literal ${q(app)}))`,
    '(allow sysctl-read)',
    // Racine et liens symboliques du système (/etc, /tmp, /var) : leur nom seulement ; le dossier de l'appel et celui de
    // l'interpréteur sont atteignables (métadonnées de leurs parents)
    '(allow file-read* (literal "/"))',
    `(allow file-read-metadata (literal "/etc") (literal "/tmp") (literal "/var") (literal "/private/etc/localtime") (path-ancestors ${q(dossier)}) (path-ancestors ${q(py.prefixe)}) (path-ancestors ${q(py.exe)}) (path-ancestors "/usr/share/zoneinfo"))`,
    // Système (bibliothèques, frameworks, fuseaux horaires) et interpréteur, en lecture
    `(allow file-read* (subpath "/System") (subpath "/usr/lib") (subpath "/usr/share/zoneinfo") (subpath "/private/var/db/timezone") (subpath "/Library/Apple/usr/lib") ${interpreteur.join(' ')})`,
    `(allow file-map-executable (subpath "/System/Library/Frameworks") (subpath "/System/Library/PrivateFrameworks") (subpath "/System/Library/SubFrameworks") (subpath "/usr/lib") (subpath "/Library/Apple/usr/lib") ${interpreteur.join(' ')})`,
    '(allow file-read* (literal "/dev/urandom") (literal "/dev/random"))',
    '(allow file-read* file-write-data (literal "/dev/null") (literal "/dev/zero"))',
    // Le seul endroit où écrire : le dossier temporaire de cet appel
    `(allow file-read* file-write* (subpath ${q(dossier)}))`,
  ].join('\n')
}

// ---------- Linux : bubblewrap ----------

function chercherDansPath(nom: string): string | null {
  for (const d of (process.env.PATH ?? '/usr/bin:/bin').split(path.delimiter)) {
    const p = path.join(d, nom)
    if (d && existsSync(p)) return p
  }
  return null
}

/** Arguments de bwrap : /usr en lecture seule, dossier de l'appel en /calcul, réseau et processus dans des espaces neufs. */
async function argsBwrap(py: InfoPython, dossier: string): Promise<string[]> {
  const a = ['--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL', '--ro-bind', '/usr', '/usr']
  for (const d of ['/bin', '/sbin', '/lib', '/lib64', '/lib32']) {
    const st = await fs.lstat(d).catch(() => null)
    if (!st) continue
    if (st.isSymbolicLink()) a.push('--symlink', await fs.readlink(d), d)
    else a.push('--ro-bind', d, d)
  }
  // Interpréteur installé hors de /usr (/opt/python…) : son dossier, en lecture seule
  if (!py.prefixe.startsWith('/usr/') && !dansDossierPerso(py.prefixe)) a.push('--ro-bind-try', py.prefixe, py.prefixe)
  a.push(
    '--ro-bind-try', '/etc/ld.so.cache', '/etc/ld.so.cache',
    '--ro-bind-try', '/etc/localtime', '/etc/localtime',
    '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
    '--bind', dossier, '/calcul', '--chdir', '/calcul',
    '--clearenv', '--setenv', 'HOME', '/calcul', '--setenv', 'TMPDIR', '/calcul', '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'LANG', 'C.UTF-8',
    '--',
  )
  return a
}

// ---------- Le programme qui enveloppe le code (lancé avec -c, AVANT le code du modèle) ----------
/**
 * Pose les limites (ressources), lit calcul.py, l'exécute, puis écrit la valeur de la dernière expression (comme une
 * console Python) dans .lumen-valeur.json. Les erreurs s'affichent avec les lignes du code du modèle, sans ce préambule.
 * Compatible avec Python 3.8 (celui des outils Xcode est en 3.9).
 */
const PRELUDE = String.raw`
import sys, json, ast, builtins, linecache, traceback
def _lumen():
    lim = json.loads(sys.argv[1])
    try:
        import resource
    except ImportError:
        resource = None
    if resource is not None:
        def poser(nom, v):
            r = getattr(resource, nom, None)
            if r is not None:
                try:
                    resource.setrlimit(r, (v, v))
                except (ValueError, OSError):
                    pass
        poser("RLIMIT_CPU", lim["cpu"])
        poser("RLIMIT_FSIZE", lim["fichier"])
        poser("RLIMIT_NOFILE", 64)
        poser("RLIMIT_CORE", 0)
        if sys.platform.startswith("linux"):
            poser("RLIMIT_AS", lim["memoire"])
        poser("RLIMIT_NPROC", 1)
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(100000)
    with open("calcul.py", encoding="utf-8") as f:
        source = f.read()
    nom = "<calcul>"
    linecache.cache[nom] = (len(source), None, source.splitlines(True), nom)
    espace = {"__name__": "__main__", "__builtins__": builtins}
    code = 0
    valeur = None
    try:
        arbre = ast.parse(source, nom, "exec")
        derniere = None
        if arbre.body and isinstance(arbre.body[-1], ast.Expr):
            derniere = ast.Expression(arbre.body.pop().value)
        exec(compile(arbre, nom, "exec"), espace)
        if derniere is not None:
            valeur = eval(compile(derniere, nom, "eval"), espace)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, (int, type(None))):
            print(e.code, file=sys.stderr)
    except BaseException as e:
        tb = e.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename != nom:
            tb = tb.tb_next
        traceback.print_exception(type(e), e, tb)
        code = 1
    try:
        sys.stdout.flush()
    except BaseException:
        pass
    if valeur is not None:
        try:
            texte = repr(valeur)
        except BaseException as e:
            texte = "(valeur impossible à afficher : %s)" % type(e).__name__
        if len(texte) > 4000:
            texte = texte[:4000] + "…"
        try:
            with open(".lumen-valeur.json", "w", encoding="utf-8") as f:
                json.dump({"valeur": texte, "type": type(valeur).__name__}, f, ensure_ascii=False)
        except BaseException:
            pass
    sys.exit(code)
_lumen()
`

// ---------- État (une fois par session) ----------

/** Environnement vidé : rien des variables du serveur (clés d'API, jetons…) ne passe au programme. */
function envMinimal(dossier: string): NodeJS.ProcessEnv {
  if (isWin) {
    const garder = ['SystemRoot', 'SYSTEMROOT', 'windir', 'WINDIR', 'COMSPEC', 'PATHEXT', 'PATH', 'NUMBER_OF_PROCESSORS', 'PROCESSOR_ARCHITECTURE', 'LOCALAPPDATA']
    const env: NodeJS.ProcessEnv = {}
    for (const k of garder) if (process.env[k] !== undefined) env[k] = process.env[k]
    return { ...env, TEMP: dossier, TMP: dossier, USERPROFILE: dossier, HOME: dossier, PYTHONUTF8: '1' }
  }
  return { PATH: '/usr/bin:/bin', HOME: dossier, TMPDIR: dossier, LANG: 'en_US.UTF-8' }
}

let etat: Promise<{ etat: EtatCalcul; py: InfoPython | null }> | null = null

async function racineTemporaire(): Promise<string> {
  return fs.realpath(os.tmpdir())
}

async function determinerEtat(): Promise<{ etat: EtatCalcul; py: InfoPython | null }> {
  const py = await trouverPython()
  if (!py) {
    const aide = isWin ? 'installez Python 3 depuis python.org (ou « winget install Python.Python.3.13 »)' : isMac ? 'installez Python 3 (brew install python, ou les outils Xcode)' : 'installez python3'
    return { py: null, etat: { disponible: false, isole: false, moyen: null, python: null, version: null, raison: `Aucun Python 3 trouvé : ${aide}.` } }
  }
  const base = { disponible: true, python: py.exe, version: py.version }
  // Essai réel dans le bac à sable : un calcul simple doit y donner le bon résultat
  const essai = async (moyen: MoyenIsolement) => {
    const r = await lancer(py, 'print(6 * 7)', { delaiS: 10, moyen })
    return r.code === 0 && r.stdout.trim() === '42' ? null : (r.stderr || r.stdout || `code ${r.code}`).trim().slice(0, 300)
  }
  if (isMac) {
    if (!existsSync('/usr/bin/sandbox-exec'))
      return { py, etat: { ...base, isole: false, moyen: null, raison: 'sandbox-exec est absent de ce Mac : chaque calcul demandera votre accord.' } }
    const echec = await essai('sandbox-exec')
    return echec
      ? { py, etat: { ...base, isole: false, moyen: null, raison: `Le bac à sable de macOS refuse de lancer Python (${echec}) : chaque calcul demandera votre accord.` } }
      : { py, etat: { ...base, isole: true, moyen: 'sandbox-exec', raison: 'Isolé par le bac à sable de macOS : ni réseau, ni dossier personnel, ni autre programme.' } }
  }
  if (isLinux) {
    if (!chercherDansPath('bwrap'))
      return { py, etat: { ...base, isole: false, moyen: null, raison: 'bubblewrap (bwrap) n’est pas installé : chaque calcul demandera votre accord (sudo apt install bubblewrap pour l’isoler).' } }
    const echec = await essai('bwrap')
    return echec
      ? { py, etat: { ...base, isole: false, moyen: null, raison: `bwrap ne peut pas créer de bac à sable ici (${echec}) : chaque calcul demandera votre accord.` } }
      : { py, etat: { ...base, isole: true, moyen: 'bwrap', raison: 'Isolé par bubblewrap : ni réseau, ni dossier personnel.' } }
  }
  return {
    py,
    etat: { ...base, isole: false, moyen: null, raison: 'Windows ne permet pas d’isoler Python sans droits d’administrateur : chaque calcul demande votre accord, et le code a alors accès à vos fichiers.' },
  }
}

/** État de l'outil, déterminé une fois (≈ 0,1 s) puis gardé. */
export function etatCalcul(): Promise<EtatCalcul> {
  etat ??= determinerEtat()
  return etat.then((e) => e.etat)
}

// ---------- Exécution ----------

type Brut = { code: number | null; signal: NodeJS.Signals | null; stdout: string; stderr: string; valeur: { valeur: string; type: string } | null; arret: 'temps' | 'memoire' | 'sortie' | null; secondes: number; memoireMax: number }

/** Mémoire résidente d'un processus, en octets (null s'il n'existe plus). */
async function memoireDe(pid: number): Promise<number | null> {
  if (isWin) {
    const r = await executer('tasklist', ['/FI', `PID eq ${pid}`, '/FO', 'CSV', '/NH'], 3000, process.env)
    const col = r.out.split('","')[4] // « 12 345 K »
    return col ? Number(col.replace(/\D/g, '')) * 1024 || null : null
  }
  const r = await executer('/bin/ps', ['-o', 'rss=', '-p', String(pid)], 2000, process.env)
  const kio = Number(r.out.trim())
  return r.code === 0 && kio > 0 ? kio * 1024 : null
}

/** Lance `code` dans un dossier temporaire neuf (supprimé ensuite), isolé par `moyen` (ou sans isolement si null). */
async function lancer(py: InfoPython, code: string, o: { delaiS: number; moyen: MoyenIsolement | null; memoire?: number }): Promise<Brut> {
  const dossier = await fs.mkdtemp(path.join(await racineTemporaire(), 'lumen-calcul-'))
  const memoire = o.memoire ?? MEMOIRE_MAX
  try {
    await fs.writeFile(path.join(dossier, 'calcul.py'), code, 'utf8')
    const limites = JSON.stringify({ cpu: Math.ceil(o.delaiS) + 2, fichier: FICHIER_MAX, memoire: memoire + 64 * 2 ** 20 })
    const pyArgs = [...py.avant, '-I', '-S', '-B', '-u', '-X', 'utf8', '-c', PRELUDE, limites]
    let cmd: string
    let args: string[]
    if (o.moyen === 'sandbox-exec') {
      cmd = '/usr/bin/sandbox-exec'
      args = ['-p', profilMac(py, dossier), py.exe, ...pyArgs]
    } else if (o.moyen === 'bwrap') {
      cmd = chercherDansPath('bwrap') ?? 'bwrap'
      args = [...(await argsBwrap(py, dossier)), py.exe, ...pyArgs]
    } else {
      cmd = py.exe
      args = pyArgs
    }
    const debut = performance.now()
    const child = spawn(cmd, args, { cwd: dossier, env: envMinimal(dossier), stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true })
    const sorties = { out: [] as Buffer[], err: [] as Buffer[], octets: 0 }
    let arret: Brut['arret'] = null
    let memoireMax = 0
    const tuer = (raison: NonNullable<Brut['arret']>) => {
      if (arret) return
      arret = raison
      if (isWin && child.pid) execFile('taskkill', ['/T', '/F', '/PID', String(child.pid)], () => {})
      else child.kill('SIGKILL')
    }
    const garder = (liste: Buffer[]) => (d: Buffer) => {
      sorties.octets += d.length
      if (sorties.octets > SORTIE_ARRET) return tuer('sortie')
      liste.push(d)
    }
    child.stdout.on('data', garder(sorties.out))
    child.stderr.on('data', garder(sorties.err))
    const minuteur = setTimeout(() => tuer('temps'), o.delaiS * 1000)
    // Mémoire : macOS et Windows n'ont pas de limite que le processus subirait ; on la surveille de l'extérieur
    let surveillance: NodeJS.Timeout | null = null
    if (!isLinux && child.pid) {
      const pid = child.pid
      let enCours = false
      surveillance = setInterval(() => {
        if (enCours || arret) return
        enCours = true
        void memoireDe(pid).then((m) => {
          enCours = false
          if (m) memoireMax = Math.max(memoireMax, m)
          if (m && m > memoire) tuer('memoire')
        })
      }, SURVEILLANCE_MS)
    }
    const fin = await new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve) => {
      child.on('error', (e) => {
        sorties.err.push(Buffer.from(String(e)))
        resolve({ code: -1, signal: null })
      })
      child.on('close', (code, signal) => resolve({ code, signal }))
    })
    clearTimeout(minuteur)
    if (surveillance) clearInterval(surveillance)
    const secondes = (performance.now() - debut) / 1000
    // RLIMIT_CPU dépassé (SIGXCPU) : c'est aussi le délai
    if (!arret && fin.signal === 'SIGXCPU') arret = 'temps'
    const lu = await fs.readFile(path.join(dossier, '.lumen-valeur.json'), 'utf8').catch(() => '')
    let valeur: Brut['valeur'] = null
    try {
      valeur = lu ? (JSON.parse(lu) as Brut['valeur']) : null
    } catch {
      valeur = null
    }
    // Windows : Python écrit ses fins de ligne en \r\n dans un tube (mode texte) ; le modèle et l'interface lisent du \n
    const texte = (m: Buffer[]) => (isWin ? Buffer.concat(m).toString('utf8').replace(/\r\n/g, '\n') : Buffer.concat(m).toString('utf8'))
    const stderr = texte(sorties.err)
    return {
      ...fin,
      stdout: texte(sorties.out),
      // Python sous Linux : RLIMIT_AS dépassé → MemoryError (le programme ne meurt pas forcément, mais c'est la limite)
      stderr,
      valeur,
      arret: arret ?? (/\bMemoryError\b/.test(stderr) ? 'memoire' : null),
      secondes,
      memoireMax,
    }
  } finally {
    await fs.rm(dossier, { recursive: true, force: true }).catch(() => {})
  }
}

/** Raccourcit une longue sortie en gardant le début et la fin. */
function couper(s: string, max: number): string {
  if (s.length <= max) return s
  const debut = Math.floor(max * 0.7)
  return `${s.slice(0, debut)}\n… (${s.length - max} caractères omis) …\n${s.slice(-(max - debut))}`
}

const secondesFr = (s: number) => `${s < 10 ? s.toFixed(2) : s.toFixed(1)}`.replace('.', ',') + ' s'

/**
 * Outil run_python. Arguments : `code` (le programme), `timeout` (secondes, facultatif). Sortie pour le modèle : ce
 * que le programme a imprimé, la valeur de la dernière expression, les erreurs, et pourquoi il a été arrêté.
 */
export async function calculer(a: Record<string, unknown>): Promise<{ ok: boolean; output: string }> {
  const code = typeof a.code === 'string' ? a.code : ''
  if (!code.trim()) return { ok: false, output: 'Paramètre « code » manquant : le programme Python à exécuter.' }
  if (code.length > CODE_MAX) return { ok: false, output: `Programme trop long (${code.length} caractères, ${CODE_MAX} au plus).` }
  etat ??= determinerEtat()
  const { etat: e, py } = await etat
  if (!py) return { ok: false, output: e.raison }
  const delaiS = Math.min(DELAI_MAX_S, Math.max(1, Number(a.timeout) || DELAI_DEFAUT_S))
  const r = await lancer(py, code, { delaiS, moyen: e.moyen })

  const parts: string[] = []
  const stdout = r.stdout.replace(/\s+$/, '')
  const stderr = r.stderr.replace(/\s+$/, '')
  if (stdout) parts.push(`Sortie :\n${couper(stdout, SORTIE_MONTREE - Math.min(stderr.length, 4000))}`)
  if (r.valeur) parts.push(`Valeur de la dernière expression (${r.valeur.type}) : ${r.valeur.valeur}`)
  if (stderr) parts.push(`Erreurs :\n${couper(stderr, 4000)}`)
  if (r.arret === 'temps') parts.push(`[Arrêté : plus de ${delaiS} s. Allège le calcul (algorithme plus rapide, moins de cas) ou demande un délai plus long avec « timeout » (${DELAI_MAX_S} s au plus).]`)
  else if (r.arret === 'memoire') parts.push(`[Arrêté : plus de ${Math.round(MEMOIRE_MAX / 2 ** 20)} Mo de mémoire. Calcule par morceaux, sans tout garder en mémoire.]`)
  else if (r.arret === 'sortie') parts.push(`[Arrêté : plus de ${Math.round(SORTIE_ARRET / 2 ** 20)} Mo de sortie. N'imprime que le résultat utile.]`)
  if (!stdout && !r.valeur && !stderr && !r.arret) parts.push("(Aucune sortie : utilise print(), ou termine le programme par l'expression dont tu veux la valeur.)")
  const ok = r.code === 0 && !r.arret
  if (!ok && !r.arret && r.code !== null && r.code !== 1) parts.push(`[Code de sortie : ${r.code}]`)
  parts.push(`[Python ${py.version}, ${e.moyen ? `isolé (${e.moyen})` : 'SANS isolement'}, ${secondesFr(r.secondes)}]`)
  return { ok, output: parts.join('\n\n') }
}

/**
 * Programme de Lumen lui-même (pas du modèle), lancé dans le même bac à sable et avec les mêmes limites que « Calculer » :
 * l'analyse statique du code (agent/verif-code.ts) y lit le code produit par le modèle comme une simple donnée, sans
 * jamais l'exécuter. Sans Python : ok false et la raison dans stderr.
 */
export async function executerAnalyse(programme: string, delaiS = 15): Promise<{ ok: boolean; stdout: string; stderr: string; python: string | null }> {
  etat ??= determinerEtat()
  const { etat: e, py } = await etat
  if (!py) return { ok: false, stdout: '', stderr: e.raison, python: null }
  const r = await lancer(py, programme, { delaiS, moyen: e.moyen })
  return { ok: r.code === 0 && !r.arret, stdout: r.stdout, stderr: r.stderr, python: py.version }
}

/** Pour les tests (scripts/test-calcul.mjs) : exécution brute avec une mémoire maximale donnée, et l'état complet. */
export async function _pourTests(code: string, o: { delaiS?: number; memoire?: number } = {}) {
  etat ??= determinerEtat()
  const { etat: e, py } = await etat
  if (!py) throw new Error(e.raison)
  return { etat: e, ...(await lancer(py, code, { delaiS: o.delaiS ?? DELAI_DEFAUT_S, moyen: e.moyen, memoire: o.memoire })) }
}
