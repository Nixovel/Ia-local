// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc de l'ordinateur serveur : l'accès distant (agent/distant.ts) garde l'ordinateur éveillé tant qu'il écoute
 * (agent/veille.ts), et « Démarrer Lumen avec Windows » écrit puis retire son raccourci (agent/demarrage.ts). Le vrai
 * greffon, dans ce processus, devant un faux serveur de Lumen. Rien de l'utilisateur n'est touché : dossier d'état
 * temporaire (LUMEN_ETAT_DIR), dossier Démarrage SIMULÉ (LUMEN_DOSSIER_DEMARRAGE : le vrai reste tel quel, le registre
 * n'est ni lu ni modifié), dossier de Lumen simulé (LUMEN_HOME, d'abord sans Lumen.exe, puis avec un faux) ; l'accès
 * n'écoute que sur 127.0.0.1.
 * Sous Windows, l'état d'exécution du système est relu sans droits (CallNtPowerInformation, comme le ferait
 * « powercfg /requests », qui demande l'administrateur) : « système requis » pendant l'accès, rendu après.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-serveur.ts [--port 5197] [--dossier DOSSIER]
 */
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'

const arg = (k: string, d?: string) => {
  const i = process.argv.indexOf(k)
  return i >= 0 ? process.argv[i + 1] : d
}
const PORT = Number(arg('--port', '5197'))
const WINDOWS = process.platform === 'win32'
const parent = arg('--dossier')
if (parent) fs.mkdirSync(parent, { recursive: true })
const DOSSIER = fs.mkdtempSync(path.join(parent ?? os.tmpdir(), 'lumen-banc-serveur-'))
const ETAT = path.join(DOSSIER, 'etat')
const DEMARRAGE = path.join(DOSSIER, 'demarrage')
const HOME_LUMEN = path.join(DOSSIER, 'lumen')
fs.mkdirSync(path.join(ETAT, 'distant'), { recursive: true })
fs.mkdirSync(HOME_LUMEN, { recursive: true })
process.env.LUMEN_ETAT_DIR = ETAT
process.env.LUMEN_DOSSIER_DEMARRAGE = DEMARRAGE
process.env.LUMEN_HOME = HOME_LUMEN
process.env.LUMEN_DISTANT_HOTE = '127.0.0.1'
delete process.env.LUMEN_BUREAU
// Accès arrêté au départ ; option « eveil » absente : active par défaut
fs.writeFileSync(path.join(ETAT, 'distant', 'etat.json'), JSON.stringify({ actif: false, port: PORT, appareils: [], internet: false, publique: '', regle: false, web: false, tor: false }))
const { accesDistant } = await import('../agent/distant.ts')
const { powershell } = await import('../agent/veille.ts')
const { trouverBureau } = await import('../agent/demarrage.ts')

type Obj = Record<string, unknown>
type Gestion = (req: http.IncomingMessage, res: http.ServerResponse) => void

let reussis = 0
const echecs: string[] = []
function verifier(nom: string, ok: unknown, detail?: unknown) {
  if (ok) {
    reussis++
    console.log(`  ok   ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC ${nom}${detail === undefined ? '' : ` : ${typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 400)}`}`)
  }
}
const pause = (ms: number) => new Promise((r) => setTimeout(r, ms))

/** PowerShell (script encodé, valeurs par l'environnement) : sa sortie. */
function ps(script: string, env: Record<string, string> = {}): Promise<string> {
  const c = powershell(script)
  return new Promise((r) => execFile(c.bin, c.args, { env: { ...process.env, ...env }, windowsHide: true, timeout: 30_000 }, (_e, sortie) => r(String(sortie ?? '').trim())))
}

// État d'exécution du système (bits de SetThreadExecutionState de tous les programmes) : 1 = système requis
const SCRIPT_ETAT = `Add-Type -Namespace BancLumen -Name Puissance -MemberDefinition '[DllImport("powrprof.dll")] public static extern uint CallNtPowerInformation(int niveau, System.IntPtr entree, uint tailleEntree, out uint sortie, uint tailleSortie);'
$v = [uint32]0
if ([BancLumen.Puissance]::CallNtPowerInformation(16, [IntPtr]::Zero, 0, [ref]$v, 4) -ne 0) { exit 1 }
[Console]::Out.WriteLine($v)`
async function systemeRequis(): Promise<boolean | null> {
  if (!WINDOWS) return null
  const v = Number(await ps(SCRIPT_ETAT))
  return Number.isFinite(v) ? (v & 1) === 1 : null
}
// Processus enfants de ce banc qui tiennent la demande (powershell.exe lancé par agent/veille.ts), sauf celui qui compte
const enfantsVeille = async () =>
  Number(
    await ps(`@(Get-CimInstance Win32_Process -Filter "ParentProcessId=$env:BANC_PID AND Name='powershell.exe'" | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match 'EncodedCommand' }).Count`, {
      BANC_PID: String(process.pid),
    }),
  )
const vraiDemarrage = async () => (WINDOWS ? ps(`$f = Join-Path ([Environment]::GetFolderPath('Startup')) 'Lumen.lnk'; [Console]::Out.WriteLine([bool](Test-Path -LiteralPath $f))`) : 'False')

function routeur(routes: [string, Gestion][]) {
  return (req: http.IncomingMessage, res: http.ServerResponse) => {
    for (const [p, f] of routes) {
      const u = req.url ?? '/'
      if (u === p || u.startsWith(`${p}/`) || u.startsWith(`${p}?`)) {
        req.url = u.slice(p.length) || '/'
        f(req, res)
        return true
      }
    }
    return false
  }
}

/** Un faux serveur de Lumen (127.0.0.1, port libre) avec le greffon monté, comme le fait Vite. */
async function monterLumen(): Promise<{ serveur: http.Server; port: number }> {
  const routes: [string, Gestion][] = []
  const servir = routeur(routes)
  const serveur = http.createServer((req, res) => void (servir(req, res) || (res.writeHead(404), res.end())))
  await new Promise<void>((r) => serveur.listen(0, '127.0.0.1', r))
  const port = (serveur.address() as { port: number }).port
  ;(accesDistant() as unknown as { configureServer: (s: unknown) => void }).configureServer({
    middlewares: { use: (p: string, f: Gestion) => routes.push([p, f]) },
    httpServer: serveur,
    config: { server: { port }, preview: {} },
  })
  return { serveur, port }
}

type Rep = { statut: number; json: Obj }
function appel(port: number, chemin: string, corps?: unknown, entetes: Record<string, string> = { 'x-lumen-distant': '1' }): Promise<Rep> {
  return new Promise((ok, ko) => {
    const d = corps === undefined ? undefined : Buffer.from(JSON.stringify(corps))
    const r = http.request(
      {
        host: '127.0.0.1',
        port,
        method: corps === undefined ? 'GET' : 'POST',
        path: `/distant${chemin}`,
        headers: { Host: `127.0.0.1:${port}`, ...(d ? { 'Content-Type': 'application/json', 'Content-Length': String(d.length) } : {}), ...entetes },
      },
      (res) => {
        let t = ''
        res.setEncoding('utf8')
        res.on('data', (c: string) => (t += c))
        res.on('end', () => {
          let json: Obj = {}
          try {
            json = JSON.parse(t) as Obj
          } catch {
            /* vide */
          }
          ok({ statut: res.statusCode ?? 0, json })
        })
      },
    )
    r.on('error', ko)
    r.end(d)
  })
}

let lumen = await monterLumen()
const reglages = (chemin: string, corps?: unknown) => appel(lumen.port, chemin, corps)
const eveil = (r: Rep) => (r.json.eveil ?? {}) as Obj
const demarrage = (r: Rep) => (r.json.demarrage ?? {}) as Obj
/** Relit l'état jusqu'à ce que la veille quitte « demarrage » (20 s au plus). */
async function attendreVeille(): Promise<Rep> {
  let r = await reglages('/etat')
  for (let k = 0; k < 100 && eveil(r).etat === 'demarrage'; k++) {
    await pause(200)
    r = await reglages('/etat')
  }
  return r
}

const base = await systemeRequis()
const systemeLibre = base === false
const vraiAvant = await vraiDemarrage()
console.log(`Banc de l'ordinateur serveur (${DOSSIER})`)
if (WINDOWS && !systemeLibre) console.log('  (un autre programme tient déjà « système requis » : vérifications de l’état du système sautées)')

// ---------- 1. veille
console.log('\n1. Pas de mise en veille tant que l’accès écoute')
let r = await reglages('/etat')
verifier('option active par défaut, rien de tenu tant que l’accès est arrêté', eveil(r).demande === true && eveil(r).etat === 'libre' && eveil(r).voulu === false, eveil(r))
r = await reglages('/activer', { actif: true })
verifier('accès ouvert (127.0.0.1)', r.json.actif === true, r.json.erreur)
r = await attendreVeille()
const attendu = WINDOWS || process.platform === 'darwin' ? 'tenu' : 'indisponible'
verifier(`demande ${attendu === 'tenu' ? 'tenue' : 'indisponible ici'} pendant l’accès`, eveil(r).etat === attendu, eveil(r))
if (systemeLibre) verifier('Windows : « système requis » actif', (await systemeRequis()) === true)
if (WINDOWS) verifier('un seul processus tient la demande', (await enfantsVeille()) === 1)

r = await reglages('/eveil', { actif: false })
verifier('option coupée : demande rendue tout de suite', eveil(r).demande === false && eveil(r).etat === 'libre', eveil(r))
await pause(1500)
if (systemeLibre) verifier('Windows : « système requis » rendu', (await systemeRequis()) === false)
if (WINDOWS) verifier('plus aucun processus de veille', (await enfantsVeille()) === 0)
verifier('option enregistrée (etat.json : "eveil": false)', JSON.parse(fs.readFileSync(path.join(ETAT, 'distant', 'etat.json'), 'utf8')).eveil === false)
r = await reglages('/eveil', { actif: true })
r = await attendreVeille()
verifier('option remise : demande tenue de nouveau', eveil(r).etat === attendu, eveil(r))

// Rechargement de Vite (agent/*.ts modifié) : une nouvelle instance remplace l'ancienne, l'accès reste ouvert
const ancien = lumen
lumen = await monterLumen()
await pause(500)
r = await attendreVeille()
for (let k = 0; k < 50 && r.json.actif !== true; k++) {
  await pause(200)
  r = await attendreVeille()
}
await new Promise<void>((ok) => ancien.serveur.close(() => ok())) // l'ancien serveur se ferme après coup
await pause(800)
r = await attendreVeille()
verifier('après un rechargement : accès ouvert et demande toujours tenue', r.json.actif === true && eveil(r).etat === attendu, { actif: r.json.actif, eveil: eveil(r) })
if (WINDOWS) verifier('toujours un seul processus de veille', (await enfantsVeille()) === 1)

r = await reglages('/activer', { actif: false })
verifier('accès arrêté : demande rendue', r.json.actif === false && eveil(r).etat === 'libre' && eveil(r).voulu === false, eveil(r))
await pause(1500)
if (systemeLibre) verifier('Windows : « système requis » rendu après l’arrêt de l’accès', (await systemeRequis()) === false)
if (WINDOWS) verifier('plus aucun processus de veille après l’arrêt', (await enfantsVeille()) === 0)
verifier('demande invalide refusée (400)', (await reglages('/eveil', { actif: 'oui' })).statut === 400)
verifier('page d’un autre site refusée (403, sans l’en-tête de Lumen)', (await appel(lumen.port, '/eveil', { actif: false }, {})).statut === 403)

// ---------- 2. démarrage avec Windows
console.log('\n2. Démarrer Lumen avec Windows (dossier Démarrage simulé)')
r = await reglages('/etat')
const d0 = demarrage(r)
if (!WINDOWS) {
  verifier('hors de Windows : option non proposée', d0.pris === false, d0)
  r = await reglages('/demarrage', { actif: true })
  verifier('hors de Windows : activation refusée (400)', r.statut === 400, r.json)
} else {
  verifier('coupée par défaut, registre ni lu ni modifié en essai', d0.pris === true && d0.actif === false && d0.raccourci === false && d0.registre === false && d0.lanceParBureau === false, d0)
  if (!trouverBureau()) {
    r = await reglages('/demarrage', { actif: true })
    verifier('sans Lumen.exe : refusée (409), message clair', r.statut === 409 && /Lumen\.exe/.test(String(r.json.error)), r.json)
    verifier('sans Lumen.exe : aucun raccourci écrit', !fs.existsSync(path.join(DEMARRAGE, 'Lumen.lnk')))
  } else console.log(`  (un Lumen.exe existe déjà près de cette copie de Lumen : ${trouverBureau()} ; essai « sans Lumen.exe » sauté)`)
  const exe = path.join(HOME_LUMEN, 'Lumen.exe')
  fs.writeFileSync(exe, 'MZ') // faux programme : le raccourci n'est jamais lancé ici
  r = await reglages('/demarrage', { actif: true })
  const lnk = path.join(DEMARRAGE, 'Lumen.lnk')
  verifier('activée : raccourci écrit dans le dossier Démarrage', r.statut === 200 && demarrage(r).actif === true && demarrage(r).raccourci === true && fs.existsSync(lnk), r.json.error ?? demarrage(r))
  const lu = await ps(
    `$l = (New-Object -ComObject WScript.Shell).CreateShortcut($env:BANC_LNK); [Console]::Out.WriteLine($l.TargetPath + '|' + $l.Arguments + '|' + $l.WorkingDirectory + '|' + $l.WindowStyle)`,
    { BANC_LNK: lnk },
  )
  const [cible, args, travail, style] = lu.split('|')
  verifier('le raccourci lance Lumen.exe --arriere-plan, depuis son dossier, sans fenêtre', cible?.toLowerCase() === exe.toLowerCase() && args === '--arriere-plan' && travail?.toLowerCase() === HOME_LUMEN.toLowerCase() && style === '7', lu)
  r = await reglages('/demarrage', { actif: true })
  verifier('réactivée : sans erreur, toujours un seul raccourci', r.statut === 200 && fs.readdirSync(DEMARRAGE).filter((f) => /\.lnk$/i.test(f)).length === 1, r.json)
  r = await reglages('/demarrage', { actif: false })
  verifier('coupée : raccourci retiré', r.statut === 200 && demarrage(r).actif === false && !fs.existsSync(lnk), demarrage(r))
  r = await reglages('/demarrage', { actif: false })
  verifier('coupée deux fois : sans erreur', r.statut === 200, r.json)
  verifier('demande invalide refusée (400)', (await reglages('/demarrage', {})).statut === 400)
  verifier('le vrai dossier Démarrage n’a pas changé', (await vraiDemarrage()) === vraiAvant, vraiAvant)
}

console.log(`\n${reussis} vérifications réussies, ${echecs.length} en échec${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
lumen.serveur.close()
fs.rmSync(DOSSIER, { recursive: true, force: true })
process.exit(echecs.length ? 1 : 0)
