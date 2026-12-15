// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Pont local de l'agent Lumen : exécute les outils demandés par le modèle (commandes, fichiers, apps…)
 * pour le compte de l'interface. Il tourne dans le serveur Vite (dev et preview), uniquement sur 127.0.0.1.
 *
 * Sécurité :
 *  - seules les requêtes du même site (Host/Origin locaux, Sec-Fetch-Site same-origin) sont acceptées ;
 *  - chaque appel d'outil exige un jeton aléatoire régénéré à chaque démarrage (en-tête x-lumen-token) ;
 *  - aucune réponse CORS : une page web tierce ne peut ni lire le jeton ni appeler les outils.
 *  La validation « Autoriser / Refuser » de chaque action sensible se fait dans l'interface.
 */
import type { Connect, Plugin } from 'vite'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { randomBytes } from 'node:crypto'
import { spawn } from 'node:child_process'
import { StringDecoder } from 'node:string_decoder'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { adbInstalle, isLab, LAB_TOOL_NAMES, labAction, labInput, labScreen, labStatus, labTool, parseScreenInput } from './lab'
import { buildExe } from './exe'
import { PHONE_TOOL_NAMES, phoneTool } from './telephone'
import { vpnRoute, vpnTool } from './vpn'
import { lirePage, routeWeb } from './web'
import { routeVoirPage } from './navigateur'
import { routeNavigateur } from './navigation'
import { BIBLIOTHEQUE, enClair, lumenInstalle, MOTEUR_PY, placeLibre } from './bibliotheque'
import { routeDonnees } from './donnees'
import { calculer, etatCalcul } from './calcul'
import { verifierCode } from './verif-code'
import { DOSSIER_SORTIES, editerFichier, enregistrerSortie, lireFichier, listerDossier } from './fichiers'
import { collecteur, sortiePourOutil } from './sortie'
import { demarrerVeille } from './machines'
import { occupationMemoire } from './occupation'
import { inspecter, routeJoint } from './joints'
import { grepCode, globFichiers } from './recherche'

const TOKEN = randomBytes(24).toString('hex')
const isMac = process.platform === 'darwin'
const isWin = process.platform === 'win32'

/**
 * Windows : sortie en UTF-8, ce que lit run(). Sans ce prélude, cmd.exe (dir, echo…) écrit dans la page OEM de la
 * console (850 en français : « R�pertoire ») et PowerShell envoie de l'ASCII aux programmes qu'il alimente par un tube.
 * ping, ipconfig… restent dans la page OEM : ils ne suivent pas la console.
 */
const UTF8_PS = 'try{[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)}catch{};$OutputEncoding=[Text.UTF8Encoding]::new($false)\n'

/** Shell de l'utilisateur pour run_command : PowerShell sous Windows, le shell de connexion ailleurs. */
function shellFor(command: string): [string, string[]] {
  if (isWin) return ['powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', UTF8_PS + command]]
  const sh = process.env.SHELL || (isMac ? '/bin/zsh' : '/bin/bash')
  return [sh, ['-lc', command]]
}

/** Chaîne sûre entre apostrophes pour PowerShell. */
const psQuote = (s: string) => `'${s.replace(/'/g, "''")}'`

/**
 * `output` : ce que lit le modèle (sorties raccourcies, agent/sortie.ts) ; `complet` : ce qu'affiche l'interface quand
 * c'est plus long (la sortie entière, comme avant) ; `contenu` : le fichier entier après edit_file (vérification du code,
 * panneau de fichiers).
 */
type ToolResult = { ok: boolean; output: string; image?: string; cwd?: string; complet?: string; contenu?: string }

const expand = (p: string, cwd: string) => {
  let x = p.trim()
  // Windows : « ~\Documents » aussi (sinon un dossier nommé « ~ » serait créé dans le dossier de travail)
  if (x === '~' || x.startsWith('~/') || (isWin && x.startsWith('~\\'))) x = path.join(os.homedir(), x.slice(1))
  return path.resolve(cwd, x)
}

/** Sortie d'une commande pour l'outil : raccourcie pour le modèle, la sortie complète enregistrée (agent/sortie.ts). */
const sortieCommande = (brut: string, pied: string, vide?: string) =>
  sortiePourOutil(brut, { pied, vide, enregistrer: (t) => enregistrerSortie(t), outil: 'read_file', shell: isWin ? 'powershell' : 'posix' })

function run(cmd: string, args: string[], opts: { cwd?: string; timeout?: number } = {}) {
  return new Promise<{ code: number | null; out: string; timedOut: boolean }>((resolve) => {
    const child = spawn(cmd, args, {
      cwd: opts.cwd,
      env: (() => {
        // Windows : Python écrit dans un tube en cp1252 sans PYTHONIOENCODING (« � » pour « é ») ; un réglage existant prime
        const env: NodeJS.ProcessEnv = { ...(isWin ? { PYTHONIOENCODING: 'utf-8' } : {}), ...process.env, TERM: 'dumb', PAGER: 'cat', GIT_PAGER: 'cat', NO_COLOR: '1' }
        delete env.FORCE_COLOR // sinon Node avertit que NO_COLOR est ignoré
        return env
      })(),
      stdio: ['pipe', 'pipe', 'pipe'],
    })
    // Début et fin de la sortie (le milieu d'une sortie énorme est perdu) ; caractères UTF-8 coupés entre deux paquets recollés
    const out = collecteur()
    let timedOut = false
    const dec = { stdout: new StringDecoder('utf8'), stderr: new StringDecoder('utf8') }
    child.stdout.on('data', (d: Buffer) => out.ajouter(dec.stdout.write(d)))
    child.stderr.on('data', (d: Buffer) => out.ajouter(dec.stderr.write(d)))
    const timer = setTimeout(() => {
      timedOut = true
      child.kill('SIGKILL')
    }, opts.timeout ?? 60_000)
    child.on('error', (e) => {
      clearTimeout(timer)
      resolve({ code: -1, out: String(e), timedOut })
    })
    child.on('close', (code) => {
      clearTimeout(timer)
      out.ajouter(dec.stdout.end() + dec.stderr.end())
      resolve({ code, out: out.texte(), timedOut })
    })
    child.stdin.end() // les commandes interactives reçoivent EOF au lieu de bloquer
  })
}

/** Capture de l'écran principal, réduite à 1600 px de large, selon le système. */
async function captureScreen(file: string): Promise<{ ok: true } | { ok: false; error: string }> {
  if (isMac) {
    const r = await run('screencapture', ['-x', '-t', 'png', file], { timeout: 20_000 })
    if (r.code !== 0) return { ok: false, error: r.out.trim() || "Capture impossible (autorisation « Enregistrement de l'écran » ?)." }
    await run('sips', ['-Z', '1600', file], { timeout: 20_000 })
    return { ok: true }
  }
  if (isWin) {
    const script = [
      'Add-Type -AssemblyName System.Windows.Forms,System.Drawing',
      '$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds',
      '$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height',
      '$g = [System.Drawing.Graphics]::FromImage($bmp); $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)',
      '$k = [Math]::Min(1, 1600 / $b.Width); $w = [int]($b.Width * $k); $h = [int]($b.Height * $k)',
      '$out = New-Object System.Drawing.Bitmap $w, $h; $g2 = [System.Drawing.Graphics]::FromImage($out)',
      '$g2.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic; $g2.DrawImage($bmp, 0, 0, $w, $h)',
      `$out.Save(${psQuote(file)}, [System.Drawing.Imaging.ImageFormat]::Png)`,
    ].join('; ')
    const r = await run('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], { timeout: 30_000 })
    return r.code === 0 ? { ok: true } : { ok: false, error: r.out.trim() || 'Capture impossible.' }
  }
  // Linux : le premier outil de capture disponible (Wayland ou X11)
  const tools: [string, string[]][] = [
    ['grim', [file]],
    ['gnome-screenshot', ['-f', file]],
    ['spectacle', ['-b', '-n', '-o', file]],
    ['scrot', ['-o', file]],
    ['import', ['-window', 'root', file]],
  ]
  for (const [cmd, args] of tools) {
    const r = await run(cmd, args, { timeout: 20_000 })
    if (r.code === 0 && (await fs.stat(file).then((s) => s.size > 0, () => false))) {
      await run('convert', [file, '-resize', '1600x1600>', file], { timeout: 20_000 }) // si ImageMagick est là
      return { ok: true }
    }
  }
  return { ok: false, error: "Aucun outil de capture trouvé : installez par exemple « gnome-screenshot », « grim » ou « scrot »." }
}

/**
 * Outils de l'agent qu'un appareil jumelé (le téléphone) fait exécuter sur cet ordinateur, avec sa permission « pc »
 * (agent/distant.ts → agent/distant-pc.ts) : les mêmes que le mode Agent du bureau, même code (runTool), pour créer un
 * site, une appli, lancer des commandes, le VPN… Le téléphone fait accepter chaque action qui change quelque chose.
 * Ni capture d'écran (image trop lourde pour le téléphone), ni AppleScript, ni labos.
 */
export const OUTILS_APPAREIL = new Set(['set_working_dir', 'run_command', 'read_file', 'edit_file', 'write_file', 'list_dir', 'open', 'vpn'])

/** Un outil de OUTILS_APPAREIL exécuté ici, depuis le dossier de travail `cwd` (dossier personnel s'il est vide). */
export async function outilAppareil(name: string, a: Record<string, unknown>, cwd: string): Promise<ToolResult> {
  if (!OUTILS_APPAREIL.has(name)) return { ok: false, output: `Outil « ${name} » non permis depuis un appareil jumelé.` }
  const dossier = cwd && (await fs.stat(cwd).then((s) => s.isDirectory(), () => false)) ? cwd : os.homedir()
  try {
    return await runTool(name, a, dossier)
  } catch (e) {
    return { ok: false, output: (e as Error).message || String(e) }
  }
}

async function runTool(name: string, a: Record<string, unknown>, cwd: string): Promise<ToolResult> {
  const str = (k: string) => (typeof a[k] === 'string' ? (a[k] as string) : '')
  switch (name) {
    case 'set_working_dir': {
      const p = expand(str('path') || '~', cwd)
      const st = await fs.stat(p).catch(() => null)
      if (!st) return { ok: false, output: `Dossier introuvable : ${p} (créez-le avec run_command « mkdir -p »).` }
      if (!st.isDirectory()) return { ok: false, output: `${p} n'est pas un dossier.` }
      return { ok: true, output: `Dossier de travail : ${p}`, cwd: p }
    }
    case 'run_command': {
      const command = str('command')
      if (!command) return { ok: false, output: 'Paramètre « command » manquant.' }
      const dir = str('cwd') ? expand(str('cwd'), cwd) : cwd
      const timeout = Math.min(300, Math.max(1, Number(a.timeout) || 60)) * 1000
      const [sh, args] = shellFor(command)
      const r = await run(sh, args, { cwd: dir, timeout })
      const note = r.timedOut ? `\n[arrêtée : plus de ${timeout / 1000} s]` : ''
      return { ok: r.code === 0, ...(await sortieCommande(r.out, `${note}\n[code de sortie : ${r.code}]`)) }
    }
    // Plage de lignes (start_line, end_line) ; ≈ 400 lignes ou 30 Ko au plus par défaut (agent/edition.ts)
    case 'read_file':
      return lireFichier(expand(str('path'), cwd), a)
    // Remplacer un passage exact au lieu de tout réécrire (agent/edition.ts)
    case 'edit_file':
      if (!str('path')) return { ok: false, output: 'Paramètre « path » manquant.' }
      return editerFichier(expand(str('path'), cwd), a)
    case 'write_file': {
      const p = expand(str('path'), cwd)
      const content = typeof a.content === 'string' ? a.content : ''
      await fs.mkdir(path.dirname(p), { recursive: true })
      const existed = await fs.stat(p).then(() => true, () => false)
      await fs.writeFile(p, content, 'utf8')
      return { ok: true, output: `${existed ? 'Remplacé' : 'Créé'} : ${p} (${Buffer.byteLength(content)} octets)` }
    }
    // Dossiers lourds (node_modules, .git…) comptés, pas listés ; 100 entrées au plus pour le modèle (agent/fichiers.ts)
    case 'list_dir':
      return listerDossier(expand(str('path') || '.', cwd), a)
    // Recherche de code (agent/recherche.ts, pur Node) : chemins par motif, et lignes par expression régulière
    case 'glob':
      return globFichiers(a, expand(str('path') || '.', cwd))
    case 'grep':
      return grepCode(a, expand(str('path') || '.', cwd))
    case 'open': {
      const target = str('target').trim()
      if (!target) return { ok: false, output: 'Paramètre « target » manquant.' }
      const isUrl = /^[a-z][a-z0-9+.-]*:\/\//i.test(target)
      const p = isUrl ? target : expand(target, cwd)
      const exists = !isUrl && (await fs.stat(p).then(() => true, () => false))
      let r: Awaited<ReturnType<typeof run>>
      if (isMac) r = await run('open', isUrl || exists ? [p] : ['-a', target], { timeout: 20_000 })
      // Windows : Start-Process ouvre fichiers, dossiers, URL et applications (« notepad », « calc », « spotify »…)
      else if (isWin) r = await run('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', `Start-Process ${psQuote(isUrl || exists ? p : target)}`], { timeout: 20_000 })
      else if (isUrl || exists) r = await run('xdg-open', [p], { timeout: 20_000 })
      // Linux, nom d'application : lanceur .desktop (gtk-launch), sinon la commande elle-même, détachée
      else {
        r = await run('gtk-launch', [target.toLowerCase()], { timeout: 20_000 })
        if (r.code !== 0) r = await run('sh', ['-c', `command -v "$1" >/dev/null && (setsid "$1" >/dev/null 2>&1 &)`, 'sh', target.toLowerCase()], { timeout: 20_000 })
      }
      return r.code === 0 ? { ok: true, output: `Ouvert : ${target}` } : { ok: false, output: r.out.trim() || `Impossible d'ouvrir « ${target} » (application introuvable ?).` }
    }
    case 'screenshot': {
      const file = path.join(os.tmpdir(), `lumen-capture-${Date.now()}.png`)
      const r = await captureScreen(file)
      if (!r.ok) return { ok: false, output: r.error }
      const data = await fs.readFile(file)
      await fs.rm(file, { force: true })
      return { ok: true, output: "Capture d'écran prise (réduite à 1600 px).", image: `data:image/png;base64,${data.toString('base64')}` }
    }
    case 'applescript': {
      if (!isMac) return { ok: false, output: "AppleScript n'est disponible que sur macOS." }
      const script = str('script')
      if (!script) return { ok: false, output: 'Paramètre « script » manquant.' }
      const r = await run('osascript', ['-e', script], { timeout: 30_000 })
      return { ok: r.code === 0, ...(await sortieCommande(r.out, '', '(aucun résultat)')) }
    }
    case 'fetch_url':
      return lirePage(str('url')).then((p) => ({ ok: p.ok, output: p.output })) // agent/web.ts : adresses locales et privées refusées
    // « Calculer » : Python dans un bac à sable (agent/calcul.ts) ; ni le dossier de travail ni le shell ne servent
    case 'run_python':
      return calculer(a)
    // Lire dans un fichier joint (.apk, .exe, archive, PDF…) sans l'exécuter : agent/joints.ts, dans « Lumen Labo » seulement
    case 'inspect_file':
      return inspecter(a)
    default:
      // Compilateur .exe (agent/exe.ts) et labos isolés (agent/lab.ts)
      if (name === 'build_exe') return buildExe(a)
      if (name === 'vpn') return vpnTool(a) // Lumen VPN (agent/vpn.ts → vpn/vpn.ts)
      if (LAB_TOOL_NAMES.has(name)) return labTool(name, a, cwd)
      if (PHONE_TOOL_NAMES.has(name)) return phoneTool(name, a, cwd) // vrai téléphone branché en USB (agent/telephone.ts)
      return { ok: false, output: `Outil inconnu : ${name}` }
  }
}

// ---------- Profil matériel (sert à conseiller des modèles adaptés à la machine) ----------
type Gpu = { kind: 'apple' | 'nvidia' | 'amd' | 'intel' | 'none'; name: string; vramGB?: number; cores?: number; unified?: boolean }
type SystemInfo = { platform: string; arch: string; cpu: string; cores: number; ramGB: number; gpu: Gpu; diskFreeGB: number | null }

const gpuKind = (name: string): Gpu['kind'] =>
  /nvidia|geforce|rtx|gtx|quadro/i.test(name) ? 'nvidia' : /amd|radeon/i.test(name) ? 'amd' : /intel|iris|uhd/i.test(name) ? 'intel' : 'none'

let systemCache: { at: number; info: SystemInfo } | null = null

async function detectSystem(): Promise<SystemInfo> {
  if (systemCache && Date.now() - systemCache.at < 5 * 60_000) return systemCache.info
  const cpus = os.cpus()
  const info: SystemInfo = {
    platform: process.platform,
    arch: process.arch,
    cpu: cpus[0]?.model?.trim() && cpus[0].model.trim() !== 'unknown' ? cpus[0].model.trim() : 'Processeur',
    cores: cpus.length,
    ramGB: os.totalmem() / 2 ** 30,
    gpu: { kind: 'none', name: '' },
    diskFreeGB: null,
  }
  if (isMac) {
    const r = await run('system_profiler', ['SPDisplaysDataType', '-json'], { timeout: 10_000 })
    try {
      const d = (JSON.parse(r.out).SPDisplaysDataType ?? [])[0] ?? {}
      const name = String(d.sppci_model ?? info.cpu)
      if (process.arch === 'arm64') info.gpu = { kind: 'apple', name, cores: Number(d.sppci_cores) || undefined, unified: true }
      else info.gpu = { kind: gpuKind(name), name, vramGB: parseFloat(String(d.spdisplays_vram ?? d.spdisplays_vram_shared ?? '')) || undefined }
    } catch {
      info.gpu = process.arch === 'arm64' ? { kind: 'apple', name: info.cpu, unified: true } : { kind: 'none', name: '' }
    }
  } else {
    const n = await run('nvidia-smi', ['--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], { timeout: 6000 })
    const line = n.code === 0 ? n.out.trim().split('\n')[0] : ''
    if (line) {
      const [name, mib] = line.split(',')
      info.gpu = { kind: 'nvidia', name: name.trim(), vramGB: Number(mib) / 1024 }
    } else if (process.platform === 'win32') {
      const w = await run('powershell', ['-NoProfile', '-Command', 'Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json'], { timeout: 8000 })
      try {
        const list = [JSON.parse(w.out)].flat() as { Name?: string; AdapterRAM?: number }[]
        const best = list.sort((a, b) => (b.AdapterRAM ?? 0) - (a.AdapterRAM ?? 0))[0]
        if (best?.Name) info.gpu = { kind: gpuKind(best.Name), name: best.Name, vramGB: best.AdapterRAM ? best.AdapterRAM / 2 ** 30 : undefined }
      } catch {
        /* pas de carte détectée */
      }
    } else {
      const l = await run('sh', ['-c', 'lspci 2>/dev/null | grep -iE "vga|3d" | head -1'], { timeout: 5000 })
      const name = l.out.split(':').slice(2).join(':').trim()
      if (name) info.gpu = { kind: gpuKind(name), name }
    }
  }
  // Linux ARM : le modèle du processeur n'est souvent que dans /proc/cpuinfo
  if (info.cpu === 'Processeur' && process.platform === 'linux') {
    const ci = await fs.readFile('/proc/cpuinfo', 'utf8').catch(() => '')
    const name = ci.match(/^(?:model name|Hardware|Model)\s*:\s*(.+)$/m)?.[1]?.trim()
    if (name) info.cpu = name
    else if (process.arch === 'arm64') info.cpu = 'Processeur ARM 64 bits'
  }
  // Place libre là où le moteur range vraiment ses modèles (jonction ou lien de ~/.lumen/modeles suivi)
  const libre = await placeLibre()
  if (libre !== null) info.diskFreeGB = libre / 2 ** 30
  systemCache = { at: Date.now(), info }
  return info
}

// ---------- Le moteur de Lumen : état pour l'accueil et le diagnostic (GET /agent/moteur) ----------
/**
 * Le moteur est-il installé (son environnement Python, moteur/.venv) et combien de modèles a sa bibliothèque
 * (~/.lumen/modeles) ? Il s'installe avec install.sh (macOS, Linux) ou install.ps1 (Windows) : l'accueil donne la
 * commande quand l'environnement manque. Lumen ne lance ni n'installe aucun autre programme pour faire tourner les
 * modèles.
 */
async function moteurStatus() {
  const dossiers = await fs.readdir(BIBLIOTHEQUE, { withFileTypes: true }).catch(() => [])
  return {
    platform: process.platform,
    installe: lumenInstalle(),
    python: enClair(MOTEUR_PY),
    dossier: enClair(BIBLIOTHEQUE),
    modeles: dossiers.filter((d) => d.isDirectory()).length,
    commande: isWin ? 'powershell -ExecutionPolicy Bypass -File .\\install.ps1' : './install.sh',
  }
}

// ---------- Utilisation en direct (jauges mémoire / processeur / GPU de l'interface) ----------
type Usage = { ramTotalGB: number; ramUsedGB: number; cpuPct: number; gpuPct: number | null; gpuMemUsedGB: number | null; gpuMemTotalGB: number | null }

const cpuTimes = () => {
  let idle = 0
  let total = 0
  for (const c of os.cpus()) {
    const t = c.times
    idle += t.idle
    total += t.user + t.nice + t.sys + t.idle + t.irq
  }
  return { idle, total }
}
let cpuPrev = cpuTimes()
let usageCache: { at: number; p: Promise<Usage> } | null = null

async function measureUsage(): Promise<Usage> {
  const now = cpuTimes()
  const dTotal = now.total - cpuPrev.total
  const cpuPct = dTotal > 0 ? Math.round((1 - (now.idle - cpuPrev.idle) / dTotal) * 100) : 0
  cpuPrev = now
  const total = os.totalmem()
  let used = total - os.freemem()
  const u: Usage = { ramTotalGB: total / 2 ** 30, ramUsedGB: 0, cpuPct, gpuPct: null, gpuMemUsedGB: null, gpuMemTotalGB: null }
  if (isMac) {
    // os.freemem() ignore les caches que macOS libère à la demande : on compte comme le Moniteur d'activité
    const [vm, io] = await Promise.all([
      run('vm_stat', [], { timeout: 3000 }),
      run('ioreg', ['-r', '-d', '1', '-w', '0', '-c', 'IOAccelerator'], { timeout: 3000 }),
    ])
    const page = Number(vm.out.match(/page size of (\d+)/)?.[1]) || 16384
    const pages = (label: string) => Number(vm.out.match(new RegExp(`${label}:\\s+(\\d+)`))?.[1] ?? 0)
    const free = pages('Pages free') + pages('Pages inactive') + pages('Pages speculative') + pages('Pages purgeable')
    if (free) used = total - free * page
    const util = io.out.match(/"Device Utilization %"=(\d+)/)
    if (util) u.gpuPct = Number(util[1])
    const mem = io.out.match(/"In use system memory"=(\d+)/)
    if (mem) u.gpuMemUsedGB = Number(mem[1]) / 2 ** 30
  } else {
    if (process.platform === 'linux') {
      const mi = await fs.readFile('/proc/meminfo', 'utf8').catch(() => '')
      const avail = Number(mi.match(/MemAvailable:\s+(\d+)/)?.[1])
      if (avail) used = total - avail * 1024
    }
    if (systemCache?.info.gpu.kind === 'nvidia') {
      const n = await run('nvidia-smi', ['--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], { timeout: 3000 })
      const [g, mu, mt] = (n.code === 0 ? n.out.trim().split('\n')[0] : '').split(',').map((x) => Number(x.trim()))
      if (Number.isFinite(g)) u.gpuPct = g
      if (Number.isFinite(mu)) u.gpuMemUsedGB = mu / 1024
      if (Number.isFinite(mt)) u.gpuMemTotalGB = mt / 1024
    }
  }
  u.ramUsedGB = Math.max(0, used) / 2 ** 30
  return u
}

/** Une mesure au plus par seconde, même si plusieurs onglets interrogent le pont. */
function usage(): Promise<Usage> {
  if (!usageCache || Date.now() - usageCache.at > 1000) usageCache = { at: Date.now(), p: measureUsage() }
  return usageCache.p
}

const LOCAL = /^(127\.0\.0\.1|localhost|\[::1\])$/
function allowed(req: IncomingMessage): boolean {
  const host = (req.headers.host ?? '').replace(/:\d+$/, '')
  if (!LOCAL.test(host)) return false
  const origin = req.headers.origin
  if (origin && !/^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/.test(origin)) return false
  const site = req.headers['sec-fetch-site']
  if (site && site !== 'same-origin' && site !== 'none') return false
  return true
}

const send = (res: ServerResponse, status: number, data: unknown) => {
  res.statusCode = status
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.setHeader('Cache-Control', 'no-store')
  res.end(JSON.stringify(data))
}

function readBody(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    let size = 0
    const chunks: Buffer[] = []
    req.on('data', (c: Buffer) => {
      size += c.length
      if (size > 5 * 1024 * 1024) {
        reject(new Error('Requête trop volumineuse'))
        req.destroy()
      } else chunks.push(c)
    })
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}'))
      } catch (e) {
        reject(e)
      }
    })
    req.on('error', reject)
  })
}

const handler: Connect.NextHandleFunction = async (req, res, next) => {
  if (!req.url?.startsWith('/agent/')) return next()
  if (req.method === 'OPTIONS' || !allowed(req)) return send(res, 403, { ok: false, output: 'Accès refusé' })
  try {
    if (req.url === '/agent/token' && req.method === 'GET') {
      // sorties : dossier des sorties de commandes complètes (lues sans validation, voir needsApproval)
      return send(res, 200, { token: TOKEN, home: os.homedir(), platform: process.platform, arch: process.arch, shell: shellFor('')[0], sorties: DOSSIER_SORTIES, telephone: !!adbInstalle() })
    }
    if (req.url === '/agent/lab') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      if (req.method === 'GET') return send(res, 200, await labStatus())
      const { action, lab, value } = (await readBody(req)) as { action?: string; lab?: string; value?: unknown }
      // Progression en NDJSON (construction d'un labo, démarrage du téléphone virtuel…)
      res.statusCode = 200
      res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8')
      res.setHeader('Cache-Control', 'no-store')
      const emit = (o: Record<string, unknown>) => {
        if (!res.writableEnded) res.write(JSON.stringify(o) + '\n')
      }
      try {
        await labAction(String(action ?? ''), lab, value, emit)
        emit({ done: true })
      } catch (e) {
        const m = (e as Error).message
        emit(
          m === 'android-license'
            ? { error: 'Licence du SDK Android à accepter (Réglages → Labos).', needsLicense: true, needs: m }
            : m === 'windows-license'
              ? { error: 'Licence de Windows 11 à accepter (Réglages → Labos → Windows complet).', needs: m }
              : m === 'windows-iso'
                ? { error: "ISO de Windows 11 ARM64 introuvable : téléchargez-la chez Microsoft (dans Téléchargements) ou choisissez-la.", needs: m }
                : { error: m },
        )
      }
      return res.end()
    }
    // Écran en direct d'un labo (panneau « Écran du labo ») : image PNG, 204 si le labo est éteint
    if (req.url?.startsWith('/agent/lab/screen') && req.method === 'GET') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      const lab = new URL(req.url, 'http://127.0.0.1').searchParams.get('lab')
      if (!isLab(lab)) return send(res, 400, { ok: false, output: 'Labo inconnu' })
      const png = await labScreen(lab)
      res.setHeader('Cache-Control', 'no-store')
      if (!png) {
        res.statusCode = 204
        return res.end()
      }
      res.statusCode = 200
      res.setHeader('Content-Type', 'image/png')
      return res.end(png)
    }
    if (req.url === '/agent/lab/input' && req.method === 'POST') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      const body = (await readBody(req)) as Record<string, unknown>
      const ev = parseScreenInput(body)
      if (!isLab(body.lab) || !ev) return send(res, 400, { ok: false, output: 'Commande invalide' })
      try {
        await labInput(body.lab, ev)
      } catch (e) {
        return send(res, 409, { ok: false, output: (e as Error).message }) // labo éteint, etc.
      }
      return send(res, 200, { ok: true })
    }
    // Conversations, projets et réglages copiés sur le disque (agent/donnees.ts → ~/.lumen/donnees)
    if (req.url === '/agent/donnees') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      // await : sans lui, une écriture refusée échappe au catch plus bas et arrête tout le serveur (rejet non géré)
      return await routeDonnees(req, res, send)
    }
    // Fichier joint à un message, ni image ni petit texte (.apk, .exe, PDF…) : copié dans le labo et décrit (agent/joints.ts)
    if (req.url === '/agent/joint' || req.url.startsWith('/agent/joint?')) {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      return routeJoint(req, res, send)
    }
    // Page « VPN » de l'interface (agent/vpn.ts)
    if (req.url === '/agent/vpn' || req.url?.startsWith('/agent/vpn/') || req.url?.startsWith('/agent/vpn?')) {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      return await vpnRoute(req, res, send, readBody)
    }
    // Recherche web et lecture de pages sans compte (agent/web.ts) ; « Voir la page » dans un navigateur sans interface,
    // derrière le mandataire filtrant (agent/navigateur.ts, agent/mandataire.ts) ; onglet que l'IA pilote et son panneau
    // (agent/navigation.ts)
    if (req.url?.startsWith('/agent/web/')) {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      if (req.url === '/agent/web/view') return await routeVoirPage(req, res, send, readBody)
      if (req.url === '/agent/web/navigateur' || req.url.startsWith('/agent/web/navigateur/') || req.url.startsWith('/agent/web/navigateur?'))
        return await routeNavigateur(req, res, send, readBody)
      return await routeWeb(req, res, send, readBody)
    }
    if (req.url === '/agent/system' && req.method === 'GET') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      return send(res, 200, await detectSystem())
    }
    // État du moteur de Lumen (accueil, Réglages)
    if (req.url === '/agent/moteur' && req.method === 'GET') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      return send(res, 200, await moteurStatus())
    }
    if (req.url === '/agent/doctor' && req.method === 'GET') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      // Le même diagnostic que « npm run doctor » / « lumen doctor »
      const script = fileURLToPath(new URL('../scripts/doctor.mjs', import.meta.url))
      const r = await run(process.execPath, [script], { cwd: path.dirname(path.dirname(script)), timeout: 200_000 })
      return send(res, 200, { ok: r.code === 0, output: r.out.replace(/\x1b\[[0-9;]*m/g, '').trim() })
    }
    // Outil « Calculer » : Python trouvé ? isolé (sinon l'interface demande une validation à chaque calcul) ?
    if (req.url === '/agent/calcul' && req.method === 'GET') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      return send(res, 200, await etatCalcul())
    }
    // Vérification du code écrit par le modèle, avant de le rendre (agent/verif-code.ts) : analyse statique, rien n'est exécuté
    if (req.url === '/agent/verifier' && req.method === 'POST') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      const body = (await readBody(req)) as { fichiers?: unknown }
      return send(res, 200, await verifierCode(body.fichiers))
    }
    if (req.url === '/agent/usage' && req.method === 'GET') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      return send(res, 200, await usage())
    }
    // « Ce qui occupe la mémoire » (agent/occupation.ts) : lecture seule ; ?detail=1 ajoute programmes et conteneurs
    if (req.url?.startsWith('/agent/occupation') && req.method === 'GET') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      const q = new URL(req.url, 'http://127.0.0.1').searchParams
      return send(res, 200, await occupationMemoire(q.get('detail') === '1', q.get('frais') === '1'))
    }
    if (req.url === '/agent/tool' && req.method === 'POST') {
      if (req.headers['x-lumen-token'] !== TOKEN) return send(res, 401, { ok: false, output: 'Jeton invalide' })
      const body = (await readBody(req)) as { name?: string; args?: Record<string, unknown>; cwd?: string }
      const cwd = expand(body.cwd || '~', os.homedir())
      // Dossier de travail d'un autre ordinateur (conversation synchronisée), ou supprimé depuis : rien ne part d'ailleurs
      if (body.name === 'run_command' && !body.args?.cwd && !(await fs.stat(cwd).then((s) => s.isDirectory(), () => false)))
        return send(res, 200, { ok: false, output: `Dossier de travail introuvable sur cet ordinateur : ${cwd}. Rien n'a été lancé. Choisis d'abord un dossier d'ici avec set_working_dir (dossier personnel : ${os.homedir()}).` })
      const result = await runTool(String(body.name ?? ''), body.args ?? {}, cwd).catch(
        (e: Error): ToolResult => ({ ok: false, output: e.message }),
      )
      return send(res, 200, result)
    }
    return send(res, 404, { ok: false, output: 'Introuvable' })
  } catch (e) {
    return send(res, 500, { ok: false, output: `Erreur du pont : ${(e as Error).message}` })
  }
}

export function agentBridge(): Plugin {
  return {
    name: 'lumen-agent-bridge',
    // demarrerVeille : machines de Lumen inutilisées mises en veille (agent/machines.ts), vérifié une fois par minute
    configureServer(server) {
      server.middlewares.use(handler)
      demarrerVeille()
    },
    configurePreviewServer(server) {
      server.middlewares.use(handler)
      demarrerVeille()
    },
  }
}
