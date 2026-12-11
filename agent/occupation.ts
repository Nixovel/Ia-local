// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * « Ce qui occupe la mémoire » (vue Modèles) : pression mémoire, swap, gros programmes et conteneurs, et si Flash-Next
 * risque d'être ralenti. Flash-Next lit ses experts sur le SSD ; quand le Mac swappe sur ce même SSD, la lecture du
 * prompt et la génération ralentissent.
 *
 * UNIQUEMENT DE L'INFORMATION : ce module lit (sysctl, vm_stat, top, ps, docker ps / stats) et n'arrête, ne met en
 * pause ni ne modifie rien. Seules les machines de Lumen (VM Windows, conteneurs des labos) sont marquées comme telles :
 * l'interface propose de les mettre en veille (agent/machines.ts, mêmes garde-fous). Pour le reste (n8n, Wazuh…), au
 * plus un conseil.
 *
 * Mesures légères, à la demande seulement (GET /agent/occupation, pas de minuterie ici) :
 *  - résumé (≈ 10 ms) : sysctl et vm_stat ;
 *  - détail (≈ 0,4 s, plus ≈ 2 s pour docker stats si Docker tourne déjà) : gardé 30 s. Docker n'est jamais réveillé :
 *    interrogé seulement si son processus tourne.
 * Les lignes de commande des programmes servent ici à les reconnaître et ne sont jamais renvoyées à la page.
 */
import os from 'node:os'
import { exec } from './proc'
import { vmPid } from './winvm'
import { conteneursLumen, dockerDejaLance } from './lab'

const GO = 2 ** 30
const MO = 2 ** 20

export type Occupant = {
  nom: string
  /** Mémoire attribuée (empreinte : en RAM, compressée ou en swap). */
  octets: number
  /** Dont compressée ou en swap. */
  compresse: number
  /** windows-vm, lab-linux… : une machine de Lumen, qui peut se mettre en veille. */
  machine?: string
  lumen?: boolean
  detail?: string
  conseil?: string
}
export type Niveau = 'ok' | 'attention' | 'ralenti'
export type Occupation = {
  a: number
  plateforme: string
  total: number
  /** Comme le Moniteur d'activité : mémoire des applications + câblée + compressée. */
  utilisee: number
  /** Disponible tout de suite (libre, inactive, spéculative, purgeable). */
  disponible: number
  compressee: number
  pression: 'normale' | 'tendue' | 'critique'
  swap: { utilise: number; total: number; ecritDepuisDemarrage: number; parMinute: number | null }
  flashNext: { niveau: Niveau; texte: string }
  programmes?: Occupant[]
  conteneurs?: Occupant[]
  docker?: 'arrete' | 'indisponible' | 'ok'
}

// Dernier relevé des écritures en swap (pour le débit) et dernier détail : partagés entre rechargements
const M = ((globalThis as Record<string, unknown>).__lumenOccupation ??= { swap: null, detail: null }) as {
  swap: { a: number; ecrit: number } | null
  detail: { a: number; p: Promise<Pick<Occupation, 'programmes' | 'conteneurs' | 'docker'>> } | null
}

const nombre = (s: string | undefined) => Number(s ?? NaN)

/** « 15G », « 1776M », « 784K », « 0B », « 2.1G+ » (top) → octets. */
export function tailleTop(s: string): number {
  const m = /^([\d.]+)([BKMGT])?/i.exec(s.trim())
  if (!m) return 0
  const u = { B: 1, K: 1024, M: MO, G: GO, T: 1024 * GO }[(m[2] ?? 'B').toUpperCase() as 'B']
  return Math.round(Number(m[1]) * u)
}

/** « 1.707GiB / 15.66GiB », « 447.2MiB » (docker stats) → octets. */
export function tailleDocker(s: string): number {
  const m = /^([\d.]+)\s*([KMGT]i?B|B|kB|MB|GB)?/i.exec(s.trim())
  if (!m) return 0
  const u = (m[2] ?? 'B').toUpperCase().replace('I', '')
  const f = { B: 1, KB: 1024, MB: MO, GB: GO, TB: 1024 * GO }[u as 'B'] ?? 1
  return Math.round(Number(m[1]) * f)
}

/** Le verdict pour Flash-Next, d'après la pression, le swap utilisé, son débit et la mémoire disponible. */
export function verdictFlashNext(o: Pick<Occupation, 'pression' | 'swap' | 'disponible'>): { niveau: Niveau; texte: string } {
  const swapGo = o.swap.utilise / GO
  const debit = o.swap.parMinute ?? 0
  const fr = (n: number) => n.toLocaleString('fr-FR', { maximumFractionDigits: 1 })
  // Ralenti : le Mac swappe en ce moment (ou la pression est critique). Attention : beaucoup de swap déjà sur le SSD,
  // pression tendue ou peu de mémoire disponible (moins d'experts gardés en mémoire)
  if (o.pression === 'critique' || debit >= 256 * MO)
    return {
      niveau: 'ralenti',
      texte:
        `${debit >= 256 * MO ? `Le Mac écrit en swap en ce moment (${fr(debit / MO)} Mo/min)` : 'La pression mémoire est critique'}, sur le SSD d'où Flash-Next lit ses experts : ` +
        'sa lecture du prompt et sa génération ralentissent.',
    }
  if (o.pression === 'tendue' || swapGo >= 2 || o.disponible < 6 * GO)
    return {
      niveau: 'attention',
      texte:
        o.disponible < 6 * GO && swapGo < 2
          ? `Seulement ${fr(o.disponible / GO)} Go disponibles : Flash-Next garde moins d'experts en mémoire et lit davantage le SSD.`
          : `${fr(swapGo)} Go en swap sur le SSD d'où Flash-Next lit ses experts : il risque de ralentir, surtout pendant une longue séance.`,
    }
  return { niveau: 'ok', texte: 'Rien ne gêne Flash-Next pour l’instant.' }
}

async function resume(): Promise<Omit<Occupation, 'programmes' | 'conteneurs' | 'docker'>> {
  if (process.platform !== 'darwin') {
    // Ailleurs : l'essentiel seulement (Flash-Next et ce panneau visent le Mac)
    const total = os.totalmem()
    const disponible = os.freemem()
    const swap = { utilise: 0, total: 0, ecritDepuisDemarrage: 0, parMinute: null }
    return { a: Date.now(), plateforme: process.platform, total, utilisee: total - disponible, disponible, compressee: 0, pression: 'normale', swap, flashNext: verdictFlashNext({ pression: 'normale', swap, disponible }) }
  }
  const [sc, vm] = await Promise.all([
    exec('sysctl', ['-n', 'hw.memsize', 'vm.swapusage', 'kern.memorystatus_vm_pressure_level'], { timeout: 5000 }),
    exec('vm_stat', [], { timeout: 5000 }),
  ])
  const [memsize, swapusage, niveau] = sc.out.trim().split('\n')
  const total = nombre(memsize) || 0
  const sw = (k: string) => {
    const m = new RegExp(`${k} = ([\\d.]+)M`).exec(swapusage ?? '')
    return m ? Number(m[1]) * MO : 0
  }
  const page = Number(vm.out.match(/page size of (\d+)/)?.[1]) || 16384
  const pages = (label: string) => Number(vm.out.match(new RegExp(`${label}:\\s+(\\d+)`))?.[1] ?? 0)
  const disponible = (pages('Pages free') + pages('Pages inactive') + pages('Pages speculative') + pages('Pages purgeable')) * page
  const compressee = pages('Pages occupied by compressor') * page
  const utilisee = (pages('Anonymous pages') - pages('Pages purgeable') + pages('Pages wired down') + pages('Pages occupied by compressor')) * page
  const ecrit = pages('Swapouts') * page
  const a = Date.now()
  // Débit des écritures en swap depuis le relevé précédent (entre 20 s et 30 min plus tôt)
  let parMinute: number | null = null
  if (M.swap && a - M.swap.a >= 20_000 && a - M.swap.a <= 30 * 60_000) parMinute = Math.max(0, ((ecrit - M.swap.ecrit) / (a - M.swap.a)) * 60_000)
  if (!M.swap || a - M.swap.a >= 20_000) M.swap = { a, ecrit }
  // kern.memorystatus_vm_pressure_level : 1 normale, 2 avertissement, 4 critique
  const n = Number(niveau)
  const pression = n >= 4 ? 'critique' : n >= 2 ? 'tendue' : 'normale'
  const swap = { utilise: sw('used'), total: sw('total'), ecritDepuisDemarrage: ecrit, parMinute }
  return { a, plateforme: process.platform, total, utilisee: Math.max(0, Math.min(total, utilisee)), disponible, compressee, pression, swap, flashNext: verdictFlashNext({ pression, swap, disponible }) }
}

/** Nom lisible d'un programme d'après sa ligne de commande (jamais renvoyée telle quelle). */
export function nomProgramme(args: string, pid: number, pidVm: number | null): { nom: string; groupe: string; machine?: string; lumen?: boolean } {
  if (pidVm && pid === pidVm) return { nom: 'Windows (VM) de Lumen', groupe: 'vm-lumen', machine: 'windows-vm', lumen: true }
  if (/qemu-system/.test(args)) {
    // ps n'entoure pas les arguments de guillemets : le nom va jusqu'à l'option suivante (« -machine … »)
    const n = /-name\s+(?:guest=)?(.+?)(?=\s+-[a-z]|$)/.exec(args)?.[1]
    return { nom: `QEMU${n ? ` (${n.split(',')[0]})` : ''} — machine virtuelle`, groupe: `qemu-${pid}` }
  }
  if (/lumen_moteur|moteur\/\.venv|strata(\s|$|\/)/i.test(args)) return { nom: 'Moteur de Lumen (modèle chargé)', groupe: 'moteur', lumen: true }
  const app = /\/([^/]+)\.app\/Contents\//.exec(args)?.[1]
  if (/OrbStack/.test(args)) return { nom: 'OrbStack (machine Linux des conteneurs)', groupe: 'orbstack' }
  if (/com\.docker|Docker Desktop/.test(args)) return { nom: 'Docker Desktop (machine des conteneurs)', groupe: 'docker' }
  if (app) return { nom: app, groupe: `app-${app}` }
  const base = (args.split(/\s+/)[0] ?? '').split('/').pop() || '?'
  if (base === 'node' && /vite/.test(args)) return { nom: 'Serveur de Lumen (Node.js)', groupe: 'lumen-serveur', lumen: true }
  return { nom: base, groupe: `cmd-${base}` }
}

/** Les plus gros programmes (empreinte mémoire, comme le Moniteur d'activité), regroupés par application. */
async function programmes(): Promise<Occupant[]> {
  const t = await exec('top', ['-l', '1', '-o', 'mem', '-n', '40', '-stats', 'pid,mem,cmprs'], { timeout: 10_000 })
  const lignes = t.out.split('\n')
  const debut = lignes.findIndex((l) => /^\s*PID\s+MEM/.test(l))
  const rel = lignes
    .slice(debut + 1)
    .map((l) => l.trim().split(/\s+/))
    .filter((c) => c.length >= 3 && /^\d+$/.test(c[0]))
    .map((c) => ({ pid: Number(c[0]), mem: tailleTop(c[1]), cmprs: tailleTop(c[2]) }))
  if (!rel.length) return []
  const ps = await exec('ps', ['-o', 'pid=,args=', '-p', rel.map((r) => r.pid).join(',')], { timeout: 5000, maxText: 400_000 })
  const args = new Map<number, string>()
  for (const l of ps.out.split('\n')) {
    const m = /^\s*(\d+)\s+(.*)$/.exec(l)
    if (m) args.set(Number(m[1]), m[2])
  }
  const pidVm = vmPid()
  const groupes = new Map<string, Occupant>()
  for (const r of rel) {
    const n = nomProgramme(args.get(r.pid) ?? '', r.pid, pidVm)
    const g = groupes.get(n.groupe) ?? { nom: n.nom, octets: 0, compresse: 0, ...(n.machine ? { machine: n.machine } : {}), ...(n.lumen ? { lumen: true } : {}) }
    g.octets += r.mem
    g.compresse += r.cmprs
    groupes.set(n.groupe, g)
  }
  // Les 10 plus gros, et toujours les machines de Lumen (elles seules ont un bouton « Mettre en veille »)
  const tries = [...groupes.values()].sort((a, b) => b.octets - a.octets)
  return tries.filter((g, i) => g.machine || (i < 10 && g.octets >= 200 * MO))
}

const APPLIS: [RegExp, string][] = [
  [/wazuh/i, 'Wazuh'],
  [/n8n/i, 'n8n'],
  [/supabase/i, 'Supabase'],
  [/postgres/i, 'PostgreSQL'],
  [/elasticsearch|opensearch/i, 'OpenSearch / Elasticsearch'],
  [/redis/i, 'Redis'],
  [/mongo/i, 'MongoDB'],
  [/ollama/i, 'Ollama'],
]

/** Les conteneurs qui tournent, regroupés (projet compose ou appli reconnue) ; ceux de Lumen à part. */
async function conteneurs(): Promise<{ liste: Occupant[]; docker: Occupation['docker'] }> {
  // Docker n'est jamais réveillé pour regarder : seulement s'il tourne déjà
  if (!(await dockerDejaLance())) return { liste: [], docker: 'arrete' }
  const [ls, st] = await Promise.all([
    exec('docker', ['ps', '--format', '{{.ID}}\t{{.Names}}\t{{.Image}}\t{{.Label "com.docker.compose.project"}}'], { timeout: 10_000 }),
    exec('docker', ['stats', '--no-stream', '--format', '{{.ID}}\t{{.MemUsage}}'], { timeout: 20_000 }),
  ])
  if (ls.code !== 0) return { liste: [], docker: 'indisponible' }
  const mem = new Map<string, number>()
  for (const l of st.out.split('\n')) {
    const [id, usage] = l.split('\t')
    if (id && usage) mem.set(id.trim(), tailleDocker(usage.split('/')[0]))
  }
  const lumen = new Map(conteneursLumen().map((c) => [c.nom, c.lab]))
  const groupes = new Map<string, Occupant & { n: number }>()
  for (const l of ls.out.split('\n')) {
    const [id, nom, image, projet] = l.split('\t').map((x) => (x ?? '').trim())
    if (!id || !nom) continue
    const lab = lumen.get(nom)
    const appli = APPLIS.find(([re]) => re.test(image) || re.test(nom))?.[1]
    const cle = lab ? `lumen-${lab}` : projet ? `projet-${projet}` : appli ? `appli-${appli}` : `ctr-${nom}`
    const libelle = lab
      ? `Labo ${lab === 'linux' ? 'Linux' : 'Android'} de Lumen`
      : appli && projet
        ? `${appli} (${projet})`
        : appli || projet || nom
    const g = groupes.get(cle) ?? { nom: libelle, octets: 0, compresse: 0, n: 0, ...(lab ? { machine: `lab-${lab}`, lumen: true } : {}) }
    g.octets += mem.get(id) ?? 0
    g.n++
    groupes.set(cle, g)
  }
  const liste = [...groupes.values()]
    .sort((a, b) => b.octets - a.octets)
    .map(({ n, ...g }) => ({
      ...g,
      detail: `${n} conteneur${n > 1 ? 's' : ''}`,
      // Pas à Lumen : un conseil, jamais une action
      ...(!g.lumen && g.octets >= 300 * MO
        ? { conseil: `Vous pouvez arrêter ${g.nom} pendant une grosse séance avec Flash-Next (≈ ${(g.octets / GO).toLocaleString('fr-FR', { maximumFractionDigits: 1 })} Go rendus).` }
        : {}),
    }))
  return { liste, docker: 'ok' }
}

async function detail(): Promise<Pick<Occupation, 'programmes' | 'conteneurs' | 'docker'>> {
  const [pr, ct] = await Promise.all([programmes().catch(() => []), conteneurs().catch(() => ({ liste: [], docker: 'indisponible' as const }))])
  return { programmes: pr, conteneurs: ct.liste, docker: ct.docker }
}

/** GET /agent/occupation[?detail=1[&frais=1]] : le résumé, et le détail s'il est demandé (gardé 30 s, sauf frais). */
export async function occupationMemoire(avecDetail: boolean, frais = false): Promise<Occupation> {
  const r = await resume()
  if (!avecDetail || process.platform !== 'darwin') return r
  if (frais || !M.detail || Date.now() - M.detail.a > 30_000) M.detail = { a: Date.now(), p: detail() }
  return { ...r, ...(await M.detail.p) }
}
