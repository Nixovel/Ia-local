// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le vrai téléphone Android de l'utilisateur, branché en USB (outils phone_run, phone_screen, phone_file du mode Agent).
 * Tout passe par adb (SDK Android de l'ordinateur) : le débogage USB doit être activé et l'ordinateur autorisé SUR le
 * téléphone, par l'utilisateur. Jamais l'émulateur du labo (android_adb, agent/lab.ts), ni un appareil joint par Wi-Fi.
 *
 * Accord : demandé par l'interface (src/lib/agent.ts, needsApproval), comme pour run_command. Ici, un garde-fou refuse ce
 * qui viderait ou bloquerait tout le téléphone (effacementTotal) : il arrête une erreur du modèle, pas un script qui
 * chercherait à le contourner.
 */
import { randomBytes } from 'node:crypto'
import { existsSync, promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { LECTURE_MAX, lectureFichier } from './edition'
import { enregistrerSortie } from './fichiers'
import { adbInstalle } from './lab'
import { exec } from './proc'
import { sortiePourOutil } from './sortie'

export const PHONE_TOOL_NAMES = new Set(['phone_run', 'phone_screen', 'phone_file'])
type ToolResult = { ok: boolean; output: string; image?: string; complet?: string }

const isWin = process.platform === 'win32'
const shq = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`

// ---------- Trouver le téléphone ----------
export type Appareil = { serie: string; etat: string; modele: string }

/** Appareils de « adb devices -l » branchés en USB : ni émulateur, ni appareil joint par le réseau. */
export function appareilsUsb(sortie: string): Appareil[] {
  return sortie
    .split(/\r?\n/)
    .slice(1)
    .map((l) => /^(\S+)\s+(device|unauthorized|offline|authorizing|connecting|recovery|sideload|bootloader|no permissions)\b(.*)$/.exec(l.trim()))
    .filter((m): m is RegExpExecArray => !!m && !/^emulator-|:\d+$|_adb-tls/.test(m[1]))
    .map((m) => ({ serie: m[1], etat: m[2], modele: (/model:(\S+)/.exec(m[3])?.[1] ?? '').replace(/_/g, ' ') }))
}

const ACTIVER =
  "Aucun téléphone accessible en USB. À faire par l'utilisateur, sur le téléphone : Paramètres → À propos du téléphone → toucher 7 fois le numéro de version ; puis Options pour les développeurs → activer « Débogage USB » (Xiaomi, Redmi, POCO : aussi « Débogage USB (paramètres de sécurité) » pour toucher l'écran) ; enfin accepter « Autoriser le débogage USB ? ». Vérifier aussi que le câble transmet les données."

/** Le téléphone à utiliser (LUMEN_TELEPHONE : son numéro de série, s'il y en a plusieurs), ou ce que l'utilisateur doit faire. */
async function trouver(): Promise<{ adb: string; tel: Appareil } | { erreur: string }> {
  const adb = adbInstalle()
  if (!adb) return { erreur: 'adb est introuvable : installez Android Studio (developer.android.com/studio), qui le contient.' }
  const voulu = process.env.LUMEN_TELEPHONE
  if (voulu) return { adb, tel: { serie: voulu, etat: 'device', modele: voulu } }
  const r = await exec(adb, ['devices', '-l'], { timeout: 25_000 })
  if (r.code !== 0) return { erreur: `adb ne répond pas : ${r.out.trim().slice(0, 300)}` }
  const liste = appareilsUsb(r.out)
  const prets = liste.filter((a) => a.etat === 'device')
  if (prets.length === 1) return { adb, tel: prets[0] }
  if (prets.length > 1) return { erreur: `Plusieurs téléphones branchés (${prets.map((a) => a.modele || a.serie).join(', ')}) : débranchez ceux qui ne servent pas.` }
  if (liste.some((a) => a.etat === 'unauthorized' || a.etat === 'authorizing'))
    return { erreur: "Le téléphone est branché mais n'a pas encore autorisé cet ordinateur : l'utilisateur doit le déverrouiller et accepter « Autoriser le débogage USB ? »." }
  if (liste.length) return { erreur: `Téléphone branché mais indisponible (${liste[0].etat}) : débranchez puis rebranchez le câble.` }
  return { erreur: ACTIVER }
}

// ---------- Garde-fou ----------
/** La mémoire entière : « / », « /sdcard », « /storage/emulated/0/ », « "$EXTERNAL_STORAGE"/* »… (pas un dossier précis). */
const RACINE = String.raw`["']?(?:/storage(?:/emulated(?:/0)?|/self(?:/primary)?)?|/data(?:/media(?:/0)?)?|/mnt/sdcard|/sdcard|/|~|\$\{?(?:EXTERNAL_STORAGE|HOME)\}?)["']?/?["']?(?:\*|\.)?["']?`
const MOT = String.raw`[^\s;&|]+[ \t]+`
const RM_R = String.raw`\brm[ \t]+(?:-${MOT})*-[^\s;&|]*[rR][^\s;&|]*[ \t]+`
const FIN = String.raw`(?=\s|$|[;&|)])`
const TOUT = 'supprimerait tous les fichiers du téléphone'
const TOTAL: [RegExp, string][] = [
  [/MASTER_CLEAR|FACTORY_RESET|--wipe[_-]data|\bwipe-data\b/i, 'remettrait le téléphone à zéro'],
  [/\breboot[ \t]+(?:-p[ \t]+)?(?:bootloader|fastboot|recovery|edl|sideload|download)\b/i, 'redémarrerait le téléphone dans un mode de réparation'],
  [/\bmkfs\b|\bmke2fs\b|\bnewfs_msdos\b|\bof=\/dev\/block\b|>\s*\/dev\/block\b|\bsm[ \t]+(?:partition|format)\b/i, 'effacerait une mémoire entière'],
  [new RegExp(`${RM_R}(?:${MOT})*?${RACINE}${FIN}`), TOUT],
  [new RegExp(String.raw`\bfind[ \t]+${RACINE}[ \t]+(?![^;&|\n]*-(?:i?name|i?path|i?regex|size|[amc]time|[amc]min|newer|empty|maxdepth)\b)[^;&|\n]*(?:-delete\b|-exec[ \t]+rm\b)`), TOUT],
]
/** Ce que ferait de définitif une commande sur TOUT le téléphone, ou null. « cd /sdcard && rm -rf * » compris. */
export function effacementTotal(commande: string): string | null {
  for (const [re, quoi] of TOTAL) if (re.test(commande)) return quoi
  // Départ dans /sdcard : « rm -rf * » sans « cd » vers un dossier précis y viderait tout
  const ici = new RegExp(String.raw`${RM_R}["']?(?:\./)?(?:\*|\.)["']?${FIN}`).exec(commande)
  if (!ici) return null
  const cd = [...commande.slice(0, ici.index).matchAll(/(?:^|[;&|\n(]|\bthen|\bdo)\s*cd[ \t]+("[^"\n]*"|'[^'\n]*'|[^\s;&|]+)/g)].at(-1)?.[1]
  return !cd || new RegExp(`^${RACINE}$`).test(cd) ? TOUT : null
}

// ---------- Écran ----------
const decoder = (s: string) =>
  s
    .replace(/&#(\d+);/g, (_, n: string) => String.fromCodePoint(Number(n)))
    .replace(/&#x([0-9a-f]+);/gi, (_, n: string) => String.fromCodePoint(parseInt(n, 16)))
    .replace(/&quot;/g, '"').replace(/&apos;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')

/**
 * Éléments de l'écran (uiautomator) : texte, nature et centre (x, y) à toucher, dans l'ordre d'affichage. Un modèle qui ne
 * lit pas les images s'en sert pour toucher au bon endroit. Le contenu d'un champ « mot de passe » n'est jamais donné.
 */
export function elementsEcran(xml: string, max = 80): string[] {
  const vus = new Set<string>()
  const out: string[] = []
  for (const [, attrs] of xml.matchAll(/<node\s([^>]*?)\/?>/g)) {
    const a = (n: string) => decoder(new RegExp(`(?:^|\\s)${n}="([^"]*)"`).exec(attrs)?.[1] ?? '')
    const b = /\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]/.exec(a('bounds'))
    if (!b) continue
    const [x1, y1, x2, y2] = b.slice(1).map(Number)
    if (x2 <= x1 || y2 <= y1) continue
    const classe = a('class').split('.').pop() ?? ''
    const champ = /EditText|AutoComplete/.test(classe)
    const texte = a('password') === 'true' ? '(mot de passe masqué)' : (a('text') || a('content-desc') || (champ ? a('hint') : '')).replace(/\s+/g, ' ').trim()
    const id = a('resource-id').split('/').pop() ?? ''
    const touche = a('clickable') === 'true' || a('long-clickable') === 'true'
    if (!texte && !(touche && id) && !champ) continue
    const nature = [
      champ ? 'champ de saisie' : /Switch|CheckBox|RadioButton|ToggleButton/.test(classe) ? (a('checked') === 'true' ? 'case cochée' : 'case non cochée') : touche ? 'touchable' : '',
      a('selected') === 'true' ? 'sélectionné' : '',
      a('enabled') === 'false' ? 'désactivé' : '',
    ].filter(Boolean)
    const libelle = texte ? `« ${texte.length > 160 ? `${texte.slice(0, 160)}…` : texte} »` : `[${id || 'sans nom'}]`
    const ligne = `(${Math.round((x1 + x2) / 2)}, ${Math.round((y1 + y2) / 2)}) ${libelle}${nature.length ? ` — ${nature.join(', ')}` : ''}`
    if (vus.has(ligne)) continue
    vus.add(ligne)
    out.push(ligne)
  }
  return out.length > max ? [...out.slice(0, max), `… (${out.length - max} éléments de plus)`] : out
}

const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
const temporaire = () => path.join(os.tmpdir(), `lumen-telephone-${randomBytes(6).toString('hex')}`)

/** Capture réduite à 1200 px de haut (System.Drawing, sips ou ImageMagick) ; telle quelle si ce n'est pas possible. */
async function reduire(png: Buffer): Promise<Buffer> {
  if (png.length < 24 || png.readUInt32BE(20) <= 1200) return png
  const f = `${temporaire()}.png`
  const g = `${f}.reduit.png`
  try {
    await fs.writeFile(f, png, { mode: 0o600 })
    if (isWin) {
      const q = (s: string) => `'${s.replace(/'/g, "''")}'`
      const script = [
        'Add-Type -AssemblyName System.Drawing',
        `$i = [System.Drawing.Image]::FromFile(${q(f)})`,
        '$w = [int]($i.Width * 1200 / $i.Height); $o = New-Object System.Drawing.Bitmap $w, 1200',
        '$d = [System.Drawing.Graphics]::FromImage($o); $d.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic',
        `$d.DrawImage($i, 0, 0, $w, 1200); $o.Save(${q(g)}, [System.Drawing.Imaging.ImageFormat]::Png); $i.Dispose()`,
      ].join('; ')
      await exec('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], { timeout: 20_000 })
    } else if (process.platform === 'darwin') await exec('sips', ['-Z', '1200', f, '--out', g], { timeout: 20_000 })
    else await exec('convert', [f, '-resize', 'x1200', g], { timeout: 20_000 })
    const petit = await fs.readFile(g).catch(() => null)
    return petit?.subarray(0, 8).equals(PNG) ? petit : png
  } finally {
    await fs.rm(f, { force: true }).catch(() => {})
    await fs.rm(g, { force: true }).catch(() => {})
  }
}

// ---------- Outils ----------
/** Chemin sur le téléphone : relatif à /sdcard (« ~ » aussi). */
export function cheminTelephone(p: string): string {
  const x = p.trim().replace(/^["']|["']$/g, '').replace(/\\/g, '/')
  if (!x || x === '~' || x === '.') return '/sdcard'
  return path.posix.normalize(x.startsWith('~/') ? `/sdcard/${x.slice(2)}` : x.startsWith('/') ? x : `/sdcard/${x}`)
}

const refus = (quoi: string): ToolResult => ({
  ok: false,
  output: `Refusé par Lumen : ceci ${quoi}. Vise un dossier ou des fichiers précis. Une remise à zéro se fait par l'utilisateur, dans les Paramètres du téléphone.`,
})
const debranche = (out: string) => /device '.*' not found|no devices\/emulators|device offline|error: closed/i.test(out)
const erreurAdb = (out: string, sinon: string) => out.trim().split('\n').slice(-3).join('\n').slice(0, 500) || sinon
const SORTIE = { enregistrer: (x: string) => enregistrerSortie(x), outil: 'read_file' as const, shell: isWin ? ('powershell' as const) : ('posix' as const) }

type Options = { timeout?: number; maxText?: number }
type Tele = { nom: string; adb: (args: string[], o?: Options) => ReturnType<typeof exec>; sh: (cmd: string, o?: Options) => ReturnType<typeof exec> }
const estScript = (p: string, contenu: string) => /\.sh\s*$/i.test(p) || contenu.startsWith('#!')

export async function phoneTool(name: string, a: Record<string, unknown>, cwd: string): Promise<ToolResult> {
  const str = (k: string) => (typeof a[k] === 'string' ? (a[k] as string) : '')
  const commande = str('command').trim().replace(/^adb\s+(?:-s\s+\S+\s+)?shell\s+/, '')
  // Le garde-fou répond avant même de chercher le téléphone
  if (name === 'phone_run') {
    if (!commande) return { ok: false, output: 'Paramètre « command » manquant.' }
    const total = effacementTotal(commande)
    if (total) return refus(total)
  }
  if (name === 'phone_file') {
    if (!str('path')) return { ok: false, output: 'Paramètre « path » manquant (chemin sur le téléphone, ex. « Lumen/script.sh »).' }
    const total = str('action') === 'write' && estScript(str('path'), str('content')) ? effacementTotal(str('content')) : null
    if (total) return refus(total)
  }
  const t = await trouver()
  if ('erreur' in t) return { ok: false, output: t.erreur }
  const { adb, tel } = t
  const tele: Tele = {
    nom: tel.modele || 'téléphone',
    adb: (args, o) => exec(adb, ['-s', tel.serie, ...args], o),
    sh: (cmd, o) => exec(adb, ['-s', tel.serie, 'shell', '-T', cmd], o),
  }
  if (name === 'phone_run') return lancer(tele, commande, Number(a.timeout))
  if (name === 'phone_screen') return ecran(tele)
  return fichier(tele, str('action'), cheminTelephone(str('path')), a, cwd)
}

async function lancer(tele: Tele, commande: string, delai: number): Promise<ToolResult> {
  const s = Math.min(300, Math.max(1, delai || 60))
  const r = await tele.sh(`cd /sdcard\n${commande}`, { timeout: s * 1000, maxText: 1_000_000 })
  const note = r.timedOut ? `\n[arrêtée : plus de ${s} s]` : debranche(r.out) ? '\n[téléphone débranché ?]' : ''
  return { ok: r.code === 0, ...(await sortiePourOutil(r.out, { ...SORTIE, pied: `${note}\n[${tele.nom} · code de sortie : ${r.timedOut ? 124 : r.code}]` })) }
}

async function ecran(tele: Tele): Promise<ToolResult> {
  const f = `/data/local/tmp/lumen-ecran-${randomBytes(4).toString('hex')}.xml`
  const etat = await tele.sh(
    `dumpsys power 2>/dev/null | grep mWakefulness=; dumpsys window 2>/dev/null | grep -E 'mCurrentFocus|isKeyguardShowing|mDreamingLockscreen'; wm size; uiautomator dump ${f} >/dev/null 2>&1; cat ${f} 2>/dev/null; rm -f ${f}`,
    { timeout: 40_000, maxText: 4_000_000 },
  )
  if (debranche(etat.out)) return { ok: false, output: "Téléphone débranché pendant la lecture de l'écran : vérifiez le câble." }
  const texte = etat.stdout.toString('utf8')
  const c = await tele.adb(['exec-out', 'screencap', '-p'], { timeout: 30_000, maxText: 1000 })
  const debut = c.stdout.indexOf(PNG)
  const image = debut >= 0 ? `data:image/png;base64,${(await reduire(c.stdout.subarray(debut))).toString('base64')}` : undefined
  const eteint = /mWakefulness=(?:Asleep|Dozing|Dreaming)/.test(texte) // « mWakefulness=1 », plus loin, ne compte pas
  const verrou = /isKeyguardShowing=true|mDreamingLockscreen=true/.test(texte)
  const taille = /(?:Override|Physical) size: (\d+)x(\d+)(?![\s\S]*Override size)/.exec(texte)
  const elements = elementsEcran(texte.includes('<hierarchy') ? texte.slice(texte.indexOf('<hierarchy')) : '')
  const lignes = [
    `Écran de ${tele.nom}${taille ? ` (${taille[1]} × ${taille[2]})` : ''} : ${eteint ? "éteint (pour l'allumer : input keyevent 224)" : 'allumé'}${verrou ? ", verrouillé (c'est à l'utilisateur de le déverrouiller)" : ''}`,
    `Au premier plan : ${/mCurrentFocus=Window\{\S+ \S+ ([^}\s]+)/.exec(texte)?.[1] ?? 'inconnu'}`,
    elements.length ? `Éléments (centre x, y en pixels du téléphone, pour « input tap x y ») :\n${elements.join('\n')}` : 'Aucun élément lisible (écran éteint, jeu, vidéo ou page protégée).',
    ...(image ? [] : ['Capture impossible (application protégée ?).']),
  ]
  return { ok: !!image || elements.length > 0, output: lignes.join('\n'), ...(image ? { image } : {}) }
}

async function fichier(tele: Tele, action: string, p: string, a: Record<string, unknown>, cwd: string): Promise<ToolResult> {
  const pc = typeof a.pc_path === 'string' ? a.pc_path.trim() : ''
  const surPc = (x: string) => path.resolve(cwd, x === '~' || /^~[\\/]/.test(x) ? path.join(os.homedir(), x.slice(1)) : x)
  const teste = async (option: 'd' | 'e', x: string) => (await tele.sh(`[ -${option} ${shq(x)} ]`, { timeout: 15_000 })).code === 0

  if (action === 'read') {
    const q = shq(p)
    const r = await tele.sh(`if [ -d ${q} ]; then ls -la ${q}/; exit 3; fi; [ -f ${q} ] || exit 2; wc -c < ${q} && head -c ${LECTURE_MAX} ${q}`, { timeout: 60_000, maxText: 400_000 })
    if (r.code === 3) {
      const d = await sortiePourOutil(r.out, SORTIE)
      return { ok: true, output: `${p} est un dossier :\n${d.output}`, ...(d.complet ? { complet: `${p} est un dossier :\n${d.complet}` } : {}) }
    }
    if (r.code === 2) return { ok: false, output: `Fichier introuvable sur le téléphone : ${p}` }
    if (r.code !== 0) return { ok: false, output: erreurAdb(r.out, `Lecture impossible : ${p}`) }
    const nl = r.stdout.indexOf(10)
    const buf = r.stdout.subarray(nl + 1)
    return lectureFichier(buf, a, p, {
      taille: Number(r.stdout.subarray(0, nl).toString().trim()) || buf.length,
      decoder: (b) => (b.includes(0) ? null : b.toString('utf8')),
      binaire: `${p} est un fichier binaire (photo, vidéo…) : copie-le sur l'ordinateur avec l'action « to_pc ».`,
    })
  }

  if (action === 'write' || action === 'to_phone') {
    const ecrire = action === 'write'
    if (ecrire && typeof a.content !== 'string') return { ok: false, output: 'Paramètre « content » manquant.' }
    if (!ecrire && !pc) return { ok: false, output: "Paramètre « pc_path » manquant (fichier ou dossier de l'ordinateur à copier)." }
    const source = ecrire ? temporaire() : surPc(pc)
    if (!ecrire && !existsSync(source)) return { ok: false, output: `Introuvable sur l'ordinateur : ${source}` }
    // Dossier du téléphone : copie à l'intérieur ; write ne remplace jamais un dossier
    const dossier = await teste('d', p)
    if (ecrire && dossier) return { ok: false, output: `${p} est un dossier : donne le nom du fichier à écrire.` }
    const cible = dossier ? path.posix.join(p, path.basename(source)) : p
    const avant = await teste('e', cible)
    const m = await tele.sh(`mkdir -p ${shq(path.posix.dirname(cible))}`, { timeout: 15_000 })
    if (m.code !== 0) return { ok: false, output: erreurAdb(m.out, `Dossier impossible à créer : ${path.posix.dirname(cible)}`) }
    try {
      if (ecrire) await fs.writeFile(source, a.content as string, { mode: 0o600 })
      const r = await tele.adb(['push', source, cible], { timeout: 1_800_000 })
      if (r.code !== 0) return { ok: false, output: erreurAdb(r.out, 'Copie impossible.') }
    } finally {
      if (ecrire) await fs.rm(source, { force: true }).catch(() => {})
    }
    const octets = ecrire ? ` (${Buffer.byteLength(a.content as string)} octets)` : ''
    const aide = ecrire && estScript(cible, '') ? `\nPour le lancer : phone_run « sh ${shq(cible)} ».` : ''
    return { ok: true, output: `${avant ? 'Remplacé' : ecrire ? 'Créé' : 'Copié'} sur le téléphone : ${cible}${octets}${aide}` }
  }

  if (action === 'to_pc') {
    if (!(await teste('e', p))) return { ok: false, output: `Introuvable sur le téléphone : ${p}` }
    let dest = surPc(pc || path.posix.basename(p))
    if (await fs.stat(dest).then((s) => s.isDirectory(), () => false)) dest = path.join(dest, path.posix.basename(p))
    if (existsSync(dest)) return { ok: false, output: `Existe déjà sur l'ordinateur, rien n'est remplacé : ${dest}. Donne un autre nom dans « pc_path ».` }
    await fs.mkdir(path.dirname(dest), { recursive: true })
    const r = await tele.adb(['pull', '-a', p, dest], { timeout: 1_800_000 })
    return r.code === 0 ? { ok: true, output: `Copié sur l'ordinateur : ${dest}` } : { ok: false, output: erreurAdb(r.out, 'Copie impossible.') }
  }
  return { ok: false, output: `Action inconnue : « ${action || '(vide)'} ». Actions : read, write, to_phone, to_pc.` }
}
