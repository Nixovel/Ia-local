// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Garder l'ordinateur éveillé tant que l'accès distant est ouvert (agent/distant.ts) : sinon il s'endort au bout de sa
 * durée d'inactivité, et le téléphone ou le Mac ne le joignent plus. Sans droits d'administrateur et sans toucher aux
 * réglages d'alimentation : une demande « système requis » tenue par un petit processus que Lumen suit, rendue dès que
 * l'accès se ferme, ou dès que Lumen s'arrête, même brutalement (le processus s'arrête avec lui) :
 *  - Windows : powershell.exe appelle SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED), puis attend la fin de
 *    son entrée standard, un tube vers Lumen : Lumen le ferme pour rendre la demande, Windows le ferme si Lumen meurt.
 *    La demande disparaît avec le processus. Visible dans « powercfg /requests » (rubrique SYSTEM : powershell.exe ;
 *    commande réservée à l'administrateur), ou sans droits par CallNtPowerInformation(SystemExecutionState) ;
 *  - macOS : caffeinate -i -w <pid de Lumen> (comme install.sh pendant un téléchargement), qui s'arrête avec Lumen.
 * Seule la veille d'inactivité est empêchée : l'écran s'éteint toujours, et l'ordinateur s'endort quand on le demande
 * (menu Démarrer, bouton, capot fermé). Ailleurs (Linux) : rien, l'état le dit.
 */
import { spawn, type ChildProcess } from 'node:child_process'
import path from 'node:path'

export type Veille = {
  /** Lumen veut garder l'ordinateur éveillé (accès distant ouvert et option active). */
  voulu: boolean
  etat: 'libre' | 'demarrage' | 'tenu' | 'erreur' | 'indisponible'
  erreur: string | null
  /** Depuis quand la demande est tenue (ISO), sinon null. */
  depuis: string | null
}

type Garde = Veille & { proc: ChildProcess | null; reprise: ReturnType<typeof setTimeout> | null; echecs: number }

// Partagé entre les rechargements de Vite (agent/*.ts modifié) : jamais deux processus pour la même demande
const G = ((globalThis as Record<string, unknown>).__lumenVeille ??= {
  voulu: false,
  etat: 'libre',
  erreur: null,
  depuis: null,
  proc: null,
  reprise: null,
  echecs: 0,
}) as Garde

// Windows PowerShell 5.1 (livré avec Windows 10 et 11). Les erreurs sont écrites sur la sortie standard, en clair (celles
// de PowerShell sur stderr arrivent parfois en CLIXML). ES_CONTINUOUS | ES_SYSTEM_REQUIRED = 0x80000001, écrit en
// décimal : le littéral 0x80000001 serait un entier négatif pour PowerShell.
const SCRIPT_WINDOWS = `$ErrorActionPreference = 'Stop'
try {
  Add-Type -Namespace LumenVeille -Name Natif -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint etat);'
} catch { [Console]::Out.WriteLine('erreur ' + $_.Exception.Message); exit 2 }
if ([LumenVeille.Natif]::SetThreadExecutionState([uint32]2147483649) -eq 0) { [Console]::Out.WriteLine('refus'); exit 3 }
[Console]::Out.WriteLine('tenu')
[void][Console]::In.ReadToEnd()
[void][LumenVeille.Natif]::SetThreadExecutionState([uint32]2147483648)
`

/** Dossier System32 de Windows. */
export const system32 = () => path.join(process.env.SystemRoot || process.env.windir || 'C:\\Windows', 'System32')

/**
 * Windows PowerShell 5.1 par son chemin complet (jamais un « powershell.exe » trouvé ailleurs dans le PATH), avec un
 * script encodé (UTF-16LE, base64) : aucun guillemet à faire passer par la ligne de commande de Windows. Les valeurs
 * (chemins) passent par l'environnement du processus, jamais dans le texte du script.
 */
export function powershell(script: string): { bin: string; args: string[] } {
  const bin = path.join(system32(), 'WindowsPowerShell', 'v1.0', 'powershell.exe')
  return { bin, args: ['-NoLogo', '-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(script, 'utf16le').toString('base64')] }
}

function commande(): { bin: string; args: string[] } | null {
  if (process.platform === 'win32') return powershell(SCRIPT_WINDOWS)
  // -i : pas de veille d'inactivité ; -w : s'arrête avec Lumen
  if (process.platform === 'darwin') return { bin: '/usr/bin/caffeinate', args: ['-i', '-w', String(process.pid)] }
  return null
}

const nettoyer = (s: string) =>
  s
    .replace(/#< CLIXML|<[^>]+>/g, ' ')
    .replace(/_x000D__x000A_/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 300)

function lancer(): void {
  if (G.proc || !G.voulu) return
  const c = commande()
  if (!c) {
    Object.assign(G, { etat: 'indisponible', erreur: 'Non pris en charge sur ce système : réglez vous-même la mise en veille sur « jamais ».' })
    return
  }
  Object.assign(G, { etat: 'demarrage', erreur: null, depuis: null })
  let p: ChildProcess
  try {
    p = spawn(c.bin, c.args, { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true })
  } catch (e) {
    return fin(null, `Le processus qui empêche la veille ne démarre pas : ${(e as Error).message}`)
  }
  G.proc = p
  let sortie = ''
  let erreurs = ''
  const tenu = () => {
    if (G.proc !== p) return
    Object.assign(G, { etat: 'tenu', erreur: null, depuis: new Date().toISOString(), echecs: 0 })
  }
  p.stdout?.on('data', (morceau: Buffer) => {
    sortie = (sortie + morceau.toString('utf8')).slice(-4000)
    if (/^tenu\s*$/m.test(sortie)) tenu()
  })
  p.stderr?.on('data', (morceau: Buffer) => void (erreurs = (erreurs + morceau.toString('utf8')).slice(-4000)))
  p.stdin?.on('error', () => undefined) // processus déjà arrêté : tube fermé
  // caffeinate n'écrit rien : tenu dès qu'il tourne
  if (process.platform === 'darwin') p.once('spawn', tenu)
  p.on('error', (e) => fin(p, `Le processus qui empêche la veille ne démarre pas : ${e.message}`))
  p.on('exit', (code) => {
    const m = /^(?:erreur (.*)|(refus))\s*$/m.exec(sortie)
    const raison = m?.[2] ? 'Windows refuse la demande.' : m?.[1] ? nettoyer(m[1]) : nettoyer(erreurs) || `arrêté (code ${code ?? '?'})`
    fin(p, `Le processus qui empêche la veille s’est arrêté : ${raison}`)
  })
  // Ne retient pas Lumen à sa sortie : le tube se ferme alors, et le processus avec lui
  p.unref()
  for (const s of [p.stdin, p.stdout, p.stderr]) (s as unknown as { unref?: () => void } | null)?.unref?.()
}

/** Le processus s'est arrêté (ou n'a pas démarré) : de lui-même, il est relancé plus tard tant que Lumen le veut. */
function fin(p: ChildProcess | null, message: string): void {
  if (p && G.proc !== p) return // déjà remplacé, ou rendu exprès
  G.proc = null
  G.depuis = null
  if (!G.voulu) return void Object.assign(G, { etat: 'libre', erreur: null })
  G.echecs++
  Object.assign(G, { etat: 'erreur', erreur: message })
  // 15 s, 30 s, 1 min, 2 min, puis toutes les 4 min
  const delai = 15_000 * 2 ** Math.min(G.echecs - 1, 4)
  if (G.reprise) clearTimeout(G.reprise)
  G.reprise = setTimeout(() => {
    G.reprise = null
    lancer()
  }, delai)
  G.reprise.unref?.()
}

function relacher(p: ChildProcess): void {
  // Windows : fin de l'entrée standard, le script rend la demande et s'arrête ; macOS : caffeinate arrêté
  p.stdin?.end()
  if (process.platform !== 'win32') p.kill()
  const force = setTimeout(() => {
    if (p.exitCode === null && p.signalCode === null) p.kill()
  }, 3000)
  force.unref?.()
  p.once('exit', () => clearTimeout(force))
}

/** Garde l'ordinateur éveillé (true) ou le laisse suivre ses réglages d'alimentation (false). Sans effet si rien ne change. */
export function garderEveille(voulu: boolean): void {
  G.voulu = voulu
  if (voulu) {
    if (!G.proc && !G.reprise) lancer()
    return
  }
  if (G.reprise) clearTimeout(G.reprise)
  G.reprise = null
  const p = G.proc
  Object.assign(G, { proc: null, etat: 'libre', erreur: null, depuis: null, echecs: 0 })
  if (p) relacher(p)
}

export function etatVeille(): Veille {
  return { voulu: G.voulu, etat: G.etat, erreur: G.erreur, depuis: G.depuis }
}
