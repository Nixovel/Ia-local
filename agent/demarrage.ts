// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * « Démarrer Lumen avec Windows » (Réglages → Accès depuis le téléphone), COUPÉ PAR DÉFAUT : un raccourci « Lumen »
 * dans le dossier Démarrage de l'utilisateur (shell:startup, sans droits d'administrateur) lance l'application de
 * bureau sans fenêtre (Lumen.exe --arriere-plan, bureau/windows/Lumen.cs) à l'ouverture de la session : le serveur de
 * Lumen, et avec lui l'accès distant s'il est activé, revient tout seul après un redémarrage de l'ordinateur.
 * Couper l'option retire le raccourci, et aussi la valeur « Lumen » de HKCU\…\Run que pose la case « Démarrer avec
 * Windows » du menu de l'icône près de l'horloge : c'est la même option, active si l'un des deux existe.
 *
 * Il faut que la session Windows s'ouvre : après une coupure de courant, l'ordinateur attend sur l'écran de connexion
 * (voir docs/pc-distant.md). Windows seulement.
 *
 * Essais : LUMEN_DOSSIER_DEMARRAGE remplace le dossier Démarrage ; le registre n'est alors ni lu ni modifié.
 * LUMEN_HOME : dossier de Lumen.exe (%LOCALAPPDATA%\Lumen par défaut), comme pour install.ps1.
 */
import { execFile } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { powershell, system32 } from './veille'

const WINDOWS = process.platform === 'win32'
const NOM = 'Lumen.lnk'
const CLE_RUN = 'HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run'
const VALEUR_RUN = 'Lumen'
/** Dossier de l'application (package.json) : Lumen.exe est d'ordinaire juste au-dessus (%LOCALAPPDATA%\Lumen\app). */
const RACINE_APP = fileURLToPath(new URL('..', import.meta.url))

export type Demarrage = {
  /** Option proposée sur ce système (Windows). */
  pris: boolean
  /** Lumen démarre avec Windows : le raccourci, ou la valeur Run de la case du menu de l'icône. */
  actif: boolean
  raccourci: boolean
  registre: boolean
  /** Lumen.exe (l'application de bureau, que lance le raccourci), s'il est trouvé. */
  bureau: string | null
  /** Ce serveur a été lancé par Lumen.exe : relancé par lui s'il s'arrête de lui-même pendant l'accès distant. */
  lanceParBureau: boolean
}

const essai = () => !!process.env.LUMEN_DOSSIER_DEMARRAGE

/** Lumen.exe : celui qui a lancé ce serveur (LUMEN_BUREAU), sinon celui du dossier de Lumen. */
export function trouverBureau(): string | null {
  const candidats: string[] = []
  if (process.env.LUMEN_BUREAU) candidats.push(process.env.LUMEN_BUREAU)
  if (process.env.LUMEN_HOME) candidats.push(path.join(process.env.LUMEN_HOME, 'Lumen.exe'))
  else if (process.env.LOCALAPPDATA) candidats.push(path.join(process.env.LOCALAPPDATA, 'Lumen', 'Lumen.exe'))
  candidats.push(path.join(RACINE_APP, '..', 'Lumen.exe'))
  return candidats.find((c) => /\.exe$/i.test(c) && existsSync(c)) ?? null
}

function executer(bin: string, args: string[], env: Record<string, string> = {}, delai = 20_000): Promise<{ code: number; sortie: string }> {
  return new Promise((resolve) =>
    execFile(bin, args, { timeout: delai, windowsHide: true, env: { ...process.env, ...env } }, (e, sortie) =>
      resolve({ code: e ? (typeof e.code === 'number' ? e.code : -1) : 0, sortie: String(sortie ?? '') }),
    ),
  )
}

/** Dossier Démarrage de l'utilisateur, demandé une fois à Windows (il peut être redirigé), sinon celui d'APPDATA. */
let dossierEnCache: Promise<string> | null = null
function dossierDemarrage(): Promise<string> {
  const impose = process.env.LUMEN_DOSSIER_DEMARRAGE
  if (impose) return Promise.resolve(path.resolve(impose))
  const repli = path.join(process.env.APPDATA ?? '', 'Microsoft', 'Windows', 'Start Menu', 'Programs', 'Startup')
  dossierEnCache ??= (async () => {
    const ps = powershell("[Console]::Out.WriteLine([Environment]::GetFolderPath('Startup'))")
    const r = await executer(ps.bin, ps.args, {}, 15_000)
    const d = r.sortie.trim()
    return r.code === 0 && path.isAbsolute(d) ? d : repli
  })()
  return dossierEnCache
}

/** Valeur « Lumen » de HKCU\…\Run posée par Lumen.exe (« "…\Lumen.exe" --arriere-plan »), lue au plus toutes les 30 s. */
let registreEnCache: { quand: number; p: Promise<boolean> } | null = null
function registre(): Promise<boolean> {
  if (!WINDOWS || essai()) return Promise.resolve(false)
  if (!registreEnCache || Date.now() - registreEnCache.quand > 30_000) {
    registreEnCache = {
      quand: Date.now(),
      p: executer(path.join(system32(), 'reg.exe'), ['query', CLE_RUN, '/v', VALEUR_RUN], {}, 5000).then(
        (r) => r.code === 0 && /^\s*Lumen\s+REG_(?:EXPAND_)?SZ\s+.*Lumen\.exe"?\s+--arri.re-plan\s*$/im.test(r.sortie),
      ),
    }
  }
  return registreEnCache.p
}

export async function etatDemarrage(): Promise<Demarrage> {
  const bureau = WINDOWS ? trouverBureau() : null
  const lanceParBureau = WINDOWS && !!process.env.LUMEN_BUREAU
  if (!WINDOWS) return { pris: false, actif: false, raccourci: false, registre: false, bureau, lanceParBureau }
  const [dossier, reg] = await Promise.all([dossierDemarrage(), registre()])
  const raccourci = existsSync(path.join(dossier, NOM))
  return { pris: true, actif: raccourci || reg, raccourci, registre: reg, bureau, lanceParBureau }
}

// Écrit le raccourci (objet WScript.Shell de Windows) ; chemins passés par l'environnement
const SCRIPT_RACCOURCI = `$ErrorActionPreference = 'Stop'
try {
  $l = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LUMEN_LNK)
  $l.TargetPath = $env:LUMEN_CIBLE
  $l.Arguments = '--arriere-plan'
  $l.WorkingDirectory = $env:LUMEN_TRAVAIL
  $l.WindowStyle = 7
  if ($env:LUMEN_ICONE) { $l.IconLocation = $env:LUMEN_ICONE + ',0' }
  $l.Description = 'Lumen : serveur au démarrage de Windows (Réglages, Accès depuis le téléphone)'
  $l.Save()
  [Console]::Out.WriteLine('ok')
} catch { [Console]::Out.WriteLine('erreur ' + $_.Exception.Message); exit 2 }
`

const erreur = (message: string, statut: number) => Object.assign(new Error(message), { statut })

/** Active (raccourci écrit) ou coupe (raccourci et valeur Run retirés) le démarrage de Lumen avec Windows. */
export async function reglerDemarrage(actif: boolean): Promise<Demarrage> {
  if (!WINDOWS) throw erreur('Démarrer Lumen avec le système : sous Windows seulement.', 400)
  const dossier = await dossierDemarrage()
  const lnk = path.join(dossier, NOM)
  if (actif) {
    const bureau = trouverBureau()
    if (!bureau) {
      throw erreur(
        'L’application de bureau de Lumen (Lumen.exe) est introuvable : c’est elle que Windows lance au démarrage, sans fenêtre. Relancez l’installation (« lumen update » dans un terminal), puis réessayez.',
        409,
      )
    }
    await fs.mkdir(dossier, { recursive: true })
    const icone = path.join(path.dirname(bureau), 'Lumen.ico')
    const ps = powershell(SCRIPT_RACCOURCI)
    const r = await executer(ps.bin, ps.args, {
      LUMEN_LNK: lnk,
      LUMEN_CIBLE: bureau,
      LUMEN_TRAVAIL: path.dirname(bureau),
      LUMEN_ICONE: existsSync(icone) ? icone : bureau,
    })
    if (!/^ok\s*$/m.test(r.sortie) || !existsSync(lnk)) {
      const m = /^erreur (.*)$/m.exec(r.sortie)?.[1]?.trim()
      throw erreur(`Le raccourci de démarrage n’a pas pu être créé${m ? ` : ${m}` : ''}.`, 500)
    }
  } else {
    await fs.rm(lnk, { force: true })
    // La case du menu de l'icône (ancienne façon, même option) : retirée aussi, si c'est bien celle de Lumen.exe
    if (await registre()) {
      await executer(path.join(system32(), 'reg.exe'), ['delete', CLE_RUN, '/v', VALEUR_RUN, '/f'], {}, 5000)
    }
  }
  registreEnCache = null
  return etatDemarrage()
}
