// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le téléphone agit sur cet ordinateur (routes /v1/pc/… de agent/distant.ts) :
 *
 *   POST /v1/pc/outil {"nom", "arguments", "dossier"?} → {ok, output, dossier?} : un outil du mode Agent exécuté ICI
 *        (agent/bridge.ts, OUTILS_APPAREIL : commandes PowerShell, écrire, modifier et lire des fichiers, dossier de
 *        travail, ouvrir, VPN de Lumen). SEULEMENT pour un appareil qui a la permission « pc » (coupée par défaut,
 *        donnée sur ce PC : Réglages → Accès depuis le téléphone). Le téléphone fait accepter à l'utilisateur chaque
 *        action qui change quelque chose avant de l'envoyer (mobile/src/outils.ts) ; ce PC, lui, refuse sans permission.
 *   POST /v1/pc/fichier {"id", "nom", "total", "debut", "donnees"} → {recu, total, chemin?} : un fichier du téléphone
 *        (photo, APK, archive… tout type), envoyé par morceaux en base64 ; « debut » = octets que le PC a déjà (reprise
 *        après une coupure : réponse 409 avec {recu}). Rangé à la fin dans Téléchargements\Lumen (nom gardé, jamais
 *        écrasé, jamais exécuté ni ouvert). Tout appareil jumelé : recevoir un fichier n'agit pas sur le PC.
 *
 * Chaque action est notée dans ~/.lumen/distant/actions.jsonl (date, appareil, adresse, outil, arguments abrégés).
 */
import { existsSync, promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { ETAT_DIR } from './bibliotheque'
import { OUTILS_APPAREIL, outilAppareil } from './bridge'

type Obj = Record<string, unknown>
export type AppareilPc = { id: string; nom: string; pc: boolean; ip: string }
export type Reponse = { statut: number; donnees: Obj }

const DOSSIER = path.join(ETAT_DIR, 'distant')
const F_ACTIONS = path.join(DOSSIER, 'actions.jsonl')
const PARTIELS = path.join(DOSSIER, 'recus')
/** Où arrivent les fichiers du téléphone : le dossier Téléchargements de l'utilisateur, sous-dossier Lumen. */
export const DOSSIER_RECUS = path.join(os.homedir(), 'Downloads', 'Lumen')
/** Un fichier : 8 Gio au plus (une vidéo longue, un APK, une archive) ; un morceau : 24 Mio au plus (avant base64). */
const MAX_FICHIER = 8 * 1024 ** 3
const MAX_MORCEAU = 24 * 1024 ** 2
/** Place laissée libre sur le disque après réception. */
const MARGE_DISQUE = 2 * 1024 ** 3

export const SANS_PERMISSION_PC =
  'Ce téléphone n’a pas la permission d’agir sur l’ordinateur (commandes, fichiers, VPN) : elle se donne sur le PC lui-même (Lumen → Réglages → Accès depuis le téléphone, « Agir sur ce PC » sous le nom du téléphone).'

async function noter(a: AppareilPc, action: string, detail: Obj) {
  try {
    await fs.mkdir(DOSSIER, { recursive: true, mode: 0o700 })
    const ligne = { t: new Date().toISOString(), appareil: a.id, nom: a.nom, ip: a.ip, action, ...detail }
    await fs.appendFile(F_ACTIONS, `${JSON.stringify(ligne)}\n`, { mode: 0o600 })
  } catch {
    /* journal facultatif */
  }
}

/** Arguments abrégés pour le journal : les contenus de fichiers n'y sont pas recopiés, seulement leur taille. */
function abreger(args: Obj): Obj {
  const out: Obj = {}
  for (const [k, v] of Object.entries(args)) {
    if (typeof v === 'string') out[k] = k === 'content' || k === 'new_string' || k === 'old_string' ? `(${Buffer.byteLength(v)} octets)` : v.slice(0, 300)
    else out[k] = v
  }
  return out
}

/** POST /v1/pc/outil */
export async function outilDistant(a: AppareilPc, b: Obj): Promise<Reponse> {
  if (!a.pc) return { statut: 403, donnees: { error: SANS_PERMISSION_PC, permission: 'pc' } }
  const nom = typeof b.nom === 'string' ? b.nom : ''
  if (!OUTILS_APPAREIL.has(nom)) return { statut: 400, donnees: { error: `Outil inconnu ou interdit à distance : « ${nom.slice(0, 40)} ».` } }
  const args = b.arguments && typeof b.arguments === 'object' && !Array.isArray(b.arguments) ? (b.arguments as Obj) : {}
  const dossier = typeof b.dossier === 'string' && b.dossier.length < 1000 ? b.dossier : ''
  await noter(a, nom, { arguments: abreger(args), dossier })
  const r = await outilAppareil(nom, args, dossier)
  return { statut: 200, donnees: { ok: r.ok, output: r.output, ...(r.cwd ? { dossier: r.cwd } : {}) } }
}

// ---------- fichiers reçus

/** Nom sûr sous Windows comme ailleurs : sans dossier, sans caractère interdit, sans nom réservé (CON, NUL…). */
export function nomSur(nom: unknown): string {
  let n = path.basename(String(nom ?? '').replace(/\\/g, '/'))
  n = n.replace(/[<>:"/\\|?*\u0000-\u001f]/g, '_').replace(/[. ]+$/, '').trim().slice(0, 180)
  if (!n || /^\.+$/.test(n)) n = 'fichier'
  if (/^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i.test(n)) n = `_${n}`
  return n
}

/** Chemin libre : « photo.jpg », sinon « photo (2).jpg », « photo (3).jpg »… */
async function cheminLibre(dossier: string, nom: string): Promise<string> {
  const ext = path.extname(nom)
  const base = nom.slice(0, nom.length - ext.length)
  for (let i = 1; i < 10_000; i++) {
    const p = path.join(dossier, i === 1 ? nom : `${base} (${i})${ext}`)
    if (!existsSync(p)) return p
  }
  return path.join(dossier, `${base} (${Date.now()})${ext}`)
}

const enCours = new Set<string>()

async function placeLibre(dossier: string): Promise<number> {
  try {
    const s = await fs.statfs(dossier)
    return Number(s.bavail) * Number(s.bsize)
  } catch {
    return Number.POSITIVE_INFINITY
  }
}

/** Morceaux abandonnés depuis plus d'une semaine : effacés. */
async function nettoyer() {
  const noms = await fs.readdir(PARTIELS).catch(() => [] as string[])
  const limite = Date.now() - 7 * 24 * 3600_000
  for (const n of noms) {
    const p = path.join(PARTIELS, n)
    const st = await fs.stat(p).catch(() => null)
    if (st && st.mtimeMs < limite) await fs.rm(p, { force: true }).catch(() => undefined)
  }
}

/** POST /v1/pc/fichier : un morceau ; le dernier range le fichier dans DOSSIER_RECUS. */
export async function morceauRecu(a: AppareilPc, b: Obj): Promise<Reponse> {
  const id = typeof b.id === 'string' && /^[A-Za-z0-9_-]{8,64}$/.test(b.id) ? b.id : ''
  const total = Number(b.total)
  const debut = Number(b.debut)
  if (!id) return { statut: 400, donnees: { error: 'Identifiant d’envoi invalide.' } }
  if (!Number.isSafeInteger(total) || total < 0 || total > MAX_FICHIER) return { statut: 400, donnees: { error: 'Fichier trop gros (8 Go au plus).' } }
  if (!Number.isSafeInteger(debut) || debut < 0 || debut > total) return { statut: 400, donnees: { error: 'Position invalide.' } }
  const donnees = typeof b.donnees === 'string' ? Buffer.from(b.donnees, 'base64') : Buffer.alloc(0)
  if (donnees.length > MAX_MORCEAU) return { statut: 413, donnees: { error: 'Morceau trop gros.' } }
  if (debut + donnees.length > total) return { statut: 400, donnees: { error: 'Le morceau dépasse la taille annoncée.' } }
  const cle = `${a.id.slice(0, 16)}-${id}`
  if (enCours.has(cle)) return { statut: 409, donnees: { error: 'Un morceau de ce fichier est déjà en cours.', occupe: true } }
  enCours.add(cle)
  try {
    await fs.mkdir(PARTIELS, { recursive: true, mode: 0o700 })
    const partiel = path.join(PARTIELS, `${cle}.part`)
    const deja = await fs.stat(partiel).then((s) => s.size, () => 0)
    if (deja !== debut) return { statut: 409, donnees: { error: 'Reprise : le PC n’a pas ce début.', recu: deja, total } }
    if (debut === 0) {
      void nettoyer()
      await fs.mkdir(DOSSIER_RECUS, { recursive: true })
      if ((await placeLibre(DOSSIER_RECUS)) < total + MARGE_DISQUE)
        return { statut: 507, donnees: { error: 'Pas assez de place sur le disque de l’ordinateur pour ce fichier.' } }
    }
    if (donnees.length) await fs.appendFile(partiel, donnees, { mode: 0o600 })
    const recu = debut + donnees.length
    if (recu < total) return { statut: 200, donnees: { recu, total } }
    // complet : rangé sous son nom, à côté des autres reçus
    if (total === 0) await fs.writeFile(partiel, Buffer.alloc(0), { mode: 0o600 })
    await fs.mkdir(DOSSIER_RECUS, { recursive: true })
    const nom = nomSur(b.nom)
    const chemin = await cheminLibre(DOSSIER_RECUS, nom)
    await fs.rename(partiel, chemin).catch(async () => {
      await fs.copyFile(partiel, chemin)
      await fs.rm(partiel, { force: true })
    })
    await noter(a, 'fichier', { nom, octets: total, chemin })
    return { statut: 200, donnees: { recu, total, chemin, dossier: DOSSIER_RECUS } }
  } finally {
    enCours.delete(cle)
  }
}
