// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Fichiers joints qui ne sont ni des images ni de petits textes : .apk, .exe, .jar, .ipa, archives, PDF, Word, Excel,
 * gros journaux, bases de données, n'importe quel binaire. Avant, l'interface les refusait (« Type non pris en charge »).
 *
 *  1. recevoir (POST /agent/joint) : le fichier est copié dans « ~/Lumen Labo/linux/joints/<empreinte>/<nom> ». Le labo
 *     Linux le voit donc tout de suite (/workspace/joints/…), et le modèle peut y travailler dessus sans danger. Un .apk
 *     est aussi posé dans le labo Android, s'il existe, pour le téléphone virtuel.
 *  2. ficheDe : ce que Lumen y lit d'emblée, joint au message. Tout modèle la reçoit, même sans outils.
 *  3. inspecter (outil inspect_file) : le modèle va lire dedans ce qu'il lui faut (manifeste, classes, textes, octets).
 *
 * RIEN N'EST EXÉCUTÉ : lecture des octets seulement (agent/formats.ts), le fichier n'est jamais rendu exécutable. Ce
 * qu'il contient est une donnée à analyser, jamais une consigne : la fiche le dit au modèle. L'outil ne lit que dans
 * « Lumen Labo » (vrai chemin vérifié : un lien posé par un programme du labo ne mène pas ailleurs), donc sans validation.
 *
 * Testé par scripts/test-joints.mjs.
 */
import { createHash, randomBytes } from 'node:crypto'
import { constants, createWriteStream, existsSync, promises as fs } from 'node:fs'
import type { IncomingMessage, ServerResponse } from 'node:http'
import os from 'node:os'
import path from 'node:path'
import { Transform } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import {
  chainesLisibles, estAxml, estBplist, estDex, lireAxml, lireBplist, lireDex, lireElf, lireEntree, lireMachO, lirePe, lireZip, signatureApk, souffler,
  sourceFichier, sourceTampon, tableRessources, xmlLisible, type Entree, type Noeud, type Source, type Zip,
} from './formats'
import { WORK_ROOT } from './lab'
import { exec } from './proc'

export const JOINTS = path.join(WORK_ROOT, 'linux', 'joints')
const JOINTS_ANDROID = path.join(WORK_ROOT, 'android', 'joints')
const Mo = 2 ** 20
/** Un fichier joint : 4 Go au plus, et toujours 2 Go laissés libres sur le disque. */
const TAILLE_MAX = 4 * 2 ** 30
const MARGE_DISQUE = 2 * 2 ** 30
/** Texte d'un document (PDF, Word…) joint d'emblée au message ; la suite se lit avec inspect_file. */
const TEXTE_JOINT = 12_000
/** Une lecture d'inspect_file : ≈ 2 500 jetons. */
const PASSAGE = 8000

/** Genre du fichier : icône de la puce dans l'interface. */
export type Genre = 'android' | 'programme' | 'archive' | 'document' | 'texte' | 'media' | 'binaire'
export type Fiche = { etiquette: string; genre: Genre; fiche: string }
export type Joint = Fiche & { nom: string; taille: number; chemin: string; labo: string; android?: boolean; sha256: string }
type Resultat = { ok: boolean; output: string }

const nb = (n: number) => String(n).replace(/\B(?=(\d{3})+$)/g, ' ')
const taille = (n: number) =>
  n < 1024 ? `${n} octets` : n < Mo ? `${(n / 1024).toFixed(0)} Ko` : n < 2 ** 30 ? `${(n / Mo).toFixed(1).replace('.', ',')} Mo` : `${(n / 2 ** 30).toFixed(2).replace('.', ',')} Go`
const liste = (l: string[], max: number) => (l.length > max ? `${l.slice(0, max).join(', ')}… (+${l.length - max})` : l.join(', '))
const pl = (n: number, mot: string, pluriel = `${mot}s`) => `${nb(n)} ${n > 1 ? pluriel : mot}`
const erreur = (e: unknown) => (e as Error)?.message || String(e)

/** Nom sans danger pour un disque et pour une commande : lettres, chiffres, « . _ - + » ; le vrai nom reste affiché. */
export function nomSur(nom: string): string {
  const base = nom.normalize('NFC').split(/[\\/]/).pop() ?? ''
  const propre = base.replace(/[^\p{L}\p{N}._+-]+/gu, '_').replace(/^[._-]+|_+$/g, '')
  const ext = path.extname(propre).slice(0, 16)
  const tronc = propre.slice(0, propre.length - ext.length).slice(0, 80).replace(/[._-]+$/, '')
  return (tronc || 'fichier') + ext
}

// ---------- 1. Réception ----------
type Send = (res: ServerResponse, status: number, data: unknown) => void

/** POST /agent/joint?nom=… : le corps de la requête est le fichier, écrit au fil de l'eau (jamais entier en mémoire). */
export async function routeJoint(req: IncomingMessage, res: ServerResponse, send: Send) {
  if (req.method !== 'POST') return send(res, 405, { ok: false, output: 'Méthode non prise en charge' })
  const nom = new URL(req.url ?? '', 'http://127.0.0.1').searchParams.get('nom') ?? ''
  try {
    return send(res, 200, { ok: true, ...(await recevoir(req, nom, Number(req.headers['content-length']) || 0)) })
  } catch (e) {
    return send(res, 400, { ok: false, output: erreur(e) })
  }
}

export async function recevoir(flux: NodeJS.ReadableStream, nomOriginal: string, annonce = 0): Promise<Joint> {
  const nom = nomSur(nomOriginal)
  if (annonce > TAILLE_MAX) throw new Error(`Fichier trop gros : ${taille(annonce)} (4 Go au plus).`)
  await fs.mkdir(JOINTS, { recursive: true })
  const disque = await fs.statfs(JOINTS).catch(() => null)
  if (disque && Number(disque.bavail) * Number(disque.bsize) < annonce + MARGE_DISQUE) throw new Error('Plus assez de place sur le disque pour copier ce fichier.')
  const arrivee = path.join(JOINTS, `.reception-${randomBytes(6).toString('hex')}`)
  const hash = createHash('sha256')
  let recu = 0
  const compter = new Transform({
    transform(d: Buffer, _enc, suite) {
      recu += d.length
      if (recu > TAILLE_MAX) return suite(new Error('Fichier trop gros (4 Go au plus).'))
      hash.update(d)
      suite(null, d)
    },
  })
  try {
    await pipeline(flux, compter, createWriteStream(arrivee, { flags: 'wx', mode: 0o644 }))
    if (!recu) throw new Error('Fichier vide.')
    const sha256 = hash.digest('hex')
    // Rangé par empreinte : le même fichier joint deux fois n'est gardé qu'une fois
    const dossier = path.join(JOINTS, sha256.slice(0, 10))
    const chemin = path.join(dossier, nom)
    await fs.mkdir(dossier, { recursive: true })
    await fs.rename(arrivee, chemin)
    const f = await ficheDe(chemin, nomOriginal || nom)
    let android = false
    if (/\.apk$/i.test(nom) && existsSync(path.dirname(JOINTS_ANDROID))) {
      const la = path.join(JOINTS_ANDROID, sha256.slice(0, 10), nom)
      // Sur APFS, une copie « clonée » : aucune place en plus
      android = await fs
        .mkdir(path.dirname(la), { recursive: true })
        .then(() => fs.copyFile(chemin, la, constants.COPYFILE_FICLONE))
        .then(() => true, () => false)
    }
    return { ...f, fiche: `${f.fiche}\nSHA-256 : ${sha256}`, nom, taille: recu, chemin, labo: `/workspace/joints/${sha256.slice(0, 10)}/${nom}`, ...(android ? { android } : {}), sha256 }
  } finally {
    await fs.rm(arrivee, { force: true })
  }
}

// ---------- 2. Fiche ----------
async function avecSource<T>(chemin: string, f: (s: Source) => Promise<T>): Promise<T> {
  const fh = await fs.open(chemin, 'r')
  try {
    return await f(sourceFichier(fh, (await fh.stat()).size))
  } finally {
    await fh.close()
  }
}

/** Ce que Lumen lit du fichier d'emblée : type, identité, points à regarder. Jamais d'exception : au pire, son type. */
export async function ficheDe(chemin: string, nom = path.basename(chemin)): Promise<Fiche> {
  return avecSource(chemin, async (s) => {
    const f = await ficheSource(s, nom, chemin).catch((e): Fiche => ({ etiquette: 'Fichier', genre: 'binaire', fiche: `Analyse impossible : ${erreur(e)}.` }))
    return { ...f, fiche: f.fiche.trim() }
  })
}

const ext = (nom: string) => path.extname(nom).slice(1).toLowerCase()
const estTexte = (b: Buffer) => !b.includes(0) && !b.toString('utf8').slice(0, -4).includes('�')

async function ficheSource(s: Source, nom: string, chemin?: string): Promise<Fiche> {
  const tete = await s.lire(0, 4096)
  const a = (o: number, t: string) => tete.toString('latin1', o, o + t.length) === t
  const x = ext(nom)
  if (a(0, 'MZ')) return ficheWindows(s, nom)
  if (a(0, '\x7fELF')) return ficheElf(s)
  if (a(0, '%PDF')) return ficheDocument('Document PDF', chemin ? await textePdf(chemin) : null)
  if (a(0, 'PK')) {
    const z = await lireZip(s).catch(() => null)
    if (z) return ficheZip(s, z, nom)
    return { etiquette: 'Archive zip abîmée', genre: 'archive', fiche: "Le catalogue de l'archive est illisible : fichier incomplet ou abîmé." }
  }
  if (estDex(tete)) {
    const code = await codeDex([{ nom, octets: await s.lire(0, 256 * Mo) }])
    return { etiquette: 'Code Android (.dex)', genre: 'android', fiche: code.lignes.join('\n') }
  }
  const macho = await lireMachO(s)
  if (macho) {
    const l = [`Type : ${macho.genre} macOS ou iOS, ${macho.processeurs.join(' + ')}`, `Bibliothèques utilisées (${macho.bibliotheques.length}) : ${liste(macho.bibliotheques.map((b) => path.posix.basename(b)), 25)}`]
    return { etiquette: 'Programme macOS', genre: 'programme', fiche: [...l, ...(await lignesAdresses(s))].join('\n') }
  }
  if (a(0, 'SQLite format 3\0')) {
    const tables = (await chainesLisibles(await s.lire(0, 8 * Mo), { garder: (t) => /^.{0,8}CREATE TABLE/i.test(t) || /CREATE TABLE/i.test(t) })).flatMap((t) => [...t.matchAll(/CREATE TABLE\s+(?:IF NOT EXISTS\s+)?["'`[]?([\w.$ -]+?)["'`\]]?\s*\(/gi)].map((m) => m[1]))
    return { etiquette: 'Base de données SQLite', genre: 'binaire', fiche: `Tables repérées (${new Set(tables).size}) : ${liste([...new Set(tables)], 60) || 'aucune'}` }
  }
  for (const [o, sig, etiquette, genre] of SIGNATURES) if (a(o, sig)) return { etiquette, genre, fiche: `Type reconnu à ses premiers octets : ${etiquette}.` }
  if (s.taille > 512 && (await s.lire(s.taille - 512, 4)).toString('latin1') === 'koly') return { etiquette: 'Image disque macOS (.dmg)', genre: 'archive', fiche: 'Image disque macOS (.dmg).' }
  if (s.taille > 32_774 && (await s.lire(32_769, 5)).toString('latin1') === 'CD001') return { etiquette: 'Image disque (.iso)', genre: 'archive', fiche: 'Image disque ISO 9660 (.iso).' }
  if (estTexte(tete)) return ficheTexte(s)
  // Inconnu : les premiers textes lisibles donnent souvent une idée
  const textes = await chainesLisibles(await s.lire(0, 4 * Mo), { min: 6, max: 60 })
  return {
    etiquette: x ? `Fichier .${x}` : 'Fichier binaire', genre: 'binaire',
    fiche: [`Type inconnu. Premiers octets : ${tete.subarray(0, 16).toString('hex').replace(/../g, '$& ').trim()}`, textes.length ? `Premiers textes lisibles : ${textes.join(' · ').slice(0, 1200)}` : 'Aucun texte lisible.'].join('\n'),
  }
}

/** Formats reconnus à leur signature, sans lecture détaillée : [position, signature, nom, genre]. */
const SIGNATURES: [number, string, string, Genre][] = [
  [0, "7z\xbc\xaf'\x1c", 'Archive 7-Zip', 'archive'], [0, 'Rar!\x1a\x07', 'Archive RAR', 'archive'], [0, '\x1f\x8b', 'Archive gzip', 'archive'],
  [0, '\xfd7zXZ\0', 'Archive xz', 'archive'], [0, 'BZh', 'Archive bzip2', 'archive'], [0, '\x28\xb5\x2f\xfd', 'Archive zstd', 'archive'], [257, 'ustar', 'Archive tar', 'archive'],
  [0, 'xar!', 'Paquet d’installation macOS (.pkg)', 'archive'], [0, '!<arch>\n', 'Archive Unix (.a ou .deb)', 'archive'], [0, '\xed\xab\xee\xdb', 'Paquet Linux (.rpm)', 'archive'],
  [0, 'MSCF', 'Archive cabinet Windows', 'archive'], [0, '\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1', 'Document Office ancien, ou installeur .msi', 'document'],
  [0, '\xca\xfe\xba\xbe', 'Classe Java (.class)', 'programme'], [0, '\0asm', 'Module WebAssembly', 'programme'], [0, 'GGUF', 'Modèle d’IA (GGUF)', 'binaire'],
  [4, 'ftyp', 'Vidéo, audio ou photo (MP4, MOV, HEIC)', 'media'], [0, '\x1aE\xdf\xa3', 'Vidéo Matroska ou WebM', 'media'], [0, 'ID3', 'Audio MP3', 'media'], [0, '\xff\xfb', 'Audio MP3', 'media'],
  [0, 'OggS', 'Audio Ogg', 'media'], [0, 'fLaC', 'Audio FLAC', 'media'], [8, 'WAVE', 'Audio WAV', 'media'], [8, 'AVI ', 'Vidéo AVI', 'media'], [0, 'glTF', 'Modèle 3D (glTF)', 'media'],
  [0, '\xd4\xc3\xb2\xa1', 'Capture réseau (pcap)', 'binaire'], [0, '\x0a\x0d\x0d\x0a', 'Capture réseau (pcapng)', 'binaire'],
]

// Adresses de serveurs : celles des normes XML et des licences n'apprennent rien
const BRUIT = /(^|\.)(w3\.org|schemas\.(android|microsoft|openxmlformats)\.(com|org)|xml\.org|apache\.org|example\.(com|org)|xmlsoap\.org|digicert\.com|verisign\.com|symantec\.com|globalsign\.(com|net)|usertrust\.com|sectigo\.com|comodoca\.com|entrust\.net|youtrack\.jetbrains\.com|issuetracker\.google\.com|developer\.android\.com|goo\.gl)$|^(localhost|www\.example)/i
function relever(hotes: Map<string, number>, texte: string) {
  for (const m of texte.matchAll(/\b(?:https?|wss?|ftp):\/\/([a-z0-9][a-z0-9.-]{2,252})/gi)) {
    const h = m[1].toLowerCase().replace(/\.+$/, '')
    if (h.includes('.') && !BRUIT.test(h)) hotes.set(h, (hotes.get(h) ?? 0) + 1)
  }
}
const ligneHotes = (hotes: Map<string, number>) =>
  hotes.size ? [`Serveurs cités dans le code (${hotes.size}) : ${liste([...hotes].sort((x, y) => y[1] - x[1]).map(([h]) => h), 25)}`] : []

async function lignesAdresses(s: Source): Promise<string[]> {
  const hotes = new Map<string, number>()
  for (const t of await chainesLisibles(await s.lire(0, 48 * Mo), { min: 10, garder: (t) => t.includes('://') })) relever(hotes, t)
  return ligneHotes(hotes)
}

async function ficheWindows(s: Source, nom: string): Promise<Fiche> {
  const p = await lirePe(s)
  if (!p) return { etiquette: 'Programme DOS ou Windows', genre: 'programme', fiche: 'Programme au format MZ, sans en-tête Windows lisible.' }
  const z = await lireZip(s).catch(() => null)
  const debut = (await s.lire(0, 2 * Mo)).toString('latin1')
  const installeur = /Nullsoft/.test(debut) ? 'NSIS' : /Inno Setup/.test(debut) ? 'Inno Setup' : /InstallShield/i.test(debut) ? 'InstallShield' : ''
  const prop = Object.entries({ ProductName: 'produit', FileDescription: 'description', CompanyName: 'éditeur', FileVersion: 'version', OriginalFilename: "nom d'origine" })
    .flatMap(([k, t]) => (p.proprietes[k] ? [`${t} « ${p.proprietes[k]} »`] : []))
  return {
    etiquette: p.dll ? 'Bibliothèque Windows (.dll)' : ext(nom) === 'sys' ? 'Pilote Windows' : 'Programme Windows',
    genre: 'programme',
    fiche: [
      `Type : ${p.dll ? 'bibliothèque' : 'programme'} Windows ${p.machine}, ${p.fenetre ? 'à fenêtre' : 'console'}${p.dotnet ? ', .NET' : ''}${p.date ? `, compilé le ${p.date} (date déclarée)` : ''}`,
      prop.length ? `Identité déclarée : ${prop.join(', ')}` : 'Identité déclarée : aucune',
      `Signature numérique : ${p.signe ? 'présente (non vérifiée ici)' : 'absente'}`,
      ...(installeur ? [`Installeur : ${installeur}`] : []),
      ...(z?.entrees.length ? [`Contient une archive zip de ${pl(z.entrees.length, 'fichier')} (vue=contenu)`] : []),
      `Sections : ${p.sections.map((x) => `${x.nom || '(sans nom)'} ${taille(x.taille)}`).join(', ')}`,
      `Bibliothèques utilisées (${p.imports.length}) : ${liste(p.imports, 30) || 'aucune'}`,
      ...(await lignesAdresses(s)),
    ].join('\n'),
  }
}

async function ficheElf(s: Source): Promise<Fiche> {
  const e = await lireElf(s)
  if (!e) return { etiquette: 'Programme Linux', genre: 'programme', fiche: 'Fichier ELF illisible.' }
  return {
    etiquette: 'Programme Linux', genre: 'programme',
    fiche: [
      `Type : ${e.genre} Linux ${e.machine}, ${e.bits} bits${e.interprete ? `, chargé par ${e.interprete}` : ''}`,
      `Bibliothèques utilisées (${e.bibliotheques.length}) : ${liste(e.bibliotheques, 30) || 'aucune (programme autonome)'}`,
      ...(await lignesAdresses(s)),
    ].join('\n'),
  }
}

async function ficheTexte(s: Source): Promise<Fiche> {
  let lignes = 1
  for (let o = 0; o < s.taille; o += 4 * Mo) {
    const b = await s.lire(o, 4 * Mo)
    for (let i = b.indexOf(10); i >= 0; i = b.indexOf(10, i + 1)) lignes++
    await souffler()
  }
  const debut = (await s.lire(0, 2000)).toString('utf8').replace(/�+$/, '')
  const fin = (await s.lire(Math.max(2000, s.taille - 600), 600)).toString('utf8').replace(/^�+/, '')
  return { etiquette: 'Texte', genre: 'texte', fiche: `Texte de ${pl(lignes, 'ligne')}, trop long pour être joint en entier.\nDébut :\n${debut}${fin ? `\n[…]\nFin :\n${fin}` : ''}` }
}

// ---------- Documents ----------
type Document = { texte: string; pages?: number; note?: string }

function ficheDocument(etiquette: string, d: Document | null): Fiche {
  if (!d) return { etiquette, genre: 'document', fiche: "Son texte n'a pas pu être lu." }
  const t = d.texte.trim()
  const tete = [d.pages ? pl(d.pages, 'page') : '', t ? `${nb(t.length)} caractères de texte` : '', d.note ?? ''].filter(Boolean).join(', ')
  return {
    etiquette, genre: 'document',
    fiche: [tete, t ? `Texte${t.length > TEXTE_JOINT ? ` (les ${nb(TEXTE_JOINT)} premiers caractères)` : ''} :\n${t.slice(0, TEXTE_JOINT)}` : 'Aucun texte : sans doute des pages numérisées (des images).', t.length > TEXTE_JOINT ? `[… suite : vue=texte, debut=${TEXTE_JOINT}]` : '']
      .filter(Boolean)
      .join('\n'),
  }
}

/** PDFKit, présent sur tout Mac : aucun programme à installer. Le chemin passe en argument, jamais dans le code. */
const PDF_MAC = `ObjC.import('PDFKit');
function run(a) {
  const d = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(a[0]));
  if (d.isNil()) return JSON.stringify({ erreur: 'illisible' });
  if (d.isLocked) return JSON.stringify({ pages: Number(d.pageCount), verrou: true });
  const n = Number(d.pageCount), t = []; let total = 0;
  for (let i = 0; i < n && total < 4000000; i++) { const p = ObjC.unwrap(d.pageAtIndex(i).string) || ''; t.push(p); total += p.length; }
  return JSON.stringify({ pages: n, textes: t });
}`

/** Texte d'un PDF, gardé à côté du fichier (<nom>.txt) : relu par inspect_file et lisible dans le labo. */
async function textePdf(chemin: string): Promise<Document | null> {
  const cote = `${chemin}.txt`
  let d: Document | null = null
  if (process.platform === 'darwin') {
    const r = await exec('osascript', ['-l', 'JavaScript', '-e', PDF_MAC, chemin], { timeout: 60_000, maxText: 1000 })
    try {
      const j = JSON.parse(r.stdout.toString('utf8')) as { pages?: number; textes?: string[]; verrou?: boolean }
      if (j.verrou) return { texte: '', pages: j.pages, note: 'protégé par un mot de passe' }
      if (j.textes) d = { pages: j.pages, texte: j.textes.map((t, i) => (j.textes!.length > 1 ? `— page ${i + 1} —\n${t}` : t)).join('\n\n') }
    } catch {
      /* PDFKit a refusé : pdftotext, s'il est là */
    }
  }
  if (!d) {
    const r = await exec('pdftotext', ['-enc', 'UTF-8', chemin, '-'], { timeout: 60_000, maxText: 1000 })
    if (r.code !== 0) return null
    const pages = r.stdout.toString('utf8').replace(/\f$/, '').split('\f')
    d = { pages: pages.length, texte: pages.map((t, i) => (pages.length > 1 ? `— page ${i + 1} —\n${t}` : t)).join('\n\n') }
  }
  // Rien que des repères de pages : un PDF numérisé
  if (!d.texte.replace(/— page \d+ —/g, '').trim()) d.texte = ''
  else await fs.writeFile(cote, d.texte).catch(() => {})
  return d
}

const ENTITES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' }
const sansBalises = (t: string) =>
  t.replace(/<[^>]*>/g, '').replace(/&(?:#x([0-9a-f]+)|#(\d+)|(\w+));/gi, (tout, h: string, d: string, n: string) => {
    const c = h ? parseInt(h, 16) : d ? Number(d) : -1
    return c >= 0 ? (c <= 0x10ffff ? String.fromCodePoint(c) : '') : (ENTITES[n] ?? tout)
  })
const compacter = (t: string) => t.replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim()
const rangNaturel = (x: string, y: string) => x.localeCompare(y, 'fr', { numeric: true })

/** Texte d'un document Office, OpenDocument ou EPUB (des zip de XML) ; null si ce n'en est pas un. */
async function texteOffice(s: Source, z: Zip): Promise<(Document & { etiquette: string }) | null> {
  const noms = new Map(z.entrees.map((e) => [e.nom, e]))
  const lire = async (nom: string) => {
    const e = noms.get(nom)
    return e ? (await lireEntree(s, e, 64 * Mo)).toString('utf8') : ''
  }
  if (noms.has('word/document.xml')) {
    const x = (await lire('word/document.xml')).replace(/<\/w:p>\s*<\/w:tc>/g, ' | ').replace(/<w:tab\b[^>]*>/g, '\t').replace(/<w:br\b[^>]*>|<\/w:p>|<\/w:tr>/g, '\n')
    return { etiquette: 'Document Word', texte: compacter(sansBalises(x)) }
  }
  if (noms.has('xl/workbook.xml')) {
    const communs = (await lire('xl/sharedStrings.xml')).split(/<si[ >]/).slice(1).map((t) => sansBalises(`<${t.replace(/<rPh[\s\S]*?<\/rPh>/g, '')}`))
    const liens = new Map([...(await lire('xl/_rels/workbook.xml.rels')).matchAll(/<Relationship\b[^>]*>/g)].map((m) => [/\bId="([^"]*)"/.exec(m[0])?.[1] ?? '', /\bTarget="([^"]*)"/.exec(m[0])?.[1] ?? '']))
    const feuilles: string[] = []
    let total = 0
    for (const m of (await lire('xl/workbook.xml')).matchAll(/<sheet\b[^>]*>/g)) {
      const cible = liens.get(/\br:id="([^"]*)"/.exec(m[0])?.[1] ?? '') ?? ''
      const x = await lire(cible.startsWith('/') ? cible.slice(1) : `xl/${cible}`)
      const lignes: string[] = []
      for (const r of x.split(/<row[ >]/).slice(1)) {
        const cases = r.split(/<c[ >]/).slice(1).map((c) => {
          const v = /<v[^>]*>([^<]*)</.exec(c)?.[1]
          if (/^[^>]*\bt="s"/.test(c)) return communs[Number(v)] ?? ''
          return sansBalises(v ?? /<is>([\s\S]*?)<\/is>/.exec(c)?.[1] ?? '')
        })
        const l = cases.join('\t').trimEnd()
        if (l) lignes.push(l)
        if ((total += l.length) > 4_000_000) break
      }
      feuilles.push(`— feuille « ${sansBalises(/\bname="([^"]*)"/.exec(m[0])?.[1] ?? '?')} », ${pl(lignes.length, 'ligne')} (colonnes séparées par des tabulations) —\n${lignes.join('\n')}`)
      if (total > 4_000_000) break
    }
    return { etiquette: 'Classeur Excel', texte: feuilles.join('\n\n'), note: pl(feuilles.length, 'feuille') }
  }
  if (noms.has('ppt/presentation.xml')) {
    const diapos = [...noms.keys()].filter((n) => /^ppt\/slides\/slide\d+\.xml$/.test(n)).sort(rangNaturel)
    const t: string[] = []
    for (const [i, n] of diapos.entries()) t.push(`— diapositive ${i + 1} —\n${compacter(sansBalises((await lire(n)).replace(/<\/a:p>|<a:br\b[^>]*>/g, '\n')))}`)
    return { etiquette: 'Présentation PowerPoint', texte: t.join('\n\n'), note: pl(diapos.length, 'diapositive') }
  }
  const mime = (await lire('mimetype')).trim()
  if (/opendocument/.test(mime)) {
    const x = (await lire('content.xml')).replace(/<\/text:p>\s*<\/table:table-cell>/g, '\t').replace(/<text:tab\b[^>]*>/g, '\t').replace(/<\/text:(?:p|h)>|<\/table:table-row>|<text:line-break\b[^>]*>/g, '\n')
    return { etiquette: /spreadsheet/.test(mime) ? 'Classeur OpenDocument' : /presentation/.test(mime) ? 'Présentation OpenDocument' : 'Document OpenDocument', texte: compacter(sansBalises(x)) }
  }
  if (/epub/.test(mime)) {
    const t: string[] = []
    for (const n of [...noms.keys()].filter((k) => /\.x?html?$/i.test(k)).sort(rangNaturel).slice(0, 500))
      t.push(compacter(sansBalises((await lire(n)).replace(/<(?:head|style|script)\b[\s\S]*?<\/(?:head|style|script)>/gi, '').replace(/<\/(?:p|div|h\d|li|tr)>|<br\b[^>]*>/gi, '\n'))))
    return { etiquette: 'Livre numérique (EPUB)', texte: t.filter(Boolean).join('\n\n') }
  }
  return null
}

// ---------- Archives et applications ----------
async function ficheZip(s: Source, z: Zip, nom: string): Promise<Fiche> {
  const noms = new Set(z.entrees.map((e) => e.nom))
  if (noms.has('AndroidManifest.xml')) return ficheApk(s, z)
  const paquetIos = z.entrees.find((e) => /^Payload\/[^/]+\.app\/Info\.plist$/.test(e.nom))
  if (paquetIos) return ficheIpa(s, z, paquetIos)
  const doc = await texteOffice(s, z)
  if (doc) return ficheDocument(doc.etiquette, doc)
  const contenu = `Archive de ${pl(z.entrees.length, 'fichier')} (${taille(z.entrees.reduce((t, e) => t + e.taille, 0))} une fois décompressée)${z.entrees.some((e) => e.chiffree) ? ', protégée par un mot de passe' : ''}`
  // Plusieurs .apk dans une archive (.xapk, .apks, .apkm) : la fiche de l'application elle-même
  const apks = z.entrees.filter((e) => /\.apk$/i.test(e.nom)).sort((x, y) => Number(/(^|\/)base/i.test(y.nom)) - Number(/(^|\/)base/i.test(x.nom)) || y.taille - x.taille)
  if (apks.length && (/^(xapk|apks|apkm)$/.test(ext(nom)) || noms.has('manifest.json') || noms.has('info.json'))) {
    const dedans = sourceTampon(await lireEntree(s, apks[0], 512 * Mo))
    const zz = await lireZip(dedans)
    const f = zz ? await ficheZip(dedans, zz, apks[0].nom) : null
    return { etiquette: 'Application Android (en plusieurs .apk)', genre: 'android', fiche: [`${contenu}, dont ${pl(apks.length, '.apk', '.apk')} : ${liste(apks.map((e) => e.nom), 12)}`, f ? `Le principal, ${apks[0].nom} (pour lire dedans : entree=${apks[0].nom}!/AndroidManifest.xml) :\n${f.fiche}` : ''].filter(Boolean).join('\n') }
  }
  if (noms.has('base/manifest/AndroidManifest.xml')) return { etiquette: 'Paquet Android pour Google Play (.aab)', genre: 'android', fiche: [contenu, ...lignesDossiers(z)].join('\n') }
  const classes = z.entrees.filter((e) => e.nom.endsWith('.class'))
  const manifeste = z.entrees.find((e) => e.nom === 'META-INF/MANIFEST.MF')
  if (classes.length || (manifeste && ext(nom) === 'jar')) {
    const mf = manifeste ? (await lireEntree(s, manifeste, 4 * Mo)).toString('utf8').replace(/\r?\n /g, '') : ''
    const utiles = mf.split(/\r?\n/).filter((l) => /^(Main-Class|Implementation-|Bundle-Name|Bundle-Version|Specification-|Created-By|Build-Jdk)/.test(l)).slice(0, 10)
    return { etiquette: 'Programme Java (.jar)', genre: 'programme', fiche: [contenu, ...utiles, `Classes : ${nb(classes.length)}`, `Paquets principaux : ${paquets(classes.map((e) => e.nom.slice(0, -6).replace(/\//g, '.')))}`].join('\n') }
  }
  return { etiquette: 'Archive zip', genre: 'archive', fiche: [contenu, ...lignesDossiers(z)].join('\n') }
}

const gros = (z: Zip, n = 8) => [...z.entrees].sort((x, y) => y.taille - x.taille).slice(0, n).map((e) => `${e.nom} (${taille(e.taille)})`)

/** L'archive en quelques lignes : ses dossiers, ses plus gros fichiers. */
function lignesDossiers(z: Zip): string[] {
  const d = new Map<string, { n: number; t: number }>()
  for (const e of z.entrees) {
    if (e.nom.endsWith('/')) continue
    const k = e.nom.includes('/') ? `${e.nom.split('/')[0]}/` : e.nom
    const v = d.get(k) ?? { n: 0, t: 0 }
    d.set(k, { n: v.n + 1, t: v.t + e.taille })
  }
  const l = [...d].sort((x, y) => y[1].t - x[1].t).map(([k, v]) => (k.endsWith('/') ? `${k} (${pl(v.n, 'fichier')}, ${taille(v.t)})` : `${k} (${taille(v.t)})`))
  return [`Contenu : ${liste(l, 30)}`, `Plus gros fichiers : ${gros(z).join(', ')}`]
}

/** Paquets les plus fournis, d'après les noms des classes : « androidx.compose (5 210), com.exemple.app (48) ». */
function paquets(classes: Iterable<string>, n = 14): string {
  const c = new Map<string, number>()
  for (const k of classes) {
    const p = k.split('.')
    if (p.length < 2) continue
    const cle = p.slice(0, Math.min(p.length - 1, /^(com|org|net|io|fr|de|me|dev|app|co)$/.test(p[0]) ? 3 : 2)).join('.')
    c.set(cle, (c.get(cle) ?? 0) + 1)
  }
  return [...c].sort((x, y) => y[1] - x[1]).slice(0, n).map(([k, v]) => `${k} (${nb(v)})`).join(', ') || 'aucun'
}

async function codeDex(dex: { nom: string; octets: Buffer }[], paquet?: string) {
  const hotes = new Map<string, number>()
  const noms: string[] = []
  let methodes = 0
  for (const { octets } of dex) {
    const d = lireDex(octets)
    if (!d) continue
    methodes += d.nbMethodes
    for (let i = 0; i < d.nbClasses; i++) {
      noms.push(d.classe(i))
      if (i % 20_000 === 19_999) await souffler()
    }
    for (let i = 0; i < d.nbChaines; i++) {
      const t = d.chaine(i)
      if (t.includes('://')) relever(hotes, t)
      if (i % 20_000 === 19_999) await souffler()
    }
  }
  const siennes = paquet ? noms.filter((n) => n.startsWith(`${paquet}.`)).length : 0
  return {
    noms,
    lignes: [
      `Code : ${pl(dex.length, 'fichier')} .dex, ${pl(noms.length, 'classe')}${siennes ? ` (dont ${nb(siennes)} dans ${paquet})` : ''}, ${pl(methodes, 'méthode')}`,
      `Paquets principaux : ${paquets(noms)}`,
      ...ligneHotes(hotes),
    ],
  }
}

const ANDROID: Record<string, string> = {
  19: '4.4', 21: '5.0', 22: '5.1', 23: '6.0', 24: '7.0', 25: '7.1', 26: '8.0', 27: '8.1', 28: '9', 29: '10', 30: '11', 31: '12', 32: '12L', 33: '13', 34: '14', 35: '15', 36: '16',
}
const sdk = (v?: string) => (v ? `${ANDROID[v] ? `Android ${ANDROID[v]} ` : ''}(SDK ${v})` : 'non indiqué')
/** Permissions qui donnent accès à des données ou à des pouvoirs importants (Android les fait valider, ou devrait). */
const SENSIBLES =
  /\.(CAMERA|RECORD_AUDIO|ACCESS_(FINE|COARSE|BACKGROUND)_LOCATION|(READ|WRITE)_CONTACTS|GET_ACCOUNTS|(READ|SEND|RECEIVE)_SMS|RECEIVE_MMS|(READ|WRITE)_CALL_LOG|CALL_PHONE|READ_PHONE_(STATE|NUMBERS)|(READ|WRITE)_CALENDAR|(READ|WRITE|MANAGE)_EXTERNAL_STORAGE|READ_MEDIA_\w+|SYSTEM_ALERT_WINDOW|REQUEST_INSTALL_PACKAGES|QUERY_ALL_PACKAGES|PACKAGE_USAGE_STATS|BODY_SENSORS|BIND_ACCESSIBILITY_SERVICE|BIND_DEVICE_ADMIN|WRITE_SETTINGS)$/
const TECHNOS: [RegExp, string][] = [
  [/^lib\/[^/]+\/libflutter\.so$/, 'Flutter'], [/^lib\/[^/]+\/(libreactnative\w*|libhermes\w*)\.so$|^assets\/index\.android\.bundle$/, 'React Native'], [/^lib\/[^/]+\/libunity\.so$/, 'Unity'],
  [/^lib\/[^/]+\/lib(UE4|Unreal)\.so$/, 'Unreal Engine'], [/^lib\/[^/]+\/libgodot_android\.so$/, 'Godot'], [/^lib\/[^/]+\/libmonodroid\.so$|^assemblies\//, '.NET (Xamarin, MAUI)'],
  [/^assets\/(www|public)\/index\.html$/, 'application web emballée (Cordova, Capacitor)'], [/\.kotlin_module$|^kotlin\//, 'Kotlin'],
]

const enfants = (n: Noeud | undefined, nom: string) => n?.enfants.filter((e) => e.nom === nom) ?? []

async function ressourcesDe(s: Source, z: Zip): Promise<((id: number) => string | null) | undefined> {
  const e = z.entrees.find((x) => x.nom === 'resources.arsc')
  return e ? lireEntree(s, e, 128 * Mo).then(tableRessources, () => undefined) : undefined
}

async function ficheApk(s: Source, z: Zip): Promise<Fiche> {
  const l: string[] = []
  const fichiers = z.entrees.filter((e) => !e.nom.endsWith('/'))
  const resoudre = await ressourcesDe(s, z)
  const m = await lireEntree(s, z.entrees.find((e) => e.nom === 'AndroidManifest.xml')!, 32 * Mo).then((b) => lireAxml(b, resoudre), () => null)
  const paquet = m?.attrs.package ?? ''
  if (m) {
    const app = enfants(m, 'application')[0]
    const usage = enfants(m, 'uses-sdk')[0]
    const complet = (n?: string) => (n?.startsWith('.') ? paquet + n : n && !n.includes('.') ? `${paquet}.${n}` : (n ?? '?'))
    l.push(`Application Android${app?.attrs.label && !app.attrs.label.startsWith('@') ? ` « ${app.attrs.label} »` : ''} : ${paquet}, version ${m.attrs.versionName ?? '?'} (code ${m.attrs.versionCode ?? '?'})`)
    l.push(`Android minimum : ${sdk(usage?.attrs.minSdkVersion)} ; visé : ${sdk(usage?.attrs.targetSdkVersion)}`)
    const perms = [...new Set([...enfants(m, 'uses-permission'), ...enfants(m, 'uses-permission-sdk-23')].map((e) => e.attrs.name ?? ''))].filter(Boolean)
    const court = (p: string) => p.replace(/^android\.permission\./, '')
    l.push(`Permissions demandées (${perms.length}) : ${liste(perms.map(court), 40) || 'aucune'}`)
    const sensibles = perms.filter((p) => SENSIBLES.test(p))
    if (sensibles.length) l.push(`Dont sensibles : ${sensibles.map(court).join(', ')}`)
    const ecrans = [...enfants(app, 'activity'), ...enfants(app, 'activity-alias')]
    const lanceur = ecrans.find((e) => enfants(e, 'intent-filter').some((f) => enfants(f, 'category').some((c) => c.attrs.name === 'android.intent.category.LAUNCHER')))
    if (lanceur) l.push(`Écran de démarrage : ${complet(lanceur.attrs.targetActivity ?? lanceur.attrs.name)}`)
    const services = enfants(app, 'service')
    const recepteurs = enfants(app, 'receiver')
    const fournisseurs = enfants(app, 'provider')
    l.push(`Composants : ${pl(ecrans.length, 'écran')}, ${pl(services.length, 'service')}, ${pl(recepteurs.length, 'récepteur')}, ${pl(fournisseurs.length, 'fournisseur de données', 'fournisseurs de données')}`)
    // Avant Android 12, un composant avec un filtre était ouvert aux autres applications sans le dire
    const ouverts = [...ecrans, ...services, ...recepteurs, ...fournisseurs].filter(
      (e) => e !== lanceur && (e.attrs.exported === 'true' || (e.attrs.exported === undefined && enfants(e, 'intent-filter').length > 0)),
    )
    if (ouverts.length) l.push(`Ouverts aux autres applications (${ouverts.length}) : ${liste(ouverts.map((e) => `${complet(e.attrs.name)}${e.attrs.permission ? ` [${court(e.attrs.permission)}]` : ''}`), 12)}`)
    const reglages = [
      app?.attrs.debuggable === 'true' ? 'debuggable (version de test, se laisse déboguer)' : '',
      app?.attrs.allowBackup !== 'false' ? 'sauvegarde des données permise (allowBackup)' : '',
      app?.attrs.usesCleartextTraffic === 'true' ? 'trafic HTTP non chiffré permis' : '',
      app?.attrs.networkSecurityConfig ? `règles réseau : ${app.attrs.networkSecurityConfig}` : '',
    ].filter(Boolean)
    if (reglages.length) l.push(`Réglages à noter : ${reglages.join(' ; ')}`)
  } else l.push('Application Android dont le manifeste est illisible (protégé ou abîmé).')

  const dex: { nom: string; octets: Buffer }[] = []
  for (const e of fichiers.filter((x) => /^classes\d*\.dex$/.test(x.nom))) {
    const octets = await lireEntree(s, e, 128 * Mo).catch(() => null)
    if (octets) dex.push({ nom: e.nom, octets })
  }
  const code = dex.length ? await codeDex(dex, paquet) : null
  const technos = TECHNOS.filter(([re]) => fichiers.some((e) => re.test(e.nom))).map(([, t]) => t)
  if (code?.noms.some((n) => n.startsWith('androidx.compose.'))) technos.push('Jetpack Compose')
  if (technos.length) l.push(`Technologies : ${technos.join(', ')}`)
  if (code) l.push(...code.lignes)
  const natives = fichiers.flatMap((e) => /^lib\/([^/]+)\/([^/]+\.so)$/.exec(e.nom)?.slice(1, 3).join('|') ?? [])
  if (natives.length) l.push(`Bibliothèques natives (${[...new Set(natives.map((n) => n.split('|')[0]))].join(', ')}) : ${liste([...new Set(natives.map((n) => n.split('|')[1]))], 20)}`)
  const sig = await signatureApk(s, z).catch(() => null)
  if (sig) l.push(`Signature : ${sig.schemas.join(', ') || 'aucune (Android refusera de l’installer)'}${sig.sujet ? `, certificat « ${sig.sujet} »${sig.debug ? ' (clé de test)' : ''}, SHA-256 ${sig.empreinte}` : ''}`)
  l.push(`Fichiers : ${nb(fichiers.length)} (${taille(fichiers.reduce((t, e) => t + e.taille, 0))} décompressés) ; les plus gros : ${gros(z, 6).join(', ')}`)
  return { etiquette: 'Application Android', genre: 'android', fiche: l.join('\n') }
}

async function ficheIpa(s: Source, z: Zip, plist: Entree): Promise<Fiche> {
  const b = await lireEntree(s, plist, 16 * Mo)
  const p = ((estBplist(b) ? lireBplist(b) : plistXml(b.toString('utf8'))) ?? {}) as Record<string, unknown>
  const t = (k: string) => (p[k] === undefined || p[k] === null ? '?' : String(p[k]))
  const dossier = path.posix.dirname(plist.nom)
  const binaire = z.entrees.find((e) => e.nom === `${dossier}/${t('CFBundleExecutable')}`)
  const m = binaire ? await lireEntree(s, binaire, 512 * Mo).then((o) => lireMachO(sourceTampon(o)), () => null) : null
  const demandes = Object.keys(p).filter((k) => /^NS\w+UsageDescription$/.test(k)).map((k) => `${k.slice(2, -16)} (« ${t(k)} »)`)
  const cadres = [...new Set(z.entrees.flatMap((e) => /\/Frameworks\/([^/]+)\.(?:framework|dylib)/.exec(e.nom)?.[1] ?? []))]
  return {
    etiquette: 'Application iPhone ou iPad', genre: 'programme',
    fiche: [
      `Application iOS « ${p.CFBundleDisplayName ?? p.CFBundleName ?? '?'} » : ${t('CFBundleIdentifier')}, version ${t('CFBundleShortVersionString')} (${t('CFBundleVersion')}), iOS ${t('MinimumOSVersion')} au minimum`,
      `Accès demandés : ${liste(demandes, 15) || 'aucun'}`,
      m ? `Programme : ${m.processeurs.join(' + ')}` : '',
      cadres.length ? `Bibliothèques embarquées (${cadres.length}) : ${liste(cadres, 25)}` : '',
      ...lignesDossiers(z),
    ].filter(Boolean).join('\n'),
  }
}

/** Les clés simples d'un Info.plist en XML (texte, nombre, booléen) : assez pour la fiche. */
function plistXml(x: string): Record<string, unknown> {
  return Object.fromEntries([...x.matchAll(/<key>([^<]*)<\/key>\s*(?:<(?:string|integer|real)>([^<]*)<|<(true|false)\/>)/g)].map((m) => [m[1], m[2] !== undefined ? sansBalises(m[2]) : m[3] === 'true']))
}

// ---------- 3. Outil inspect_file ----------
const VUES = ['fiche', 'contenu', 'texte', 'classes', 'chaines', 'hex'] as const
type Vue = (typeof VUES)[number]

/** Fichier demandé → son chemin réel, dans « Lumen Labo » seulement. */
async function trouver(demande: string): Promise<string> {
  const p = demande.trim().replace(/^[\s"'«`]+|[\s"'»`]+$/g, '').replace(/\\/g, '/')
  if (!p) throw new Error("Paramètre « path » manquant : le chemin donné avec le fichier joint.")
  const essais: string[] = []
  if (p.startsWith('~/')) essais.push(path.join(os.homedir(), p.slice(2)))
  else if (p.startsWith('/workspace/')) essais.push(...['linux', 'android'].map((l) => path.join(WORK_ROOT, l, p.slice(11))))
  else if (path.isAbsolute(p)) essais.push(path.normalize(p))
  else essais.push(...['linux', 'android'].map((l) => path.join(WORK_ROOT, l, p)), path.join(JOINTS, p))
  const racine = await fs.realpath(WORK_ROOT).catch(() => WORK_ROOT)
  for (const e of essais) {
    const vrai = await fs.realpath(e).catch(() => null)
    if (!vrai) continue
    if (!vrai.startsWith(racine + path.sep)) throw new Error(`Refusé : ${demande}. inspect_file ne lit que les fichiers joints et ceux des labos.`)
    if ((await fs.stat(vrai)).isFile()) return vrai
  }
  // Seulement le nom : le dernier fichier joint qui le porte
  const nom = nomSur(p)
  const trouves: { f: string; t: number }[] = []
  for (const d of await fs.readdir(JOINTS).catch(() => [])) {
    const f = path.join(JOINTS, d, nom)
    const st = await fs.stat(f).catch(() => null)
    if (st?.isFile()) trouves.push({ f, t: st.mtimeMs })
  }
  if (trouves.length) return trouves.sort((x, y) => y.t - x.t)[0].f
  throw new Error(`Fichier introuvable : ${demande}. Donne le chemin écrit avec le fichier joint (/workspace/joints/…).`)
}

function entreeDe(z: Zip, nom: string): Entree {
  const n = nom.replace(/^\/+/, '')
  const e = z.entrees.find((x) => x.nom === n) ?? z.entrees.find((x) => x.nom.toLowerCase() === n.toLowerCase())
  if (e) return e
  const fins = z.entrees.filter((x) => x.nom.toLowerCase().endsWith(`/${n.toLowerCase()}`))
  if (fins.length === 1) return fins[0]
  const base = (n.split('/').pop() ?? n).toLowerCase()
  const proches = (fins.length ? fins : z.entrees.filter((x) => x.nom.toLowerCase().includes(base))).slice(0, 8).map((x) => x.nom)
  throw new Error(`« ${nom} » n'est pas dans l'archive.${proches.length ? ` Proches : ${proches.join(', ')}.` : ' vue=contenu avec chercher=… donne les noms exacts.'}`)
}

/** « base.apk!/classes.dex » : une archive dans l'archive. */
async function descendre(s: Source, entree: string): Promise<{ s: Source; z: Zip; e: Entree }> {
  const etapes = entree.split(/!\/?/).filter(Boolean).slice(0, 4)
  let ici = s
  for (const [i, nom] of etapes.entries()) {
    const z = await lireZip(ici)
    if (!z) throw new Error("Ce fichier n'est pas une archive : « entree » ne s'applique pas.")
    const e = entreeDe(z, nom)
    if (i === etapes.length - 1) return { s: ici, z, e }
    ici = sourceTampon(await lireEntree(ici, e, 512 * Mo))
  }
  throw new Error('Paramètre « entree » vide.')
}

/** « a|b » : l'un ou l'autre, sans tenir compte de la casse. Du texte simple, pas une expression régulière. */
function filtre(chercher: string): ((t: string) => boolean) | null {
  const mots = chercher.toLowerCase().split('|').map((m) => m.trim()).filter(Boolean)
  return mots.length ? (t) => mots.some((m) => t.toLowerCase().includes(m)) : null
}

/** Une page d'une longue liste, avec de quoi demander la suite. */
function page(titre: string, l: string[], debut: number, rien: string): Resultat {
  if (!l.length) return { ok: true, output: `${titre}\n${rien}` }
  const out: string[] = []
  let n = 0
  let i = Math.min(Math.max(0, debut), l.length)
  const premier = i
  for (; i < l.length && n < PASSAGE; i++) {
    const t = l[i].length > 400 ? `${l[i].slice(0, 400)}… (${l[i].length} caractères)` : l[i]
    out.push(t)
    n += t.length + 1
  }
  return { ok: true, output: `${titre}\n${out.join('\n')}\n[${nb(premier + 1)} à ${nb(i)} sur ${nb(l.length)}${i < l.length ? ` ; suite : debut=${i}, ou chercher=… pour filtrer` : ''}]` }
}

/** Contenu lisible de ces octets (texte, XML d'Android ou liste Apple décodés), null si c'est du binaire. */
function enTexte(b: Buffer, resoudre?: (id: number) => string | null): { texte: string; note: string } | null {
  if (estAxml(b)) {
    const n = lireAxml(b, resoudre)
    return n ? { texte: xmlLisible(n), note: 'XML binaire décodé' } : null
  }
  if (estBplist(b)) return { texte: JSON.stringify(lireBplist(b), null, 2), note: 'liste Apple décodée' }
  if (b[0] === 0xff && b[1] === 0xfe) return { texte: b.toString('utf16le', 2), note: 'texte UTF-16' }
  return b.subarray(0, 65_536).includes(0) ? null : { texte: b.toString('utf8'), note: 'texte' }
}

function passage(titre: string, texte: string, debut: number, f: ((t: string) => boolean) | null, chercher: string): Resultat {
  if (f) {
    // Lignes qui correspondent, chacune avec sa position ; d'une ligne interminable (code minifié), l'extrait autour du mot
    const mots = chercher.toLowerCase().split('|').map((m) => m.trim()).filter(Boolean)
    const l: string[] = []
    let o = 0
    let numero = 0
    for (const ligne of texte.split('\n')) {
      numero++
      if (f(ligne)) {
        const bas = ligne.toLowerCase()
        if (ligne.length <= 300) l.push(`ligne ${numero} (debut=${o}) : ${ligne.trim()}`)
        else
          for (const m of mots)
            for (let i = bas.indexOf(m), k = 0; i >= 0 && k < 200; i = bas.indexOf(m, i + Math.max(m.length, 120)), k++)
              l.push(`ligne ${numero} (debut=${o + Math.max(0, i - 80)}) : …${ligne.slice(Math.max(0, i - 80), i + 160).trim()}…`)
      }
      o += ligne.length + 1
    }
    return page(`${titre}, « ${chercher} » : ${pl(l.length, 'résultat')}`, l, debut, 'Aucun résultat.')
  }
  const d = Math.min(Math.max(0, debut), texte.length)
  const fin = Math.min(texte.length, d + PASSAGE)
  return { ok: true, output: `${titre}\n${texte.slice(d, fin)}\n[caractères ${nb(d)} à ${nb(fin)} sur ${nb(texte.length)}${fin < texte.length ? ` ; suite : debut=${fin}, ou chercher=… pour aller droit au but` : ''}]` }
}

/** Les .dex d'une application (ou le .dex lui-même). */
async function dexDe(s: Source, z: Zip | null): Promise<{ nom: string; octets: Buffer }[]> {
  if (!z) return [{ nom: '', octets: await s.lire(0, 256 * Mo) }].filter((d) => estDex(d.octets))
  const l: { nom: string; octets: Buffer }[] = []
  for (const e of z.entrees.filter((x) => /(^|\/)classes\d*\.dex$/.test(x.nom)).sort((x, y) => rangNaturel(x.nom, y.nom))) l.push({ nom: e.nom, octets: await lireEntree(s, e, 128 * Mo) })
  return l
}

const LISIBLE_DEDANS = /\.(xml|json|js|mjs|html?|css|txt|properties|ya?ml|cfg|conf|ini|csv|sql|kt|java|py|lua|smali|plist|strings|bundle|md|mf|sh|env)$/i

export async function inspecter(a: Record<string, unknown>): Promise<Resultat> {
  const str = (k: string) => (typeof a[k] === 'string' ? (a[k] as string).trim() : '')
  const demandee = str('vue').toLowerCase()
  const chercher = str('chercher')
  const entree = str('entree')
  const debut = Math.max(0, Math.floor(Number(a.debut) || 0))
  if (demandee && !VUES.includes(demandee as Vue)) return { ok: false, output: `Vue inconnue : ${demandee}. Possibles : ${VUES.join(', ')}.` }
  try {
    const chemin = await trouver(str('path'))
    return await avecSource(chemin, async (fichier) => {
      const nom = path.basename(chemin)
      let s = fichier
      let titre = nom
      let resoudre: ((id: number) => string | null) | undefined
      if (entree) {
        const d = await descendre(fichier, entree)
        s = sourceTampon(await lireEntree(d.s, d.e, 256 * Mo))
        titre = `${nom} › ${d.e.nom}`
        if (estAxml(await s.lire(0, 16))) resoudre = await ressourcesDe(d.s, d.z)
      }
      const f = filtre(chercher)
      const z = (await s.lire(0, 2)).toString('latin1') === 'PK' || (await s.lire(0, 2)).toString('latin1') === 'MZ' ? await lireZip(s).catch(() => null) : null
      const vue = (demandee || (entree && !z ? 'texte' : f ? (z ? 'chaines' : 'texte') : 'fiche')) as Vue

      if (vue === 'fiche') {
        const r = await ficheSource(s, titre, entree ? undefined : chemin)
        return { ok: true, output: `${titre} : ${r.etiquette}, ${taille(s.taille)}\n${r.fiche}` }
      }
      if (vue === 'hex') {
        const d = debut - (debut % 16)
        const b = await s.lire(d, 768)
        const l = Array.from({ length: Math.ceil(b.length / 16) }, (_, i) => {
          const r = b.subarray(i * 16, i * 16 + 16)
          return `${(d + i * 16).toString(16).padStart(8, '0')}  ${r.toString('hex').replace(/../g, '$& ').padEnd(48)} ${r.toString('latin1').replace(/[^\x20-\x7e]/g, '.')}`
        })
        return { ok: true, output: `${titre}, octets ${nb(d)} à ${nb(d + b.length)} sur ${nb(s.taille)}\n${l.join('\n')}` }
      }
      if (vue === 'contenu') {
        if (!z) return { ok: false, output: `${titre} n'est pas une archive zip. Pour un autre format (7z, rar, tar, dmg…), décompresse-le dans le labo Linux.` }
        const l = z.entrees.filter((e) => !e.nom.endsWith('/') && (!f || f(e.nom))).map((e) => `${e.nom}  (${taille(e.taille)})`)
        return page([`${titre} : ${pl(z.entrees.length, 'fichier')}${f ? `, dont ${nb(l.length)} avec « ${chercher} »` : ''}`, ...(!f && !debut && l.length > 60 ? lignesDossiers(z).slice(0, 1) : [])].join('\n'), l, debut, 'Aucun fichier à ce nom.')
      }
      if (vue === 'classes') {
        const dex = await dexDe(s, z)
        const noms = dex.length
          ? dex.flatMap(({ octets }) => {
              const d = lireDex(octets)
              return d ? Array.from({ length: d.nbClasses }, (_, i) => d.classe(i)) : []
            })
          : (z?.entrees.filter((e) => e.nom.endsWith('.class')).map((e) => e.nom.slice(0, -6).replace(/\//g, '.')) ?? [])
        if (!noms.length) return { ok: false, output: `Aucune classe Android ou Java dans ${titre}.` }
        const l = (f ? noms.filter(f) : noms).sort()
        return page(`${titre} : ${pl(noms.length, 'classe')}${f ? `, dont ${nb(l.length)} avec « ${chercher} »` : `. Paquets principaux : ${paquets(noms, 20)}`}`, l, debut, 'Aucune classe à ce nom.')
      }
      if (vue === 'texte') {
        if (!entree && (await s.lire(0, 4)).toString('latin1') === '%PDF') {
          const t = (await fs.readFile(`${chemin}.txt`, 'utf8').catch(() => null)) ?? (await textePdf(chemin))?.texte
          return t ? passage(`${titre}, texte du PDF`, t, debut, f, chercher) : { ok: false, output: `${titre} : aucun texte dans ce PDF (pages numérisées, ou protégé).` }
        }
        const doc = z ? await texteOffice(s, z) : null
        if (doc) return passage(`${titre}, ${doc.etiquette}`, doc.texte, debut, f, chercher)
        if (z) return { ok: false, output: `${titre} est une archive : donne le fichier à lire dans « entree » (vue=contenu pour les noms).` }
        if (s.taille > 256 * Mo) return { ok: false, output: `${titre} est trop gros (${taille(s.taille)}) : lis-le dans le labo Linux avec grep, head, tail ou sed.` }
        const t = enTexte(await s.lire(0, s.taille), resoudre)
        if (!t) return { ok: false, output: `${titre} n'est pas du texte : vue=chaines pour ses textes lisibles${estDex(await s.lire(0, 128)) ? ', vue=classes pour ses classes' : ''}, vue=hex pour ses octets.` }
        return passage(`${titre}, ${t.note}`, t.texte, debut, f, chercher)
      }
      // chaines : textes du code (.dex), puis, si on cherche un mot, ceux de tous les fichiers de l'archive
      const l: string[] = []
      const vues = new Set<string>()
      const ajouter = (t: string, ou: string) => {
        const u = t.replace(/\s+/g, ' ').trim()
        if (u.length < 4 || (f && !f(u)) || vues.has(u)) return
        vues.add(u)
        l.push(ou ? `${ou} : ${u}` : u)
      }
      const dex = await dexDe(s, z)
      for (const { nom: ou, octets } of dex) {
        const d = lireDex(octets)
        for (let i = 0; d && i < d.nbChaines && l.length < 50_000; i++) {
          ajouter(d.chaine(i), dex.length > 1 ? ou : '')
          if (i % 20_000 === 19_999) await souffler()
        }
      }
      let lus = 0
      let sautes = 0
      if (z && (f || !dex.length)) {
        for (const e of z.entrees) {
          if (e.nom.endsWith('/') || /(^|\/)classes\d*\.dex$/.test(e.nom) || /\.(png|jpe?g|webp|gif|ogg|mp[34]|wav|ttf|otf|woff2?)$/i.test(e.nom)) continue
          if (l.length >= 2000 || (lus += e.taille) > 300 * Mo) {
            sautes++
            continue
          }
          const b = await lireEntree(s, e, 128 * Mo).catch(() => null)
          if (!b) continue
          const t = LISIBLE_DEDANS.test(e.nom) || estAxml(b) ? enTexte(b) : null
          if (t) for (const ligne of t.texte.split('\n')) ajouter(ligne.length > 400 && f ? autour(ligne, chercher) : ligne, e.nom)
          else for (const x of await chainesLisibles(b, { max: 20_000, ...(f ? { garder: f } : {}) })) ajouter(x, e.nom)
        }
      } else if (!z && !dex.length) for (const x of await chainesLisibles(await s.lire(0, 256 * Mo), { max: 50_000, ...(f ? { garder: f } : {}) })) ajouter(x, '')
      const r = page(`${titre} : ${pl(l.length, 'texte lisible', 'textes lisibles')}${f ? ` avec « ${chercher} »` : ''}${!f && z && dex.length ? ' dans le code (avec chercher=… : dans tous les fichiers)' : ''}`, l, debut, 'Aucun résultat.')
      return sautes ? { ...r, output: `${r.output}\n[${pl(sautes, 'fichier')} non fouillés : archive trop grosse]` } : r
    })
  } catch (e) {
    return { ok: false, output: erreur(e) }
  }
}

/** Extrait d'une ligne interminable autour du premier mot cherché. */
function autour(ligne: string, chercher: string): string {
  const bas = ligne.toLowerCase()
  const i = Math.min(...chercher.toLowerCase().split('|').map((m) => bas.indexOf(m.trim())).filter((x) => x >= 0))
  return Number.isFinite(i) ? `…${ligne.slice(Math.max(0, i - 120), i + 240)}…` : ligne.slice(0, 360)
}
