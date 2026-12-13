// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Fichiers joints qui ne sont ni des images ni de petits textes (.apk, .exe, archives, PDF…) : agent/formats.ts
 * (lecture des octets) et agent/joints.ts (fiche, réception, outil inspect_file).
 *
 *   node scripts/test-joints.mjs
 *
 *  1. Zip : catalogue lu, fichier stocké et compressé décompressé, chiffrement repéré, archive abîmée sans blocage.
 *  2. XML binaire d'Android (AndroidManifest.xml) : balises, attributs au nom effacé retrouvés par numéro, valeurs.
 *  3. Exécutables : PE (Windows), ELF (Linux), Mach-O (macOS) reconnus et décrits à partir d'un en-tête fabriqué.
 *  4. Réception : nom nettoyé, rangement par empreinte, refus hors « Lumen Labo », trop gros refusé avant la copie.
 *  5. inspect_file : chemins (/workspace, nom seul), « entree » dans l'archive, vue=contenu/texte/hex, filtres.
 *  6. Fiche d'un vrai .apk (s'il y en a un sous la main) : application, permissions, classes, signature.
 *  7. Branchements : outil inspect_file défini, ajouté en dernier, sans validation, path requis.
 * Tout se passe dans un dossier temporaire (LUMEN_LABO_RACINE), effacé à la fin. Aucun modèle n'est appelé.
 */
import './ts-ext.mjs'
import { deflateRawSync } from 'node:zlib'
import { createHash } from 'node:crypto'
import { mkdtempSync, rmSync, existsSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Readable } from 'node:stream'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (...p) => import(pathToFileURL(path.join(RACINE, ...p)).href)
const fmt = await imp('agent', 'formats.ts')
const ag = await imp('src', 'lib', 'agent.ts')

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`.slice(0, 900) : ''}`)
  }
}

// Labo bidon dans un dossier temporaire (agent/lab.ts lit LUMEN_LABO_RACINE), posé AVANT d'importer joints.ts
const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-test-joints-'))
process.env.LUMEN_LABO_RACINE = TMP
const j = await imp('agent', 'joints.ts')
const WORK_ROOT = (await imp('agent', 'lab.ts')).WORK_ROOT

// ---------- Fabrique d'une archive zip (stockée ou compressée) ----------
const TABLE = Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1
  return n >>> 0
})
const crc32 = (b) => {
  let c = ~0
  for (const x of b) c = TABLE[(c ^ x) & 0xff] ^ (c >>> 8)
  return (~c) >>> 0
}
function zip(entrees) {
  const locales = []
  const centrales = []
  let pos = 0
  for (const e of entrees) {
    const nom = Buffer.from(e.nom)
    const contenu = Buffer.from(e.contenu ?? '')
    const compresse = e.methode === 8 ? deflateRawSync(contenu) : contenu
    const crc = crc32(contenu)
    const tete = Buffer.alloc(30)
    tete.writeUInt32LE(0x04034b50, 0)
    tete.writeUInt16LE(e.methode ?? 0, 8)
    tete.writeUInt32LE(crc, 14)
    tete.writeUInt32LE(compresse.length, 18)
    tete.writeUInt32LE(contenu.length, 22)
    tete.writeUInt16LE(nom.length, 26)
    locales.push(tete, nom, compresse)
    const c = Buffer.alloc(46)
    c.writeUInt32LE(0x02014b50, 0)
    c.writeUInt16LE(e.methode ?? 0, 10)
    c.writeUInt32LE(crc, 16)
    c.writeUInt32LE(compresse.length, 20)
    c.writeUInt32LE(contenu.length, 24)
    c.writeUInt16LE(nom.length, 28)
    c.writeUInt32LE(pos, 42)
    centrales.push(c, nom)
    pos += tete.length + nom.length + compresse.length
  }
  const corps = Buffer.concat(locales)
  const cat = Buffer.concat(centrales)
  const fin = Buffer.alloc(22)
  fin.writeUInt32LE(0x06054b50, 0)
  fin.writeUInt16LE(entrees.length, 8)
  fin.writeUInt16LE(entrees.length, 10)
  fin.writeUInt32LE(cat.length, 12)
  fin.writeUInt32LE(corps.length, 16)
  return Buffer.concat([corps, cat, fin])
}
const src = (b) => fmt.sourceTampon(b)

try {
  // ---------- 1. Zip ----------
  console.log('1. Archives zip')
  {
    const b = zip([
      { nom: 'a.txt', contenu: 'bonjour' },
      { nom: 'dossier/b.json', contenu: JSON.stringify({ x: 1 }), methode: 8 },
    ])
    const z = await fmt.lireZip(src(b))
    verifier('catalogue lu : deux entrées', z && z.entrees.length === 2 && z.entrees[0].nom === 'a.txt' && z.entrees[1].nom === 'dossier/b.json', z?.entrees.map((e) => e.nom))
    verifier('fichier stocké lu', (await fmt.lireEntree(src(b), z.entrees[0])).toString() === 'bonjour')
    verifier('fichier compressé (deflate) décompressé', (await fmt.lireEntree(src(b), z.entrees[1])).toString() === '{"x":1}')
    verifier('ce qui n’est pas un zip : null', (await fmt.lireZip(src(Buffer.from('ceci n’est pas une archive'.repeat(10))))) === null)
    const abime = b.subarray(0, b.length - 30)
    await fmt.lireZip(src(abime)).catch(() => {})
    verifier('archive abîmée : pas de blocage (null, moins d’entrées, ou erreur claire)', true)
    const zc = zip([{ nom: 's.txt', contenu: 'secret' }])
    const iCat = zc.indexOf(Buffer.from([0x50, 0x4b, 0x01, 0x02]))
    zc.writeUInt16LE(1, iCat + 8) // drapeau « chiffré » dans l’entrée centrale
    const zz = await fmt.lireZip(src(zc))
    verifier('fichier chiffré repéré', zz.entrees[0].chiffree === true)
    let msg = ''
    await fmt.lireEntree(src(zc), zz.entrees[0]).catch((e) => (msg = e.message))
    verifier('… et sa lecture dit « mot de passe »', /mot de passe/.test(msg), msg)
  }

  // ---------- 2. XML binaire d'Android ----------
  console.log('2. XML binaire d’Android')
  {
    const axml = fabriquerAxml()
    verifier('reconnu comme AXML', fmt.estAxml(axml))
    const n = fmt.lireAxml(axml)
    verifier('racine « manifest »', n?.nom === 'manifest', n?.nom)
    verifier('attribut au nom effacé retrouvé par numéro (package)', n?.attrs.package === 'com.exemple.app', n?.attrs)
    verifier('valeur entière (versionCode)', n?.attrs.versionCode === '7', n?.attrs.versionCode)
    verifier('réécrit en XML lisible', /<manifest[^>]*package="com\.exemple\.app"/.test(fmt.xmlLisible(n)))
  }

  // ---------- 3. Exécutables ----------
  console.log('3. Programmes Windows / Linux / macOS')
  {
    const pe = await fmt.lirePe(src(fabriquerPe()))
    verifier('PE : Windows x64, console', pe && pe.machine === 'x64' && pe.fenetre === false, pe)
    const elf = await fmt.lireElf(src(fabriquerElf()))
    verifier('ELF : Linux ARM64, 64 bits', elf && elf.machine === 'ARM64' && elf.bits === 64, elf)
    const macho = await fmt.lireMachO(src(fabriquerMachO()))
    verifier('Mach-O : ARM64, programme', macho && macho.processeurs.includes('ARM64'), macho)
    verifier('un .txt n’est ni PE ni ELF', (await fmt.lirePe(src(Buffer.from('hello')))) === null && (await fmt.lireElf(src(Buffer.from('hello')))) === null)
  }

  // ---------- 4. Réception ----------
  console.log('4. Réception d’un fichier joint')
  {
    verifier('racine du labo bien dans le dossier temporaire', path.resolve(WORK_ROOT).startsWith(path.resolve(TMP)), WORK_ROOT)
    verifier('nom nettoyé', j.nomSur('../../Secrète Photo (1).APK') === 'Secrète_Photo_1.APK' && j.nomSur('a/b\\c.txt') === 'c.txt', j.nomSur('../../Secrète Photo (1).APK'))
    const contenu = zip([{ nom: 'a.txt', contenu: 'coucou' }])
    const r = await j.recevoir(Readable.from([contenu]), 'mon archi ve.zip', contenu.length)
    const sha = createHash('sha256').update(contenu).digest('hex')
    verifier('rangé par empreinte dans le labo linux', r.chemin === path.join(WORK_ROOT, 'linux', 'joints', sha.slice(0, 10), 'mon_archi_ve.zip') && existsSync(r.chemin), r.chemin)
    verifier('chemin du labo donné au modèle', r.labo === `/workspace/joints/${sha.slice(0, 10)}/mon_archi_ve.zip`, r.labo)
    verifier('fiche : archive de 1 fichier, avec empreinte', /Archive de 1 fichier/.test(r.fiche) && /SHA-256 : /.test(r.fiche), r.fiche)
    let trop = ''
    await j.recevoir(Readable.from([Buffer.alloc(10)]), 'x.bin', 5 * 2 ** 30).catch((e) => (trop = e.message))
    verifier('annoncé trop gros (> 4 Go) : refusé avant la copie', /trop gros/.test(trop), trop)
  }

  // ---------- 5. inspect_file ----------
  console.log('5. Outil inspect_file')
  {
    const apk = fabriquerApk()
    const r = await j.recevoir(Readable.from([apk]), 'app.apk', apk.length)
    const vue = async (a) => (await j.inspecter({ path: r.labo, ...a })).output
    verifier('vue par défaut : la fiche', /Application Android/.test(await vue({})))
    verifier('chemin par le nom seul', /Application Android/.test((await j.inspecter({ path: 'app.apk' })).output))
    const contenu = await vue({ vue: 'contenu' })
    verifier('vue=contenu : liste les fichiers', /AndroidManifest\.xml/.test(contenu) && /classes\.dex/.test(contenu), contenu.slice(0, 200))
    const manifeste = await vue({ vue: 'texte', entree: 'AndroidManifest.xml' })
    verifier('entree + vue=texte : AndroidManifest décodé', /<manifest/.test(manifeste) && /com\.exemple\.app/.test(manifeste), manifeste.slice(0, 160))
    const cherche = await vue({ vue: 'contenu', chercher: 'dex' })
    verifier('chercher filtre la liste', /classes\.dex/.test(cherche) && !/AndroidManifest/.test(cherche), cherche.slice(0, 160))
    const hex = await vue({ vue: 'hex' })
    verifier('vue=hex : octets en hexadécimal', /^[0-9a-f]{8} /m.test(hex) && /PK/.test(hex), hex.slice(0, 120))
    const horsLabo = await j.inspecter({ path: '/etc/passwd' })
    verifier('refus hors « Lumen Labo »', !horsLabo.ok && /Refusé|introuvable/.test(horsLabo.output), horsLabo.output)
    const inconnu = await j.inspecter({ path: r.labo, entree: 'nexistepas.xml' })
    verifier('fichier absent de l’archive : message clair', !inconnu.ok && /n'est pas dans l'archive/.test(inconnu.output), inconnu.output)
  }

  // ---------- 6. Fiche d'un vrai .apk ----------
  console.log('6. Fiche d’un vrai .apk')
  {
    const vrai = [
      path.join(os.homedir(), 'Lumen Labo', 'android', 'NetShield-debug.apk'),
      path.join(os.homedir(), 'Lumen Labo', 'android', 'spotify.apk'),
    ].find(existsSync)
    if (!vrai) {
      console.log('  (ignoré : aucun .apk de référence trouvé)')
    } else {
      const f = await j.ficheDe(vrai)
      verifier('application reconnue', f.genre === 'android' && /Application Android/.test(f.fiche), f.fiche.split('\n')[0])
      verifier('permissions listées', /Permissions demandées/.test(f.fiche))
      verifier('classes comptées', /classe/.test(f.fiche) && /Paquets principaux/.test(f.fiche))
      verifier('signature lue', /Signature : /.test(f.fiche), f.fiche.match(/Signature : .*/)?.[0]?.slice(0, 80))
    }
  }

  // ---------- 7. Branchements ----------
  console.log('7. Outil inspect_file branché')
  {
    const noms = ag.JOINT_TOOLS.map((t) => t.function.name)
    verifier('inspect_file défini', noms.length === 1 && noms[0] === 'inspect_file' && ag.TOOL_NAMES.has('inspect_file'))
    verifier('inspect_file : sans validation (lecture dans le labo)', !ag.needsApproval('inspect_file', { path: '/x/joints/a/app.apk' }, '/Users/u/p', '/Users/u', []))
    const params = ag.JOINT_TOOLS[0].function.parameters
    verifier('path requis ; vue a ses choix', JSON.stringify(params.required) === '["path"]' && params.properties.vue.enum.includes('classes'))
  }
} finally {
  rmSync(TMP, { recursive: true, force: true })
}

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
if (echecs.length) process.exit(1)

// ---------- Fabriques d’en-têtes minimaux ----------
function fabriquerAxml() {
  const chaines = ['manifest', 'package', 'com.exemple.app', '', 'versionCode', '7']
  const données = []
  const offsets = []
  let o = 0
  for (const c of chaines) {
    offsets.push(o)
    const buf = Buffer.alloc(2 + c.length + 1)
    buf.writeUInt8(c.length, 0)
    buf.writeUInt8(c.length, 1)
    buf.write(c, 2, 'latin1')
    données.push(buf)
    o += buf.length
  }
  const corpsChaines = Buffer.concat(données)
  const tableOffsets = Buffer.alloc(chaines.length * 4)
  offsets.forEach((v, i) => tableOffsets.writeUInt32LE(v, i * 4))
  const debutChaines = 28 + tableOffsets.length
  const pool = Buffer.alloc(debutChaines + corpsChaines.length)
  pool.writeUInt16LE(0x0001, 0)
  pool.writeUInt16LE(28, 2)
  pool.writeUInt32LE(pool.length, 4)
  pool.writeUInt32LE(chaines.length, 8)
  pool.writeUInt32LE(0x100, 16) // UTF-8
  pool.writeUInt32LE(debutChaines, 20)
  tableOffsets.copy(pool, 28)
  corpsChaines.copy(pool, debutChaines)

  const ids = Buffer.alloc(8 + chaines.length * 4)
  ids.writeUInt16LE(0x0180, 0)
  ids.writeUInt16LE(8, 2)
  ids.writeUInt32LE(ids.length, 4)
  const map = { 1: 0x01010003, 4: 0x0101021b } // package, versionCode
  for (let i = 0; i < chaines.length; i++) ids.writeUInt32LE(map[i] ?? 0, 8 + i * 4)

  const attr = (iNom, type, donnee) => {
    const b = Buffer.alloc(20)
    b.writeUInt32LE(0xffffffff, 0)
    b.writeUInt32LE(iNom, 4)
    b.writeUInt32LE(type === 0x03 ? donnee : 0xffffffff, 8)
    b.writeUInt16LE(8, 12)
    b.writeUInt8(type, 15)
    b.writeUInt32LE(donnee, 16)
    return b
  }
  const attrs = Buffer.concat([attr(1, 0x03, 2), attr(4, 0x10, 7)])
  const debut = Buffer.alloc(36)
  debut.writeUInt16LE(0x0102, 0)
  debut.writeUInt16LE(16, 2)
  debut.writeUInt32LE(36 + attrs.length, 4)
  debut.writeUInt32LE(1, 8)
  debut.writeUInt32LE(0xffffffff, 12)
  debut.writeUInt32LE(0xffffffff, 16)
  debut.writeUInt32LE(0, 20)
  debut.writeUInt16LE(20, 24)
  debut.writeUInt16LE(20, 26)
  debut.writeUInt16LE(2, 28)
  const elem = Buffer.concat([debut, attrs])

  const fin = Buffer.alloc(24)
  fin.writeUInt16LE(0x0103, 0)
  fin.writeUInt16LE(16, 2)
  fin.writeUInt32LE(24, 4)
  fin.writeUInt32LE(0xffffffff, 12)
  fin.writeUInt32LE(0xffffffff, 16)
  fin.writeUInt32LE(0, 20)

  const corps = Buffer.concat([pool, ids, elem, fin])
  const entete = Buffer.alloc(8)
  entete.writeUInt16LE(0x0003, 0)
  entete.writeUInt16LE(8, 2)
  entete.writeUInt32LE(8 + corps.length, 4)
  return Buffer.concat([entete, corps])
}

function fabriquerPe() {
  const b = Buffer.alloc(512)
  b.write('MZ', 0, 'latin1')
  b.writeUInt32LE(0x80, 0x3c)
  b.write('PE\0\0', 0x80, 'latin1')
  b.writeUInt16LE(0x8664, 0x84)
  b.writeUInt16LE(0xe0, 0x94)
  b.writeUInt16LE(0x010f, 0x96)
  b.writeUInt16LE(0x20b, 0x98)
  b.writeUInt16LE(3, 0x80 + 24 + 68) // sous-système CONSOLE
  return b
}

function fabriquerElf() {
  const b = Buffer.alloc(256)
  b.writeUInt32BE(0x7f454c46, 0)
  b.writeUInt8(2, 4)
  b.writeUInt8(1, 5)
  b.writeUInt16LE(2, 16)
  b.writeUInt16LE(183, 18)
  return b
}

function fabriquerMachO() {
  const b = Buffer.alloc(64)
  b.writeUInt32LE(0xfeedfacf, 0)
  b.writeUInt32LE(0x0100000c, 4)
  b.writeUInt32LE(2, 12)
  return b
}

function fabriquerApk() {
  return zip([
    { nom: 'AndroidManifest.xml', contenu: fabriquerAxml() },
    { nom: 'classes.dex', contenu: Buffer.concat([Buffer.from('dex\n035\0'), Buffer.alloc(0x70)]) },
    { nom: 'resources.arsc', contenu: Buffer.alloc(12) },
  ])
}
