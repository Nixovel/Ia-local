// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Lecture des formats de fichiers joints (agent/joints.ts) : archives zip (donc .apk, .jar, .ipa, .docx…), XML binaire et
 * ressources d'Android, code .dex, exécutables Windows / Linux / macOS, listes de propriétés d'Apple.
 *
 * Lecture seulement : rien n'est exécuté ni décompressé sur le disque. Ces fichiers viennent de n'importe où : chaque
 * taille et chaque position lue est bornée (une archive de 1 Ko peut annoncer 4 Go), et un contenu abîmé donne une
 * erreur claire ou un résultat partiel, jamais un blocage du pont.
 *
 * Aucune dépendance : testé par scripts/test-joints.mjs.
 */
import { X509Certificate } from 'node:crypto'
import type { FileHandle } from 'node:fs/promises'
import { inflateRaw } from 'node:zlib'

// ---------- Source d'octets : un fichier, ou un morceau déjà en mémoire ----------
export type Source = { taille: number; lire(pos: number, n: number): Promise<Buffer> }

export const sourceTampon = (b: Buffer): Source => ({
  taille: b.length,
  lire: async (pos, n) => b.subarray(Math.max(0, pos), Math.max(0, pos) + Math.max(0, n)),
})

export function sourceFichier(fh: FileHandle, taille: number): Source {
  return {
    taille,
    async lire(pos, n) {
      const debut = Math.max(0, pos)
      const voulu = Math.max(0, Math.min(n, taille - debut))
      const buf = Buffer.alloc(voulu)
      let lus = 0
      while (lus < voulu) {
        const { bytesRead } = await fh.read(buf, lus, voulu - lus, debut + lus)
        if (!bytesRead) break
        lus += bytesRead
      }
      return buf.subarray(0, lus)
    },
  }
}

/** Rend la main : le pont sert aussi les réponses du modèle, une longue analyse ne doit pas les figer. */
export const souffler = () => new Promise<void>((r) => setImmediate(r))

const u16 = (b: Buffer, o: number) => (o >= 0 && o + 2 <= b.length ? b.readUInt16LE(o) : 0)
const u32 = (b: Buffer, o: number) => (o >= 0 && o + 4 <= b.length ? b.readUInt32LE(o) : 0)
const u64 = (b: Buffer, o: number) => (o >= 0 && o + 8 <= b.length ? Number(b.readBigUInt64LE(o)) : 0)

// ---------- Zip ----------
export type Entree = { nom: string; methode: number; compresse: number; taille: number; position: number; chiffree: boolean }
export type Zip = { entrees: Entree[]; repertoire: number }

const CATALOGUE_MAX = 96 * 2 ** 20
const ENTREES_MAX = 300_000

/** Catalogue d'une archive zip (à la fin du fichier) ; null si ce n'en est pas une. Rien n'est décompressé. */
export async function lireZip(s: Source): Promise<Zip | null> {
  const n = Math.min(s.taille, 65_557)
  const fin = await s.lire(s.taille - n, n)
  let i = fin.length - 22
  while (i >= 0 && fin.readUInt32LE(i) !== 0x06054b50) i--
  if (i < 0) return null
  const ici = s.taille - n + i
  let taille = u32(fin, i + 12)
  let debut = u32(fin, i + 16)
  let decalage = 0
  if (debut === 0xffffffff || taille === 0xffffffff || u16(fin, i + 10) === 0xffff) {
    // zip64 : plus de 4 Go ou de 65 535 fichiers
    const loc = await s.lire(ici - 20, 20)
    if (u32(loc, 0) !== 0x07064b50) return null
    const z = await s.lire(u64(loc, 8), 56)
    if (u32(z, 0) !== 0x06064b50) return null
    taille = u64(z, 40)
    debut = u64(z, 48)
  } else {
    // Archive précédée d'autre chose (programme auto-extractible) : toutes les positions sont décalées d'autant
    decalage = Math.max(0, ici - taille - debut)
  }
  if (taille > CATALOGUE_MAX) throw new Error("catalogue de l'archive trop gros")
  const cat = await s.lire(debut + decalage, taille)
  const entrees: Entree[] = []
  let o = 0
  while (o + 46 <= cat.length && cat.readUInt32LE(o) === 0x02014b50 && entrees.length < ENTREES_MAX) {
    const ln = u16(cat, o + 28)
    const lx = u16(cat, o + 30)
    const e: Entree = {
      nom: cat.toString('utf8', o + 46, o + 46 + ln),
      methode: u16(cat, o + 10),
      compresse: u32(cat, o + 20),
      taille: u32(cat, o + 24),
      position: u32(cat, o + 42),
      chiffree: (u16(cat, o + 8) & 1) === 1,
    }
    // Champ zip64 : les tailles qui ne tiennent pas sur 32 bits, dans l'ordre
    for (let x = o + 46 + ln, stop = x + lx; x + 4 <= stop; x += 4 + u16(cat, x + 2)) {
      if (u16(cat, x) !== 1) continue
      let p = x + 4
      if (e.taille === 0xffffffff) {
        e.taille = u64(cat, p)
        p += 8
      }
      if (e.compresse === 0xffffffff) {
        e.compresse = u64(cat, p)
        p += 8
      }
      if (e.position === 0xffffffff) e.position = u64(cat, p)
    }
    e.position += decalage
    entrees.push(e)
    o += 46 + ln + lx + u16(cat, o + 32)
  }
  return { entrees, repertoire: debut + decalage }
}

/** Contenu d'un fichier de l'archive, `max` octets au plus une fois décompressé (au-delà : erreur). */
export async function lireEntree(s: Source, e: Entree, max = 64 * 2 ** 20): Promise<Buffer> {
  const tete = await s.lire(e.position, 30)
  if (u32(tete, 0) !== 0x04034b50) throw new Error(`« ${e.nom} » est illisible (archive abîmée)`)
  if (e.compresse > max || e.taille > max) throw new Error(`« ${e.nom} » est trop gros pour être lu ici (${e.taille} octets)`)
  const brut = await s.lire(e.position + 30 + u16(tete, 26) + u16(tete, 28), e.compresse)
  const protegee = `« ${e.nom} » est protégé par un mot de passe`
  if (e.methode === 0 && !e.chiffree) return brut
  if (e.methode !== 8) throw new Error(e.chiffree ? protegee : `« ${e.nom} » : méthode de compression ${e.methode} non gérée`)
  return new Promise((resolve, reject) =>
    inflateRaw(brut, { maxOutputLength: max }, (err, buf) =>
      err ? reject(new Error(e.chiffree ? protegee : `« ${e.nom} » ne se décompresse pas (${err.message})`)) : resolve(buf),
    ),
  )
}

// ---------- Android : chaînes, XML binaire ----------
type Chaines = { n: number; lire: (i: number) => string }
const VIDE: Chaines = { n: 0, lire: () => '' }

/** Réserve de chaînes d'Android (ResStringPool) : UTF-8 ou UTF-16. */
function reserve(b: Buffer, o: number): Chaines {
  const entete = u16(b, o + 2)
  const n = Math.min(u32(b, o + 8), Math.floor(b.length / 4))
  const utf8 = (u32(b, o + 16) & 0x100) !== 0
  const base = o + u32(b, o + 20)
  const vues = new Map<number, string>()
  const lire = (i: number): string => {
    if (i < 0 || i >= n) return ''
    const deja = vues.get(i)
    if (deja !== undefined) return deja
    let p = base + u32(b, o + entete + i * 4)
    let t = ''
    if (p < b.length) {
      if (utf8) {
        p += b[p] & 0x80 ? 2 : 1 // longueur en caractères
        let l = b[p] ?? 0
        if (l & 0x80) l = ((l & 0x7f) << 8) | (b[++p] ?? 0)
        p++
        t = b.toString('utf8', p, Math.min(b.length, p + l))
      } else {
        let l = u16(b, p)
        p += 2
        if (l & 0x8000) {
          l = ((l & 0x7fff) << 16) | u16(b, p)
          p += 2
        }
        t = b.toString('utf16le', p, Math.min(b.length, p + l * 2))
      }
    }
    vues.set(i, t)
    return t
  }
  return { n, lire }
}

export type Noeud = { nom: string; attrs: Record<string, string>; enfants: Noeud[]; texte?: string }

/** Attributs dont le nom est parfois effacé (applications protégées) : retrouvés par leur numéro officiel. */
const ATTRS: Record<number, string> = {
  0x01010000: 'theme', 0x01010001: 'label', 0x01010002: 'icon', 0x01010003: 'name', 0x01010006: 'permission', 0x01010009: 'protectionLevel',
  0x0101000f: 'debuggable', 0x01010010: 'exported', 0x01010018: 'authorities', 0x01010024: 'value', 0x01010025: 'resource',
  0x01010027: 'scheme', 0x01010028: 'host', 0x0101020c: 'minSdkVersion', 0x0101021b: 'versionCode', 0x0101021c: 'versionName',
  0x01010270: 'targetSdkVersion', 0x01010280: 'allowBackup', 0x0101028e: 'required', 0x010104ea: 'extractNativeLibs', 0x010104ec: 'usesCleartextTraffic',
  0x01010527: 'networkSecurityConfig',
}

const hex8 = (n: number) => `0x${n.toString(16).padStart(8, '0')}`

/** Valeur typée d'Android (Res_value). */
function valeurTypee(type: number, donnee: number, chaines: Chaines, resoudre?: (id: number) => string | null): string {
  if (type === 0x03) return chaines.lire(donnee)
  if (type === 0x01) return donnee ? (resoudre?.(donnee) ?? `@${hex8(donnee)}`) : '@null'
  if (type === 0x02) return `?${hex8(donnee)}`
  if (type === 0x10) return String(donnee | 0)
  if (type === 0x12) return donnee ? 'true' : 'false'
  if (type === 0x04) {
    const f = Buffer.alloc(4)
    f.writeUInt32LE(donnee)
    return String(Number(f.readFloatLE().toPrecision(6)))
  }
  if (type >= 0x1c && type <= 0x1f) return `#${donnee.toString(16).padStart(8, '0')}`
  return hex8(donnee)
}

export const estAxml = (b: Buffer) => b.length > 8 && u16(b, 0) === 0x0003 && u16(b, 2) === 8

/** XML binaire d'Android (AndroidManifest.xml et res/*.xml d'un .apk) : son arbre. `resoudre` : texte d'une ressource. */
export function lireAxml(b: Buffer, resoudre?: (id: number) => string | null): Noeud | null {
  if (!estAxml(b)) return null
  let chaines = VIDE
  let ids: number[] = []
  const racine: Noeud = { nom: '', attrs: {}, enfants: [] }
  const pile: Noeud[] = [racine]
  let noeuds = 0
  for (let o = 8; o + 8 <= b.length; ) {
    const type = u16(b, o)
    const entete = u16(b, o + 2)
    const taille = u32(b, o + 4)
    if (taille < 8 || o + taille > b.length) break
    const corps = o + entete
    if (type === 0x0001) chaines = reserve(b, o)
    else if (type === 0x0180) ids = Array.from({ length: Math.floor((taille - entete) / 4) }, (_, i) => u32(b, corps + i * 4))
    else if (type === 0x0102) {
      if (++noeuds > 200_000 || pile.length > 400) break
      const nd: Noeud = { nom: chaines.lire(u32(b, corps + 4)), attrs: {}, enfants: [] }
      const premier = corps + u16(b, corps + 8)
      const pas = u16(b, corps + 10) || 20
      for (let k = 0, nb = u16(b, corps + 12); k < nb; k++) {
        const a = premier + k * pas
        if (a + 20 > o + taille) break
        const iNom = u32(b, a + 4)
        const nom = chaines.lire(iNom) || ATTRS[ids[iNom]] || (ids[iNom] ? hex8(ids[iNom]) : `attribut${k}`)
        nd.attrs[nom] = valeurTypee(b[a + 15], u32(b, a + 16), chaines, resoudre)
      }
      pile[pile.length - 1].enfants.push(nd)
      pile.push(nd)
    } else if (type === 0x0103 && pile.length > 1) pile.pop()
    else if (type === 0x0104) pile[pile.length - 1].texte = `${pile[pile.length - 1].texte ?? ''}${chaines.lire(u32(b, corps))}`
    o += taille
  }
  return racine.enfants[0] ?? null
}

const xml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;')
/** L'arbre, réécrit en XML lisible. */
export function xmlLisible(n: Noeud, marge = ''): string {
  const attrs = Object.entries(n.attrs).map(([k, v]) => ` ${k}="${xml(v)}"`).join('')
  const texte = n.texte?.trim() ? xml(n.texte.trim()) : ''
  if (!n.enfants.length) return texte ? `${marge}<${n.nom}${attrs}>${texte}</${n.nom}>` : `${marge}<${n.nom}${attrs}/>`
  return [`${marge}<${n.nom}${attrs}>`, ...(texte ? [`${marge}  ${texte}`] : []), ...n.enfants.map((e) => xmlLisible(e, `${marge}  `)), `${marge}</${n.nom}>`].join('\n')
}

/** Table des ressources d'un .apk (resources.arsc) : le texte d'un identifiant (@0x7f090001 → « NetShield »). */
export function tableRessources(b: Buffer): (id: number) => string | null {
  let globales = VIDE
  const types = new Map<number, number[]>() // (paquet << 8 | type) → positions de ses tables, une par langue ou écran
  const bloc = (debut: number, stop: number, paquet: number | null) => {
    for (let o = debut; o + 8 <= stop; ) {
      const type = u16(b, o)
      const entete = u16(b, o + 2)
      const taille = u32(b, o + 4)
      if (taille < 8 || o + taille > stop) break
      if (type === 0x0001 && paquet === null) globales = reserve(b, o)
      else if (type === 0x0200 && paquet === null) bloc(o + entete, o + taille, u32(b, o + 8) & 0xff)
      else if (type === 0x0201 && paquet !== null) {
        const cle = (paquet << 8) | b[o + 8]
        const l = types.get(cle)
        if (l) l.push(o)
        else types.set(cle, [o])
      }
      o += taille
    }
  }
  if (u16(b, 0) === 0x0002) bloc(u16(b, 2), b.length, null)

  const valeurDans = (o: number, rang: number): { type: number; donnee: number } | null => {
    const drapeaux = b[o + 9]
    const nb = u32(b, o + 12)
    const table = o + u16(b, o + 2)
    let dec = -1
    if (drapeaux & 1) {
      // Table creuse : (rang, position / 4)
      for (let i = 0; i < Math.min(nb, 65_536); i++)
        if (u16(b, table + i * 4) === rang) {
          dec = u16(b, table + i * 4 + 2) * 4
          break
        }
    } else if (rang < nb) {
      const v = drapeaux & 2 ? u16(b, table + rang * 2) : u32(b, table + rang * 4)
      dec = drapeaux & 2 ? (v === 0xffff ? -1 : v * 4) : v === 0xffffffff ? -1 : v
    }
    if (dec < 0) return null
    const e = o + u32(b, o + 16) + dec
    const f = u16(b, e + 2)
    if (f & 8) return { type: f >> 8, donnee: u32(b, e + 4) } // entrée compacte
    return f & 1 ? null : { type: b[e + u16(b, e) + 3], donnee: u32(b, e + u16(b, e) + 4) } // f & 1 : style, liste…
  }
  /** Réglage par défaut (aucune langue, aucun écran particulier) : celui qu'on montre en premier. */
  const parDefaut = (o: number) => {
    const t = Math.min(u32(b, o + 20), 64)
    for (let i = 4; i < t; i++) if (b[o + 20 + i]) return false
    return true
  }
  const resoudre = (id: number, saut = 0): string | null => {
    const tables = types.get(((id >>> 24) << 8) | ((id >>> 16) & 0xff)) ?? []
    for (const o of [...tables.filter(parDefaut), ...tables.filter((t) => !parDefaut(t))]) {
      const v = valeurDans(o, id & 0xffff)
      if (!v) continue
      if (v.type === 0x01) return saut < 8 ? resoudre(v.donnee, saut + 1) : null
      return valeurTypee(v.type, v.donnee, globales)
    }
    return null
  }
  return (id) => resoudre(id)
}

// ---------- Android : code .dex ----------
export type Dex = { version: string; nbChaines: number; nbMethodes: number; nbClasses: number; chaine: (i: number) => string; classe: (i: number) => string }

export const estDex = (b: Buffer) => b.length > 0x70 && b.toString('latin1', 0, 4) === 'dex\n'

export function lireDex(b: Buffer): Dex | null {
  if (!estDex(b)) return null
  const borne = (n: number, pas: number) => Math.min(n, Math.floor(b.length / pas))
  const nbChaines = borne(u32(b, 0x38), 4)
  const chaines = u32(b, 0x3c)
  const types = u32(b, 0x44)
  const classes = u32(b, 0x64)
  const chaine = (i: number): string => {
    if (i < 0 || i >= nbChaines) return ''
    let p = u32(b, chaines + i * 4)
    while (p < b.length && b[p] & 0x80) p++ // longueur (uleb128)
    const debut = p + 1
    const fin = b.indexOf(0, debut)
    return b.toString('utf8', debut, fin < 0 ? Math.min(b.length, debut + 4096) : fin)
  }
  return {
    version: b.toString('latin1', 4, 7),
    nbChaines,
    nbMethodes: borne(u32(b, 0x58), 8),
    nbClasses: borne(u32(b, 0x60), 32),
    chaine,
    // « Lcom/exemple/MainActivity; » → com.exemple.MainActivity
    classe: (i) => chaine(u32(b, types + u32(b, classes + i * 32) * 4)).replace(/^L|;$/g, '').replace(/\//g, '.'),
  }
}

// ---------- Signature d'un .apk ----------
export type SignatureApk = { schemas: string[]; sujet?: string; empreinte?: string; debug?: boolean }

/** Schémas de signature (v1, v2, v3) et certificat du signataire, lu dans le bloc qui précède le catalogue du zip. */
export async function signatureApk(s: Source, z: Zip): Promise<SignatureApk> {
  const schemas: string[] = []
  if (z.entrees.some((e) => /^META-INF\/[^/]+\.(RSA|DSA|EC)$/i.test(e.nom))) schemas.push('v1')
  const r: SignatureApk = { schemas }
  const pied = await s.lire(z.repertoire - 24, 24)
  if (pied.toString('latin1', 8, 24) !== 'APK Sig Block 42') return r
  const taille = u64(pied, 0)
  if (taille < 24 || taille > 32 * 2 ** 20 || taille > z.repertoire) return r
  const bloc = await s.lire(z.repertoire - taille, taille - 24)
  for (let o = 0; o + 12 <= bloc.length; ) {
    const l = u64(bloc, o)
    const id = u32(bloc, o + 8)
    const v = id === 0x7109871a ? 'v2' : id === 0xf05368c0 ? 'v3' : id === 0x1b93ad61 ? 'v3.1' : ''
    if (v) {
      schemas.push(v)
      if (!r.empreinte) {
        // signataires[ signataire[ données signées[ empreintes[], certificats[ certificat, … ] ] ] ] : longueurs sur 4 octets
        const signees = o + 12 + 4 + 4 + 4
        const certs = signees + 4 + u32(bloc, signees)
        const n = u32(bloc, certs + 4)
        try {
          const c = new X509Certificate(bloc.subarray(certs + 8, certs + 8 + n))
          r.sujet = c.subject.split('\n').join(', ')
          r.empreinte = c.fingerprint256.replace(/:/g, '').toLowerCase()
          r.debug = /CN=Android Debug/i.test(c.subject)
        } catch {
          /* certificat illisible : les schémas suffisent */
        }
      }
    }
    if (l < 4) break
    o += 8 + l
  }
  schemas.sort()
  return r
}

// ---------- Windows (PE) ----------
export type Pe = {
  machine: string; dll: boolean; fenetre: boolean; dotnet: boolean; signe: boolean; date: string | null
  sections: { nom: string; taille: number }[]; imports: string[]; proprietes: Record<string, string>
}

const MACHINES_PE: Record<number, string> = { 0x14c: 'x86 (32 bits)', 0x8664: 'x64', 0xaa64: 'ARM64', 0x1c4: 'ARM 32 bits' }

export async function lirePe(s: Source): Promise<Pe | null> {
  const t = await s.lire(0, 8192)
  if (t.toString('latin1', 0, 2) !== 'MZ') return null
  const pe = u32(t, 0x3c)
  if (pe + 264 > t.length || t.toString('latin1', pe, pe + 4) !== 'PE\0\0') return null
  const opt = pe + 24
  const large = u16(t, opt) === 0x20b
  const rep = opt + (large ? 112 : 96)
  const repertoire = (i: number) => ({ rva: u32(t, rep + i * 8), taille: u32(t, rep + i * 8 + 4) })
  const secs = Array.from({ length: Math.min(u16(t, pe + 6), 96) }, (_, i) => {
    const o = opt + u16(t, pe + 20) + i * 40
    return { nom: t.toString('latin1', o, o + 8).split('\0')[0], taille: u32(t, o + 16), rva: u32(t, o + 12), virtuelle: u32(t, o + 8), pos: u32(t, o + 20) }
  })
  const enFichier = (rva: number) => {
    const x = secs.find((c) => rva >= c.rva && rva < c.rva + Math.max(c.virtuelle, c.taille))
    return x ? rva - x.rva + x.pos : -1
  }
  const imports: string[] = []
  const imp = enFichier(repertoire(1).rva)
  if (repertoire(1).rva && imp > 0) {
    const table = await s.lire(imp, 20 * 400)
    for (let o = 0; o + 20 <= table.length; o += 20) {
      const nom = enFichier(u32(table, o + 12))
      if (nom <= 0) break
      const dll = (await s.lire(nom, 128)).toString('latin1').split('\0')[0]
      if (/^[\w.-]{3,}$/.test(dll)) imports.push(dll)
    }
  }
  // Propriétés (nom du produit, éditeur, version) : textes UTF-16 de la ressource de version
  const proprietes: Record<string, string> = {}
  const rsrc = secs.find((x) => x.nom === '.rsrc')
  if (rsrc) {
    const b = await s.lire(rsrc.pos, Math.min(rsrc.taille, 24 * 2 ** 20))
    for (const cle of ['ProductName', 'FileDescription', 'CompanyName', 'FileVersion', 'OriginalFilename']) {
      const motif = Buffer.from(`${cle}\0`, 'utf16le')
      let i = b.indexOf(motif)
      if (i < 0) continue
      i += motif.length
      while (i + 1 < b.length && b.readUInt16LE(i) === 0) i += 2
      let j = i
      while (j + 1 < b.length && b.readUInt16LE(j) !== 0 && j - i < 400) j += 2
      const v = b.toString('utf16le', i, j).trim()
      if (v && !/\p{Cc}/u.test(v)) proprietes[cle] = v
    }
  }
  const horodatage = u32(t, pe + 8) * 1000
  return {
    machine: MACHINES_PE[u16(t, pe + 4)] ?? `processeur ${hex8(u16(t, pe + 4))}`,
    dll: (u16(t, pe + 22) & 0x2000) !== 0,
    fenetre: u16(t, opt + 68) === 2,
    dotnet: repertoire(14).rva !== 0,
    signe: repertoire(4).rva !== 0 && repertoire(4).taille > 0,
    // Compilations reproductibles : une empreinte à la place de la date (souvent hors de toute plage crédible)
    date: horodatage > Date.UTC(1995, 0) && horodatage < Date.now() ? new Date(horodatage).toISOString().slice(0, 10) : null,
    sections: secs.map(({ nom, taille }) => ({ nom, taille })),
    imports,
    proprietes,
  }
}

// ---------- Linux (ELF) ----------
export type Elf = { machine: string; genre: string; bits: 32 | 64; bibliotheques: string[]; interprete: string | null }
const MACHINES_ELF: Record<number, string> = { 3: 'x86 (32 bits)', 8: 'MIPS', 40: 'ARM 32 bits', 62: 'x86-64', 183: 'ARM64', 243: 'RISC-V' }
const GENRES_ELF: Record<number, string> = { 1: 'fichier objet', 2: 'programme', 3: 'bibliothèque ou programme (PIE)', 4: 'image mémoire' }

export async function lireElf(s: Source): Promise<Elf | null> {
  const t = await s.lire(0, 64)
  if (t.length < 52 || t.readUInt32BE(0) !== 0x7f454c46) return null
  const large = t[4] === 2
  const r: Elf = {
    machine: MACHINES_ELF[u16(t, 18)] ?? `processeur n° ${u16(t, 18)}`,
    genre: GENRES_ELF[u16(t, 16)] ?? 'fichier',
    bits: large ? 64 : 32,
    bibliotheques: [],
    interprete: null,
  }
  if (t[5] !== 1) return { ...r, machine: 'processeur gros-boutiste', genre: 'fichier' }
  const pas = u16(t, large ? 54 : 42)
  const nb = Math.min(u16(t, large ? 56 : 44), 64)
  const ph = await s.lire(large ? u64(t, 32) : u32(t, 28), pas * nb)
  const segs = Array.from({ length: nb }, (_, i) => {
    const o = i * pas
    return large
      ? { type: u32(ph, o), pos: u64(ph, o + 8), adr: u64(ph, o + 16), taille: u64(ph, o + 32) }
      : { type: u32(ph, o), pos: u32(ph, o + 4), adr: u32(ph, o + 8), taille: u32(ph, o + 16) }
  })
  const enFichier = (adr: number) => {
    const x = segs.find((g) => g.type === 1 && adr >= g.adr && adr < g.adr + g.taille)
    return x ? adr - x.adr + x.pos : -1
  }
  const texteA = async (p: number) => (await s.lire(p, 256)).toString('utf8').split('\0')[0]
  const interp = segs.find((g) => g.type === 3)
  if (interp) r.interprete = await texteA(interp.pos)
  const dyn = segs.find((g) => g.type === 2)
  if (dyn) {
    const d = await s.lire(dyn.pos, Math.min(dyn.taille, 64 * 1024))
    const l = large ? 16 : 8
    const lignes = Array.from({ length: Math.floor(d.length / l) }, (_, i) => (large ? [u64(d, i * l), u64(d, i * l + 8)] : [u32(d, i * l), u32(d, i * l + 4)]))
    const noms = enFichier(lignes.find(([k]) => k === 5)?.[1] ?? -1)
    if (noms >= 0) for (const [k, v] of lignes) if (k === 1 && r.bibliotheques.length < 80) r.bibliotheques.push(await texteA(noms + v))
  }
  return r
}

// ---------- macOS, iOS (Mach-O) ----------
export type MachO = { processeurs: string[]; genre: string; bibliotheques: string[] }
const CPU_MACHO: Record<number, string> = { 0x01000007: 'x86-64', 0x0100000c: 'ARM64', 7: 'x86 (32 bits)', 12: 'ARM 32 bits' }
const GENRES_MACHO: Record<number, string> = { 2: 'programme', 6: 'bibliothèque', 8: 'module', 9: 'bibliothèque système', 10: 'symboles de débogage', 11: 'extension du noyau' }
const nomCpu = (n: number) => CPU_MACHO[n] ?? `processeur ${hex8(n)}`

export async function lireMachO(s: Source): Promise<MachO | null> {
  const t = await s.lire(0, 4096)
  if (t.length < 32) return null
  let base = 0
  let processeurs: string[] = []
  if (t.readUInt32BE(0) === 0xcafebabe) {
    // Même signature que les .class de Java : un Mach-O universel n'a que quelques architectures
    const nb = t.readUInt32BE(4)
    if (!nb || nb > 12) return null
    processeurs = Array.from({ length: nb }, (_, i) => nomCpu(t.readUInt32BE(8 + i * 20)))
    base = t.readUInt32BE(16)
  }
  const m = await s.lire(base, 32)
  const magie = u32(m, 0)
  if (magie !== 0xfeedfacf && magie !== 0xfeedface) return null
  if (!processeurs.length) processeurs = [nomCpu(u32(m, 4))]
  const cmds = await s.lire(base + (magie === 0xfeedfacf ? 32 : 28), Math.min(u32(m, 20), 2 ** 20))
  const bibliotheques: string[] = []
  for (let o = 0, i = 0; i < Math.min(u32(m, 16), 4000) && o + 8 <= cmds.length; i++) {
    const c = u32(cmds, o) & 0x7fffffff
    const l = u32(cmds, o + 4)
    if (l < 8) break
    if (c === 0xc || c === 0x18 || c === 0x1f) bibliotheques.push(cmds.subarray(o + u32(cmds, o + 8), o + l).toString('utf8').split('\0')[0])
    o += l
  }
  return { processeurs, genre: GENRES_MACHO[u32(m, 12)] ?? 'fichier', bibliotheques }
}

// ---------- Liste de propriétés binaire d'Apple (Info.plist d'un .ipa) ----------
export const estBplist = (b: Buffer) => b.toString('latin1', 0, 8) === 'bplist00'

export function lireBplist(b: Buffer): unknown {
  if (!estBplist(b) || b.length < 40) return null
  const p = b.length - 32
  const tPos = b[p + 6]
  const tRef = b[p + 7]
  const nb = Number(b.readBigUInt64BE(p + 8))
  const racine = Number(b.readBigUInt64BE(p + 16))
  const table = Number(b.readBigUInt64BE(p + 24))
  const entier = (o: number, n: number) => {
    let v = 0
    for (let i = 0; i < n; i++) v = v * 256 + (b[o + i] ?? 0)
    return v
  }
  let lus = 0
  const objet = (i: number, prof: number): unknown => {
    if (i >= nb || prof > 40 || ++lus > 100_000) return null
    let o = entier(table + i * tPos, tPos)
    const tete = b[o++] ?? 0
    const genre = tete >> 4
    let n = tete & 15
    if (genre === 0) return n === 9 ? true : n === 8 ? false : null
    if (genre === 1) return entier(o, 1 << n)
    if (genre === 2) return o + 8 > b.length ? null : n === 3 ? b.readDoubleBE(o) : b.readFloatBE(o)
    if (genre === 3) return o + 8 > b.length ? null : new Date(Date.UTC(2001, 0) + b.readDoubleBE(o) * 1000).toString()
    if (n === 15) {
      const l = 1 << ((b[o] ?? 0) & 15)
      n = entier(o + 1, l)
      o += 1 + l
    }
    if (genre === 4) return `(${n} octets)`
    if (genre === 5) return b.toString('latin1', o, o + n)
    if (genre === 6) {
      const t = b.subarray(o, o + n * 2)
      return Buffer.from(t.subarray(0, t.length & ~1)).swap16().toString('utf16le') // tronqué : nombre pair d'octets
    }
    const max = Math.min(n, 10_000)
    const ref = (k: number) => objet(entier(o + k * tRef, tRef), prof + 1)
    if (genre === 10) return Array.from({ length: max }, (_, k) => ref(k))
    if (genre === 13) return Object.fromEntries(Array.from({ length: max }, (_, k) => [String(ref(k)), ref(n + k)]))
    return null
  }
  return objet(racine, 0)
}

// ---------- Textes lisibles dans un fichier binaire ----------
const lisible = (c: number) => (c >= 0x20 && c < 0x7f) || c === 9
/**
 * Suites d'au moins `min` caractères lisibles (ASCII, et UTF-16 des programmes Windows), dans l'ordre, sans doublon.
 * `garder` filtre ; `max` s'arrête dès qu'il y en a assez. Rend la main tous les 4 Mo.
 */
export async function chainesLisibles(b: Buffer, o: { min?: number; garder?: (s: string) => boolean; max?: number } = {}): Promise<string[]> {
  const min = o.min ?? 5
  const max = o.max ?? 100_000
  const vues = new Set<string>()
  const ajouter = (debut: number, fin: number, code: 'latin1' | 'utf16le') => {
    const t = b.toString(code, debut, Math.min(fin, debut + 8000)).trim()
    if (t.length >= min && (!o.garder || o.garder(t))) vues.add(t)
  }
  let d8 = -1
  let d16 = -1
  for (let i = 0; i <= b.length && vues.size < max; i++) {
    if ((i & 0x3fffff) === 0x3fffff) await souffler()
    const c = i < b.length ? b[i] : 0
    if (lisible(c)) {
      if (d8 < 0) d8 = i
    } else if (d8 >= 0) {
      if (i - d8 >= min) ajouter(d8, i, 'latin1')
      d8 = -1
    }
    // UTF-16 : un caractère lisible suivi d'un octet nul, répété
    if (d16 < 0) {
      if (lisible(c) && b[i + 1] === 0 && lisible(b[i + 2] ?? 0) && b[i + 3] === 0) d16 = i
    } else if ((i - d16) % 2 === 0 && !(lisible(c) && b[i + 1] === 0)) {
      if ((i - d16) / 2 >= min) ajouter(d16, i, 'utf16le')
      d16 = -1
    }
  }
  return [...vues]
}
