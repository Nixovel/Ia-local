// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * PDF, sans bibliothèque :
 *  - lirePdf : le texte d'un PDF, page par page (objets et flux d'objets, FlateDecode, polices simples en WinAnsi ou
 *    avec /Differences, polices composées avec leur table ToUnicode, formulaires XObject). Un PDF scanné (des images
 *    seulement) n'a pas de texte : la lecture le dit ;
 *  - creerPdf : un PDF A4 à partir d'un titre et d'un texte en Markdown (titres, paragraphes, listes, gras, tableaux
 *    simples), en Helvetica (polices standard : rien à embarquer), accents français compris (WinAnsi), pages
 *    numérotées.
 * Utilisé par l'appli : fichiers joints à un message (texte extrait pour le modèle) et outil creer_pdf.
 */

// ---------- octets et textes

const latin1 = (b: Uint8Array, a = 0, z = b.length): string => {
  let s = ''
  for (let i = a; i < z; i += 8192) s += String.fromCharCode(...b.subarray(i, Math.min(z, i + 8192)))
  return s
}
const winAnsi = new TextDecoder('windows-1252')
const macRoman = new TextDecoder('macintosh')

async function inflate(data: Uint8Array): Promise<Uint8Array> {
  for (const format of ['deflate', 'deflate-raw'] as const) {
    try {
      const flux = new Blob([data as BlobPart]).stream().pipeThrough(new DecompressionStream(format))
      return new Uint8Array(await new Response(flux).arrayBuffer())
    } catch {
      /* format suivant */
    }
  }
  return new Uint8Array(0)
}

// ---------- objets PDF

type Ref = { ref: number }
type Nom = { nom: string }
type Valeur = number | boolean | null | string | Nom | Ref | Valeur[] | Dict
type Dict = { [cle: string]: Valeur }
type Objet = { valeur: Valeur; flux?: Uint8Array }

const estRef = (v: unknown): v is Ref => typeof v === 'object' && v !== null && 'ref' in v
const estNom = (v: unknown): v is Nom => typeof v === 'object' && v !== null && 'nom' in v
const estDict = (v: unknown): v is Dict => typeof v === 'object' && v !== null && !Array.isArray(v) && !estRef(v) && !estNom(v)
/** La valeur si c'est un dictionnaire, sinon un dictionnaire vide */
const dict = (v: unknown): Dict => (estDict(v) ? (v as Dict) : {})

/** Lit une valeur PDF à partir de `i` dans `s` (latin1) ; rend la valeur et la position après elle. */
function lireValeur(s: string, i: number): [Valeur, number] {
  const blanc = (c: string) => c === ' ' || c === '\n' || c === '\r' || c === '\t' || c === '\f' || c === '\0'
  const sauter = () => {
    for (;;) {
      while (i < s.length && blanc(s[i])) i++
      if (s[i] === '%') while (i < s.length && s[i] !== '\n' && s[i] !== '\r') i++
      else return
    }
  }
  sauter()
  const c = s[i]
  if (c === '<' && s[i + 1] === '<') {
    i += 2
    const d: Dict = {}
    for (;;) {
      sauter()
      if (s[i] === '>' && s[i + 1] === '>') return [d, i + 2]
      if (i >= s.length) return [d, i]
      const [cle, j] = lireValeur(s, i)
      const [v, k] = lireValeur(s, j)
      if (estNom(cle)) d[cle.nom] = v
      i = k
    }
  }
  if (c === '[') {
    i++
    const a: Valeur[] = []
    for (;;) {
      sauter()
      if (s[i] === ']' || i >= s.length) return [a, i + 1]
      const [v, j] = lireValeur(s, i)
      a.push(v)
      i = j
    }
  }
  if (c === '/') {
    let j = i + 1
    while (j < s.length && !blanc(s[j]) && !'/[]<>(){}%'.includes(s[j])) j++
    return [{ nom: s.slice(i + 1, j).replace(/#([0-9a-fA-F]{2})/g, (_, h) => String.fromCharCode(parseInt(h, 16))) }, j]
  }
  if (c === '(') {
    let j = i + 1
    let prof = 1
    let r = ''
    while (j < s.length && prof > 0) {
      const x = s[j]
      if (x === '\\') {
        const y = s[j + 1]
        const echap: Record<string, string> = { n: '\n', r: '\r', t: '\t', b: '\b', f: '\f', '(': '(', ')': ')', '\\': '\\' }
        if (y in echap) (r += echap[y]), (j += 2)
        else if (/[0-7]/.test(y)) {
          const m = /^[0-7]{1,3}/.exec(s.slice(j + 1, j + 4))![0]
          r += String.fromCharCode(parseInt(m, 8) & 255)
          j += 1 + m.length
        } else if (y === '\r' || y === '\n') j += y === '\r' && s[j + 2] === '\n' ? 3 : 2
        else (r += y), (j += 2)
        continue
      }
      if (x === '(') prof++
      if (x === ')' && --prof === 0) break
      r += x
      j++
    }
    return [r, j + 1]
  }
  if (c === '<') {
    const j = s.indexOf('>', i)
    const h = s.slice(i + 1, j).replace(/\s+/g, '')
    let r = ''
    for (let k = 0; k < h.length; k += 2) r += String.fromCharCode(parseInt(h[k] + (h[k + 1] ?? '0'), 16))
    return [r, j + 1]
  }
  // nombre, référence « 12 0 R », true/false/null, ou opérateur
  const m = /^[^\s/[\]<>(){}%]+/.exec(s.slice(i, i + 64))
  if (!m) return [null, i + 1]
  const t = m[0]
  if (/^[+-]?(\d+\.?\d*|\.\d+)$/.test(t)) {
    const ref = /^\s+(\d+)\s+R(?![A-Za-z])/.exec(s.slice(i + t.length, i + t.length + 16))
    if (ref && /^\d+$/.test(t)) return [{ ref: Number(t) }, i + t.length + ref[0].length]
    return [Number(t), i + t.length]
  }
  if (t === 'true' || t === 'false') return [t === 'true', i + t.length]
  if (t === 'null') return [null, i + t.length]
  return [{ nom: `op:${t}` }, i + t.length]
}

class Document {
  objets = new Map<number, Objet>()
  readonly octets: Uint8Array
  constructor(octets: Uint8Array) {
    this.octets = octets
  }

  async ouvrir() {
    const s = latin1(this.octets)
    const re = /(\d+)\s+(\d+)\s+obj\b/g
    let m: RegExpExecArray | null
    while ((m = re.exec(s))) {
      const debut = m.index + m[0].length
      const [valeur, j] = lireValeur(s, debut)
      let flux: Uint8Array | undefined
      const apres = /^\s*stream\r?\n/.exec(s.slice(j, j + 16))
      if (apres) {
        const a = j + apres[0].length
        const longueur = typeof dict(valeur).Length === 'number' ? (dict(valeur).Length as number) : -1
        let z = longueur >= 0 && s.slice(a + longueur, a + longueur + 20).includes('endstream') ? a + longueur : s.indexOf('endstream', a)
        if (z < 0) z = s.length
        if (longueur < 0 || z !== a + longueur) while (z > a && (s[z - 1] === '\n' || s[z - 1] === '\r')) z--
        flux = this.octets.subarray(a, z)
        re.lastIndex = z
      }
      this.objets.set(Number(m[1]), { valeur, flux })
    }
    // flux d'objets (PDF 1.5) : les objets compressés qu'ils contiennent
    for (const o of [...this.objets.values()]) {
      const od = dict(o.valeur)
      if (!estNom(od.Type) || od.Type.nom !== 'ObjStm' || !o.flux) continue
      const d = latin1(await this.decoder(o))
      const n = Number(od.N)
      const premier = Number(od.First)
      const tete = d.slice(0, premier).trim().split(/\s+/).map(Number)
      for (let k = 0; k < n; k++) {
        const num = tete[2 * k]
        if (!this.objets.has(num)) this.objets.set(num, { valeur: lireValeur(d, premier + tete[2 * k + 1])[0] })
      }
    }
  }

  get(v: Valeur | undefined): Valeur | undefined {
    for (let k = 0; k < 16 && estRef(v); k++) v = this.objets.get(v.ref)?.valeur
    return v
  }

  objet(v: Valeur | undefined): Objet | undefined {
    return estRef(v) ? this.objets.get(v.ref) : undefined
  }

  async decoder(o: Objet): Promise<Uint8Array> {
    if (!o.flux) return new Uint8Array(0)
    const d = dict(o.valeur)
    const filtre = this.get(d.Filter)
    const filtres = (Array.isArray(filtre) ? filtre : filtre ? [filtre] : []).map((f) => (estNom(f) ? f.nom : ''))
    let b = o.flux
    for (const f of filtres) {
      if (f === 'FlateDecode' || f === 'Fl') b = await inflate(b)
      else return new Uint8Array(0) // images (DCT…) ou filtres rares : pas du texte
    }
    return b
  }

  /** Les pages dans l'ordre, avec leurs ressources (héritées de l'arbre des pages) */
  pages(): { page: Dict; ressources: Dict }[] {
    const sortie: { page: Dict; ressources: Dict }[] = []
    const catalogue = [...this.objets.values()].map((o) => dict(o.valeur)).find((v) => estNom(v.Type) && v.Type.nom === 'Catalog')
    const parcourir = (n: Valeur | undefined, ressources: Dict, vus: Set<Valeur>) => {
      const v = this.get(n)
      if (!estDict(v) || vus.has(v) || sortie.length > 2000) return
      const d = v as Dict
      vus.add(d)
      const r = (this.get(d.Resources) as Dict | undefined) ?? ressources
      const enfants = this.get(d.Kids)
      if (Array.isArray(enfants)) for (const e of enfants) parcourir(e, r, vus)
      else sortie.push({ page: d, ressources: r })
    }
    if (catalogue) parcourir(catalogue.Pages, {}, new Set())
    if (!sortie.length)
      for (const o of this.objets.values()) {
        const p = dict(o.valeur)
        if (estNom(p.Type) && p.Type.nom === 'Page') sortie.push({ page: p, ressources: dict(this.get(p.Resources)) })
      }
    return sortie
  }
}

// ---------- polices : codes → texte

const NOMS_GLYPHES: Record<string, string> = {
  space: ' ', eacute: 'é', egrave: 'è', ecircumflex: 'ê', edieresis: 'ë', agrave: 'à', acircumflex: 'â', adieresis: 'ä', ccedilla: 'ç',
  icircumflex: 'î', idieresis: 'ï', ocircumflex: 'ô', odieresis: 'ö', ugrave: 'ù', ucircumflex: 'û', udieresis: 'ü', oe: 'œ', OE: 'Œ',
  Eacute: 'É', Egrave: 'È', Agrave: 'À', Ccedilla: 'Ç', quoteright: '’', quoteleft: '‘', quotedblleft: '“', quotedblright: '”',
  guillemotleft: '«', guillemotright: '»', endash: '–', emdash: '—', ellipsis: '…', bullet: '•', Euro: '€', degree: '°', hyphen: '-',
  period: '.', comma: ',', colon: ':', semicolon: ';', exclam: '!', question: '?', parenleft: '(', parenright: ')', quotesingle: "'",
  fi: 'fi', fl: 'fl', ff: 'ff', ffi: 'ffi', ffl: 'ffl',
}

type Police = { decoder: (codes: string) => string }

async function police(doc: Document, ref: Valeur | undefined): Promise<Police> {
  const d = dict(doc.get(ref))
  const composee = estNom(d.Subtype) && d.Subtype.nom === 'Type0'
  // table ToUnicode
  const tu = doc.objet(d.ToUnicode)
  if (tu) {
    const cmap = latin1(await doc.decoder(tu))
    const table = new Map<number, string>()
    let largeur = composee ? 2 : 1
    const espace = /begincodespacerange([\s\S]*?)endcodespacerange/.exec(cmap)
    if (espace) {
      const h = /<([0-9a-fA-F]+)>/.exec(espace[1])
      if (h) largeur = h[1].length / 2
    }
    const versTexte = (h: string) => {
      if (h.length <= 2) return String.fromCharCode(parseInt(h || '0', 16))
      let r = ''
      for (let k = 0; k + 4 <= h.length; k += 4) r += String.fromCharCode(parseInt(h.slice(k, k + 4), 16))
      return r
    }
    for (const bloc of cmap.matchAll(/beginbfchar([\s\S]*?)endbfchar/g))
      for (const m of bloc[1].matchAll(/<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]*)>/g)) table.set(parseInt(m[1], 16), versTexte(m[2]))
    for (const bloc of cmap.matchAll(/beginbfrange([\s\S]*?)endbfrange/g))
      for (const m of bloc[1].matchAll(/<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*(<[0-9a-fA-F]*>|\[[^\]]*\])/g)) {
        const a = parseInt(m[1], 16)
        const z = Math.min(parseInt(m[2], 16), a + 65535)
        if (m[3].startsWith('[')) {
          const liste = [...m[3].matchAll(/<([0-9a-fA-F]*)>/g)].map((x) => x[1])
          for (let c = a; c <= z && c - a < liste.length; c++) table.set(c, versTexte(liste[c - a]))
        } else {
          const h = m[3].slice(1, -1)
          const fin = h.length > 4 ? h.slice(-4) : h
          const prefixe = h.length > 4 ? versTexte(h.slice(0, -4)) : ''
          const base = parseInt(fin, 16)
          for (let c = a; c <= z; c++) table.set(c, prefixe + String.fromCharCode(base + c - a))
        }
      }
    return {
      decoder: (codes) => {
        let r = ''
        for (let k = 0; k + largeur <= codes.length; k += largeur) {
          let c = 0
          for (let j = 0; j < largeur; j++) c = c * 256 + codes.charCodeAt(k + j)
          r += table.get(c) ?? ''
        }
        return r
      },
    }
  }
  if (composee) return { decoder: () => '' } // police composée sans table : illisible
  // police simple : WinAnsi, et /Differences s'il y en a
  const enc = doc.get(d.Encoding)
  const diff = new Map<number, string>()
  const differences = dict(enc).Differences
  if (Array.isArray(differences)) {
    let code = 0
    for (const x of differences) {
      if (typeof x === 'number') code = x
      else if (estNom(x)) {
        const u = /^uni([0-9A-Fa-f]{4})$/.exec(x.nom)
        diff.set(code++, u ? String.fromCharCode(parseInt(u[1], 16)) : NOMS_GLYPHES[x.nom] ?? (x.nom.length === 1 ? x.nom : ''))
      }
    }
  }
  // codage de base : WinAnsi (le plus courant), ou MacRoman (PDF faits sur Mac)
  const nomBase = estNom(enc) ? enc.nom : estNom(dict(enc).BaseEncoding) ? (dict(enc).BaseEncoding as Nom).nom : ''
  const baseDecodeur = nomBase === 'MacRomanEncoding' ? macRoman : winAnsi
  return {
    decoder: (codes) => {
      let r = ''
      for (let k = 0; k < codes.length; k++) {
        const c = codes.charCodeAt(k)
        r += diff.get(c) ?? baseDecodeur.decode(new Uint8Array([c]))
      }
      return r
    },
  }
}

// ---------- texte d'une page

async function textePage(doc: Document, contenu: Uint8Array, ressources: Dict, profondeur = 0): Promise<string> {
  const s = latin1(contenu)
  const polices = new Map<string, Police>()
  const fontes = (doc.get(ressources.Font) as Dict | undefined) ?? {}
  const xobjets = (doc.get(ressources.XObject) as Dict | undefined) ?? {}
  let courante: Police | null = null
  let taille = 12
  let sortie = ''
  let derniereY: number | null = null
  let y = 0
  let interligne = 0
  const pile: Valeur[] = []
  const espace = () => {
    if (sortie && !sortie.endsWith(' ') && !sortie.endsWith('\n')) sortie += ' '
  }
  const ligneSuivante = (ny: number) => {
    if (derniereY !== null && Math.abs(ny - derniereY) > Math.max(2, taille * 0.4)) sortie += '\n'
    else espace()
    derniereY = ny
    y = ny
  }
  let i = 0
  while (i < s.length) {
    const [v, j] = lireValeur(s, i)
    if (j <= i) break
    i = j
    if (!estNom(v) || !v.nom.startsWith('op:')) {
      pile.push(v)
      continue
    }
    const op = v.nom.slice(3)
    const args = pile.splice(0)
    if (op === 'BI') {
      const fin = s.indexOf('EI', i)
      i = fin < 0 ? s.length : fin + 2
      continue
    }
    if (op === 'BT') {
      y = 0
      continue
    }
    if (op === 'Tf') {
      const nom = args[0]
      taille = Math.abs(Number(args[1]) || 12)
      if (estNom(nom)) {
        if (!polices.has(nom.nom)) polices.set(nom.nom, await police(doc, fontes[nom.nom]))
        courante = polices.get(nom.nom)!
      }
    } else if (op === 'Tm') ligneSuivante(Number(args[5]) || 0)
    else if (op === 'Td' || op === 'TD') {
      const dy = Number(args[1]) || 0
      if (op === 'TD') interligne = -dy
      if (dy !== 0) ligneSuivante(y + dy)
      else espace()
    } else if (op === 'TL') interligne = Number(args[0]) || 0
    else if (op === 'T*') ligneSuivante(y - (interligne || taille))
    else if (op === 'Tj' || op === "'" || op === '"') {
      if (op !== 'Tj') ligneSuivante(y - (interligne || taille))
      const t = args[args.length - 1]
      if (typeof t === 'string' && courante) sortie += courante.decoder(t)
    } else if (op === 'TJ') {
      const a = args[0]
      if (Array.isArray(a) && courante)
        for (const x of a) {
          if (typeof x === 'string') sortie += courante.decoder(x)
          else if (typeof x === 'number' && x < -180) espace()
        }
    } else if (op === 'ET') espace()
    else if (op === 'Do' && profondeur < 3) {
      const nom = args[0]
      const o = estNom(nom) ? doc.objet(xobjets[nom.nom]) : undefined
      const od = dict(o?.valeur)
      if (o && estNom(od.Subtype) && od.Subtype.nom === 'Form') {
        const r = estDict(doc.get(od.Resources)) ? dict(doc.get(od.Resources)) : ressources
        sortie += `\n${await textePage(doc, await doc.decoder(o), r, profondeur + 1)}\n`
      }
    }
  }
  return sortie
    .replace(/[ \t]+/g, ' ')
    .replace(/ *\n */g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

/** Le texte d'un PDF, page par page. Vide : PDF scanné (images seulement), ou chiffré. */
export async function lirePdf(octets: Uint8Array): Promise<{ pages: string[]; chiffre: boolean }> {
  if (latin1(octets, 0, 5) !== '%PDF-') throw new Error('Ce fichier n’est pas un PDF.')
  const doc = new Document(octets)
  await doc.ouvrir()
  const chiffre = /\/Encrypt\s/.test(latin1(octets, Math.max(0, octets.length - 4096)))
  const pages: string[] = []
  for (const { page, ressources } of doc.pages()) {
    const c = doc.get(page.Contents)
    const refs = c === undefined ? [] : Array.isArray(c) ? c : [page.Contents]
    const morceaux: Uint8Array[] = []
    for (const r of refs) {
      const o = doc.objet(r)
      if (o) morceaux.push(await doc.decoder(o))
    }
    const tout = new Uint8Array(morceaux.reduce((n, m) => n + m.length + 1, 0))
    let k = 0
    for (const m of morceaux) {
      tout.set(m, k)
      k += m.length
      tout[k++] = 10
    }
    pages.push(await textePage(doc, tout, ressources))
  }
  return { pages, chiffre }
}

// ---------- créer un PDF

// Largeurs des polices standard (Helvetica, Helvetica-Bold), en millièmes de corps, caractères 32 à 126
const LARGEURS_NORMAL = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584]
const LARGEURS_GRAS = [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584]
const SPECIAUX: Record<string, [number, number]> = { 'œ': [944, 944], 'Œ': [1000, 1000], '€': [556, 556], '«': [556, 556], '»': [556, 556], '’': [222, 278], '‘': [222, 278], '“': [333, 500], '”': [333, 500], '–': [556, 556], '—': [1000, 1000], '…': [1000, 1000], '•': [350, 350], '°': [400, 400] }
const base = (c: string) => c.normalize('NFD').replace(/[̀-ͯ]/g, '')

function largeur(t: string, gras: boolean, corps: number): number {
  let l = 0
  for (const c of t) {
    const sp = SPECIAUX[c]
    if (sp) {
      l += sp[gras ? 1 : 0]
      continue
    }
    const k = base(c).charCodeAt(0)
    l += k >= 32 && k <= 126 ? (gras ? LARGEURS_GRAS : LARGEURS_NORMAL)[k - 32] : 556
  }
  return (l * corps) / 1000
}

/** Texte → octets WinAnsi (ce qui n'y est pas devient ?), échappé pour une chaîne PDF */
const ENCODEUR = new Map<string, number>(Array.from({ length: 256 }, (_, i) => [winAnsi.decode(new Uint8Array([i])), i] as [string, number]))
function chainePdf(t: string): string {
  let r = '('
  for (const c of t.replace(/ | /g, ' ')) {
    const k = ENCODEUR.get(c) ?? ENCODEUR.get(base(c)) ?? 63
    if (c === '(' || c === ')' || c === '\\') r += `\\${c}`
    else if (k < 32 || k > 126) r += `\\${k.toString(8).padStart(3, '0')}`
    else r += String.fromCharCode(k)
  }
  return `${r})`
}

type Morceau = { t: string; gras: boolean }
/** **gras**, `code`, *italique* (rendu normal), [lien](adresse) */
function morceauxDe(ligne: string, grasDefaut = false): Morceau[] {
  const sortie: Morceau[] = []
  for (const p of ligne.split(/(\*\*[^*]+\*\*)/g)) {
    if (!p) continue
    const gras = p.startsWith('**') && p.endsWith('**') && p.length > 4
    const t = (gras ? p.slice(2, -2) : p).replace(/`([^`]*)`/g, '$1').replace(/(^|[^*])\*([^*\n]+)\*/g, '$1$2').replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    sortie.push({ t, gras: gras || grasDefaut })
  }
  return sortie
}

/** PDF A4 : titre, puis le texte en Markdown. Rend les octets du fichier et le nombre de pages. */
export function creerPdf(titre: string, markdown: string): { octets: Uint8Array; pages: number } {
  const L = 595.28
  const H = 841.89
  const marge = 56
  const largeurUtile = L - 2 * marge
  const pages: string[][] = [[]]
  let y = H - marge
  const page = () => pages[pages.length - 1]
  const place = (h: number) => {
    if (y - h < marge + 20) {
      pages.push([])
      y = H - marge
    }
  }
  /** Écrit des morceaux (gras ou non) en lignes coupées aux mots ; retrait : décalage gauche des lignes */
  const paragraphe = (ms: Morceau[], corps: number, retrait = 0, puce = '') => {
    const mots: Morceau[] = []
    for (const m of ms) for (const w of m.t.split(/\s+/)) if (w) mots.push({ t: w, gras: m.gras })
    const hauteur = corps * 1.35
    const espace = largeur(' ', false, corps)
    let ligne: Morceau[] = []
    let l = 0
    let premiere = true
    const vider = () => {
      place(hauteur)
      y -= hauteur
      let x = marge + retrait
      if (premiere && puce) page().push(`BT /F1 ${corps} Tf ${(x - largeur(`${puce} `, false, corps)).toFixed(2)} ${y.toFixed(2)} Td ${chainePdf(puce)} Tj ET`)
      for (const [k, m] of ligne.entries()) {
        const t = (k ? ' ' : '') + m.t
        page().push(`BT /${m.gras ? 'F2' : 'F1'} ${corps} Tf ${x.toFixed(2)} ${y.toFixed(2)} Td ${chainePdf(t)} Tj ET`)
        x += largeur(t, m.gras, corps)
      }
      ligne = []
      l = 0
      premiere = false
    }
    const place_ = largeurUtile - retrait
    for (const m of mots) {
      let reste = m.t
      // mot plus long que la ligne : coupé
      while (largeur(reste, m.gras, corps) > place_) {
        if (ligne.length) vider()
        let n = reste.length
        while (n > 1 && largeur(reste.slice(0, n), m.gras, corps) > place_) n--
        ligne = [{ t: reste.slice(0, n), gras: m.gras }]
        vider()
        reste = reste.slice(n)
      }
      if (!reste) continue
      const w = largeur(reste, m.gras, corps)
      if (ligne.length && l + espace + w > place_) vider()
      l += (ligne.length ? espace : 0) + w
      ligne.push({ t: reste, gras: m.gras })
    }
    if (ligne.length) vider()
  }
  const tableau = (lignes: string[][]) => {
    const corps = 10
    const n = Math.max(...lignes.map((r) => r.length))
    const larg = Array.from({ length: n }, (_, c) => Math.max(...lignes.map((r, k) => largeur(r[c] ?? '', k === 0, corps))) + 14)
    const total = larg.reduce((a, b) => a + b, 0)
    if (total > largeurUtile) {
      for (const [k, r] of lignes.entries()) paragraphe([{ t: r.join(' — '), gras: k === 0 }], corps)
      return
    }
    for (const [k, r] of lignes.entries()) {
      place(corps * 1.6)
      y -= corps * 1.6
      let x = marge
      for (let c = 0; c < n; c++) {
        page().push(`BT /${k === 0 ? 'F2' : 'F1'} ${corps} Tf ${x.toFixed(2)} ${y.toFixed(2)} Td ${chainePdf(r[c] ?? '')} Tj ET`)
        x += larg[c]
      }
      if (k === 0) page().push(`${marge} ${(y - 4).toFixed(2)} m ${(marge + total).toFixed(2)} ${(y - 4).toFixed(2)} l 0.5 w S`)
    }
    y -= 6
  }

  if (titre.trim()) {
    paragraphe([{ t: titre.trim(), gras: true }], 20)
    y -= 10
  }
  const lignes = markdown.replace(/\r\n?/g, '\n').split('\n')
  for (let k = 0; k < lignes.length; k++) {
    const brute = lignes[k]
    const l = brute.trim()
    if (!l) {
      y -= 6
      continue
    }
    if (/^\|.*\|$/.test(l)) {
      const bloc: string[][] = []
      while (k < lignes.length && /^\|.*\|$/.test(lignes[k].trim())) {
        const cellules = lignes[k].trim().slice(1, -1).split('|').map((c) => c.trim().replace(/\*\*/g, ''))
        if (!cellules.every((c) => /^:?-{2,}:?$/.test(c))) bloc.push(cellules)
        k++
      }
      k--
      if (bloc.length) tableau(bloc)
      continue
    }
    const t = /^(#{1,6})\s+(.*)$/.exec(l)
    if (t) {
      y -= t[1].length === 1 ? 8 : 5
      paragraphe(morceauxDe(t[2], true), t[1].length === 1 ? 16 : t[1].length === 2 ? 14 : 12)
      y -= 3
      continue
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(l)) {
      place(12)
      y -= 8
      page().push(`${marge} ${y.toFixed(2)} m ${(L - marge).toFixed(2)} ${y.toFixed(2)} l 0.5 w S`)
      y -= 4
      continue
    }
    const puce = /^[-*•]\s+(.*)$/.exec(l)
    if (puce) {
      const niveau = Math.min(3, Math.floor((brute.length - brute.trimStart().length) / 2))
      paragraphe(morceauxDe(puce[1]), 11, 18 + 14 * niveau, '•')
      continue
    }
    const num = /^(\d+[.)])\s+(.*)$/.exec(l)
    if (num) {
      paragraphe(morceauxDe(num[2]), 11, 22, num[1])
      continue
    }
    const cite = /^>\s?(.*)$/.exec(l)
    paragraphe(morceauxDe(cite ? cite[1] : l), 11, cite ? 14 : 0)
  }

  // assemblage : catalogue, arbre des pages, polices, puis chaque page et son contenu, et les infos
  const total = pages.length
  const objets: string[] = []
  objets.push('<< /Type /Catalog /Pages 2 0 R >>')
  objets.push(`<< /Type /Pages /Kids [${pages.map((_, i) => `${5 + 2 * i} 0 R`).join(' ')}] /Count ${total} >>`)
  objets.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>')
  objets.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>')
  for (const [i, p] of pages.entries()) {
    const numero = `${i + 1} / ${total}`
    const contenu = [...p, `BT /F1 9 Tf ${(L / 2 - largeur(numero, false, 9) / 2).toFixed(2)} 30 Td ${chainePdf(numero)} Tj ET`].join('\n')
    objets.push(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${L} ${H}] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents ${6 + 2 * i} 0 R >>`)
    objets.push(`<< /Length ${contenu.length} >>\nstream\n${contenu}\nendstream`)
  }
  const d = new Date()
  const deux = (n: number) => String(n).padStart(2, '0')
  objets.push(`<< /Title ${chainePdf(titre.trim() || 'Document')} /Producer (Lumen) /CreationDate (D:${d.getFullYear()}${deux(d.getMonth() + 1)}${deux(d.getDate())}${deux(d.getHours())}${deux(d.getMinutes())}00) >>`)
  let s = '%PDF-1.4\n%\xe2\xe3\xcf\xd3\n'
  const positions: number[] = []
  for (const [i, o] of objets.entries()) {
    positions.push(s.length)
    s += `${i + 1} 0 obj\n${o}\nendobj\n`
  }
  const xref = s.length
  s += `xref\n0 ${objets.length + 1}\n0000000000 65535 f \n${positions.map((p) => `${String(p).padStart(10, '0')} 00000 n \n`).join('')}`
  s += `trailer\n<< /Size ${objets.length + 1} /Root 1 0 R /Info ${objets.length} 0 R >>\nstartxref\n${xref}\n%%EOF\n`
  const octets = new Uint8Array(s.length)
  for (let i = 0; i < s.length; i++) octets[i] = s.charCodeAt(i) & 255
  return { octets, pages: total }
}
