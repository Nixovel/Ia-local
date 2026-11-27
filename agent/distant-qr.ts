// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * QR code du jumelage (agent/distant.ts), écrit d'après la norme ISO/IEC 18004, sans bibliothèque :
 * mode octets, correction d'erreurs M (15 %) ou L (7 %) si le texte ne tient pas, versions 1 à 20 (jusqu'à 666 octets
 * en M, 858 en L : le lien de jumelage en fait 150 à 300). Sortie : image SVG (fond blanc, marge de 4 modules).
 *
 * Étapes : bits de données (mode, longueur, octets, remplissage) → blocs + Reed-Solomon sur GF(256) → entrelacement
 * → motifs fixes (repères, synchronisation, alignement) → placement en zigzag → les 8 masques essayés, le moins pénalisé
 * gardé → informations de format et de version.
 */

type Niveau = 'L' | 'M'

// Par version 1 à 20 (indice 0 inutilisé) : octets de correction par bloc et nombre de blocs
const CORRECTION: Record<Niveau, number[]> = {
  L: [0, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28],
  M: [0, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26],
}
const BLOCS: Record<Niveau, number[]> = {
  L: [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8],
  M: [0, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16],
}
const BITS_NIVEAU: Record<Niveau, number> = { L: 1, M: 0 }

/** Modules qui portent des données (et la correction) dans une version, motifs fixes retirés. */
function modulesDeDonnees(v: number): number {
  let n = (16 * v + 128) * v + 64
  if (v >= 2) {
    const a = Math.floor(v / 7) + 2
    n -= (25 * a - 10) * a - 55
    if (v >= 7) n -= 36
  }
  return n
}

const octetsTotaux = (v: number) => Math.floor(modulesDeDonnees(v) / 8)
const octetsDeDonnees = (v: number, n: Niveau) => octetsTotaux(v) - CORRECTION[n][v] * BLOCS[n][v]

// ---------- Reed-Solomon sur GF(256), polynôme 0x11D

const EXP = new Uint8Array(512)
const LOG = new Uint8Array(256)
{
  let x = 1
  for (let i = 0; i < 255; i++) {
    EXP[i] = x
    LOG[x] = i
    x <<= 1
    if (x & 0x100) x ^= 0x11d
  }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255]
}
const mul = (a: number, b: number) => (a === 0 || b === 0 ? 0 : EXP[LOG[a] + LOG[b]])

/** Générateur de degré n : produit des (x - α^i), i = 0..n-1 ; coefficients du plus haut degré (exclu, vaut 1) au plus bas. */
function generateur(n: number): number[] {
  let g = [1]
  for (let i = 0; i < n; i++) {
    const suivant = new Array(g.length + 1).fill(0)
    for (let j = 0; j < g.length; j++) {
      suivant[j] ^= g[j]
      suivant[j + 1] ^= mul(g[j], EXP[i])
    }
    g = suivant
  }
  return g.slice(1)
}

function correction(donnees: number[], n: number): number[] {
  const g = generateur(n)
  const reste = new Array(n).fill(0)
  for (const octet of donnees) {
    const facteur = octet ^ reste.shift()!
    reste.push(0)
    for (let i = 0; i < n; i++) reste[i] ^= mul(g[i], facteur)
  }
  return reste
}

// ---------- données

function codewords(texte: Buffer, v: number, n: Niveau): number[] {
  const bits: number[] = []
  const ajouter = (valeur: number, longueur: number) => {
    for (let i = longueur - 1; i >= 0; i--) bits.push((valeur >>> i) & 1)
  }
  ajouter(0b0100, 4) // mode octets
  ajouter(texte.length, v < 10 ? 8 : 16)
  for (const o of texte) ajouter(o, 8)
  const capacite = octetsDeDonnees(v, n) * 8
  ajouter(0, Math.min(4, capacite - bits.length)) // terminaison
  while (bits.length % 8) bits.push(0)
  const donnees: number[] = []
  for (let i = 0; i < bits.length; i += 8) donnees.push(bits.slice(i, i + 8).reduce((a, b) => (a << 1) | b, 0))
  for (let p = 0; donnees.length < capacite / 8; p++) donnees.push(p % 2 ? 0x11 : 0xec)

  // Blocs courts puis longs (un octet de données de plus), correction de chacun, entrelacement
  const nb = BLOCS[n][v]
  const ec = CORRECTION[n][v]
  const total = octetsTotaux(v)
  const courts = nb - (total % nb)
  const longueurCourte = Math.floor(total / nb) - ec
  const blocs: number[][] = []
  for (let b = 0, k = 0; b < nb; b++) {
    const l = longueurCourte + (b < courts ? 0 : 1)
    blocs.push(donnees.slice(k, k + l))
    k += l
  }
  const corrections = blocs.map((b) => correction(b, ec))
  const sortie: number[] = []
  for (let i = 0; i <= longueurCourte; i++) for (const b of blocs) if (i < b.length) sortie.push(b[i])
  for (let i = 0; i < ec; i++) for (const c of corrections) sortie.push(c[i])
  return sortie
}

// ---------- matrice

class Matrice {
  readonly version: number
  readonly taille: number
  readonly sombre: boolean[][]
  readonly fixe: boolean[][]
  constructor(version: number) {
    this.version = version
    this.taille = version * 4 + 17
    this.sombre = Array.from({ length: this.taille }, () => new Array(this.taille).fill(false))
    this.fixe = Array.from({ length: this.taille }, () => new Array(this.taille).fill(false))
  }
  poser(x: number, y: number, s: boolean) {
    this.sombre[y][x] = s
    this.fixe[y][x] = true
  }
}

function positionsAlignement(v: number): number[] {
  if (v === 1) return []
  const n = Math.floor(v / 7) + 2
  const taille = v * 4 + 17
  const pas = Math.ceil((v * 4 + 4) / (n * 2 - 2)) * 2
  const p = [6]
  for (let x = taille - 7; p.length < n; x -= pas) p.splice(1, 0, x)
  return p
}

function motifsFixes(m: Matrice) {
  const t = m.taille
  for (let i = 0; i < t; i++) {
    m.poser(6, i, i % 2 === 0)
    m.poser(i, 6, i % 2 === 0)
  }
  for (const [cx, cy] of [[3, 3], [t - 4, 3], [3, t - 4]]) {
    for (let dy = -4; dy <= 4; dy++) {
      for (let dx = -4; dx <= 4; dx++) {
        const x = cx + dx
        const y = cy + dy
        if (x < 0 || y < 0 || x >= t || y >= t) continue
        const d = Math.max(Math.abs(dx), Math.abs(dy))
        m.poser(x, y, d !== 2 && d !== 4)
      }
    }
  }
  const pos = positionsAlignement(m.version)
  const der = pos.length - 1
  pos.forEach((cy, i) =>
    pos.forEach((cx, j) => {
      if ((i === 0 && j === 0) || (i === 0 && j === der) || (i === der && j === 0)) return
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) m.poser(cx + dx, cy + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1)
    }),
  )
  format(m, 'M', 0) // réserve les emplacements, réécrits avec le bon masque
  if (m.version >= 7) {
    let r = m.version
    for (let i = 0; i < 12; i++) r = (r << 1) ^ ((r >>> 11) * 0x1f25)
    const bits = (m.version << 12) | r
    for (let i = 0; i < 18; i++) {
      const b = ((bits >>> i) & 1) === 1
      const a = t - 11 + (i % 3)
      const c = Math.floor(i / 3)
      m.poser(a, c, b)
      m.poser(c, a, b)
    }
  }
}

function format(m: Matrice, n: Niveau, masque: number) {
  const donnees = (BITS_NIVEAU[n] << 3) | masque
  let r = donnees
  for (let i = 0; i < 10; i++) r = (r << 1) ^ ((r >>> 9) * 0x537)
  const bits = ((donnees << 10) | r) ^ 0x5412
  const bit = (i: number) => ((bits >>> i) & 1) === 1
  const t = m.taille
  for (let i = 0; i <= 5; i++) m.poser(8, i, bit(i))
  m.poser(8, 7, bit(6))
  m.poser(8, 8, bit(7))
  m.poser(7, 8, bit(8))
  for (let i = 9; i < 15; i++) m.poser(14 - i, 8, bit(i))
  for (let i = 0; i < 8; i++) m.poser(t - 1 - i, 8, bit(i))
  for (let i = 8; i < 15; i++) m.poser(8, t - 15 + i, bit(i))
  m.poser(8, t - 8, true) // module toujours sombre
}

function placer(m: Matrice, octets: number[]) {
  const t = m.taille
  let i = 0
  for (let droite = t - 1; droite >= 1; droite -= 2) {
    if (droite === 6) droite = 5
    const montant = ((droite + 1) & 2) === 0
    for (let k = 0; k < t; k++) {
      const y = montant ? t - 1 - k : k
      for (let j = 0; j < 2; j++) {
        const x = droite - j
        if (m.fixe[y][x]) continue
        m.sombre[y][x] = i < octets.length * 8 && ((octets[i >>> 3] >>> (7 - (i & 7))) & 1) === 1
        i++
      }
    }
  }
}

const MASQUES: ((x: number, y: number) => boolean)[] = [
  (x, y) => (x + y) % 2 === 0,
  (_x, y) => y % 2 === 0,
  (x) => x % 3 === 0,
  (x, y) => (x + y) % 3 === 0,
  (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0,
  (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
  (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0,
  (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0,
]

function appliquer(m: Matrice, k: number) {
  for (let y = 0; y < m.taille; y++) for (let x = 0; x < m.taille; x++) if (!m.fixe[y][x] && MASQUES[k](x, y)) m.sombre[y][x] = !m.sombre[y][x]
}

const FAUX_REPERE = [true, false, true, true, true, false, true]

/** Pénalités de la norme : suites de même couleur, carrés 2×2, faux repères, déséquilibre clair/sombre. */
function penalite(m: Matrice): number {
  const t = m.taille
  const s = m.sombre
  let p = 0
  const ligne = (get: (i: number) => boolean) => {
    let suite = 1
    for (let i = 1; i <= t; i++) {
      if (i < t && get(i) === get(i - 1)) suite++
      else {
        if (suite >= 5) p += 3 + suite - 5
        suite = 1
      }
    }
    // 1:1:3:1:1 précédé ou suivi de 4 modules clairs
    const clairs = (a: number) => [0, 1, 2, 3].every((j) => !get(a + j))
    const repere = (a: number) => FAUX_REPERE.every((v, j) => get(a + j) === v)
    for (let i = 0; i + 11 <= t; i++) {
      if (clairs(i) && repere(i + 4)) p += 40
      if (repere(i) && clairs(i + 7)) p += 40
    }
  }
  for (let y = 0; y < t; y++) ligne((x) => s[y][x])
  for (let x = 0; x < t; x++) ligne((y) => s[y][x])
  for (let y = 0; y < t - 1; y++) for (let x = 0; x < t - 1; x++) if (s[y][x] === s[y][x + 1] && s[y][x] === s[y + 1][x] && s[y][x] === s[y + 1][x + 1]) p += 3
  let sombres = 0
  for (const r of s) for (const v of r) if (v) sombres++
  p += Math.floor(Math.abs(sombres * 20 - t * t * 10) / (t * t)) * 10
  return p
}

/** Matrice du QR code (true = module sombre). Lève une erreur si le texte dépasse 858 octets. */
export function qrMatrice(texte: string): boolean[][] {
  const octets = Buffer.from(texte, 'utf8')
  for (const n of ['M', 'L'] as Niveau[]) {
    for (let v = 1; v <= 20; v++) {
      const entete = 4 + (v < 10 ? 8 : 16)
      if (entete + octets.length * 8 > octetsDeDonnees(v, n) * 8) continue
      const donnees = codewords(octets, v, n)
      const m = new Matrice(v)
      motifsFixes(m)
      placer(m, donnees)
      let meilleur = 0
      let score = Infinity
      for (let k = 0; k < 8; k++) {
        appliquer(m, k)
        format(m, n, k)
        const p = penalite(m)
        if (p < score) {
          score = p
          meilleur = k
        }
        appliquer(m, k) // annule
      }
      appliquer(m, meilleur)
      format(m, n, meilleur)
      return m.sombre
    }
  }
  throw new Error('Texte trop long pour le QR code de jumelage')
}

/** Image SVG du QR code, marge de 4 modules, modules sombres en un seul tracé. */
export function qrSvg(texte: string): string {
  const s = qrMatrice(texte)
  const t = s.length + 8
  let d = ''
  s.forEach((r, y) => r.forEach((v, x) => v && (d += `M${x + 4} ${y + 4}h1v1h-1z`)))
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${t} ${t}" shape-rendering="crispEdges"><rect width="${t}" height="${t}" fill="#fff"/><path d="${d}" fill="#000"/></svg>`
}
