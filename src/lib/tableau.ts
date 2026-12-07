// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Tableaux des réponses : reconnaissance des nombres et des dates (formats français et anglais) pour trier une
 * colonne comme il faut, et export CSV. Fonctions pures (testées dans scripts/test-latex.mjs).
 */

export type TypeColonne = 'nombre' | 'date' | 'texte'

const VIDES = new Set(['', '-', '–', '—', '/', 'n/a', 'na', 'n.d.', 'nd', '?', '…', '...', 'null', 'aucun', 'aucune', 'néant'])
export const estVide = (s: string) => VIDES.has(s.trim().toLowerCase())

/**
 * « 1 234,56 € », « -3.5 % », « 12 ms », « +7 », « 1,234.5 », « 1:30 » (durée) → nombre ; sinon null.
 * Virgule seule = décimale (à la française) ; virgule ET point : le dernier des deux est la décimale.
 */
export function valeurNombre(brut: string): number | null {
  let s = brut.trim().replace(/[   \s']/g, '').replace(/[−–]/g, '-')
  if (!s) return null
  const duree = s.match(/^(-?)(\d{1,3}):([0-5]\d)(?::([0-5]\d))?$/)
  if (duree) {
    const v = +duree[2] * (duree[4] ? 3600 : 60) + +duree[3] * (duree[4] ? 60 : 1) + (duree[4] ? +duree[4] : 0)
    return duree[1] ? -v : v
  }
  s = s.replace(/^[~≈<>≤≥]+/, '').replace(/^\+/, '')
  // Monnaie et unités autour du nombre
  s = s.replace(/^(-?)[€$£¥₿]/, '$1').replace(/(?:[€$£¥₿%‰]|[a-zA-Zµ°²³/]{1,6})$/, '')
  if (!/^-?(\d[\d.,]*|[.,]\d+)$/.test(s)) return null
  const virgule = s.lastIndexOf(',')
  const point = s.lastIndexOf('.')
  if (virgule >= 0 && point >= 0) {
    s = virgule > point ? s.replace(/\./g, '').replace(',', '.') : s.replace(/,/g, '')
  } else if (virgule >= 0) {
    // « 1,234,567 » = milliers ; « 3,5 » ou « 1,234 » = décimale
    s = (s.match(/,/g) ?? []).length > 1 ? s.replace(/,/g, '') : s.replace(',', '.')
  } else if ((s.match(/\./g) ?? []).length > 1) {
    s = s.replace(/\./g, '') // « 1.234.567 » : milliers à l'allemande
  }
  const n = Number(s)
  return Number.isFinite(n) ? n : null
}

const MOIS: Record<string, number> = {
  janvier: 1, janv: 1, jan: 1, january: 1, fevrier: 2, février: 2, fevr: 2, févr: 2, fev: 2, fév: 2, feb: 2, february: 2,
  mars: 3, mar: 3, march: 3, avril: 4, avr: 4, apr: 4, april: 4, mai: 5, may: 5, juin: 6, jun: 6, june: 6,
  juillet: 7, juil: 7, jul: 7, july: 7, aout: 8, août: 8, aou: 8, aug: 8, august: 8, septembre: 9, sept: 9, sep: 9,
  september: 9, octobre: 10, oct: 10, october: 10, novembre: 11, nov: 11, november: 11, decembre: 12,
  décembre: 12, dec: 12, déc: 12, december: 12,
}

const date = (a: number, m: number, j: number, h = 0, mi = 0) =>
  m >= 1 && m <= 12 && j >= 1 && j <= 31 ? Date.UTC(a < 100 ? 2000 + a : a, m - 1, j, h, mi) : null

/** « 2024-03-15 », « 15/03/2024 », « 15 mars 2024 », « 1er janv. 2023 », « mars 2024 », « Mar 5, 2024 » → horodatage. */
export function valeurDate(brut: string): number | null {
  const s = brut.trim().toLowerCase().replace(/\s+/g, ' ')
  let m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})(?:[t ](\d{1,2}):(\d{2}))?/)
  if (m) return date(+m[1], +m[2], +m[3], +(m[4] ?? 0), +(m[5] ?? 0))
  m = s.match(/^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})$/)
  if (m) {
    // ordre français (jour/mois) sauf si c'est impossible
    const [j, mo] = +m[2] > 12 && +m[1] <= 12 ? [+m[2], +m[1]] : [+m[1], +m[2]]
    return date(+m[3], mo, j)
  }
  m = s.match(/^(\d{1,2})(?:er)? ([a-zéû]+)\.? (\d{4})$/)
  if (m && MOIS[m[2]]) return date(+m[3], MOIS[m[2]], +m[1])
  m = s.match(/^([a-zéû]+)\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})$/)
  if (m && MOIS[m[1]]) return date(+m[3], MOIS[m[1]], +m[2])
  m = s.match(/^([a-zéû]+)\.? (\d{4})$/)
  if (m && MOIS[m[1]]) return date(+m[2], MOIS[m[1]], 1)
  return null
}

/** Nombre si au moins 80 % des cellules non vides en sont, puis date, sinon texte. */
export function typeColonne(cellules: string[]): TypeColonne {
  const pleines = cellules.filter((c) => !estVide(c))
  if (!pleines.length) return 'texte'
  const seuil = Math.max(1, Math.ceil(pleines.length * 0.8))
  if (pleines.filter((c) => valeurNombre(c) !== null).length >= seuil) return 'nombre'
  if (pleines.filter((c) => valeurDate(c) !== null).length >= seuil) return 'date'
  return 'texte'
}

const COLLATEUR = new Intl.Collator('fr', { numeric: true, sensitivity: 'base' })

/** Ordre des lignes (indices) triées sur une colonne ; les cellules vides ou illisibles restent à la fin. */
export function ordreTri(lignes: string[][], colonne: number, sens: 'asc' | 'desc'): number[] {
  const type = typeColonne(lignes.map((l) => l[colonne] ?? ''))
  const valeur = (s: string): number | string | null => {
    if (estVide(s)) return null
    if (type === 'nombre') return valeurNombre(s)
    if (type === 'date') return valeurDate(s)
    return s.trim()
  }
  const cles = lignes.map((l) => valeur(l[colonne] ?? ''))
  const signe = sens === 'asc' ? 1 : -1
  return lignes
    .map((_, i) => i)
    .sort((a, b) => {
      const x = cles[a]
      const y = cles[b]
      if (x === null || y === null) return x === y ? a - b : x === null ? 1 : -1
      const c = typeof x === 'number' && typeof y === 'number' ? x - y : COLLATEUR.compare(String(x), String(y))
      return c ? c * signe : a - b
    })
}

const champCsv = (s: string) => (/[",\n\r]|^\s|\s$/.test(s) ? `"${s.replace(/"/g, '""')}"` : s)

/** CSV (RFC 4180, séparateur virgule). */
export const versCsv = (lignes: string[][]) => lignes.map((l) => l.map(champCsv).join(',')).join('\n')
