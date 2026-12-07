// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Repère les formules d'une réponse Markdown — $…$, $$…$$, \(…\), \[…\] et \begin{equation|align…} — et les met
 * dans une forme que react-markdown laisse intacte :
 *   - formule en ligne       → code en ligne marqué : `x^2`
 *   - formule au milieu d'un paragraphe en $$…$$ ou \[…\] → `…`
 *   - bloc de formule        → bloc ```math (```math partiel : encore en cours d'écriture)
 * Le code (blocs ``` et `code`) n'est jamais touché. Les dollars des prix (« 5 $ », « $5 et $10 », « 5$ HT »)
 * ne sont pas pris pour des formules : règles de Pandoc (pas d'espace juste après le $ ouvrant ni juste avant le
 * fermant, pas de chiffre juste après le fermant) + le contenu doit ressembler à des maths.
 */

export const MARQUE_MATH = ''
export const MARQUE_MATH_BLOC = ''

const ENVS = 'equation|equation\\*|align|align\\*|gather|gather\\*|multline|multline\\*|eqnarray|eqnarray\\*|alignat|alignat\\*'
// Conteneurs (citation, élément de liste) puis l'ouvrant d'un bloc de formule en début de ligne
const DEBUT_BLOC = new RegExp(`^(\\s*(?:>\\s*)*(?:(?:[-*+]|\\d{1,9}[.)])\\s+)?)(\\$\\$|\\\\\\[|\\\\begin\\{(${ENVS})\\})(.*)$`)
const FENCE = /^(\s*(?:>\s*)*)(`{3,}|~{3,})(.*)$/

/** Le contenu entre deux $ ressemble-t-il à des maths (et pas à « $HOME/$ » ou « $10 et 20$ ») ? */
export function sembleMaths(c: string): boolean {
  if (!c || c.length > 2000 || c.includes('`')) return false
  if (/\\[a-zA-Z{}|,;!]|[\^_{}=<>+|]/.test(c)) return true
  const mots = c.match(/\p{L}+/gu) ?? []
  if (mots.some((m) => m.length > 3)) return false
  if (/\s/.test(c) && mots.some((m) => m.length > 1)) return false
  return /^[\p{L}\p{N}\s.,;:!?'()[\]/*\-−·×÷%]+$/u.test(c)
}

/** Ce qui suit un $ ouvrant jamais refermé (fin de réponse en cours d'écriture) est-il sûrement une formule ? */
const debutDeFormule = (c: string) => /\\[a-zA-Z]|[\^_{}]|^\\?$/.test(c)

const espace = (c: string | undefined) => c === undefined || /\s/.test(c)

function ouvrantValide(l: string, i: number): boolean {
  const suivant = l[i + 1]
  if (espace(suivant) || suivant === '$') return false
  const avant = l[i - 1]
  return avant === undefined || !/[\p{L}\p{N}]/u.test(avant)
}

function fermantValide(l: string, j: number): boolean {
  if (l[j] !== '$' || l[j - 1] === '\\' || espace(l[j - 1])) return false
  const apres = l[j + 1]
  return apres === undefined || !/[0-9$]/.test(apres)
}

/** Code en ligne qui transporte la formule (les | sont protégés dans une ligne de tableau). */
function enCode(marque: string, tex: string, tableau: boolean): string {
  const t = tex.trim().replace(/\n/g, ' ')
  return '`' + marque + (tableau ? t.replace(/\|/g, '\\|') : t) + '`'
}

/** Formules en ligne d'une ligne de texte (hors code). `fin` : dernière ligne d'une réponse en cours d'écriture. */
export function convertirLigne(l: string, fin = false): string {
  if (!l.includes('$') && !l.includes('\\')) return l
  const tableau = /^\s*\|/.test(l)
  let res = ''
  let i = 0
  while (i < l.length) {
    const c = l[i]
    if (c === '`') {
      let n = 1
      while (l[i + n] === '`') n++
      // le fermant doit avoir exactement la même longueur que l'ouvrant
      let j = -1
      for (let x = i + n; x < l.length; ) {
        if (l[x] !== '`') {
          x++
          continue
        }
        let m = 0
        while (l[x + m] === '`') m++
        if (m === n) {
          j = x
          break
        }
        x += m
      }
      if (j < 0) {
        res += l.slice(i, i + n)
        i += n
      } else {
        res += l.slice(i, j + n)
        i = j + n
      }
      continue
    }
    if (c === '\\') {
      const s = l[i + 1]
      if (s === '\\' || s === '$') {
        res += c + s
        i += 2
        continue
      }
      if (s === '(' || s === '[') {
        const fermant = s === '(' ? '\\)' : '\\]'
        const j = l.indexOf(fermant, i + 2)
        if (j > i + 2) {
          res += enCode(s === '(' ? MARQUE_MATH : MARQUE_MATH_BLOC, l.slice(i + 2, j), tableau)
          i = j + 2
          continue
        }
        if (j < 0 && fin) return res // formule commencée, pas encore finie : on attend la suite
      }
      res += c
      i++
      continue
    }
    if (c === '$') {
      if (l[i + 1] === '$') {
        const j = l.indexOf('$$', i + 2)
        if (j > i + 2) {
          res += enCode(MARQUE_MATH_BLOC, l.slice(i + 2, j), tableau)
          i = j + 2
          continue
        }
        if (j < 0 && fin && debutDeFormule(l.slice(i + 2))) return res
        res += '$$'
        i += 2
        continue
      }
      if (fin && i === l.length - 1) return res // « $ » tout juste tapé : on attend la suite
      if (ouvrantValide(l, i)) {
        let j = i + 2
        let trouve = -1
        for (; j < l.length; j++) {
          if (l[j] === '\\') {
            j++
            continue
          }
          if (l[j] === '$' && fermantValide(l, j)) {
            trouve = j
            break
          }
        }
        if (trouve > 0 && sembleMaths(l.slice(i + 1, trouve))) {
          res += enCode(MARQUE_MATH, l.slice(i + 1, trouve), tableau)
          i = trouve + 1
          continue
        }
        if (trouve < 0 && fin && debutDeFormule(l.slice(i + 1))) return res
      }
    }
    res += c
    i++
  }
  return res
}

const PONCTUATION_SEULE = /^\s*[.,;:]\s*$/

/**
 * Convertit toutes les formules d'un texte Markdown. `enDirect` : la réponse s'écrit encore ; un bloc de formule
 * ouvert à la fin devient un bloc ```math partiel, et une formule en ligne non refermée est masquée jusqu'à sa fin.
 */
export function convertirMaths(md: string, enDirect = false): string {
  if (!md.includes('$') && !md.includes('\\')) return md
  const lignes = md.split('\n')
  const out: string[] = []
  let fence: { c: string; n: number } | null = null
  for (let k = 0; k < lignes.length; k++) {
    const l = lignes[k]
    const derniere = k === lignes.length - 1
    if (fence) {
      out.push(l)
      const f = l.match(/^\s*(?:>\s*)*(`{3,}|~{3,})\s*$/)
      if (f && f[1][0] === fence.c && f[1].length >= fence.n) fence = null
      continue
    }
    const f = l.match(FENCE)
    if (f && !(f[2][0] === '`' && f[3].includes('`'))) {
      fence = { c: f[2][0], n: f[2].length }
      out.push(l)
      continue
    }
    const d = l.match(DEBUT_BLOC)
    if (d) {
      const prefixe = d[1]
      const suite = prefixe.replace(/[-*+]|\d{1,9}[.)]/, (m) => ' '.repeat(m.length)) // lignes suivantes du même élément
      const ouvrant = d[2]
      const env = d[3]
      const fermant = env ? `\\end{${env}}` : ouvrant === '$$' ? '$$' : '\\]'
      // L'environnement fait partie de la formule (\begin{align} … \end{align})
      let reste = env ? ouvrant + d[4] : d[4]
      const corps: string[] = []
      let apres: string | null = null
      let ferme = false
      let kk = k
      let depart = env ? ouvrant.length : 0
      for (;;) {
        const j = reste.indexOf(fermant, depart)
        depart = 0
        if (j >= 0) {
          corps.push(env ? reste.slice(0, j + fermant.length) : reste.slice(0, j))
          apres = reste.slice(j + fermant.length)
          ferme = true
          break
        }
        corps.push(reste)
        if (kk + 1 >= lignes.length) break
        kk++
        reste = lignes[kk].replace(/^\s*(?:>\s*)*/, '')
      }
      if (!ferme && !enDirect) {
        // jamais refermé : ce n'était pas une formule, le texte reste tel quel
        out.push(convertirLigne(l, false))
        continue
      }
      let tex = corps.join('\n').trim()
      if (apres && PONCTUATION_SEULE.test(apres)) {
        tex += apres.trim()
        apres = ''
      }
      if (tex) {
        const n = Math.max(3, ...(tex.match(/`+/g) ?? []).map((x) => x.length + 1))
        const barre = '`'.repeat(n)
        out.push(`${prefixe}${barre}math${ferme ? '' : ' partiel'}`)
        for (const t of tex.split('\n')) out.push(suite + t)
        out.push(suite + barre)
      }
      if (apres && apres.trim()) out.push(suite + convertirLigne(apres.trim(), enDirect && kk === lignes.length - 1))
      k = kk
      continue
    }
    out.push(convertirLigne(l, enDirect && derniere))
  }
  return out.join('\n')
}
