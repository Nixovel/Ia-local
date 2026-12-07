// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Markdown d'une réponse EN COURS d'écriture : on retouche la dernière ligne, encore incomplète, pour qu'aucun
 * bloc ne change de nature sous les yeux de l'utilisateur (ce qui fait clignoter la mise en page) :
 *   - « - » seul (début d'une puce) transformerait le paragraphe précédent en titre (titre « setext ») ;
 *   - « ``` » sans son langage afficherait un bloc « pyth » puis « Python » ; « # » seul, un titre vide ;
 *   - l'en-tête d'un tableau sans sa ligne de séparation s'affiche en texte, puis devient un tableau ;
 *   - « **gras » non refermé montre les astérisques, puis les fait disparaître.
 * Ces lignes sont retenues (une fraction de seconde) ou refermées pour l'affichage. Le texte enregistré ne change pas.
 */

const DEBUT_FENCE = /^\s*(?:>\s*)*(`{3,}|~{3,})/
const FENCE_PARTIELLE = /^\s*(?:>\s*)*(?:`{3,}|~{3,})[^`]*$|^\s*(?:>\s*)*(?:`{1,2}|~{1,2})$/
const LIGNE_AMBIGUE = /^\s*(?:>\s*)*(?:[-*+=_]+|\d{1,9}[.)]|#{1,6}|>|\$|\\)\s*$/
const SEPARATION = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/

const cellules = (l: string) => l.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).length

/** Le dernier bloc de lignes commençant par « | » est-il un tableau déjà reconnaissable ? */
function tableauIncomplet(lignes: string[]): number {
  let debut = lignes.length
  while (debut > 0 && /^\s*\|/.test(lignes[debut - 1])) debut--
  const n = lignes.length - debut
  if (n === 0) return 0
  if (n === 1) return 1
  const sep = lignes[debut + 1]
  const complete = n > 2 || /\|\s*$/.test(sep) // la ligne de séparation est finie quand la suivante a commencé
  if (SEPARATION.test(sep) && complete && cellules(sep) === cellules(lignes[debut])) return 0
  return n
}

/** Nombre d'occurrences de « ** » hors code en ligne. */
function compterGras(l: string): number {
  return l.replace(/`[^`]*`/g, '').split('**').length - 1
}

export function stabiliserFlux(md: string): string {
  if (!md) return md
  const lignes = md.split('\n')
  // Dans un bloc de code ouvert ?
  let fence: { c: string; n: number } | null = null
  for (let k = 0; k < lignes.length - 1; k++) {
    const m = lignes[k].match(DEBUT_FENCE)
    if (!m) continue
    if (!fence) {
      if (!(m[1][0] === '`' && lignes[k].slice(lignes[k].indexOf(m[1]) + m[1].length).includes('`'))) fence = { c: m[1][0], n: m[1].length }
    } else if (m[1][0] === fence.c && m[1].length >= fence.n && /^\s*(?:>\s*)*(`{3,}|~{3,})\s*$/.test(lignes[k])) fence = null
  }
  let derniere = lignes[lignes.length - 1]
  if (fence) {
    // Fermeture du bloc en cours d'écriture : on attend qu'elle soit complète
    if (/^\s*(?:>\s*)*(`+|~+)\s*$/.test(derniere)) lignes.pop()
    return lignes.join('\n')
  }
  if (FENCE_PARTIELLE.test(derniere) || LIGNE_AMBIGUE.test(derniere)) {
    lignes.pop()
    return lignes.join('\n')
  }
  // (une ligne vide finale ne compte pas : « | A | B |⏎ » attend encore sa ligne de séparation)
  const vide = derniere === '' ? 1 : 0
  const t = tableauIncomplet(lignes.slice(0, lignes.length - vide))
  if (t) return lignes.slice(0, lignes.length - vide - t).join('\n')
  // Gras et code en ligne non refermés : refermés pour l'affichage
  if (derniere.endsWith('*') && !derniere.endsWith('**')) derniere = derniere.slice(0, -1).trimEnd()
  if (compterGras(derniere) % 2 === 1) {
    const k = derniere.lastIndexOf('**')
    derniere = derniere.slice(k + 2).trim() ? derniere.trimEnd() + '**' : derniere.slice(0, k).trimEnd()
  }
  const backticks = (derniere.match(/`+/g) ?? []).filter((x) => x.length === 1).length
  if (backticks % 2 === 1) derniere = derniere.slice(-1) === '`' ? derniere.slice(0, -1) : derniere + '`'
  lignes[lignes.length - 1] = derniere
  return lignes.join('\n')
}
