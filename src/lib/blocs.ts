// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Découpe une réponse Markdown en blocs de premier niveau indépendants, pour l'affichage (components/Markdown.tsx) :
 * chaque bloc est analysé et dessiné à part, et un bloc fini ne l'est plus jamais. Pendant qu'une réponse s'écrit, seul
 * le dernier bloc (celui qui grandit) est relu à chaque image, au lieu de toute la réponse.
 *
 * Une coupure ne tombe que là où elle ne change rien au rendu :
 *  - sur une ligne vide, hors bloc de code (``` / ~~~, formules ```math comprises) et hors commentaire HTML ;
 *  - avant une ligne qui commence en colonne 0 et n'est pas un élément de liste : une liste ou une citation précédente
 *    est alors forcément finie (une liste « aérée », éléments séparés par des lignes vides, reste en un seul bloc ;
 *    une suite indentée, code indenté compris, aussi).
 * Une réponse qui définit des liens ou des notes par référence (« [1]: https://… », « [^1]: … ») n'est pas découpée :
 * la définition doit rester dans le même document que ses appels.
 * Les blocs recollés avec une ligne vide entre eux redonnent le texte d'origine (aux lignes vides près).
 *
 * `enCours` : réponse en train de s'écrire. Sa dernière ligne n'est pas finie (« 2 » deviendra peut-être « 2. deux »,
 * un élément de liste) : elle ne commence jamais un bloc, et un bloc fini ne change donc plus jamais.
 */

const FENCE = /^( {0,3})(`{3,}|~{3,})(.*)$/
const DEFINITION = /^ {0,3}\[[^\]\n]+\]:/m
const LISTE = /^(?:[-*+]|\d{1,9}[.)])(?:\s|$)/

export function decouperBlocs(md: string, enCours = false): string[] {
  if (!md.includes('\n\n') || DEFINITION.test(md)) return [md]
  const lignes = md.split('\n')
  const blocs: string[] = []
  let debut = 0
  let fence: { c: string; n: number } | null = null
  let commentaire = false
  let vide = false // la ligne précédente était vide (hors code)
  for (let i = 0; i < lignes.length; i++) {
    const l = lignes[i]
    if (fence) {
      const m = l.match(FENCE)
      if (m && m[2][0] === fence.c && m[2].length >= fence.n && !m[3].trim()) fence = null
      continue
    }
    if (commentaire) {
      if (l.includes('-->')) commentaire = false
      continue
    }
    if (!l.trim()) {
      vide = true
      continue
    }
    // Ligne non vide après une ligne vide : début d'un nouveau bloc ?
    if (vide && i > debut && !(enCours && i === lignes.length - 1) && !/^\s/.test(l) && !LISTE.test(l)) {
      let fin = i
      while (fin > debut && !lignes[fin - 1].trim()) fin--
      if (fin > debut) blocs.push(lignes.slice(debut, fin).join('\n'))
      debut = i
    }
    vide = false
    const m = l.match(FENCE)
    if (m && !(m[2][0] === '`' && m[3].includes('`'))) fence = { c: m[2][0], n: m[2].length }
    else if (l.includes('<!--') && !l.slice(l.indexOf('<!--')).includes('-->')) commentaire = true
  }
  blocs.push(lignes.slice(debut).join('\n'))
  return blocs
}
