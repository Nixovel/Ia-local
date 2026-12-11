// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Aperçu d'une modification edit_file / lab_edit_file (carte de l'outil, ToolCall.tsx) : avant / après, lignes communes
 * du début et de la fin gardées comme contexte (2 au plus), le reste en − (retiré) et + (ajouté).
 * Sans dépendance : testé par scripts/test-outils.mjs.
 */
export type LigneDiff = { type: ' ' | '-' | '+' | '…'; texte: string }

export function diffEdition(ancien: string, nouveau: string, contexte = 2): LigneDiff[] {
  const a = ancien.replace(/\r\n?/g, '\n').split('\n')
  const b = nouveau.replace(/\r\n?/g, '\n').split('\n')
  let debut = 0
  while (debut < a.length && debut < b.length && a[debut] === b[debut]) debut++
  let fin = 0
  while (fin < a.length - debut && fin < b.length - debut && a[a.length - 1 - fin] === b[b.length - 1 - fin]) fin++
  const out: LigneDiff[] = []
  if (debut > contexte) out.push({ type: '…', texte: `${debut - contexte} ligne${debut - contexte > 1 ? 's' : ''} identique${debut - contexte > 1 ? 's' : ''}` })
  for (const l of a.slice(Math.max(0, debut - contexte), debut)) out.push({ type: ' ', texte: l })
  for (const l of a.slice(debut, a.length - fin)) out.push({ type: '-', texte: l })
  for (const l of b.slice(debut, b.length - fin)) out.push({ type: '+', texte: l })
  for (const l of a.slice(a.length - fin, a.length - fin + contexte)) out.push({ type: ' ', texte: l })
  if (fin > contexte) out.push({ type: '…', texte: `${fin - contexte} ligne${fin - contexte > 1 ? 's' : ''} identique${fin - contexte > 1 ? 's' : ''}` })
  return out
}
