// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Tableaux des réponses (src/lib/tableau.ts) : nombres et dates aux formats français et anglais, tri d'une colonne
 * (cellules vides à la fin), export CSV.
 *
 *   node scripts/test-tableau.mjs      code de sortie 1 au moindre écart
 */
import './ts-ext.mjs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const t = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'tableau.ts')).href)

let ok = 0
const echecs = []
const verifier = (nom, cond, detail = '') => (cond ? ok++ : (echecs.push(nom), console.log(`  ÉCHEC  ${nom}${detail ? ` — ${detail}` : ''}`)))

console.log('Nombres')
for (const [brut, attendu] of [
  ['1 234,56', 1234.56], ['2 165 423', 2165423], ['1 234', 1234], ['3,5', 3.5], ['1,234.5', 1234.5], ['1.234,5', 1234.5],
  ['-4', -4], ['−4', -4], ['+7', 7], ['12 %', 12], ['3,5 Go', 3.5], ['12 ms', 12], ['5 €', 5], ['$10', 10], ['€ 12', 12],
  ['≈ 3', 3], ['1:30', 90], ['1:02:03', 3723], ['0.5', 0.5], ['1,234,567', 1234567], ['Paris', null], ['A1', null], ['', null],
]) {
  const v = t.valeurNombre(brut)
  verifier(`nombre ${JSON.stringify(brut)}`, v === attendu, `obtenu ${v}`)
}

console.log('Dates')
const jour = (a, m, j) => Date.UTC(a, m - 1, j)
for (const [brut, attendu] of [
  ['2024-03-15', jour(2024, 3, 15)], ['15/03/2024', jour(2024, 3, 15)], ['03/15/2024', jour(2024, 3, 15)], ['15.03.2024', jour(2024, 3, 15)],
  ['15 mars 2024', jour(2024, 3, 15)], ['1er janvier 2024', jour(2024, 1, 1)], ['janv. 2023', jour(2023, 1, 1)], ['Mar 5, 2024', jour(2024, 3, 5)],
  ['5 Aug 2023', jour(2023, 8, 5)], ['août 2022', jour(2022, 8, 1)], ['Paris', null], ['32/13/2024', null],
]) {
  const v = t.valeurDate(brut)
  verifier(`date ${JSON.stringify(brut)}`, v === attendu, `obtenu ${v}`)
}

console.log('Type de colonne et tri')
verifier('colonne de nombres', t.typeColonne(['1 200', '35', '—', '4,5']) === 'nombre')
verifier('colonne de dates', t.typeColonne(['2024-01-02', '15 mars 2023', '01/02/2020']) === 'date')
verifier('colonne de texte', t.typeColonne(['Paris', 'Lyon', '12']) === 'texte')
const lignes = [['Lyon', '522 250', '1er janvier 2024'], ['Paris', '2 165 423', '15/03/2024'], ['Évry', '—', '2019-02-11'], ['Nice', '348 085', 'mars 2021']]
verifier('tri numérique croissant, vide à la fin', t.ordreTri(lignes, 1, 'asc').join() === '3,0,1,2')
verifier('tri numérique décroissant, vide toujours à la fin', t.ordreTri(lignes, 1, 'desc').join() === '1,0,3,2')
verifier('tri par date', t.ordreTri(lignes, 2, 'asc').join() === '2,3,0,1')
verifier('tri alphabétique (accents à la française)', t.ordreTri(lignes, 0, 'asc').join() === '2,0,3,1')
verifier('tri stable sur égalité', t.ordreTri([['a', '1'], ['b', '1'], ['c', '0']], 1, 'asc').join() === '2,0,1')

console.log('CSV')
verifier('CSV simple', t.versCsv([['a', 'b'], ['1', '2']]) === 'a,b\n1,2')
verifier('CSV avec virgule, guillemets et retour à la ligne', t.versCsv([['x, y', 'il dit "oui"', 'a\nb']]) === '"x, y","il dit ""oui""","a\nb"')
verifier('CSV avec espace en bord', t.versCsv([[' a']]) === '" a"')

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
process.exit(echecs.length ? 1 : 0)
