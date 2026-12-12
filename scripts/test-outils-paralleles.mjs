// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Appels d'outils d'une étape (src/lib/executionOutils.ts, utilisé par src/chat.ts, executeTools), sans pont ni modèle :
 *
 *   node scripts/test-outils-paralleles.mjs
 *
 *  1. Lectures sans validation lancées ensemble (durée ≈ la plus longue, pas la somme) ; résultats rangés dans l'ordre
 *     des appels, quel que soit leur ordre d'arrivée.
 *  2. Barrières : une écriture attend les lectures lancées avant elle ; une lecture qui la suit attend sa fin.
 *  3. Outils à validation, commandes et écritures : un par un, dans l'ordre, même entourés de lectures.
 *  4. Arrêt : appels pas lancés marqués arrêtés ; lectures en cours abandonnées tout de suite (résultat tardif ignoré) ;
 *     commande en cours menée à son terme, comme avant ; validation en attente refusée.
 *  5. Pont (agent/strata.ts) : un appel n'est envoyé en avance que si ses arguments forment un objet JSON complet.
 */
import './ts-ext.mjs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const { executerAppels, lecturesWeb, OUTILS_LECTURE, rappelLectures } = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'executionOutils.ts')).href)
const { objetJsonComplet } = await import(pathToFileURL(path.join(RACINE, 'agent', 'strata.ts')).href)

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) ok++
  else echecs.push(`${nom}${detail ? ` — ${detail}` : ''}`)
  console.log(`${cond ? '✓' : '✗'} ${nom}${!cond && detail ? `\n    ${detail}` : ''}`)
}
const titre = (t) => console.log(`\n— ${t}`)
const dormir = (ms) => new Promise((r) => setTimeout(r, ms))

/**
 * Une étape simulée : chaque appel a un nom, une durée, et dit s'il demande une validation. Comme chat.ts, `lancer`
 * enregistre son résultat (ici dans `resultats`, à la place de l'appel) si l'appel est encore vivant.
 */
function etape(appels, o = {}) {
  const t0 = Date.now()
  const journal = []
  const resultats = appels.map(() => undefined)
  const arretes = []
  const ctl = o.ctl ?? new AbortController()
  const fin = executerAppels(appels, {
    signal: ctl.signal,
    arreter: (c) => arretes.push(c.nom),
    preparer: async (c) => {
      if (c.inconnu) {
        resultats[appels.indexOf(c)] = 'Outil inconnu'
        return null
      }
      return {
        parallele: OUTILS_LECTURE.has(c.outil) && !c.validation,
        lancer: async (vivant) => {
          if (c.validation) {
            // Comme waitDecision : refusée si l'utilisateur arrête pendant l'attente
            const d = await Promise.race([dormir(c.validation).then(() => 'allow'), new Promise((r) => ctl.signal.addEventListener('abort', () => r('deny')))])
            if (d === 'deny') {
              resultats[appels.indexOf(c)] = 'Arrêté'
              return
            }
          }
          journal.push(`début ${c.nom} ${Date.now() - t0}`)
          await dormir(c.duree)
          journal.push(`fin ${c.nom} ${Date.now() - t0}`)
          if (vivant()) resultats[appels.indexOf(c)] = `résultat ${c.nom}`
        },
      }
    },
  })
  return { fin: fin.then(() => Date.now() - t0), journal, resultats, arretes, ctl }
}
const quand = (journal, quoi) => Number(journal.find((l) => l.startsWith(`${quoi} `))?.split(' ').at(-1) ?? NaN)

// ======================================================================================================================
titre('Lectures en parallèle, résultats dans l’ordre des appels')
{
  const e = etape([
    { nom: 'lire a', outil: 'read_file', duree: 300 },
    { nom: 'page b', outil: 'web_fetch', duree: 100 },
    { nom: 'cherche c', outil: 'web_search', duree: 200 },
    { nom: 'dossier d', outil: 'list_dir', duree: 50 },
  ])
  const ms = await e.fin
  verifier('quatre lectures lancées ensemble : ≈ la plus longue (300 ms), pas la somme (650 ms)', ms < 450, `${ms} ms`)
  verifier('toutes lancées avant que la première finisse', ['lire a', 'page b', 'cherche c', 'dossier d'].every((n) => quand(e.journal, `début ${n}`) < 40))
  verifier('arrivées dans le désordre…', e.journal.filter((l) => l.startsWith('fin')).map((l) => l.split(' ').slice(1, 3).join(' ')).join(',') === 'dossier d,page b,cherche c,lire a')
  verifier('… rangées dans l’ordre des appels', e.resultats.join('|') === 'résultat lire a|résultat page b|résultat cherche c|résultat dossier d')
}

// ======================================================================================================================
titre('Barrières : écriture, commande, dossier de travail')
{
  const e = etape([
    { nom: 'lire a', outil: 'read_file', duree: 200 },
    { nom: 'lire b', outil: 'read_file', duree: 100 },
    { nom: 'écrire a', outil: 'write_file', duree: 100 },
    { nom: 'relire a', outil: 'read_file', duree: 50 },
    { nom: 'page', outil: 'web_fetch', duree: 50 },
    { nom: 'dossier', outil: 'set_working_dir', duree: 30 },
    { nom: 'lister', outil: 'list_dir', duree: 30 },
  ])
  await e.fin
  verifier('l’écriture attend les lectures lancées avant elle', quand(e.journal, 'début écrire a') >= quand(e.journal, 'fin lire a'))
  verifier('la lecture qui suit l’écriture attend sa fin (elle lit la nouvelle version)', quand(e.journal, 'début relire a') >= quand(e.journal, 'fin écrire a'))
  verifier('… et part avec la lecture suivante', Math.abs(quand(e.journal, 'début page') - quand(e.journal, 'début relire a')) < 20)
  verifier('set_working_dir est une barrière : la liste suivante voit le nouveau dossier', quand(e.journal, 'début lister') >= quand(e.journal, 'fin dossier') && quand(e.journal, 'début dossier') >= quand(e.journal, 'fin page'))
  verifier('résultats dans l’ordre des appels', e.resultats.join('|') === 'résultat lire a|résultat lire b|résultat écrire a|résultat relire a|résultat page|résultat dossier|résultat lister')
}

// ======================================================================================================================
titre('Outils à validation et commandes : un par un, dans l’ordre')
{
  const e = etape([
    { nom: 'commande 1', outil: 'run_command', duree: 80 },
    { nom: 'lecture hors du dossier', outil: 'read_file', duree: 50, validation: 60 },
    { nom: 'commande 2', outil: 'run_command', duree: 80 },
    { nom: 'lecture', outil: 'read_file', duree: 50 },
    { nom: 'inconnu', outil: 'x', inconnu: true },
    { nom: 'calcul', outil: 'run_python', duree: 40 },
  ])
  await e.fin
  const debuts = e.journal.filter((l) => l.startsWith('début')).map((l) => l.split(' ').slice(1, -1).join(' '))
  verifier('ordre respecté', debuts.join(',') === 'commande 1,lecture hors du dossier,commande 2,lecture,calcul', debuts.join(','))
  verifier('la lecture à valider attend la commande d’avant, puis sa validation', quand(e.journal, 'début lecture hors du dossier') >= quand(e.journal, 'fin commande 1') + 55)
  verifier('jamais deux non-lectures en même temps', quand(e.journal, 'début commande 2') >= quand(e.journal, 'fin lecture hors du dossier') && quand(e.journal, 'début calcul') >= quand(e.journal, 'fin lecture'))
  verifier('appel réglé sans être lancé (outil inconnu) : sa place gardée', e.resultats[4] === 'Outil inconnu')
}

// ======================================================================================================================
titre('Arrêt par l’utilisateur')
{
  const e = etape([
    { nom: 'lire a', outil: 'read_file', duree: 400 },
    { nom: 'page b', outil: 'web_fetch', duree: 50 },
    { nom: 'écrire', outil: 'write_file', duree: 50 },
    { nom: 'lire c', outil: 'read_file', duree: 50 },
  ])
  setTimeout(() => e.ctl.abort(), 120)
  const ms = await e.fin
  verifier('l’arrêt n’attend pas la lecture lente en cours (400 ms)', ms < 250, `${ms} ms`)
  verifier('lecture en cours abandonnée et marquée arrêtée ; appels pas lancés aussi', e.arretes.join(',') === 'lire a,écrire,lire c', e.arretes.join(','))
  verifier('lecture finie avant l’arrêt : son résultat est gardé', e.resultats[1] === 'résultat page b')
  await dormir(350)
  verifier('résultat tardif de la lecture abandonnée ignoré', e.resultats[0] === undefined)
  verifier('rien n’a été écrit après l’arrêt', !e.journal.some((l) => l.startsWith('début écrire')))
}
{
  const e = etape([
    { nom: 'commande longue', outil: 'run_command', duree: 250 },
    { nom: 'lire', outil: 'read_file', duree: 50 },
  ])
  setTimeout(() => e.ctl.abort(), 60)
  const ms = await e.fin
  verifier('commande en cours menée à son terme, comme avant (ce qu’elle a fait compte)', ms >= 240 && e.resultats[0] === 'résultat commande longue', `${ms} ms`)
  verifier('… la suite n’est pas lancée', e.arretes.join(',') === 'lire' && !e.journal.some((l) => l.startsWith('début lire')))
}
{
  const e = etape([
    { nom: 'lire', outil: 'read_file', duree: 30 },
    { nom: 'commande à valider', outil: 'run_command', duree: 50, validation: 5000 },
    { nom: 'après', outil: 'list_dir', duree: 30 },
  ])
  setTimeout(() => e.ctl.abort(), 100)
  const ms = await e.fin
  verifier('validation en attente : refusée à l’arrêt, sans attendre', ms < 300 && e.resultats[1] === 'Arrêté', `${ms} ms`)
  verifier('… l’appel suivant est marqué arrêté', e.arretes.join(',') === 'après')
}
{
  const ctl = new AbortController()
  ctl.abort()
  const e = etape([{ nom: 'a', outil: 'read_file', duree: 10 }, { nom: 'b', outil: 'run_command', duree: 10 }], { ctl })
  await e.fin
  verifier('déjà arrêté : rien ne part, tout est marqué arrêté', e.arretes.join(',') === 'a,b' && !e.journal.length)
}

// ======================================================================================================================
titre('Rappel de conclure après beaucoup de lectures web')
verifier('seules les lectures web comptent', lecturesWeb([{ name: 'web_fetch' }, { name: 'read_file' }, { name: 'web_search' }, { name: 'web_view' }]) === 3)
verifier('rien avant 12, une fois à 12, puis à 24 (même en sautant le nombre exact)', rappelLectures(9, 11) === '' && rappelLectures(11, 13).includes('13 lectures web') && rappelLectures(13, 15) === '' && rappelLectures(22, 24) !== '' && rappelLectures(3, 3) === '')

// ======================================================================================================================
titre('Pont : appel envoyé en avance seulement quand il est complet')
verifier('objet JSON entier : complet', objetJsonComplet('{"path": "bot.py"}') && objetJsonComplet('{}') && objetJsonComplet('{"a": {"b": [1, 2]}} '))
verifier('morceaux d’arguments : pas complets', !objetJsonComplet('') && !objetJsonComplet('{"path": "bo') && !objetJsonComplet('{"a": {"b": 1}') && !objetJsonComplet('{"a": "}"'))
verifier('autre chose qu’un objet : pas un appel complet', !objetJsonComplet('[1]') && !objetJsonComplet('"x"') && !objetJsonComplet('null'))

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
for (const e of echecs) console.log(`  ✗ ${e}`)
process.exit(echecs.length ? 1 : 0)
