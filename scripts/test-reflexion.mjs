// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Réflexion automatique (src/lib/reflexion.ts) et activation de l'outil « Calculer » (wantsCalc, src/lib/intent.ts) :
 * plus d'une centaine de demandes variées, en français et en anglais, avec le niveau attendu.
 *
 * Vérifie aussi les niveaux choisis à la main, les plafonds, et le niveau des étapes de l'agent (niveauEtape).
 *
 *   node scripts/test-reflexion.mjs           tous les cas ; code de sortie 1 au moindre écart
 *   node scripts/test-reflexion.mjs --tout    affiche aussi la raison de chaque cas réussi
 *
 * Aucun modèle n'est appelé : le classement est fait de motifs locaux. Mesure aussi le temps moyen d'un classement.
 */
import './ts-ext.mjs' // imports sans extension des modules TypeScript (reflexion.ts → ./intent)
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const r = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'reflexion.ts')).href)
const intent = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'intent.ts')).href)
const TOUT = process.argv.includes('--tout')

const LONG =
  "Je travaille depuis trois ans dans la même entreprise et je sens que je stagne. Mon manager est sympathique mais il ne " +
  "me confie jamais de nouveaux projets, et j'hésite entre demander une mobilité interne ou chercher ailleurs. Qu'en penses-tu ?"
const GROS_CODE = '```python\n' + Array.from({ length: 34 }, (_, i) => `ligne_${i} = traiter(donnees[${i}])`).join('\n') + '\n```\nTu peux regarder ?'

// [texte, niveau attendu, pièces jointes facultatives]
const CAS = [
  // ----- aucune : politesse, conversation, questions simples, commandes
  ['Salut !', 'aucune'],
  ['Bonjour, ça va ?', 'aucune'],
  ['Merci beaucoup', 'aucune'],
  ["Merci pour l'explication, c'est clair", 'aucune'],
  ['ok', 'aucune'],
  ['Bonne nuit Lumen', 'aucune'],
  ['Hello there', 'aucune'],
  ['Thanks!', 'aucune'],
  ["Quelle est la capitale de l'Australie ?", 'aucune'],
  ['Qui a peint la Joconde ?', 'aucune'],
  ["C'est quoi un trou noir ?", 'aucune'],
  ['Quel temps fait-il à Mulhouse ?', 'aucune'],
  ['Ouvre Safari', 'aucune'],
  ['Mets de la musique', 'aucune'],
  ["Tu t'appelles comment ?", 'aucune'],
  ['What is the capital of Japan?', 'aucune'],
  ['Who wrote Les Misérables?', 'aucune'],
  ['Ouvre la calculatrice', 'aucune'],
  ["J'ai 3 chats et un chien", 'aucune'],
  ['Combien coûte un iPhone 16 ?', 'aucune'],
  ["Combien d'habitants à Paris ?", 'aucune'],
  ['On est quel jour ?', 'aucune'],
  ['Raconte-moi une blague', 'aucune'],
  ["Tu peux m'aider ?", 'aucune'],
  ['Quelle heure est-il à Tokyo ?', 'aucune'],
  ['Cherche les dernières actualités sur la Lune', 'aucune'],
  ["D'accord, vas-y", 'aucune'],
  ['Quel est ton modèle ?', 'aucune'],
  ['Good morning, how are you?', 'aucune'],
  ['Donne-moi un synonyme de rapide', 'aucune'],
  ['Il y a 3 jours, j’ai vu un super film', 'aucune'],
  ['Le périmètre du projet a changé', 'aucune'],
  ["J'ai mal aux sinus depuis hier", 'aucune'],
  ['Combien de minutes pour cuire un œuf dur ?', 'aucune'],
  ['Combien de calories dans une pomme ?', 'aucune'],
  ["J'ai 2 enfants et 1 chien, je les aime plus que tout", 'aucune'],
  ['Quelle est la population de la France en 2024 ?', 'aucune'],

  // ----- rapide : explication, conseil, rédaction, traduction, petit calcul (réflexion courte)
  // ----- moyenne : petit code, image à décrire, document, longue demande
  ['Explique-moi la photosynthèse', 'rapide'],
  ['Pourquoi le ciel est-il bleu ?', 'rapide'],
  ['Quelle est la différence entre un virus et une bactérie ?', 'rapide'],
  ['Rédige un mail pour décaler ma réunion de demain', 'rapide'],
  ["Écris un poème sur l'automne", 'rapide'],
  ['Traduis ce paragraphe en anglais : Le chat dort sur le canapé.', 'rapide'],
  ['Écris une fonction Python qui inverse une chaîne', 'moyenne'],
  ['Donne-moi une regex pour valider une adresse e-mail', 'moyenne'],
  ['Comment fonctionne un moteur à combustion ?', 'rapide'],
  ['Explain how HTTPS works', 'rapide'],
  ['Write a short cover letter for a junior developer job', 'rapide'],
  ['Why do cats purr?', 'rapide'],
  ['Compare Python et JavaScript pour un débutant', 'moyenne'],
  ['Quels sont les avantages et inconvénients du télétravail ?', 'rapide'],
  ["Corrige l'orthographe de cette phrase : je mangé une pome", 'rapide'],
  ['Écris une requête SQL qui liste les clients de Paris', 'moyenne'],
  ['Décris cette image', 'moyenne', { images: 1 }],
  ['Que penses-tu de ce texte ?', 'moyenne', { fichiers: ['nouvelle.txt'] }],
  ['Combien font 2 + 2 ?', 'rapide'],
  ['How do I center a div in CSS?', 'moyenne'],
  ['Reformule cette phrase de façon plus polie : envoie-moi le fichier', 'rapide'],
  ['Donne-moi des conseils pour mieux dormir', 'rapide'],
  ['Write a bash one-liner to count files in a folder', 'moyenne'],
  ['Explique-moi ce code :\n```js\nconst x = [1, 2, 3].map((n) => n * 2)\n```', 'moyenne'],
  ['Raconte une histoire courte pour un enfant de 5 ans', 'rapide'],
  [LONG, 'moyenne'],
  ["C'est quoi la différence entre let et const en JavaScript ?", 'moyenne'],
  ['Comment faire une pâte à crêpes ?', 'rapide'],
  ['Summarize the plot of Hamlet', 'rapide'],
  ['', 'moyenne', { images: 1 }],
  ['Pourquoi mon wifi ne marche pas ?', 'rapide'],
  ['Comment résoudre un conflit avec un collègue ?', 'rapide'],
  ['Je veux apprendre le piano, par où commencer ?', 'rapide'],
  ["Écris un script Python qui calcule la moyenne d'une liste", 'moyenne'],
  ['Combien font 7 × 8 ?', 'rapide'],
  // Code à écrire sans langage nommé : la réflexion doit s'activer (le « bot » au lieu de « client » venait d'une réponse sans réflexion)
  ['Crée un bot Discord qui répond à !ping', 'moyenne'],
  ['Fais-moi un bot discord', 'moyenne'],
  ['Écris un bot discord.js avec une commande /ping', 'moyenne'],
  ['fais un site web pour mon resto', 'moyenne'],
  ['crée une API REST', 'moyenne'],
  ['Quelles sont les preuves du réchauffement climatique ?', 'aucune'],

  // ----- poussée : calcul, comptage, dates, logique, débogage, code complexe, planification, image à lire
  ['Combien font 347 × 892 ?', 'poussee'],
  ['Calcule 15 % de 2 340 €', 'poussee'],
  ['Combien de r dans le mot strawberry ?', 'poussee'],
  ["How many r's are in strawberry?", 'poussee'],
  ["Résous l'équation 3x² - 5x + 2 = 0", 'poussee'],
  ['Quel est le plus grand : 9.11 ou 9.9 ?', 'poussee'],
  ['Combien de jours entre le 3 mars 2026 et le 14 juillet 2026 ?', 'poussee'],
  ['Quel jour de la semaine tombait le 1er janvier 2000 ?', 'poussee'],
  ["Si j'ai 12 pommes et que j'en donne un tiers à Paul puis 2 à Marie, combien m'en reste-t-il ?", 'poussee'],
  ['Un train part à 14 h 20 et roule à 120 km/h pendant 2 h 45. Quelle distance parcourt-il ?', 'poussee'],
  ['Énigme : un fermier doit traverser une rivière avec un loup, une chèvre et un chou.', 'poussee'],
  ["Trois personnes : l'une ment toujours, l'autre dit toujours la vérité, la dernière répond au hasard. Qui ment ?", 'poussee'],
  ["Mon code Python plante avec une KeyError, pourquoi ?\n```python\nprint(d['a'])\n```", 'poussee'],
  ['Débogue ce programme : il ne compile pas', 'poussee'],
  ['Pourquoi ma fonction récursive fait un stack overflow ?', 'poussee'],
  ['Planifie mon voyage de 10 jours au Japon avec un budget de 3000 €', 'poussee'],
  ['Fais-moi un plan de révision détaillé pour le bac sur 6 semaines', 'poussee'],
  ['Combien de lettres dans « anticonstitutionnellement » ?', 'poussee'],
  ['Compte les voyelles dans cette phrase : le petit chat boit du lait', 'poussee'],
  ['Prove that the square root of 2 is irrational', 'poussee'],
  ['What is 17% of 4,560?', 'poussee'],
  ['Calculate the compound interest on $10,000 at 5% for 7 years', 'poussee'],
  ['Solve for x: 2x + 7 = 31', 'poussee'],
  ['Combien de personnes sur cette photo ?', 'poussee', { images: 1 }],
  ['Lis le texte de cette facture et donne-moi le total', 'poussee', { images: 1 }],
  ["Démontre que la somme des angles d'un triangle vaut 180°", 'poussee'],
  ['Quelle est la dérivée de x³·sin(x) ?', 'poussee'],
  ["Calcule la moyenne et l'écart-type de 12, 15, 18, 22, 9", 'poussee'],
  ['Convertis 72 °F en Celsius', 'poussee'],
  ['Implémente un algorithme de Dijkstra en Rust avec un tas binaire', 'poussee'],
  ['Écris un jeu de Snake complet en Python avec pygame', 'poussee'],
  ['Optimise cet algorithme, il est en O(n²)', 'poussee'],
  ["J'ai une fuite mémoire dans mon serveur Node.js, comment la trouver ?", 'poussee'],
  ['Quel est le prochain nombre : 2, 6, 12, 20, 30, ?', 'poussee'],
  ['Réfléchis bien : un escargot monte de 3 m le jour et redescend de 2 m la nuit dans un puits de 10 m.', 'poussee'],
  ['How many days are there between January 15 and April 3?', 'poussee'],
  ["Riddle: what has keys but can't open locks?", 'poussee'],
  ['Fix this bug: TypeError: undefined is not a function', 'poussee'],
  ["Probabilité d'obtenir deux six en lançant deux dés ?", 'poussee'],
  ['Combien de façons de ranger 5 livres sur une étagère ?', 'poussee'],
  ['Explique étape par étape comment résoudre 2x + 3 = 11', 'poussee'],
  ['Quel âge aura une personne née le 29 février 1996 le 1er mars 2030 ?', 'poussee'],
  ['Mon script bash ne marche pas :\n```bash\nfor f in *.txt do echo $f done\n```', 'poussee'],
  ['Build a REST API in Go with JWT auth and PostgreSQL', 'poussee'],
  ['Compare 0,1 + 0,2 et 0,3 : lequel est le plus grand ?', 'poussee'],
  ['Fais un emploi du temps pour ma semaine avec sport, travail et révisions', 'poussee'],
  ['Je dois répartir 1 250 € entre 3 personnes au prorata de 2, 3 et 5. Combien chacun ?', 'poussee'],
  ['Lequel est le plus grand, 2^100 ou 10^30 ?', 'poussee'],
  ['Sudoku : aide-moi à résoudre cette grille', 'poussee'],
  ['Quelle est la somme des nombres de 1 à 1000 ?', 'poussee'],
  ['Quelle heure sera-t-il dans 3 h 45 si il est 22 h 30 ?', 'poussee'],
  ['Count the vowels in "encyclopedia"', 'poussee'],
  ['Il est quelle heure sur cette horloge ?', 'poussee', { images: 1 }],
  ['Calcule la moyenne de la colonne prix', 'poussee', { fichiers: ['ventes.csv'] }],
  ["Aire d'un cercle de rayon 7 cm ?", 'poussee'],
  ['Analyse ce code et trouve le bug', 'poussee'],
  [GROS_CODE, 'poussee'],
  ['Think step by step: is 1001 a prime number?', 'poussee'],
  ["Pour 4 personnes il faut 250 g de farine. Combien pour 7 personnes ?", 'poussee'],
  ["What's 15 times 23?", 'poussee'],
  ['Je pèse 80 kg et mesure 1,80 m, quel est mon IMC ?', 'poussee'],
  ['Combien de jours avant Noël ?', 'poussee'],
  ['Est-ce que 7919 est premier ?', 'poussee'],
  ['I have 5 apples and eat 2, how many are left?', 'poussee'],
  ['Crée une application de to-do en React avec une base de données', 'poussee'],
]

// Activation de l'outil « Calculer » : [texte, attendu, fichiers]
const CALC = [
  ['Combien font 347 × 892 ?', true],
  ['Calcule 15 % de 2 340 €', true],
  ['Combien de jours entre le 3 mars et le 14 juillet ?', true],
  ['Combien de r dans strawberry ?', true],
  ['Quelle est la moyenne de 12, 15 et 18 ?', true],
  ['Analyse ces données', true, ['mesures.csv']],
  ['Convertis 5 miles en km', true],
  ['Lequel est le plus grand : 9.11 ou 9.9 ?', true],
  ['Salut, ça va ?', false],
  ['Ouvre la calculatrice', false],
  ['Explique-moi la photosynthèse', false],
  ['Écris un poème sur la mer', false],
  ["Il y a 3 jours, j'ai vu un super film", false],
  ['Le périmètre du projet a changé', false],
  ["J'ai 30 euros en poche", false],
  ['Combien coûte un iPhone 16 ?', false],
  ['Explique ce code :\n```python\ntotal = 3 * 4 + 2\n```', false],
]

let ok = 0
const echecs = []
console.log('Réflexion automatique')
for (const [texte, attendu, pj] of CAS) {
  const j = r.niveauReflexion(texte, pj)
  const court = JSON.stringify(texte.length > 70 ? `${texte.slice(0, 67)}…` : texte) + (pj ? ` ${JSON.stringify(pj)}` : '')
  if (j.niveau === attendu) {
    ok++
    if (TOUT) console.log(`  ok  ${attendu.padEnd(7)} ${court}  (${j.raison})`)
  } else {
    echecs.push(court)
    console.log(`  ÉCHEC  ${court} : ${j.niveau} (${j.raison}) au lieu de ${attendu}`)
  }
}
const parNiveau = Object.fromEntries(['aucune', 'rapide', 'moyenne', 'poussee'].map((n) => [n, CAS.filter((c) => c[1] === n).length]))
console.log(`  ${CAS.length} demandes (${parNiveau.aucune} aucune, ${parNiveau.rapide} rapide, ${parNiveau.moyenne} moyenne, ${parNiveau.poussee} poussée)`)

console.log('Outil « Calculer » (wantsCalc)')
for (const [texte, attendu, fichiers] of CALC) {
  const v = intent.wantsCalc(texte, fichiers)
  if (v === attendu) {
    ok++
    if (TOUT) console.log(`  ok  ${String(attendu).padEnd(5)} ${JSON.stringify(texte)}`)
  } else {
    echecs.push(`calc ${texte}`)
    console.log(`  ÉCHEC  ${JSON.stringify(texte)} : ${v} au lieu de ${attendu} (${intent.calcReason(texte, fichiers)})`)
  }
}

console.log('Réglage de l’utilisateur et paramètre envoyé')
const verifier = (nom, cond) => (cond ? ok++ : (echecs.push(nom), console.log(`  ÉCHEC  ${nom}`)))
verifier('« jamais » coupe même un calcul', r.niveauSelonMode('off', 'poussee') === 'aucune')
verifier('« toujours » réfléchit au moins moyennement', r.niveauSelonMode('on', 'aucune') === 'moyenne')
verifier('« toujours » garde poussée', r.niveauSelonMode('on', 'poussee') === 'poussee')
verifier('« auto » suit le classement', r.niveauSelonMode('auto', 'aucune') === 'aucune' && r.niveauSelonMode('auto', 'poussee') === 'poussee')
verifier('local : aucune → false', r.thinkPour('aucune') === false)
verifier('local : rapide, moyenne et poussée → true (début de prompt identique)', ['rapide', 'moyenne', 'poussee'].every((n) => r.thinkPour(n) === true))
verifier('en ligne : low, medium et high', r.thinkPour('rapide', true) === 'low' && r.thinkPour('moyenne', true) === 'medium' && r.thinkPour('poussee', true) === 'high')

console.log('Niveaux choisis à la main, réglages enregistrés')
for (const n of ['rapide', 'moyenne', 'poussee'])
  verifier(`manuel « ${n} » passe avant le jugement`, r.niveauSelonMode(n, 'aucune') === n && r.niveauSelonMode(n, 'poussee') === n)
verifier('anciens réglages gardés : auto, on, off, booléens', r.modeReflexionDe('auto') === 'auto' && r.modeReflexionDe('on') === 'on' && r.modeReflexionDe('off') === 'off' &&
  r.modeReflexionDe(true) === 'auto' && r.modeReflexionDe(false) === 'off' && r.modeReflexionDe(undefined) === 'auto' && r.modeReflexionDe('poussee') === 'poussee' && r.modeReflexionDe('n’importe') === 'auto')
verifier('plafonds croissants (aucune 0 < rapide < moyenne < poussée)', r.BUDGET_REFLEXION.aucune === 0 && r.BUDGET_REFLEXION.rapide < r.BUDGET_REFLEXION.moyenne && r.BUDGET_REFLEXION.moyenne < r.BUDGET_REFLEXION.poussee)
verifier('poussée plafonnée bien sous les 13 936 jetons du 08/12/2026', r.BUDGET_REFLEXION.poussee <= 8192)
verifier('consignes du message : rapide et poussée seulement', r.noteDuNiveau('rapide') === r.NOTE_RAPIDE && r.noteDuNiveau('poussee') === r.NOTE_POUSSEE && r.noteDuNiveau('moyenne') === '' && r.noteDuNiveau(undefined) === '')

console.log('Étapes de l’agent et du Labo (niveauEtape)')
const etape = (mode, premier, pas) => r.niveauEtape(mode, premier, pas).niveau
verifier('1re étape : le niveau de la demande', etape('auto', 'poussee', { etape: 0 }) === 'poussee')
verifier('étapes suivantes : rapide', etape('auto', 'poussee', { etape: 1 }) === 'rapide' && etape('auto', 'moyenne', { etape: 5 }) === 'rapide')
verifier('demande jugée simple : les étapes suivantes restent sans réflexion', etape('auto', 'aucune', { etape: 2 }) === 'aucune')
verifier('« toujours » : jamais sans réflexion', etape('on', 'moyenne', { etape: 2 }) === 'rapide')
verifier('le modèle demande plus', etape('auto', 'poussee', { etape: 2, demande: 'poussee' }) === 'poussee' && r.niveauEtape('auto', 'poussee', { etape: 2, demande: 'poussee' }).raison === 'demandée par le modèle')
verifier('le modèle demande moins', etape('auto', 'poussee', { etape: 2, demande: 'aucune' }) === 'aucune')
verifier('un échec : un cran de plus (moyenne au moins)', etape('auto', 'poussee', { etape: 2, echecs: 1 }) === 'moyenne' && etape('auto', 'aucune', { etape: 2, echecs: 1 }) === 'moyenne')
verifier('deux échecs de suite : poussée', etape('auto', 'moyenne', { etape: 3, echecs: 2 }) === 'poussee')
verifier('échec après une demande de moyenne : poussée', etape('auto', 'poussee', { etape: 3, demande: 'moyenne', echecs: 1 }) === 'poussee')
verifier('« jamais » : aucune, même après un échec', etape('off', 'aucune', { etape: 2, echecs: 3 }) === 'aucune')
verifier('niveau choisi à la main : 1re étape et plafond', etape('rapide', 'rapide', { etape: 0 }) === 'rapide' && etape('rapide', 'rapide', { etape: 3, echecs: 2 }) === 'rapide' &&
  etape('moyenne', 'moyenne', { etape: 3, echecs: 2 }) === 'moyenne' && etape('poussee', 'poussee', { etape: 3, echecs: 2 }) === 'poussee')

console.log('Demande du modèle (« [réflexion : poussée] »)')
const d1 = r.demandeDeReflexion("J'ai une erreur de compilation à comprendre.\n[réflexion : poussée]\n")
verifier('marqueur lu et retiré', d1.niveau === 'poussee' && d1.texte === "J'ai une erreur de compilation à comprendre.")
verifier('variantes : Réflexion, sans accent, rapide', r.demandeDeReflexion('[Reflexion: rapide]').niveau === 'rapide' && r.demandeDeReflexion('**[réflexion : moyenne]**').niveau === 'moyenne')
verifier('le dernier marqueur compte', r.demandeDeReflexion('[réflexion : poussée]\nOK\n[réflexion : rapide]').niveau === 'rapide')
verifier('pas de marqueur dans une phrase', r.demandeDeReflexion('Je pourrais écrire [réflexion : poussée] ici').niveau === undefined)

// Rapidité : le classement tourne à chaque frappe (puce du composer)
const t0 = performance.now()
let n = 0
for (let k = 0; k < 20; k++) for (const [texte, , pj] of CAS) (r.niveauReflexion(texte, pj), n++)
const us = ((performance.now() - t0) * 1000) / n
verifier(`classement rapide (${us.toFixed(1)} µs par demande)`, us < 2000)
console.log(`  ${us.toFixed(1)} µs par demande en moyenne`)

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
process.exit(echecs.length ? 1 : 0)
