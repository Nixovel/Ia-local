// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Affichage fluide des réponses (src/lib/blocs.ts, src/lib/codeblocks.ts, src/lib/flux.ts, src/lib/maths.ts) :
 *
 *   node scripts/test-fluidite.mjs      code de sortie 1 au moindre écart
 *
 *  1. Découpage en blocs : chaque bloc analysé à part donne EXACTEMENT le même arbre Markdown (remark + GFM, positions
 *     retirées) que la réponse entière, sur des réponses variées (listes aérées, code avec lignes vides, formules,
 *     tableaux, citations, code indenté, commentaires HTML) ; pas de découpage avec des liens ou notes par référence.
 *  2. Pendant l'écriture (chaque préfixe d'une réponse, comme components/Markdown.tsx) : un bloc fini ne change plus
 *     jamais ; seul le dernier grandit.
 *  3. Fichiers de la conversation (conversationFiles, mis en cache par message) : même résultat que l'ancien calcul
 *     (tout relu à chaque fois), noms « extrait-N » compris ; mêmes objets pour les messages inchangés et pour les
 *     blocs déjà finis d'une réponse qui s'écrit.
 * Aucun navigateur : on compare des données.
 */
import './ts-ext.mjs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { unified } from 'unified'
import remarkParse from 'remark-parse'
import remarkGfm from 'remark-gfm'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (f) => import(pathToFileURL(path.join(RACINE, 'src', 'lib', f)).href)
const { decouperBlocs } = await imp('blocs.ts')
const cb = await imp('codeblocks.ts')
const { stabiliserFlux } = await imp('flux.ts')
const { convertirMaths } = await imp('maths.ts')

let ok = 0
const echecs = []
const verifier = (nom, cond, detail = '') => {
  if (cond) ok++
  else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` — ${detail}` : ''}`)
  }
}

// ---------- 1. Même arbre Markdown, en blocs ou en entier
const analyseur = unified().use(remarkParse).use(remarkGfm)
const sansPositions = (n) => JSON.stringify(n, (k, v) => (k === 'position' ? undefined : v))
const arbre = (md) => analyseur.runSync(analyseur.parse(md))
const memeRendu = (md) => {
  const entier = arbre(md).children
  const parBlocs = decouperBlocs(md).flatMap((b) => arbre(b).children)
  return sansPositions(entier) === sansPositions(parBlocs)
}

const REPONSES = {
  simple: '## Titre\n\nUn paragraphe **gras** et `code`.\n\nUn autre paragraphe.\n\n- a\n- b\n\nFin.',
  listeAeree: '1. Premier\n\n2. Deuxième\n\n   suite indentée du deuxième\n\n3. Troisième\n\nTexte après.',
  listeAvecCode: '- Étape :\n\n  ```python\n  x = 1\n\n  y = 2\n  ```\n\n- Autre étape\n\nFin.',
  codeAvecVides: 'Voici :\n\n```python:app.py\nimport os\n\n\ndef f():\n    pass\n\n# fin\n```\n\nEt après.',
  tildes: '~~~\nbloc\n\nencore\n~~~\n\nTexte.',
  fenceDansFence: '````md\n```js\nx\n```\n\nsuite\n````\n\nAprès.',
  tableau: 'Avant.\n\n| A | B |\n|---|---:|\n| 1 | 2,5 |\n| 3 | 4 |\n\nAprès le tableau.',
  citation: '> une citation\n> sur deux lignes\n\n> une autre citation\n\nTexte.',
  codeIndente: 'Paragraphe.\n\n    code indenté\n\n    encore du code\n\nTexte.',
  commentaire: 'Texte.\n\n<!-- commentaire\n\nsur plusieurs lignes -->\n\nSuite.',
  regles: 'Texte.\n\n---\n\nAutre.\n\n* * *\n\nFin.',
  titreSetext: 'Titre\n=====\n\nSous-titre\n---\n\nTexte.',
  html: '<div>\n\nbloc html\n\n</div>\n\nTexte.',
  imbrique: '- a\n  - b\n\n    texte de b\n\n  - c\n\nFin.',
  maths: convertirMaths('La formule $E = mc^2$ et :\n\n$$\n\\int_0^1 x^2\\,dx\n\n= \\frac{1}{3}\n$$\n\nPuis $a^2 + b^2 = c^2$.'),
  videsEnTete: '\n\n\nTexte.\n\n\n\nAutre.\n\n',
}
console.log('1. Découpage en blocs : même arbre Markdown')
for (const [nom, md] of Object.entries(REPONSES)) verifier(`même arbre : ${nom}`, memeRendu(md))
verifier('découpe bien un texte en plusieurs blocs', decouperBlocs(REPONSES.simple).length === 4, String(decouperBlocs(REPONSES.simple).length))
verifier('liste aérée : un seul bloc', decouperBlocs(REPONSES.listeAeree).length === 2)
verifier('code avec lignes vides : jamais coupé', decouperBlocs(REPONSES.codeAvecVides).every((b) => (b.match(/```/g) ?? []).length % 2 === 0))
verifier('commentaire HTML sur plusieurs lignes : pas coupé', decouperBlocs(REPONSES.commentaire).some((b) => b.includes('<!--') && b.includes('-->')))
const avecRef = 'Voir [la doc][1].\n\nAutre paragraphe.\n\n[1]: https://example.com'
verifier('liens par référence : pas de découpage', decouperBlocs(avecRef).length === 1 && memeRendu(avecRef))
const avecNote = 'Une affirmation[^1].\n\nSuite.\n\n[^1]: La source.'
verifier('notes de bas de page : pas de découpage', decouperBlocs(avecNote).length === 1 && memeRendu(avecNote))
verifier('texte sans ligne vide : un bloc', decouperBlocs('a\nb\nc').length === 1)

// Une grande réponse générée, avec de tout
const PHRASES = ['Je dois vérifier chaque hypothèse.', 'Si la liste est vide, on renvoie zéro.', 'Reprenons le calcul : 17 × 23 = 391.']
function grandeReponse(k) {
  const p = [`## Partie ${k}\n`, `Explication **${k}** : ${PHRASES[k % 3]} On utilise \`f_${k}()\`.\n`, '- point un\n- point deux\n']
  if (k % 2 === 0) p.push(`\`\`\`python\n${Array.from({ length: 12 }, (_, i) => (i % 4 === 3 ? '' : `x_${i} = ${i}`)).join('\n')}\n\`\`\`\n`)
  if (k % 3 === 0) p.push('| Col | Val |\n|---|---|\n| a | 1 |\n')
  if (k % 4 === 0) p.push('> Note : à vérifier.\n')
  p.push('1. un\n\n2. deux\n')
  return p.join('\n')
}
const longue = Array.from({ length: 12 }, (_, k) => grandeReponse(k)).join('\n')
verifier('grande réponse : même arbre', memeRendu(longue))
verifier('grande réponse : découpée en nombreux blocs', decouperBlocs(longue).length > 30, String(decouperBlocs(longue).length))

// ---------- 2. Pendant l'écriture : les blocs finis ne bougent plus
console.log('2. Écriture en direct : un bloc fini ne change plus')
{
  let precedents = []
  let stable = true
  let detail = ''
  for (let n = 1; n <= longue.length; n += 3) {
    const blocs = decouperBlocs(convertirMaths(stabiliserFlux(longue.slice(0, n)), true), true)
    for (let i = 0; i < precedents.length - 1; i++)
      if (blocs[i] !== precedents[i]) {
        stable = false
        detail = `préfixe ${n}, bloc ${i}`
      }
    if (!stable) break
    precedents = blocs
  }
  verifier('grande réponse écrite caractère par caractère : blocs finis identiques', stable, detail)
  const finale = decouperBlocs(convertirMaths(stabiliserFlux(longue), true), true)
  const terminee = decouperBlocs(convertirMaths(longue))
  verifier('à la fin : mêmes blocs qu’une réponse terminée (au dernier près)', finale.slice(0, -1).every((b, i) => b === terminee[i]))
  verifier('en cours : la dernière ligne, pas finie, ne commence pas de bloc', decouperBlocs('Texte.\n\n2', true).length === 1 && decouperBlocs('Texte.\n\n2', false).length === 2)
}

// ---------- 3. Fichiers de la conversation : cache par message
console.log('3. Fichiers de la conversation (cache par message)')
// L'ancien calcul, tout relu à chaque fois (référence)
function reference(messages) {
  const files = []
  let unnamed = 0
  for (const m of messages) {
    if (m.role === 'user') {
      for (const a of m.attachments ?? []) {
        if (a.kind !== 'file' || a.text == null) continue
        files.push({ key: `${m.id}:att:${a.id}`, msgId: m.id, index: -1, filename: a.name, lang: cb.langFromFilename(a.name), code: a.text, complete: true, named: true, source: 'upload', createdAt: m.createdAt })
      }
      continue
    }
    for (const t of m.toolCalls ?? []) {
      if ((t.name !== 'write_file' && t.name !== 'lab_write_file') || t.status !== 'done' || typeof t.args.path !== 'string') continue
      files.push({ key: `${m.id}:tool:${t.id}`, msgId: m.id, index: -1, filename: t.args.path, lang: cb.langFromFilename(t.args.path), code: typeof t.args.content === 'string' ? t.args.content : '', complete: true, named: true, source: 'agent', createdAt: m.createdAt })
    }
    cb.extractBlocks(m.content).forEach((b, i) => {
      const code = cb.normCode(b.code)
      if (!code.trim()) return
      const { lang, filename } = cb.parseInfo(b.info)
      if (lang === 'math') return
      const fname = filename ?? cb.fileFromComment(code) ?? cb.fileFromLabel(b.label, lang) ?? cb.fileFromLabel(b.heading, lang)
      const l = lang || (fname ? cb.langFromFilename(fname) : '')
      const EXT = { python: 'py', bash: 'sh', js: 'js', javascript: 'js', txt: 'txt' }
      const name = fname ?? `extrait-${++unnamed}.${EXT[(l || 'txt').toLowerCase()] ?? (l || 'txt').toLowerCase().replace(/[^a-z0-9]/g, '')}`
      files.push({ key: `${m.id}:${i}`, msgId: m.id, index: i, filename: name, lang: l, code, complete: b.complete, named: !!fname, source: 'assistant', createdAt: m.createdAt })
    })
  }
  return files
}
const egal = (a, b) => JSON.stringify(a) === JSON.stringify(b)
const msg = (id, role, content, extra = {}) => ({ id, role, content, createdAt: 1000 + id.length, ...extra })
let conv = [
  msg('u1', 'user', 'Bonjour', { attachments: [{ id: 'f1', kind: 'file', name: 'notes.txt', mime: 'text/plain', size: 5, text: 'hello' }] }),
  msg('a1', 'assistant', 'Voici :\n\n```python\nprint(1)\n```\n\nEt `app.py` :\n\n```python\nimport os\n```\n\n```bash\nls\n```'),
  msg('u2', 'user', 'Encore'),
  msg('a2', 'assistant', 'Fichier :', { toolCalls: [{ id: 't1', name: 'write_file', args: { path: 'src/x.ts', content: 'let x = 1' }, status: 'done' }] }),
  msg('a3', 'assistant', '```js\nconsole.log(2)\n```\n\n$$\nx^2\n$$\n\n```math\ny\n```'),
]
verifier('même résultat que l’ancien calcul', egal(cb.conversationFiles(conv), reference(conv)), JSON.stringify(cb.conversationFiles(conv).map((f) => f.filename)))
verifier('même tableau pour la même liste de messages', cb.conversationFiles(conv) === cb.conversationFiles(conv))
{
  const avant = cb.conversationFiles(conv)
  // Une réponse s'écrit à la fin : nouveaux objets message, les autres inchangés
  let texte = 'Début :\n\n```python\nfini = True\n```\n\nPuis :\n\n```bash\necho en cours'
  conv = [...conv, msg('a4', 'assistant', texte, { streaming: true })]
  const pendant = cb.conversationFiles(conv)
  verifier('réponse en cours : même résultat que l’ancien calcul', egal(pendant, reference(conv)))
  verifier('messages inchangés : mêmes objets', avant.every((f, i) => pendant[i] === f))
  texte += '\necho encore'
  conv = [...conv.slice(0, -1), { ...conv.at(-1), content: texte }]
  const ensuite = cb.conversationFiles(conv)
  const fini = (l) => l.find((f) => f.msgId === 'a4' && f.code === 'fini = True')
  verifier('bloc déjà fini de la réponse qui s’écrit : même objet d’une image à l’autre', fini(pendant) === fini(ensuite) && !!fini(ensuite))
  verifier('bloc en cours : mis à jour', ensuite.at(-1).code === 'echo en cours\necho encore' && !ensuite.at(-1).complete)
  verifier('toujours le même résultat que l’ancien calcul', egal(ensuite, reference(conv)))
  // Un message plus haut change (outil fini) : les noms « extrait-N » suivants restent justes
  conv = conv.map((m) => (m.id === 'a1' ? { ...m, content: m.content + '\n\n```txt\nnouveau\n```' } : m))
  verifier('numérotation des extraits recalculée après un changement plus haut', egal(cb.conversationFiles(conv), reference(conv)), JSON.stringify(cb.conversationFiles(conv).map((f) => f.filename)))
}
{
  // Conversations aléatoires : même résultat que l'ancien calcul
  let graine = 7
  const alea = () => ((graine = (graine * 1103515245 + 12345) % 2147483648) / 2147483648)
  let toutJuste = true
  for (let essai = 0; essai < 60; essai++) {
    const msgs = []
    for (let i = 0; i < 12; i++) {
      const blocs = Array.from({ length: Math.floor(alea() * 4) }, (_, k) => {
        const lang = ['python', 'bash', '', 'js', 'python:mod.py', 'math'][Math.floor(alea() * 6)]
        return `\`\`\`${lang}\nligne ${i}-${k}\n\`\`\``
      })
      msgs.push(msg(`m${essai}-${i}`, i % 2 ? 'assistant' : 'user', `Texte ${i}\n\n${blocs.join('\n\n')}`))
    }
    if (!egal(cb.conversationFiles(msgs), reference(msgs))) toutJuste = false
  }
  verifier('60 conversations aléatoires : même résultat que l’ancien calcul', toutJuste)
}

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
if (echecs.length) process.exit(1)
