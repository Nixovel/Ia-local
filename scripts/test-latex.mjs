// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Formules de maths des réponses (src/lib/latex.ts, src/lib/maths.ts, src/lib/flux.ts) :
 *   1. une soixantaine de formules LaTeX → MathML : réussite, éléments attendus, XML bien formé et sans balise étrangère ;
 *   2. ce qu'il ne connaît pas → échec propre (affiché en code), jamais d'exception ;
 *   3. le repérage des $…$, $$…$$, \(…\), \[…\] dans le Markdown, sans faux positifs sur les prix ;
 *   4. la retouche de la dernière ligne pendant l'écriture en direct (pas de bloc qui change de nature).
 *
 *   node scripts/test-latex.mjs           tous les cas ; code de sortie 1 au moindre écart
 *   node scripts/test-latex.mjs --tout    affiche aussi le MathML de chaque formule réussie
 *
 * Aucun navigateur : on vérifie la structure du MathML produit, pas son dessin.
 */
import './ts-ext.mjs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const { latexVersMathML } = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'latex.ts')).href)
const { convertirMaths, sembleMaths } = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'maths.ts')).href)
const { stabiliserFlux } = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'flux.ts')).href)
const TOUT = process.argv.includes('--tout')

let ok = 0
const echecs = []
const verifier = (nom, cond, detail = '') => {
  if (cond) ok++
  else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? `\n         ${detail}` : ''}`)
  }
}

// --- XML bien formé, et seulement des éléments MathML ---------------------------------------------------------
const BALISES = new Set([
  'math', 'semantics', 'annotation', 'mrow', 'mi', 'mn', 'mo', 'mtext', 'mspace', 'mfrac', 'msqrt', 'mroot', 'msub',
  'msup', 'msubsup', 'munder', 'mover', 'munderover', 'mtable', 'mtr', 'mtd', 'mstyle', 'mphantom', 'mpadded',
])
function bienForme(xml) {
  const pile = []
  const re = /<(\/?)([a-z]+)((?:\s+[a-z-]+="[^"<>]*")*)\s*>|([^<]+)/g
  let fin = 0
  for (const m of xml.matchAll(re)) {
    if (m.index !== fin) return `caractère inattendu à ${fin} : ${xml.slice(fin, fin + 20)}`
    fin = m.index + m[0].length
    if (m[4] !== undefined) {
      if (/&(?!(amp|lt|gt|quot);)/.test(m[4])) return `& non échappé : ${m[4]}`
      if (pile.length === 0) return 'texte hors de <math>'
      continue
    }
    const [, ferme, nom] = m
    if (!BALISES.has(nom)) return `balise inattendue <${nom}>`
    if (ferme) {
      if (pile.pop() !== nom) return `</${nom}> mal placé`
    } else pile.push(nom)
  }
  if (fin !== xml.length) return `fin inattendue : ${xml.slice(fin, fin + 20)}`
  return pile.length ? `balises non fermées : ${pile.join(', ')}` : ''
}

// [formule, fragments attendus dans le MathML, affichage ?]
const FORMULES = [
  // fractions, puissances, indices, racines
  ['\\frac{a}{b}', ['<mfrac><mi>a</mi><mi>b</mi></mfrac>']],
  ['\\frac12', ['<mfrac><mn>1</mn><mn>2</mn></mfrac>']],
  ['\\dfrac{x+1}{x-1}', ['<mstyle displaystyle="true"><mfrac>', '<mo>−</mo>']],
  ['x^2 + y^2 = z^2', ['<msup><mi>x</mi><mn>2</mn></msup>', '<mo>=</mo>']],
  ['a_{n+1} = a_n + r', ['<msub><mi>a</mi><mrow><mi>n</mi><mo>+</mo><mn>1</mn></mrow></msub>']],
  ['x_i^2', ['<msubsup><mi>x</mi><mi>i</mi><mn>2</mn></msubsup>']],
  ['e^{i\\pi} + 1 = 0', ['<msup><mi>e</mi><mrow><mi>i</mi><mi>π</mi></mrow></msup>']],
  ['\\sqrt{2}', ['<msqrt><mn>2</mn></msqrt>']],
  ['\\sqrt[3]{x}', ['<mroot><mi>x</mi><mn>3</mn></mroot>']],
  ['\\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}', ['<mfrac>', '<mo>±</mo>', '<msqrt>']],
  ["f'(x) = 2x", ['<mo lspace="0" rspace="0">′</mo>']],
  ['3{,}14', ['<mn>3,14</mn>']],
  ['10^{-3}', ['<msup><mn>10</mn><mrow><mo>−</mo><mn>3</mn></mrow></msup>']],
  ['{}^{14}C', ['<msup><mrow></mrow><mn>14</mn></msup>']],
  // sommes, produits, intégrales, limites
  ['\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}', ['<munderover><mo movablelimits="true">∑</mo>'], true],
  ['\\prod_{k=1}^{n} k', ['<munderover><mo movablelimits="true">∏</mo>']],
  ['\\int_0^1 x^2 \\, dx', ['<msubsup><mo>∫</mo><mn>0</mn><mn>1</mn></msubsup>', '<mspace width="0.1667em">']],
  ['\\iint_D f \\, dA', ['<msub><mo>∬</mo><mi>D</mi></msub>']],
  ['\\oint_C \\vec{F} \\cdot d\\vec{r}', ['<mo>∮</mo>', '<mover accent="true"><mi>F</mi><mo stretchy="false" mathsize="0.8em">→</mo></mover>']],
  ['\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1', ['<munder><mo movablelimits="true" lspace="0" rspace="0">lim</mo>', '<mo>→</mo>', '<mi>sin</mi><mo rspace="0.1667em">\u2061</mo>']],
  ['\\lim\\limits_{n\\to\\infty} u_n', ['movablelimits="false"', '<mi>∞</mi>']],
  ['\\sum\\nolimits_{k} a_k', ['<msub><mo movablelimits="true">∑</mo><mi>k</mi></msub>']],
  ['\\max_{x \\in [0,1]} f(x)', ['<munder><mo movablelimits="true" lspace="0" rspace="0">max</mo>', '<mo>∈</mo>']],
  // grec, opérateurs, flèches
  ['\\alpha + \\beta = \\Gamma', ['<mi>α</mi>', '<mi>β</mi>', '<mi mathvariant="normal">Γ</mi>']],
  ['\\varepsilon > 0', ['<mi>ε</mi>', '<mo>&gt;</mo>']],
  ['a \\leq b \\neq c \\approx d', ['<mo>≤</mo>', '<mo>≠</mo>', '<mo>≈</mo>']],
  ['A \\Rightarrow B \\iff C', ['<mo>⇒</mo>', '<mo>⟺</mo>']],
  ['x \\mapsto x^2', ['<mo>↦</mo>']],
  ['\\forall \\varepsilon > 0, \\exists \\delta', ['<mo>∀</mo>', '<mo>∃</mo>']],
  ['A \\cup B \\subseteq C', ['<mo>∪</mo>', '<mo>⊆</mo>']],
  ['a \\times b \\cdot c \\div d', ['<mo>×</mo>', '<mo>⋅</mo>', '<mo>÷</mo>']],
  ['\\not= \\quad \\not\\in', ['<mo>≠</mo>', '<mo>∉</mo>', '<mspace width="1em">']],
  ['x \\equiv 1 \\pmod{3}', ['<mo>≡</mo>', '<mo lspace="0" rspace="0.3333em">mod</mo>']],
  ['\\nabla \\cdot \\vec{E} = \\frac{\\rho}{\\varepsilon_0}', ['<mi>∇</mi>', '<msub><mi>ε</mi><mn>0</mn></msub>']],
  ['\\partial_t u = \\Delta u', ['<msub><mi>∂</mi><mi>t</mi></msub>', '<mi mathvariant="normal">Δ</mi>']],
  ['1, 2, \\ldots, n', ['<mo>…</mo>']],
  // matrices, cas, alignements
  ['\\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix}', ['<mo fence="true" form="prefix" stretchy="true" symmetric="true">(</mo><mtable>', '<mtr><mtd', '</mtable><mo fence="true" form="postfix"']],
  ['\\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}', ['>[</mo><mtable>', '>]</mo>']],
  ['\\det \\begin{vmatrix} a & b \\\\ c & d \\end{vmatrix} = ad - bc', ['>|</mo><mtable>']],
  ['\\begin{matrix} x \\\\ y \\end{matrix}', ['<mtable><mtr><mtd']],
  ['|x| = \\begin{cases} x & \\text{si } x \\geq 0 \\\\ -x & \\text{sinon} \\end{cases}', ['>{</mo><mtable>', '<mtext>si\u00a0</mtext>', 'columnalign="left"']],
  ['\\begin{aligned} a &= b + c \\\\ &= d \\end{aligned}', ['columnalign="right"', 'columnalign="left"', '<mstyle displaystyle="true">'], true],
  ['a &= 1 \\\\ b &= 2', ['<mtable>', 'columnalign="right"'], true],
  ['\\begin{array}{lr} 1 & 2 \\end{array}', ['columnalign="left"', 'columnalign="right"']],
  // polices, accents, texte
  ['\\mathbb{R}^n \\to \\mathbb{N}', ['<mi>ℝ</mi>', '<mi>ℕ</mi>']],
  ['\\mathbf{v} = \\mathcal{L}', ['<mi>𝐯</mi>', '<mi>ℒ</mi>']],
  ['\\mathfrak{g} \\quad \\mathbb{1}', ['<mi>𝔤</mi>', '<mn>𝟙</mn>']],
  ['\\mathrm{d}x \\quad \\mathrm{max}', ['<mi mathvariant="normal">d</mi>', '<mi>max</mi>']],
  ['\\boldsymbol{\\alpha}', ['<mi>𝜶</mi>']],
  ['\\hat{x} + \\bar{y} + \\tilde{z} + \\dot{a}', ['<mo stretchy="false">^</mo>', '<mo stretchy="false">¯</mo>', '<mo stretchy="false">~</mo>', '<mo stretchy="false">˙</mo>']],
  ['\\overline{AB} \\perp \\underline{CD}', ['<mover accent="true"><mrow><mi>A</mi><mi>B</mi></mrow><mo stretchy="true">‾</mo></mover>', '<munder accentunder="true">']],
  ['\\vec{u} \\cdot \\vec{v}', ['<mover accent="true"><mi>u</mi><mo stretchy="false" mathsize="0.8em">→</mo></mover>']],
  ['|x| + \\|y\\|', ['<mo stretchy="false" lspace="0" rspace="0">|</mo>', '<mo stretchy="false" lspace="0" rspace="0">‖</mo>']],
  ['\\text{vitesse} = \\frac{d}{t}', ['<mtext>vitesse</mtext>']],
  ['\\text{pour $x > 0$}', ['<mtext>pour\u00a0</mtext>', '<mo>&gt;</mo>']],
  ['\\overbrace{1 + \\cdots + 1}^{n \\text{ fois}}', ['<mover><mover>', '⏞', '<mtext>\u00a0fois</mtext>']],
  ['\\operatorname{Var}(X) = E[X^2]', ['<mi>Var</mi>']],
  // \left \right et tailles
  ['\\left( \\frac{a}{b} \\right)^2', ['<msup><mrow><mo fence="true" form="prefix" stretchy="true" symmetric="true">(</mo><mfrac>']],
  ['\\left\\{ x \\in \\mathbb{R} \\middle| x > 0 \\right\\}', ['>{</mo>', 'form="infix"', '>}</mo>']],
  ['\\left. \\frac{df}{dx} \\right|_{x=0}', ['<msub><mrow><mfrac>', 'form="postfix" stretchy="true" symmetric="true">|</mo></mrow>']],
  ['\\langle u, v \\rangle', ['<mo stretchy="false">⟨</mo>', '<mo stretchy="false">⟩</mo>']],
  ['\\bigl( x \\bigr)', ['minsize="1.2em"']],
  ['\\binom{n}{k} = \\frac{n!}{k!(n-k)!}', ['<mfrac linethickness="0">', '<mo>!</mo>']],
  ['\\color{red}{x} + \\textcolor{blue}{y}', ['mathcolor="red"', 'mathcolor="blue"']],
  ['\\boxed{E = mc^2}', ['style="border:1px solid currentColor']],
  ['x \\xrightarrow{f} y', ['<mover><mo stretchy="true" minsize="1.8em">→</mo>']],
  ['\\sum_{\\substack{i < n \\\\ j < m}} a_{ij}', ['<munder><mo movablelimits="true">∑</mo><mtable>']],
  ['E = mc^2 \\tag{1}', ['<mtext>(1)</mtext>']],
  ['a \\over b', ['<mfrac><mi>a</mi><mi>b</mi></mfrac>']],
]

console.log(`Formules (${FORMULES.length})`)
for (const [tex, attendus, display] of FORMULES) {
  const r = latexVersMathML(tex, { display })
  if (!r.ok) {
    verifier(tex, false, `échec : ${r.erreur}`)
    continue
  }
  const forme = bienForme(r.mathml)
  const manquants = attendus.filter((a) => !r.mathml.includes(a))
  verifier(tex, !forme && !manquants.length, forme || `manque ${manquants.map((x) => JSON.stringify(x)).join(', ')}\n         ${r.mathml}`)
  if (TOUT && !forme && !manquants.length) console.log(`  ok  ${tex}\n      ${r.mathml}`)
}

console.log('Affichage, échappement, robustesse')
{
  const r = latexVersMathML('x', { display: true })
  verifier('display="block" en affichage', r.ok && r.mathml.includes('display="block"'))
  const a = latexVersMathML('x^2 < y')
  verifier('annotation TeX conservée et échappée', a.ok && a.mathml.includes('<annotation encoding="application/x-tex">x^2 &lt; y</annotation>'))
  const x = latexVersMathML('\\text{<script>alert(1)</script> & "co"}')
  verifier('texte échappé (pas de balise injectée)', x.ok && !x.mathml.includes('<script') && x.mathml.includes('&lt;script&gt;') && !bienForme(x.mathml))
  const c = latexVersMathML('\\color{red" onclick="x}{a}')
  verifier('couleur douteuse refusée', !c.ok)
  const prof = latexVersMathML('{'.repeat(500) + 'x' + '}'.repeat(500))
  verifier('imbrication extrême refusée sans planter', !prof.ok)
  const long = latexVersMathML('x+'.repeat(4000))
  verifier('formule démesurée refusée', !long.ok)
}

console.log('Inconnu → échec propre (affiché en code)')
for (const tex of ['\\foo{x}', '\\begin{tikzpicture} \\end{tikzpicture}', '\\ce{H2O}', '\\right)', '\\end{pmatrix}', '\\left\\foo x \\right)', '\\begin{pmatrix} a \\end{bmatrix}']) {
  let r
  try {
    r = latexVersMathML(tex)
  } catch (e) {
    r = { ok: true, mathml: `EXCEPTION ${e}` }
  }
  verifier(`échec propre : ${tex}`, !r.ok && typeof r.erreur === 'string' && r.erreur.length > 0)
}

console.log('Formules incomplètes (écriture en direct)')
for (const [tex, attendu] of [
  ['\\frac{a}{', '<mfrac><mi>a</mi><mrow></mrow></mfrac>'],
  ['\\sum_{i=1}^{n', '<munderover>'],
  ['\\begin{pmatrix} 1 & 2 \\\\ 3', '<mtable>'],
  ['x + \\fra', '<mo>+</mo>'],
  ['\\left( x + y', '>(</mo>'],
  ['\\sqrt{x^2 + \\alph', '<msqrt>'],
  ['a^', '<mi>a</mi>'],
  ['\\begin{align', '<mrow></mrow>'],
]) {
  const r = latexVersMathML(tex, { display: true, partiel: true })
  verifier(`partiel : ${tex}`, r.ok && r.mathml.includes(attendu) && !bienForme(r.mathml), r.ok ? r.mathml : r.erreur)
}

console.log('Repérage dans le Markdown')
const M = '\uE000'
const B = '\uE001'
const CAS = [
  // [markdown, attendu après conversion]
  ['Soit $x^2$ un carré.', `Soit \`${M}x^2\` un carré.`],
  ['Le prix est de 5 $ HT.', null],
  ['Il coûte $5 et le stylo $10.', null],
  ['Entre 5$ et 10$.', null],
  ['De $20-$30 environ.', null],
  ['Variables $HOME et $PATH.', null],
  ['Chemin $HOME/$USER', null],
  ['Le total : 1 200 $ (taxes comprises).', null],
  ['Prix : $ 5', null],
  ['Échappé : \\$x\\$', null],
  ['La variable $n$ et $f(x)$.', `La variable \`${M}n\` et \`${M}f(x)\`.`],
  ['Pour $\\alpha \\in \\mathbb{R}$, on a…', `Pour \`${M}\\alpha \\in \\mathbb{R}\`, on a…`],
  ['Formule \\(a+b\\) en ligne', `Formule \`${M}a+b\` en ligne`],
  ['Au milieu : $$E=mc^2$$ voilà', `Au milieu : \`${B}E=mc^2\` voilà`],
  ['Code `$x$` intact', null],
  ['```bash\necho $HOME $x$\n```', null],
  ['$$\n\\int_0^1 f\n$$', '```math\n\\int_0^1 f\n```'],
  ['$$E = mc^2$$', '```math\nE = mc^2\n```'],
  ['$$x^2$$.', '```math\nx^2.\n```'],
  ['\\[\na^2+b^2\n\\]', '```math\na^2+b^2\n```'],
  ['\\begin{align}\na &= b\n\\end{align}', '```math\n\\begin{align}\na &= b\n\\end{align}\n```'],
  ['- $$x$$', '- ```math\n  x\n  ```'],
  ['> $$y$$', '> ```math\n> y\n> ```'],
  ['| a | $|x|$ |', `| a | \`${M}\\|x\\|\` |`],
  ['$$ jamais fermé', null],
]
for (const [md, attendu] of CAS) {
  const r = convertirMaths(md, false)
  const voulu = attendu ?? md
  verifier(`maths : ${JSON.stringify(md)}`, r === voulu, `obtenu ${JSON.stringify(r)}\n         voulu  ${JSON.stringify(voulu)}`)
}
verifier('sembleMaths(« x »)', sembleMaths('x'))
verifier('sembleMaths(« 10 et 20 ») = non', !sembleMaths('10 et 20'))
verifier('sembleMaths(« HOME/ ») = non', !sembleMaths('HOME/'))

console.log('Formules pendant l’écriture en direct')
for (const [md, attendu] of [
  ['Soit $\\frac{a}{b', 'Soit '],
  ['Le prix $5', 'Le prix $5'],
  ['Calcul : \\(x^', 'Calcul : '],
  ['Inconnue : $\\', 'Inconnue : '],
  ['Juste un $', 'Juste un '],
  ['Prix : 5 $ HT', 'Prix : 5 $ HT'],
  ['$$\n\\sum_{i=1}', '```math partiel\n\\sum_{i=1}\n```'],
  ['Texte\n$$\\int', 'Texte\n```math partiel\n\\int\n```'],
]) {
  const r = convertirMaths(md, true)
  verifier(`direct : ${JSON.stringify(md)}`, r === attendu, `obtenu ${JSON.stringify(r)}`)
}

console.log('Dernière ligne pendant l’écriture')
for (const [md, attendu] of [
  ['Voici la liste :\n-', 'Voici la liste :'],
  ['Voici la liste :\n- ', 'Voici la liste :'],
  ['Voici la liste :\n- un', 'Voici la liste :\n- un'],
  ['Titre\n##', 'Titre'],
  ['Code :\n```pyth', 'Code :'],
  ['Code :\n```python\nprint(1)\n``', 'Code :\n```python\nprint(1)'],
  ['Un **mot impor', 'Un **mot impor**'],
  ['Un **', 'Un'],
  ['Un **mot** et *', 'Un **mot** et'],
  ['Lancez `npm i', 'Lancez `npm i`'],
  ['| A | B |', ''],
  ['Avant\n| A | B |\n', 'Avant'],
  ['| A | B |\n|---|--', ''],
  ['| A | B |\n|---|---|', '| A | B |\n|---|---|'],
  ['| A | B |\n|---|---|\n| 1 | 2', '| A | B |\n|---|---|\n| 1 | 2'],
  ['Fin normale.', 'Fin normale.'],
]) {
  const r = stabiliserFlux(md)
  verifier(`flux : ${JSON.stringify(md)}`, r === attendu, `obtenu ${JSON.stringify(r)}`)
}

// Rapidité : tout tourne à chaque image pendant l'écriture
const t0 = performance.now()
let n = 0
for (let k = 0; k < 30; k++)
  for (const [tex, , display] of FORMULES) {
    latexVersMathML(tex, { display })
    n++
  }
const us = ((performance.now() - t0) * 1000) / n
verifier(`conversion rapide (${us.toFixed(0)} µs par formule)`, us < 1500)
const long = ('Texte avec $x^2$ et 5 $ puis **gras** et `code`.\n').repeat(400)
const t1 = performance.now()
for (let k = 0; k < 20; k++) stabiliserFlux(convertirMaths(long, true))
const ms = (performance.now() - t1) / 20
verifier(`repérage rapide sur 400 lignes (${ms.toFixed(2)} ms)`, ms < 15)
console.log(`  ${us.toFixed(0)} µs par formule, ${ms.toFixed(2)} ms pour 400 lignes`)

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
process.exit(echecs.length ? 1 : 0)
