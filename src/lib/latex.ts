// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Convertisseur LaTeX → MathML natif, sans dépendance (Chrome, Safari et Firefox affichent le MathML eux-mêmes).
 *
 * Couvre l'essentiel des formules qu'écrivent les modèles : fractions, puissances et indices, racines, sommes,
 * produits, intégrales et limites avec leurs bornes, lettres grecques, opérateurs et flèches, matrices
 * (pmatrix, bmatrix…), cas, alignements, \text, \mathbb et autres polices, accents (\vec, \hat, \overline…),
 * parenthèses extensibles \left … \right, \big…, espaces, couleurs simples.
 *
 * Ce qu'il ne connaît pas (commande ou environnement inconnus) n'est PAS deviné : le résultat est un échec, et
 * l'interface affiche alors la formule telle quelle, en code. Tout le texte sort échappé : la chaîne produite peut
 * être insérée telle quelle dans la page.
 *
 * `partiel` : formule en cours d'écriture (réponse en direct). Une commande coupée à la fin est ignorée, et les
 * accolades, \left et \begin encore ouverts sont refermés, pour que la formule se construise sans clignoter.
 */

export type ResultatMath = { ok: true; mathml: string } | { ok: false; erreur: string }
export type OptionsMath = { display?: boolean; partiel?: boolean }

class ErreurMath extends Error {}

const LONGUEUR_MAX = 6000
const PROFONDEUR_MAX = 60

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
const VIDE = '<mrow></mrow>'
/** Plusieurs éléments → un seul (mfrac, msub… attendent un enfant par argument). */
const ligne = (items: string[]) => (items.length === 1 ? items[0] : `<mrow>${items.join('')}</mrow>`)

// ---------------------------------------------------------------------------------------------------------------
// Tables de symboles
// ---------------------------------------------------------------------------------------------------------------

const GREC: Record<string, string> = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ϵ', varepsilon: 'ε', zeta: 'ζ', eta: 'η', theta: 'θ',
  vartheta: 'ϑ', iota: 'ι', kappa: 'κ', varkappa: 'ϰ', lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ', omicron: 'ο', pi: 'π',
  varpi: 'ϖ', rho: 'ρ', varrho: 'ϱ', sigma: 'σ', varsigma: 'ς', tau: 'τ', upsilon: 'υ', phi: 'ϕ', varphi: 'φ',
  chi: 'χ', psi: 'ψ', omega: 'ω', digamma: 'ϝ',
}
const GREC_MAJ: Record<string, string> = {
  Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π', Sigma: 'Σ', Upsilon: 'Υ', Phi: 'Φ', Psi: 'Ψ',
  Omega: 'Ω', varGamma: 'Γ', varDelta: 'Δ', varTheta: 'Θ', varLambda: 'Λ', varPi: 'Π', varSigma: 'Σ', varPhi: 'Φ',
  varPsi: 'Ψ', varOmega: 'Ω',
}

/** Symboles « ordinaires » (identifiants) : ∞, ∂, ℏ… */
const ORD: Record<string, string> = {
  infty: '∞', partial: '∂', nabla: '∇', hbar: 'ℏ', hslash: 'ℏ', ell: 'ℓ', Re: 'ℜ', Im: 'ℑ', aleph: 'ℵ', beth: 'ℶ',
  gimel: 'ℷ', wp: '℘', emptyset: '∅', varnothing: '∅', top: '⊤', bot: '⊥', angle: '∠', measuredangle: '∡',
  triangle: '△', square: '□', Box: '□', blacksquare: '■', Diamond: '◊', lozenge: '◊', clubsuit: '♣',
  diamondsuit: '♢', heartsuit: '♡', spadesuit: '♠', flat: '♭', natural: '♮', sharp: '♯', prime: '′', imath: 'ı',
  jmath: 'ȷ', complement: '∁', degree: '°', checkmark: '✓', dagger: '†', ddagger: '‡', S: '§', P: '¶',
  copyright: '©', pounds: '£', euro: '€', mho: '℧', eth: 'ð', backprime: '‵', bigstar: '★', infin: '∞',
}

/** Opérateurs, relations, flèches, ponctuation et délimiteurs utilisés hors de \left … \right. */
const OP: Record<string, string> = {
  times: '×', cdot: '⋅', cdotp: '⋅', centerdot: '⋅', div: '÷', pm: '±', mp: '∓', ast: '∗', star: '⋆', circ: '∘',
  bullet: '∙', oplus: '⊕', ominus: '⊖', otimes: '⊗', oslash: '⊘', odot: '⊙', wedge: '∧', land: '∧', vee: '∨',
  lor: '∨', cap: '∩', cup: '∪', sqcap: '⊓', sqcup: '⊔', uplus: '⊎', setminus: '∖', smallsetminus: '∖', wr: '≀',
  amalg: '⨿', diamond: '⋄', bigtriangleup: '△', bigtriangledown: '▽', triangleleft: '◃', triangleright: '▹',
  ltimes: '⋉', rtimes: '⋊', boxplus: '⊞', boxtimes: '⊠', dotplus: '∔',
  leq: '≤', le: '≤', geq: '≥', ge: '≥', leqslant: '⩽', geqslant: '⩾', neq: '≠', ne: '≠', approx: '≈',
  approxeq: '≊', equiv: '≡', sim: '∼', simeq: '≃', cong: '≅', propto: '∝', ll: '≪', gg: '≫', lll: '⋘', ggg: '⋙',
  prec: '≺', succ: '≻', preceq: '⪯', succeq: '⪰', subset: '⊂', supset: '⊃', subseteq: '⊆', supseteq: '⊇',
  subsetneq: '⊊', supsetneq: '⊋', sqsubset: '⊏', sqsupset: '⊐', sqsubseteq: '⊑', sqsupseteq: '⊒', in: '∈',
  notin: '∉', ni: '∋', owns: '∋', perp: '⊥', parallel: '∥', nparallel: '∦', mid: '∣', nmid: '∤', vdash: '⊢',
  dashv: '⊣', models: '⊨', vDash: '⊨', asymp: '≍', doteq: '≐', bowtie: '⋈', triangleq: '≜', coloneqq: '≔',
  coloneq: '≔', eqqcolon: '≕', lessgtr: '≶', gtrless: '≷', lesssim: '≲', gtrsim: '≳', nless: '≮', ngtr: '≯',
  nleq: '≰', ngeq: '≱', nsubseteq: '⊈', nsupseteq: '⊉', ncong: '≇', nsim: '≁', nequiv: '≢', colon: ':',
  to: '→', rightarrow: '→', leftarrow: '←', gets: '←', leftrightarrow: '↔', Rightarrow: '⇒', Leftarrow: '⇐',
  Leftrightarrow: '⇔', implies: '⟹', impliedby: '⟸', iff: '⟺', longrightarrow: '⟶', longleftarrow: '⟵',
  longleftrightarrow: '⟷', Longrightarrow: '⟹', Longleftarrow: '⟸', Longleftrightarrow: '⟺', mapsto: '↦',
  longmapsto: '⟼', hookrightarrow: '↪', hookleftarrow: '↩', uparrow: '↑', downarrow: '↓', updownarrow: '↕',
  Uparrow: '⇑', Downarrow: '⇓', Updownarrow: '⇕', nearrow: '↗', searrow: '↘', swarrow: '↙', nwarrow: '↖',
  rightharpoonup: '⇀', rightharpoondown: '⇁', leftharpoonup: '↼', leftharpoondown: '↽', rightleftharpoons: '⇌',
  leftrightharpoons: '⇋', rightrightarrows: '⇉', leftleftarrows: '⇇', twoheadrightarrow: '↠',
  rightsquigarrow: '⇝', leadsto: '⇝', nrightarrow: '↛', nleftarrow: '↚', nRightarrow: '⇏', nLeftarrow: '⇍',
  nLeftrightarrow: '⇎', circlearrowleft: '↺', circlearrowright: '↻', curvearrowleft: '↶', curvearrowright: '↷',
  therefore: '∴', because: '∵', forall: '∀', exists: '∃', nexists: '∄', neg: '¬', lnot: '¬',
  ldots: '…', dots: '…', dotsc: '…', dotso: '…', cdots: '⋯', dotsb: '⋯', dotsm: '⋯', dotsi: '⋯', vdots: '⋮',
  ddots: '⋱', iddots: '⋰', langle: '⟨', rangle: '⟩', lceil: '⌈', rceil: '⌉', lfloor: '⌊', rfloor: '⌋',
  lbrace: '{', rbrace: '}', lbrack: '[', rbrack: ']', lvert: '|', rvert: '|', lVert: '‖', rVert: '‖', vert: '|',
  Vert: '‖', backslash: '∖', ulcorner: '⌜', urcorner: '⌝', llcorner: '⌞', lrcorner: '⌟', lgroup: '⟮', rgroup: '⟯',
}
// Des espaces particuliers pour certains opérateurs (TeX : « : » de \colon serré à gauche)
const OP_ATTRS: Record<string, string> = { colon: ' lspace="0" rspace="0.1667em"' }

const FENCES = new Set(['(', ')', '[', ']', '{', '}', '|', '‖', '⟨', '⟩', '⌈', '⌉', '⌊', '⌋', '⟮', '⟯', '/', '∖'])

/** Grands opérateurs : [symbole, bornes dessous/dessus en affichage] (les intégrales gardent leurs bornes à côté). */
const GRANDS: Record<string, [string, boolean]> = {
  sum: ['∑', true], prod: ['∏', true], coprod: ['∐', true], bigcup: ['⋃', true], bigcap: ['⋂', true],
  bigvee: ['⋁', true], bigwedge: ['⋀', true], bigoplus: ['⨁', true], bigotimes: ['⨂', true], bigodot: ['⨀', true],
  biguplus: ['⨄', true], bigsqcup: ['⨆', true], int: ['∫', false], iint: ['∬', false], iiint: ['∭', false],
  iiiint: ['⨌', false], oint: ['∮', false], oiint: ['∯', false], oiiint: ['∰', false], intop: ['∫', true],
  smallint: ['∫', false],
}

const FONCTIONS = new Set([
  'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'arcsin', 'arccos', 'arctan', 'arccot', 'sinh', 'cosh', 'tanh', 'coth',
  'sech', 'csch', 'log', 'ln', 'lg', 'exp', 'ker', 'dim', 'deg', 'hom', 'arg', 'sgn', 'tr', 'Tr', 'rank', 'diag',
  'erf', 'Var', 'Cov', 'cotan', 'arcosh', 'arsinh', 'artanh',
])
/** Fonctions dont l'indice passe dessous en affichage (\lim_{x \to 0}). */
const FONCTIONS_LIMITES: Record<string, string> = {
  lim: 'lim', liminf: 'lim inf', limsup: 'lim sup', max: 'max', min: 'min', sup: 'sup', inf: 'inf',
  det: 'det', gcd: 'gcd', lcm: 'lcm', Pr: 'Pr', argmax: 'arg max', argmin: 'arg min', injlim: 'inj lim',
  projlim: 'proj lim', plim: 'plim',
}

/** Accents : [caractère, étirable, dessous]. */
const ACCENTS: Record<string, [string, boolean, boolean?]> = {
  hat: ['^', false], widehat: ['^', true], check: ['ˇ', false], widecheck: ['ˇ', true], tilde: ['~', false],
  widetilde: ['~', true], bar: ['¯', false], overline: ['‾', true], vec: ['→', false], overrightarrow: ['→', true],
  overleftarrow: ['←', true], overleftrightarrow: ['↔', true], dot: ['˙', false], ddot: ['¨', false],
  dddot: ['⃛', false], acute: ['´', false], grave: ['`', false], breve: ['˘', false], mathring: ['˚', false],
  underline: ['_', true, true], underrightarrow: ['→', true, true], underleftarrow: ['←', true, true],
  utilde: ['~', true, true],
}

const VARIANTES: Record<string, string> = {
  mathbb: 'double-struck', Bbb: 'double-struck', mathbf: 'bold', mathcal: 'script', mathscr: 'script',
  mathfrak: 'fraktur', mathsf: 'sans-serif', mathtt: 'monospace', mathit: 'italic', mathrm: 'normal',
  mathup: 'normal', mathbfit: 'bold-italic', boldsymbol: 'bold-italic', bm: 'bold-italic', mathnormal: '',
  pmb: 'bold-italic',
}
/** Anciennes commandes de police, valables jusqu'à la fin du groupe : {\bf x}. */
const VARIANTES_GROUPE: Record<string, string> = {
  rm: 'normal', bf: 'bold', it: 'italic', cal: 'script', sf: 'sans-serif', tt: 'monospace', mit: '',
}

// Lettres mathématiques Unicode (plan 1) : le style tient dans le caractère, ce que tous les navigateurs affichent.
const DEBUTS: Record<string, [number, number, number | null]> = {
  bold: [0x1d400, 0x1d41a, 0x1d7ce],
  italic: [0x1d434, 0x1d44e, null],
  'bold-italic': [0x1d468, 0x1d482, 0x1d7ce],
  script: [0x1d49c, 0x1d4b6, null],
  fraktur: [0x1d504, 0x1d51e, null],
  'double-struck': [0x1d538, 0x1d552, 0x1d7d8],
  'sans-serif': [0x1d5a0, 0x1d5ba, 0x1d7e2],
  monospace: [0x1d670, 0x1d68a, 0x1d7f6],
}
const TROUS: Record<string, Record<string, string>> = {
  italic: { h: 'ℎ' },
  script: { B: 'ℬ', E: 'ℰ', F: 'ℱ', H: 'ℋ', I: 'ℐ', L: 'ℒ', M: 'ℳ', R: 'ℛ', e: 'ℯ', g: 'ℊ', o: 'ℴ' },
  fraktur: { C: 'ℭ', H: 'ℌ', I: 'ℑ', R: 'ℜ', Z: 'ℨ' },
  'double-struck': { C: 'ℂ', H: 'ℍ', N: 'ℕ', P: 'ℙ', Q: 'ℚ', R: 'ℝ', Z: 'ℤ' },
}
const GREC_STYLE: Record<string, [number, number]> = { bold: [0x1d6a8, 0x1d6c2], italic: [0x1d6e2, 0x1d6fc], 'bold-italic': [0x1d71c, 0x1d736] }

function styliser(ch: string, variante: string): string {
  const trou = TROUS[variante]?.[ch]
  if (trou) return trou
  const d = DEBUTS[variante]
  const c = ch.codePointAt(0)!
  if (d) {
    if (c >= 65 && c <= 90) return String.fromCodePoint(d[0] + c - 65)
    if (c >= 97 && c <= 122) return String.fromCodePoint(d[1] + c - 97)
    if (c >= 48 && c <= 57 && d[2] !== null) return String.fromCodePoint(d[2] + c - 48)
  }
  const g = GREC_STYLE[variante]
  if (g) {
    if (c >= 0x391 && c <= 0x3a9) return String.fromCodePoint(g[0] + c - 0x391)
    if (c >= 0x3b1 && c <= 0x3c9) return String.fromCodePoint(g[1] + c - 0x3b1)
  }
  return ch
}

const DELIMS: Record<string, string> = {
  '(': '(', ')': ')', '[': '[', ']': ']', '|': '|', '/': '/', '<': '⟨', '>': '⟩', '\\{': '{', '\\}': '}',
  '\\|': '‖', '\\langle': '⟨', '\\rangle': '⟩', '\\lbrace': '{', '\\rbrace': '}', '\\lbrack': '[', '\\rbrack': ']',
  '\\vert': '|', '\\Vert': '‖', '\\lvert': '|', '\\rvert': '|', '\\lVert': '‖', '\\rVert': '‖', '\\lceil': '⌈',
  '\\rceil': '⌉', '\\lfloor': '⌊', '\\rfloor': '⌋', '\\backslash': '∖', '\\uparrow': '↑', '\\downarrow': '↓',
  '\\updownarrow': '↕', '\\Uparrow': '⇑', '\\Downarrow': '⇓', '\\Updownarrow': '⇕', '\\ulcorner': '⌜',
  '\\urcorner': '⌝', '\\llcorner': '⌞', '\\lrcorner': '⌟', '\\lgroup': '⟮', '\\rgroup': '⟯', '\\lmoustache': '⎰',
  '\\rmoustache': '⎱',
}
const TAILLES: Record<string, string> = { big: '1.2em', Big: '1.623em', bigg: '2.047em', Bigg: '2.470em' }

const ESPACES: Record<string, string> = {
  ',': '0.1667em', ':': '0.2222em', '>': '0.2222em', ';': '0.2778em', '!': '-0.1667em', quad: '1em', qquad: '2em',
  enspace: '0.5em', thinspace: '0.1667em', medspace: '0.2222em', thickspace: '0.2778em', negthinspace: '-0.1667em',
  negmedspace: '-0.2222em', negthickspace: '-0.2778em', enskip: '0.5em',
}

/** Négations précomposées : \not= → ≠ … */
const NEGATIONS: Record<string, string> = {
  '=': '≠', '<': '≮', '>': '≯', '≤': '≰', '≥': '≱', '∈': '∉', '∋': '∌', '⊂': '⊄', '⊃': '⊅', '⊆': '⊈', '⊇': '⊉',
  '≡': '≢', '∼': '≁', '≅': '≇', '≈': '≉', '∣': '∤', '∥': '∦', '≃': '≄', '→': '↛', '←': '↚', '↔': '↮', '⇒': '⇏',
  '⇐': '⇍', '⇔': '⇎', '∃': '∄', '≺': '⊀', '≻': '⊁',
}

/** Environnements matriciels : délimiteurs gauche et droit. */
const MATRICES: Record<string, [string, string]> = {
  matrix: ['', ''], pmatrix: ['(', ')'], bmatrix: ['[', ']'], Bmatrix: ['{', '}'], vmatrix: ['|', '|'],
  Vmatrix: ['‖', '‖'], smallmatrix: ['', ''], 'matrix*': ['', ''], 'pmatrix*': ['(', ')'], 'bmatrix*': ['[', ']'],
}
const ALIGNEMENTS = new Set(['aligned', 'align', 'align*', 'split', 'alignat', 'alignat*', 'alignedat', 'flalign', 'flalign*', 'eqnarray', 'eqnarray*'])
const CENTRES = new Set(['gather', 'gather*', 'gathered', 'equation', 'equation*', 'multline', 'multline*', 'displaymath', 'math'])

const COULEUR = /^(#[0-9a-fA-F]{3,8}|[a-zA-Z]{1,24})$/
const LONGUEUR = /^\s*(-?\d*\.?\d+)\s*(em|ex|pt|px|mu|cm|mm|in|pc)\s*$/

function longueurEnEm(v: string): string | null {
  const m = v.match(LONGUEUR)
  if (!m) return null
  const n = parseFloat(m[1])
  const facteur: Record<string, number> = { em: 1, ex: 0.43, pt: 0.1, px: 0.0625, mu: 1 / 18, cm: 2.85, mm: 0.285, in: 7.23, pc: 1.2 }
  return `${Math.round(n * facteur[m[2]] * 1000) / 1000}em`
}

const mspace = (l: string) => `<mspace width="${l}"></mspace>`
/** Délimiteur employé comme simple symbole (TeX : « ordinaire ») : pas étirable, et | ‖ / sans espaces autour. */
const delimSimple = (sym: string) => `<mo stretchy="false"${sym === '|' || sym === '‖' || sym === '/' ? ' lspace="0" rspace="0"' : ''}>${esc(sym)}</mo>`
const fence = (ch: string, form: string, taille?: string) =>
  `<mo fence="true" form="${form}" stretchy="true" symmetric="true"${taille ? ` minsize="${taille}" maxsize="${taille}"` : ''}>${esc(ch)}</mo>`

// ---------------------------------------------------------------------------------------------------------------
// Analyseur
// ---------------------------------------------------------------------------------------------------------------

type Noeud = {
  m: string
  /** Opérateur à bornes dessous/dessus : « mobiles » (seulement en affichage, comme \sum) ou « fixes » (\limits, \overbrace). */
  limites?: 'mobiles' | 'fixes'
  /** \sin, \lim… : suivies d'une application de fonction (espacement de TeX). */
  fonction?: boolean
}

type Arret = 'fin' | '}' | ']' | '&' | '\\\\' | 'end' | 'right'
type Liste = { items: string[]; arret: Arret }

class Parseur {
  i = 0
  profondeur = 0
  variante = ''
  etiquette = ''

  private s: string
  private partiel: boolean

  constructor(s: string, partiel: boolean) {
    this.s = s
    this.partiel = partiel
  }

  private espaces() {
    while (this.i < this.s.length && /\s/.test(this.s[this.i])) this.i++
  }

  /** Nom de la commande qui commence en i (sans la consommer), « \\ » compris. */
  private nomEn(i: number): string {
    if (this.s[i] !== '\\') return ''
    const m = this.s.slice(i + 1, i + 40).match(/^[a-zA-Z]+/)
    return m ? m[0] : (this.s[i + 1] ?? '')
  }

  private descendre() {
    if (++this.profondeur > PROFONDEUR_MAX) throw new ErreurMath('Formule trop imbriquée')
  }

  // ----- listes d'atomes -----------------------------------------------------------------------------------------

  /** Lit des atomes jusqu'à une fin de groupe, de cellule, de ligne, \end, \right ou la fin du texte. */
  liste(crochet = false, haut = false): Liste {
    this.descendre()
    const items: string[] = []
    let numerateur: string[] | null = null
    let fraction = ''
    const fin = (arret: Arret): Liste => {
      this.profondeur--
      if (numerateur) {
        const frac = fraction === 'choose' ? `<mrow><mo>(</mo><mfrac linethickness="0">${ligne(numerateur)}${ligne(items)}</mfrac><mo>)</mo></mrow>` : `<mfrac${fraction === 'atop' ? ' linethickness="0"' : ''}>${ligne(numerateur)}${ligne(items)}</mfrac>`
        return { items: [frac], arret }
      }
      return { items, arret }
    }
    for (;;) {
      this.espaces()
      if (this.i >= this.s.length) return fin('fin')
      const c = this.s[this.i]
      if (c === '}') {
        if (!haut) return fin('}')
        this.i++ // accolade orpheline dans une cellule : ignorée
        continue
      }
      if (c === ']' && crochet) return fin(']')
      if (c === '&') return fin('&')
      if (c === '\\') {
        const nom = this.nomEn(this.i)
        if (nom === '\\') return fin('\\\\')
        if (nom === 'end') return fin('end')
        if (nom === 'right') return fin('right')
        if (nom === 'cr') {
          this.i += 3
          continue
        }
        if (nom === 'over' || nom === 'choose' || nom === 'atop') {
          this.i += nom.length + 1
          numerateur = items.splice(0)
          fraction = nom
          continue
        }
        // Commandes qui agissent jusqu'à la fin du groupe : couleur, style, ancienne police
        if (nom === 'color') {
          this.i += 6
          const couleur = this.lireBrut().trim()
          const reste = this.liste(crochet)
          if (!COULEUR.test(couleur)) throw new ErreurMath(`Couleur inconnue : ${couleur}`)
          items.push(`<mstyle mathcolor="${esc(couleur)}">${reste.items.join('')}</mstyle>`)
          return fin(reste.arret)
        }
        const styles: Record<string, string> = {
          displaystyle: ' displaystyle="true"',
          textstyle: ' displaystyle="false" scriptlevel="0"',
          scriptstyle: ' displaystyle="false" scriptlevel="1"',
          scriptscriptstyle: ' displaystyle="false" scriptlevel="2"',
        }
        if (nom in styles) {
          this.i += nom.length + 1
          const reste = this.liste(crochet)
          items.push(`<mstyle${styles[nom]}>${reste.items.join('')}</mstyle>`)
          return fin(reste.arret)
        }
        if (nom in VARIANTES_GROUPE) {
          this.i += nom.length + 1
          const avant = this.variante
          this.variante = VARIANTES_GROUPE[nom]
          const reste = this.liste(crochet)
          this.variante = avant
          items.push(...reste.items)
          return fin(reste.arret)
        }
      }
      const n = this.atomeAvecScripts()
      if (!n) continue
      items.push(n.m)
      if (n.fonction) {
        // TeX : petite espace entre « sin » et son argument, sauf devant une parenthèse
        this.espaces()
        const suivant = this.s[this.i] ?? ''
        const colle = suivant === '' || '([{|^_)]},;.'.includes(suivant) || this.s.startsWith('\\left', this.i) || this.s.startsWith('\\big', this.i) || this.s.startsWith('\\Big', this.i)
        items.push(colle ? '<mo>⁡</mo>' : '<mo rspace="0.1667em">⁡</mo>')
      }
    }
  }

  /** Après « { » : le contenu du groupe, accolade fermante consommée (ou refermée d'office en fin de texte). */
  private groupe(): string[] {
    const l = this.liste()
    if (l.arret === '}') this.i++
    return l.items
  }

  // ----- atomes ----------------------------------------------------------------------------------------------------

  private atomeAvecScripts(): Noeud | null {
    let base = this.atome()
    if (!base) return null
    let sous: string | null = null
    let sur: string | null = null
    let primes = 0
    let limites = base.limites
    for (;;) {
      this.espaces()
      const c = this.s[this.i]
      if (c === '\\') {
        const nom = this.nomEn(this.i)
        if (nom === 'limits' || nom === 'nolimits' || nom === 'displaylimits') {
          this.i += nom.length + 1
          limites = nom === 'nolimits' ? undefined : 'fixes'
          continue
        }
        break
      }
      if (c === "'") {
        this.i++
        primes++
        continue
      }
      if (c === '^' || c === '_') {
        this.i++
        const arg = this.argument()
        if (c === '^') {
          if (sur !== null) {
            // x^a^b : TeX refuse ; ici, b porte sur x^a
            base = { m: this.scripts(base.m, sous, sur, limites), fonction: base.fonction }
            sous = null
            limites = undefined
          }
          sur = arg
        } else {
          if (sous !== null) {
            base = { m: this.scripts(base.m, sous, sur, limites), fonction: base.fonction }
            sur = null
            limites = undefined
          }
          sous = arg
        }
        continue
      }
      break
    }
    const prime = primes ? `<mo lspace="0" rspace="0">${['′', '″', '‴', '⁗'][Math.min(primes, 4) - 1]}</mo>` : ''
    if (prime && sur !== null) sur = `<mrow>${prime}${sur}</mrow>`
    if (sous === null && sur === null) return prime ? { m: `<mrow>${base.m}${prime}</mrow>`, fonction: base.fonction } : base
    const m = this.scripts(base.m, sous, sur, limites)
    return { m: prime && sur === null ? `<mrow>${m}${prime}</mrow>` : m, fonction: base.fonction }
  }

  private scripts(base: string, sous: string | null, sur: string | null, limites: Noeud['limites']): string {
    if (sous === null && sur === null) return base
    if (limites) {
      const b = limites === 'fixes' ? base.replace(' movablelimits="true"', ' movablelimits="false"') : base
      if (sous !== null && sur !== null) return `<munderover>${b}${sous}${sur}</munderover>`
      return sous !== null ? `<munder>${b}${sous}</munder>` : `<mover>${b}${sur}</mover>`
    }
    if (sous !== null && sur !== null) return `<msubsup>${base}${sous}${sur}</msubsup>`
    return sous !== null ? `<msub>${base}${sous}</msub>` : `<msup>${base}${sur}</msup>`
  }

  /** Argument d'une commande : {groupe}, une commande, ou un seul caractère (\frac12 = 1 sur 2). */
  argument(): string {
    this.espaces()
    if (this.i >= this.s.length) return VIDE
    const c = this.s[this.i]
    if (c === '{') {
      this.i++
      return ligne(this.groupe())
    }
    if (c === '}' || c === '&' || c === ']') return VIDE
    if (c === '\\') {
      const nom = this.nomEn(this.i)
      if (nom === '\\' || nom === 'end' || nom === 'right') return VIDE
      const n = this.atome()
      return n ? n.m : VIDE
    }
    if (/[0-9]/.test(c)) {
      this.i++
      return `<mn>${this.variante && DEBUTS[this.variante] ? styliser(c, this.variante) : c}</mn>`
    }
    const n = this.atome()
    return n ? n.m : VIDE
  }

  /** Contenu brut entre accolades (ou un seul caractère), accolades imbriquées comprises. */
  lireBrut(): string {
    this.espaces()
    if (this.s[this.i] !== '{') {
      const c = this.s[this.i] ?? ''
      this.i += c.length
      return c
    }
    let prof = 0
    const debut = this.i + 1
    for (let j = this.i; j < this.s.length; j++) {
      const c = this.s[j]
      if (c === '\\') {
        j++
        continue
      }
      if (c === '{') prof++
      else if (c === '}' && --prof === 0) {
        this.i = j + 1
        return this.s.slice(debut, j)
      }
    }
    this.i = this.s.length
    return this.s.slice(debut)
  }

  /** Argument facultatif [ … ] (accolades respectées) : son contenu brut, ou null. */
  private lireCrochetBrut(): string | null {
    this.espaces()
    if (this.s[this.i] !== '[') return null
    let prof = 0
    for (let j = this.i + 1; j < this.s.length; j++) {
      const c = this.s[j]
      if (c === '\\') {
        j++
        continue
      }
      if (c === '{') prof++
      else if (c === '}') prof--
      else if (c === ']' && prof <= 0) {
        const brut = this.s.slice(this.i + 1, j)
        this.i = j + 1
        return brut
      }
    }
    const brut = this.s.slice(this.i + 1)
    this.i = this.s.length
    return brut
  }

  /** Sous-formule (contenu d'un \text{… $x$ …} ou d'un argument facultatif) analysée à part. */
  private sousFormule(src: string): string {
    const p = new Parseur(src, this.partiel)
    p.profondeur = this.profondeur
    p.variante = this.variante
    const l = p.liste()
    if (l.arret !== 'fin') throw new ErreurMath('Sous-formule mal fermée')
    return ligne(l.items)
  }

  private lettre(ch: string): string {
    const v = this.variante
    if (!v) return `<mi>${esc(ch)}</mi>`
    if (v === 'normal') return `<mi mathvariant="normal">${esc(ch)}</mi>`
    const st = styliser(ch, v)
    return st === ch ? `<mi mathvariant="${v}">${esc(ch)}</mi>` : `<mi>${st}</mi>`
  }

  private atome(): Noeud | null {
    this.espaces()
    if (this.i >= this.s.length) return null
    const cp = this.s.codePointAt(this.i)!
    const ch = String.fromCodePoint(cp)
    const c = this.s[this.i]
    if (c === '{') {
      this.i++
      this.descendre()
      const g = this.groupe()
      this.profondeur--
      return { m: g.length === 1 ? g[0] : `<mrow>${g.join('')}</mrow>` }
    }
    if (c === '\\') return this.commande()
    if (c === '^' || c === '_') return { m: VIDE } // base vide : {}^{14}C, ^2 en tête
    if (c === "'") {
      this.i++
      return { m: '<mo>′</mo>' }
    }
    if (c === '}' || c === '&' || c === ']') {
      this.i++ // reste isolé (texte mal formé) : ignoré
      return null
    }
    if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(this.s[this.i + 1] ?? ''))) return this.nombre()
    this.i += ch.length
    if (c === '~') return { m: '<mtext> </mtext>' }
    if (/\p{L}/u.test(ch)) {
      // \mathrm{max} : les lettres droites voisines forment un seul identifiant
      if (this.variante === 'normal' && /[a-zA-Z]/.test(ch)) {
        let mot = ch
        while (/[a-zA-Z]/.test(this.s[this.i] ?? '')) mot += this.s[this.i++]
        return { m: mot.length > 1 ? `<mi>${mot}</mi>` : this.lettre(mot) }
      }
      return { m: this.lettre(ch) }
    }
    if (/\p{N}/u.test(ch)) return { m: `<mn>${esc(ch)}</mn>` }
    const symbole = c === '-' ? '−' : c === '*' ? '∗' : ch
    if (FENCES.has(symbole)) return { m: delimSimple(symbole) }
    return { m: `<mo>${esc(symbole)}</mo>` }
  }

  private nombre(): Noeud {
    let j = this.i
    const chiffres = () => {
      while (/[0-9]/.test(this.s[j] ?? '')) j++
    }
    chiffres()
    let texte = this.s.slice(this.i, j)
    for (;;) {
      if (this.s[j] === '.' && /[0-9]/.test(this.s[j + 1] ?? '')) {
        const d = j
        j++
        chiffres()
        texte += this.s.slice(d, j)
      } else if (this.s.startsWith('{,}', j) && /[0-9]/.test(this.s[j + 3] ?? '')) {
        // 3{,}14 : virgule décimale à la française
        j += 3
        const d = j
        chiffres()
        texte += ',' + this.s.slice(d, j)
      } else break
    }
    this.i = j
    const v = this.variante
    const t = v && DEBUTS[v] ? [...texte].map((x) => styliser(x, v)).join('') : texte
    return { m: `<mn>${t}</mn>` }
  }

  private delimiteur(): string {
    this.espaces()
    if (this.i >= this.s.length) {
      if (this.partiel) return ''
      throw new ErreurMath('Délimiteur manquant')
    }
    const c = this.s[this.i]
    if (c === '.') {
      this.i++
      return ''
    }
    if (c === '\\') {
      const nom = this.nomEn(this.i)
      const d = DELIMS['\\' + nom]
      if (d === undefined) throw new ErreurMath(`Délimiteur inconnu : \\${nom}`)
      this.i += nom.length + 1
      return d
    }
    const d = DELIMS[c]
    if (d === undefined) throw new ErreurMath(`Délimiteur inconnu : ${c}`)
    this.i++
    return d
  }

  // ----- commandes -------------------------------------------------------------------------------------------------

  private commande(): Noeud | null {
    this.i++ // « \ »
    if (this.i >= this.s.length) {
      if (this.partiel) return null
      throw new ErreurMath('Barre oblique inverse en fin de formule')
    }
    let nom: string
    const lettres = this.s.slice(this.i).match(/^[a-zA-Z]+/)
    if (lettres) {
      nom = lettres[0]
      this.i += nom.length
    } else {
      nom = this.s[this.i]
      this.i++
    }

    // Caractères échappés et petites espaces
    if (nom in ESPACES && !/[a-zA-Z]/.test(nom)) return { m: mspace(ESPACES[nom]) }
    if (nom === ' ' || nom === '\n' || nom === '\t') return { m: '<mtext> </mtext>' }
    if (nom === '{' || nom === '}') return { m: delimSimple(nom) }
    if (nom === '|') return { m: delimSimple('‖') }
    if (nom === '%' || nom === '$' || nom === '#' || nom === '&') return { m: `<mo>${esc(nom)}</mo>` }
    if (nom === '_') return { m: '<mo>_</mo>' }
    if (nom === '\\') return null

    if (nom in GREC) return { m: this.lettre(GREC[nom]) }
    if (nom in GREC_MAJ) return { m: this.variante && this.variante !== 'normal' ? this.lettre(GREC_MAJ[nom]) : `<mi mathvariant="normal">${GREC_MAJ[nom]}</mi>` }
    if (nom in ORD) return { m: `<mi>${esc(ORD[nom])}</mi>` }
    if (nom in OP) {
      const sym = OP[nom]
      if (!OP_ATTRS[nom] && FENCES.has(sym)) return { m: delimSimple(sym) }
      return { m: `<mo${OP_ATTRS[nom] ?? ''}>${esc(sym)}</mo>` }
    }
    if (nom in GRANDS) {
      const [sym, mobiles] = GRANDS[nom]
      return mobiles ? { m: `<mo movablelimits="true">${sym}</mo>`, limites: 'mobiles' } : { m: `<mo>${sym}</mo>` }
    }
    if (FONCTIONS.has(nom)) return { m: `<mi>${nom}</mi>`, fonction: true }
    if (nom in FONCTIONS_LIMITES)
      return { m: `<mo movablelimits="true" lspace="0" rspace="0">${FONCTIONS_LIMITES[nom]}</mo>`, limites: 'mobiles', fonction: true }
    if (nom in ESPACES) return { m: mspace(ESPACES[nom]) }
    if (nom in VARIANTES) {
      const avant = this.variante
      this.variante = VARIANTES[nom]
      const arg = this.argument()
      this.variante = avant
      return { m: arg }
    }
    if (nom in ACCENTS) {
      const [sym, etirable, dessous] = ACCENTS[nom]
      const arg = this.argument()
      // la flèche de \vec, plus petite, ne déborde pas de sa lettre
      const mo = `<mo stretchy="${etirable}"${nom === 'vec' ? ' mathsize="0.8em"' : ''}>${esc(sym)}</mo>`
      return { m: dessous ? `<munder accentunder="true">${arg}${mo}</munder>` : `<mover accent="true">${arg}${mo}</mover>` }
    }

    switch (nom) {
      case 'frac':
      case 'dfrac':
      case 'tfrac':
      case 'cfrac': {
        const a = this.argument()
        const b = this.argument()
        const f = `<mfrac>${a}${b}</mfrac>`
        if (nom === 'frac') return { m: f }
        return { m: `<mstyle displaystyle="${nom !== 'tfrac'}">${f}</mstyle>` }
      }
      case 'binom':
      case 'dbinom':
      case 'tbinom': {
        const a = this.argument()
        const b = this.argument()
        const f = `<mrow><mo>(</mo><mfrac linethickness="0">${a}${b}</mfrac><mo>)</mo></mrow>`
        return { m: nom === 'binom' ? f : `<mstyle displaystyle="${nom === 'dbinom'}">${f}</mstyle>` }
      }
      case 'sqrt': {
        const indice = this.lireCrochetBrut()
        const arg = this.argument()
        return { m: indice !== null && indice.trim() ? `<mroot>${arg}${this.sousFormule(indice)}</mroot>` : `<msqrt>${arg}</msqrt>` }
      }
      case 'text':
      case 'textrm':
      case 'textnormal':
      case 'textup':
      case 'mbox':
      case 'hbox':
      case 'textbf':
      case 'textit':
      case 'emph':
      case 'textsf':
      case 'texttt':
      case 'textmd': {
        const style: Record<string, string> = {
          textbf: ' style="font-weight:bold"', textit: ' style="font-style:italic"', emph: ' style="font-style:italic"',
          textsf: ' style="font-family:sans-serif"', texttt: ' style="font-family:monospace"',
        }
        return { m: this.texte(this.lireBrut(), style[nom] ?? '') }
      }
      case 'operatorname':
      case 'mathop': {
        const etoile = this.s[this.i] === '*'
        if (etoile) this.i++
        if (nom === 'mathop') return { m: this.argument(), limites: 'fixes' }
        const brut = this.lireBrut().replace(/\\,|\\[ ;:!]/g, ' ').trim()
        if (!/^[\p{L}\p{N}\s .'-]+$/u.test(brut)) throw new ErreurMath('Nom d’opérateur illisible')
        const texte = esc(brut.replace(/\s+/g, ' '))
        if (etoile) return { m: `<mo movablelimits="true" lspace="0" rspace="0">${texte}</mo>`, limites: 'mobiles', fonction: true }
        return { m: [...brut].length === 1 ? `<mi mathvariant="normal">${texte}</mi>` : `<mi>${texte}</mi>`, fonction: true }
      }
      case 'left': {
        this.descendre()
        const g = this.delimiteur()
        const l = this.liste()
        let d = ''
        if (l.arret === 'right') {
          this.i += 6
          d = this.delimiteur()
        } else if (l.arret !== 'fin' && !this.partiel && l.arret === 'end') {
          throw new ErreurMath('\\left sans \\right')
        }
        this.profondeur--
        return { m: `<mrow>${g ? fence(g, 'prefix') : ''}${l.items.join('')}${d ? fence(d, 'postfix') : ''}</mrow>` }
      }
      case 'right':
        throw new ErreurMath('\\right sans \\left')
      case 'middle': {
        const d = this.delimiteur()
        return { m: d ? `<mo fence="true" form="infix" stretchy="true" symmetric="true" lspace="0.05em" rspace="0.05em">${esc(d)}</mo>` : VIDE }
      }
      case 'big': case 'Big': case 'bigg': case 'Bigg':
      case 'bigl': case 'Bigl': case 'biggl': case 'Biggl':
      case 'bigr': case 'Bigr': case 'biggr': case 'Biggr':
      case 'bigm': case 'Bigm': case 'biggm': case 'Biggm': {
        const taille = TAILLES[nom.replace(/[lrm]$/, '')]
        const d = this.delimiteur()
        const form = nom.endsWith('l') ? 'prefix' : nom.endsWith('r') ? 'postfix' : 'infix'
        return { m: d ? fence(d, form, taille) : VIDE }
      }
      case 'begin':
        return { m: this.environnement() }
      case 'end':
        throw new ErreurMath('\\end sans \\begin')
      case 'overbrace':
      case 'underbrace': {
        const arg = this.argument()
        const m = nom === 'overbrace' ? `<mover>${arg}<mo stretchy="true">⏞</mo></mover>` : `<munder>${arg}<mo stretchy="true">⏟</mo></munder>`
        return { m, limites: 'fixes' }
      }
      case 'overset':
      case 'stackrel':
      case 'underset': {
        const haut = this.argument()
        const base = this.argument()
        return { m: nom === 'underset' ? `<munder>${base}${haut}</munder>` : `<mover>${base}${haut}</mover>` }
      }
      case 'xrightarrow': case 'xleftarrow': case 'xRightarrow': case 'xLeftarrow':
      case 'xleftrightarrow': case 'xLeftrightarrow': case 'xmapsto': case 'xlongequal': {
        const fleches: Record<string, string> = {
          xrightarrow: '→', xleftarrow: '←', xRightarrow: '⇒', xLeftarrow: '⇐', xleftrightarrow: '↔', xLeftrightarrow: '⇔', xmapsto: '↦', xlongequal: '=',
        }
        const bas = this.lireCrochetBrut()
        const haut = this.argument()
        const pad = (x: string) => `<mrow>${mspace('0.3em')}${x}${mspace('0.3em')}</mrow>`
        const mo = `<mo stretchy="true" minsize="1.8em">${fleches[nom]}</mo>`
        return { m: bas ? `<munderover>${mo}${pad(this.sousFormule(bas))}${pad(haut)}</munderover>` : `<mover>${mo}${pad(haut)}</mover>` }
      }
      case 'not': {
        const n = this.atome()
        if (!n) return { m: '<mo>/</mo>' }
        const m = n.m.match(/^<mo([^>]*)>(.+)<\/mo>$/)
        if (m) {
          const brut = m[2].replace('&lt;', '<').replace('&gt;', '>')
          const neg = NEGATIONS[brut]
          return { m: `<mo${m[1]}>${esc(neg ?? brut + '̸')}</mo>` }
        }
        return { m: `<mrow>${n.m}<mo lspace="-0.6em"≯</mo></mrow>` }
      }
      case 'bmod':
        return { m: '<mo lspace="0.2222em" rspace="0.2222em">mod</mo>' }
      case 'mod': {
        const arg = this.argument()
        return { m: `<mrow>${mspace('1em')}<mo lspace="0" rspace="0.2222em">mod</mo>${arg}</mrow>` }
      }
      case 'pmod':
      case 'pod': {
        const arg = this.argument()
        return { m: `<mrow>${mspace('0.4444em')}<mo>(</mo>${nom === 'pmod' ? '<mo lspace="0" rspace="0.3333em">mod</mo>' : ''}${arg}<mo>)</mo></mrow>` }
      }
      case 'phantom':
        return { m: `<mphantom>${this.argument()}</mphantom>` }
      case 'hphantom':
        return { m: `<mpadded height="0" depth="0"><mphantom>${this.argument()}</mphantom></mpadded>` }
      case 'vphantom':
        return { m: `<mpadded width="0"><mphantom>${this.argument()}</mphantom></mpadded>` }
      case 'boxed':
      case 'fbox': {
        const contenu = nom === 'fbox' ? this.texte(this.lireBrut(), '') : this.argument()
        return { m: `<mrow style="border:1px solid currentColor;border-radius:3px;padding:0.15em 0.35em">${contenu}</mrow>` }
      }
      case 'cancel':
      case 'bcancel':
      case 'xcancel': {
        const sens = nom === 'bcancel' ? 'to bottom right' : 'to top right'
        const barre = `linear-gradient(${sens},transparent calc(50% - 0.6px),currentColor calc(50% - 0.6px),currentColor calc(50% + 0.6px),transparent calc(50% + 0.6px))`
        return { m: `<mrow style="background:${barre}">${this.argument()}</mrow>` }
      }
      case 'textcolor':
      case 'colorbox': {
        const couleur = this.lireBrut().trim()
        if (!COULEUR.test(couleur)) throw new ErreurMath(`Couleur inconnue : ${couleur}`)
        if (nom === 'textcolor') return { m: `<mstyle mathcolor="${esc(couleur)}">${this.argument()}</mstyle>` }
        return { m: `<mrow style="background:${esc(couleur)};padding:0.1em 0.3em;border-radius:3px">${this.texte(this.lireBrut(), '')}</mrow>` }
      }
      case 'hspace':
      case 'mspace':
      case 'kern':
      case 'mkern':
      case 'hskip': {
        if (this.s[this.i] === '*') this.i++
        const brut = nom === 'hspace' || nom === 'mspace' || this.s[this.i] === '{' ? this.lireBrut() : (this.s.slice(this.i).match(/^\s*-?\d*\.?\d+\s*[a-z]{2}/)?.[0] ?? '')
        if (nom !== 'hspace' && nom !== 'mspace' && !brut.startsWith('{')) this.i += brut.length
        const l = longueurEnEm(brut.replace(/[{}]/g, ''))
        if (!l) throw new ErreurMath(`Espace illisible : ${brut}`)
        return { m: mspace(l) }
      }
      case 'substack': {
        const brut = this.lireBrut()
        const lignes = brut.split(/\\\\/).map((x) => `<mtr><mtd>${this.sousFormule(x)}</mtd></mtr>`)
        return { m: `<mtable>${lignes.join('')}</mtable>` }
      }
      case 'tag': {
        if (this.s[this.i] === '*') this.i++
        this.etiquette = this.lireBrut()
        return null
      }
      case 'label':
        this.lireBrut()
        return null
      case 'nonumber':
      case 'notag':
      case 'hline':
      case 'limits':
      case 'nolimits':
      case 'displaylimits':
      case 'strut':
      case 'mathstrut':
      case 'relax':
      case 'nobreak':
      case 'allowbreak':
        return null
      case 'mathbin':
      case 'mathrel':
      case 'mathord':
      case 'mathopen':
      case 'mathclose':
      case 'mathpunct':
        return { m: this.argument() }
    }
    throw new ErreurMath(`Commande inconnue : \\${nom}`)
  }

  /** \text{…} : texte droit, $…$ intérieurs rendus en maths. */
  private texte(brut: string, style: string): string {
    const morceaux: string[] = []
    const re = /(?<!\\)\$([^$]*)\$/g
    let dernier = 0
    const ajouterTexte = (t: string) => {
      if (!t) return
      const net = t
        .replace(/\\textbackslash(\{\})?/g, '\\')
        .replace(/\\([{}$%&_#])/g, '$1')
        .replace(/\\ /g, ' ')
        .replace(/~/g, ' ')
        .replace(/---/g, '—')
        .replace(/--/g, '–')
        .replace(/``/g, '“')
        .replace(/''/g, '”')
        .replace(/^ +| +$/g, (m) => ' '.repeat(m.length))
      morceaux.push(`<mtext${style}>${esc(net)}</mtext>`)
    }
    for (const m of brut.matchAll(re)) {
      ajouterTexte(brut.slice(dernier, m.index))
      morceaux.push(this.sousFormule(m[1]))
      dernier = m.index! + m[0].length
    }
    ajouterTexte(brut.slice(dernier))
    return morceaux.length ? ligne(morceaux) : '<mtext></mtext>'
  }

  // ----- environnements -------------------------------------------------------------------------------------------

  /** Lit les cellules jusqu'à \end{nom} : lignes de cellules MathML. */
  corps(nom: string | null): string[][] {
    const lignes: string[][] = [[]]
    for (;;) {
      const l = this.liste(false, true)
      lignes[lignes.length - 1].push(ligne(l.items))
      if (l.arret === '&') {
        this.i++
        continue
      }
      if (l.arret === '\\\\') {
        this.i += 2
        this.lireCrochetBrut() // \\[4pt] : espacement ignoré
        lignes.push([])
        continue
      }
      if (l.arret === 'end') {
        this.i += 4
        const fin = this.lireBrut().trim()
        if (nom === null) throw new ErreurMath('\\end sans \\begin')
        if (fin !== nom) throw new ErreurMath(`\\end{${fin}} ne ferme pas \\begin{${nom}}`)
        break
      }
      if (l.arret === 'right') throw new ErreurMath('\\right sans \\left')
      break // fin du texte : un environnement encore ouvert est refermé d'office
    }
    // « \\ » final : la dernière ligne vide ne compte pas
    const derniere = lignes[lignes.length - 1]
    if (lignes.length > 1 && derniere.length === 1 && derniere[0] === VIDE) lignes.pop()
    return lignes
  }

  private environnement(): string {
    const nom = this.lireBrut().trim()
    this.descendre()
    let resultat: string
    if (nom in MATRICES) {
      if (nom.endsWith('*')) this.lireCrochetBrut()
      const t = tableau(this.corps(nom), () => 'center', false)
      const [g, d] = MATRICES[nom]
      const corps = nom === 'smallmatrix' ? `<mstyle scriptlevel="1">${t}</mstyle>` : t
      resultat = g || d ? `<mrow>${g ? fence(g, 'prefix') : ''}${corps}${d ? fence(d, 'postfix') : ''}</mrow>` : corps
    } else if (nom === 'array' || nom === 'subarray') {
      this.lireCrochetBrut()
      const spec = this.lireBrut().replace(/[^lcr]/g, '')
      const al: Record<string, string> = { l: 'left', c: 'center', r: 'right' }
      resultat = tableau(this.corps(nom), (j) => al[spec[j] ?? 'c'] ?? 'center', false)
    } else if (nom === 'cases' || nom === 'dcases' || nom === 'rcases' || nom === 'cases*') {
      const t = tableau(this.corps(nom), () => 'left', nom === 'dcases', '0.2em 1em 0.2em 0')
      resultat = nom === 'rcases' ? `<mrow>${t}${fence('}', 'postfix')}</mrow>` : `<mrow>${fence('{', 'prefix')}${t}</mrow>`
    } else if (ALIGNEMENTS.has(nom)) {
      if (nom.startsWith('alignat') || nom === 'alignedat') this.lireBrut()
      const eqn = nom.startsWith('eqnarray')
      resultat = tableau(this.corps(nom), (j) => (eqn ? ['right', 'center', 'left'][j % 3] : j % 2 === 0 ? 'right' : 'left'), true, undefined, !eqn)
    } else if (CENTRES.has(nom)) {
      const lignes = this.corps(nom)
      resultat = lignes.length === 1 && lignes[0].length === 1 ? lignes[0][0] : tableau(lignes, () => 'center', true)
    } else {
      throw new ErreurMath(`Environnement inconnu : ${nom}`)
    }
    this.profondeur--
    return resultat
  }
}

/** mtable : l'alignement passe aussi par le style (MathML Core ne lit pas columnalign). */
function tableau(lignes: string[][], alignement: (colonne: number) => string, affichage: boolean, padding?: string, paires = false): string {
  const mtr = lignes.map((cells) => {
    const mtd = cells.map((c, j) => {
      const al = alignement(j)
      // Alignements « r & l » : les deux moitiés se touchent, chaque paire est espacée de la suivante
      const pad = paires ? (j % 2 === 0 ? `padding:0.25em 0 0.25em ${j ? '1.5em' : '0'}` : 'padding:0.25em 0') : padding ? `padding:${padding}` : ''
      const style = ` columnalign="${al}" style="text-align:${al}${pad ? ';' + pad : ''}"`
      return `<mtd${style}>${affichage ? `<mstyle displaystyle="true">${c}</mstyle>` : c}</mtd>`
    })
    return `<mtr>${mtd.join('')}</mtr>`
  })
  return `<mtable>${mtr.join('')}</mtable>`
}

/** Formule en cours d'écriture : on retire ce qui est coupé net à la fin (commande, \begin{…, ^ seul). */
function rognerPartiel(src: string): string {
  let s = src
  for (let k = 0; k < 4; k++) {
    const avant = s
    s = s
      .replace(/\\(begin|end)\s*\{[^}]*$/, '')
      .replace(/\\(left|right|middle|big|Big|bigg|Bigg)[lrm]?\s*$/, '')
      .replace(/\\[a-zA-Z]*$/, '')
      .replace(/[\^_]\s*$/, '')
      .replace(/\\$/, '')
    if (s === avant) break
  }
  return s
}

/** LaTeX → `<math>…</math>`, ou l'erreur qui empêche de le faire (jamais d'exception). */
export function latexVersMathML(source: string, options: OptionsMath = {}): ResultatMath {
  const { display = false, partiel = false } = options
  if (source.length > LONGUEUR_MAX) return { ok: false, erreur: 'Formule trop longue' }
  try {
    const src = partiel ? rognerPartiel(source) : source
    const p = new Parseur(src, partiel)
    const lignes = p.corps(null)
    let corps: string
    if (lignes.length === 1 && lignes[0].length === 1) corps = lignes[0][0]
    else {
      // « a &= b \\ c &= d » sans environnement : aligné comme aligned
      const largeur = Math.max(...lignes.map((l) => l.length))
      corps = largeur === 1 ? tableau(lignes, () => 'center', true) : tableau(lignes, (j) => (j % 2 === 0 ? 'right' : 'left'), true, undefined, true)
    }
    if (p.etiquette) corps = `<mrow>${corps}${mspace('2em')}<mtext>(${esc(p.etiquette)})</mtext></mrow>`
    const racine = corps.startsWith('<mrow>') && corps.endsWith('</mrow>') ? corps : `<mrow>${corps}</mrow>`
    const mathml =
      `<math xmlns="http://www.w3.org/1998/Math/MathML"${display ? ' display="block"' : ''}>` +
      `<semantics>${racine}<annotation encoding="application/x-tex">${esc(source)}</annotation></semantics></math>`
    return { ok: true, mathml }
  } catch (e) {
    if (e instanceof ErreurMath) return { ok: false, erreur: e.message }
    if (e instanceof RangeError) return { ok: false, erreur: 'Formule trop imbriquée' }
    return { ok: false, erreur: 'Formule illisible' }
  }
}
