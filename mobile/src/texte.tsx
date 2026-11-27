// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Affichage : Markdown des réponses (sans bibliothèque, rendu en éléments React : aucun HTML injecté), icônes
 * dessinées pour Lumen, noms lisibles des modèles, tailles.
 */
import { Fragment, useState, type ReactNode } from 'react'

// ---------- code : coloration (mots-clés, chaînes, nombres, commentaires, fonctions, types) et bouton Copier

const MOTS_CLES = new Set(
  (
    'abstract and as assert async await break case catch class const continue def defer del delete do done elif else ' +
    'enum esac except export extends extern false False fi final finally fn for foreach from func function go guard if ' +
    'impl import in instanceof interface is lambda let local loop match mod module mut namespace new nil None not null ' +
    'nullptr or override package pass private protected pub public raise readonly return select self Self static ' +
    'struct super switch then this throw throws trait true True try type typeof unless use using val var void when ' +
    'where while with yield echo export'
  ).split(' '),
)

const DIESE = /^(py|python|sh|bash|zsh|shell|console|terminal|ruby|rb|yaml|yml|toml|r|perl|makefile|dockerfile|ps1|powershell|conf|ini|nix|elixir|ex)$/
const TIRETS = /^(sql|lua|haskell|hs|ada)$/

function motifCode(langue: string): RegExp {
  const l = langue.toLowerCase()
  const commentaires = [
    !DIESE.test(l) || l === 'php' ? String.raw`\/\/[^\n]*|\/\*[\s\S]*?\*\/` : '',
    DIESE.test(l) ? String.raw`#[^\n]*` : '',
    TIRETS.test(l) ? String.raw`--[^\n]*` : '',
    /^(html|xml|svg|vue)$/.test(l) ? String.raw`<!--[\s\S]*?-->` : '',
  ].filter(Boolean)
  const chaines = String.raw`"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\x60(?:\\.|[^\x60\\])*\x60`
  return new RegExp(`(${commentaires.join('|') || '(?!)'})|(${chaines})|(\\b\\d[\\d_]*(?:\\.\\d+)?\\b)|([A-Za-z_$][\\w$]*)`, 'g')
}

/** Code → éléments colorés (classes .c-…, couleurs de Lumen). */
export function colorer(code: string, langue = ''): ReactNode[] {
  // Bloc sans langage (sortie d'un programme, texte) : rien à colorer
  if (!langue || /^(text|txt|plain|plaintext|output|sortie|resultat|résultat)$/i.test(langue)) return [code]
  const sortie: ReactNode[] = []
  const motif = motifCode(langue)
  let i = 0
  let m: RegExpExecArray | null
  while ((m = motif.exec(code))) {
    const [tout, commentaire, chaine, nombre, mot] = m
    if (m.index > i) sortie.push(code.slice(i, m.index))
    const cle = m.index
    if (commentaire) sortie.push(<span key={cle} className="c-com">{tout}</span>)
    else if (chaine) sortie.push(<span key={cle} className="c-str">{tout}</span>)
    else if (nombre) sortie.push(<span key={cle} className="c-num">{tout}</span>)
    else if (mot) {
      const suite = code.slice(m.index + tout.length).match(/^\s*\(/)
      const classe = MOTS_CLES.has(mot) ? 'c-mot' : suite ? 'c-fn' : /^[A-Z][a-z]/.test(mot) ? 'c-type' : ''
      sortie.push(classe ? <span key={cle} className={classe}>{tout}</span> : tout)
    }
    i = m.index + tout.length
    if (!tout.length) motif.lastIndex++
  }
  if (i < code.length) sortie.push(code.slice(i))
  return sortie
}

function BlocCode({ code, langue }: { code: string; langue?: string }) {
  const [copie, setCopie] = useState(false)
  return (
    <pre className="code">
      <span className="code-tete">
        <span>{langue || 'code'}</span>
        <button
          type="button"
          onClick={() =>
            void navigator.clipboard?.writeText(code).then(() => {
              setCopie(true)
              setTimeout(() => setCopie(false), 1500)
            })
          }
        >
          <Icone nom={copie ? 'ok' : 'copier'} taille={13} />
          {copie ? 'Copié' : 'Copier'}
        </button>
      </span>
      <code>{colorer(code, langue)}</code>
    </pre>
  )
}

/** Réponse Markdown → texte à lire à voix haute (sans les symboles, les blocs de code résumés). */
export function texteParle(md: string): string {
  return md
    .replace(/```[\s\S]*?(```|$)/g, ' (bloc de code) ')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/^\s*#{1,6}\s+/gm, '')
    .replace(/^\s*[-*+]\s+/gm, '')
    .replace(/^\s*>\s?/gm, '')
    .replace(/\|/g, ', ')
    .replace(/[*_~]{1,3}/g, '')
    .replace(/^\s*-{3,}\s*$/gm, '')
    .replace(/\s+/g, ' ')
    .trim()
}

// ---------- Markdown (le sous-ensemble qu'écrivent les modèles)

function enLigne(t: string, cle = 0): ReactNode[] {
  const sortie: ReactNode[] = []
  // code, gras, italique, lien
  const motif = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*|__[^_\n]+__)|(\*[^*\s][^*\n]*\*|_[^_\s][^_\n]*_)|(\[[^\]\n]+\]\((https?:\/\/[^)\s]+)\))/g
  let i = 0
  let m: RegExpExecArray | null
  while ((m = motif.exec(t))) {
    if (m.index > i) sortie.push(t.slice(i, m.index))
    const k = `${cle}-${m.index}`
    if (m[1]) sortie.push(<code key={k}>{m[1].slice(1, -1)}</code>)
    else if (m[2]) sortie.push(<strong key={k}>{enLigne(m[2].slice(2, -2), cle + 1)}</strong>)
    else if (m[3]) sortie.push(<em key={k}>{enLigne(m[3].slice(1, -1), cle + 1)}</em>)
    else if (m[4]) {
      const texte = m[4].slice(1, m[4].indexOf(']('))
      sortie.push(
        <a key={k} href={m[5]} target="_blank" rel="noreferrer">
          {texte}
        </a>,
      )
    }
    i = m.index + m[0].length
  }
  if (i < t.length) sortie.push(t.slice(i))
  return sortie
}

const cellules = (l: string) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim())

/** Markdown → éléments React. Un bloc de code pas encore refermé (réponse en cours) s'affiche quand même. */
export function Markdown({ texte }: { texte: string }) {
  const lignes = texte.replace(/\r\n?/g, '\n').split('\n')
  const blocs: ReactNode[] = []
  let i = 0
  let n = 0
  while (i < lignes.length) {
    const l = lignes[i]
    const cle = n++
    const fence = /^\s*(```|~~~)\s*([\w+#.-]*)/.exec(l)
    if (fence) {
      const code: string[] = []
      i++
      while (i < lignes.length && !lignes[i].trim().startsWith(fence[1])) code.push(lignes[i++])
      i++
      blocs.push(<BlocCode key={cle} code={code.join('\n')} langue={fence[2]} />)
      continue
    }
    if (!l.trim()) {
      i++
      continue
    }
    const titre = /^(#{1,6})\s+(.*)$/.exec(l)
    if (titre) {
      const niveau = Math.min(titre[1].length + 2, 6)
      const Balise = `h${niveau}` as 'h3'
      blocs.push(<Balise key={cle}>{enLigne(titre[2])}</Balise>)
      i++
      continue
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) {
      blocs.push(<hr key={cle} />)
      i++
      continue
    }
    if (l.includes('|') && i + 1 < lignes.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lignes[i + 1])) {
      const entete = cellules(l)
      i += 2
      const rangs: string[][] = []
      while (i < lignes.length && lignes[i].includes('|') && lignes[i].trim()) rangs.push(cellules(lignes[i++]))
      blocs.push(
        <div key={cle} className="tableau">
          <table>
            <thead>
              <tr>{entete.map((c, j) => <th key={j}>{enLigne(c)}</th>)}</tr>
            </thead>
            <tbody>
              {rangs.map((r, k) => (
                <tr key={k}>{r.map((c, j) => <td key={j}>{enLigne(c)}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>,
      )
      continue
    }
    if (/^\s*>/.test(l)) {
      const cites: string[] = []
      while (i < lignes.length && /^\s*>/.test(lignes[i])) cites.push(lignes[i++].replace(/^\s*>\s?/, ''))
      blocs.push(
        <blockquote key={cle}>
          <Markdown texte={cites.join('\n')} />
        </blockquote>,
      )
      continue
    }
    const puce = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(l)
    if (puce) {
      const ordonnee = /\d/.test(puce[2])
      const elements: string[] = []
      while (i < lignes.length) {
        const p = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(lignes[i])
        if (p && /\d/.test(p[2]) === ordonnee) elements.push(p[3])
        else if (lignes[i].trim() && /^\s{2,}/.test(lignes[i]) && elements.length) elements[elements.length - 1] += `\n${lignes[i].trim()}`
        else break
        i++
      }
      const Liste = ordonnee ? 'ol' : 'ul'
      blocs.push(
        <Liste key={cle} start={ordonnee ? Number(puce[2].replace(/\D/g, '')) || 1 : undefined}>
          {elements.map((e, j) => (
            <li key={j}>
              {e.split('\n').map((x, k) => (
                <Fragment key={k}>
                  {k ? <br /> : null}
                  {enLigne(x)}
                </Fragment>
              ))}
            </li>
          ))}
        </Liste>,
      )
      continue
    }
    const para: string[] = []
    while (i < lignes.length && lignes[i].trim() && !/^\s*(```|~~~|#{1,6}\s|>|([-*+]|\d+[.)])\s)/.test(lignes[i])) para.push(lignes[i++])
    if (!para.length) para.push(lignes[i++])
    blocs.push(
      <p key={cle}>
        {para.map((x, k) => (
          <Fragment key={k}>
            {k ? <br /> : null}
            {enLigne(x, k * 1000)}
          </Fragment>
        ))}
      </p>,
    )
  }
  return <>{blocs}</>
}

// ---------- icônes (traits de 1,8 px, 24 × 24)

const formes = {
  menu: <path d="M4 7h16M4 12h16M4 17h10" />,
  plus: <path d="M12 5v14M5 12h14" />,
  envoyer: <path d="M12 19V5M6 11l6-6 6 6" />,
  arret: <rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" stroke="none" />,
  image: (
    <>
      <rect x="3.5" y="5" width="17" height="14" rx="2.5" />
      <circle cx="9" cy="10" r="1.6" />
      <path d="M4 17l5-4.5 3.5 3 3-2.5L20 17" />
    </>
  ),
  photo: (
    <>
      <path d="M4 8.5A2.5 2.5 0 0 1 6.5 6h1.8l1.4-2h4.6l1.4 2h1.8A2.5 2.5 0 0 1 20 8.5v8A2.5 2.5 0 0 1 17.5 19h-11A2.5 2.5 0 0 1 4 16.5z" />
      <circle cx="12" cy="12.5" r="3.4" />
    </>
  ),
  reglages: (
    <>
      <path d="M4 7h9M17 7h3M4 17h3M11 17h9" />
      <circle cx="15" cy="7" r="2" />
      <circle cx="9" cy="17" r="2" />
    </>
  ),
  bas: <path d="M7 10l5 5 5-5" />,
  droite: <path d="M10 7l5 5-5 5" />,
  fermer: <path d="M6 6l12 12M18 6L6 18" />,
  corbeille: <path d="M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12" />,
  reflexion: <path d="M12 3.5l1.9 5.6 5.6 1.9-5.6 1.9L12 18.5l-1.9-5.6L4.5 11l5.6-1.9z" />,
  copier: (
    <>
      <rect x="8" y="8" width="11" height="11" rx="2" />
      <path d="M16 8V6.5A1.5 1.5 0 0 0 14.5 5h-8A1.5 1.5 0 0 0 5 6.5v8A1.5 1.5 0 0 0 6.5 16H8" />
    </>
  ),
  ok: <path d="M5 12.5l4.5 4.5L19 7.5" />,
  ordinateur: (
    <>
      <rect x="3.5" y="5" width="17" height="11" rx="2" />
      <path d="M2 19h20" />
    </>
  ),
  son: (
    <>
      <path d="M4 9.5h3l4.5-4v13L7 14.5H4z" />
      <path d="M15.5 9a4 4 0 0 1 0 6M18 6.5a7.5 7.5 0 0 1 0 11" />
    </>
  ),
  silence: (
    <>
      <path d="M4 9.5h3l4.5-4v13L7 14.5H4z" />
      <path d="M16 9.5l5 5M21 9.5l-5 5" />
    </>
  ),
  partager: (
    <>
      <path d="M12 4v11M8 8l4-4 4 4" />
      <path d="M6 12v6.5A1.5 1.5 0 0 0 7.5 20h9a1.5 1.5 0 0 0 1.5-1.5V12" />
    </>
  ),
  relancer: <path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3M19.5 4.5v4h-4" />,
  modifier: <path d="M5 19l1-4L15.5 5.5a2.1 2.1 0 0 1 3 3L9 18zM13.5 7.5l3 3" />,
  chercher: (
    <>
      <circle cx="11" cy="11" r="6" />
      <path d="M15.5 15.5L20 20" />
    </>
  ),
} as const

export type NomIcone = keyof typeof formes

export function Icone({ nom, taille = 20 }: { nom: NomIcone; taille?: number }) {
  return (
    <svg width={taille} height={taille} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {formes[nom]}
    </svg>
  )
}

/** Le logo de Lumen (public/logo.svg). */
export const Logo = ({ taille = 28 }: { taille?: number }) => <img src="./logo.svg" width={taille} height={taille} alt="" className="logo" />

// ---------- noms et tailles

const FAMILLES = /^(qwen|gemma|llama|mistral|ministral|phi|deepseek|granite|inkling|cyber|baronllm|whiterabbitneo|lfm|smollm|olmo|aion|nemotron|gpt|hermes|dolphin)/i

/** « lumen/lumen-hf.co-mradermacher-qwen3.8-9b-distill-uncensored-heretic-gguf-q6_k » → « Qwen3.8 9B distill uncensored heretic » */
export function joliNom(nom: string): string {
  let s = nom.replace(/^lumen\//, '').replace(/^lumen-/, '').replace(/^hf\.co-/, '')
  s = s.replace(/[-_.](latest)$/i, '').replace(/[-_.](i?q\d[\w]*|bf16|f16|f32)$/i, '').replace(/[-_.]gguf([-_.]ud)?$/i, '').replace(/[-_.]gguf/gi, '')
  const morceaux = s.split(/[-_]/).filter(Boolean)
  const debut = morceaux.findIndex((m) => FAMILLES.test(m))
  const utiles = (debut > 0 ? morceaux.slice(debut) : morceaux).filter((m, i, t) => i === 0 || m.toLowerCase() !== t[i - 1].toLowerCase())
  const mots = utiles.map((m, i) => {
    if (/^[a-z]?\d+(\.\d+)?b$/i.test(m) || /^(qat|mtp|moe|it)$/i.test(m)) return m.toUpperCase()
    return i === 0 ? m.charAt(0).toUpperCase() + m.slice(1) : m
  })
  return mots.join(' ') || nom
}

export const quantDe = (nom: string, q?: string) => (q || /[-_.](i?q\d\w*)$/i.exec(nom)?.[1] || '').toUpperCase()

export function taille(octets?: number): string {
  if (!octets) return ''
  const go = octets / 1e9
  return go >= 10 ? `${Math.round(go)} Go` : go >= 1 ? `${go.toFixed(1).replace('.', ',')} Go` : `${Math.round(octets / 1e6)} Mo`
}
