// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { createContext, memo, useContext, useMemo, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { normCode, parseInfo, type CodeFile } from '../lib/codeblocks'
import { convertirMaths, MARQUE_MATH, MARQUE_MATH_BLOC } from '../lib/maths'
import { stabiliserFlux } from '../lib/flux'
import { decouperBlocs } from '../lib/blocs'
import { CodeBlock } from './CodeBlock'
import { Formule } from './Formule'
import { Tableau } from './Tableau'
import { isSvgCode, SvgImage } from './SvgImage'

type HastNode = {
  type: string
  tagName?: string
  value?: string
  properties?: Record<string, unknown>
  children?: HastNode[]
  data?: { meta?: string | null }
}

const textOf = (n: HastNode): string => (n.type === 'text' ? (n.value ?? '') : (n.children ?? []).map(textOf).join(''))

// Les fichiers extraits du message passent par un contexte : les composants ci-dessous gardent ainsi
// une identité stable. (Recréés à chaque rendu, React démonterait et remonterait chaque bloc de code
// à chaque image du streaming, ce qui relançait son animation en boucle.)
const FilesContext = createContext<CodeFile[] | undefined>(undefined)
const StreamingContext = createContext(false)

function Pre({ node }: { node?: unknown }) {
  const files = useContext(FilesContext)
  const streaming = useContext(StreamingContext)
  const n = node as HastNode | undefined
  const codeEl = n?.children?.find((c) => c.type === 'element' && c.tagName === 'code')
  if (!codeEl) return <pre>{n ? textOf(n) : null}</pre>
  const classes = (codeEl.properties?.className as string[] | undefined) ?? []
  const langClass = classes.find((c) => c.startsWith('language-'))
  const meta = codeEl.data?.meta ?? ''
  const info = `${langClass ? langClass.slice(9) : ''} ${meta}`
  const code = normCode(textOf(codeEl))
  // Bloc de formule ($$…$$, \[…\], ```math) : rendu en MathML
  if (parseInfo(info).lang === 'math') return <Formule tex={code} bloc partiel={/\bpartiel\b/.test(meta)} />
  // Bloc complet : même code. Bloc en cours d'écriture : son code est le début du fichier.
  const file = files?.find((f) => f.code === code) ?? (code ? files?.find((f) => f.code.startsWith(code)) : undefined)
  const lang = file?.lang || parseInfo(info).lang
  // Un dessin SVG s'affiche comme une image (qui se construit pendant l'écriture), son code reste accessible
  if (isSvgCode(code, parseInfo(info).lang || lang, file?.filename)) return <SvgImage code={code} file={file} streaming={streaming} />
  const enCours = streaming && (!file || !file.complete || code.length < file.code.length)
  return <CodeBlock code={code} lang={lang} file={file} enCours={enCours} />
}

/** Code en ligne, ou formule marquée par src/lib/maths.ts. */
function Code({ children, className }: { children?: ReactNode; className?: string }) {
  const t = typeof children === 'string' ? children : Array.isArray(children) && children.length === 1 && typeof children[0] === 'string' ? children[0] : null
  if (t && t[0] === MARQUE_MATH) return <Formule tex={t.slice(1)} bloc={false} />
  if (t && t[0] === MARQUE_MATH_BLOC) return <Formule tex={t.slice(1)} bloc />
  return <code className={`inline-code ${className ?? ''}`}>{children}</code>
}

function Table({ node, children }: { node?: unknown; children?: ReactNode }) {
  const streaming = useContext(StreamingContext)
  return (
    <Tableau node={node} enCours={streaming}>
      {children}
    </Tableau>
  )
}

const COMPONENTS: Components = {
  pre: Pre,
  code: Code,
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noreferrer noopener">
      {children}
    </a>
  ),
  table: Table,
}

const REMARK = [remarkGfm]

/**
 * Réponse en Markdown. Découpée en blocs de premier niveau (lib/blocs.ts), analysés et dessinés chacun à part : pendant
 * qu'une réponse s'écrit, seul le dernier bloc est relu à chaque image (les blocs finis ne bougent plus, même dans une
 * réponse de plusieurs milliers de mots) ; seul lui est « en cours » (code qui s'écrit, tableau pas encore triable). Le
 * rendu est le même qu'en un seul morceau : les blocs sont des frères directs dans .md.
 */
export const Markdown = memo(function Markdown({ content, files, streaming }: { content: string; files?: CodeFile[]; streaming?: boolean }) {
  // Formules repérées ; pendant l'écriture, la dernière ligne incomplète est retouchée pour ne pas clignoter
  const texte = useMemo(() => (streaming ? convertirMaths(stabiliserFlux(content), true) : convertirMaths(content)), [content, streaming])
  const blocs = useMemo(() => decouperBlocs(texte, streaming), [texte, streaming])
  return (
    <FilesContext.Provider value={files}>
      <div className={`md${streaming ? ' is-streaming' : ''}`}>
        {blocs.map((b, i) => (
          <Bloc key={i} texte={b} streaming={!!streaming && i === blocs.length - 1} />
        ))}
      </div>
    </FilesContext.Provider>
  )
})

const Bloc = memo(function Bloc({ texte, streaming }: { texte: string; streaming: boolean }) {
  return (
    <StreamingContext.Provider value={streaming}>
      <ReactMarkdown remarkPlugins={REMARK} components={COMPONENTS}>
        {texte}
      </ReactMarkdown>
    </StreamingContext.Provider>
  )
})
