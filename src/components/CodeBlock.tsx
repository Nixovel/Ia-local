// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { memo, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Check, ChevronsDownUp, ChevronsUpDown, Copy, Download, FileCode, Maximize2, Play, Workflow } from 'lucide-react'
import { useStore } from '../store'
import { langLabel } from '../lib/highlight'
import { useHighlightParts } from '../lib/useHighlight'
import { basename, downloadText } from '../lib/files'
import { genreArtefact } from '../lib/artefacts'
import type { CodeFile } from '../lib/codeblocks'
import { Button, IconButton, Tag, useCopy } from './ui'

/** Au-delà, le bloc est replié (même hauteur pendant et après l'écriture : rien ne saute à la fin). */
const LIGNES_VISIBLES = 24
/** Numéros de ligne à partir de cette longueur (inutiles sur une commande de deux lignes). */
const SEUIL_NUMEROS = 10

/**
 * Bloc de code d'une réponse : langage, copie, téléchargement, panneau, « Aperçu » pour une page HTML ou un SVG.
 * Pendant l'écriture (`enCours`), un long bloc garde sa hauteur et suit la fin du code ; une fois fini, il se replie
 * sur son début avec « Afficher les N lignes ».
 */
export const CodeBlock = memo(function CodeBlock({ code, lang, file, enCours = false }: { code: string; lang: string; file?: CodeFile; enCours?: boolean }) {
  const [copied, copy] = useCopy()
  const { avant, ligne, coupe } = useHighlightParts(code, lang, enCours)
  const lineCount = code.split('\n').length
  const gutter = useMemo(() => Array.from({ length: lineCount }, (_, i) => i + 1).join('\n'), [lineCount])
  const openPanel = useStore((s) => s.openPanel)
  const active = useStore((s) => !!file && (s.panel?.type === 'code' || s.panel?.type === 'artifact') && s.panel.key === file.key)
  const apercuOuvert = useStore((s) => !!file && s.panel?.type === 'artifact' && s.panel.key === file.key)
  const name = file?.named ? file.filename : null
  const downloadName = basename(file?.filename ?? `extrait.${lang || 'txt'}`)
  const artefact = file && file.source !== 'upload' ? genreArtefact(file) : null
  const mermaid = lang.toLowerCase() === 'mermaid'

  const long = lineCount > LIGNES_VISIBLES
  const [deplie, setDeplie] = useState(false)
  const corps = useRef<HTMLDivElement>(null)
  const colle = useRef(true)
  useLayoutEffect(() => {
    const el = corps.current
    if (!el || !long || deplie) return
    if (enCours) {
      if (colle.current) el.scrollTop = el.scrollHeight
    } else el.scrollTop = 0
  }, [code, enCours, long, deplie])

  const etat = long && !deplie ? (enCours ? ' is-suivi' : ' is-replie') : ''

  return (
    <div className={`codeblock${active ? ' is-active' : ''}`}>
      <div className="codeblock-head">
        {mermaid ? <Workflow size={14} strokeWidth={1.5} className="muted" /> : <FileCode size={14} strokeWidth={1.5} className="muted" />}
        {name && <span className="mono-sm secondary ellipsis">{name}</span>}
        <Tag>{langLabel(lang)}</Tag>
        <span className="spacer" />
        {artefact && file && (
          <Button
            variant="ghost"
            small
            icon={Play}
            className={`codeblock-apercu${apercuOuvert ? ' is-on' : ''}`}
            title={artefact === 'svg' ? 'Voir le dessin dans le panneau d’aperçu' : 'Voir la page en direct dans le panneau d’aperçu (isolée : ni réseau, ni accès à Lumen)'}
            onClick={() => openPanel(apercuOuvert ? null : { type: 'artifact', key: file.key })}
          >
            Aperçu
          </Button>
        )}
        <Button variant="ghost" small icon={copied ? Check : Copy} className={copied ? 'is-success' : ''} onClick={() => void copy(code)}>
          {copied ? 'Copié' : 'Copier'}
        </Button>
        <Button variant="ghost" small icon={Download} onClick={() => downloadText(code, downloadName)}>
          Télécharger
        </Button>
        {file && <IconButton icon={Maximize2} label="Ouvrir dans le panneau des fichiers" onClick={() => openPanel({ type: 'code', key: file.key })} />}
      </div>
      <div
        className={`codeblock-body${lineCount >= SEUIL_NUMEROS ? ' has-gutter' : ''}${etat}`}
        ref={corps}
        onScroll={(e) => {
          const el = e.currentTarget
          colle.current = el.scrollHeight - el.scrollTop - el.clientHeight < 30
        }}
      >
        <pre className="gutter" aria-hidden>
          {gutter}
        </pre>
        <pre className="code">
          {/* Pendant l'écriture : les lignes finies d'un côté, la ligne en cours de l'autre (seule réécrite à chaque image) */}
          <code className="hljs">
            <span dangerouslySetInnerHTML={{ __html: avant }} />
            {ligne !== null && (
              <>
                {coupe ? '\n' : ''}
                <span dangerouslySetInnerHTML={{ __html: ligne }} />
              </>
            )}
          </code>
        </pre>
      </div>
      {long && (
        <button
          type="button"
          className="codeblock-more"
          disabled={enCours}
          aria-expanded={deplie}
          onClick={() => {
            setDeplie((v) => !v)
            if (deplie) requestAnimationFrame(() => corps.current?.parentElement?.scrollIntoView({ block: 'nearest' }))
          }}
        >
          {enCours ? (
            <>
              <span className="codeblock-ecrit" /> Écriture… {lineCount} lignes
            </>
          ) : deplie ? (
            <>
              <ChevronsDownUp size={13} /> Replier
            </>
          ) : (
            <>
              <ChevronsUpDown size={13} /> Afficher les {lineCount} lignes
            </>
          )}
        </button>
      )}
      {mermaid && (
        <div className="codeblock-note caption">
          Diagramme Mermaid affiché en code : Lumen n’embarque pas de moteur de diagrammes. Collez-le dans un éditeur Mermaid pour le dessiner.
        </div>
      )}
    </div>
  )
})
