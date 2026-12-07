// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { AppWindow, Check, ChevronLeft, ChevronRight, Copy, Download, ExternalLink, Eye, PenTool, RotateCw, ShieldCheck, X } from 'lucide-react'
import { useStore } from '../store'
import type { CodeFile } from '../lib/codeblocks'
import { artefactsDe, documentApercu, ressourcesExternes, trouverArtefact } from '../lib/artefacts'
import { langLabel } from '../lib/highlight'
import { useHighlight } from '../lib/useHighlight'
import { basename, downloadText } from '../lib/files'
import { formatBytes } from '../lib/format'
import { ApercuFrame, ouvrirDansUnOnglet } from './ApercuFrame'
import { PanelResizer, usePanelWidth } from './PanelResizer'
import { Button, IconButton, Tag, useCopy } from './ui'

const LINE_H = 21
const FOND_SVG = '#f4f4f6'

/** Valeur mise à jour au plus toutes les `ms` tant que `actif` (pendant l'écriture), immédiatement sinon. */
function useLimite<T>(valeur: T, ms: number, actif: boolean): T {
  const [v, setV] = useState(valeur)
  const dernier = useRef(0)
  useEffect(() => {
    if (!actif) {
      dernier.current = performance.now()
      setV(valeur)
      return
    }
    const t = setTimeout(
      () => {
        dernier.current = performance.now()
        setV(valeur)
      },
      Math.max(0, ms - (performance.now() - dernier.current)),
    )
    return () => clearTimeout(t)
  }, [valeur, ms, actif])
  return actif ? v : valeur
}

const nomFichier = (f: CodeFile, titre: string, genre: string) => {
  if (f.named) return basename(f.filename)
  const slug = titre.toLowerCase().normalize('NFD').replace(/[^\w]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'apercu'
  return `${slug}.${genre === 'svg' ? 'svg' : 'html'}`
}

/**
 * Panneau « Aperçu » : la page HTML, le composant ou le dessin SVG écrit par le modèle, rendu en direct dans un bac
 * à sable, avec son code, ses versions successives dans la conversation, copie, téléchargement et ouverture dans
 * un onglet. Redimensionnable par son bord gauche, refermable (× ou Échap).
 */
export function ArtifactPanel({ files, selectedKey }: { files: CodeFile[]; selectedKey: string }) {
  const openPanel = useStore((s) => s.openPanel)
  const [largeur, setLargeur] = usePanelWidth()
  const [mode, setMode] = useState<'apercu' | 'code'>('apercu')
  const [recharge, setRecharge] = useState(0)
  const [copied, copy] = useCopy()
  const arts = useMemo(() => artefactsDe(files), [files])
  const trouve = trouverArtefact(arts, selectedKey)
  const art = trouve?.artefact
  const version = trouve ? trouve.artefact.versions[trouve.index] : undefined
  const total = art?.versions.length ?? 0
  const derniere = art?.versions[total - 1]

  // Quand le modèle réécrit l'artefact, le panneau passe à la nouvelle version… si l'on regardait la dernière
  const precedente = useRef<{ id?: string; derniere?: string }>({})
  useEffect(() => {
    const p = precedente.current
    if (art && derniere && p.id === art.id && p.derniere && p.derniere !== derniere.key && selectedKey === p.derniere)
      openPanel({ type: 'artifact', key: derniere.key })
    precedente.current = { id: art?.id, derniere: derniere?.key }
  }, [art, derniere, selectedKey, openPanel])
  const aller = (i: number) => art && openPanel({ type: 'artifact', key: art.versions[i].key })

  const enCours = !!version && !version.complete
  const source = useMemo(
    () => (version ? documentApercu(version, files, { scripts: version.complete }) : null),
    // les fichiers voisins (CSS, JS) comptent aussi : `files` change avec eux
    [version, files],
  )
  // Pendant l'écriture, l'aperçu se met à jour par étapes (et sans les scripts, qui démarrent à la fin)
  const doc = useLimite(source?.html ?? '', 700, enCours)
  const externes = useMemo(() => (version ? ressourcesExternes(version.code) : []), [version])

  if (!art || !version || !trouve) return null
  const titre = art.titre
  const fond = art.genre === 'svg' ? FOND_SVG : '#fff'
  const nom = nomFichier(version, titre, art.genre)
  const lignes = version.code.split('\n').length

  return (
    <aside className="panel artefact-panel" style={largeur ? { width: largeur } : undefined} aria-label={`Aperçu : ${titre}`}>
      <PanelResizer onWidth={setLargeur} />
      <div className="panel-head">
        <span className={`ftile ${art.genre === 'svg' ? 'tone-violet' : 'tone-accent'}`}>
          {art.genre === 'svg' ? <PenTool size={16} strokeWidth={1.6} /> : <AppWindow size={16} strokeWidth={1.6} />}
        </span>
        <div className="panel-title">
          <span className="label ellipsis" title={titre}>
            {titre}
          </span>
          <span className="caption muted ellipsis">
            {art.genre === 'svg' ? 'Dessin SVG' : version.named ? `${langLabel(version.lang)} · ${version.filename}` : 'Page HTML'}
            {total > 1 ? ` · version ${trouve.index + 1} sur ${total}` : ''}
          </span>
        </div>
        <span className="spacer" />
        <IconButton icon={copied ? Check : Copy} label="Copier le code" onClick={() => void copy(version.code)} />
        <IconButton
          icon={Download}
          label={`Télécharger ${nom}`}
          onClick={() => downloadText(version.code, nom, art.genre === 'svg' ? 'image/svg+xml' : 'text/html')}
        />
        <IconButton icon={ExternalLink} label="Ouvrir l'aperçu dans un onglet (toujours isolé)" disabled={!source} onClick={() => source && ouvrirDansUnOnglet(source.html, titre, fond)} />
        <IconButton icon={X} label="Fermer l'aperçu (Échap)" onClick={() => openPanel(null)} />
      </div>

      <div className="panel-bar">
        <div className="segmented" role="tablist" aria-label="Affichage">
          <button type="button" role="tab" aria-selected={mode === 'apercu'} className={mode === 'apercu' ? 'is-on' : ''} onClick={() => setMode('apercu')}>
            Aperçu
          </button>
          <button type="button" role="tab" aria-selected={mode === 'code'} className={mode === 'code' ? 'is-on' : ''} onClick={() => setMode('code')}>
            Code
          </button>
        </div>
        {total > 1 && (
          <div className="versions">
            <button type="button" disabled={trouve.index <= 0} onClick={() => aller(trouve.index - 1)} aria-label="Version précédente" title="Version précédente">
              <ChevronLeft size={14} />
            </button>
            <span className="caption secondary">
              v{trouve.index + 1} / {total}
            </span>
            <button type="button" disabled={trouve.index >= total - 1} onClick={() => aller(trouve.index + 1)} aria-label="Version suivante" title="Version suivante">
              <ChevronRight size={14} />
            </button>
          </div>
        )}
        <span className="spacer" />
        {enCours ? (
          <span className="apercu-direct caption" title="L'aperçu suit l'écriture ; les scripts démarreront quand le code sera complet">
            <i /> En direct
          </span>
        ) : (
          externes.length > 0 && (
            <Tag tone="info" title={`Pas d'accès au réseau dans l'aperçu :\n${externes.slice(0, 12).join('\n')}${externes.length > 12 ? '\n…' : ''}`}>
              <ShieldCheck size={11} /> {externes.length} ressource{externes.length > 1 ? 's' : ''} externe{externes.length > 1 ? 's' : ''} bloquée{externes.length > 1 ? 's' : ''}
            </Tag>
          )
        )}
        {source?.jinja && (
          <Tag tone="violet" title="Les balises Jinja sont simulées : pas de serveur Python dans l'aperçu.">
            Jinja simulé
          </Tag>
        )}
        {mode === 'apercu' && <IconButton icon={RotateCw} label="Relancer la page" size={14} onClick={() => setRecharge((n) => n + 1)} />}
      </div>

      {mode === 'apercu' ? (
        doc ? (
          <ApercuFrame doc={doc} titre={titre} cle={version.key} fond={fond} recharge={recharge} />
        ) : (
          <div className="apercu-vide">
            <Eye size={20} className="muted" />
            <span className="caption muted">L'aperçu apparaît dès les premières balises…</span>
          </div>
        )
      ) : (
        <CodeArtefact code={version.code} lang={art.genre === 'svg' ? 'xml' : version.lang || 'html'} enCours={enCours} />
      )}

      <div className="panel-foot">
        <span className="mono-sm muted">
          {lignes} ligne{lignes > 1 ? 's' : ''} · {formatBytes(new Blob([version.code]).size)}
        </span>
        <span className="spacer" />
        <Button icon={copied ? Check : Copy} onClick={() => void copy(version.code)}>
          {copied ? 'Copié' : 'Copier'}
        </Button>
        <Button variant="primary" icon={Download} onClick={() => downloadText(version.code, nom, art.genre === 'svg' ? 'image/svg+xml' : 'text/html')}>
          Télécharger
        </Button>
      </div>
    </aside>
  )
}

/** Onglet « Code » : coloré, numéroté ; pendant l'écriture, il suit la fin du texte (sauf si l'on remonte). */
function CodeArtefact({ code, lang, enCours }: { code: string; lang: string; enCours: boolean }) {
  const html = useHighlight(code, lang, enCours)
  const ref = useRef<HTMLDivElement>(null)
  const colle = useRef(true)
  const n = code.split('\n').length
  useLayoutEffect(() => {
    const el = ref.current
    if (el && enCours && colle.current) el.scrollTop = el.scrollHeight
  }, [code, enCours])
  return (
    <div
      className="editor"
      ref={ref}
      onScroll={(e) => {
        const el = e.currentTarget
        colle.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40
      }}
    >
      <div className="editor-inner" style={{ minHeight: n * LINE_H + 32 }}>
        <pre className="gutter" aria-hidden>
          {Array.from({ length: n }, (_, i) => i + 1).join('\n')}
        </pre>
        <pre className="code">
          <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} />
        </pre>
      </div>
    </div>
  )
}
