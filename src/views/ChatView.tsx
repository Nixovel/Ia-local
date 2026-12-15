// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { Fragment, memo, startTransition, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentProps, type DragEvent, type ReactNode } from 'react'
import {
  Brain, Check, ChevronDown, ChevronRight, Code, Compass, FileCode, FileText, FolderInput, FolderKanban, Gauge, Globe, Mail, Monitor, Palette, PanelLeft,
  PanelRight, ScanLine, Settings, Share, ShieldCheck, Terminal, TriangleExclamationPoint, Upload, WifiOff, Zap,
} from 'lucide-react'
import { toast, useStore, type Attachment, type Conversation, type Message } from '../store'
import { addFiles, addScreenCapture } from '../chat'
import { canPreview, conversationFiles, type CodeFile } from '../lib/codeblocks'
import { compact, fr, momentOfDay } from '../lib/format'
import { formatCtx, prettyName, type Tone } from '../lib/models'
import { isApiModel, isPcModel } from '../lib/ollama'
import { basename, downloadText } from '../lib/files'
import { langLabel } from '../lib/highlight'
import { Composer } from '../components/Composer'
import { ModelPicker } from '../components/ModelPicker'
import { MessageView } from '../components/Message'
import { Deroule } from '../components/Deroule'
import { RobotAccueil, RobotMini, usePlaceRobot } from '../components/Robot'
import { isSvgCode } from '../components/SvgImage'
import { VoiceDock } from '../components/VoiceDock'
import { AUTHOR, REPO_URL } from '../lib/authorship'
import { useVoice } from '../voice/state'
import { pageCaptures } from '../components/ToolCall'
import { useLabScreen } from '../lib/labScreen'
import { usePanneauNavigateur } from '../lib/navigateurPanneau'
import { paresseux } from '../components/paresseux'
import type { FilePanel as FilePanelT } from '../components/FilePanel'
import type { ArtifactPanel as ArtifactPanelT } from '../components/ArtifactPanel'
import type { ImageViewer as ImageViewerT } from '../components/ImageViewer'
import { Button, IconButton, Logo, StatusDot, useClickOutside } from '../components/ui'

// Panneaux ouverts à la demande (fichiers, aperçu, images, écran du labo) : chargés à leur première ouverture
const FilePanel = paresseux<ComponentProps<typeof FilePanelT>>(() => import('../components/FilePanel'), 'FilePanel')
const ArtifactPanel = paresseux<ComponentProps<typeof ArtifactPanelT>>(() => import('../components/ArtifactPanel'), 'ArtifactPanel')
const ImageViewer = paresseux<ComponentProps<typeof ImageViewerT>>(() => import('../components/ImageViewer'), 'ImageViewer')
const LabScreen = paresseux<Record<string, never>>(() => import('../components/LabScreen'), 'LabScreen')
const NavigateurPanel = paresseux<Record<string, never>>(() => import('../components/NavigateurPanel'), 'NavigateurPanel')

const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer.types).includes('Files')

/** Même contenu (mêmes objets, dans le même ordre) : le tableau précédent est gardé, les composants ne se redessinent pas. */
const memesElements = <T,>(a: readonly T[] | undefined, b: readonly T[]) => !!a && a.length === b.length && a.every((x, i) => x === b[i])

// Images d'un message (pièces jointes, captures des pages vues par l'IA), gardées tant que le message ne change pas
const imagesParMessage = new WeakMap<Message, Attachment[]>()
const imagesDu = (m: Message) => {
  let l = imagesParMessage.get(m)
  if (!l) imagesParMessage.set(m, (l = [...(m.attachments ?? []).filter((a) => a.kind === 'image'), ...pageCaptures(m)]))
  return l
}

export function ChatView() {
  const voiceOn = useVoice((s) => s.phase !== 'off')
  const conv = useStore((s) => (s.activeId ? s.conversations[s.activeId] : undefined))
  const panel = useStore((s) => s.panel)
  const labScreenOpen = useLabScreen((s) => s.open)
  const navOpen = usePanneauNavigateur((s) => s.open)
  const selected = useStore((s) => s.selectedModel)
  const messages = conv?.messages
  const files = useMemo(() => (messages ? conversationFiles(messages) : []), [messages])
  // Images de la conversation : pièces jointes, et captures des pages vues par l'IA (web_view), agrandies d'un clic.
  // Pendant qu'une réponse s'écrit, la liste reste le même tableau tant qu'aucune image n'arrive.
  const imagesPrec = useRef<Attachment[]>([])
  const images = useMemo(() => {
    const l = messages ? messages.flatMap(imagesDu) : []
    if (memesElements(imagesPrec.current, l)) return imagesPrec.current
    imagesPrec.current = l
    return l
  }, [messages])
  const [dragging, setDragging] = useState(false)
  const depth = useRef(0)
  const empty = !conv || conv.messages.length === 0
  // Petit robot des conversations : à droite de la zone de saisie s'il y a la place, sinon dans la barre du haut
  const colonne = useRef<HTMLElement>(null)
  const placeRobot = usePlaceRobot(colonne)

  // Quand une réponse (ou tout un tour d'agent) se termine avec une page web, on ouvre directement son aperçu.
  const [autoPreviewKey, setAutoPreviewKey] = useState<string | null>(null)
  const convStreaming = useStore((s) => (s.activeId ? !!s.streaming[s.activeId] : false))
  const wasStreaming = useRef(false)
  useEffect(() => {
    const was = wasStreaming.current
    wasStreaming.current = convStreaming
    if (!was || convStreaming || !messages) return
    const last = messages[messages.length - 1]
    if (!last || last.role !== 'assistant' || last.stopped) return
    let i = messages.length - 1
    while (i >= 0 && messages[i].role === 'assistant') i--
    const turn = new Set(messages.slice(i + 1).map((m) => m.id))
    const web = files.filter(
      (f) =>
        turn.has(f.msgId) &&
        f.source !== 'upload' &&
        f.complete &&
        canPreview(f.lang, f.filename) &&
        !/^(markdown|md)$/i.test(f.lang) &&
        !/\.(md|markdown)$/i.test(f.filename) &&
        // un dessin SVG est déjà affiché comme une image dans le fil
        !isSvgCode(f.code, f.lang, f.filename),
    )
    const target =
      web.find((f) => /(^|\/)index\.html?$/i.test(f.filename)) ?? web.find((f) => /\.html?$/i.test(f.filename) || f.lang === 'html') ?? web[0]
    if (target) {
      setAutoPreviewKey(target.key)
      // La page s'ouvre dans le panneau « Aperçu » (rendu isolé, versions)
      useStore.getState().openPanel({ type: 'artifact', key: target.key })
    }
  }, [convStreaming, messages, files])

  return (
    <div
      className="chat-layout"
      onDragEnter={(e) => {
        if (!hasFiles(e)) return
        e.preventDefault()
        depth.current++
        setDragging(true)
      }}
      onDragOver={(e) => hasFiles(e) && e.preventDefault()}
      onDragLeave={() => {
        depth.current = Math.max(0, depth.current - 1)
        if (!depth.current) setDragging(false)
      }}
      onDrop={(e) => {
        if (!hasFiles(e)) return
        e.preventDefault()
        depth.current = 0
        setDragging(false)
        void addFiles(Array.from(e.dataTransfer.files))
      }}
    >
      <section className="chat-col" ref={colonne}>
        {empty ? (
          <Home />
        ) : (
          <>
            <Topbar conv={conv} files={files} images={images} robot={placeRobot === 'barre'} />
            <Thread key={conv.id} conv={conv} files={files} />
            <div className="composer-wrap">
              {placeRobot === 'cote' && <RobotMini place="cote" />}
              {voiceOn ? <VoiceDock /> : <Composer placeholder={`Répondre à ${prettyName(selected) || 'votre modèle'}…`} />}
              <PrivacyNote />
            </div>
          </>
        )}
      </section>

      <Suspense fallback={null}>
        {panel?.type === 'code' && files.length > 0 && (
          <FilePanel files={files} selectedKey={panel.key} autoPreview={panel.key === autoPreviewKey} />
        )}
        {panel?.type === 'artifact' && files.length > 0 && <ArtifactPanel files={files} selectedKey={panel.key} />}
        {panel?.type === 'image' && images.length > 0 && <ImageViewer images={images} currentId={panel.id} />}
        {navOpen && !panel && <NavigateurPanel />}
        {labScreenOpen && !panel && !navOpen && <LabScreen />}
      </Suspense>

      {dragging && (
        <div className="dropzone">
          <div className="dropzone-inner">
            <Upload size={22} />
            Déposez vos fichiers, images ou captures
          </div>
        </div>
      )}
    </div>
  )
}

/** Modèle en ligne choisi (« api/… ») : le nom de son fournisseur, sinon null. */
const fournisseurEnLigne = (s: ReturnType<typeof useStore.getState>) =>
  isApiModel(s.selectedModel) ? (s.runtime.models.find((m) => m.name === s.selectedModel)?.en_ligne?.nom ?? 'le fournisseur') : null

const PrivacyNote = memo(function PrivacyNote() {
  const web = useStore((s) => s.webSearch)
  const surPc = useStore((s) => isPcModel(s.selectedModel))
  const enLigne = useStore(fournisseurEnLigne)
  return (
    <div className="footnote">
      {web || enLigne ? <Globe size={12} strokeWidth={1.6} /> : <ShieldCheck size={12} strokeWidth={1.6} />}
      {enLigne
        ? `Modèle en ligne chez ${enLigne} — vos messages, images et résultats d’outils lui sont envoyés, et il les facture. Les actions (Agent, fichiers, labos) restent sur cet ordinateur.`
        : surPc
        ? `Modèle de votre PC distant — vos messages ne vont qu’à lui (connexion chiffrée, certificat épinglé)${web ? ' ; les recherches web passent par Internet' : ''}.`
        : web
          ? 'Modèles 100 % locaux — seules les recherches web et la météo demandées par le modèle passent par Internet.'
          : 'Exécution 100 % locale — aucune donnée ne quitte cette machine.'}
    </div>
  )
})

function OfflineBanner() {
  const runtime = useStore((s) => s.runtime)
  if (runtime.connected !== false) return null
  return (
    <div className="banner-offline">
      <TriangleExclamationPoint size={16} />
      <span>
        Le moteur de Lumen ne répond pas. Relancez Lumen (<code className="inline-code">lumen</code> ou <code className="inline-code">npm run dev</code>) puis réessayez.
      </span>
      <span className="spacer" />
      <Button small variant="secondary" onClick={() => void useStore.getState().refreshRuntime(true)}>
        Réessayer
      </Button>
    </div>
  )
}

/** Statistiques de la dernière réponse (le même objet tant qu'aucune réponse ne finit). */
function statsDe(c: Conversation) {
  for (let i = c.messages.length - 1; i >= 0; i--) {
    const m = c.messages[i]
    if (m.role === 'assistant' && m.stats) return m.stats
  }
  return undefined
}

// Pendant qu'une réponse s'écrit, la barre du haut ne se redessine que si ce qu'elle montre change
const Topbar = memo(function Topbar({ conv, files, images, robot }: { conv: Conversation; files: CodeFile[]; images: Attachment[]; robot: boolean }) {
  const sidebarOpen = useStore((s) => s.sidebarOpen)
  const panel = useStore((s) => s.panel)
  const labMode = useStore((s) => s.labMode)
  const webSearch = useStore((s) => s.webSearch)
  const navOpen = usePanneauNavigateur((s) => s.open) && !panel
  const screenOpen = useLabScreen((s) => s.open) && !panel && !navOpen
  const numCtx = useStore((s) => s.settingsFor(conv.model).num_ctx)
  const project = useStore((s) => (conv.projectId ? s.projects[conv.projectId] : undefined))
  const { toggleSidebar, openPanel, updateConversation } = useStore.getState()
  const [editing, setEditing] = useState(false)
  const last = statsDe(conv)

  const exportMd = () => {
    const c = useStore.getState().conversations[conv.id] ?? conv
    const md = [`# ${c.title}`, '']
    for (const m of c.messages) {
      if (m.relance) continue // relance cachée de Lumen : pas un message de l'utilisateur
      md.push(m.role === 'user' ? '### Vous' : `### ${prettyName(m.model ?? conv.model)}`, '')
      for (const a of m.attachments ?? []) md.push(`> Pièce jointe : ${a.name}`)
      md.push(m.content, '')
    }
    const slug = c.title.toLowerCase().normalize('NFD').replace(/[^\w]+/g, '-').replace(/^-|-$/g, '') || 'conversation'
    downloadText(md.join('\n'), `${slug}.md`, 'text/markdown')
  }

  const togglePanel = () => {
    if (panel) openPanel(null)
    else if (files.length) openPanel({ type: 'code', key: files[files.length - 1].key })
    else if (images.length) openPanel({ type: 'image', id: images[images.length - 1].id })
  }

  return (
    <header className="topbar">
      {!sidebarOpen && <IconButton icon={PanelLeft} label="Afficher la barre latérale" onClick={toggleSidebar} />}
      {project && (
        <>
          <button type="button" className="topbar-project" onClick={() => useStore.getState().openProject(project.id)} title="Ouvrir le projet : consignes, documents et conversations">
            <FolderKanban size={14} strokeWidth={1.6} />
            <span className="ellipsis">{project.name}</span>
          </button>
          <ChevronRight size={14} className="muted topbar-sep" />
        </>
      )}
      {editing ? (
        <input
          className="input topbar-input"
          autoFocus
          defaultValue={conv.title}
          onBlur={(e) => {
            if (e.target.value.trim()) updateConversation(conv.id, { title: e.target.value.trim() })
            setEditing(false)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
            if (e.key === 'Escape') setEditing(false)
          }}
        />
      ) : (
        <button type="button" className="topbar-title" onClick={() => setEditing(true)} title="Renommer">
          <span className="ellipsis">{conv.title}</span>
          <ChevronDown size={14} className="muted" />
        </button>
      )}
      <span className="spacer" />
      {robot && <RobotMini place="barre" />}
      {last && last.tps > 0 && (
        <span className="pill" title="Vitesse de la dernière réponse">
          <Zap size={12} className="accent" />
          {fr(last.tps, 0)} tok/s
        </span>
      )}
      {last && (
        <span className="pill" title="Contexte utilisé par le dernier échange">
          <Gauge size={12} className="muted" />
          {compact(last.promptCount + last.evalCount)} / {formatCtx(last.ctx ?? numCtx)} ctx
        </span>
      )}
      <ProjectMenu conv={conv} />
      <IconButton icon={Share} label="Exporter la conversation (.md)" onClick={exportMd} />
      {(labMode || screenOpen) && (
        <IconButton
          icon={Monitor}
          label="Écran du labo en direct (Windows, Linux, Android) : voir et piloter ce que fait le modèle"
          active={screenOpen}
          onClick={() => {
            if (screenOpen) return useLabScreen.getState().close()
            usePanneauNavigateur.setState({ open: false })
            useLabScreen.getState().show()
          }}
        />
      )}
      {(webSearch || navOpen) && (
        <IconButton
          icon={Compass}
          label="Navigateur de l’IA en direct : voir ce qu’elle fait sur un site, et prendre la main"
          active={navOpen}
          onClick={() => (navOpen ? usePanneauNavigateur.getState().close() : usePanneauNavigateur.getState().show())}
        />
      )}
      <IconButton
        icon={PanelRight}
        label={files.length || images.length ? 'Fichiers et images de la conversation' : 'Aucun fichier pour le moment'}
        active={!!panel}
        disabled={!files.length && !images.length}
        onClick={togglePanel}
      />
    </header>
  )
}, (a, b) =>
  a.robot === b.robot && a.images === b.images && a.files.length === b.files.length && a.files.at(-1)?.key === b.files.at(-1)?.key &&
  a.conv.id === b.conv.id && a.conv.title === b.conv.title && a.conv.projectId === b.conv.projectId && a.conv.model === b.conv.model &&
  statsDe(a.conv) === statsDe(b.conv))

/** Ranger la conversation dans un projet (ses consignes et ses documents vont alors au modèle), ou l'en retirer. */
function ProjectMenu({ conv }: { conv: Conversation }) {
  const projects = useStore((s) => s.projects)
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useClickOutside(ref, () => setOpen(false), open)
  const list = Object.values(projects).sort((a, b) => b.updatedAt - a.updatedAt)

  const move = (projectId?: string) => {
    setOpen(false)
    if (projectId === conv.projectId) return
    const name = conv.projectId ? projects[conv.projectId]?.name : undefined
    useStore.getState().updateConversation(conv.id, { projectId })
    toast(projectId ? `Conversation rangée dans « ${projects[projectId].name} »` : `Conversation retirée du projet${name ? ` « ${name} »` : ''}`, 'success')
  }

  return (
    <div className="picker-anchor" ref={ref}>
      <IconButton icon={FolderInput} label={conv.projectId ? 'Changer de projet' : 'Ranger dans un projet'} active={open} onClick={() => setOpen((v) => !v)} />
      {open && (
        <div className="popover down proj-menu">
          <div className="mp-group overline">Ranger dans un projet</div>
          <div className="mp-list">
            {list.length === 0 && <p className="mp-empty">Aucun projet pour l'instant.</p>}
            {list.map((p) => (
              <button type="button" key={p.id} className={`mp-row${conv.projectId === p.id ? ' is-selected' : ''}`} onClick={() => move(p.id)}>
                <FolderKanban size={14} strokeWidth={1.6} className="muted" />
                <span className="mp-text">
                  <span className="label-sm ellipsis">{p.name}</span>
                </span>
                {conv.projectId === p.id && <Check size={14} className="accent" />}
              </button>
            ))}
          </div>
          <div className="mp-foot">
            {conv.projectId ? (
              <button type="button" className="link-btn" onClick={() => move(undefined)}>
                Retirer du projet
              </button>
            ) : null}
            <span className="spacer" />
            <button
              type="button"
              className="link-btn"
              onClick={() => {
                setOpen(false)
                useStore.getState().setView('projects')
              }}
            >
              Gérer les projets <ChevronRight size={12} />
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

/** Un vrai message de l'utilisateur (pas écrit pendant le travail, pas une relance cachée de Lumen) : il ouvre un tour. */
const ouvreTour = (m: Message) => m.role === 'user' && !m.midTurn && !m.relance

/**
 * Les tours de la conversation, en une seule passe : pour chaque message de l'utilisateur qui ouvre un tour où l'IA s'est
 * servie d'outils, ses étapes (vue d'ensemble, components/Deroule.tsx) ; et le dernier tour (seul à pouvoir être en cours).
 */
function decouperTours(messages: Message[]) {
  const etapes = new Map<number, Message[]>()
  let dernier = -1
  for (let i = 0; i < messages.length; i++) {
    if (!ouvreTour(messages[i])) continue
    dernier = i
    const l: Message[] = []
    let outils = false
    for (let j = i + 1; j < messages.length; j++) {
      const m = messages[j]
      if (m.role === 'user') {
        if (m.midTurn || m.relance) continue
        break
      }
      l.push(m)
      outils ||= !!m.toolCalls?.length
    }
    if (outils) etapes.set(i, l)
  }
  return { etapes, dernier }
}

/** Messages dessinés tout de suite à l'ouverture d'une conversation ; les plus anciens suivent par lots, sans bloquer. */
const PREMIERS = 16
const PAR_LOT = 40
/** Début du tour qui contient le message `i` (un tour n'est jamais coupé : sa vue d'ensemble est sous la demande). */
const debutDuTour = (messages: Message[], i: number) => {
  let k = Math.max(0, Math.min(i, messages.length - 1))
  while (k > 0 && !ouvreTour(messages[k])) k--
  return k
}
const ancrageNatif = typeof CSS !== 'undefined' && CSS.supports?.('overflow-anchor', 'auto')

function Thread({ conv, files }: { conv: Conversation; files: CodeFile[] }) {
  const enCours = useStore((s) => !!s.streaming[conv.id])
  const ref = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  const messages = conv.messages
  // Fichiers par message : le même tableau d'une image à l'autre pour un message inchangé (MessageView ne se redessine pas)
  const parMsgPrec = useRef(new Map<string, CodeFile[]>())
  const byMsg = useMemo(() => {
    const map = new Map<string, CodeFile[]>()
    for (const f of files) {
      const l = map.get(f.msgId)
      if (l) l.push(f)
      else map.set(f.msgId, [f])
    }
    for (const [id, l] of map) {
      const avant = parMsgPrec.current.get(id)
      if (memesElements(avant, l)) map.set(id, avant!)
    }
    parMsgPrec.current = map
    return map
  }, [files])
  const tours = useMemo(() => decouperTours(messages), [messages])

  // Rendu progressif : une longue conversation s'ouvre sur ses derniers messages, les plus anciens arrivent par lots
  // pendant que la page est libre (transition : une frappe ou un défilement passe avant). La conversation est montée
  // à neuf à chaque changement (key), donc ce début ne vaut que pour elle.
  const [debut, setDebut] = useState(() => debutDuTour(messages, messages.length - PREMIERS))
  const premier = Math.min(debut, debutDuTour(messages, messages.length - 1))
  const hauteurAvant = useRef(0)
  const messagesRef = useRef(messages)
  messagesRef.current = messages
  useEffect(() => {
    if (premier <= 0) return
    const suite = () => {
      hauteurAvant.current = ref.current?.scrollHeight ?? 0
      startTransition(() => setDebut((d) => debutDuTour(messagesRef.current, Math.min(d, premier) - PAR_LOT)))
    }
    if (typeof requestIdleCallback === 'function') {
      const id = requestIdleCallback(suite, { timeout: 250 })
      return () => cancelIdleCallback(id)
    }
    const t = setTimeout(suite, 30)
    return () => clearTimeout(t)
  }, [premier])
  // Sans ancrage du défilement par le navigateur (Safari) : la lecture ne saute pas quand des messages arrivent au-dessus
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || ancrageNatif || stick.current || !hauteurAvant.current) return
    el.scrollTop += el.scrollHeight - hauteurAvant.current
    hauteurAvant.current = 0
  }, [premier])

  useLayoutEffect(() => {
    stick.current = true
    const el = ref.current
    if (el) el.scrollTop = el.scrollHeight
  }, [conv.id])

  useEffect(() => {
    const el = ref.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [conv.messages])

  // Le texte s'écrit image par image : on suit la hauteur réelle du fil, pas seulement les nouveaux tokens.
  const innerRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = ref.current
    const inner = innerRef.current
    if (!el || !inner || typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(() => {
      if (stick.current) el.scrollTop = el.scrollHeight
    })
    ro.observe(inner)
    return () => ro.disconnect()
  }, [])

  const rendus: ReactNode[] = []
  for (let i = premier; i < messages.length; i++) {
    const m = messages[i]
    // Sous un message qui a fait travailler l'IA avec des outils : la vue d'ensemble animée du tour
    const etapes = tours.etapes.get(i)
    rendus.push(
      <Fragment key={m.id}>
        <MessageView msg={m} convId={conv.id} files={byMsg.get(m.id)} isLast={i === messages.length - 1} />
        {etapes && <Deroule demande={m} etapes={etapes} enCours={enCours && i >= tours.dernier} />}
      </Fragment>,
    )
  }

  return (
    <div
      className="thread"
      ref={ref}
      onScroll={(e) => {
        const el = e.currentTarget
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 90
      }}
    >
      <div className="thread-inner" ref={innerRef}>
        <OfflineBanner />
        {rendus}
      </div>
    </div>
  )
}

const SUGGESTIONS: { icon: typeof Code; tone: Tone; label: string; prompt?: string; action?: 'capture' | 'file' }[] = [
  { icon: Code, tone: 'info', label: 'Écrire du code', prompt: 'Écris un script Python qui ' },
  { icon: Mail, tone: 'success', label: 'Rédiger un mail', prompt: 'Rédige un mail professionnel et courtois pour ' },
  { icon: Palette, tone: 'violet', label: 'Créer une image', prompt: 'Dessine-moi ' },
  { icon: ScanLine, tone: 'violet', label: 'Analyser une capture', action: 'capture', prompt: "Que vois-tu sur cette capture ? Repère les problèmes éventuels." },
  { icon: FileText, tone: 'accent', label: 'Résumer un fichier', action: 'file', prompt: 'Résume ce fichier en 5 points clés.' },
  { icon: Terminal, tone: 'danger', label: 'Déboguer une erreur', prompt: 'Voici une erreur. Explique la cause et propose un correctif :\n\n' },
  { icon: Brain, tone: 'info', label: 'Raisonner pas à pas', prompt: 'Réfléchis étape par étape : ' },
]

function Home() {
  const voiceOn = useVoice((s) => s.phase !== 'off')
  const webSearch = useStore((s) => s.webSearch)
  const selected = useStore((s) => s.selectedModel)
  const enLigne = useStore(fournisseurEnLigne)
  // Le robot 3D tient la zone de saisie ; sans WebGL, l'accueil garde son logo et son titre
  const blocSaisie = useRef<HTMLDivElement>(null)
  const [robotOk, setRobotOk] = useState(true)
  const sansRobot = useCallback(() => setRobotOk(false), [])
  const sidebarOpen = useStore((s) => s.sidebarOpen)
  const running = useStore((s) => s.runtime.running)
  const connected = useStore((s) => s.runtime.connected)
  const conversations = useStore((s) => s.conversations)
  const order = useStore((s) => s.order)
  const { setDraft, focusComposer, toggleSidebar, setSettingsOpen, openConversation, openPanel } = useStore.getState()
  const [picker, setPicker] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  const loaded = running.find((r) => r.name === selected)

  const recents = useMemo(() => {
    const out: { key: string; convId: string; name: string; meta: string; image?: string; open: () => void }[] = []
    for (const id of order) {
      const c = conversations[id]
      if (!c) continue
      for (const m of [...c.messages].reverse()) {
        for (const a of m.attachments ?? []) {
          if (a.kind === 'image')
            out.push({ key: a.id, convId: id, name: a.name, meta: `Image${a.width ? ` · ${a.width}×${a.height}` : ''}`, image: a.dataUrl, open: () => openPanel({ type: 'image', id: a.id }) })
        }
      }
      for (const f of conversationFiles(c.messages).filter((f) => f.named).reverse())
        out.push({ key: f.key, convId: id, name: basename(f.filename), meta: `${langLabel(f.lang)} · ${c.title}`, open: () => openPanel({ type: 'code', key: f.key }) })
      if (out.length >= 3) break
    }
    return out.slice(0, 3)
  }, [order, conversations, openPanel])

  return (
    <div className="home">
      <div className="home-top">
        {!sidebarOpen && <IconButton icon={PanelLeft} label="Afficher la barre latérale" onClick={toggleSidebar} />}
        <div className="picker-anchor">
          <button
            type="button"
            className={`model-select${picker ? ' is-open' : ''}`}
            onMouseDown={(e) => e.stopPropagation()}
            onClick={() => setPicker((v) => !v)}
          >
            <StatusDot tone={loaded ? 'success' : 'neutral'} />
            <span className="ellipsis">{selected ? prettyName(selected) : 'Choisir un modèle'}</span>
            <ChevronDown size={14} className="muted" />
          </button>
          {picker && <ModelPicker placement="down" onClose={() => setPicker(false)} />}
        </div>
        <span className="spacer" />
        {enLigne ? (
          <span className="pill pill-info" title={`Ce modèle tourne chez ${enLigne} : vos messages lui sont envoyés, et il les facture.`}>
            <Globe size={12} />
            En ligne · {enLigne}
          </span>
        ) : webSearch ? (
          <button type="button" className="pill pill-info" onClick={() => useStore.getState().setWebSearch(false)} title="Recherche Internet activée — cliquer pour repasser hors ligne">
            <Globe size={12} />
            Recherche web
          </button>
        ) : (
          <span className="pill pill-success">
            <WifiOff size={12} />
            Mode hors ligne
          </span>
        )}
        <IconButton icon={Settings} label="Réglages" onClick={() => setSettingsOpen(true)} />
      </div>

      <div className="home-center">
        <div className="halo" />
        <div className="home-inner">
          {robotOk ? (
            <RobotAccueil bloc={blocSaisie} surEchec={sansRobot} />
          ) : (
            <>
              <Logo size={48} glow />
              <h1 className="display">
                Que construit-on <em>{momentOfDay()}</em> ?
              </h1>
            </>
          )}
          <p className={`lead${robotOk ? ' lead-sous' : ''}`}>
            {enLigne
              ? `Ce modèle tourne chez ${enLigne} : vos messages, images et résultats d’outils lui sont envoyés, et il les facture.`
              : isPcModel(selected)
                ? 'Ce modèle tourne sur votre PC distant : vos messages ne vont qu’à lui, chiffrés.'
                : 'Vos modèles tournent sur cette machine. Rien ne sort, tout reste rapide.'}
          </p>
          {connected === false && (
            <div className="home-banner" style={robotOk ? { order: -1 } : undefined}>
              <OfflineBanner />
            </div>
          )}
          {/* Avec le robot : il est en tête, la zone de saisie juste sous ses mains, la phrase et la suite dessous */}
          <div className="home-composer" ref={blocSaisie} style={robotOk ? { order: -1 } : undefined}>
            {voiceOn ? <VoiceDock /> : <Composer placeholder="Décrivez une tâche, collez du code ou glissez une capture d'écran…" autoFocus />}
          </div>
          <div className="chips">
            {SUGGESTIONS.map((s) => (
              <button
                type="button"
                key={s.label}
                className={`chip tone-${s.tone}`}
                onClick={() => {
                  if (s.prompt) setDraft({ text: s.prompt })
                  if (s.action === 'capture') void addScreenCapture()
                  else if (s.action === 'file') fileRef.current?.click()
                  else focusComposer()
                }}
              >
                <s.icon size={14} strokeWidth={1.6} />
                {s.label}
              </button>
            ))}
          </div>

          {recents.length > 0 && (
            <div className="recents">
              <div className="recents-head">
                <span className="overline">Fichiers & captures récents</span>
                <span className="spacer" />
                <button type="button" className="link-btn" onClick={() => useStore.getState().setView('library')}>
                  Tout voir <ChevronRight size={12} />
                </button>
              </div>
              <div className="recents-row">
                {recents.map((r) => (
                  <button
                    type="button"
                    key={r.key}
                    className="recent"
                    onClick={() => {
                      openConversation(r.convId)
                      r.open()
                    }}
                  >
                    {r.image ? (
                      <img src={r.image} alt="" className="recent-thumb" />
                    ) : (
                      <span className="ftile tone-info">
                        <FileCode size={16} strokeWidth={1.5} />
                      </span>
                    )}
                    <span className="recent-text">
                      <span className="label-sm ellipsis">{r.name}</span>
                      <span className="caption muted ellipsis">{r.meta}</span>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="home-foot">
        {webSearch || enLigne ? <Globe size={12} strokeWidth={1.6} /> : <ShieldCheck size={12} strokeWidth={1.6} />}
        {enLigne
          ? `Modèle en ligne · ${enLigne}`
          : isPcModel(selected)
            ? `Modèle du PC distant${webSearch ? ' · recherche web activée' : ''}`
            : webSearch
              ? 'Modèles locaux · recherche web activée'
              : 'Lumen fonctionne sans Internet'}
        {selected ? ` · ${prettyName(selected)}${loaded ? ' en mémoire' : ''}` : ''}
        <span className="home-credit">
          ·{' '}
          <a href={REPO_URL} target="_blank" rel="noreferrer noopener">
            par {AUTHOR}
          </a>
        </span>
      </div>

      <input
        ref={fileRef}
        type="file"
        multiple
        hidden
        onChange={(e) => {
          const list = Array.from(e.target.files ?? [])
          e.target.value = ''
          if (list.length) void addFiles(list).then(focusComposer)
        }}
      />
    </div>
  )
}
