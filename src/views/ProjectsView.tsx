// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Projets : des espaces qui regroupent des conversations, avec des consignes et des documents (connaissances) que le
 * modèle reçoit dans chaque conversation du projet (chat.ts → projectPrompt). Liste des projets, création, et page
 * d'un projet : démarrer une conversation, ses conversations, ses consignes et ses documents.
 */
import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import { BookOpen, ChevronLeft, FileText, FolderKanban, FolderPlus, MessageSquare, PanelLeft, Plus, Search, Trash, Upload, X } from 'lucide-react'
import { toast, useStore, type Conversation, type Project } from '../store'
import { filesToAttachments, textTokens } from '../chat'
import { compact, formatBytes } from '../lib/format'
import { formatCtx, prettyName } from '../lib/models'
import { Composer } from '../components/Composer'
import { Button, IconButton, Meter, useArmed } from '../components/ui'

/** Les documents au-delà de cette part de la mémoire du modèle ne sont lus qu'en partie (voir projectPrompt). */
const DOCS_SHARE = 0.4

const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer.types).includes('Files')
const plural = (n: number, word: string) => `${n} ${word}${n > 1 ? 's' : ''}`

/** « aujourd'hui », « hier », « le 28 nov. » */
function quand(ts: number): string {
  const d = new Date(ts)
  const today = new Date()
  today.setHours(0, 0, 0, 0)
  const diff = Math.round((today.getTime() - new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()) / 86_400_000)
  if (diff <= 0) return "aujourd'hui"
  if (diff === 1) return 'hier'
  return `le ${d.toLocaleDateString('fr-FR', { day: 'numeric', month: 'short', ...(d.getFullYear() !== today.getFullYear() ? { year: 'numeric' } : {}) })}`
}

function useProjectConversations(projectId: string | null): Conversation[] {
  const conversations = useStore((s) => s.conversations)
  return useMemo(
    () =>
      Object.values(conversations)
        .filter((c) => c.projectId && (projectId === null || c.projectId === projectId) && c.messages.length > 0)
        .sort((a, b) => b.updatedAt - a.updatedAt),
    [conversations, projectId],
  )
}

export function ProjectsView() {
  const view = useStore((s) => s.view)
  const project = useStore((s) => (s.activeProjectId ? s.projects[s.activeProjectId] : undefined))
  return view === 'project' && project ? <ProjectPage key={project.id} project={project} /> : <ProjectList />
}

function SidebarToggle() {
  const sidebarOpen = useStore((s) => s.sidebarOpen)
  return sidebarOpen ? null : <IconButton icon={PanelLeft} label="Afficher la barre latérale" onClick={() => useStore.getState().toggleSidebar()} />
}

// ---------- Liste ----------
function ProjectList() {
  const projects = useStore((s) => s.projects)
  const convs = useProjectConversations(null)
  const [q, setQ] = useState('')
  const [creating, setCreating] = useState(false)
  const { openProject } = useStore.getState()

  const counts = useMemo(() => {
    const m = new Map<string, number>()
    for (const c of convs) m.set(c.projectId!, (m.get(c.projectId!) ?? 0) + 1)
    return m
  }, [convs])

  const query = q.trim().toLowerCase()
  const list = Object.values(projects)
    .filter((p) => !query || p.name.toLowerCase().includes(query) || p.description.toLowerCase().includes(query))
    .sort((a, b) => b.updatedAt - a.updatedAt)
  const total = Object.keys(projects).length

  return (
    <div className="page">
      <div className="page-main">
        <div className="page-head">
          <SidebarToggle />
          <div className="page-head-text">
            <h1 className="h1">Projets</h1>
            <span className="secondary">Regroupez vos conversations et donnez au modèle des consignes et des documents à garder en tête.</span>
          </div>
          {total > 0 && (
            <div className="input-icon">
              <Search size={14} className="muted" />
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Rechercher un projet…" />
            </div>
          )}
          <Button variant="primary" icon={Plus} onClick={() => setCreating(true)}>
            Nouveau projet
          </Button>
        </div>

        {total === 0 ? (
          <div className="empty proj-empty">
            <FolderKanban size={28} strokeWidth={1.4} className="accent" />
            <span className="label">Aucun projet pour l'instant</span>
            <span className="caption">
              Un projet garde ensemble des conversations sur un même sujet. Ses consignes et ses documents sont donnés au modèle dans chacune d'elles.
            </span>
            <Button variant="secondary" icon={FolderPlus} onClick={() => setCreating(true)}>
              Créer un projet
            </Button>
          </div>
        ) : list.length === 0 ? (
          <p className="secondary">Aucun projet ne correspond à « {q} ».</p>
        ) : (
          <div className="proj-grid">
            {list.map((p) => (
              <button type="button" key={p.id} className="proj-card" onClick={() => openProject(p.id)}>
                <span className="proj-card-head">
                  <span className="ftile tone-accent">
                    <FolderKanban size={16} strokeWidth={1.5} />
                  </span>
                  <span className="h2 ellipsis">{p.name}</span>
                </span>
                <span className={`proj-card-desc caption${p.description ? ' secondary' : ' muted'}`}>{p.description || 'Pas de description'}</span>
                <span className="proj-card-meta caption muted">
                  {plural(counts.get(p.id) ?? 0, 'conversation')} · {plural(p.files.length, 'document')} · modifié {quand(p.updatedAt)}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>
      {creating && <NewProjectDialog onClose={() => setCreating(false)} />}
    </div>
  )
}

export function NewProjectDialog({ onClose }: { onClose: () => void }) {
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const create = () => {
    if (!name.trim()) return
    useStore.getState().createProject({ name, description })
    onClose()
  }
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <form
        className="dialog proj-dialog"
        onSubmit={(e) => {
          e.preventDefault()
          create()
        }}
      >
        <div className="dialog-head">
          <span className="h2">Nouveau projet</span>
          <span className="spacer" />
          <IconButton icon={X} label="Fermer" onClick={onClose} />
        </div>
        <label className="dialog-section">
          <span className="label">Sur quoi travaillez-vous ?</span>
          <input className="input" autoFocus value={name} maxLength={80} placeholder="Nom du projet" onChange={(e) => setName(e.target.value)} />
        </label>
        <label className="dialog-section">
          <span className="label">
            Que voulez-vous accomplir ? <span className="muted">(facultatif)</span>
          </span>
          <textarea
            className="textarea"
            value={description}
            placeholder="Objectif, contexte, public visé…"
            onChange={(e) => setDescription(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) create()
            }}
          />
        </label>
        <div className="field-row proj-dialog-foot">
          <span className="spacer" />
          <Button variant="ghost" onClick={onClose}>
            Annuler
          </Button>
          <Button variant="primary" type="submit" disabled={!name.trim()}>
            Créer le projet
          </Button>
        </div>
      </form>
    </div>
  )
}

// ---------- Page d'un projet ----------
function ProjectPage({ project }: { project: Project }) {
  const convs = useProjectConversations(project.id)
  const { openConversation } = useStore.getState()

  return (
    <div className="page proj-page">
      <div className="page-main proj-main">
        <div className="proj-top">
          <SidebarToggle />
          <button type="button" className="link-btn proj-back" onClick={() => useStore.getState().setView('projects')}>
            <ChevronLeft size={14} /> Tous les projets
          </button>
        </div>

        <ProjectHeader project={project} />

        <div className="proj-composer">
          <Composer placeholder={`Démarrer une conversation dans « ${project.name} »…`} autoFocus />
        </div>

        <section className="proj-section">
          <div className="row">
            <span className="overline">Conversations du projet</span>
            <span className="mono-sm muted">{convs.length || ''}</span>
          </div>
          {convs.length === 0 ? (
            <p className="caption muted proj-hint">Les conversations démarrées ici apparaîtront dans ce projet, avec ses consignes et ses documents.</p>
          ) : (
            <div className="proj-convs">
              {convs.map((c) => (
                <button type="button" key={c.id} className="proj-conv" onClick={() => openConversation(c.id)}>
                  <MessageSquare size={15} strokeWidth={1.6} className="muted" />
                  <span className="proj-conv-text">
                    <span className="label ellipsis">{c.title}</span>
                    <span className="caption muted ellipsis">
                      {plural(c.messages.length, 'message')} · {prettyName(c.model)} · {quand(c.updatedAt)}
                    </span>
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>
      </div>

      <aside className="proj-side">
        <Instructions project={project} />
        <Knowledge project={project} />
        <DeleteProject project={project} />
      </aside>
    </div>
  )
}

function ProjectHeader({ project }: { project: Project }) {
  const [editing, setEditing] = useState<'name' | 'description' | null>(null)
  const { updateProject } = useStore.getState()

  return (
    <div className="proj-head">
      {editing === 'name' ? (
        <input
          className="input proj-name-input"
          autoFocus
          maxLength={80}
          defaultValue={project.name}
          onBlur={(e) => {
            if (e.target.value.trim()) updateProject(project.id, { name: e.target.value.trim() })
            setEditing(null)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
            if (e.key === 'Escape') setEditing(null)
          }}
        />
      ) : (
        <button type="button" className="proj-name" title="Renommer" onClick={() => setEditing('name')}>
          <FolderKanban size={22} strokeWidth={1.5} className="accent" />
          <span className="h1 ellipsis">{project.name}</span>
        </button>
      )}
      {editing === 'description' ? (
        <textarea
          className="textarea proj-desc-input"
          autoFocus
          defaultValue={project.description}
          placeholder="Objectif, contexte, public visé…"
          onBlur={(e) => {
            updateProject(project.id, { description: e.target.value.trim() })
            setEditing(null)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Escape') setEditing(null)
            if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) (e.target as HTMLTextAreaElement).blur()
          }}
        />
      ) : (
        <button type="button" className={`proj-desc${project.description ? ' secondary' : ' muted'}`} onClick={() => setEditing('description')}>
          {project.description || 'Ajouter une description…'}
        </button>
      )}
    </div>
  )
}

function Instructions({ project }: { project: Project }) {
  const [text, setText] = useState(project.instructions)
  const saved = text.trim() === project.instructions.trim()
  // Enregistrées pendant la frappe (après une courte pause) et en quittant le champ
  useEffect(() => {
    if (saved) return
    const t = setTimeout(() => useStore.getState().updateProject(project.id, { instructions: text }), 500)
    return () => clearTimeout(t)
  }, [text, saved, project.id])

  return (
    <section className="proj-card-side">
      <div className="row">
        <BookOpen size={15} strokeWidth={1.6} className="accent" />
        <span className="label">Consignes</span>
        <span className="spacer" />
        <span className="caption muted">{text.trim() ? (saved ? 'Enregistrées' : 'Enregistrement…') : ''}</span>
      </div>
      <p className="caption muted">Suivies dans chaque conversation du projet : rôle, ton, langue, format des réponses…</p>
      <textarea
        className="textarea proj-instructions"
        value={text}
        placeholder="Ex. : Tu es mon assistant pour ce mémoire. Réponds en français, cite tes sources, propose toujours un plan avant de rédiger."
        onChange={(e) => setText(e.target.value)}
        onBlur={() => !saved && useStore.getState().updateProject(project.id, { instructions: text })}
      />
    </section>
  )
}

function Knowledge({ project }: { project: Project }) {
  const model = useStore((s) => s.selectedModel)
  const numCtx = useStore((s) => s.settingsFor(s.selectedModel).num_ctx)
  const fileRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const tokens = useMemo(() => project.files.map((f) => (f.text ? Math.ceil(textTokens(f.text)) : 0)), [project.files])
  const total = tokens.reduce((a, b) => a + b, 0)
  const share = numCtx ? total / numCtx : 0

  const add = async (list: File[]) => {
    if (!list.length) return
    const atts = await filesToAttachments(list)
    const docs = atts.filter((a) => a.kind === 'file' && a.text)
    if (atts.some((a) => a.kind === 'image')) toast('Les images ne vont pas dans les documents du projet : joignez-les à un message.', 'danger')
    if (!docs.length) return
    // Même nom : la nouvelle version remplace l'ancienne
    const names = new Set(docs.map((d) => d.name))
    const p = useStore.getState().projects[project.id]
    if (!p) return
    useStore.getState().updateProject(project.id, { files: [...p.files.filter((f) => !names.has(f.name)), ...docs] })
    toast(docs.length > 1 ? `${docs.length} documents ajoutés au projet` : `« ${docs[0].name} » ajouté au projet`, 'success')
  }

  const remove = (id: string) => {
    const p = useStore.getState().projects[project.id]
    if (p) useStore.getState().updateProject(project.id, { files: p.files.filter((f) => f.id !== id) })
  }

  return (
    <section
      className={`proj-card-side${dragging ? ' is-drop' : ''}`}
      onDragOver={(e) => {
        if (!hasFiles(e)) return
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        if (!hasFiles(e)) return
        e.preventDefault()
        setDragging(false)
        void add(Array.from(e.dataTransfer.files))
      }}
    >
      <div className="row">
        <FileText size={15} strokeWidth={1.6} className="accent" />
        <span className="label">Documents</span>
        <span className="spacer" />
        <Button small variant="ghost" icon={Upload} onClick={() => fileRef.current?.click()}>
          Ajouter
        </Button>
      </div>
      <p className="caption muted">Lus par le modèle dans chaque conversation du projet : notes, code, données, textes (512 Ko max. par fichier).</p>
      {project.files.length === 0 ? (
        <button type="button" className="proj-drop" onClick={() => fileRef.current?.click()}>
          <Upload size={16} strokeWidth={1.6} />
          Glissez des fichiers ici ou cliquez pour en choisir
        </button>
      ) : (
        <>
          <div className="proj-files">
            {project.files.map((f, i) => (
              <div key={f.id} className="proj-file">
                <span className="ftile tone-info">
                  <FileText size={14} strokeWidth={1.5} />
                </span>
                <span className="proj-file-text">
                  <span className="label-sm ellipsis" title={f.name}>
                    {f.name}
                  </span>
                  <span className="caption muted">
                    {formatBytes(f.size)} · ≈ {compact(tokens[i])} jetons
                  </span>
                </span>
                <IconButton icon={X} size={14} label={`Retirer « ${f.name} » du projet`} onClick={() => remove(f.id)} />
              </div>
            ))}
          </div>
          <div className="proj-budget">
            <Meter value={Math.min(1, share / DOCS_SHARE)} tone={share > DOCS_SHARE ? 'danger' : 'accent'} />
            <span className="caption muted">
              ≈ {compact(total)} jetons · {Math.round(share * 100)} % de la mémoire de {prettyName(model) || 'votre modèle'} ({formatCtx(numCtx)})
            </span>
            {share > DOCS_SHARE && (
              <span className="caption danger">
                Au-delà de {Math.round(DOCS_SHARE * 100)} %, la fin des documents n'est pas lue : augmentez la mémoire du modèle (réglages du modèle) ou retirez des documents.
              </span>
            )}
          </div>
        </>
      )}
      <input
        ref={fileRef}
        type="file"
        multiple
        hidden
        onChange={(e) => {
          const list = Array.from(e.target.files ?? [])
          e.target.value = ''
          void add(list)
        }}
      />
    </section>
  )
}

function DeleteProject({ project }: { project: Project }) {
  const [armed, trigger] = useArmed()
  return (
    <div className="proj-danger">
      <Button
        small
        variant={armed ? 'danger' : 'ghost'}
        icon={Trash}
        onClick={() => {
          if (!trigger()) return
          useStore.getState().deleteProject(project.id)
          toast(`Projet « ${project.name} » supprimé — ses conversations sont gardées`, 'success')
        }}
      >
        {armed ? 'Confirmer la suppression' : 'Supprimer le projet'}
      </Button>
      {armed && <span className="caption muted">Ses conversations restent dans la barre latérale, sans projet.</span>}
    </div>
  )
}
