// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { BookUser, Box, Command, Cpu, Folder, FolderKanban, LoaderCircle, MessageSquare, PanelLeft, Pencil, Plus, Search, Settings, Shield, ShieldCheck, Trash, X, type LucideIcon } from 'lucide-react'
import { useStore, type Conversation } from '../store'
import { dayGroup, formatBytes, fr } from '../lib/format'
import { isGiantModel, prettyName } from '../lib/models'
import { isPcModel } from '../lib/ollama'
import { conversationFiles } from '../lib/codeblocks'
import { IconButton, Kbd, Logo, Meter, StackMeter, StatusDot, Tag, useArmed } from './ui'
import { GiB, useLiveUsage } from '../lib/hardware'
import { MemoireBadge } from './MemoireMoteur'
import { situationMoteur } from '../lib/etatMoteur'
import { flag, useVpn } from '../lib/vpn'
import { IconeVenue } from './IconeVenue'

const GROUP_ORDER = ["Aujourd'hui", 'Hier', '7 derniers jours', '30 derniers jours', 'Plus ancien']

/**
 * Une entrée du rail (direction « Aurore ») : tuile d'icône (en dégradé aurore quand elle est active), libellé court
 * dessous, et un petit compteur sur la tuile.
 */
function RailItem({ icon: Icon, label, count, active, onClick, title }: { icon: LucideIcon; label: string; count?: number | string; active: boolean; onClick: () => void; title?: string }) {
  return (
    <button type="button" className={`rail-item${active ? ' is-active' : ''}`} onClick={onClick} title={title ?? label} aria-current={active ? 'page' : undefined}>
      <span className="rail-tile">
        <Icon size={18} strokeWidth={1.7} />
        {count ? <span className="rail-count">{count}</span> : null}
      </span>
      <span className="rail-label">{label}</span>
    </button>
  )
}

/** Entrée « VPN » du rail : bouclier teal et pays vu par les sites quand le VPN tourne (lancé ici, par l'agent ou ailleurs). */
function VpnRail({ active, onClick }: { active: boolean; onClick: () => void }) {
  const vpn = useVpn()
  const code = vpn?.connected ? (vpn.place?.country || vpn.country || '') : ''
  return (
    <button
      type="button"
      className={`rail-item${active ? ' is-active' : ''}${vpn?.connected ? ' is-vpn-on' : ''}`}
      onClick={onClick}
      title={vpn?.connected ? `VPN actif : ${vpn.place?.countryName ?? vpn.countryName ?? ''}` : 'VPN arrêté'}
      aria-current={active ? 'page' : undefined}
    >
      <span className="rail-tile">
        {vpn?.busy ? <LoaderCircle size={18} strokeWidth={1.7} /> : vpn?.connected ? <ShieldCheck size={18} strokeWidth={1.7} /> : <Shield size={18} strokeWidth={1.7} />}
        {vpn?.connected && !vpn.busy && <span className="rail-count is-vpn">{code.toUpperCase() || 'ON'}</span>}
      </span>
      <span className="rail-label">{vpn?.connected ? `${flag(code)} VPN` : 'VPN'}</span>
    </button>
  )
}

export function Sidebar() {
  const webSearch = useStore((s) => s.webSearch)
  const conversations = useStore((s) => s.conversations)
  const order = useStore((s) => s.order)
  const activeId = useStore((s) => s.activeId)
  const view = useStore((s) => s.view)
  const streaming = useStore((s) => s.streaming)
  const searchTick = useStore((s) => s.searchTick)
  const models = useStore((s) => s.runtime.models)
  const projects = useStore((s) => s.projects)
  const souvenirs = useStore((s) => Object.keys(s.souvenirs).length)
  const memoireActive = useStore((s) => s.memoireActive)
  const { newChat, setView, toggleSidebar, setSettingsOpen } = useStore.getState()

  const [query, setQuery] = useState('')
  const [searching, setSearching] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!searchTick) return
    setSearching(true)
    requestAnimationFrame(() => inputRef.current?.focus())
  }, [searchTick])

  const q = query.trim().toLowerCase()
  const groups = useMemo(() => {
    const list = order
      .map((id) => conversations[id])
      .filter((c): c is Conversation => !!c && c.messages.length > 0)
      .filter((c) => !q || c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q)))
    const map = new Map<string, Conversation[]>()
    for (const c of list) {
      const g = dayGroup(c.updatedAt)
      map.set(g, [...(map.get(g) ?? []), c])
    }
    return GROUP_ORDER.filter((g) => map.has(g)).map((g) => [g, map.get(g)!] as const)
  }, [order, conversations, q])

  const fileCount = useMemo(
    () =>
      Object.values(conversations).reduce(
        (n, c) =>
          n +
          conversationFiles(c.messages).filter((f) => f.named || f.source === 'upload').length +
          c.messages.reduce((k, m) => k + (m.attachments?.filter((a) => a.kind === 'image').length ?? 0), 0),
        0,
      ),
    [conversations],
  )

  return (
    <aside className="sidebar">
      {/* Rail (direction « Aurore ») : l'orbe, puis les sections de Lumen en tuiles d'icônes */}
      <nav className="sb-rail" aria-label="Sections de Lumen">
        <span className="sb-rail-logo">
          <Logo size={32} />
        </span>
        <RailItem icon={MessageSquare} label="Discuter" active={view === 'chat'} onClick={() => setView('chat')} />
        <RailItem icon={FolderKanban} label="Projets" count={Object.keys(projects).length || undefined} active={view === 'projects' || view === 'project'} onClick={() => setView('projects')} />
        <RailItem
          icon={BookUser}
          label="Mémoire"
          count={memoireActive ? souvenirs || undefined : 'off'}
          active={view === 'memoire'}
          onClick={() => setView('memoire')}
          title={memoireActive ? 'Ce que Lumen sait de vous' : 'Mémoire désactivée'}
        />
        <RailItem icon={Folder} label="Fichiers" count={fileCount || undefined} active={view === 'library'} onClick={() => setView('library')} title="Fichiers & captures" />
        <RailItem icon={Box} label="Modèles" count={models.length || undefined} active={view === 'models'} onClick={() => setView('models')} title="Modèles locaux" />
        <VpnRail active={view === 'vpn'} onClick={() => setView('vpn')} />
        <span className="spacer" />
        <IconButton icon={PanelLeft} label="Masquer la barre latérale" onClick={toggleSidebar} />
      </nav>

      <div className="sb-col">
        <div className="sb-head">
          <span className="brand">Lumen</span>
          <Tag tone="success">Local</Tag>
        </div>

        <button type="button" className="sb-new" onClick={newChat}>
          <Plus size={16} strokeWidth={1.8} />
          <span>Nouvelle conversation</span>
          <span className="spacer" />
          <Kbd>
            <Command size={11} strokeWidth={1.7} />⇧O
          </Kbd>
        </button>

        {/* Recherche toujours visible (⌘K y met le curseur) */}
        <div className={`sb-search${searching ? ' is-open' : ''}`}>
          <Search size={15} strokeWidth={1.7} />
          <input
            ref={inputRef}
            value={query}
            placeholder="Rechercher"
            aria-label="Rechercher dans les conversations"
            onFocus={() => setSearching(true)}
            onBlur={() => !query && setSearching(false)}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                setQuery('')
                setSearching(false)
                e.currentTarget.blur()
              }
            }}
          />
          {query ? (
            <button type="button" className="sb-search-x" aria-label="Effacer la recherche" onClick={() => { setQuery(''); inputRef.current?.focus() }}>
              <X size={14} />
            </button>
          ) : (
            <Kbd>
              <Command size={11} strokeWidth={1.7} />K
            </Kbd>
          )}
        </div>

        <div className="sb-list">
        {groups.length === 0 && (
          <p className="sb-empty">{q ? 'Aucun résultat.' : 'Vos conversations apparaîtront ici.'}</p>
        )}
        {groups.map(([label, list]) => (
          <div key={label} className="sb-group">
            <div className="overline">{label}</div>
            {list.map((c) => (
              <ConversationItem
                key={c.id}
                c={c}
                project={c.projectId ? projects[c.projectId]?.name : undefined}
                active={view === 'chat' && c.id === activeId}
                streaming={!!streaming[c.id]}
              />
            ))}
          </div>
        ))}
      </div>

        <RuntimeCard />

        <div className="sb-user">
          <span className="avatar" />
          <div className="sb-user-text">
            <span className="label">Mon poste</span>
            <span className="caption muted">{webSearch ? 'Données locales · recherche web' : '100 % hors ligne · données locales'}</span>
          </div>
          <span className="spacer" />
          <IconButton icon={Settings} label="Réglages" onClick={() => setSettingsOpen(true)} />
        </div>
      </div>
    </aside>
  )
}

// Pendant qu'une réponse s'écrit, sa conversation change à chaque image : les autres lignes de la liste ne bougent pas
const ConversationItem = memo(function ConversationItem({ c, project, active, streaming }: { c: Conversation; project?: string; active: boolean; streaming: boolean }) {
  const [editing, setEditing] = useState(false)
  const [armed, trigger] = useArmed()
  const { openConversation, updateConversation, deleteConversation } = useStore.getState()

  const commit = (value: string) => {
    const v = value.trim()
    if (v) updateConversation(c.id, { title: v })
    setEditing(false)
  }

  return (
    <div
      className={`conv${active ? ' is-active' : ''}`}
      onClick={() => !editing && openConversation(c.id)}
      onDoubleClick={() => setEditing(true)}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => e.key === 'Enter' && !editing && openConversation(c.id)}
    >
      {streaming && <StatusDot tone="accent" pulse />}
      {project && !streaming && (
        <span className="conv-project" title={`Projet « ${project} »`}>
          <FolderKanban size={13} strokeWidth={1.6} />
        </span>
      )}
      {!streaming && <IconeVenue id={c.id} />}
      {editing ? (
        <input
          className="conv-input"
          autoFocus
          defaultValue={c.title}
          onClick={(e) => e.stopPropagation()}
          onBlur={(e) => commit(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') commit((e.target as HTMLInputElement).value)
            if (e.key === 'Escape') setEditing(false)
          }}
        />
      ) : (
        <span className="conv-title">{c.title}</span>
      )}
      {!editing && (
        <span className="conv-actions">
          <button type="button" title="Renommer" onClick={(e) => { e.stopPropagation(); setEditing(true) }}>
            <Pencil size={13} strokeWidth={1.6} />
          </button>
          <button
            type="button"
            className={armed ? 'is-danger' : ''}
            title={armed ? 'Cliquer à nouveau pour supprimer' : 'Supprimer'}
            onClick={(e) => {
              e.stopPropagation()
              if (trigger()) deleteConversation(c.id)
            }}
          >
            <Trash size={13} strokeWidth={1.6} />
          </button>
        </span>
      )}
    </div>
  )
}, (a, b) => a.c.id === b.c.id && a.c.title === b.c.title && a.project === b.project && a.active === b.active && a.streaming === b.streaming)

function RuntimeCard() {
  const runtime = useStore((s) => s.runtime)
  const tps = useStore((s) => s.tpsHistory[s.tpsHistory.length - 1])
  const setView = useStore((s) => s.setView)
  // Les modèles chargés sur le PC distant (« PC · … ») ne prennent pas la mémoire de cet ordinateur : ceux d'ici d'abord
  const ici = runtime.running.filter((r) => !isPcModel(r.name))
  const loaded = ici[0] ?? runtime.running[0]
  const gpu = loaded?.size ? loaded.size_vram / loaded.size : 0
  // Mémoire en direct : seulement affichée avec un modèle chargé ; plus souvent pendant une génération
  const occupe = useStore((s) => Object.keys(s.streaming).length > 0)
  const live = useLiveUsage(loaded ? (occupe ? 3000 : 8000) : null)
  const models = GiB(ici.reduce((n, r) => n + r.size, 0))
  const other = live ? Math.max(0, live.ramUsedGB - models) : 0
  // Démarrage, veille (arrêt après inactivité), arrêt inattendu : dits tels quels, le moteur redémarre au prochain message
  const situation = runtime.connected ? situationMoteur(runtime.etat, !!loaded) : null
  // « injoignable » : c'est le serveur de Lumen qui ne répond pas (le moteur, lui, se relance tout seul)
  const state = runtime.connected === null ? 'Connexion…' : runtime.connected ? (situation?.etiquette ?? 'Moteur local actif') : 'Lumen ne répond pas'

  return (
    <button type="button" className="runtime" onClick={() => setView('models')} title="Gérer les modèles locaux">
      <div className="row">
        <StatusDot tone={runtime.connected ? (situation?.ton ?? 'success') : runtime.connected === null ? 'neutral' : 'danger'} pulse={situation?.pulse} />
        <span className="label-sm">{state}</span>
        <span className="spacer" />
        <span className="mono-sm muted" title={runtime.moteur?.calcul ? `Version de Lumen et de son moteur · calcul ${runtime.moteur.calcul}` : 'Version de Lumen et de son moteur'}>
          {runtime.version ? `v${runtime.version}` : 'Lumen'}
        </span>
      </div>
      {loaded ? (
        <>
          <div className="row">
            <Cpu size={14} strokeWidth={1.5} className="muted" />
            <span className="caption ellipsis">{prettyName(loaded.name)}</span>
            <span className="spacer" />
            <span className="mono-sm">{formatBytes(loaded.size_vram)}</span>
          </div>
          {live ? (
            <StackMeter
              label="Mémoire utilisée en direct"
              parts={[
                { value: models / live.ramTotalGB, className: 'seg-models', title: `Modèles : ${fr(models, 1)} Go` },
                { value: other / live.ramTotalGB, className: 'seg-other', title: `Reste du système : ${fr(other, 1)} Go` },
              ]}
            />
          ) : (
            <Meter value={gpu} />
          )}
          <div className="caption muted rt-usage">
            {/* Modèle géant : le mode mémoire du moteur, à côté de la mémoire en direct (le nom du modèle garde sa place) */}
            {!isPcModel(loaded.name) && isGiantModel(runtime.models.find((m) => m.name === loaded.name)) && <MemoireBadge compact />}
            <span>
              {live ? `${fr(live.ramUsedGB, 1)} / ${fr(live.ramTotalGB, 0)} Go` : `${Math.round(gpu * 100)} % en VRAM`}
              {live?.gpuPct != null ? ` · GPU ${live.gpuPct} %` : ''}
              {tps ? ` · ${fr(tps, 0)} tok/s` : ''}
              {runtime.running.length > 1 ? ` · +${runtime.running.length - 1} modèle(s)` : ''}
            </span>
          </div>
        </>
      ) : (
        <div className="caption muted">{situation?.detail ?? (runtime.connected ? 'Aucun modèle en mémoire' : 'Relancez Lumen : « lumen » ou « npm run dev »')}</div>
      )}
    </button>
  )
}
