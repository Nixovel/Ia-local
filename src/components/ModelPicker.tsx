// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useMemo, useRef, useState } from 'react'
import { Box, Check, ChevronRight, Search } from 'lucide-react'
import { useStore } from '../store'
import { capabilityTags, formatCtx, isChatModel, isGiantModel, prettyName } from '../lib/models'
import { isApiModel, isPcModel, isRemoteModel, type ModelInfo } from '../lib/ollama'
import { FIT_INFO, fitHint, fitOf, memoryGB, useHardware } from '../lib/hardware'
import { LetterTile, Tag, useClickOutside } from './ui'
import { MemoireBadge } from './MemoireMoteur'

export function ModelPicker({ placement = 'down', onClose }: { placement?: 'up' | 'down'; onClose: () => void }) {
  const models = useStore((s) => s.runtime.models)
  const running = useStore((s) => s.runtime.running)
  const selected = useStore((s) => s.selectedModel)
  const connected = useStore((s) => s.runtime.connected)
  const { setModel, setView } = useStore.getState()
  const [q, setQ] = useState('')
  const hw = useHardware()
  const ref = useRef<HTMLDivElement>(null)
  useClickOutside(ref, onClose)

  const { inMemory, installed, onPc, online } = useMemo(() => {
    const query = q.trim().toLowerCase()
    const list = models
      .filter(isChatModel)
      .filter((m) => !query || m.name.toLowerCase().includes(query) || prettyName(m.name).toLowerCase().includes(query))
    const loaded = new Set(running.map((r) => r.name))
    return {
      // En mémoire : ici ou sur le PC distant (« PC · … »)
      inMemory: list.filter((m) => loaded.has(m.name)),
      installed: list.filter((m) => !loaded.has(m.name) && !isRemoteModel(m.name)),
      onPc: list.filter((m) => !loaded.has(m.name) && isPcModel(m.name)),
      // En ligne (Claude, GPT…) : chez le fournisseur, avec la clé de l'utilisateur
      online: list.filter((m) => isApiModel(m.name)),
    }
  }, [models, running, q])

  const pick = (m: ModelInfo) => {
    setModel(m.name)
    onClose()
  }

  const row = (m: ModelInfo) => {
    const tags = capabilityTags(m).filter((t) => t.label === 'Vision' || t.label === 'Réflexion')
    const d = m.details ?? {}
    return (
      <button type="button" key={m.name} className={`mp-row${m.name === selected ? ' is-selected' : ''}`} onClick={() => pick(m)} title={m.name}>
        <LetterTile name={m.name} size={28} />
        <span className="mp-text">
          <span className="label ellipsis">{prettyName(m.name)}</span>
          <span className="caption muted ellipsis">
            {[d.parameter_size, d.quantization_level, d.context_length ? `${formatCtx(d.context_length)} ctx` : null].filter(Boolean).join(' · ')}
          </span>
        </span>
        {tags.map((t) => (
          <Tag key={t.label} tone={t.tone}>
            {t.label}
          </Tag>
        ))}
        {isGiantModel(m) && !isRemoteModel(m.name) && <MemoireBadge />}
        {isApiModel(m.name) && (
          <span title={`Tourne chez ${m.en_ligne?.nom ?? 'le fournisseur'} : vos messages lui sont envoyés, et il les facture.`}>
            <Tag tone="info">En ligne</Tag>
          </span>
        )}
        {/* Mémoire de CET ordinateur : sans objet pour un modèle qui tourne sur le PC distant ou en ligne */}
        {hw && !isRemoteModel(m.name) && fitOf(memoryGB(m), hw) !== 'fluide' && (
          <span title={fitHint(fitOf(memoryGB(m), hw), hw)}>
            <Tag tone={FIT_INFO[fitOf(memoryGB(m), hw)].tone}>{FIT_INFO[fitOf(memoryGB(m), hw)].label}</Tag>
          </span>
        )}
        {m.name === selected && <Check size={16} className="accent" />}
      </button>
    )
  }

  return (
    <div ref={ref} className={`popover model-picker ${placement}`} role="dialog" aria-label="Choisir un modèle">
      <div className="mp-search">
        <Search size={14} className="muted" />
        <input autoFocus placeholder={online.length ? 'Rechercher un modèle…' : 'Rechercher un modèle local…'} value={q} onChange={(e) => setQ(e.target.value)} />
      </div>
      <div className="mp-list">
        {!connected && <p className="mp-empty">Le moteur de Lumen ne répond pas. Relancez Lumen (« lumen » ou « npm run dev »).</p>}
        {connected && !inMemory.length && !installed.length && !onPc.length && !online.length && <p className="mp-empty">Aucun modèle trouvé.</p>}
        {inMemory.length > 0 && <div className="overline mp-group">En mémoire</div>}
        {inMemory.map(row)}
        {installed.length > 0 && <div className="overline mp-group">Installés</div>}
        {installed.map(row)}
        {onPc.length > 0 && <div className="overline mp-group">Sur le PC distant</div>}
        {onPc.map(row)}
        {online.length > 0 && <div className="overline mp-group">En ligne · les messages partent chez le fournisseur</div>}
        {online.map(row)}
      </div>
      <button
        type="button"
        className="mp-foot"
        onClick={() => {
          setView('models')
          onClose()
        }}
      >
        <Box size={14} />
        <span>Gérer les modèles</span>
        <span className="spacer" />
        <ChevronRight size={14} className="muted" />
      </button>
    </div>
  )
}
