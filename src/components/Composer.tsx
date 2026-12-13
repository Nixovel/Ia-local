// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { ArrowUp, AudioLines, BookmarkPlus, Bot, Brain, Check, ChevronDown, Clock, FlaskConical, Folder, Globe, Lightbulb, LoaderCircle, Paperclip, ScanLine, ShieldCheck, ShieldOff, Square, TriangleExclamationPoint, X } from 'lucide-react'
import { agentInfo, dossierDe } from '../lib/agent'
import { isPcModel } from '../lib/ollama'
import { detectTask, strengthInfo, suggestModel } from '../lib/strengths'
import { thinkModeOf, toast, useStore, type ThinkMode } from '../store'
import { addFiles, addScreenCapture, backToDraft, estCommandeRetiens, jugerMessage, prewarm, send, stop } from '../chat'
import { queuedFor, unqueue, useQueue } from '../lib/queue'
import { wantsHostAction, wantsLab, wantsWeb } from '../lib/intent'
import { useLabScreen } from '../lib/labScreen'
import { startConversation } from '../voice/conversation'
import { prettyName, supportsThinking, supportsTools, supportsVision } from '../lib/models'
import { tonFichier } from '../lib/files'
import { formatBytes } from '../lib/format'
import { LIBELLE_NIVEAU, niveauSelonMode } from '../lib/reflexion'
import { IconButton, IconeFichier, StatusDot, useClickOutside } from './ui'
import { ModelPicker } from './ModelPicker'

const THINK_LABEL: Record<ThinkMode, string> = {
  auto: 'Réflexion auto', on: 'Réflexion', off: 'Sans réflexion', rapide: 'Réflexion rapide', moyenne: 'Réflexion moyenne', poussee: 'Réflexion poussée',
}
const THINK_HINT: Record<ThinkMode, string> = {
  auto: 'Auto : Lumen juge chaque demande et choisit le niveau de réflexion (aucune, rapide, moyenne, poussée).',
  on: 'Toujours : le modèle réfléchit avant chaque réponse, au moins moyennement.',
  off: 'Réponses directes, sans réflexion.',
  rapide: 'Rapide : quelques lignes de réflexion, puis la réponse.',
  moyenne: 'Moyenne : réflexion le temps qu’il faut, plafonnée.',
  poussee: 'Poussée : réflexion approfondie avec vérification du résultat (la plus lente).',
}
/** Menu de la puce : Auto, Sans, puis les niveaux choisis à la main (ils passent avant le jugement automatique). */
const THINK_MENU: { id: ThinkMode; label: string; hint: string }[] = [
  { id: 'auto', label: 'Auto', hint: 'Lumen choisit selon la demande, puis selon chaque étape de l’agent' },
  { id: 'off', label: 'Sans réflexion', hint: 'Réponse immédiate' },
  { id: 'rapide', label: 'Rapide', hint: 'Quelques lignes de réflexion (≈ 1 000 jetons au plus)' },
  { id: 'moyenne', label: 'Moyenne', hint: 'Le temps qu’il faut (≈ 3 000 jetons au plus)' },
  { id: 'poussee', label: 'Poussée', hint: 'Approfondie et vérifiée (≈ 8 000 jetons au plus)' },
]

function autosize(ta: HTMLTextAreaElement | null) {
  if (!ta) return
  ta.style.height = 'auto'
  ta.style.height = `${Math.min(ta.scrollHeight, 260)}px`
}

// Mémoïsé : la discussion se redessine à chaque image d'une réponse qui s'écrit, pas la zone de saisie
export const Composer = memo(function Composer({ placeholder, autoFocus }: { placeholder: string; autoFocus?: boolean }) {
  const draft = useStore((s) => s.draft)
  const selected = useStore((s) => s.selectedModel)
  const models = useStore((s) => s.runtime.models)
  const running = useStore((s) => s.runtime.running)
  const activeId = useStore((s) => s.activeId)
  const streaming = useStore((s) => (s.activeId ? !!s.streaming[s.activeId] : false))
  const think = useStore((s) => thinkModeOf(s.modelSettings[s.selectedModel]?.think))
  const composerTick = useStore((s) => s.composerTick)
  const agentMode = useStore((s) => s.agentMode)
  const webSearch = useStore((s) => s.webSearch)
  const approveAll = useStore((s) => s.approveAll)
  const labMode = useStore((s) => s.labMode)
  const workDir = useStore((s) => (s.activeId ? dossierDe(s.conversations[s.activeId]) : undefined) || s.agentCwd)
  const { setDraft, removeDraftAttachment, updateSettings, setAgentMode, setSettingsOpen } = useStore.getState()
  const [home, setHome] = useState('')
  useEffect(() => {
    if (agentMode) agentInfo().then((i) => setHome(i.home), () => setHome(''))
  }, [agentMode])
  const cwdShown = workDir || home
  const cwdLabel = cwdShown ? (cwdShown === home ? '~' : cwdShown.replace(home, '~').split('/').slice(-2).join('/')) : ''

  const [picker, setPicker] = useState(false)
  const [thinkMenu, setThinkMenu] = useState(false)
  const thinkRef = useRef<HTMLDivElement>(null)
  useClickOutside(thinkRef, () => setThinkMenu(false), thinkMenu)
  const taRef = useRef<HTMLTextAreaElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const info = models.find((m) => m.name === selected)
  const isLoaded = running.some((r) => r.name === selected)
  const hasImages = draft.attachments.some((a) => a.kind === 'image')
  // Pendant le travail aussi : le message attend dans la file et l'IA le lit à sa prochaine étape, sans s'arrêter
  const canSend = !!(draft.text.trim() || draft.attachments.length) && !draft.attachments.some((a) => a.enCours)
  const queued = useQueue((s) => queuedFor(s.byConv, activeId))
  const takeBack = (id: string) => {
    const q = activeId ? unqueue(activeId, id) : undefined
    if (q) backToDraft([q])
    taRef.current?.focus()
  }

  // Suggestion (facultative) d'un modèle plus doué pour ce type de demande
  const suggestOn = useStore((s) => s.suggestModels)
  const overrides = useStore((s) => s.modelStrengths)
  const setModel = useStore((s) => s.setModel)
  const [dismissed, setDismissed] = useState<string | null>(null)
  const suggestion = useMemo(() => {
    if (!suggestOn || streaming) return null
    const task = detectTask(draft.text, hasImages)
    if (!task) return null
    const model = suggestModel(task, selected, models, running, overrides)
    return model ? { task, model, key: `${task}:${model.name}:${selected}` } : null
  }, [suggestOn, streaming, draft.text, hasImages, selected, models, running, overrides])
  const showSuggestion = suggestion && suggestion.key !== dismissed ? suggestion : null

  // Ce que demande le texte en cours : les boutons Agent / Web / Réflexion s'allument d'eux-mêmes (activés à l'envoi)
  const autoTools = useStore((s) => s.autoTools)
  const tools = supportsTools(info)
  // Labo activé et son écran ouvert : « ouvre… » vise le labo, pas l'ordinateur (même règle qu'à l'envoi)
  const labScreenOpen = useLabScreen((s) => s.open)
  const watchingLab = labMode && labScreenOpen
  const intent = useMemo(
    () => ({
      lab: wantsLab(draft.text),
      action: wantsHostAction(draft.text, watchingLab) && !wantsLab(draft.text),
      web: wantsWeb(draft.text),
      // Niveau de réflexion jugé pour ce brouillon (aucune, moyenne, poussée) et pourquoi : affiché sur la puce
      reflexion: draft.text.trim() || draft.attachments.length ? jugerMessage({ content: draft.text, attachments: draft.attachments }) : null,
    }),
    [draft.text, draft.attachments, watchingLab],
  )
  const autoAgent = autoTools && tools && !agentMode && intent.action
  const autoWeb = autoTools && tools && !webSearch && intent.web
  const autoLab = autoTools && tools && !labMode && intent.lab
  // Niveau qui partira avec ce brouillon (le réglage passe avant : « toujours » au moins moyen, « jamais » aucun, un
  // niveau choisi à la main tel quel)
  const niveau = intent.reflexion ? niveauSelonMode(think, intent.reflexion.niveau) : null
  const autoThink = think === 'auto' && !!niveau && niveau !== 'aucune'
  // Option « activer tout seul » coupée : on propose seulement d'activer l'Agent
  const [agentHintOff, setAgentHintOff] = useState(false)
  const showAgentHint = !autoTools && intent.action && !agentMode && tools && !streaming && !agentHintOff

  useLayoutEffect(() => autosize(taRef.current), [draft.text])

  // Préchauffage : pendant la saisie, le modèle charge et lit déjà consignes, outils et historique (voir prewarm)
  useEffect(() => {
    if (!draft.text.trim() || streaming) return
    const id = setTimeout(() => void prewarm(draft.text), 700)
    return () => clearTimeout(id)
  }, [draft.text, streaming, selected, agentMode, webSearch, labMode])

  // Recalcule la hauteur si la largeur change (polices chargées, panneau ouvert, fenêtre redimensionnée).
  useEffect(() => {
    const ta = taRef.current
    if (!ta || typeof ResizeObserver === 'undefined') return
    let width = ta.clientWidth
    const ro = new ResizeObserver(() => {
      if (ta.clientWidth !== width) {
        width = ta.clientWidth
        autosize(ta)
      }
    })
    ro.observe(ta)
    void document.fonts?.ready.then(() => autosize(ta))
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    if (composerTick || autoFocus) taRef.current?.focus()
  }, [composerTick, autoFocus])

  return (
    <div className="composer">
      {draft.attachments.length > 0 && (
        <div className="composer-tray">
          {draft.attachments.map((a) => (
            <div key={a.id} className="att-chip" title={a.name}>
              {a.kind === 'image' ? (
                <img src={a.dataUrl} alt="" className="att-thumb" />
              ) : (
                <span className={`att-icon tone-${tonFichier(a.genre)}`}>
                  {a.enCours ? <LoaderCircle size={15} strokeWidth={1.8} className="verif-spin" /> : <IconeFichier genre={a.genre} size={15} />}
                </span>
              )}
              <span className="att-text">
                <span className="label-sm ellipsis">{a.name}</span>
                <span className="caption muted">
                  {a.kind === 'image' && a.width ? `${a.width}×${a.height} · ` : a.enCours ? 'Lecture… · ' : a.etiquette ? `${a.etiquette} · ` : ''}
                  {formatBytes(a.size)}
                </span>
              </span>
              <button type="button" className="att-x" aria-label={`Retirer ${a.name}`} onClick={() => removeDraftAttachment(a.id)}>
                <X size={12} />
              </button>
            </div>
          ))}
        </div>
      )}

      {hasImages && info && !supportsVision(info) && (
        <div className="composer-warn">
          <TriangleExclamationPoint size={14} />
          {prettyName(selected)} ne lit pas les images. Choisissez un modèle « Vision ».
        </div>
      )}

      {estCommandeRetiens(draft.text) && (
        <div className="model-suggest" role="status">
          <BookmarkPlus size={14} strokeWidth={1.7} />
          <span>
            <b>Entrée</b> : Lumen range ce texte dans sa mémoire, sans passer par le modèle.
          </span>
        </div>
      )}

      {showAgentHint && (
        <div className="model-suggest" role="status">
          <Bot size={14} strokeWidth={1.7} />
          <span>
            Pour agir sur l'ordinateur (ouvrir une app, des fichiers…), activez le <b>mode Agent</b> : sinon le modèle ne peut que répondre par écrit.
          </span>
          <span className="spacer" />
          <button type="button" className="suggest-use" onClick={() => setAgentMode(true)}>
            Activer
          </button>
          <button type="button" className="att-x" aria-label="Ignorer" onClick={() => setAgentHintOff(true)}>
            <X size={12} />
          </button>
        </div>
      )}

      {!showAgentHint && showSuggestion && (
        <div className="model-suggest" role="status">
          <Lightbulb size={14} strokeWidth={1.7} />
          <span>
            Pour {strengthInfo(showSuggestion.task).task}, <b>{prettyName(showSuggestion.model.name)}</b> est plus doué que {prettyName(selected)}.
          </span>
          <span className="spacer" />
          <button type="button" className="suggest-use" onClick={() => setModel(showSuggestion.model.name)}>
            Utiliser
          </button>
          <button type="button" className="att-x" aria-label="Ignorer la suggestion" onClick={() => setDismissed(showSuggestion.key)}>
            <X size={12} />
          </button>
        </div>
      )}

      {queued.length > 0 && (
        <div className="composer-queue" role="status">
          <span className="queue-head caption">
            <Clock size={12} strokeWidth={1.8} />
            {queued.length > 1 ? `${queued.length} messages en attente` : 'En attente'} : l'IA {queued.length > 1 ? 'les' : 'le'} lira à la fin de son étape en cours, sans s'arrêter.
          </span>
          {queued.map((q) => (
            <div key={q.id} className="queue-item">
              <span className="queue-text">
                {q.text || `${q.attachments.length} pièce${q.attachments.length > 1 ? 's' : ''} jointe${q.attachments.length > 1 ? 's' : ''}`}
                {q.text && q.attachments.length > 0 && <span className="muted"> · {q.attachments.length} pièce{q.attachments.length > 1 ? 's' : ''} jointe{q.attachments.length > 1 ? 's' : ''}</span>}
              </span>
              <button type="button" className="att-x" aria-label="Reprendre ce message" title="Reprendre ce message : il quitte la file et revient dans la zone de saisie" onClick={() => takeBack(q.id)}>
                <X size={12} />
              </button>
            </div>
          ))}
        </div>
      )}

      <textarea
        ref={taRef}
        rows={1}
        value={draft.text}
        placeholder={streaming ? 'Écrivez-lui pendant qu’il travaille : il lira votre message à sa prochaine étape…' : placeholder}
        onChange={(e) => setDraft({ text: e.target.value })}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault()
            if (canSend) void send()
          }
        }}
        onPaste={(e) => {
          const files = Array.from(e.clipboardData.files)
          if (files.length) {
            e.preventDefault()
            void addFiles(files)
          }
        }}
      />

      <div className="composer-bar">
        <IconButton icon={Paperclip} label="Joindre des fichiers ou des images" onClick={() => fileRef.current?.click()} />
        <IconButton icon={ScanLine} label="Capturer l'écran" onClick={() => void addScreenCapture()} />
        <button
          type="button"
          className={`toggle-chip agent-chip${agentMode && supportsTools(info) ? ' is-agent' : autoAgent ? ' will-on' : ''}`}
          disabled={!supportsTools(info)}
          onClick={() => setAgentMode(!agentMode)}
          title={
            !supportsTools(info)
              ? 'Ce modèle ne sait pas utiliser d’outils'
              : autoAgent
                ? 'Votre demande agit sur l’ordinateur : le mode Agent s’activera tout seul à l’envoi.'
              : agentMode
                ? 'Mode agent activé : le modèle peut agir sur votre ordinateur (avec votre accord). Cliquer pour désactiver.'
                : 'Activer le mode agent : commandes, fichiers, applications…'
          }
        >
          <Bot size={14} strokeWidth={1.6} />
          Agent
        </button>
        <button
          type="button"
          className={`toggle-chip web-chip${webSearch && supportsTools(info) ? ' is-web' : autoWeb ? ' will-on' : ''}`}
          disabled={!supportsTools(info)}
          onClick={() => useStore.getState().setWebSearch(!webSearch)}
          aria-pressed={webSearch}
          title={
            !supportsTools(info)
              ? 'Ce modèle ne sait pas utiliser d’outils : pas de recherche Internet'
              : autoWeb
                ? 'Votre demande a besoin d’Internet : la recherche web s’activera toute seule à l’envoi.'
              : webSearch
                ? 'Recherche Internet activée : le modèle peut chercher sur le web et donner la météo. Cliquer pour désactiver.'
                : 'Activer la recherche Internet : actualité, météo, informations récentes'
          }
        >
          <Globe size={14} strokeWidth={1.6} />
          Web
        </button>
        <button
          type="button"
          className={`toggle-chip lab-chip${labMode && supportsTools(info) ? ' is-lab' : autoLab ? ' will-on' : ''}`}
          disabled={!supportsTools(info)}
          onClick={() => useStore.getState().setLabMode(!labMode)}
          aria-pressed={labMode}
          title={
            !supportsTools(info)
              ? 'Ce modèle ne sait pas utiliser d’outils : pas de labo'
              : autoLab
                ? 'Votre demande demande de tester du code : le labo s’activera tout seul à l’envoi.'
              : labMode
                ? 'Labo activé : le modèle compile et teste ses programmes dans des machines isolées (Linux, Windows, Android). Cliquer pour désactiver.'
                : 'Activer le labo : Linux, Windows et Android isolés où le modèle teste ses programmes, sans toucher à votre ordinateur'
          }
        >
          <FlaskConical size={14} strokeWidth={1.6} />
          Labo
        </button>
        {(agentMode || labMode) && supportsTools(info) && (
          <button
            type="button"
            className={`toggle-chip approve-chip${approveAll ? ' is-all' : ''}`}
            onClick={() => {
              useStore.getState().setApproveAll(!approveAll)
              toast(
                approveAll
                  ? 'Lumen vous demandera votre accord avant chaque action.'
                  : 'Tout autoriser : les actions de l’agent s’exécutent sans vous demander.',
                approveAll ? 'success' : undefined,
              )
            }}
            aria-pressed={approveAll}
            title={
              approveAll
                ? 'Tout autoriser : commandes, fichiers et applications s’exécutent sans vous demander. Cliquer pour revenir à « Demander ».'
                : 'Demander : chaque action sur l’ordinateur attend votre accord. Cliquer pour tout autoriser (oui à tout).'
            }
          >
            {approveAll ? <ShieldOff size={14} strokeWidth={1.6} /> : <ShieldCheck size={14} strokeWidth={1.6} />}
            {approveAll ? 'Tout autoriser' : 'Demander'}
          </button>
        )}
        {agentMode && supportsTools(info) && cwdLabel && (
          <button type="button" className="cwd-chip" onClick={() => setSettingsOpen(true)} title={`Dossier de travail : ${cwdShown}${isPcModel(selected) ? '\nLe modèle réfléchit sur le PC ; les fichiers et les commandes sont sur cet ordinateur.' : ''}`}>
            <Folder size={12} strokeWidth={1.7} />
            {cwdLabel}
          </button>
        )}
        {supportsThinking(info) && (
          <div className="picker-anchor think-anchor" ref={thinkRef}>
            <button
              type="button"
              className={`toggle-chip is-${think === 'auto' || think === 'off' ? think : 'on'}${autoThink ? ' will-on' : ''}`}
              onClick={() => setThinkMenu((v) => !v)}
              aria-haspopup="menu"
              aria-expanded={thinkMenu}
              title={
                (think === 'auto' && niveau && intent.reflexion
                  ? niveau === 'aucune'
                    ? `Demande simple (${intent.reflexion.raison}) : réponse directe, sans réflexion.`
                    : `${niveau === 'poussee' ? 'Demande difficile' : 'Demande à réfléchir'} (${intent.reflexion.raison}) : réflexion ${LIBELLE_NIVEAU[niveau]}${niveau === 'poussee' ? ', avec vérification du résultat' : ''}.`
                  : THINK_HINT[think]) + ' Cliquer pour choisir le niveau.'
              }
            >
              <Brain size={14} strokeWidth={1.6} />
              {THINK_LABEL[think]}
              {/* Niveau choisi par Lumen pour ce brouillon, discret : « · rapide », « · poussée » */}
              {(think === 'auto' || think === 'on') && niveau && niveau !== 'aucune' && (
                <span className={`think-level lvl-${niveau}`} aria-label={`niveau ${LIBELLE_NIVEAU[niveau]}`}>
                  · {LIBELLE_NIVEAU[niveau]}
                </span>
              )}
            </button>
            {thinkMenu && (
              <div className="popover up think-menu" role="menu">
                <div className="mp-group overline">Réflexion</div>
                <div className="mp-list">
                  {[...THINK_MENU, ...(think === 'on' ? [{ id: 'on' as const, label: 'Toujours', hint: 'Au moins moyenne (ancien réglage)' }] : [])].map((o) => (
                    <button
                      type="button"
                      role="menuitemradio"
                      aria-checked={think === o.id}
                      key={o.id}
                      className={`mp-row${think === o.id ? ' is-selected' : ''}`}
                      onClick={() => {
                        updateSettings(selected, { think: o.id })
                        setThinkMenu(false)
                      }}
                    >
                      <Brain size={14} strokeWidth={1.6} className="muted" />
                      <span className="mp-text">
                        <span className="label-sm">{o.label}</span>
                        <span className="caption muted">{o.hint}</span>
                      </span>
                      {think === o.id && <Check size={14} className="accent" />}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
        <span className="vdivider" />
        <div className="picker-anchor">
          <button
            type="button"
            className={`model-chip${picker ? ' is-open' : ''}`}
            onMouseDown={(e) => e.stopPropagation()}
            onClick={() => setPicker((v) => !v)}
          >
            <StatusDot tone={isLoaded ? 'success' : 'neutral'} />
            <span className="ellipsis">{selected ? prettyName(selected) : 'Aucun modèle'}</span>
            <ChevronDown size={12} />
          </button>
          {picker && <ModelPicker placement="up" onClose={() => setPicker(false)} />}
        </div>
        <span className="spacer" />
        {!streaming && (
          <IconButton icon={AudioLines} label="Conversation vocale : parlez à Lumen, il vous répond à voix haute" onClick={() => void startConversation()} />
        )}
        {streaming && activeId ? (
          <>
            <button type="button" className="stop-btn" onClick={() => stop(activeId)} title="Arrêter la génération en cours">
              <Square size={10} fill="currentColor" strokeWidth={0} />
              Arrêter
            </button>
            {canSend && (
              <button
                type="button"
                className="send-btn"
                onClick={() => void send()}
                aria-label="Envoyer pendant qu'il travaille"
                title="Envoyer sans l'arrêter (Entrée) : l'IA lira votre message à la fin de son étape en cours"
              >
                <ArrowUp size={18} strokeWidth={2} />
              </button>
            )}
          </>
        ) : (
          <button type="button" className="send-btn" disabled={!canSend} onClick={() => void send()} aria-label="Envoyer" title="Envoyer (Entrée)">
            <ArrowUp size={18} strokeWidth={2} />
          </button>
        )}
      </div>

      <input
        ref={fileRef}
        type="file"
        multiple
        hidden
        onChange={(e) => {
          const files = Array.from(e.target.files ?? [])
          e.target.value = ''
          if (files.length) void addFiles(files)
        }}
      />
    </div>
  )
})
