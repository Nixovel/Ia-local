// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeftRight, Brain, Check, ChevronDown, Clock, Copy, Download, ExternalLink, FastForward, FileCode, ListCollapse, LoaderCircle, Play, RefreshCw, RotateCcw, ShieldCheck, Square, TriangleExclamationPoint, Volume2 } from 'lucide-react'
import { useStore, type Message } from '../store'
import { answerWithoutThinking, regenerate, resolveOverflow } from '../chat'
import { formatBytes, formatSeconds, formatTime, fr, compact } from '../lib/format'
import { formatCtx, prettyName } from '../lib/models'
import { attenteModele } from '../lib/etatMoteur'
import { langLabel } from '../lib/highlight'
import { basename, downloadText, tonFichier } from '../lib/files'
import type { CodeFile } from '../lib/codeblocks'
import { genreArtefact } from '../lib/artefacts'
import { useVerif } from '../lib/verifEtat'
import { LIBELLE_NIVEAU, type NiveauReflexion } from '../lib/reflexion'
import { Markdown } from './Markdown'
import { ToolCallView } from './ToolCall'
import { Button, IconButton, IconeFichier, Logo, Tag, useCopy } from './ui'
import { useVoice } from '../voice/state'
import { readAloud } from '../voice/conversation'

type Props = { msg: Message; convId: string; files?: CodeFile[]; isLast: boolean }

const filesKey = (f?: CodeFile[]) => f?.map((x) => x.key + x.filename + x.complete).join('|') ?? ''

export const MessageView = memo(
  function MessageView(props: Props) {
    // Relance cachée de Lumen (annonce sans action, lib/brouillon.ts) : pas un message de l'utilisateur, jamais affichée
    if (props.msg.relance) return null
    return props.msg.role === 'user' ? <UserMessage {...props} /> : <AssistantMessage {...props} />
  },
  (a, b) => a.msg === b.msg && a.isLast === b.isLast && a.convId === b.convId && (a.files === b.files || filesKey(a.files) === filesKey(b.files)),
)

function UserMessage({ msg }: Props) {
  const openPanel = useStore((s) => s.openPanel)
  const [copied, copy] = useCopy()
  const images = msg.attachments?.filter((a) => a.kind === 'image') ?? []
  const files = msg.attachments?.filter((a) => a.kind === 'file') ?? []
  return (
    <div className="msg msg-user">
      {(images.length > 0 || files.length > 0) && (
        <div className="msg-atts">
          {images.map((a) => (
            <button type="button" key={a.id} className="msg-thumb" onClick={() => openPanel({ type: 'image', id: a.id })} title={a.name}>
              <img src={a.dataUrl} alt={a.name} />
            </button>
          ))}
          {files.map((a) => (
            <button type="button" key={a.id} className="filechip" onClick={() => openPanel({ type: 'code', key: `${msg.id}:att:${a.id}` })}>
              <span className={`ftile tone-${tonFichier(a.genre)}`}>
                <IconeFichier genre={a.genre} size={16} />
              </span>
              <span className="filechip-text">
                <span className="label-sm">{a.name}</span>
                <span className="caption muted">
                  {a.etiquette ? `${a.etiquette} · ` : ''}
                  {formatBytes(a.size)}
                </span>
              </span>
            </button>
          ))}
        </div>
      )}
      {msg.midTurn && (
        <span className="caption msg-midturn" title="Envoyé sans l'arrêter : l'IA l'a lu à la fin de son étape en cours">
          <Clock size={11} strokeWidth={1.8} />
          Écrit pendant qu'il travaillait
        </span>
      )}
      {msg.content && <div className="bubble">{msg.content}</div>}
      {msg.content && (
        <div className="msg-tools">
          <IconButton icon={copied ? Check : Copy} label="Copier le message" size={14} onClick={() => void copy(msg.content)} />
        </div>
      )}
    </div>
  )
}

const RESUME_HINT = "Reprend là où il s'est arrêté : les étapes déjà réussies (fichiers, compilations, commandes) sont gardées"

function RestartButton({ convId }: { convId: string }) {
  return (
    <Button small variant="ghost" icon={RotateCcw} onClick={() => void regenerate(convId, { restart: true })} title="Efface toute la réponse et refait toutes les étapes depuis le début">
      Tout recommencer
    </Button>
  )
}

function AssistantMessage({ msg, convId, files, isLast }: Props) {
  const model = msg.model ?? ''
  const named = (files ?? []).filter((f) => f.named && f.complete && f.source === 'assistant')
  // Conversation vocale : le texte suit la voix (sous-titres) ; sinon il suit le modèle
  const voiced = useVoiceReveal(msg.id, msg.content)
  const waiting = (msg.streaming && !msg.content && !msg.thinking) || voiced === ''
  // Abonnements étroits : un message ne se redessine que si ce qu'il montre change (pas à chaque relecture de l'état
  // du moteur, ni quand un panneau s'ouvre pour un autre message). Seul le dernier message dépend de la génération.
  const busy = useStore((s) => isLast && !!s.streaming[convId])
  const loaded = useStore((s) => !!waiting && s.runtime.running.some((r) => r.name === model))
  const etatMoteurs = useStore((s) => (waiting ? s.runtime.etat : undefined))
  const panelKey = useStore((s) => (named.length && (s.panel?.type === 'code' || s.panel?.type === 'artifact') ? s.panel.key : null))
  const openPanel = useStore((s) => s.openPanel)
  const [copied, copy] = useCopy()
  const reading = useVoice((s) => s.readingId === msg.id)
  const readingLoading = useVoice((s) => s.readingId === msg.id && s.readingLoading)
  const voiceOn = useVoice((s) => s.phase !== 'off')
  const now = useNow(!!waiting)
  const elapsed = Math.max(0, Math.floor((now - msg.createdAt) / 1000))
  // Le texte s'écrit à un rythme régulier au lieu d'apparaître par paquets de tokens.
  const shown = useSmoothText(voiced ?? msg.content, !!msg.streaming || voiced !== null)
  const typing = !!msg.streaming || voiced !== null || shown.length < msg.content.length

  return (
    <div className={`msg msg-assistant${msg.agentStep ? ' is-step' : ''}`}>
      {msg.context && <ContextDivider ctx={msg.context} model={model} convId={convId} />}
      {!msg.agentStep && (
        <div className="msg-head">
          <Logo size={26} />
          <span className="label">{prettyName(model)}</span>
          <span className="caption muted">{formatTime(msg.createdAt)}</span>
        </div>
      )}

      {msg.thinking && (
        <Thinking
          text={msg.thinking}
          seconds={msg.thinkingSeconds}
          startedAt={msg.createdAt}
          live={!!msg.streaming && !msg.content}
          onSkip={isLast ? () => void answerWithoutThinking(convId) : undefined}
          niveau={msg.reflexion}
          raison={msg.raisonReflexion}
          coupee={msg.reflexionCoupee}
        />
      )}

      {waiting && (
        <div className="loading">
          <span className="dots">
            <i />
            <i />
            <i />
          </span>
          <span className="caption muted">
            {msg.phase === 'summarizing'
              ? `${prettyName(model)} lit et résume la conversation…`
              : loaded
                ? // Aucun mot après 10 s : il lit la conversation (longue après un redémarrage, son cache étant vide)
                  elapsed < 10
                  ? 'Génération…'
                  : `${prettyName(model)} lit la conversation…`
                : attenteModele(etatMoteurs, model)}
          </span>
          <span className="mono-sm muted loading-time" title="Temps écoulé depuis le début de la réponse">
            {formatSeconds(elapsed)}
          </span>
        </div>
      )}

      {shown && <Markdown content={shown} files={files} streaming={typing} />}

      <VerifCode msgId={msg.id} />

      {msg.toolCalls && msg.toolCalls.length > 0 && (
        <div className="tools">
          {msg.toolCalls.map((t) => (
            <ToolCallView key={t.id} call={t} msgId={msg.id} />
          ))}
        </div>
      )}

      {msg.stopped && (
        <div className="msg-stopped">
          <span className="caption muted">Génération interrompue.</span>
          {isLast && (
            <Button small variant="ghost" icon={RefreshCw} onClick={() => void regenerate(convId)} title={RESUME_HINT}>
              {msg.agentStep ? 'Reprendre' : 'Relancer'}
            </Button>
          )}
          {isLast && msg.agentStep && <RestartButton convId={convId} />}
        </div>
      )}
      {msg.error && (
        <div className="msg-error">
          <TriangleExclamationPoint size={15} />
          <span>{msg.error}</span>
          {isLast && (
            <Button small variant="secondary" icon={RefreshCw} onClick={() => void regenerate(convId)} title={RESUME_HINT}>
              {msg.agentStep ? 'Reprendre' : 'Réessayer'}
            </Button>
          )}
          {isLast && msg.agentStep && <RestartButton convId={convId} />}
        </div>
      )}
      {/* Mémoire du modèle pleine : l'utilisateur choisit comment continuer (retenu pour toute la conversation) */}
      {msg.overflow && (
        <div className="msg-overflow">
          <div className="msg-overflow-head">
            <TriangleExclamationPoint size={15} />
            <span className="label-sm">Mémoire du modèle pleine ({formatCtx(msg.overflow.ctx)} jetons)</span>
          </div>
          <p className="caption secondary">
            La conversation ne tient plus en entier dans sa mémoire. <b>Compacter</b> la résume (étapes déjà faites comprises) puis
            reprend là où le modèle s'est arrêté. <b>Continuer</b> ne lui envoie que la fin qui tient : les plus anciens messages
            sont oubliés. Le choix vaut pour toute la conversation.
          </p>
          {isLast && !busy && (
            <div className="msg-overflow-actions">
              <Button small variant="primary" icon={ListCollapse} onClick={() => void resolveOverflow(convId, 'compact')} title="Résume le début de la conversation, puis reprend">
                Compacter et continuer
              </Button>
              <Button small variant="secondary" icon={Play} onClick={() => void resolveOverflow(convId, 'trim')} title="Oublie les plus anciens messages et reprend">
                Continuer
              </Button>
            </div>
          )}
        </div>
      )}
      {/* L'agent s'est arrêté après des outils réussis (bouton Arrêter, page rechargée…) : il peut continuer là où il en était */}
      {isLast && !busy && !msg.error && !msg.stopped && !!msg.toolCalls?.length && (
        <div className="msg-stopped">
          <span className="caption muted">L'agent s'est arrêté ici.</span>
          <Button small variant="ghost" icon={Play} onClick={() => void regenerate(convId)} title={RESUME_HINT}>
            Continuer
          </Button>
          <RestartButton convId={convId} />
        </div>
      )}

      {named.length > 0 && (
        <div className="file-cards">
          {named.map((f) => {
            const active = panelKey === f.key
            const apercu = genreArtefact(f)
            return (
              <div key={f.key} className={`file-card${active ? ' is-active' : ''}`}>
                <span className="ftile tone-accent">
                  <FileCode size={20} strokeWidth={1.5} />
                </span>
                <div className="file-card-text">
                  <span className="label">{basename(f.filename)}</span>
                  <span className="caption muted">
                    {langLabel(f.lang)} · {f.code.split('\n').length} lignes{active ? ' · ouvert dans le panneau' : ''}
                  </span>
                </div>
                <span className="spacer" />
                {apercu && (
                  <Button icon={Play} className="codeblock-apercu" onClick={() => openPanel({ type: 'artifact', key: f.key })} title="Voir en direct dans le panneau d’aperçu">
                    Aperçu
                  </Button>
                )}
                <Button icon={ExternalLink} onClick={() => openPanel({ type: 'code', key: f.key })}>
                  Ouvrir
                </Button>
                <IconButton icon={Download} variant="subtle" label="Télécharger" onClick={() => downloadText(f.code, basename(f.filename))} />
              </div>
            )
          })}
        </div>
      )}

      {!typing && !msg.toolCalls?.length && (msg.content || msg.error) && (
        <div className="msg-actions">
          <IconButton icon={copied ? Check : Copy} label="Copier la réponse (Markdown)" onClick={() => void copy(msg.content)} />
          {msg.content.trim() && !voiceOn && (
            <IconButton
              icon={reading ? (readingLoading ? LoaderCircle : Square) : Volume2}
              label={reading ? 'Arrêter la lecture' : 'Écouter la réponse'}
              active={reading}
              className={reading && readingLoading ? 'spin' : ''}
              onClick={() => void readAloud(msg.id, msg.content)}
            />
          )}
          {isLast && (
            <IconButton
              icon={RefreshCw}
              label={msg.agentStep ? 'Régénérer la réponse finale (le travail déjà fait est gardé)' : 'Régénérer avec le modèle sélectionné'}
              onClick={() => void regenerate(convId)}
            />
          )}
          {isLast && msg.agentStep && (
            <IconButton icon={RotateCcw} label="Tout recommencer (refait toutes les étapes depuis le début)" onClick={() => void regenerate(convId, { restart: true })} />
          )}
          <IconButton icon={Download} label="Télécharger la réponse (.md)" onClick={() => downloadText(msg.content, `reponse-${msg.id.slice(0, 6)}.md`, 'text/markdown')} />
          <span className="spacer" />
          {msg.stats && (
            <span className="mono-sm muted">
              {fr(msg.stats.tps, 0)} tok/s · {compact(msg.stats.evalCount)} tokens · {formatSeconds(msg.stats.seconds)}
            </span>
          )}
          {msg.stats?.loadSeconds && msg.stats.loadSeconds > 1 ? <Tag>chargé en {formatSeconds(msg.stats.loadSeconds)}</Tag> : null}
        </div>
      )}
    </div>
  )
}

/**
 * Pendant une conversation vocale, la partie déjà prononcée du message (coupée à la fin du mot en cours),
 * mise à jour ~12 fois par seconde ; null en dehors (le texte suit alors le modèle normalement).
 */
function useVoiceReveal(msgId: string, content: string): string | null {
  const r = useVoice((s) => s.reveal[msgId])
  const upTo = () => {
    if (!r) return content.length
    const k = r.dur ? Math.min(1, (performance.now() - r.at) / (r.dur * 1000)) : 0
    let n = Math.round(r.from + (r.to - r.from) * k)
    if (n > 0 && n < content.length) {
      const space = content.slice(n).search(/\s/) // jusqu'à la fin du mot en cours
      n = space < 0 ? content.length : n + space
    }
    return Math.min(n, r.to || n, content.length)
  }
  const [n, setN] = useState(upTo)
  useEffect(() => {
    setN(upTo())
    if (!r?.dur) return
    const id = setInterval(() => {
      setN(upTo())
      if (performance.now() - r.at > r.dur * 1000) clearInterval(id)
    }, 80)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [r, content])
  return r ? content.slice(0, n) : null
}

/**
 * Révèle `target` progressivement (requestAnimationFrame), à la vitesse réelle du modèle (moyenne glissante
 * des caractères reçus par seconde) : le texte coule en continu au lieu d'apparaître par rafales puis de s'arrêter.
 * Si un retard s'accumule, il est rattrapé en douceur (~0,6 s). Les messages terminés s'affichent immédiatement.
 */
function useSmoothText(target: string, streaming: boolean): string {
  const [shown, setShown] = useState(() => (streaming ? 0 : target.length))
  const shownRef = useRef(shown)
  const pos = useRef(shown) // position fractionnaire : permet moins d'un caractère par image
  const rate = useRef(0) // caractères/s reçus du modèle (moyenne glissante)
  const seen = useRef({ len: shown, at: performance.now() })
  const targetRef = useRef(target)
  targetRef.current = target

  useEffect(() => {
    if (!streaming && shownRef.current >= targetRef.current.length) return
    let raf = 0
    let last = performance.now()
    let dernierRendu = 0
    const tick = (now: number) => {
      const dt = Math.min(64, now - last) / 1000
      last = now
      const total = targetRef.current.length
      if (total > seen.current.len) {
        const gap = Math.max(0.016, (now - seen.current.at) / 1000)
        const inst = Math.min(1500, (total - seen.current.len) / gap)
        rate.current = rate.current ? rate.current * 0.85 + inst * 0.15 : inst
        seen.current = { len: total, at: now }
      }
      const backlog = total - pos.current
      if (backlog > 0) {
        const base = Math.min(600, Math.max(18, rate.current || 60))
        const speed = streaming ? Math.max(base, backlog / 0.6) : Math.max(base * 2, backlog / 0.25)
        pos.current = Math.min(total, pos.current + speed * dt)
        const n = Math.floor(pos.current)
        // Au plus une mise à jour toutes les 15 ms (60 par seconde, même sur un écran 120 Hz) : le texte coule pareil
        // à l'œil, pour deux fois moins de rendus ; le dernier caractère n'attend jamais.
        if (n !== shownRef.current && (now - dernierRendu >= 15 || n >= total)) {
          dernierRendu = now
          shownRef.current = n
          setShown(n)
        }
      } else if (!streaming) return
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [streaming])

  return shown >= target.length ? target : target.slice(0, shown)
}

/** Séparateur « changement de modèle » : ce que le nouveau modèle a reçu comme contexte. */
function ContextDivider({ ctx, model, convId }: { ctx: NonNullable<Message['context']>; model: string; convId: string }) {
  const summary = useStore((s) => s.conversations[convId]?.summary)
  const [open, setOpen] = useState(false)
  const n = ctx.count
  const detail =
    ctx.mode === 'summary'
      ? 'a reçu un résumé de la conversation'
      : `a relu ${n > 1 ? `les ${n} messages précédents` : 'le message précédent'}`
  return (
    <div className="ctx-divider">
      <div className="ctx-line">
        <span className="ctx-pill">
          <ArrowLeftRight size={12} strokeWidth={1.8} />
          {ctx.from ? (
            <>
              {prettyName(ctx.from)} <span className="muted">→</span> <b>{prettyName(model)}</b>
            </>
          ) : ctx.mode === 'trim' ? (
            <>Mémoire pleine : seule la fin de la conversation est envoyée au modèle</>
          ) : (
            <>Conversation résumée pour tenir dans la mémoire du modèle</>
          )}
          {ctx.from && <span className="muted">· {detail}</span>}
          {ctx.mode === 'summary' && summary && (
            <button type="button" className="ctx-toggle" onClick={() => setOpen((v) => !v)}>
              {open ? 'Masquer le résumé' : 'Voir le résumé'}
            </button>
          )}
        </span>
      </div>
      {open && summary && <div className="ctx-summary">{summary.text}</div>}
    </div>
  )
}

const pluriel = (n: number, mot: string) => `${n} ${mot}${n > 1 ? 's' : ''}`

/**
 * Vérification du code de la réponse (lib/verification.ts) : en cours, en correction, puis « Code vérifié » ou les
 * erreurs qui restent (dépliables). Discret : une ligne sous la réponse.
 */
function VerifCode({ msgId }: { msgId: string }) {
  const v = useVerif((s) => s.parMessage[msgId])
  const [open, setOpen] = useState(false)
  const live = v?.etat === 'verification' || v?.etat === 'correction'
  const now = useNow(live)
  if (!v) return null
  const outils = v.outils?.length ? `Analyse statique, sans exécuter le code : ${v.outils.join(' ; ')}` : 'Analyse statique, sans exécuter le code'
  if (live) {
    const secondes = v.debut ? Math.max(0, Math.floor((now - v.debut) / 1000)) : 0
    const n = v.restantes?.length ?? 0
    return (
      <div className="verif-code is-live" title={outils}>
        <LoaderCircle size={12} strokeWidth={1.8} className="verif-spin" />
        <span>
          {v.etat === 'verification'
            ? 'Vérification du code…'
            : `${pluriel(n, 'erreur')} ${n > 1 ? 'trouvées' : 'trouvée'} dans le code : correction${v.corrections ? ' (2e passe)' : ''}…`}
        </span>
        {secondes > 0 && <span className="mono-sm muted">{formatSeconds(secondes)}</span>}
      </div>
    )
  }
  if (v.etat === 'ok')
    return (
      <div className="verif-code is-ok" title={outils}>
        <ShieldCheck size={12} strokeWidth={1.8} />
        <span>
          Code vérifié{v.corrections && v.trouvees ? ` · ${pluriel(v.trouvees, 'erreur')} ${v.trouvees > 1 ? 'corrigées' : 'corrigée'} avant affichage` : ''}
        </span>
      </div>
    )
  const restantes = v.restantes ?? []
  return (
    <div className={`verif-code is-err${open ? ' is-open' : ''}`}>
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} title={outils}>
        <TriangleExclamationPoint size={12} strokeWidth={1.8} />
        <span>
          {pluriel(restantes.length, 'erreur')} {restantes.length > 1 ? 'restent' : 'reste'} dans le code
          {v.corrections ? ` (après ${pluriel(v.corrections, 'correction')} automatique${v.corrections > 1 ? 's' : ''})` : ''}
        </span>
        <ChevronDown size={12} className="chev" />
      </button>
      {open && (
        <ul>
          {restantes.map((r, i) => (
            <li key={i} className="mono-sm">
              {r}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

/** Horloge qui avance chaque seconde tant que `active` est vrai. */
function useNow(active: boolean) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [active])
  return now
}

/** Dernière ligne non vide (sans marques Markdown), lue depuis la fin : la réflexion peut faire 60 000 caractères. */
function lastLine(text: string): string {
  let fin = text.length
  while (fin > 0) {
    const debut = text.lastIndexOf('\n', fin - 1)
    const l = text.slice(debut + 1, fin).replace(/[*#`_>-]+/g, ' ').trim()
    if (l) return l
    fin = Math.max(0, debut)
  }
  return ''
}

/**
 * Texte de la réflexion découpé en morceaux d'une quarantaine de lignes, chacun dans son bloc : pendant qu'elle s'écrit,
 * seul le dernier morceau change (les autres ne sont ni recomparés par React ni remis en page par le navigateur). Les
 * coupures tombent après une ligne non vide : le rendu est identique à un seul bloc.
 */
const LIGNES_PAR_MORCEAU = 40
function morceaux(text: string): string[] {
  const lignes = text.split('\n')
  const out: string[] = []
  let debut = 0
  for (let i = 0; i < lignes.length; i++) {
    if (i - debut + 1 >= LIGNES_PAR_MORCEAU && lignes[i] !== '' && i < lignes.length - 1) {
      out.push(lignes.slice(debut, i + 1).join('\n'))
      debut = i + 1
    }
  }
  out.push(lignes.slice(debut).join('\n'))
  return out
}
const Morceau = memo(function Morceau({ texte }: { texte: string }) {
  return <div className="thinking-morceau">{texte}</div>
})

/**
 * `niveau` : niveau de réflexion demandé (lib/reflexion.ts), dit discrètement en tête (« Réflexion rapide »), avec sa
 * raison pour une étape de l'agent (« après un échec ») ; `coupee` : refermée avant la fin (plafond de l'étape, ou
 * « Répondre directement » : la réponse s'est écrite à partir de ce brouillon).
 */
function Thinking({ text, seconds, startedAt, live, onSkip, niveau, raison, coupee }: {
  text: string; seconds?: number; startedAt: number; live: boolean; onSkip?: () => void; niveau?: NiveauReflexion; raison?: string; coupee?: 'budget' | 'utilisateur'
}) {
  // Repliée par défaut, même pendant la réflexion : une ligne d'aperçu suffit.
  const [open, setOpen] = useState(false)
  const now = useNow(live)
  const elapsed = live ? Math.max(0, (now - startedAt) / 1000) : seconds
  const nom = niveau && niveau !== 'moyenne' && niveau !== 'aucune' ? `Réflexion ${LIBELLE_NIVEAU[niveau]}` : 'Réflexion'
  const detail = [raison, coupee === 'budget' ? 'plafond atteint, réponse écrite à partir du brouillon' : coupee === 'utilisateur' ? 'arrêtée à votre demande, réponse écrite à partir du brouillon' : '']
    .filter(Boolean)
    .join(' · ')
  return (
    <div className={`thinking${open ? ' is-open' : ''}${live ? ' is-live' : ''}`}>
      <div className="thinking-row">
        <button type="button" className="thinking-head" onClick={() => setOpen(!open)} aria-expanded={open} title={detail || undefined}>
          <Brain size={14} strokeWidth={1.6} />
          <span className="thinking-label">{live ? `${nom} en cours…` : nom}</span>
          {detail && !live ? <span className="caption muted">· {coupee ? 'brouillon gardé' : raison}</span> : null}
          {elapsed ? <span className="mono-sm muted">{formatSeconds(Math.round(elapsed))}</span> : null}
          <ChevronDown size={13} className="chev" />
        </button>
        {live && onSkip && coupee !== 'utilisateur' && (
          <button type="button" className="thinking-skip" onClick={onSkip} title="Arrêter la réflexion et répondre tout de suite, à partir de ce qu'il a déjà réfléchi">
            <FastForward size={12} strokeWidth={1.8} />
            Répondre directement
          </button>
        )}
      </div>
      {live && !open && <div className="thinking-preview">{lastLine(text)}</div>}
      {open && <ThinkingBody text={text} />}
    </div>
  )
}

function ThinkingBody({ text }: { text: string }) {
  const parts = useMemo(() => morceaux(text), [text])
  return (
    <div className="thinking-body">
      {parts.map((t, i) => (
        <Morceau key={i} texte={t} />
      ))}
    </div>
  )
}
