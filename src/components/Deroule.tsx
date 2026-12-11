// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vue d'ensemble du travail de l'IA pendant un tour, en graphe animé, comme un workflow : votre demande, sa réflexion,
 * les outils qu'elle lance étape par étape (côte à côte quand une étape en lance plusieurs), puis sa réponse.
 *  - les liens courbes portent une lueur qui file vers l'étape en cours ; quand une étape finit, une lueur verte la
 *    rejoint une dernière fois ;
 *  - un bloc s'allume en orange pendant qu'il travaille, passe au vert une fois fini, au rouge s'il échoue, à l'ambre
 *    s'il attend votre accord ;
 *  - la vue suit l'étape en cours ; un clic sur un bloc d'outil mène à son détail, plus bas dans la conversation.
 * Affichée sous votre message dès que le tour se sert d'outils (modes Agent, Web, Labo). Sans animation si le système
 * le demande (prefers-reduced-motion). Styles : Deroule.css.
 */
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { Brain, Check, ChevronDown, Hand, MessageSquare, PenLine, Sparkles, X, type LucideIcon } from 'lucide-react'
import type { Message, ToolCall } from '../store'
import { toolMeta } from './ToolCall'
import './Deroule.css'

type Etat = 'fait' | 'actif' | 'accord' | 'attente' | 'erreur' | 'refuse'
type Bloc = { id: string; titre: string; detail: string; icone: LucideIcon; etat: Etat; outil?: string }

/** Géométrie (px) : écart entre deux colonnes, entre deux blocs d'une colonne, côté du carré, largeur du texte. */
const ECART_X = 176
const ECART_Y = 118
const CARRE = 52
const TEXTE = 150
const MARGE = 24
const HAUT_TEXTE = 40

const ETAT_OUTIL: Record<ToolCall['status'], Etat> = { running: 'actif', done: 'fait', error: 'erreur', denied: 'refuse', pending: 'attente' }

const court = (t: string, n = 40) => {
  const x = t.replace(/\s+/g, ' ').trim()
  return x.length > n ? `${x.slice(0, n - 1)}…` : x
}

function detailOutil(t: ToolCall): string {
  try {
    return court(toolMeta(t.name).detail(t.args))
  } catch {
    return ''
  }
}

/** Les colonnes du graphe, de gauche à droite. */
function colonnes(demande: Message, etapes: Message[], enCours: boolean): Bloc[][] {
  const cols: Bloc[][] = [[{ id: 'demande', titre: 'Votre demande', detail: court(demande.content) || 'message', icone: MessageSquare, etat: 'fait' }]]
  etapes.forEach((m, k) => {
    const vivant = enCours && k === etapes.length - 1 && !!m.streaming
    const appels = m.toolCalls ?? []
    if (m.thinking?.trim()) {
      const pense = vivant && !m.content.trim() && !appels.length
      cols.push([
        {
          id: `${m.id}-reflexion`,
          titre: 'Réflexion',
          detail: pense ? 'en cours…' : m.thinkingSeconds ? `${Math.max(1, Math.round(m.thinkingSeconds))} s` : 'faite',
          icone: Brain,
          etat: pense ? 'actif' : 'fait',
        },
      ])
    }
    if (appels.length) {
      cols.push(
        appels.map((t) => ({
          id: t.id,
          titre: toolMeta(t.name).label,
          detail: detailOutil(t),
          icone: toolMeta(t.name).icon,
          etat: t.status === 'pending' && t.needsApproval ? 'accord' : ETAT_OUTIL[t.status],
          outil: t.id,
        })),
      )
    } else if (m.content.trim() || vivant || m.error) {
      const mots = m.content.trim() ? m.content.trim().split(/\s+/).length : 0
      cols.push([
        {
          id: `${m.id}-reponse`,
          titre: vivant ? 'Rédaction' : 'Réponse',
          detail: m.error ? 'interrompue' : vivant ? (mots ? `${mots} mots…` : 'en cours…') : `${mots} mots`,
          icone: vivant ? PenLine : Sparkles,
          etat: m.error ? 'erreur' : vivant ? 'actif' : 'fait',
        },
      ])
    }
  })
  // Entre deux étapes : les outils ont fini, le modèle reprend la main avant que la nouvelle étape n'apparaisse
  const derniere = cols[cols.length - 1]
  if (enCours && etapes.at(-1)?.toolCalls?.length && derniere.every((b) => b.etat === 'fait' || b.etat === 'erreur' || b.etat === 'refuse'))
    cols.push([{ id: 'suite', titre: 'Suite', detail: 'le modèle reprend…', icone: Brain, etat: 'actif' }])
  return cols
}

type Place = Bloc & { x: number; y: number; col: number }
type Lien = { id: string; d: string; etat: Etat }

/** Place chaque bloc (centre de son carré) et trace les liens courbes entre deux colonnes voisines. */
function disposer(cols: Bloc[][]) {
  const plusHaute = Math.max(...cols.map((c) => c.length))
  const hauteur = MARGE * 2 + (plusHaute - 1) * ECART_Y + CARRE + HAUT_TEXTE
  const largeur = MARGE * 2 + (cols.length - 1) * ECART_X + TEXTE
  const places: Place[][] = cols.map((c, ci) =>
    c.map((b, bi) => ({
      ...b,
      col: ci,
      x: MARGE + ci * ECART_X + TEXTE / 2,
      y: MARGE + CARRE / 2 + ((plusHaute - c.length) * ECART_Y) / 2 + bi * ECART_Y,
    })),
  )
  const liens: Lien[] = []
  for (let ci = 0; ci + 1 < places.length; ci++) {
    const a = places[ci]
    const b = places[ci + 1]
    // Beaucoup de blocs des deux côtés : chacun vers son vis-à-vis plutôt qu'un écheveau de liens
    const tous = a.length === 1 || b.length === 1 || a.length * b.length <= 9
    for (const [i, s] of a.entries())
      for (const [j, t] of b.entries()) {
        if (!tous && j !== Math.min(i, b.length - 1)) continue
        const x1 = s.x + CARRE / 2
        const x2 = t.x - CARRE / 2
        const dx = (x2 - x1) * 0.55
        // L'état du lien : celui du bloc où il arrive, si celui d'où il part a fini
        const etat: Etat = s.etat === 'fait' || s.etat === 'erreur' || s.etat === 'refuse' ? t.etat : 'attente'
        liens.push({ id: `${s.id}>${t.id}`, d: `M ${x1} ${s.y} C ${x1 + dx} ${s.y}, ${x2 - dx} ${t.y}, ${x2} ${t.y}`, etat })
      }
  }
  return { places: places.flat(), liens, largeur, hauteur }
}

const BADGES: Partial<Record<Etat, LucideIcon>> = { fait: Check, erreur: X, refuse: X, accord: Hand }

const memesEtapes = (a: Message[], b: Message[]) => a === b || (a.length === b.length && a.every((m, i) => m === b[i]))

// Redessinée seulement quand une de ses étapes change (pas à chaque image d'une réponse qui s'écrit ailleurs)
export const Deroule = memo(function Deroule({ demande, etapes, enCours }: { demande: Message; etapes: Message[]; enCours: boolean }) {
  const [ouvert, setOuvert] = useState(true)
  const vue = useRef<HTMLDivElement>(null)
  const cols = colonnes(demande, etapes, enCours)
  const signature = JSON.stringify(cols.map((c) => c.map((b) => [b.id, b.etat, b.detail, b.titre])))
  const { places, liens, largeur, hauteur } = useMemo(() => disposer(cols), [signature]) // eslint-disable-line react-hooks/exhaustive-deps

  const actions = etapes.reduce((n, m) => n + (m.toolCalls?.length ?? 0), 0)
  const enAttente = places.some((p) => p.etat === 'accord')
  const actif = places.find((p) => p.etat === 'actif' || p.etat === 'accord')
  const resume = [
    `${actions} action${actions > 1 ? 's' : ''}`,
    enAttente ? 'attend votre accord' : enCours ? (actif ? `${actif.titre.toLowerCase()} en cours` : 'en cours') : places.some((p) => p.etat === 'erreur') ? 'terminé, avec une erreur' : 'terminé',
  ].join(' · ')

  // La vue suit l'étape en cours (ou la dernière), comme une caméra
  const cible = actif ?? places[places.length - 1]
  useEffect(() => {
    const el = vue.current
    if (!el || !cible) return
    if (cible.x < el.scrollLeft + 80 || cible.x > el.scrollLeft + el.clientWidth - 80) el.scrollTo({ left: Math.max(0, cible.x - el.clientWidth / 2), behavior: 'smooth' })
  }, [cible?.id, cible?.etat, ouvert]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className={`deroule${enCours ? ' is-vivant' : ''}`}>
      <button type="button" className="deroule-tete" onClick={() => setOuvert(!ouvert)} aria-expanded={ouvert}>
        <span className={`deroule-puce is-${enAttente ? 'accord' : enCours ? 'actif' : 'fait'}`} />
        <span className="label-sm">Vue d’ensemble</span>
        <span className="caption muted ellipsis">{resume}</span>
        <span className="spacer" />
        <ChevronDown size={14} className={`deroule-chevron${ouvert ? ' is-open' : ''}`} />
      </button>
      {ouvert && (
        <div className="deroule-vue" ref={vue}>
          <div className="deroule-toile" style={{ width: largeur, height: hauteur }}>
            <svg className="deroule-liens" width={largeur} height={hauteur} aria-hidden="true">
              {liens.map((l, k) => (
                <g key={l.id}>
                  <path className={`deroule-lien is-${l.etat}`} d={l.d} />
                  {/* La lueur : en boucle vers une étape en cours, une seule fois vers une étape qui vient de finir (les
                      liens déjà faits, à l'ouverture d'une conversation, s'allument l'un après l'autre) */}
                  {(l.etat === 'actif' || l.etat === 'accord' || l.etat === 'fait') && (
                    <path
                      key={l.etat}
                      className={`deroule-comete is-${l.etat}`}
                      d={l.d}
                      pathLength={100}
                      style={l.etat === 'fait' ? { animationDelay: `${Math.min(k, 14) * 0.07}s` } : undefined}
                    />
                  )}
                </g>
              ))}
            </svg>
            {places.map((p) => {
              const Icone = p.icone
              const Badge = BADGES[p.etat]
              return (
                <button
                  type="button"
                  key={p.id}
                  className={`deroule-bloc is-${p.etat}${p.outil ? ' is-outil' : ''}`}
                  style={{ left: p.x - TEXTE / 2, top: p.y - CARRE / 2, width: TEXTE }}
                  title={p.detail ? `${p.titre} — ${p.detail}` : p.titre}
                  onClick={() => p.outil && document.getElementById(`outil-${p.outil}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })}
                >
                  <span className="deroule-carre" style={{ width: CARRE, height: CARRE }}>
                    <Icone size={21} strokeWidth={1.6} />
                    {Badge && (
                      <span className="deroule-badge">
                        <Badge size={9} strokeWidth={3} />
                      </span>
                    )}
                  </span>
                  <span className="deroule-titre ellipsis">{p.titre}</span>
                  {p.detail && <span className="deroule-detail ellipsis">{p.detail}</span>}
                </button>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}, (a, b) => a.demande === b.demande && a.enCours === b.enCours && memesEtapes(a.etapes, b.etapes))

/**
 * Les étapes du tour qui commence au message de l'utilisateur `i` : les réponses de l'IA jusqu'au prochain message de
 * l'utilisateur (ceux écrits pendant qu'elle travaillait font partie du tour). null si le tour ne se sert d'aucun outil.
 */
export function etapesDuTour(messages: Message[], i: number): Message[] | null {
  if (messages[i]?.role !== 'user' || messages[i].midTurn || messages[i].relance) return null
  const etapes: Message[] = []
  for (let j = i + 1; j < messages.length; j++) {
    const m = messages[j]
    if (m.role === 'user') {
      if (m.midTurn || m.relance) continue
      break
    }
    etapes.push(m)
  }
  return etapes.some((m) => m.toolCalls?.length) ? etapes : null
}
