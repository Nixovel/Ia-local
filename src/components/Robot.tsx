// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le robot 3D de Lumen (src/lib/robot3d.ts ; maquette : Claude Design, « Lumen — robot 3D de l'accueil »), qui vit
 * selon ce que fait l'IA (src/lib/robotEtat.ts : écoute, réflexion, écriture, recherche web, calcul, action, accord,
 * erreur, réussite).
 *  - RobotAccueil : au-dessus de la zone de saisie de l'accueil, qu'il tient de ses deux mains : ses doigts passent
 *    devant son bord haut, le reste de son corps derrière. Sa tête et ses yeux suivent le curseur ; quand on tape, il
 *    baisse les yeux vers le texte et sourit. Sans WebGL : surEchec(), et l'accueil garde son titre.
 *  - RobotMini : la petite version pendant une conversation, à droite de la zone de saisie s'il y a la place
 *    (usePlaceRobot), sinon sa tête seule dans la barre du haut. Mêmes états. Réglage « Petit robot » (ReglageRobot,
 *    store : robotMini). Sans WebGL, il n'apparaît pas.
 * Une seule toile WebGL à la fois : l'accueil et la conversation ne s'affichent jamais ensemble, et React détruit
 * l'ancienne toile (contexte compris) avant de monter la nouvelle. Les toiles ne captent aucun clic
 * (pointer-events: none) et apparaissent en fondu une fois leur première image dessinée.
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react'
import { useStore } from '../store'
import { monterRobot, type EtatRobot, type Robot } from '../lib/robot3d'
import { useEtatRobot } from '../lib/robotEtat'
import './Robot.css'

/** Donne l'état courant au robot (et à un robot remonté, par exemple au rechargement à chaud). */
function useEtatVers(robot: RefObject<Robot | null>): RefObject<EtatRobot> {
  const etat = useEtatRobot()
  const dernier = useRef<EtatRobot>(etat)
  dernier.current = etat
  useEffect(() => {
    robot.current?.etat(etat)
  }, [robot, etat])
  return dernier
}

export function RobotAccueil({ bloc, surEchec }: { bloc: RefObject<HTMLElement | null>; surEchec: () => void }) {
  const toile = useRef<HTMLCanvasElement>(null)
  const robot = useRef<Robot | null>(null)
  const etat = useEtatVers(robot)
  const [pret, setPret] = useState(false)

  useEffect(() => {
    const t = toile.current
    const b = bloc.current
    if (!t || !b) return
    let r: Robot | null = null
    try {
      r = monterRobot(t, { cadrage: 'accueil', pret: () => setPret(true), perdu: surEchec })
    } catch {
      r = null
    }
    if (!r) {
      surEchec()
      return
    }
    const rb = r
    robot.current = rb
    rb.etat(etat.current)
    // Les mains sur le bord haut de la zone de saisie, de part et d'autre de son centre
    const poser = () => {
      const a = t.getBoundingClientRect()
      const c = b.getBoundingClientRect()
      const bord = c.top - a.top
      const centre = c.left + c.width / 2 - a.left
      const ecart = Math.min(170, c.width * 0.24)
      rb.poserMains({ x: centre - ecart, y: bord + 4 }, { x: centre + ecart, y: bord + 4 }, bord)
    }
    poser()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(poser) : null
    ro?.observe(b)
    ro?.observe(t)
    const suivre = (e: PointerEvent) => {
      const a = t.getBoundingClientRect()
      rb.regarder({ x: e.clientX - a.left, y: e.clientY - a.top })
    }
    const quitter = () => rb.regarder(null)
    window.addEventListener('pointermove', suivre)
    document.documentElement.addEventListener('pointerleave', quitter)
    window.addEventListener('resize', poser)
    return () => {
      window.removeEventListener('pointermove', suivre)
      document.documentElement.removeEventListener('pointerleave', quitter)
      window.removeEventListener('resize', poser)
      ro?.disconnect()
      robot.current = null
      rb.arreter()
      setPret(false)
    }
    // monterRobot en dépendance : une nouvelle version du robot (rechargement à chaud) remplace l'ancienne à l'écran
  }, [bloc, surEchec, etat, monterRobot])

  return (
    <div className="robot-accueil" aria-hidden="true">
      <canvas ref={toile} className={`robot-toile${pret ? ' is-pret' : ''}`} />
    </div>
  )
}

/** À partir de cette largeur de la colonne de discussion, le petit robot tient à droite de la zone de saisie (712 px). */
const COTE_OUI = 1100
const COTE_NON = 1076

/**
 * Où mettre le petit robot : « cote » (à droite de la zone de saisie) ou « barre » (barre du haut), selon la largeur de
 * la colonne `col` (un écart entre les deux seuils évite qu'il ne saute d'une place à l'autre). null avant la mesure.
 */
export function usePlaceRobot(col: RefObject<HTMLElement | null>): 'cote' | 'barre' | null {
  const [place, setPlace] = useState<'cote' | 'barre' | null>(null)
  useLayoutEffect(() => {
    const el = col.current
    if (!el) return
    const mesurer = () => {
      const w = el.clientWidth
      setPlace((p) => (w >= COTE_OUI ? 'cote' : w < COTE_NON ? 'barre' : (p ?? 'barre')))
    }
    mesurer()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(mesurer) : null
    ro?.observe(el)
    return () => ro?.disconnect()
  }, [col])
  return place
}

export function RobotMini({ place }: { place: 'cote' | 'barre' }) {
  const actif = useStore((s) => s.robotMini)
  const [echec, setEchec] = useState(false)
  const surEchec = useCallback(() => setEchec(true), [])
  if (!actif || echec) return null
  return <RobotMiniToile place={place} surEchec={surEchec} />
}

function RobotMiniToile({ place, surEchec }: { place: 'cote' | 'barre'; surEchec: () => void }) {
  const toile = useRef<HTMLCanvasElement>(null)
  const robot = useRef<Robot | null>(null)
  const etat = useEtatVers(robot)
  const [pret, setPret] = useState(false)

  useEffect(() => {
    const t = toile.current
    if (!t) return
    let r: Robot | null = null
    try {
      r = monterRobot(t, { cadrage: place === 'cote' ? 'buste' : 'tete', pret: () => setPret(true), perdu: surEchec })
    } catch {
      r = null
    }
    if (!r) {
      surEchec()
      return
    }
    const rb = r
    robot.current = rb
    rb.etat(etat.current)
    // Repères : la zone de saisie (regardée quand on tape) et le fil (regardé pendant que la réponse s'écrit)
    const col = t.closest('.chat-col')
    const reperer = () => {
      const a = t.getBoundingClientRect()
      const s = col?.querySelector('.composer-wrap > .composer, .composer-wrap > .voice-dock')?.getBoundingClientRect()
      const f = col?.querySelector('.thread')?.getBoundingClientRect()
      rb.reperes({
        saisie: s ? { x: s.left + s.width * 0.45 - a.left, y: s.top + s.height * 0.4 - a.top } : null,
        fil: f ? { x: f.left + f.width / 2 - a.left, y: f.top + f.height * 0.6 - a.top } : null,
      })
    }
    reperer()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(reperer) : null
    if (col) ro?.observe(col)
    const suivre = (e: PointerEvent) => {
      const a = t.getBoundingClientRect()
      rb.regarder({ x: e.clientX - a.left, y: e.clientY - a.top })
    }
    const quitter = () => rb.regarder(null)
    window.addEventListener('pointermove', suivre)
    document.documentElement.addEventListener('pointerleave', quitter)
    window.addEventListener('resize', reperer)
    return () => {
      window.removeEventListener('pointermove', suivre)
      document.documentElement.removeEventListener('pointerleave', quitter)
      window.removeEventListener('resize', reperer)
      ro?.disconnect()
      robot.current = null
      rb.arreter()
      setPret(false)
    }
  }, [place, surEchec, etat, monterRobot])

  return (
    <div className={`robot-mini is-${place}`} aria-hidden="true">
      <canvas ref={toile} className={`robot-toile-mini${pret ? ' is-pret' : ''}`} />
    </div>
  )
}

/** Réglages : afficher ou cacher le petit robot pendant les conversations. */
export function ReglageRobot() {
  const actif = useStore((s) => s.robotMini)
  return (
    <section className="dialog-section">
      <span className="label">Robot</span>
      <button type="button" className="toggle-row" onClick={() => useStore.getState().setRobotMini(!actif)} aria-pressed={actif}>
        <span className="toggle-text">
          <span className="label-sm">Petit robot pendant les conversations</span>
          <span className="caption muted">
            À côté de la zone de saisie (ou dans la barre du haut si la fenêtre est étroite), il montre ce que fait l’IA : réflexion,
            recherche web, calcul, action, accord demandé, erreur. Il ne capte aucun clic. Le grand robot de l’accueil reste.
          </span>
        </span>
        <span className={`switch${actif ? ' is-on' : ''}`}>
          <i />
        </span>
      </button>
    </section>
  )
}
