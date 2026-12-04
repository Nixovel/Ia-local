// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le robot 3D de l'accueil (src/lib/robot3d.ts ; maquette : Claude Design, « Lumen — robot 3D de l'accueil »). Il se
 * tient au-dessus de la zone de saisie et la tient de ses deux mains : ses doigts passent devant son bord haut, le reste
 * de son corps derrière. Sa tête suit le curseur ; quand on écrit, il baisse les yeux vers le texte et sourit.
 * La toile ne capte aucun clic (pointer-events: none). Sans WebGL : surEchec(), et l'accueil garde son titre.
 */
import { useEffect, useRef, type RefObject } from 'react'
import { monterRobot, type Robot } from '../lib/robot3d'
import './Robot.css'

export function RobotAccueil({ bloc, surEchec }: { bloc: RefObject<HTMLElement | null>; surEchec: () => void }) {
  const toile = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const t = toile.current
    const b = bloc.current
    if (!t || !b) return
    let robot: Robot | null = null
    try {
      robot = monterRobot(t)
    } catch {
      robot = null
    }
    if (!robot) {
      surEchec()
      return
    }
    const r = robot
    // Les mains sur le bord haut de la zone de saisie, de part et d'autre de son centre
    const poser = () => {
      const a = t.getBoundingClientRect()
      const c = b.getBoundingClientRect()
      const bord = c.top - a.top
      const centre = c.left + c.width / 2 - a.left
      const ecart = Math.min(170, c.width * 0.24)
      r.poserMains({ x: centre - ecart, y: bord + 4 }, { x: centre + ecart, y: bord + 4 }, bord)
    }
    poser()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(poser) : null
    ro?.observe(b)
    ro?.observe(t)
    const suivre = (e: PointerEvent) => {
      const a = t.getBoundingClientRect()
      r.regarder({ x: e.clientX - a.left, y: e.clientY - a.top })
    }
    const quitter = () => r.regarder(null)
    const ecrire = () => r.ecrire(true)
    const relever = (e: FocusEvent) => {
      if (!b.contains(e.relatedTarget as Node | null)) r.ecrire(false)
    }
    window.addEventListener('pointermove', suivre)
    document.documentElement.addEventListener('pointerleave', quitter)
    window.addEventListener('resize', poser)
    b.addEventListener('focusin', ecrire)
    b.addEventListener('focusout', relever)
    // Déjà dans la zone de saisie à l'ouverture (autoFocus)
    if (b.contains(document.activeElement)) r.ecrire(true)
    return () => {
      window.removeEventListener('pointermove', suivre)
      document.documentElement.removeEventListener('pointerleave', quitter)
      window.removeEventListener('resize', poser)
      b.removeEventListener('focusin', ecrire)
      b.removeEventListener('focusout', relever)
      ro?.disconnect()
      r.arreter()
    }
  }, [bloc, surEchec])

  return (
    <div className="robot-accueil" aria-hidden="true">
      <canvas ref={toile} className="robot-toile" />
    </div>
  )
}
