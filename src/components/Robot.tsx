// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le robot 3D de l'accueil (src/lib/robot3d.ts ; maquette : Claude Design, « Lumen — robot 3D de l'accueil »). Il se
 * tient au-dessus de la zone de saisie et la tient de ses deux mains : ses doigts passent devant son bord haut, le reste
 * de son corps derrière. Sa tête et ses yeux suivent le curseur ; quand on tape, il baisse les yeux vers le texte et
 * sourit, puis reprend le curseur une seconde et demie après la dernière touche (avoir le curseur de texte dans la zone
 * de saisie ne suffit pas : elle l'a dès l'ouverture).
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
    let pause: ReturnType<typeof setTimeout> | undefined
    const taper = () => {
      r.ecrire(true)
      clearTimeout(pause)
      pause = setTimeout(() => r.ecrire(false), 1500)
    }
    const relever = () => {
      clearTimeout(pause)
      r.ecrire(false)
    }
    window.addEventListener('pointermove', suivre)
    document.documentElement.addEventListener('pointerleave', quitter)
    window.addEventListener('resize', poser)
    b.addEventListener('input', taper)
    b.addEventListener('focusout', relever)
    return () => {
      clearTimeout(pause)
      window.removeEventListener('pointermove', suivre)
      document.documentElement.removeEventListener('pointerleave', quitter)
      window.removeEventListener('resize', poser)
      b.removeEventListener('input', taper)
      b.removeEventListener('focusout', relever)
      ro?.disconnect()
      r.arreter()
    }
    // monterRobot en dépendance : une nouvelle version du robot (rechargement à chaud) remplace l'ancienne à l'écran
  }, [bloc, surEchec, monterRobot])

  return (
    <div className="robot-accueil" aria-hidden="true">
      <canvas ref={toile} className="robot-toile" />
    </div>
  )
}
