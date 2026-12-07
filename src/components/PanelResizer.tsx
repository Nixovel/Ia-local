// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useCallback, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'

const CLE = 'lumen-largeur-panneau'
const MIN = 340
const MARGE_CHAT = 440 // largeur gardée pour la conversation (sa zone de saisie reste entière)

const lire = (): number | null => {
  try {
    const v = Number(localStorage.getItem(CLE))
    return Number.isFinite(v) && v >= MIN ? v : null
  } catch {
    return null
  }
}

/** Largeur du panneau latéral choisie par l'utilisateur (partagée entre l'aperçu et les fichiers), null = par défaut. */
export function usePanelWidth(): [number | null, (w: number | null) => void] {
  const [largeur, setLargeur] = useState<number | null>(lire)
  const changer = useCallback((w: number | null) => {
    setLargeur(w)
    try {
      if (w === null) localStorage.removeItem(CLE)
      else localStorage.setItem(CLE, String(Math.round(w)))
    } catch {
      /* stockage indisponible : la largeur vaut pour cette session */
    }
  }, [])
  return [largeur, changer]
}

/**
 * Poignée sur le bord gauche d'un panneau : glisser pour l'élargir, double-clic pour revenir à la largeur par défaut,
 * flèches gauche/droite au clavier. Pendant le glissement, les iframes ne captent plus la souris.
 */
export function PanelResizer({ onWidth }: { onWidth: (w: number | null) => void }) {
  const debut = useRef<{ x: number; w: number; max: number } | null>(null)

  const borne = (w: number, max: number) => Math.round(Math.min(Math.max(w, MIN), Math.max(MIN, max)))

  const mesurer = (el: HTMLElement) => {
    const panneau = el.parentElement!
    const parent = panneau.parentElement
    return { w: panneau.getBoundingClientRect().width, max: (parent?.getBoundingClientRect().width ?? window.innerWidth) - MARGE_CHAT }
  }

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return
    e.preventDefault()
    const { w, max } = mesurer(e.currentTarget)
    debut.current = { x: e.clientX, w, max }
    e.currentTarget.setPointerCapture(e.pointerId)
    document.documentElement.classList.add('lumen-redim')
  }
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const d = debut.current
    if (!d) return
    onWidth(borne(d.w + (d.x - e.clientX), d.max))
  }
  const fin = (e: PointerEvent<HTMLDivElement>) => {
    if (!debut.current) return
    debut.current = null
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
    document.documentElement.classList.remove('lumen-redim')
  }
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
    e.preventDefault()
    const { w, max } = mesurer(e.currentTarget)
    onWidth(borne(w + (e.key === 'ArrowLeft' ? 40 : -40), max))
  }

  return (
    <div
      className="panel-resizer"
      role="separator"
      aria-orientation="vertical"
      aria-label="Redimensionner le panneau (double-clic : largeur par défaut)"
      title="Glisser pour redimensionner · double-clic : largeur par défaut"
      tabIndex={0}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={fin}
      onPointerCancel={fin}
      onDoubleClick={() => onWidth(null)}
      onKeyDown={onKeyDown}
    />
  )
}
