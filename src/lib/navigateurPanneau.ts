// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Panneau « Navigateur » (à côté du chat) : l'onglet que l'IA pilote (outils browser_*, agent/navigation.ts), en direct.
// Ouvert ou non ; gardé à part du store principal, comme l'écran du labo (lib/labScreen.ts).
import { create } from 'zustand'
import { useStore } from '../store'
import { useLabScreen } from './labScreen'

type PanneauNavigateur = {
  open: boolean
  /** L'utilisateur a fermé le panneau : on ne le rouvre plus tout seul (jusqu'à ce qu'il le rouvre lui-même). */
  dismissed: boolean
  show: () => void
  close: () => void
  /** L'IA agit dans son onglet : on le montre, sauf si l'utilisateur a fermé le panneau. */
  auto: () => void
}

export const usePanneauNavigateur = create<PanneauNavigateur>((set, get) => ({
  open: false,
  dismissed: false,
  show: () => {
    useStore.getState().openPanel(null)
    if (useLabScreen.getState().open) useLabScreen.setState({ open: false })
    set({ open: true, dismissed: false })
  },
  close: () => set({ open: false, dismissed: true }),
  auto: () => {
    const s = get()
    if (s.dismissed || s.open) return
    useStore.getState().openPanel(null)
    set({ open: true })
  },
}))
