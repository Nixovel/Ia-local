// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Vérification du code des réponses (lib/verification.ts) : état de chaque réponse (en cours, en correction, « Code
// vérifié » ou erreurs restantes), affiché discrètement sous elle. Gardé à part du store principal ; les résultats
// (pas les états en cours) restent d'une session à l'autre, pour les 300 dernières réponses vérifiées.
import { create } from 'zustand'
import type { EtatVerif } from './verification'

const CLE = 'lumen-verification-code'
const GARDES = 300

function lire(): Record<string, EtatVerif> {
  try {
    const v = JSON.parse(localStorage.getItem(CLE) ?? '{}') as unknown
    return v && typeof v === 'object' ? (v as Record<string, EtatVerif>) : {}
  } catch {
    return {}
  }
}

function ecrire(parMessage: Record<string, EtatVerif>) {
  try {
    const finis = Object.entries(parMessage).filter(([, e]) => e.etat === 'ok' || e.etat === 'erreurs')
    localStorage.setItem(CLE, JSON.stringify(Object.fromEntries(finis.slice(-GARDES))))
  } catch {
    /* stockage indisponible : gardé pour cette session seulement */
  }
}

type VerifState = {
  parMessage: Record<string, EtatVerif>
  /** `null` : retire l'état (réponse sans code vérifiable, pont injoignable). */
  poser: (msgId: string, etat: EtatVerif | null) => void
}

export const useVerif = create<VerifState>((set, get) => ({
  parMessage: typeof localStorage === 'undefined' ? {} : lire(),
  poser: (msgId, etat) => {
    const parMessage = { ...get().parMessage }
    delete parMessage[msgId] // réinséré à la fin : les plus récents sont gardés
    if (etat) parMessage[msgId] = etat
    set({ parMessage })
    if (!etat || etat.etat === 'ok' || etat.etat === 'erreurs') ecrire(parMessage)
  },
}))
