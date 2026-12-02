// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Messages écrits pendant que l'IA travaille : ils attendent ici, puis lui sont remis entre deux étapes (voir generate
// dans chat.ts), sans l'arrêter. Rien n'est enregistré : c'est un état d'attente de quelques secondes ou minutes.
import { create } from 'zustand'
import type { Attachment } from '../store'

export type Queued = { id: string; text: string; attachments: Attachment[] }

export const useQueue = create<{ byConv: Record<string, Queued[]> }>(() => ({ byConv: {} }))

const NONE: Queued[] = []
export const queuedFor = (byConv: Record<string, Queued[]>, convId: string | null) => (convId && byConv[convId]) || NONE

export function enqueue(convId: string, q: Queued) {
  useQueue.setState((s) => ({ byConv: { ...s.byConv, [convId]: [...(s.byConv[convId] ?? []), q] } }))
}

/** Retire un message de la file (l'utilisateur le reprend) et le rend. */
export function unqueue(convId: string, id: string): Queued | undefined {
  const q = useQueue.getState().byConv[convId]?.find((m) => m.id === id)
  if (q) useQueue.setState((s) => ({ byConv: { ...s.byConv, [convId]: (s.byConv[convId] ?? []).filter((m) => m.id !== id) } }))
  return q
}

/** Vide la file d'une conversation et rend ce qu'elle contenait. */
export function takeQueue(convId: string): Queued[] {
  const q = useQueue.getState().byConv[convId] ?? NONE
  if (q.length)
    useQueue.setState((s) => {
      const { [convId]: _, ...rest } = s.byConv
      return { byConv: rest }
    })
  return q
}
