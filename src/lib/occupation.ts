// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// « Ce qui occupe la mémoire » (vue Modèles) : lecture seule, via le pont local (agent/occupation.ts).
import { agentInfo, resetAgentInfo } from './agent'

export type Occupant = { nom: string; octets: number; compresse: number; machine?: string; lumen?: boolean; detail?: string; conseil?: string }
export type Occupation = {
  a: number
  plateforme: string
  total: number
  utilisee: number
  disponible: number
  compressee: number
  pression: 'normale' | 'tendue' | 'critique'
  swap: { utilise: number; total: number; ecritDepuisDemarrage: number; parMinute: number | null }
  flashNext: { niveau: 'ok' | 'attention' | 'ralenti'; texte: string }
  programmes?: Occupant[]
  conteneurs?: Occupant[]
  docker?: 'arrete' | 'indisponible' | 'ok'
}

/**
 * Résumé (≈ 10 ms côté pont) ; detail : programmes et conteneurs en plus (≈ 2 s, gardé 30 s par le pont) ; frais : sans
 * ce cache (juste après une mise en veille).
 */
export async function lireOccupation(detail: boolean, frais = false, retry = true): Promise<Occupation> {
  const { token } = await agentInfo()
  const r = await fetch(`/agent/occupation${detail ? `?detail=1${frais ? '&frais=1' : ''}` : ''}`, { headers: { 'x-lumen-token': token }, cache: 'no-store' })
  if (r.status === 401 && retry) {
    resetAgentInfo()
    return lireOccupation(detail, frais, false)
  }
  if (!r.ok) throw new Error(`Pont local indisponible (${r.status})`)
  return (await r.json()) as Occupation
}
