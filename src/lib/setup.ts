// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Assistant d'installation : état du moteur de Lumen et diagnostic complet, via le pont local (agent/bridge.ts).
import { agentInfo } from './agent'

/**
 * État du moteur de Lumen (GET /agent/moteur) : son environnement Python est-il en place (moteur/.venv), où sont ses
 * modèles (~/.lumen/modeles) et combien, et la commande d'installation à lancer dans le dossier de Lumen s'il manque.
 */
export type MoteurStatus = { platform: string; installe: boolean; python: string; dossier: string; modeles: number; commande: string }

export async function bridge(path: string, init: RequestInit = {}) {
  const { token } = await agentInfo()
  return fetch(path, { ...init, headers: { 'Content-Type': 'application/json', 'x-lumen-token': token, ...(init.headers ?? {}) }, cache: 'no-store' })
}

export async function moteurStatus(): Promise<MoteurStatus> {
  const r = await bridge('/agent/moteur')
  if (!r.ok) throw new Error(`Pont local indisponible (${r.status})`)
  return (await r.json()) as MoteurStatus
}

/** Le même diagnostic que « lumen doctor » : Node, dépendances, build, voix, moteur de Lumen, test de l'IA. */
export async function runDoctor(): Promise<{ ok: boolean; output: string }> {
  const r = await bridge('/agent/doctor')
  if (!r.ok) throw new Error(`Pont local indisponible (${r.status})`)
  return (await r.json()) as { ok: boolean; output: string }
}
