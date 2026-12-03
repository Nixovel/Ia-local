// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Téléchargement de modèles, partagé par la page Modèles, l'accueil et l'agent : tout passe par le moteur de Lumen
// (/lumen/api/pull, agent/telechargement.ts, depuis Hugging Face). Un modèle du catalogue (CATALOGUE_MOTEUR,
// src/lib/hardware.ts) part avec sa source figée et ses empreintes ; un autre nom (« hf.co/owner/repo:Q4_K_M », adresse
// huggingface.co) est donné tel quel au module de téléchargement. Les téléchargements continuent même si l'on change de
// vue (état dans le store).
import { toast, useStore } from '../store'
import { CATALOGUE_MOTEUR, demandeMoteur } from './hardware'
import { formatBytes } from './format'
import { isPcModel, ollama, PC_PREFIX, type PullProgress } from './ollama'
import { prettyName } from './models'

const controllers = new Map<string, AbortController>()
const running = new Map<string, Promise<PullResult>>()

export type PullResult = { ok: boolean; error?: string }

const STATUS_FR = (s: string) =>
  s === 'pulling manifest' ? 'Récupération du manifeste'
  : s.startsWith('pulling') ? 'Téléchargement'
  : s.startsWith('verifying') ? 'Vérification'
  : s.startsWith('writing') ? 'Finalisation'
  : s === 'success' ? 'Terminé' : s

/** Débit et temps restant en plus, ou ce qui se passe (coupure, reprise, préparation du modèle). */
function statutMoteur(p: PullProgress): string {
  if (p.evenement === 'nouvel_essai') return 'Connexion coupée : reprise dans un instant'
  if (p.evenement === 'reprise') return 'Reprise du téléchargement'
  if (p.evenement === 'preparation') return 'Préparation du modèle'
  const base = STATUS_FR(p.status)
  if (p.evenement !== 'progression' || !p.vitesse) return base
  const reste = p.restant_s == null ? '' : p.restant_s < 90 ? ` · encore ${Math.max(1, Math.round(p.restant_s))} s` : ` · encore ${Math.round(p.restant_s / 60)} min`
  return `${base} · ${formatBytes(p.vitesse)}/s${reste}`
}

/** Titre à afficher pour un téléchargement : celui du catalogue du moteur, sinon le nom du modèle simplifié. Sur le PC
 *  distant (« pc/… ») : « PC · » devant. */
export const pullTitle = (name: string): string => {
  if (isPcModel(name)) return `PC · ${pullTitle(name.slice(PC_PREFIX.length))}`
  return CATALOGUE_MOTEUR.find((m) => m.name === name)?.titre ?? prettyName(name)
}

/** L'entrée du catalogue que désigne `name` : son nom dans Lumen, son titre (« Qwen3.5 4B ») ou son dépôt. */
export const entreeCatalogue = (name: string) => {
  const n = name.trim().toLowerCase().replace(/^hf\.co\//, '')
  return CATALOGUE_MOTEUR.find((m) => m.name === name.trim() || m.titre.toLowerCase() === n || m.depot.toLowerCase() === n)
}

/** Lance (ou rejoint) le téléchargement d'un modèle et attend sa fin. */
export function startPull(raw: string): Promise<PullResult> {
  const name = raw.trim()
  if (!name) return Promise.resolve({ ok: false, error: 'Nom de modèle vide' })
  const existing = running.get(name)
  if (existing) return existing
  const p = doPull(name).finally(() => running.delete(name))
  running.set(name, p)
  return p
}

export const cancelPull = (name: string) => controllers.get(name)?.abort()

async function doPull(name: string): Promise<PullResult> {
  const { setPull, refreshRuntime } = useStore.getState()
  const ctrl = new AbortController()
  controllers.set(name, ctrl)
  setPull(name, { status: 'Préparation…' })
  // Catalogue : sa source Hugging Face figée et ses empreintes ; sinon le nom tel quel (source pour le module). Sur le
  // PC distant (« pc/lumen/… », s'il le permet à cet ordinateur) : la même entrée du catalogue, téléchargée par le PC
  const surPc = isPcModel(name)
  const nomMoteur = surPc ? name.slice(PC_PREFIX.length) : name
  const moteur = CATALOGUE_MOTEUR.find((m) => m.name === nomMoteur)
  let lastPct = -1
  let lastStatus = ''
  try {
    await ollama.pull(
      name,
      (p) => {
        const status = statutMoteur(p)
        const pct = p.total ? Math.floor(((p.completed ?? 0) / p.total) * 200) : -1
        if (pct === lastPct && status === lastStatus) return
        lastPct = pct
        lastStatus = status
        setPull(name, { status, completed: p.completed, total: p.total })
      },
      ctrl.signal,
      moteur ? demandeMoteur(moteur) : undefined,
    )
    setPull(name, null)
    toast(surPc ? `${moteur?.titre ?? prettyName(name)} est prêt sur le PC distant` : `${moteur?.titre ?? prettyName(name)} est prêt pour le moteur de Lumen`, 'success')
    await refreshRuntime(true)
    return { ok: true }
  } catch (e) {
    if ((e as Error).name === 'AbortError') {
      setPull(name, null)
      toast('Téléchargement annulé : il reprendra là où il s’est arrêté')
      return { ok: false, error: 'Téléchargement annulé' }
    }
    setPull(name, { status: 'Erreur', error: (e as Error).message })
    return { ok: false, error: (e as Error).message }
  } finally {
    controllers.delete(name)
  }
}
