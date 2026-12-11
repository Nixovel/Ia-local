// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mode mémoire du moteur de Lumen (modèles « lumen/… ») : un seul état pour toute l'interface — Réglages, sélecteur de
 * modèles, page « Modèles locaux » et carte du runtime de la barre latérale. Changer le mode ici le change partout.
 *
 * API du serveur de Lumen (agent/strata.ts, qui s'appuie sur changerMemoire d'agent/moteurs.ts) :
 *   GET  /lumen/api/reglages                → {"memoire": "auto"|"rapide"|"econome"} (par défaut « auto » sous macOS,
 *                                             « rapide » ailleurs : agent/moteurs.ts)
 *   POST /lumen/api/reglages {"memoire": m} → {"memoire", "applique"?: true}  changé à chaud, moteur en marche
 *                                             {"memoire", "redemarrage"?: true} en secours : moteur redémarré
 *                                             {"memoire", "note"?}            moteur arrêté ou lancé hors de Lumen,
 *                                                                             ou trop ancien pour « auto » (en econome)
 *                                             4xx/5xx {"error", "memoire"?}   (5xx : réglage gardé malgré l'échec)
 * Le mode est lu au premier affichage, quand la fenêtre revient au premier plan et pour chaque nouvel abonné si la
 * dernière lecture date ; après un changement, la liste et la mémoire des modèles sont relues (refreshRuntime :
 * /api/tags et /api/ps), pour que badges « Trop lourd » et mémoire occupée suivent tout de suite.
 */
import { useSyncExternalStore } from 'react'
import { toast, useStore } from '../store'

/**
 * auto : econome tant que le Mac manque de mémoire, grandit jusqu'au mode rapide quand elle est vraiment libre et la rend
 * dès que d'autres applications en ont besoin (moteur/lumen_moteur/pression.py) ; sur PC, il vaut econome.
 */
export type ModeMemoire = 'auto' | 'rapide' | 'econome'

export type EtatMemoire = {
  /** Mode enregistré, null tant qu'il n'est pas connu. */
  mode: ModeMemoire | null
  etat: 'chargement' | 'pret' | 'indisponible' | 'changement'
  /** Mode demandé, pendant un changement. */
  cible?: ModeMemoire
}

/** Textes des trois modes (mémoire indicative mesurée sur un Mac M5 de 32 Go le 2026-11-26). */
export const MODES_MEMOIRE: Record<ModeMemoire, { nom: string; memoire: string; detail: string }> = {
  auto: {
    nom: 'Auto',
    memoire: '≈ 12 à 20 Go',
    detail:
      "Économe tant que le Mac manque de mémoire ; grandit jusqu'au mode rapide quand elle est vraiment libre, et la rend dès que d'autres applications en ont besoin, sans jamais faire échanger le Mac sur le disque. Sur PC (Windows, Linux), il reste économe.",
  },
  rapide: {
    nom: 'Rapide',
    memoire: '≈ 20 Go',
    detail:
      "Garde beaucoup d'experts en mémoire : ≈ 15 à 16 mots/s (Qwen3.8-Flash-Next et CYBER-FROST). À choisir quand rien d'autre de lourd ne tourne.",
  },
  econome: {
    nom: 'Économe',
    memoire: '≈ 12 à 14 Go',
    detail:
      "Garde moins d'experts en mémoire et en relit davantage sur le SSD : ≈ 12 mots/s sur Qwen3.8-Flash-Next, ≈ 11 sur CYBER-FROST, et de la place pour les autres applications.",
  },
}
export const ORDRE_MODES: readonly ModeMemoire[] = ['auto', 'rapide', 'econome']

const URL_REGLAGES = '/lumen/api/reglages'
/** Au-delà, un nouvel abonné (sélecteur ouvert, page affichée) relit le mode : il a pu changer ailleurs. */
const LECTURE_PERIMEE_MS = 15_000

const estMode = (v: unknown): v is ModeMemoire => v === 'auto' || v === 'rapide' || v === 'econome'

let courant: EtatMemoire = { mode: null, etat: 'chargement' }
const abonnes = new Set<() => void>()
let derniereLecture = 0
let lectureEnCours: Promise<void> | null = null
/** Change à chaque écriture : une lecture partie avant ou pendant un changement est ignorée (pas de retour en arrière). */
let generation = 0

/** Publie un nouvel état ; rien ne se redessine s'il est identique (pas de clignotement). */
function publier(suivant: EtatMemoire) {
  if (suivant.mode === courant.mode && suivant.etat === courant.etat && suivant.cible === courant.cible) return
  courant = suivant
  abonnes.forEach((f) => f())
}

/** Relit le mode enregistré, sans repasser par « chargement » une fois qu'il est connu. */
export function relireModeMemoire(): Promise<void> {
  if (lectureEnCours) return lectureEnCours
  const g = generation
  derniereLecture = Date.now()
  lectureEnCours = fetch(URL_REGLAGES, { cache: 'no-store', signal: AbortSignal.timeout(5000) })
    .then((r) => (r.ok ? (r.json() as Promise<{ memoire?: unknown }>) : Promise.reject(new Error(String(r.status)))))
    .then((d) => {
      if (g !== generation || courant.etat === 'changement') return
      // Mode inconnu (serveur d'une autre version) : « rapide », le défaut d'avant « auto »
      publier({ mode: estMode(d.memoire) ? d.memoire : 'rapide', etat: 'pret' })
    })
    .catch(() => {
      // Serveur sans /lumen, ou qui redémarre : on garde le dernier mode connu s'il y en a un
      if (g === generation && courant.mode === null) publier({ mode: null, etat: 'indisponible' })
    })
    .finally(() => {
      lectureEnCours = null
    })
  return lectureEnCours
}

const auPremierPlan = () => {
  if (!document.hidden) void relireModeMemoire()
}

function abonner(f: () => void) {
  abonnes.add(f)
  if (abonnes.size === 1) {
    window.addEventListener('focus', auPremierPlan)
    document.addEventListener('visibilitychange', auPremierPlan)
  }
  if (Date.now() - derniereLecture > LECTURE_PERIMEE_MS) void relireModeMemoire()
  return () => {
    abonnes.delete(f)
    if (!abonnes.size) {
      window.removeEventListener('focus', auPremierPlan)
      document.removeEventListener('visibilitychange', auPremierPlan)
    }
  }
}

/** Mode mémoire du moteur de Lumen, partagé par toutes les vues. */
export const useMemoireMoteur = (): EtatMemoire => useSyncExternalStore(abonner, () => courant, () => courant)
export const etatMemoireMoteur = (): EtatMemoire => courant

/**
 * Change le mode. La promesse se résout quand le serveur a répondu : tout de suite si le moteur est arrêté ou change à
 * chaud, après son redémarrage sinon. Un message dit ce qui s'est passé.
 */
export async function changerModeMemoire(mode: ModeMemoire): Promise<void> {
  if (courant.etat !== 'pret' || courant.mode === mode) return
  let enregistre = courant.mode
  let incertain = false
  generation++
  publier({ mode: enregistre, etat: 'changement', cible: mode })
  try {
    const r = await fetch(URL_REGLAGES, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ memoire: mode }),
    })
    const d = (await r.json().catch(() => ({}))) as { memoire?: unknown; applique?: boolean; redemarrage?: boolean; note?: string; error?: string }
    if (!r.ok) {
      // 502/503/504 : le redémarrage a échoué, mais le réglage est enregistré
      if (estMode(d.memoire)) enregistre = d.memoire
      toast(d.error ? d.error.replace(/\s*\n\s*/g, ' ') : "Impossible d'enregistrer le mode du moteur de Lumen", 'danger')
      return
    }
    enregistre = estMode(d.memoire) ? d.memoire : mode
    const nom = MODES_MEMOIRE[enregistre].nom.toLowerCase()
    // Appliqué avec une note : « auto » demandé à un moteur trop ancien, passé en econome
    if (d.applique) toast(d.note ?? `Mode ${nom} appliqué`, d.note ? 'neutral' : 'success')
    else if (d.redemarrage) toast(`Mode ${nom} enregistré : le moteur de Lumen redémarre avec ce réglage`, 'success')
    else if (d.note) toast(d.note, 'neutral')
    else toast(`Mode ${nom} enregistré : il servira au prochain démarrage du moteur de Lumen`, 'success')
  } catch {
    incertain = true // réponse perdue : le serveur a peut-être enregistré quand même
    toast("Impossible d'enregistrer le mode du moteur de Lumen", 'danger')
  } finally {
    generation++
    derniereLecture = Date.now()
    publier({ mode: enregistre, etat: enregistre ? 'pret' : 'indisponible' })
    if (incertain) void relireModeMemoire()
    // Mémoire occupée et badges « Trop lourd » : relus tout de suite, puis une fois l'empreinte du moteur stabilisée
    void useStore.getState().refreshRuntime(true)
    window.setTimeout(() => void useStore.getState().refreshRuntime(), 3000)
  }
}
