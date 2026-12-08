// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Ce que l'interface dit du moteur quand le modèle n'est pas prêt, d'après GET <chemin>/api/etat (agent/moteurs.ts) :
 * il démarre, il sort de veille (arrêté après son keep_alive sans message, 30 min par défaut), il s'est arrêté de
 * lui-même (code, signal) ou n'a pas pu démarrer. Dans tous ces cas il redémarre tout seul au message suivant : sans
 * ces mots, « Aucun modèle en mémoire » ou une longue attente avaient l'air d'une panne, et on relançait Lumen.
 */
import type { EtatMoteurs } from './ollama'
import { prettyName, type Tone } from './models'

export type Situation = { etiquette: string; detail: string; ton: Tone; pulse?: boolean }

const heure = (iso: string) => {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? '' : ` à ${d.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })}`
}

const cause = (a: { code?: number | null; signal?: string | null }) =>
  a.signal ? `signal ${a.signal}` : a.code !== null && a.code !== undefined ? `code ${a.code}` : 'cause inconnue'

/**
 * État du moteur pour la barre latérale : null s'il n'y a rien à dire de plus que « Moteur local actif » (un modèle est
 * chargé, ou le dernier arrêt a été demandé : « Décharger », place faite à un autre modèle).
 */
export function situationMoteur(etat: EtatMoteurs | undefined, charge: boolean): Situation | null {
  const d = etat?.demarrages[0]
  if (d) {
    return {
      etiquette: d.apres === 'inactivite' ? 'Le moteur sort de veille…' : 'Le moteur démarre…',
      detail: `Chargement de ${prettyName(d.name)} en mémoire…`,
      ton: 'info',
      pulse: true,
    }
  }
  if (charge) return null
  const a = etat?.arrets[0]
  if (a?.raison === 'inactivite') {
    return {
      etiquette: 'Moteur en veille',
      detail: `${prettyName(a.name)} s’est mis en veille${heure(a.quand)}, faute de message. Il redémarre tout seul au prochain message.`,
      ton: 'neutral',
    }
  }
  if (a?.raison === 'mort') {
    return {
      etiquette: 'Moteur arrêté',
      detail: `${prettyName(a.name)} s’est arrêté de lui-même${heure(a.quand)} (${cause(a)}). Il redémarre tout seul au prochain message.`,
      ton: 'danger',
    }
  }
  if (a?.raison === 'echec') {
    return { etiquette: 'Démarrage impossible', detail: `${prettyName(a.name)} n’a pas pu démarrer${heure(a.quand)} : ${a.texte}`, ton: 'danger' }
  }
  return null
}

/** Texte d'une réponse qui attend son modèle pas encore chargé : un redémarrage après une veille ou un arrêt se dit. */
export function attenteModele(etat: EtatMoteurs | undefined, model: string): string {
  const nom = prettyName(model)
  const apres = etat?.demarrages.find((x) => x.name === model)?.apres ?? etat?.arrets.find((x) => x.name === model)?.raison
  if (apres === 'inactivite') return `${nom} était en veille : le moteur redémarre…`
  if (apres === 'mort') return `Le moteur s’était arrêté : il redémarre ${nom}…`
  return `Chargement de ${nom} en mémoire…`
}
