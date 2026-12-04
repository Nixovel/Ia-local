// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Notifications du système quand Lumen n'est pas sous les yeux (onglet caché, fenêtre derrière une autre, application
 * de bureau réduite) :
 *  - « Réponse prête » : la réponse est finie (src/chat.ts, fin de generate) ;
 *  - « Lumen attend votre accord » : une action de l'agent attend « Autoriser · Refuser » ;
 *  - « Réponse interrompue » : erreur, ou mémoire du modèle pleine (une carte attend un choix).
 * Le texte de la réponse n'y figure jamais (il peut être privé) : seulement le titre de la conversation. Un clic ramène
 * Lumen au premier plan, sur cette conversation.
 *
 * API Notification du navigateur. L'application de bureau du Mac (bureau/mac) la fournit elle-même et la relaie au
 * Centre de notifications ; sous Windows, Edge en mode application la transforme en notification Windows.
 * Réglage : Réglages → « Me prévenir quand une réponse est prête » (store.notifyDone, activé par défaut). Dans un
 * navigateur, il faut aussi son autorisation : ce réglage la demande (les navigateurs exigent un clic).
 */
import { useStore } from '../store'

export type Motif = 'prete' | 'accord' | 'erreur'

const TITRES: Record<Motif, string> = {
  prete: 'Réponse prête',
  accord: 'Lumen attend votre accord',
  erreur: 'Réponse interrompue',
}

const disponible = () => typeof window !== 'undefined' && 'Notification' in window

/** Lumen est-il sous les yeux de l'utilisateur ? */
const auPremierPlan = () => document.visibilityState === 'visible' && document.hasFocus()

/** Autorisation des notifications pour cette page. */
export function autorisation(): 'accordee' | 'a-demander' | 'refusee' | 'indisponible' {
  if (!disponible()) return 'indisponible'
  const p = Notification.permission
  return p === 'granted' ? 'accordee' : p === 'denied' ? 'refusee' : 'a-demander'
}

/** Demande l'autorisation ; à appeler sur un clic (les navigateurs l'exigent). Rend vrai si elle est donnée. */
export async function demanderAutorisation(): Promise<boolean> {
  if (!disponible()) return false
  if (Notification.permission !== 'default') return Notification.permission === 'granted'
  try {
    return (await Notification.requestPermission()) === 'granted'
  } catch {
    return false
  }
}

/** Notification pour la conversation `convId`, si le réglage est actif, permis, et que Lumen n'est pas au premier plan. */
export function notifier(convId: string, motif: Motif) {
  const s = useStore.getState()
  if (!s.notifyDone || !disponible() || Notification.permission !== 'granted' || auPremierPlan()) return
  const titre = s.conversations[convId]?.title?.trim() || 'Conversation'
  try {
    // Même étiquette par conversation : une nouvelle notification remplace la précédente au lieu de s'empiler
    const n = new Notification(TITRES[motif], { body: titre, tag: `lumen-${convId}` })
    n.onclick = () => {
      window.focus()
      useStore.getState().openConversation(convId)
      n.close()
    }
  } catch {
    /* navigateur qui n'en crée que par un service worker (Chrome sur Android) : rien */
  }
}
