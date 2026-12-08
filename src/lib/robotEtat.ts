// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Ce que fait l'IA, lu dans le store, pour le robot 3D (src/lib/robot3d.ts, src/components/Robot.tsx). Rien n'est
 * changé à la discussion : on lit seulement la conversation ouverte.
 *  - accord : une action attend votre validation (outil « pending » avec needsApproval) ;
 *  - web / calcul / action : un outil tourne (web_search, web_fetch, web_view, weather ; run_python ; les autres :
 *    mode Agent, labo, outils fabriqués) ;
 *  - réflexion : génération en cours sans texte encore (« thinking », lecture du contexte, résumé, entre deux étapes) ;
 *  - écriture : la réponse s'écrit ;
 *  - écoute : l'utilisateur tape (le brouillon change ; 1,5 s après la dernière touche, c'est fini) ;
 *  - réussite / erreur : brefs, à la fin d'une génération (réponse écrite, ou message d'erreur).
 */
import { useEffect, useState } from 'react'
import { useStore, type State, type ToolCall } from '../store'
import { CALC_TOOL_NAMES, WEB_TOOL_NAMES } from './agent'
import type { EtatRobot } from './robot3d'

export type { EtatRobot }

const DUREE_REUSSITE = 1900
const DUREE_ERREUR = 2600
const DUREE_ECOUTE = 1500

/** Genre d'un outil pour le robot : Internet, calcul Python, ou action sur l'ordinateur (Agent, labo, outils fabriqués). */
export const genreOutil = (nom: string): 'web' | 'calcul' | 'action' =>
  WEB_TOOL_NAMES.has(nom) ? 'web' : CALC_TOOL_NAMES.has(nom) ? 'calcul' : 'action'

/** L'état durable de la conversation ouverte (sans l'écoute ni les réactions brèves de fin). */
export function etatDuStore(s: State): EtatRobot {
  const id = s.activeId
  const conv = id ? s.conversations[id] : undefined
  if (!id || !conv) return 'attente'
  const msgs = conv.messages
  // Les appels d'outils de la dernière étape du tour en cours (les messages écrits pendant le travail n'y mettent pas fin)
  let appels: ToolCall[] = []
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i]
    if (m.role === 'user') {
      if (m.midTurn || m.relance) continue
      break
    }
    if (m.toolCalls?.length) {
      appels = m.toolCalls
      break
    }
  }
  if (appels.some((t) => t.status === 'pending' && t.needsApproval)) return 'accord'
  const actif = appels.find((t) => t.status === 'running')
  if (actif) return genreOutil(actif.name)
  if (!s.streaming[id]) return 'attente'
  const der = msgs.at(-1)
  if (der?.role === 'assistant' && der.streaming) return der.phase === 'summarizing' || !der.content.trim() ? 'reflexion' : 'ecriture'
  // Outils demandés, pas encore lancés : le genre du premier ; sinon (entre deux étapes) le modèle reprend la main
  const prochain = appels.find((t) => t.status === 'pending')
  return prochain ? genreOutil(prochain.name) : 'reflexion'
}

/**
 * L'état complet du robot. Le composant ne se redessine que quand l'état change (pas à chaque jeton) : le sélecteur
 * renvoie une chaîne, et l'écoute et les réactions de fin passent par des abonnements au store.
 */
export function useEtatRobot(): EtatRobot {
  const continu = useStore(etatDuStore)
  const [ponctuel, setPonctuel] = useState<'erreur' | 'reussite' | null>(null)
  const [ecoute, setEcoute] = useState(false)

  // Fin d'une génération dans la conversation ouverte : hochement de tête (réponse écrite) ou moue (erreur)
  useEffect(() => {
    const lire = (s: State) => ({ id: s.activeId, enCours: !!(s.activeId && s.streaming[s.activeId]) })
    let prec = lire(useStore.getState())
    let minuterie: ReturnType<typeof setTimeout> | undefined
    const fin = useStore.subscribe((s) => {
      const maintenant = lire(s)
      const avant = prec
      prec = maintenant
      if (maintenant.id !== avant.id) return
      if (maintenant.enCours && !avant.enCours) {
        clearTimeout(minuterie)
        setPonctuel(null)
        return
      }
      if (!avant.enCours || maintenant.enCours || !maintenant.id) return
      const der = s.conversations[maintenant.id]?.messages.at(-1)
      if (der?.role !== 'assistant') return
      const quoi = der.error ? 'erreur' : !der.stopped && !der.overflow && der.content.trim() ? 'reussite' : null
      if (!quoi) return
      clearTimeout(minuterie)
      setPonctuel(quoi)
      minuterie = setTimeout(() => setPonctuel(null), quoi === 'erreur' ? DUREE_ERREUR : DUREE_REUSSITE)
    })
    return () => {
      fin()
      clearTimeout(minuterie)
    }
  }, [])

  // L'utilisateur tape : le brouillon change (avoir le curseur de texte dans la zone de saisie ne suffit pas)
  useEffect(() => {
    let texte = useStore.getState().draft.text
    let minuterie: ReturnType<typeof setTimeout> | undefined
    const fin = useStore.subscribe((s) => {
      if (s.draft.text === texte) return
      texte = s.draft.text
      clearTimeout(minuterie)
      if (!texte.trim()) return setEcoute(false)
      setEcoute(true)
      minuterie = setTimeout(() => setEcoute(false), DUREE_ECOUTE)
    })
    return () => {
      fin()
      clearTimeout(minuterie)
    }
  }, [])

  if (continu !== 'attente') return continu
  if (ecoute) return 'ecoute'
  return ponctuel ?? 'attente'
}
