// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Composants chargés à la demande (vues rares, Réglages, panneaux) : leur code n'est lu qu'au premier affichage, ou en
 * arrière-plan quelques secondes après le démarrage (prechargerTout). Une fois chargé, le composant s'affiche
 * directement, sans passer par Suspense : React retarde de 300 ms l'affichage d'un contenu qui a d'abord montré son
 * remplaçant, ce qui rendait l'ouverture des Réglages plus lente qu'avant le découpage.
 */
import { createElement, lazy, type ComponentType } from 'react'

type Charge = { precharger: () => Promise<unknown> }
const tous: Charge[] = []

export function paresseux<P extends object>(charger: () => Promise<Record<string, unknown>>, nom: string): ComponentType<P> & Charge {
  let composant: ComponentType<P> | null = null
  let promesse: Promise<ComponentType<P>> | null = null
  const precharger = () =>
    (promesse ??= charger().then((m) => (composant = m[nom] as ComponentType<P>)).catch((e) => {
      promesse = null // réessayé au prochain affichage (serveur redémarré, réseau coupé)
      throw e
    }))
  const Lazy = lazy(() => precharger().then((c) => ({ default: c })))
  const Paresseux = (props: P) => (composant ? createElement(composant, props) : createElement(Lazy as ComponentType<P>, props))
  const c = Object.assign(Paresseux, { precharger })
  tous.push(c)
  return c
}

/**
 * Tous les composants à la demande, un à la fois, quand la page n'a rien d'autre à faire, à partir de `delai` ms.
 * `occupe` : la page travaille (une réponse s'écrit) ; on réessaie plus tard.
 */
export function prechargerTout(occupe: () => boolean, delai = 6000) {
  const liste = [...tous]
  const suivante = () => {
    const c = liste.shift()
    if (!c) return
    const go = (d?: IdleDeadline) => {
      if (occupe() || (!!d && !d.didTimeout && d.timeRemaining() < 10)) {
        liste.unshift(c)
        setTimeout(suivante, 3000)
        return
      }
      void c.precharger().catch(() => {}).finally(() => setTimeout(suivante, 300))
    }
    if (typeof requestIdleCallback === 'function') requestIdleCallback(go, { timeout: 10_000 })
    else go()
  }
  setTimeout(suivante, delai)
}
