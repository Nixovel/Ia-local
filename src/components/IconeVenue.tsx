// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { Laptop } from 'lucide-react'
import { useVenues } from '../lib/synchro'

/**
 * Petite icône d'une conversation venue de l'autre ordinateur (barre latérale). À part des réglages de la synchro
 * (Synchro.tsx), qui ne se chargent qu'avec les Réglages.
 */
export function IconeVenue({ id, collection = 'conversations' }: { id: string; collection?: string }) {
  const nom = useVenues(collection)[id]
  if (!nom) return null
  return (
    <span title={`Venue de « ${nom} »`} aria-label={`Venue de ${nom}`} style={{ display: 'grid', placeItems: 'center', flexShrink: 0, color: 'var(--text-tertiary)' }}>
      <Laptop size={12} strokeWidth={1.6} />
    </span>
  )
}
