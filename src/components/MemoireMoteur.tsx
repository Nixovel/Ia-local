// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Mode mémoire du moteur de Lumen dans l'interface : badge « Auto » / « Rapide » / « Économe » et bascule à trois choix
// (src/lib/moteurMemoire.ts).
import { Gauge, Leaf, LoaderCircle, Zap, type LucideIcon } from 'lucide-react'
import { changerModeMemoire, MODES_MEMOIRE, ORDRE_MODES, useMemoireMoteur, type ModeMemoire } from '../lib/moteurMemoire'
import { Tag } from './ui'

/** Auto : une jauge (la mémoire du cache suit celle qui est libre) ; rapide : un éclair ; économe : une feuille. */
const ICONE: Record<ModeMemoire, LucideIcon> = { auto: Gauge, rapide: Zap, econome: Leaf }

/**
 * Petit badge discret des modèles géants (isGiantModel) : le mode mémoire du moteur (le même pour tous ces modèles).
 * Rien tant que le mode n'est pas connu ; roue qui tourne pendant un changement. compact : pour les lignes serrées.
 */
export function MemoireBadge({ compact }: { compact?: boolean }) {
  const { mode, etat, cible } = useMemoireMoteur()
  if (!mode) return null
  const m = MODES_MEMOIRE[mode]
  const change = etat === 'changement'
  const Icone = change ? LoaderCircle : ICONE[mode]
  const titre = change && cible
    ? `Mémoire du moteur de Lumen : passage en mode ${MODES_MEMOIRE[cible].nom.toLowerCase()}…`
    : `Mémoire du moteur de Lumen : mode ${m.nom.toLowerCase()} (${m.memoire}). À changer dans « Modèles locaux » ou les Réglages.`
  return (
    <Tag className={`mem-tag mem-${mode}${compact ? ' tag-sm' : ''}`} title={titre}>
      <Icone size={compact ? 10 : 11} strokeWidth={2} aria-hidden />
      <span className="sr-only">Mémoire du moteur : </span>
      {m.nom}
    </Tag>
  )
}

/** Bascule Auto / Rapide / Économe, avec la mémoire indicative de chaque mode ; désactivée pendant un changement. */
export function MemoireBascule() {
  const { mode, etat, cible } = useMemoireMoteur()
  return (
    <div className="mem-opts" role="group" aria-label="Mode mémoire du moteur de Lumen" aria-busy={etat === 'changement'}>
      {ORDRE_MODES.map((id) => {
        const m = MODES_MEMOIRE[id]
        const on = mode === id
        const enCours = etat === 'changement' && cible === id
        const Icone = enCours ? LoaderCircle : ICONE[id]
        return (
          <button
            key={id}
            type="button"
            className={`mem-opt mem-${id}${on ? ' is-on' : ''}${enCours ? ' is-pending' : ''}`}
            aria-pressed={on}
            disabled={etat !== 'pret'}
            title={m.detail}
            onClick={() => void changerModeMemoire(id)}
          >
            <Icone size={15} strokeWidth={1.7} aria-hidden />
            <span className="mem-opt-text">
              <span>{enCours ? 'Changement…' : m.nom}</span>
              <small>{m.memoire}</small>
            </span>
          </button>
        )
      })}
    </div>
  )
}
