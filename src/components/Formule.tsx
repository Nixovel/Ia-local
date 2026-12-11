// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { memo, useMemo, useRef, useSyncExternalStore } from 'react'
import { Check, Copy } from 'lucide-react'
import type { latexVersMathML as Convertir } from '../lib/latex'
import { useCopy } from './ui'

// Le convertisseur LaTeX → MathML (lib/latex.ts) est chargé à la demande : à la première formule affichée, et de toute
// façon peu après le démarrage (prechargerFormules). En attendant, la formule garde sa place, en LaTeX discret.
let convertir: typeof Convertir | null = null
let chargement: Promise<unknown> | null = null
const abonnes = new Set<() => void>()
function charger() {
  chargement ??= import('../lib/latex').then((m) => {
    convertir = m.latexVersMathML
    for (const f of abonnes) f()
  })
  return chargement
}
const abonner = (f: () => void) => {
  abonnes.add(f)
  return () => void abonnes.delete(f)
}
const pret = () => convertir !== null
export function prechargerFormules() {
  const go = () => void charger().catch(() => {})
  setTimeout(() => (typeof requestIdleCallback === 'function' ? requestIdleCallback(go, { timeout: 5000 }) : go()), 3000)
}

/**
 * Formule LaTeX rendue en MathML natif (aucune bibliothèque). Ce que le convertisseur ne connaît pas reste affiché
 * en code. Pendant l'écriture (`partiel`), la dernière version réussie reste affichée si un état intermédiaire
 * ne se convertit pas : la formule grandit sans jamais clignoter.
 */
export const Formule = memo(function Formule({ tex, bloc, partiel = false }: { tex: string; bloc: boolean; partiel?: boolean }) {
  const charge = useSyncExternalStore(abonner, pret, pret)
  const res = useMemo(() => (charge && convertir ? convertir(tex, { display: bloc, partiel }) : null), [tex, bloc, partiel, charge])
  const bonne = useRef<string | null>(null)
  const [copied, copy] = useCopy()
  if (!res) {
    void charger().catch(() => {})
    return bloc ? (
      <span className={`math-bloc${partiel ? ' is-partiel' : ''}`}>
        <span className="math-defile">
          <code className="math-attente">{tex}</code>
        </span>
      </span>
    ) : (
      <code className="inline-code math-attente">{tex}</code>
    )
  }
  if (res.ok) bonne.current = res.mathml
  const mathml = res.ok ? res.mathml : partiel ? bonne.current : null

  if (mathml === null) {
    const erreur = res.ok ? '' : res.erreur
    return bloc ? (
      <span className="math-brut is-bloc" title={`Formule non reconnue : ${erreur}`}>
        <code>{tex}</code>
        <span className="math-brut-note caption">Affichée en LaTeX · {erreur}</span>
      </span>
    ) : (
      <code className="inline-code math-brut" title={`Formule non reconnue : ${erreur}`}>
        {tex}
      </code>
    )
  }
  if (!bloc) return <span className="math-inline" dangerouslySetInnerHTML={{ __html: mathml }} />
  return (
    <span className={`math-bloc${partiel ? ' is-partiel' : ''}`}>
      <span className="math-defile" dangerouslySetInnerHTML={{ __html: mathml }} />
      {!partiel && (
        <button type="button" className="math-copier" onClick={() => void copy(tex)} title="Copier la formule (LaTeX)" aria-label="Copier la formule en LaTeX">
          {copied ? <Check size={13} /> : <Copy size={13} />}
        </button>
      )}
    </span>
  )
})
