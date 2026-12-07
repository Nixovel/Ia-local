// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useMemo, useRef } from 'react'
import { highlight } from './highlight'

/**
 * Coloration d'un code qui peut être en cours d'écriture. Pendant l'écriture, les lignes complètes ne sont recolorées
 * que lorsqu'une nouvelle ligne se termine (et non à chaque image) ; la ligne en cours est colorée à part. Les
 * couleurs d'une ligne finie ne bougent donc plus, et un long fichier ne ralentit pas l'affichage.
 */
export function useHighlight(code: string, lang: string, enCours: boolean): string {
  const cache = useRef<{ prefixe: string; lang: string; html: string } | null>(null)
  return useMemo(() => {
    if (!enCours) {
      cache.current = null
      return highlight(code, lang)
    }
    const coupe = code.lastIndexOf('\n')
    const prefixe = coupe >= 0 ? code.slice(0, coupe) : ''
    const reste = coupe >= 0 ? code.slice(coupe + 1) : code
    let c = cache.current
    if (!c || c.prefixe !== prefixe || c.lang !== lang) {
      c = { prefixe, lang, html: prefixe ? highlight(prefixe, lang) : '' }
      cache.current = c
    }
    const fin = reste ? highlight(reste, lang) : ''
    return coupe >= 0 ? `${c.html}\n${fin}` : fin
  }, [code, lang, enCours])
}
