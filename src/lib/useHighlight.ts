// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useMemo, useRef, useSyncExternalStore } from 'react'
import { abonnerColoration, colorationPrete, highlight } from './highlight'

/** Vrai quand highlight.js est chargé (chargé à la demande, lib/highlight.ts) : les blocs se recolorent alors. */
export const useColoration = () => useSyncExternalStore(abonnerColoration, colorationPrete, colorationPrete)

/**
 * Coloration d'un code qui peut être en cours d'écriture. Pendant l'écriture, les lignes complètes ne sont recolorées
 * que lorsqu'une nouvelle ligne se termine (et non à chaque image) ; la ligne en cours est colorée à part. Les
 * couleurs d'une ligne finie ne bougent donc plus, et un long fichier ne ralentit pas l'affichage.
 */
export function useHighlight(code: string, lang: string, enCours: boolean): string {
  const pret = useColoration()
  const cache = useRef<{ prefixe: string; lang: string; pret: boolean; html: string } | null>(null)
  return useMemo(() => {
    if (!enCours) {
      cache.current = null
      return highlight(code, lang)
    }
    const coupe = code.lastIndexOf('\n')
    const prefixe = coupe >= 0 ? code.slice(0, coupe) : ''
    const reste = coupe >= 0 ? code.slice(coupe + 1) : code
    let c = cache.current
    if (!c || c.prefixe !== prefixe || c.lang !== lang || c.pret !== pret) {
      c = { prefixe, lang, pret, html: prefixe ? highlight(prefixe, lang) : '' }
      cache.current = c
    }
    const fin = reste ? highlight(reste, lang) : ''
    return coupe >= 0 ? `${c.html}\n${fin}` : fin
  }, [code, lang, enCours, pret])
}

/**
 * Même coloration, en deux morceaux pour un bloc en cours d'écriture : les lignes finies (`avant`, qui ne change que
 * lorsqu'une ligne se termine) et la ligne en cours (`ligne`, null une fois le bloc fini). Le bloc de code les pose dans
 * deux éléments : à chaque image, seule la ligne en cours est réécrite dans la page, pas tout le code déjà coloré.
 */
export function useHighlightParts(code: string, lang: string, enCours: boolean): { avant: string; ligne: string | null; coupe: boolean } {
  const pret = useColoration()
  const cache = useRef<{ prefixe: string; lang: string; pret: boolean; html: string } | null>(null)
  const coupe = enCours ? code.lastIndexOf('\n') : -1
  const prefixe = coupe >= 0 ? code.slice(0, coupe) : ''
  // Lignes finies : recolorées seulement quand une nouvelle ligne se termine
  const avant = useMemo(() => {
    if (!enCours) {
      cache.current = null
      return highlight(code, lang)
    }
    const c = cache.current
    if (c && c.prefixe === prefixe && c.lang === lang && c.pret === pret) return c.html
    const html = prefixe ? highlight(prefixe, lang) : ''
    cache.current = { prefixe, lang, pret, html }
    return html
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enCours ? prefixe : code, lang, enCours, pret])
  const reste = enCours ? (coupe >= 0 ? code.slice(coupe + 1) : code) : ''
  const ligne = useMemo(() => (enCours ? (reste ? highlight(reste, lang) : '') : null), [reste, lang, enCours, pret]) // eslint-disable-line react-hooks/exhaustive-deps
  return { avant, ligne, coupe: coupe >= 0 }
}

