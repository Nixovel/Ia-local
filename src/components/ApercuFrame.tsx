// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { memo, useEffect, useRef, useState } from 'react'
import { toast } from '../store'
import { envelopper, securiser } from '../lib/artefacts'

type Etat = { docs: [string, string]; devant: 0 | 1; attente: 0 | 1 | null; ancien: 0 | 1 | null }

/**
 * Aperçu isolé d'une page (voir src/lib/artefacts.ts pour les protections : bac à sable, CSP, enveloppe).
 *
 * Double tampon, pour qu'une mise à jour ne fasse jamais clignoter l'aperçu : la nouvelle version se charge dans
 * une seconde iframe cachée, puis apparaît en fondu PAR-DESSUS l'ancienne, retirée ensuite. La position de défilement
 * (signalée par la page, seul message accepté) est reprise d'une version à l'autre pendant l'écriture.
 */
export const ApercuFrame = memo(function ApercuFrame({
  doc,
  titre,
  cle,
  fond = '#fff',
  recharge = 0,
}: {
  doc: string // document de la page, non sécurisé : la CSP et la garde sont ajoutées ici
  titre: string
  cle: string // change quand on passe à un autre artefact ou une autre version : défilement remis en haut
  fond?: string
  recharge?: number // à incrémenter pour relancer la page
}) {
  const cadres = [useRef<HTMLIFrameElement>(null), useRef<HTMLIFrameElement>(null)]
  const defilement = useRef(0)
  const numero = useRef(0)
  const cleVue = useRef(cle)
  const fabriquer = () => `${envelopper(securiser(doc, defilement.current), titre, fond)}<!--${++numero.current}-->`
  const [etat, setEtat] = useState<Etat>(() => ({ docs: [fabriquer(), ''], devant: 0, attente: null, ancien: null }))
  const devant = useRef(etat.devant)
  devant.current = etat.devant
  const premier = useRef(true)

  useEffect(() => {
    if (premier.current) {
      premier.current = false
      return
    }
    if (cleVue.current !== cle) {
      cleVue.current = cle
      defilement.current = 0
    }
    const html = fabriquer()
    setEtat((e) => {
      const arriere: 0 | 1 = e.attente ?? (e.devant === 0 ? 1 : 0)
      const docs: [string, string] = [...e.docs]
      docs[arriere] = html
      return { ...e, docs, attente: arriere }
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc, titre, fond, recharge, cle])

  // L'ancienne version disparaît une fois le fondu terminé (elle ne tourne plus en arrière-plan)
  useEffect(() => {
    if (etat.ancien === null) return
    const t = setTimeout(
      () =>
        setEtat((e) => {
          if (e.ancien === null || e.attente !== null) return { ...e, ancien: null }
          const docs: [string, string] = [...e.docs]
          docs[e.ancien] = ''
          return { ...e, docs, ancien: null }
        }),
      320,
    )
    return () => clearTimeout(t)
  }, [etat.ancien])

  // Seuls messages acceptés : la position de défilement de la page affichée, et l'avis « navigation bloquée » de
  // son enveloppe (chacun vérifié : bonne iframe, bon type)
  const avis = useRef(0)
  useEffect(() => {
    const ecoute = (e: MessageEvent) => {
      const d = e.data as { lumenApercu?: unknown; y?: unknown; bloque?: unknown } | null
      if (!d || typeof d !== 'object' || d.lumenApercu !== 1) return
      const enveloppe = cadres[devant.current].current?.contentWindow ?? null
      if (typeof d.bloque === 'string' && enveloppe && e.source === enveloppe) {
        if (Date.now() - avis.current > 4000) {
          avis.current = Date.now()
          let hote = ''
          try {
            hote = new URL(d.bloque).hostname
          } catch {
            hote = ''
          }
          toast(`Aperçu : la page a voulu quitter le bac à sable${hote ? ` (vers ${hote.slice(0, 60)})` : ''}. Navigation bloquée, page relancée.`, 'neutral')
        }
        return
      }
      if (typeof d.y !== 'number' || !Number.isFinite(d.y)) return
      let page: Window | null = null
      try {
        page = enveloppe?.frames[0] ?? null
      } catch {
        page = null
      }
      if (!page || e.source !== page) return
      defilement.current = Math.max(0, Math.min(1_000_000, d.y))
    }
    window.addEventListener('message', ecoute)
    return () => window.removeEventListener('message', ecoute)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const charge = (i: 0 | 1) =>
    setEtat((e) => (e.attente === i ? { ...e, devant: i, attente: null, ancien: e.devant } : e))

  return (
    <div className="apercu-cadres" style={{ background: fond }}>
      {([0, 1] as const).map((i) =>
        etat.docs[i] ? (
          <iframe
            key={i}
            ref={cadres[i]}
            className={`apercu-cadre${i === etat.devant && etat.attente !== i ? ' is-devant' : ''}${i === etat.ancien ? ' is-ancien' : ''}`}
            title={`Aperçu : ${titre}`}
            sandbox="allow-scripts"
            srcDoc={etat.docs[i]}
            onLoad={() => charge(i)}
          />
        ) : null,
      )}
    </div>
  )
})

/** Ouvre l'aperçu dans un onglet : la page de l'onglet ne contient que l'enveloppe, la page du modèle reste isolée. */
export function ouvrirDansUnOnglet(doc: string, titre: string, fond = '#fff') {
  const url = URL.createObjectURL(new Blob([envelopper(securiser(doc), titre, fond)], { type: 'text/html' }))
  window.open(url, '_blank', 'noopener')
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}
