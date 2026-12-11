// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * « Ce qui occupe la mémoire » (vue Modèles) : pression mémoire, swap, gros programmes et conteneurs, et si Flash-Next
 * risque d'être ralenti (il lit ses experts sur le SSD où le Mac swappe).
 *  - Lecture seule (agent/occupation.ts). Seules les machines de Lumen (VM Windows, labos) ont un bouton « Mettre en
 *    veille » (mêmes garde-fous que la veille automatique) ; pour le reste (n8n, Wazuh…), au plus un conseil.
 *  - Mesures légères : résumé à l'ouverture de la vue puis toutes les 60 s ; programmes et conteneurs seulement une
 *    fois « Détails » ouvert ; rien quand l'onglet est caché.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { ChevronDown, LoaderCircle, MemoryStick, Moon } from 'lucide-react'
import { toast } from '../store'
import { lireOccupation, type Occupant, type Occupation } from '../lib/occupation'
import { labAction } from '../lib/lab'
import { fr } from '../lib/format'
import { Button, Tag } from './ui'
import './Occupation.css'

const GO = 2 ** 30
const go = (n: number, d = 1) => (n > 0 && n < 0.1 * GO ? `${fr(n / 2 ** 20, 0)} Mo` : `${fr(n / GO, d)} Go`)
const PERIODE_MS = 60_000

const FLASH = {
  ok: { ton: 'success', texte: 'Flash-Next à l’aise' },
  attention: { ton: 'accent', texte: 'Flash-Next risque de ralentir' },
  ralenti: { ton: 'danger', texte: 'Flash-Next ralenti' },
} as const

export function OccupationMemoire() {
  const [o, setO] = useState<Occupation | null>(null)
  const [ouvert, setOuvert] = useState(false)
  const [enVeille, setEnVeille] = useState<string | null>(null)
  const tour = useRef(0)

  const lire = useCallback(async (detail: boolean, frais = false) => {
    if (document.hidden) return
    const n = ++tour.current
    try {
      const x = await lireOccupation(detail, frais)
      if (n !== tour.current) return
      setO(x)
    } catch {
      /* pont injoignable : on garde la dernière mesure */
    }
  }, [])

  useEffect(() => {
    void lire(ouvert)
    const t = setInterval(() => void lire(ouvert), PERIODE_MS)
    const visible = () => !document.hidden && void lire(ouvert)
    document.addEventListener('visibilitychange', visible)
    return () => {
      clearInterval(t)
      document.removeEventListener('visibilitychange', visible)
    }
  }, [ouvert, lire])

  const endormir = async (m: Occupant) => {
    if (!m.machine) return
    setEnVeille(m.machine)
    try {
      await labAction('veille', m.machine === 'windows-vm' ? 'windows-vm' : m.machine === 'lab-android' ? 'android' : 'linux')
      toast(`${m.nom} : en veille, sa mémoire est rendue au Mac.`, 'success')
    } catch (e) {
      toast((e as Error).message.split('\n')[0], 'danger')
    } finally {
      setEnVeille(null)
      void lire(true, true)
    }
  }

  if (!o) return null // pont injoignable : rien plutôt qu'un cadre vide
  if (o.plateforme !== 'darwin') return null
  const f = FLASH[o.flashNext.niveau]
  const debit = o.swap.parMinute && o.swap.parMinute >= 2 ** 20 ? ` · ${fr(o.swap.parMinute / 2 ** 20, 0)} Mo/min en ce moment` : ''
  const charge = ouvert && !o.programmes
  return (
    <section className="occ-mem" aria-live="polite">
      <div className="occ-tete">
        <span className="machine-icon">
          <MemoryStick size={18} strokeWidth={1.6} />
        </span>
        <div className="tcell-name">
          <span className="label">Ce qui occupe la mémoire</span>
          <span className="caption muted">
            Pression {o.pression} · {go(o.utilisee)} utilisés sur {go(o.total, 0)} · swap {go(o.swap.utilise)} ({go(o.swap.ecritDepuisDemarrage, 0)} écrits depuis le démarrage{debit})
          </span>
        </div>
        <Tag tone={f.ton}>{f.texte}</Tag>
        <Button small variant="ghost" icon={ChevronDown} className={ouvert ? 'occ-ouvert' : ''} aria-expanded={ouvert} onClick={() => setOuvert((v) => !v)}>
          {ouvert ? 'Masquer' : 'Détails'}
        </Button>
      </div>
      {o.flashNext.niveau !== 'ok' && <p className={`caption ${o.flashNext.niveau === 'ralenti' ? 'danger' : 'accent'}`}>{o.flashNext.texte}</p>}
      {ouvert && (
        <div className="occ-detail">
          {charge ? (
            <span className="caption muted">
              <LoaderCircle size={12} /> Mesure des programmes et des conteneurs…
            </span>
          ) : (
            <>
              <Liste titre="Programmes" items={o.programmes ?? []} enVeille={enVeille} endormir={endormir} />
              {o.docker === 'ok' && <Liste titre="Conteneurs (OrbStack, Docker)" items={o.conteneurs ?? []} enVeille={enVeille} endormir={endormir} />}
              <span className="caption muted">
                Lumen ne met en veille que ses propres machines ; il n’arrête jamais les autres programmes. Mesuré à {new Date(o.a).toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })}.
              </span>
            </>
          )}
        </div>
      )}
    </section>
  )
}

function Liste({ titre, items, enVeille, endormir }: { titre: string; items: Occupant[]; enVeille: string | null; endormir: (m: Occupant) => void }) {
  if (!items.length) return null
  const max = Math.max(...items.map((m) => m.octets), 1)
  return (
    <div className="occ-liste">
      <span className="overline">{titre}</span>
      {items.map((m) => (
        <div className="occ-ligne" key={m.nom}>
          <div className="occ-nom">
            <span className="label-sm ellipsis">
              {m.nom}
              {m.lumen && (
                <Tag tone="accent" className="tag-sm">
                  Lumen
                </Tag>
              )}
            </span>
            <span className="caption muted ellipsis">
              {[m.detail, m.compresse >= 0.1 * GO ? `dont ${go(m.compresse)} compressés ou en swap` : ''].filter(Boolean).join(' · ')}
            </span>
            {m.conseil && <span className="caption muted">{m.conseil}</span>}
          </div>
          <span className="occ-barre" aria-hidden>
            <i style={{ width: `${Math.max(3, (m.octets / max) * 100)}%` }} />
          </span>
          <span className="mono-sm occ-taille">{go(m.octets)}</span>
          {m.machine ? (
            <Button small variant="ghost" icon={enVeille === m.machine ? LoaderCircle : Moon} disabled={!!enVeille} onClick={() => void endormir(m)}>
              Mettre en veille
            </Button>
          ) : (
            <span className="occ-place" />
          )}
        </div>
      ))}
    </div>
  )
}
