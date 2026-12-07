// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { Children, cloneElement, isValidElement, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { ArrowDown, ArrowUp, ArrowUpDown, Check, Sheet } from 'lucide-react'
import { ordreTri, typeColonne, versCsv } from '../lib/tableau'
import { MARQUE_MATH, MARQUE_MATH_BLOC } from '../lib/maths'
import { Button, useCopy } from './ui'

type Hast = { type: string; tagName?: string; value?: string; properties?: Record<string, unknown>; children?: Hast[] }
type El = ReactElement<{ children?: ReactNode; className?: string; style?: { textAlign?: string } }>

/** Texte d'une cellule ; les formules retrouvent leurs $ (pour le CSV et le tri). */
function texte(n: Hast): string {
  if (n.type === 'text') return n.value ?? ''
  const t = (n.children ?? []).map(texte).join('')
  if (n.tagName === 'code' && (t[0] === MARQUE_MATH || t[0] === MARQUE_MATH_BLOC)) return `$${t.slice(1)}$`
  return t
}
const elements = (n?: Hast, tag?: string) => (n?.children ?? []).filter((c) => c.type === 'element' && (!tag || c.tagName === tag))
const enfants = (e?: El) => (e ? (Children.toArray(e.props.children).filter(isValidElement) as El[]) : [])

const LONG = 12 // au-delà : hauteur limitée, en-tête collant

/**
 * Tableau d'une réponse : tri par clic sur une colonne (nombres, dates, texte ; un troisième clic rend l'ordre
 * d'origine), en-tête collant quand il est long, copie en CSV, défilement horizontal avec ombres sur les bords.
 * Pendant l'écriture : pas de tri, et un long tableau suit ses dernières lignes.
 */
export function Tableau({ node, children, enCours }: { node?: unknown; children?: ReactNode; enCours: boolean }) {
  const n = node as Hast | undefined
  const { entete, corps, alignes } = useMemo(() => {
    const tete = elements(elements(n, 'thead')[0], 'tr')[0]
    const ths = elements(tete)
    return {
      entete: ths.map((c) => texte(c).trim()),
      alignes: ths.map((c) => !!c.properties?.align),
      corps: elements(elements(n, 'tbody')[0], 'tr').map((r) => elements(r).map((c) => texte(c).trim())),
    }
  }, [n])
  const [tri, setTri] = useState<{ col: number; sens: 'asc' | 'desc' } | null>(null)
  const ordre = useMemo(() => (tri && !enCours ? ordreTri(corps, tri.col, tri.sens) : null), [corps, tri, enCours])
  const nombres = useMemo(() => entete.map((_, j) => !alignes[j] && corps.length > 0 && typeColonne(corps.map((r) => r[j] ?? '')) === 'nombre'), [entete, corps, alignes])
  const [copied, copy] = useCopy()

  const wrap = useRef<HTMLDivElement>(null)
  const [ombres, setOmbres] = useState({ g: false, d: false })
  const colle = useRef(true)
  const mesurer = () => {
    const el = wrap.current
    if (!el) return
    const g = el.scrollLeft > 2
    const d = el.scrollLeft + el.clientWidth < el.scrollWidth - 2
    setOmbres((o) => (o.g === g && o.d === d ? o : { g, d }))
  }
  useEffect(() => {
    const el = wrap.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(mesurer)
    ro.observe(el)
    if (el.firstElementChild) ro.observe(el.firstElementChild)
    return () => ro.disconnect()
  }, [])
  const long = corps.length > LONG
  useLayoutEffect(() => {
    const el = wrap.current
    if (el && long && enCours && colle.current) el.scrollTop = el.scrollHeight
  }, [corps.length, long, enCours])

  const kids = Children.toArray(children).filter(isValidElement) as El[]
  const thead = kids.find((k) => k.type === 'thead')
  const tbody = kids.find((k) => k.type === 'tbody')
  const trTete = enfants(thead)[0]

  const trier = (j: number) =>
    setTri((t) => (!t || t.col !== j ? { col: j, sens: 'asc' } : t.sens === 'asc' ? { col: j, sens: 'desc' } : null))

  const nouvelleTete =
    thead && trTete
      ? cloneElement(
          thead,
          {},
          cloneElement(
            trTete,
            {},
            enfants(trTete).map((th, j) => {
              const actif = tri?.col === j
              const Icone = actif ? (tri.sens === 'asc' ? ArrowUp : ArrowDown) : ArrowUpDown
              return cloneElement(
                th as ReactElement<Record<string, unknown>>,
                {
                  key: th.key ?? j,
                  'aria-sort': actif ? (tri.sens === 'asc' ? 'ascending' : 'descending') : undefined,
                  className: `${th.props.className ?? ''}${nombres[j] ? ' num' : ''}${actif ? ' is-sorted' : ''}`.trim() || undefined,
                },
                <button type="button" className="th-tri" disabled={enCours} onClick={() => trier(j)} title={enCours ? undefined : 'Trier par cette colonne'}>
                  <span>{th.props.children}</span>
                  <Icone size={12} className="th-icone" aria-hidden />
                </button>,
              )
            }),
          ),
        )
      : thead

  const lignes = enfants(tbody)
  const rangees = (ordre ? ordre.map((i) => lignes[i]).filter(Boolean) : lignes).map((tr) =>
    nombres.some(Boolean)
      ? cloneElement(
          tr,
          { key: tr.key },
          enfants(tr).map((td, j) => (nombres[j] ? cloneElement(td as ReactElement<Record<string, unknown>>, { key: td.key ?? j, className: `${td.props.className ?? ''} num`.trim() }) : td)),
        )
      : tr,
  )

  const copierCsv = () => {
    const ordreCorps = ordre ? ordre.map((i) => corps[i]) : corps
    void copy(versCsv(entete.length ? [entete, ...ordreCorps] : ordreCorps))
  }

  return (
    <div className={`rtable${long ? ' is-long' : ''}${ombres.g ? ' ombre-g' : ''}${ombres.d ? ' ombre-d' : ''}`}>
      <div
        className="table-wrap"
        ref={wrap}
        onScroll={(e) => {
          mesurer()
          const el = e.currentTarget
          colle.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40
        }}
      >
        <table>
          {nouvelleTete}
          {tbody && cloneElement(tbody, {}, rangees)}
        </table>
      </div>
      <div className="rtable-bar">
        <span className="caption muted">
          {corps.length} ligne{corps.length > 1 ? 's' : ''}
          {tri && !enCours && entete[tri.col] ? ` · triées par « ${entete[tri.col].replace(/\$/g, '')} » ${tri.sens === 'asc' ? '↑' : '↓'}` : ''}
        </span>
        {tri && !enCours && (
          <button type="button" className="link-btn" onClick={() => setTri(null)}>
            Ordre d’origine
          </button>
        )}
        <span className="spacer" />
        <Button variant="ghost" small icon={copied ? Check : Sheet} className={copied ? 'is-success' : ''} disabled={enCours} onClick={copierCsv}>
          {copied ? 'Copié' : 'Copier en CSV'}
        </Button>
      </div>
    </div>
  )
}
