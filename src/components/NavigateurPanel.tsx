// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Panneau « Navigateur », à côté du chat : l'onglet que l'IA pilote pour la conversation active (outils browser_*,
// agent/navigation.ts), en direct. L'utilisateur voit ce qu'elle fait ; il peut taper une adresse, revenir, recharger,
// fermer l'onglet, et « Prendre la main » : ses clics, sa molette et son clavier vont alors à la page et l'IA attend.
// C'est ainsi qu'il remplit lui-même un mot de passe, une carte ou ses coordonnées, que l'IA ne tape jamais.
import { useEffect, useRef, useState, type ClipboardEvent, type FormEvent, type KeyboardEvent, type MouseEvent, type WheelEvent } from 'react'
import { ArrowLeft, ArrowRight, Compass, Hand, Keyboard, LoaderCircle, Power, RotateCw, X } from 'lucide-react'
import { toast, useStore } from '../store'
import { usePanneauNavigateur } from '../lib/navigateurPanneau'
import { ecranNavigateur, entreeNavigateur, fermerNavigateur, type EcranNavigateur } from '../lib/web'
import { IconButton } from './ui'

const MODIFICATEURS = new Set(['Shift', 'Control', 'Alt', 'Meta', 'AltGraph', 'CapsLock', 'Fn'])
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

type Image = { src: string; url: string; titre: string; etat: EcranNavigateur['etat']; at: number }

const hoteDe = (url: string) => {
  try {
    return new URL(url).hostname
  } catch {
    return ''
  }
}

export function NavigateurPanel() {
  const conv = useStore((s) => s.activeId)
  const close = usePanneauNavigateur((s) => s.close)
  const [image, setImage] = useState<Image | null>(null)
  const [live, setLive] = useState<'loading' | 'live' | 'off' | 'error'>('loading')
  const [libre, setLibre] = useState(false)
  const [focused, setFocused] = useState(false)
  const [adresse, setAdresse] = useState('')
  const [edition, setEdition] = useState(false)
  const lastInput = useRef(0)
  const lastWheel = useRef(0)
  const queue = useRef<Promise<void>>(Promise.resolve())
  const lastError = useRef({ text: '', at: 0 })

  // Images en boucle : ≈ 3 par seconde quand l'IA agit, plus vite juste après un clic ou une touche, lentement sans onglet
  useEffect(() => {
    let stop = false
    const ctrl = new AbortController()
    const urls: string[] = []
    setImage(null)
    setLive('loading')
    setLibre(false)
    if (!conv) {
      setLive('off')
      return
    }
    void (async () => {
      while (!stop) {
        if (document.hidden) {
          await sleep(1000)
          continue
        }
        const t0 = performance.now()
        let off = false
        let ia = false
        try {
          const e = await ecranNavigateur(conv, ctrl.signal)
          if (stop) break
          if (e) {
            const src = URL.createObjectURL(e.image)
            urls.push(src)
            setImage({ src, url: e.url, titre: e.titre, etat: e.etat, at: Date.now() })
            setLibre(e.etat === 'libre')
            setLive('live')
            ia = e.etat === 'ia'
            while (urls.length > 3) URL.revokeObjectURL(urls.shift()!) // l'image affichée reste valide
          } else {
            off = true
            setLive('off')
            setLibre(false)
          }
        } catch {
          if (stop) break
          off = true
          setLive('error')
        }
        const vite = Date.now() - lastInput.current < 2500
        const periode = off ? 1500 : vite ? 150 : ia ? 300 : 700
        await sleep(Math.max(60, periode - (performance.now() - t0)))
      }
    })()
    return () => {
      stop = true
      ctrl.abort()
      urls.forEach((u) => URL.revokeObjectURL(u))
    }
  }, [conv])

  // L'adresse suit la page, sauf pendant que l'utilisateur en tape une
  useEffect(() => {
    if (!edition) setAdresse(image?.url && !/^about:blank/.test(image.url) ? image.url : '')
  }, [image?.url, edition])

  const erreur = (text: string) => {
    if (text === lastError.current.text && Date.now() - lastError.current.at < 5000) return
    lastError.current = { text, at: Date.now() }
    toast(text, 'danger')
  }

  // Une commande à la fois, dans l'ordre (les touches tapées vite ne se doublent pas)
  const envoyer = (entree: Record<string, unknown>, page = true) => {
    if (!conv || (page && (!libre || live !== 'live'))) return
    lastInput.current = Date.now()
    queue.current = queue.current.then(() =>
      entreeNavigateur(conv, entree).then(
        (r) => {
          if (!r.ok && r.output) erreur(r.output)
          if (typeof r.libre === 'boolean') setLibre(r.libre)
        },
        (e: Error) => erreur(`Navigateur de Lumen injoignable : ${e.message}`),
      ),
    )
  }
  const ou = (e: MouseEvent | WheelEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
    return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) }
  }
  const onKey = (e: KeyboardEvent) => {
    if (!libre || live !== 'live' || MODIFICATEURS.has(e.key)) return
    // Coller : le texte du presse-papiers de l'utilisateur (événement paste), pas celui du navigateur caché
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'v') return
    e.preventDefault()
    envoyer({ type: 'touche', key: e.key, ctrl: e.ctrlKey, alt: e.altKey, shift: e.shiftKey, meta: e.metaKey })
  }
  const onPaste = (e: ClipboardEvent) => {
    if (!libre || live !== 'live') return
    e.preventDefault()
    const text = e.clipboardData.getData('text/plain')
    if (text) envoyer({ type: 'texte', text })
  }
  const aller = (e: FormEvent) => {
    e.preventDefault()
    const url = adresse.trim()
    if (!url || !conv) return
    setEdition(false)
    ;(document.activeElement as HTMLElement | null)?.blur?.()
    envoyer({ type: 'aller', url }, false)
  }
  const prendre = () => {
    if (!conv) return
    const v = !libre
    setLibre(v)
    envoyer({ type: 'main', libre: v }, false)
  }
  const fermer = () => {
    if (!conv) return
    setLibre(false)
    void fermerNavigateur(conv).then(
      () => toast('Onglet fermé : ses cookies et données sont effacés.', 'neutral'),
      (e: Error) => erreur(e.message),
    )
  }

  const enDirect = live === 'live' && !!image
  const age = image ? Math.round((Date.now() - image.at) / 1000) : 0
  const titre = image ? image.titre || hoteDe(image.url) || 'Page sans titre' : ''

  return (
    <aside className="panel lab-screen nav-panel" aria-label="Navigateur de l’IA">
      <div className="panel-head">
        <Compass size={16} strokeWidth={1.6} className={enDirect ? 'success' : 'muted'} />
        <div className="panel-title">
          <span className="label-sm">Navigateur</span>
          <span className="caption muted ellipsis" title={titre || undefined}>
            {enDirect ? `${titre} · ${image.etat === 'ia' ? 'l’IA agit' : libre ? 'vous avez la main' : 'en direct'}` : 'Onglet de l’IA pour cette conversation'}
          </span>
        </div>
        <span className="spacer" />
        <IconButton
          icon={Hand}
          label={libre ? 'Vous avez la main : vos clics et touches vont à la page, l’IA attend (cliquer pour la lui rendre)' : 'Prendre la main : cliquer et taper vous-même dans la page (mot de passe, carte…), l’IA attend'}
          active={libre}
          disabled={!enDirect}
          onClick={prendre}
        />
        <IconButton icon={Power} label="Fermer l’onglet : cookies et données du site effacés" disabled={!enDirect} onClick={fermer} />
        <IconButton icon={X} label="Fermer le panneau (l’onglet reste ouvert)" onClick={close} />
      </div>
      <form className="panel-bar nav-bar" onSubmit={aller}>
        <IconButton icon={ArrowLeft} label="Page précédente" disabled={!enDirect} onClick={() => envoyer({ type: 'retour' }, false)} />
        <IconButton icon={ArrowRight} label="Page suivante" disabled={!enDirect} onClick={() => envoyer({ type: 'avant' }, false)} />
        <IconButton icon={RotateCw} label="Recharger" disabled={!enDirect} onClick={() => envoyer({ type: 'recharger' }, false)} />
        <input
          className="input mono nav-adresse"
          value={adresse}
          onChange={(e) => setAdresse(e.target.value)}
          onFocus={() => setEdition(true)}
          onBlur={() => setEdition(false)}
          placeholder="Adresse (https://…)"
          spellCheck={false}
          aria-label="Adresse de la page"
          disabled={!conv}
        />
      </form>
      <div
        className={`lab-screen-canvas${libre && enDirect ? ' is-control' : ''}`}
        tabIndex={0}
        onKeyDown={onKey}
        onPaste={onPaste}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
      >
        {enDirect ? (
          <img
            src={image.src}
            alt={`Page ${titre}`}
            draggable={false}
            onClick={(e) => envoyer({ type: 'clic', ...ou(e), double: e.detail === 2 })}
            onWheel={(e) => {
              if (Date.now() - lastWheel.current < 100) return
              lastWheel.current = Date.now()
              envoyer({ type: 'molette', ...ou(e), dy: Math.sign(e.deltaY) * Math.max(1, Math.round(Math.abs(e.deltaY) / 100)) })
            }}
          />
        ) : (
          <div className="lab-screen-empty">
            {live === 'loading' ? <LoaderCircle size={20} className="muted" /> : <Compass size={22} strokeWidth={1.4} className="muted" />}
            <span className="caption muted">
              {live === 'loading'
                ? 'Connexion à l’onglet…'
                : live === 'error'
                  ? 'Navigateur de Lumen injoignable.'
                  : 'Aucune page ouverte. L’IA ouvre son onglet quand elle agit sur un site (Recherche Internet activée) ; vous pouvez aussi taper une adresse ci-dessus.'}
            </span>
          </div>
        )}
      </div>
      <div className="panel-foot">
        {libre && enDirect && focused ? <Keyboard size={13} className="accent" /> : null}
        <span className="caption muted ellipsis">
          {!enDirect
            ? 'Navigateur isolé : profil jetable, adresses locales refusées, aucun téléchargement.'
            : !libre
              ? 'Regard seulement. « Prendre la main » (main) pour cliquer et taper vous-même : l’IA ne tape jamais de mot de passe, de carte ni de donnée personnelle.'
              : focused
                ? `Clavier transmis à la page ; l’IA attend que vous lui rendiez la main.${age > 3 ? ` Image d’il y a ${age} s.` : ''}`
                : 'Vous avez la main : cliquez dans la page, puis tapez. Rendez la main à l’IA quand vous avez fini.'}
        </span>
      </div>
    </aside>
  )
}
