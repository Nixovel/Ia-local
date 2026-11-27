// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Lumen mobile : jumelage, discussion en direct avec les modèles de l'ordinateur (réflexion repliable, photos),
 * historique (recherche), réponse régénérée ou question modifiée, lecture à voix haute, partage, consignes pour l'IA,
 * choix du modèle, mode mémoire, état de l'ordinateur. Aucun service tiers : le téléphone ne parle qu'à l'ordinateur.
 */
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { lienDeDemarrage, parler, partager, plateforme, surLienRecu, taire, vibrer } from './lien'
import { Connexion, ErreurRevoque, jumeler, NOMS_VOIES, oublierPc, pcEnregistre, type EtatPc, type Joint, type Modele, type Pc, type Telechargement } from './pc'
import {
  chercher,
  enregistrer,
  lire,
  nouvelId,
  preparerImage,
  resumes as lireResumes,
  supprimer,
  titreDe,
  toutSupprimer,
  type Discussion,
  type Message,
  type Resume,
} from './stockage'
import { Icone, joliNom, Logo, Markdown, quantDe, taille, texteParle } from './texte'

const pref = {
  lire: (k: string) => {
    try {
      return localStorage.getItem(`lumen.${k}`)
    } catch {
      return null
    }
  },
  ecrire: (k: string, v: string) => {
    try {
      localStorage.setItem(`lumen.${k}`, v)
    } catch {
      /* rien */
    }
  },
}

const MESSAGE_REVOQUE = 'Ce téléphone n’est plus autorisé par l’ordinateur. Jumelez-le à nouveau depuis Lumen (Réglages → Accès depuis le téléphone).'
const NOM_PAR_DEFAUT = plateforme === 'ios' ? 'iPhone' : plateforme === 'android' ? 'Téléphone Android' : 'Navigateur'
const GEANT = 40e9
/** Photos renvoyées au modèle à chaque tour : celles des 2 derniers messages qui en ont (les autres coûtent cher à relire). */
const PHOTOS_GARDEES = 2

/** Pour démarrer une discussion d'un toucher (le texte arrive dans la saisie, à compléter). */
const SUGGESTIONS = [
  { titre: 'Écrire du code', texte: 'Écris une fonction qui ' },
  { titre: 'Rédiger un mail', texte: 'Rédige un mail poli pour ' },
  { titre: 'Résumer', texte: 'Résume en cinq points : ' },
  { titre: 'Expliquer simplement', texte: 'Explique-moi simplement ' },
  { titre: 'Traduire', texte: 'Traduis en anglais : ' },
  { titre: 'Trouver des idées', texte: 'Donne-moi dix idées pour ' },
]

const peutVoir = (m?: Modele) => !!m?.capabilities?.includes('vision')
const peutReflechir = (m?: Modele) => !!m?.capabilities?.includes('thinking')

function quand(t: number): string {
  const s = (Date.now() - t) / 1000
  if (s < 60) return 'à l’instant'
  if (s < 3600) return `il y a ${Math.round(s / 60)} min`
  if (s < 86400) return `il y a ${Math.round(s / 3600)} h`
  if (s < 7 * 86400) return new Date(t).toLocaleDateString('fr-FR', { weekday: 'long' })
  return new Date(t).toLocaleDateString('fr-FR', { day: 'numeric', month: 'short' })
}

const vitesse = (n: number) => n.toFixed(1).replace('.', ',')

/**
 * Messages envoyés au modèle : consignes en tête, tout le texte, mais les photos des 2 derniers messages qui en ont
 * seulement (les plus anciennes sont signalées dans le texte). Le moteur relit chaque photo à chaque tour.
 */
function historique(messages: Message[], consignes: string) {
  let photos = 0
  const sortie = [...messages]
    .reverse()
    .filter((m) => m.role === 'user' || m.contenu)
    .map((m) => {
      if (!m.images?.length) return { role: m.role, content: m.contenu }
      if (photos++ < PHOTOS_GARDEES) return { role: m.role, content: m.contenu, images: m.images }
      return { role: m.role, content: `${m.contenu}\n[photo envoyée plus haut dans la discussion]`.trim() }
    })
    .reverse()
  return consignes.trim() ? [{ role: 'system', content: consignes.trim() }, ...sortie] : sortie
}

// ---------- jumelage

function Jumelage({ message, lienRecu, surPret }: { message: string | null; lienRecu: string | null; surPret: (pc: Pc) => void }) {
  const [lien, setLien] = useState(lienRecu ?? '')
  const [nom, setNom] = useState(NOM_PAR_DEFAUT)
  const [occupe, setOccupe] = useState(false)
  const [erreur, setErreur] = useState<string | null>(null)

  const relier = useCallback(
    async (texte: string) => {
      setOccupe(true)
      setErreur(null)
      try {
        surPret(await jumeler(texte, nom.trim() || NOM_PAR_DEFAUT))
      } catch (e) {
        setErreur((e as Error).message)
      } finally {
        setOccupe(false)
      }
    },
    [nom, surPret],
  )

  // Ouvert par le QR code (appareil photo) : on se relie tout de suite
  useEffect(() => {
    if (lienRecu) {
      setLien(lienRecu)
      void relier(lienRecu)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lienRecu])

  return (
    <div className="jumelage">
      <div className="jumelage-tete">
        <Logo taille={56} />
        <h1>Lumen</h1>
        <p className="muet">Discutez depuis votre téléphone avec l’IA de votre ordinateur.</p>
      </div>
      {message ? <p className="bandeau danger">{message}</p> : null}
      <ol className="etapes">
        <li>
          Sur l’ordinateur, ouvrez Lumen → <b>Réglages</b> → <b>Accès depuis le téléphone</b>, activez-le, puis touchez <b>Jumeler un téléphone</b>.
        </li>
        <li>Sur le même Wi-Fi, scannez le QR code avec l’appareil photo du téléphone : Lumen s’ouvre et se relie tout seul.</li>
      </ol>
      <label className="champ">
        <span>Nom de ce téléphone</span>
        <input value={nom} onChange={(e) => setNom(e.target.value)} maxLength={60} autoComplete="off" />
      </label>
      <label className="champ">
        <span>Ou collez le lien de jumelage</span>
        <textarea value={lien} onChange={(e) => setLien(e.target.value)} placeholder="lumen://jumeler?…" rows={3} autoCapitalize="off" autoCorrect="off" spellCheck={false} />
      </label>
      {erreur ? <p className="bandeau danger">{erreur}</p> : null}
      <button type="button" className="bouton principal" disabled={occupe || !lien.trim()} onClick={() => void relier(lien)}>
        {occupe ? 'Connexion…' : 'Relier à l’ordinateur'}
      </button>
      <p className="note muet">
        Aucun compte, aucun service tiers : le téléphone se connecte directement à votre ordinateur, en chiffré, et ne reconnaît que son
        certificat. Hors de chez vous, activez aussi « Accès depuis Internet » dans Lumen.
      </p>
    </div>
  )
}

// ---------- éléments de la discussion

function Reflexion({ texte, enCours, aContenu }: { texte: string; enCours: boolean; aContenu: boolean }) {
  const [choix, setChoix] = useState<boolean | null>(null)
  const ouvert = choix ?? (enCours && !aContenu)
  const mots = texte.trim() ? texte.trim().split(/\s+/).length : 0
  // Pendant qu'elle s'écrit : on suit ses dernières lignes
  const zone = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (enCours && zone.current) zone.current.scrollTop = zone.current.scrollHeight
  }, [texte, enCours])
  return (
    <div className={`reflexion${ouvert ? ' ouverte' : ''}`}>
      <button type="button" className="reflexion-tete" onClick={() => setChoix(!ouvert)} aria-expanded={ouvert}>
        <Icone nom="reflexion" taille={14} />
        <span>{enCours && !aContenu ? 'Réflexion…' : `Réflexion · ${mots} mot${mots > 1 ? 's' : ''}`}</span>
        <span className="chevron">
          <Icone nom="bas" taille={14} />
        </span>
      </button>
      {ouvert ? (
        <div className="reflexion-texte" ref={zone}>
          {texte}
        </div>
      ) : null}
    </div>
  )
}

type Actions = {
  copier: (t: string) => void
  lire: (m: Message) => void
  partager: (t: string) => void
  relancer: () => void
  modifier: () => void
}

/** Un message. Mémorisé : pendant une réponse, seul le message qui s'écrit est redessiné. */
const Bulle = memo(function Bulle({ m, enCours, dernier, lecture, actions }: { m: Message; enCours: boolean; dernier: boolean; lecture: boolean; actions: Actions }) {
  if (m.role === 'user')
    return (
      <div className="msg moi">
        {m.images?.length ? (
          <div className="msg-images">
            {m.images.map((b, i) => (
              <img key={i} src={`data:image/jpeg;base64,${b}`} alt="" />
            ))}
          </div>
        ) : null}
        {m.contenu ? <div className="bulle">{m.contenu}</div> : null}
        {dernier ? (
          <button type="button" className="mini texte" onClick={actions.modifier}>
            <Icone nom="modifier" taille={14} /> Modifier
          </button>
        ) : null}
      </div>
    )
  const vide = !m.contenu && !m.reflexion
  return (
    <div className="msg ia">
      {m.reflexion ? <Reflexion texte={m.reflexion} enCours={enCours} aContenu={!!m.contenu} /> : null}
      {vide && enCours ? (
        <div className="attente">
          <i />
          <i />
          <i />
        </div>
      ) : null}
      {m.contenu ? (
        <div className={`markdown${enCours ? ' ecrit' : ''}`}>
          <Markdown texte={m.contenu} />
        </div>
      ) : null}
      {m.erreur ? <p className="bandeau danger">{m.erreur}</p> : null}
      {enCours && m.vitesse ? <div className="msg-pied">≈ {vitesse(m.vitesse)} jetons/s</div> : null}
      {!enCours && (m.contenu || dernier) ? (
        <div className="msg-pied">
          {m.contenu ? (
            <>
              <button type="button" className="mini" onClick={() => actions.copier(m.contenu)} aria-label="Copier la réponse">
                <Icone nom="copier" taille={15} />
              </button>
              <button type="button" className={`mini${lecture ? ' actif' : ''}`} onClick={() => actions.lire(m)} aria-label={lecture ? 'Arrêter la lecture' : 'Lire à voix haute'}>
                <Icone nom={lecture ? 'silence' : 'son'} taille={16} />
              </button>
              <button type="button" className="mini" onClick={() => actions.partager(m.contenu)} aria-label="Partager la réponse">
                <Icone nom="partager" taille={15} />
              </button>
            </>
          ) : null}
          {dernier ? (
            <button type="button" className="mini" onClick={actions.relancer} aria-label="Régénérer la réponse">
              <Icone nom="relancer" taille={15} />
            </button>
          ) : null}
          {m.jetons && m.duree ? (
            <span>
              {m.jetons} jetons · {vitesse(m.jetons / m.duree)} jetons/s
            </span>
          ) : null}
        </div>
      ) : null}
    </div>
  )
})

function Feuille({ titre, surFermer, children }: { titre: string; surFermer: () => void; children: ReactNode }) {
  return (
    <div className="voile" onClick={surFermer}>
      <div className="feuille" role="dialog" aria-label={titre} onClick={(e) => e.stopPropagation()}>
        <div className="feuille-tete">
          <h2>{titre}</h2>
          <button type="button" className="icone" onClick={surFermer} aria-label="Fermer">
            <Icone nom="fermer" />
          </button>
        </div>
        <div className="feuille-corps">{children}</div>
      </div>
    </div>
  )
}

// ---------- appli

type Lien = { etat: 'recherche' } | { etat: 'joint'; joint: Joint } | { etat: 'injoignable'; message: string }
type Vue = 'tiroir' | 'modeles' | 'reglages' | 'images' | null

export function App() {
  const [phase, setPhase] = useState<'demarrage' | 'jumelage' | 'pret'>('demarrage')
  const [messageJumelage, setMessageJumelage] = useState<string | null>(null)
  const [lienRecu, setLienRecu] = useState<string | null>(null)
  const connexion = useRef<Connexion | null>(null)
  const [lien, setLien] = useState<Lien>({ etat: 'recherche' })
  const [modeles, setModeles] = useState<Modele[]>([])
  const [modele, setModele] = useState(pref.lire('modele') ?? '')
  const [reflechir, setReflechir] = useState(pref.lire('reflechir') !== 'non')
  const [consignes, setConsignes] = useState(pref.lire('consignes') ?? '')
  const [liste, setListe] = useState<Resume[]>([])
  const [recherche, setRecherche] = useState('')
  const [courante, setCourante] = useState<Discussion | null>(null)
  const [enCours, setEnCours] = useState<{ ctl: AbortController; id: string } | null>(null)
  const [vue, setVue] = useState<Vue>(null)
  const [brouillon, setBrouillon] = useState('')
  const [images, setImages] = useState<string[]>([])
  const [avis, setAvis] = useState<string | null>(null)
  const [memoire, setMemoire] = useState<'rapide' | 'econome' | null>(null)
  const [telechargements, setTelechargements] = useState<Telechargement[]>([])
  const [confirmer, setConfirmer] = useState<string | null>(null)
  const [lecture, setLecture] = useState<string | null>(null)
  const filRef = useRef<HTMLDivElement>(null)
  const enBas = useRef(true)
  const photoRef = useRef<HTMLInputElement>(null)
  const galerieRef = useRef<HTMLInputElement>(null)
  const saisieRef = useRef<HTMLTextAreaElement>(null)

  const prevenir = useCallback((t: string) => {
    setAvis(t)
    setTimeout(() => setAvis((x) => (x === t ? null : x)), 2600)
  }, [])

  const relireListe = useCallback(async () => setListe(await lireResumes().catch(() => [])), [])

  const revoque = useCallback(async () => {
    connexion.current = null
    await oublierPc()
    setMessageJumelage(MESSAGE_REVOQUE)
    setLienRecu(null)
    setPhase('jumelage')
  }, [])

  // ---- démarrage : PC jumelé ? lien de jumelage qui a ouvert l'appli ?
  // Un même lien peut arriver deux fois (au démarrage puis par l'événement) : un code ne sert qu'une fois
  const liensVus = useRef(new Set<string>())
  useEffect(() => {
    const nouveauLien = (url: string | null) => {
      if (!url?.startsWith('lumen://') || liensVus.current.has(url)) return false
      liensVus.current.add(url)
      return true
    }
    void (async () => {
      const [pc, depart] = await Promise.all([pcEnregistre(), lienDeDemarrage().catch(() => null)])
      void relireListe()
      if (nouveauLien(depart)) {
        setLienRecu(depart)
        setPhase('jumelage')
      } else if (pc) {
        connexion.current = new Connexion(pc)
        setPhase('pret')
      } else setPhase('jumelage')
    })()
    return surLienRecu((url) => {
      if (!nouveauLien(url)) return
      setLienRecu(url)
      setMessageJumelage(null)
      setPhase('jumelage')
    })
  }, [relireListe])

  // ---- état de l'ordinateur : au démarrage, puis toutes les 15 s quand l'appli est au premier plan
  const rafraichir = useCallback(async () => {
    const c = connexion.current
    if (!c) return
    try {
      const j = await c.etat()
      setLien({ etat: 'joint', joint: j })
      setMemoire(j.etat.memoire)
    } catch (e) {
      if (e instanceof ErreurRevoque) return void revoque()
      setLien({ etat: 'injoignable', message: (e as Error).message })
    }
  }, [revoque])

  const chargerModeles = useCallback(async () => {
    const c = connexion.current
    if (!c) return
    try {
      setModeles(await c.modeles())
    } catch (e) {
      if (e instanceof ErreurRevoque) void revoque()
    }
  }, [revoque])

  useEffect(() => {
    if (phase !== 'pret') return
    setLien({ etat: 'recherche' })
    void rafraichir().then(chargerModeles)
    const t = setInterval(() => {
      if (document.visibilityState === 'visible') void rafraichir()
    }, 15_000)
    const visible = () => document.visibilityState === 'visible' && void rafraichir()
    document.addEventListener('visibilitychange', visible)
    return () => {
      clearInterval(t)
      document.removeEventListener('visibilitychange', visible)
    }
  }, [phase, rafraichir, chargerModeles])

  // Modèle par défaut : celui qui est déjà chargé (rien à recharger), sinon le dernier choisi, sinon le plus léger
  const charges = lien.etat === 'joint' ? lien.joint.etat.charges : []
  useEffect(() => {
    if (!modeles.length || modeles.some((m) => m.name === modele)) return
    const charge = modeles.find((m) => charges.some((c) => c.name === m.name))
    const choix = charge ?? [...modeles].sort((a, b) => a.size - b.size)[0]
    setModele(choix.name)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modeles])

  const infoModele = modeles.find((m) => m.name === modele)

  // ---- fil : rester en bas pendant que la réponse s'écrit, sauf si l'utilisateur remonte
  useLayoutEffect(() => {
    const f = filRef.current
    if (f && enBas.current) f.scrollTop = f.scrollHeight
  }, [courante])

  // ---- clavier : la zone visible rétrécit (iOS) ; l'appli suit sa hauteur
  useEffect(() => {
    const vv = window.visualViewport
    if (!vv) return
    const maj = () => {
      document.documentElement.style.setProperty('--hauteur', `${Math.round(vv.height)}px`)
      if (window.scrollY) window.scrollTo(0, 0)
    }
    maj()
    vv.addEventListener('resize', maj)
    vv.addEventListener('scroll', maj)
    return () => {
      vv.removeEventListener('resize', maj)
      vv.removeEventListener('scroll', maj)
    }
  }, [])

  // ---- bouton retour d'Android : il referme le tiroir ou la feuille ouverte au lieu de quitter l'appli
  const poussee = useRef(false)
  useEffect(() => {
    if (vue && !poussee.current) {
      history.pushState({ lumen: 1 }, '')
      poussee.current = true
    } else if (!vue && poussee.current) {
      poussee.current = false
      history.back()
    }
  }, [vue])
  useEffect(() => {
    const retour = () => {
      if (!poussee.current) return
      poussee.current = false
      setVue(null)
    }
    window.addEventListener('popstate', retour)
    return () => window.removeEventListener('popstate', retour)
  }, [])

  // ---- glisser depuis le bord gauche : ouvre la liste des discussions
  const glisse = useRef<{ x: number; y: number } | null>(null)

  // ---- réponse du modèle (nouvelle question, réponse régénérée)
  const generer = async (base: Discussion) => {
    const c = connexion.current
    if (!c || !modele) return
    const reponse: Message = { id: nouvelId(), role: 'assistant', contenu: '', date: Date.now() }
    let d: Discussion = { ...base, modele, maj: Date.now(), messages: [...base.messages, reponse] }
    setCourante(d)
    enBas.current = true
    void enregistrer(d)

    const ctl = new AbortController()
    setEnCours({ ctl, id: reponse.id })
    const corps = {
      model: modele,
      messages: historique(base.messages, consignes),
      ...(peutReflechir(infoModele) ? { think: reflechir ? 'medium' : false } : {}),
    }

    // Morceaux accumulés, affichés au plus une fois par image (60 fois par seconde) ; vitesse estimée en direct
    const tampon = { contenu: '', reflexion: '', morceaux: 0, debut: 0 }
    let image = 0
    const afficher = (fin?: Partial<Message>) => {
      image = 0
      const s = tampon.debut ? (performance.now() - tampon.debut) / 1000 : 0
      const v = s > 1 ? tampon.morceaux / s : undefined
      d = {
        ...d,
        maj: Date.now(),
        messages: d.messages.map((m) =>
          m.id === reponse.id ? { ...m, contenu: tampon.contenu, ...(tampon.reflexion ? { reflexion: tampon.reflexion } : {}), vitesse: v, ...fin } : m,
        ),
      }
      setCourante(d)
    }
    try {
      const stats = await c.discuter(
        corps,
        (morceau) => {
          tampon.debut ||= performance.now()
          tampon.morceaux++
          if (morceau.thinking) tampon.reflexion += morceau.thinking
          if (morceau.content) tampon.contenu += morceau.content
          image ||= requestAnimationFrame(() => afficher())
        },
        ctl.signal,
      )
      cancelAnimationFrame(image)
      afficher({ jetons: stats.jetons, duree: stats.duree, vitesse: undefined })
      void vibrer('succes')
      void rafraichir()
    } catch (e) {
      cancelAnimationFrame(image)
      if (e instanceof ErreurRevoque) {
        afficher({ erreur: 'Accès révoqué par l’ordinateur.', vitesse: undefined })
        void enregistrer(d)
        setEnCours(null)
        return void revoque()
      }
      const code = (e as { code?: string }).code
      if (code === 'annule') afficher(tampon.contenu ? { vitesse: undefined } : { erreur: 'Arrêté.', vitesse: undefined })
      else afficher({ erreur: code === 'reseau' || code === 'delai' ? 'Connexion perdue avec l’ordinateur. Réessayez.' : (e as Error).message, vitesse: undefined })
      if (code === 'reseau' || code === 'delai') void rafraichir()
    } finally {
      setEnCours(null)
      await enregistrer(d).catch(() => undefined)
      void relireListe()
    }
  }

  const envoyer = () => {
    const texte = brouillon.trim()
    if (!connexion.current || enCours || (!texte && !images.length) || !modele) return
    const maintenant = Date.now()
    const question: Message = { id: nouvelId(), role: 'user', contenu: texte, ...(images.length ? { images } : {}), date: maintenant }
    const base: Discussion = courante ?? { id: nouvelId(), titre: titreDe(texte), modele, cree: maintenant, maj: maintenant, messages: [] }
    setBrouillon('')
    setImages([])
    if (saisieRef.current) saisieRef.current.style.height = 'auto'
    void vibrer('leger')
    void generer({ ...base, messages: [...base.messages, question] })
  }

  // ---- actions des messages (stables : les bulles mémorisées ne sont pas redessinées pour rien) ; elles lisent
  // l'état du moment par des références, et la dernière version de generer (modèle, consignes…)
  const etat = useRef({ courante, enCours, lecture })
  etat.current = { courante, enCours, lecture }
  const genererRef = useRef(generer)
  genererRef.current = generer
  const actions = useRef<Actions>({
    copier: (t) => void navigator.clipboard?.writeText(t).then(() => prevenir('Copié')),
    partager: (t) => void partager(t).catch(() => undefined),
    lire: (m) => {
      if (etat.current.lecture === m.id) {
        setLecture(null)
        return void taire()
      }
      setLecture(m.id)
      parler(texteParle(m.contenu), () => setLecture((x) => (x === m.id ? null : x))).catch(() => {
        setLecture(null)
        prevenir('Lecture à voix haute indisponible sur ce téléphone.')
      })
    },
    relancer: () => {
      const { courante: d, enCours: e } = etat.current
      if (!d || e || d.messages[d.messages.length - 1]?.role !== 'assistant') return
      void genererRef.current({ ...d, messages: d.messages.slice(0, -1) })
    },
    modifier: () => {
      const { courante: d, enCours: e } = etat.current
      if (!d || e) return
      const i = d.messages.map((m) => m.role).lastIndexOf('user')
      if (i < 0) return
      const q = d.messages[i]
      setBrouillon(q.contenu)
      setImages(q.images ?? [])
      const nouvelle = { ...d, messages: d.messages.slice(0, i), maj: Date.now() }
      setCourante(nouvelle)
      void enregistrer(nouvelle).then(relireListe)
      setTimeout(() => saisieRef.current?.focus(), 50)
    },
  })

  const ajouterImages = async (fichiers: FileList | null) => {
    if (!fichiers?.length) return
    try {
      const nouvelles = await Promise.all([...fichiers].slice(0, 4).map(preparerImage))
      setImages((x) => [...x, ...nouvelles].slice(0, 4))
    } catch {
      prevenir('Image illisible.')
    }
  }

  const ouvrir = async (r: Resume | null) => {
    if (enCours) return
    const d = r ? await lire(r.id).catch(() => undefined) : null
    setCourante(d ?? null)
    if (d && modeles.some((m) => m.name === d.modele)) setModele(d.modele)
    enBas.current = true
    setRecherche('')
    setVue(null)
  }

  const choisirModele = (nom: string) => {
    setModele(nom)
    pref.ecrire('modele', nom)
    setVue(null)
  }

  const changerMemoire = async (m: 'rapide' | 'econome') => {
    const c = connexion.current
    if (!c || m === memoire) return
    const avant = memoire
    setMemoire(m)
    try {
      const r = await c.changerMemoire(m)
      prevenir(r.applique ? `Mode ${m === 'rapide' ? 'rapide' : 'économe'} appliqué` : r.redemarrage ? 'Le moteur redémarre avec ce réglage' : r.note ?? 'Mode enregistré')
    } catch (e) {
      setMemoire(avant)
      if (e instanceof ErreurRevoque) return void revoque()
      prevenir((e as Error).message)
    }
  }

  // Téléchargements en cours (progression seulement), quand les réglages sont ouverts
  useEffect(() => {
    if (vue !== 'reglages') return
    const lireT = () => void connexion.current?.telechargements().then(setTelechargements, () => undefined)
    lireT()
    const t = setInterval(lireT, 3000)
    return () => clearInterval(t)
  }, [vue])

  const oublier = async () => {
    try {
      await connexion.current?.oublier()
    } catch {
      /* injoignable : on oublie quand même de ce côté */
    }
    connexion.current = null
    await oublierPc()
    setMessageJumelage(null)
    setLienRecu(null)
    setVue(null)
    setPhase('jumelage')
  }

  // ---------- rendu

  if (phase === 'demarrage') return <div className="appli" />

  if (phase === 'jumelage')
    return (
      <div className="appli">
        <Jumelage
          message={messageJumelage}
          lienRecu={lienRecu}
          surPret={(pc) => {
            connexion.current = new Connexion(pc)
            setMessageJumelage(null)
            setLienRecu(null)
            setPhase('pret')
            prevenir(`Relié à ${pc.nom}`)
          }}
        />
      </div>
    )

  const pc = connexion.current?.pc
  const etatPc: EtatPc | null = lien.etat === 'joint' ? lien.joint.etat : null
  const ton = lien.etat === 'joint' ? 'ok' : lien.etat === 'recherche' ? 'attente' : 'ko'
  const sousTitre =
    lien.etat === 'joint' ? `${pc?.nom ?? 'Ordinateur'} · ${NOMS_VOIES[lien.joint.voie]}` : lien.etat === 'recherche' ? 'Connexion…' : 'Ordinateur injoignable'
  const messages = courante?.messages ?? []
  const imagesSansVision = images.length > 0 && !!infoModele && !peutVoir(infoModele)
  const dernierUtilisateur = messages.map((m) => m.role).lastIndexOf('user')
  const trouvees = chercher(liste, recherche)

  return (
    <div
      className="appli"
      onTouchStart={(e) => {
        const t = e.touches[0]
        glisse.current = !vue && t.clientX < 24 ? { x: t.clientX, y: t.clientY } : null
      }}
      onTouchMove={(e) => {
        const g = glisse.current
        const t = e.touches[0]
        if (g && t.clientX - g.x > 60 && Math.abs(t.clientY - g.y) < 50) {
          glisse.current = null
          setVue('tiroir')
        }
      }}
    >
      <header className="barre">
        <button type="button" className="icone" onClick={() => setVue('tiroir')} aria-label="Discussions">
          <Icone nom="menu" />
        </button>
        <button type="button" className="choix-modele" onClick={() => (void chargerModeles(), setVue('modeles'))}>
          <span className="choix-nom">
            <span>{infoModele ? joliNom(infoModele.name) : modeles.length ? 'Choisir un modèle' : 'Modèles…'}</span>
            <Icone nom="bas" taille={14} />
          </span>
          <span className="choix-etat">
            <i className={`point ${ton}`} />
            {sousTitre}
          </span>
        </button>
        <button type="button" className="icone" onClick={() => setVue('reglages')} aria-label="Réglages">
          <Icone nom="reglages" />
        </button>
      </header>

      {lien.etat === 'injoignable' ? (
        <div className="bandeau danger bandeau-haut">
          <span>
            {lien.message === 'Ordinateur injoignable'
              ? 'Ordinateur injoignable : vérifiez qu’il est allumé, que Lumen est ouvert et l’accès activé. Hors de chez vous, « Accès depuis Internet » doit être activé dans Lumen.'
              : lien.message}
          </span>
          <button type="button" className="lien" onClick={() => (setLien({ etat: 'recherche' }), void rafraichir())}>
            Réessayer
          </button>
        </div>
      ) : null}

      <div
        className="fil"
        ref={filRef}
        onScroll={(e) => {
          const f = e.currentTarget
          enBas.current = f.scrollHeight - f.scrollTop - f.clientHeight < 80
        }}
      >
        {messages.length ? (
          messages.map((m, i) => (
            <Bulle
              key={m.id}
              m={m}
              enCours={enCours?.id === m.id}
              dernier={!enCours && (m.role === 'assistant' ? i === messages.length - 1 : i === dernierUtilisateur)}
              lecture={lecture === m.id}
              actions={actions.current}
            />
          ))
        ) : (
          <div className="accueil">
            <Logo taille={44} />
            <h1>Que puis-je faire pour vous ?</h1>
            <p className="muet">
              {etatPc?.charges.length
                ? `${joliNom(etatPc.charges[0].name)} est prêt sur ${etatPc.pc}.`
                : lien.etat === 'joint'
                  ? `Le modèle se chargera sur ${etatPc?.pc ?? 'l’ordinateur'} au premier message.`
                  : ' '}
            </p>
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s.titre}
                  type="button"
                  className="puce"
                  onClick={() => {
                    setBrouillon(s.texte)
                    setTimeout(() => {
                      const t = saisieRef.current
                      if (!t) return
                      t.focus()
                      t.setSelectionRange(s.texte.length, s.texte.length)
                    }, 30)
                  }}
                >
                  {s.titre}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      <footer className="saisie">
        {images.length || peutReflechir(infoModele) || imagesSansVision ? (
          <div className="saisie-options">
            {images.map((b, i) => (
              <span key={i} className="vignette">
                <img src={`data:image/jpeg;base64,${b}`} alt="" />
                <button type="button" onClick={() => setImages((x) => x.filter((_, j) => j !== i))} aria-label="Retirer l’image">
                  <Icone nom="fermer" taille={12} />
                </button>
              </span>
            ))}
            {peutReflechir(infoModele) ? (
              <button
                type="button"
                className={`puce${reflechir ? ' active' : ''}`}
                onClick={() => {
                  setReflechir(!reflechir)
                  pref.ecrire('reflechir', reflechir ? 'non' : 'oui')
                }}
                aria-pressed={reflechir}
              >
                <Icone nom="reflexion" taille={13} />
                Réfléchir
              </button>
            ) : null}
            {imagesSansVision ? <span className="avertissement">Ce modèle ne voit pas les images : choisissez un modèle « Vision ».</span> : null}
          </div>
        ) : null}
        <div className="saisie-ligne">
          <button
            type="button"
            className="icone"
            // iPhone : iOS propose déjà Photothèque / Prendre une photo / Fichiers ; Android : notre petit menu
            onClick={() => (plateforme === 'ios' ? galerieRef.current?.click() : setVue('images'))}
            aria-label="Ajouter une image"
            disabled={!!enCours}
          >
            <Icone nom="image" />
          </button>
          <textarea
            ref={saisieRef}
            value={brouillon}
            rows={1}
            placeholder="Message"
            onChange={(e) => {
              setBrouillon(e.target.value)
              const t = e.target
              t.style.height = 'auto'
              t.style.height = `${Math.min(t.scrollHeight, 140)}px`
            }}
          />
          {enCours ? (
            <button type="button" className="envoi arret" onClick={() => enCours.ctl.abort()} aria-label="Arrêter">
              <Icone nom="arret" />
            </button>
          ) : (
            <button type="button" className="envoi" onClick={envoyer} disabled={(!brouillon.trim() && !images.length) || !modele} aria-label="Envoyer">
              <Icone nom="envoyer" />
            </button>
          )}
        </div>
        <input ref={photoRef} type="file" accept="image/*" capture="environment" hidden onChange={(e) => (void ajouterImages(e.target.files), (e.target.value = ''))} />
        <input ref={galerieRef} type="file" accept="image/*" multiple hidden onChange={(e) => (void ajouterImages(e.target.files), (e.target.value = ''))} />
      </footer>

      {avis ? <div className="avis">{avis}</div> : null}

      {vue === 'images' ? (
        <div className="voile" onClick={() => setVue(null)}>
          <div className="menu-images" onClick={(e) => e.stopPropagation()}>
            <button type="button" onClick={() => (setVue(null), photoRef.current?.click())}>
              <Icone nom="photo" /> Prendre une photo
            </button>
            <button type="button" onClick={() => (setVue(null), galerieRef.current?.click())}>
              <Icone nom="image" /> Choisir dans les photos
            </button>
          </div>
        </div>
      ) : null}

      {vue === 'tiroir' ? (
        <div className="voile" onClick={() => setVue(null)}>
          <nav className="tiroir" onClick={(e) => e.stopPropagation()}>
            <div className="tiroir-tete">
              <Logo taille={26} />
              <span>Lumen</span>
            </div>
            <button type="button" className="bouton nouveau" onClick={() => void ouvrir(null)} disabled={!!enCours}>
              <Icone nom="plus" taille={18} /> Nouvelle discussion
            </button>
            {liste.length > 3 ? (
              <label className="recherche">
                <Icone nom="chercher" taille={16} />
                <input value={recherche} onChange={(e) => setRecherche(e.target.value)} placeholder="Rechercher" type="search" enterKeyHint="search" />
              </label>
            ) : null}
            <div className="tiroir-liste">
              {trouvees.length ? (
                trouvees.map((d) => (
                  <div key={d.id} className={`ligne-discussion${courante?.id === d.id ? ' active' : ''}`}>
                    <button type="button" className="ligne-ouvrir" onClick={() => void ouvrir(d)}>
                      <span className="ligne-titre">{d.titre}</span>
                      <span className="ligne-sous">
                        {quand(d.maj)} · {joliNom(d.modele)}
                      </span>
                    </button>
                    <button
                      type="button"
                      className={`mini${confirmer === d.id ? ' danger' : ''}`}
                      aria-label="Supprimer la discussion"
                      onClick={async () => {
                        if (confirmer !== d.id) return setConfirmer(d.id)
                        setConfirmer(null)
                        await supprimer(d.id)
                        if (courante?.id === d.id && !enCours) setCourante(null)
                        void relireListe()
                      }}
                    >
                      {confirmer === d.id ? 'Supprimer ?' : <Icone nom="corbeille" taille={16} />}
                    </button>
                  </div>
                ))
              ) : (
                <p className="muet petit">{recherche ? 'Aucune discussion ne contient ces mots.' : 'Vos discussions resteront sur ce téléphone.'}</p>
              )}
            </div>
          </nav>
        </div>
      ) : null}

      {vue === 'modeles' ? (
        <Feuille titre={`Modèles de ${pc?.nom ?? 'l’ordinateur'}`} surFermer={() => setVue(null)}>
          {modeles.length ? (
            modeles.map((m) => {
              const charge = charges.some((c) => c.name === m.name)
              return (
                <button key={m.name} type="button" className={`ligne-modele${m.name === modele ? ' active' : ''}`} onClick={() => choisirModele(m.name)}>
                  <span className="ligne-modele-texte">
                    <span className="ligne-titre">{joliNom(m.name)}</span>
                    <span className="ligne-sous">
                      {[quantDe(m.name, m.details?.quantization_level), taille(m.size), m.size > GEANT ? 'géant : chargement long' : ''].filter(Boolean).join(' · ')}
                    </span>
                    <span className="etiquettes">
                      {charge ? <span className="etiquette ok">chargé</span> : null}
                      {peutVoir(m) ? <span className="etiquette violet">Vision</span> : null}
                      {peutReflechir(m) ? <span className="etiquette info">Réflexion</span> : null}
                    </span>
                  </span>
                  {m.name === modele ? <Icone nom="ok" taille={18} /> : null}
                </button>
              )
            })
          ) : (
            <p className="muet">{lien.etat === 'joint' ? 'Aucun modèle de discussion dans le moteur de Lumen.' : 'L’ordinateur ne répond pas.'}</p>
          )}
        </Feuille>
      ) : null}

      {vue === 'reglages' ? (
        <Feuille titre="Réglages" surFermer={() => (setConfirmer(null), setVue(null))}>
          <section className="groupe">
            <h3>Ordinateur</h3>
            <div className="carte">
              <div className="carte-ligne">
                <Icone nom="ordinateur" />
                <span className="carte-texte">
                  <b>{pc?.nom ?? 'Ordinateur'}</b>
                  <span className="muet">
                    <i className={`point ${ton}`} />{' '}
                    {lien.etat === 'joint' ? `Joignable par ${NOMS_VOIES[lien.joint.voie]} (${lien.joint.adresse})` : lien.etat === 'recherche' ? 'Connexion…' : 'Injoignable'}
                  </span>
                </span>
              </div>
              <div className="carte-ligne">
                <span className="carte-texte">
                  <span className="muet">Modèle chargé</span>
                  {etatPc?.charges.length ? (
                    etatPc.charges.map((c) => (
                      <b key={c.name}>
                        {joliNom(c.name)} <span className="muet">· {taille(c.size)} en mémoire</span>
                      </b>
                    ))
                  ) : (
                    <b>{etatPc ? 'Aucun' : '—'}</b>
                  )}
                </span>
              </div>
            </div>
          </section>

          <section className="groupe">
            <h3>Mémoire du moteur de Lumen</h3>
            <div className="segments" role="radiogroup" aria-label="Mode mémoire">
              {(['rapide', 'econome'] as const).map((m) => (
                <button key={m} type="button" role="radio" aria-checked={memoire === m} className={memoire === m ? 'actif' : ''} onClick={() => void changerMemoire(m)} disabled={!etatPc}>
                  {m === 'rapide' ? 'Rapide' : 'Économe'}
                  <span>{m === 'rapide' ? '≈ 20 Go' : '≈ 12 à 14 Go'}</span>
                </button>
              ))}
            </div>
            <p className="muet petit">
              {memoire === 'econome'
                ? 'Garde moins d’experts en mémoire et en relit davantage sur le SSD : un peu plus lent, de la place pour les autres applications.'
                : 'Garde beaucoup d’experts en mémoire : le plus rapide pour les modèles géants. À choisir quand rien d’autre de lourd ne tourne.'}
            </p>
          </section>

          <section className="groupe">
            <h3>Consignes pour l’IA</h3>
            <textarea
              className="consignes"
              value={consignes}
              rows={3}
              maxLength={4000}
              placeholder="Par exemple : réponds en français, brièvement, en me tutoyant."
              onChange={(e) => {
                setConsignes(e.target.value)
                pref.ecrire('consignes', e.target.value)
              }}
            />
            <p className="muet petit">Envoyées avant chaque discussion, à tous les modèles. Gardées sur ce téléphone.</p>
          </section>

          {telechargements.length ? (
            <section className="groupe">
              <h3>Téléchargements sur l’ordinateur</h3>
              {telechargements.map((t) => (
                <div key={t.model} className="carte telechargement">
                  <b>{joliNom(t.model)}</b>
                  <span className="muet petit">{t.total ? `${taille(t.completed)} sur ${taille(t.total)}` : t.status}</span>
                  <progress value={t.completed ?? 0} max={t.total || 1} />
                </div>
              ))}
            </section>
          ) : null}

          <section className="groupe">
            <h3>Ce téléphone</h3>
            <p className="muet petit">
              Jumelé sous le nom « {pc?.appareil.nom} ». Connexion chiffrée, sans service tiers ; le téléphone n’a accès qu’aux discussions, aux
              modèles et au mode mémoire.
            </p>
            <button
              type="button"
              className="bouton"
              onClick={async () => (confirmer === 'historique' ? (await toutSupprimer(), setListe([]), setCourante(null), setConfirmer(null), prevenir('Historique effacé')) : setConfirmer('historique'))}
            >
              {confirmer === 'historique' ? 'Confirmer : tout effacer' : `Effacer l’historique (${liste.length})`}
            </button>
            <button type="button" className="bouton danger" onClick={() => (confirmer === 'oublier' ? void oublier() : setConfirmer('oublier'))}>
              {confirmer === 'oublier' ? 'Confirmer : oublier cet ordinateur' : 'Oublier cet ordinateur'}
            </button>
          </section>
          <p className="muet petit centre">Lumen mobile 0.2 · © 2026 Nixovel</p>
        </Feuille>
      ) : null}
    </div>
  )
}
