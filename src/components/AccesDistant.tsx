// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Réglages → « Accès depuis le téléphone » : active le serveur de agent/distant.ts (arrêté par défaut), affiche le QR
 * code de jumelage, liste les appareils (révocables) et le journal des connexions.
 * L'appli du téléphone est dans mobile/.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Ban, Copy, Globe, Laptop, QrCode, Smartphone } from 'lucide-react'
import { toast } from '../store'
import { Button, StatusDot, Tag, useCopy } from './ui'
import { SynchroAppareil } from './Synchro'
import type { AppareilSynchro } from '../lib/synchro'

type Adresse = { ip: string; type: 'reseau' | 'prive' | 'nom' | 'internet' | 'tor' }
type Internet = {
  demande: boolean
  box: string | null
  ip: string | null
  ouvert: boolean
  bail: number
  erreur: string | null
  ipv6: string[]
  publique: string
  ipLocale: string | null
}
/** Accès par Tor (service .onion, agent/tor.ts) : joignable dehors sans rien ouvrir dans la box. */
type AccesTor = { demande: boolean; etat: 'arrete' | 'demarrage' | 'pret' | 'erreur'; progression: number; onion: string | null; erreur: string | null; installe: boolean }
/** Pas de mise en veille tant que l'accès écoute (agent/veille.ts) ; « demande » : l'option, active par défaut. */
type Eveil = { demande: boolean; voulu: boolean; etat: 'libre' | 'demarrage' | 'tenu' | 'erreur' | 'indisponible'; erreur: string | null; depuis: string | null }
/** Démarrer Lumen avec Windows (agent/demarrage.ts), coupé par défaut. */
type Demarrage = { pris: boolean; actif: boolean; raccourci: boolean; registre: boolean; bureau: string | null; lanceParBureau: boolean }
type Appareil = { id: string; nom: string; plateforme: string; ordinateur?: boolean; gestion?: boolean; pc?: boolean; cree: string; vu: string | null; ip: string | null; enLigne: boolean; synchro?: boolean; synchroEtat?: AppareilSynchro }
type Ligne = { t: string; ip: string; appareil: string | null; nom?: string; methode: string; route: string; statut: number; ms: number; modele?: string; internet?: boolean }
type Etat = {
  actif: boolean
  demande: boolean
  port: number
  pc: string
  adresses: Adresse[]
  empreinte: string | null
  erreur: string | null
  appareils: Appareil[]
  internet: Internet
  tor?: AccesTor
  eveil?: Eveil
  demarrage?: Demarrage
  web: boolean
  journal: Ligne[]
}
type Jumelage = { lien: string; svg: string; expire: string }
/** Code d'un téléphone hors du Wi-Fi (par Tor) : plus long que les 5 min d'un QR code scanné sur place. */
const MINUTES_LOIN = 60
/** Jumelage d'un autre ordinateur (le Lumen d'un Mac, agent/pc-distant.ts) : sans QR code, à recopier ou à coller. */
type JumelageOrdinateur = { lien: string; expire: string; code: string; empreinte: string; empreinte_courte: string; adresses: Adresse[]; port: number; pc: string }

const PLATEFORMES: Record<string, string> = { ios: 'iPhone', android: 'Android', mac: 'Mac', windows: 'PC Windows', linux: 'Linux' }

async function appel<T>(chemin: string, corps?: unknown): Promise<T> {
  const r = await fetch(`/distant${chemin}`, {
    method: corps === undefined ? 'GET' : 'POST',
    headers: { 'x-lumen-distant': '1', ...(corps === undefined ? {} : { 'Content-Type': 'application/json' }) },
    body: corps === undefined ? undefined : JSON.stringify(corps),
  })
  const json = (await r.json().catch(() => ({}))) as T & { error?: string }
  if (!r.ok) throw new Error(json.error ?? `Erreur ${r.status}`)
  return json
}

const quand = (iso: string | null) => {
  if (!iso) return 'jamais'
  const s = Math.round((Date.now() - Date.parse(iso)) / 1000)
  if (s < 60) return 'à l’instant'
  if (s < 3600) return `il y a ${Math.round(s / 60)} min`
  if (s < 86400) return `il y a ${Math.round(s / 3600)} h`
  return new Date(iso).toLocaleDateString('fr-FR', { day: 'numeric', month: 'short' })
}

const TYPES: Record<Adresse['type'], string> = { reseau: 'Wi-Fi / réseau local', prive: 'réseau privé', nom: 'nom Bonjour', internet: 'Internet', tor: 'Tor (.onion)' }

/**
 * Accès depuis Internet, sans aucun service tiers : la box ouvre le port (UPnP) et donne l'adresse publique, ou
 * l'IPv6 publique de l'ordinateur, ou une adresse indiquée à la main (port redirigé soi-même dans la box).
 */
function InternetSection({ etat, surEtat }: { etat: Etat; surEtat: (e: Etat) => void }) {
  const n = etat.internet
  const [occupe, setOccupe] = useState(false)
  const [confirmer, setConfirmer] = useState(false)
  const [publique, setPublique] = useState(n.publique)
  const envoyer = async (corps: { actif?: boolean; publique?: string }) => {
    setOccupe(true)
    try {
      surEtat(await appel<Etat>('/internet', corps))
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }
  const voies: string[] = []
  if (n.ouvert && n.ip) voies.push(`IPv4 : ${n.ip}:${etat.port}, ouvert par la box « ${n.box ?? 'box'} »${n.bail ? ' (renouvelé toutes les 20 min)' : ''}`)
  if (n.publique) voies.push(`adresse indiquée : ${n.publique}:${etat.port}`)
  if (n.ipv6.length) voies.push(`IPv6 : ${n.ipv6[0]}${n.ipv6.length > 1 ? ` (+${n.ipv6.length - 1})` : ''}, si le pare-feu de la box laisse entrer le port ${etat.port}`)
  return (
    <>
      <button
        type="button"
        className="toggle-row"
        // Activer demande une confirmation (port ouvert sur Internet) ; désactiver est immédiat
        onClick={() => (n.demande ? void envoyer({ actif: false }) : setConfirmer(true))}
        aria-pressed={n.demande}
        disabled={occupe}
      >
        <span className="toggle-text">
          <span className="label-sm">Accès depuis Internet, sans service tiers</span>
          <span className="caption muted">
            {n.demande
              ? voies.length
                ? `Joignable hors de chez vous : ${voies.join(' · ')}.`
                : 'Aucune adresse publique pour l’instant.'
              : 'Désactivé : rien n’est ouvert sur Internet, le téléphone ne joint cet ordinateur que sur le même réseau.'}
          </span>
        </span>
        <span className={`switch${n.demande ? ' is-on' : ''}`}>
          <i />
        </span>
      </button>
      {confirmer && !n.demande ? (
        <div className="field-row" style={{ alignItems: 'flex-start' }}>
          <span className="toggle-text">
            <span className="caption danger">
              Activer ouvre le port {etat.port} de votre box vers cet ordinateur : il devient visible depuis Internet. Seuls les téléphones déjà
              jumelés peuvent l’utiliser (jeton propre à chaque téléphone, HTTPS au certificat épinglé, blocage après des échecs répétés) ; le
              jumelage reste possible seulement à la maison. Le port est refermé dès que vous désactivez cet accès ou que Lumen s’arrête.
            </span>
            <span>
              <Button small variant="danger" onClick={() => (setConfirmer(false), void envoyer({ actif: true }))}>
                Ouvrir l’accès depuis Internet
              </Button>{' '}
              <Button small variant="ghost" onClick={() => setConfirmer(false)}>
                Annuler
              </Button>
            </span>
          </span>
        </div>
      ) : null}
      {n.demande ? (
        <>
          {n.erreur ? <p className="caption danger">{n.erreur}</p> : null}
          {!n.ouvert ? (
            <p className="caption muted">
              Sans UPnP : dans l’interface de votre box, redirigez le port {etat.port} (TCP) vers {n.ipLocale ?? 'cet ordinateur'}, puis indiquez ici votre
              adresse publique (affichée par la box) ou votre nom de domaine.
            </p>
          ) : null}
          <div className="field-row">
            <input className="input mono" value={publique} onChange={(e) => setPublique(e.target.value)} placeholder="Adresse publique ou nom (facultatif)" spellCheck={false} />
            <Button small disabled={occupe || publique.trim() === n.publique} onClick={() => void envoyer({ publique: publique.trim() })}>
              Enregistrer
            </Button>
          </div>
          <p className="caption muted">
            Par cette voie, seuls les téléphones déjà jumelés passent : le jumelage se fait à la maison (QR code sur le même réseau), ou de
            partout avec « Téléphone, pas le même Wi-Fi » (par Tor). L’ordinateur doit rester allumé, sans veille. Après un changement d’adresse, ouvrez l’appli une fois à la maison.
          </p>
        </>
      ) : null}
    </>
  )
}

/**
 * Accès par Tor : un service .onion mène à cet ordinateur. Rien à ouvrir dans la box (box sans code, adresse IPv4
 * partagée de l'opérateur) ; pour les ordinateurs jumelés (le Lumen d'un Mac) et l'appli Android (Tor intégré), pas pour
 * l'appli iPhone.
 */
function TorSection({ etat, surEtat }: { etat: Etat; surEtat: (e: Etat) => void }) {
  const t = etat.tor
  const [occupe, setOccupe] = useState(false)
  if (!t) return null
  const basculer = async () => {
    setOccupe(true)
    try {
      surEtat(await appel<Etat>('/tor', { actif: !t.demande }))
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }
  const detail = !t.demande
    ? 'Désactivé. Pour joindre cet ordinateur de dehors sans rien régler dans la box (box sans code, adresse partagée par l’opérateur) : un ordinateur ou un téléphone Android jumelé passe par le réseau Tor.'
    : t.etat === 'pret'
      ? `Joignable par Tor : ${t.onion ?? '…'}. Les appareils jumelés l’apprennent à leur prochaine connexion.`
      : t.etat === 'demarrage'
        ? `Connexion au réseau Tor… ${t.progression ? `${t.progression} %` : ''}`
        : t.etat === 'erreur'
          ? 'Tor ne fonctionne pas (voir ci-dessous).'
          : 'En attente : activez d’abord l’accès depuis le téléphone.'
  return (
    <>
      <button type="button" className="toggle-row" onClick={() => void basculer()} aria-pressed={t.demande} disabled={occupe}>
        <span className="toggle-text">
          <span className="label-sm">Accès par Tor, sans toucher à la box</span>
          <span className="caption muted">{detail}</span>
        </span>
        <span className={`switch${t.demande ? ' is-on' : ''}`}>
          <i />
        </span>
      </button>
      {t.demande && t.erreur ? <p className="caption danger">{t.erreur}</p> : null}
      {t.demande ? (
        <p className="caption muted">
          Aucun port n’est ouvert : c’est cet ordinateur qui se connecte au réseau Tor, comme pour une page web. Seuls les appareils déjà
          jumelés passent (même jeton, même certificat épinglé) ; on peut aussi s’y jumeler, avec un code à usage unique : un ordinateur avec son
          lien, un téléphone avec « Téléphone, pas le même Wi-Fi ». Plus lent qu’en direct : une à deux secondes de plus avant le premier mot.
          L’appli Android a Tor intégré ; l’appli iPhone ne passe pas par Tor.
        </p>
      ) : null}
    </>
  )
}

/**
 * Cet ordinateur en serveur, pour s'en servir loin de lui : pas de veille tant que l'accès écoute, démarrage avec
 * Windows, et ce qui se passe si le serveur de Lumen s'arrête (relancé par l'application de bureau, ou pas).
 */
function ServeurSection({ etat, surEtat }: { etat: Etat; surEtat: (e: Etat) => void }) {
  const [occupe, setOccupe] = useState(false)
  const v = etat.eveil
  const d = etat.demarrage
  const envoyer = async (chemin: string, actif: boolean) => {
    setOccupe(true)
    try {
      surEtat(await appel<Etat>(chemin, { actif }))
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }
  const detailEveil = !v
    ? ''
    : !v.demande
      ? 'Désactivé : l’ordinateur suit ses réglages d’alimentation. Endormi, il ne répond plus au téléphone ni au Mac.'
      : v.etat === 'tenu'
        ? 'Cet ordinateur ne s’endort pas tout seul tant que l’accès est ouvert (l’écran, lui, s’éteint). Rendu dès que l’accès se ferme ou que Lumen s’arrête ; la veille demandée (menu, bouton, capot fermé) reste possible.'
        : v.etat === 'demarrage'
          ? 'Demande en cours…'
          : v.etat === 'erreur'
            ? 'La demande ne tient pas (nouvel essai automatique) : voir ci-dessous.'
            : v.etat === 'indisponible'
              ? (v.erreur ?? 'Non pris en charge sur ce système.')
              : 'En attente : l’accès n’écoute pas encore.'
  const montrerDemarrage = !!d?.pris && (etat.demande || d.actif)
  return (
    <>
      {v && etat.demande ? (
        <>
          <button type="button" className="toggle-row" onClick={() => void envoyer('/eveil', !v.demande)} aria-pressed={v.demande} disabled={occupe}>
            <span className="toggle-text">
              <span className="label-sm">
                {v.demande && v.etat === 'tenu' ? <StatusDot tone="success" /> : null} Empêcher la mise en veille tant que l’accès est ouvert
              </span>
              <span className="caption muted">{detailEveil}</span>
            </span>
            <span className={`switch${v.demande ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
          {v.demande && v.etat === 'erreur' && v.erreur ? <p className="caption danger">{v.erreur}</p> : null}
        </>
      ) : null}
      {d && montrerDemarrage ? (
        <button
          type="button"
          className="toggle-row"
          onClick={() => void envoyer('/demarrage', !d.actif)}
          aria-pressed={d.actif}
          // Activer demande Lumen.exe (c'est lui que Windows lance) ; couper est toujours possible
          disabled={occupe || (!d.actif && !d.bureau)}
        >
          <span className="toggle-text">
            <span className="label-sm">Démarrer Lumen avec Windows</span>
            <span className="caption muted">
              {d.actif
                ? `Lumen démarre sans fenêtre à l’ouverture de votre session Windows${d.registre && !d.raccourci ? ' (activé depuis le menu de l’icône près de l’horloge)' : ''} : l’accès revient tout seul après un redémarrage (mise à jour, coupure de courant), dès que la session s’ouvre.`
                : d.bureau
                  ? 'Désactivé (par défaut) : après un redémarrage de l’ordinateur, l’accès ne revient qu’une fois Lumen rouvert.'
                  : 'Indisponible : l’application de bureau de Lumen (Lumen.exe), que Windows lancerait, est introuvable. Relancez l’installation (« lumen update »).'}
            </span>
          </span>
          <span className={`switch${d.actif ? ' is-on' : ''}`}>
            <i />
          </span>
        </button>
      ) : null}
      {d?.pris && etat.actif ? (
        <p className="caption muted">
          {d.lanceParBureau
            ? 'Lancé par l’application de bureau : fermer la fenêtre de Lumen ne coupe pas l’accès, et si le serveur de Lumen s’arrête de lui-même, elle le relance (5 fois en 15 minutes au plus). « Quitter Lumen » (icône près de l’horloge) arrête tout.'
            : 'Lumen tourne ici hors de l’application de bureau (commande « lumen » dans un terminal) : fermer cette fenêtre coupe l’accès, et rien ne relance le serveur s’il s’arrête. Pour un ordinateur serveur, ouvrez plutôt Lumen par son raccourci « Lumen ».'}
        </p>
      ) : null}
    </>
  )
}

export function AccesDistantSection() {
  const [etat, setEtat] = useState<Etat | null>(null)
  const [indispo, setIndispo] = useState(false)
  const [occupe, setOccupe] = useState(false)
  // loin : QR code d'un téléphone qui n'est pas sur le même Wi-Fi (le code passe par Tor)
  const [qr, setQr] = useState<(Jumelage & { loin: boolean }) | null>(null)
  const [confirmerTor, setConfirmerTor] = useState(false)
  // QR code « loin » demandé pendant que Tor se connecte encore : affiché dès qu'il est prêt
  const [attendreTor, setAttendreTor] = useState(false)
  const [ordi, setOrdi] = useState<JumelageOrdinateur | null>(null)
  const [confirmerGestion, setConfirmerGestion] = useState<string | null>(null)
  const [confirmerPc, setConfirmerPc] = useState<string | null>(null)
  const [copie, copier] = useCopy()
  const nbAppareils = useRef(-1)

  const relire = useCallback(async () => {
    try {
      const e = await appel<Etat>('/etat')
      setIndispo(false)
      setEtat(e)
      // Un nouvel appareil vient de se jumeler : le QR code (ou le code d'un ordinateur, à usage unique) disparaît
      if (nbAppareils.current >= 0 && e.appareils.length > nbAppareils.current) {
        setQr(null)
        setOrdi(null)
        toast(`« ${e.appareils[e.appareils.length - 1].nom} » est jumelé`, 'success')
      }
      nbAppareils.current = e.appareils.length
    } catch {
      setIndispo(true)
    }
  }, [])

  useEffect(() => {
    void relire()
    const t = setInterval(() => void relire(), 4000)
    return () => clearInterval(t)
  }, [relire])

  // Le code expire (5 min ; 1 h pour un téléphone hors du Wi-Fi)
  useEffect(() => {
    if (!qr) return
    const t = setTimeout(() => setQr(null), Math.max(0, Date.parse(qr.expire) - Date.now()))
    return () => clearTimeout(t)
  }, [qr])
  useEffect(() => {
    if (!ordi) return
    const t = setTimeout(() => setOrdi(null), Math.max(0, Date.parse(ordi.expire) - Date.now()))
    return () => clearTimeout(t)
  }, [ordi])

  const basculer = async () => {
    if (!etat) return
    setOccupe(true)
    try {
      const e = await appel<Etat>('/activer', { actif: !etat.demande })
      setEtat(e)
      if (!e.demande) {
        setQr(null)
        setAttendreTor(false)
      }
      if (e.erreur) toast(e.erreur, 'danger')
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }

  const basculerWeb = async () => {
    if (!etat) return
    try {
      setEtat(await appel<Etat>('/web', { actif: !etat.web }))
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }

  const jumeler = useCallback(async (loin: boolean) => {
    setAttendreTor(false)
    setConfirmerTor(false)
    try {
      setQr({ ...(await appel<Jumelage>('/jumelage', loin ? { tor: true, minutes: MINUTES_LOIN } : {})), loin })
      setOrdi(null)
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }, [])

  // Téléphone sur un autre Wi-Fi, ou en 4G/5G : le lien porte l'adresse .onion de cet ordinateur. Il faut l'accès par Tor :
  // proposé s'il est coupé, attendu s'il se connecte encore
  const tor = etat?.tor
  const torPret = tor?.etat === 'pret' && !!tor.onion
  const jumelerLoin = () => {
    if (torPret) void jumeler(true)
    else if (tor?.demande && tor.etat !== 'erreur') setAttendreTor(true)
    else setConfirmerTor(true)
  }
  const activerTorEtJumeler = async () => {
    setOccupe(true)
    try {
      // Après une erreur, l'accès par Tor est encore « demandé » : coupé puis relancé
      if (tor?.demande) await appel<Etat>('/tor', { actif: false })
      // Attente commencée avec le nouvel état : l'ancien (coupé, ou en erreur) l'annulerait aussitôt
      setEtat(await appel<Etat>('/tor', { actif: true }))
      setAttendreTor(true)
      setConfirmerTor(false)
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }
  useEffect(() => {
    if (!attendreTor || !tor) return
    if (torPret) void jumeler(true)
    else if (tor.etat === 'erreur' || !tor.demande) setAttendreTor(false) // l'erreur s'affiche sous « Accès par Tor »
  }, [attendreTor, tor, torPret, jumeler])

  // Un autre ordinateur (Lumen sur un Mac) : code court et empreinte à recopier, ou lien à coller
  const jumelerOrdinateur = async () => {
    try {
      setAttendreTor(false)
      setConfirmerTor(false)
      setOrdi(await appel<JumelageOrdinateur>('/jumelage', { ordinateur: true }))
      setQr(null)
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }

  // Agir sur ce PC depuis l'appareil (outils de l'agent, VPN ; agent/distant-pc.ts) : coupé par défaut, donné ici seulement
  const permettrePc = async (a: Appareil, pc: boolean) => {
    setConfirmerPc(null)
    try {
      setEtat(await appel<Etat>('/permission', { id: a.id, pc }))
      toast(pc ? `« ${a.nom} » peut agir sur ce PC (chaque action acceptée sur lui)` : `« ${a.nom} » ne peut plus agir sur ce PC`, 'success')
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }

  // Télécharger et supprimer des modèles depuis cet appareil : coupé par défaut, donné ici seulement
  const permettre = async (a: Appareil, gestion: boolean) => {
    setConfirmerGestion(null)
    try {
      setEtat(await appel<Etat>('/permission', { id: a.id, gestion }))
      toast(gestion ? `« ${a.nom} » peut télécharger et supprimer des modèles ici` : `« ${a.nom} » ne peut plus télécharger ni supprimer de modèles`, 'success')
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }

  const revoquer = async (a: Appareil) => {
    try {
      setEtat(await appel<Etat>('/revoquer', { id: a.id }))
      nbAppareils.current -= 1
      toast(`« ${a.nom} » n’a plus accès`, 'success')
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }

  return (
    <section className="dialog-section">
      <span className="label">Accès depuis le téléphone</span>
      <p className="caption muted">
        Discutez avec les modèles du moteur de Lumen depuis l’appli Lumen de votre iPhone ou Android. Connexion chiffrée (HTTPS,
        certificat propre à cet ordinateur), un jeton par téléphone, révocable. Le téléphone n’a accès qu’aux discussions, à la liste
        des modèles, au mode mémoire, à la copie des petits modèles qu’il peut faire tourner lui-même (Android, à la maison
        seulement) et, si vous le permettez, à la recherche sur Internet. Il peut vous envoyer des fichiers de tout type (photos,
        APK…), rangés dans Téléchargements\Lumen sans jamais être ouverts. Agir sur ce PC (commandes, créer un site ou une appli,
        fichiers, VPN), comme le mode Agent, seulement si vous le permettez ci-dessous pour ce téléphone : chaque action est alors
        montrée et acceptée sur le téléphone avant d’être faite ici, et notée dans ~/.lumen/distant/actions.jsonl.
      </p>
      <p className="caption muted">
        Le Lumen d’un autre ordinateur (votre Mac) peut aussi s’en servir comme serveur : choisir, charger, décharger et préchauffer un
        modèle d’ici, discuter avec lui, voir la mémoire et la carte graphique. Télécharger ou supprimer des modèles seulement si vous le
        lui permettez ci-dessous (coupé par défaut).
      </p>
      {indispo || !etat ? (
        <p className="caption muted">{indispo ? 'Réglage indisponible : le serveur de Lumen ne répond pas sur /distant.' : 'Chargement…'}</p>
      ) : (
        <>
          <button type="button" className="toggle-row" onClick={() => void basculer()} aria-pressed={etat.demande} disabled={occupe}>
            <span className="toggle-text">
              <span className="label-sm">
                {etat.actif ? <StatusDot tone="success" /> : null} Autoriser l’accès depuis le téléphone
              </span>
              <span className="caption muted">
                {etat.actif
                  ? `Ouvert sur le port ${etat.port} : ${etat.adresses.map((a) => `${a.ip} (${TYPES[a.type]})`).join(', ') || 'aucune adresse réseau'}`
                  : 'Désactivé : rien n’écoute en dehors de cet ordinateur.'}
              </span>
            </span>
            <span className={`switch${etat.demande ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
          {etat.erreur ? <p className="caption danger">{etat.erreur}</p> : null}
          <ServeurSection etat={etat} surEtat={setEtat} />

          {etat.actif ? (
            <>
              <button type="button" className="toggle-row" onClick={() => void basculerWeb()} aria-pressed={etat.web}>
                <span className="toggle-text">
                  <span className="label-sm">Recherche sur Internet pour l’assistant du téléphone</span>
                  <span className="caption muted">
                    {etat.web
                      ? 'L’IA du téléphone peut chercher sur le web et lire des pages publiques, par cet ordinateur (lecture seule, sans compte). Le reste de ses actions (itinéraires, appels, rappels…) se fait sur le téléphone.'
                      : 'Désactivée : l’IA du téléphone répond sans Internet.'}
                  </span>
                </span>
                <span className={`switch${etat.web ? ' is-on' : ''}`}>
                  <i />
                </span>
              </button>
              <InternetSection etat={etat} surEtat={setEtat} />
              <TorSection etat={etat} surEtat={setEtat} />
              <div className="field-row" style={{ flexWrap: 'wrap' }}>
                <Button icon={QrCode} onClick={() => void jumeler(false)}>
                  {qr && !qr.loin ? 'Nouveau QR code' : 'Jumeler un téléphone'}
                </Button>
                {tor ? (
                  <Button icon={Globe} onClick={jumelerLoin} disabled={attendreTor}>
                    {qr?.loin ? 'Nouveau QR code' : 'Téléphone, pas le même Wi-Fi'}
                  </Button>
                ) : null}
                <Button icon={Laptop} onClick={() => void jumelerOrdinateur()}>
                  {ordi ? 'Nouveau code' : 'Jumeler un ordinateur'}
                </Button>
              </div>
              {confirmerTor && !torPret ? (
                <div className="field-row" style={{ alignItems: 'flex-start' }}>
                  <span className="toggle-text">
                    <span className="caption">
                      Pour joindre cet ordinateur depuis un autre Wi-Fi ou en 4G/5G, le téléphone passe par le réseau Tor : il faut activer « Accès par
                      Tor » (ci-dessus). Aucun port n’est ouvert dans votre box, et seuls vos appareils jumelés passent. Vous pouvez le couper quand
                      vous voulez.
                    </span>
                    <span>
                      <Button small disabled={occupe} onClick={() => void activerTorEtJumeler()}>
                        Activer et afficher le QR code
                      </Button>{' '}
                      <Button small variant="ghost" onClick={() => setConfirmerTor(false)}>
                        Annuler
                      </Button>
                    </span>
                  </span>
                </div>
              ) : null}
              {attendreTor ? (
                <p className="caption muted" role="status">
                  Connexion au réseau Tor… {tor?.progression ? `${tor.progression} % ` : ''}Le QR code s’affiche dès que c’est prêt (une minute au plus, en général).
                </p>
              ) : null}
              {ordi ? (
                <div className="field-row" style={{ alignItems: 'flex-start' }}>
                  <span className="toggle-text">
                    <span className="label-sm">Sur l’autre ordinateur : Lumen → Réglages → « PC distant »</span>
                    <span className="caption muted">Collez-y le lien (le plus simple), ou recopiez, à la maison (même réseau que cet ordinateur) :</span>
                    <span className="mono-sm">
                      Adresse : {ordi.adresses.filter((a) => a.type !== 'internet' && a.type !== 'tor').map((a) => a.ip).join(' ou ') || 'aucune adresse réseau'} · port {ordi.port}
                    </span>
                    <span className="mono-sm">
                      Code : <b>{ordi.code}</b>
                    </span>
                    <span className="mono-sm">
                      Empreinte : <b>{ordi.empreinte_courte}</b>
                    </span>
                    <span className="caption muted">
                      Code à usage unique, valable 5 minutes. L’empreinte prouve à l’autre ordinateur qu’il parle bien à celui-ci : sans elle, rien
                      ne part. Gardez le code pour vous : il donne accès à vos modèles.
                    </span>
                    <span>
                      <Button small variant="ghost" icon={Copy} onClick={() => void copier(ordi.lien)}>
                        {copie ? 'Copié' : 'Copier le lien'}
                      </Button>
                    </span>
                  </span>
                </div>
              ) : null}
              {qr ? (
                <div className="field-row" style={{ alignItems: 'flex-start', gap: 16, flexWrap: 'wrap' }}>
                  <img
                    src={`data:image/svg+xml;utf8,${encodeURIComponent(qr.svg)}`}
                    alt="QR code de jumelage"
                    // Plus grand pour un téléphone hors du Wi-Fi : son lien est plus long, ses carrés plus petits
                    width={qr.loin ? 264 : 208}
                    height={qr.loin ? 264 : 208}
                    style={{ borderRadius: 10, background: '#fff', flex: 'none' }}
                  />
                  <span className="toggle-text" style={{ flex: '1 1 200px' }}>
                    <span className="label-sm">Scannez-le avec l’appareil photo du téléphone</span>
                    <span className="caption muted">
                      Il ouvre l’appli Lumen, qui se jumelle toute seule{qr.loin ? ', sur n’importe quel Wi-Fi ou en 4G/5G (une minute au plus la première fois)' : ''}. Code à
                      usage unique, {qr.loin ? `valable jusqu’à ${new Date(qr.expire).toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })}` : 'valable 5 minutes'}. Gardez-le
                      pour vous : il donne accès à vos modèles.
                    </span>
                    <span className="caption muted">
                      {qr.loin
                        ? 'Le téléphone n’est pas devant cet écran : copiez le lien, envoyez-le-vous, et collez-le dans l’appli. Android seulement : un iPhone se jumelle sur le même Wi-Fi.'
                        : 'Sans appareil photo : copiez le lien et collez-le dans l’appli. Le téléphone est sur un autre Wi-Fi ou en 4G ? Prenez l’autre bouton.'}
                    </span>
                    <span>
                      <Button small variant="ghost" icon={Copy} onClick={() => void copier(qr.lien)}>
                        {copie ? 'Copié' : 'Copier le lien'}
                      </Button>
                    </span>
                  </span>
                </div>
              ) : null}
            </>
          ) : null}

          {etat.appareils.length ? (
            etat.appareils.map((a) => (
              <div key={a.id}>
                <div className="field-row">
                  <span className="toggle-text">
                    <span className="label-sm">
                      {a.ordinateur ? <Laptop size={14} style={{ verticalAlign: '-2px' }} /> : <Smartphone size={14} style={{ verticalAlign: '-2px' }} />} {a.nom}{' '}
                      {a.enLigne ? <Tag tone="success">en ligne</Tag> : null}
                    </span>
                    <span className="caption muted">
                      {PLATEFORMES[a.plateforme] ?? 'Appareil'} · jumelé {quand(a.cree)} · vu {quand(a.vu)}
                      {a.ip ? ` · ${a.ip}` : ''}
                    </span>
                  </span>
                  <Button small variant="danger" icon={Ban} onClick={() => void revoquer(a)}>
                    Révoquer
                  </Button>
                </div>
                {a.ordinateur ? (
                  <button
                    type="button"
                    className="toggle-row"
                    // Permettre demande une confirmation ; retirer est immédiat
                    onClick={() => (a.gestion ? void permettre(a, false) : setConfirmerGestion(a.id))}
                    aria-pressed={!!a.gestion}
                  >
                    <span className="toggle-text">
                      <span className="label-sm">Télécharger et supprimer des modèles depuis « {a.nom} »</span>
                      <span className="caption muted">
                        {a.gestion
                          ? 'Permis : il peut télécharger des modèles sur cet ordinateur (depuis Hugging Face) et en supprimer.'
                          : 'Non permis (par défaut) : il discute, change de modèle, charge, décharge et préchauffe, mais ne télécharge ni ne supprime rien ici.'}
                      </span>
                    </span>
                    <span className={`switch${a.gestion ? ' is-on' : ''}`}>
                      <i />
                    </span>
                  </button>
                ) : null}
                {confirmerGestion === a.id && !a.gestion ? (
                  <div className="field-row" style={{ alignItems: 'flex-start' }}>
                    <span className="toggle-text">
                      <span className="caption danger">
                        « {a.nom} » pourra télécharger des modèles sur le disque de cet ordinateur (souvent plusieurs dizaines de Go) et en
                        supprimer, y compris depuis Internet si l’accès depuis Internet est activé. Retirez cette permission quand vous voulez.
                      </span>
                      <span>
                        <Button small variant="danger" onClick={() => void permettre(a, true)}>
                          Permettre
                        </Button>{' '}
                        <Button small variant="ghost" onClick={() => setConfirmerGestion(null)}>
                          Annuler
                        </Button>
                      </span>
                    </span>
                  </div>
                ) : null}
                {/* Agir sur ce PC depuis cet appareil : outils de l'agent et VPN, chaque action acceptée sur lui (coupé par défaut) */}
                <button
                  type="button"
                  className="toggle-row"
                  // Permettre demande une confirmation ; retirer est immédiat
                  onClick={() => (a.pc ? void permettrePc(a, false) : setConfirmerPc(a.id))}
                  aria-pressed={!!a.pc}
                >
                  <span className="toggle-text">
                    <span className="label-sm">Agir sur ce PC depuis « {a.nom} »</span>
                    <span className="caption muted">
                      {a.pc
                        ? 'Permis : son assistant peut lancer des commandes, créer et modifier des fichiers (un site, une appli…), ouvrir des programmes et le VPN sur cet ordinateur, chaque action acceptée d’abord sur lui.'
                        : 'Non permis (par défaut) : il discute, cherche sur Internet et vous envoie des fichiers, mais n’agit pas sur cet ordinateur.'}
                    </span>
                  </span>
                  <span className={`switch${a.pc ? ' is-on' : ''}`}>
                    <i />
                  </span>
                </button>
                {confirmerPc === a.id && !a.pc ? (
                  <div className="field-row" style={{ alignItems: 'flex-start' }}>
                    <span className="toggle-text">
                      <span className="caption danger">
                        Depuis « {a.nom} », l’IA pourra lancer n’importe quelle commande sur cet ordinateur et y écrire des fichiers, avec vos
                        droits, y compris depuis Internet si l’accès depuis Internet est activé. Chaque action vous est montrée sur le
                        téléphone et ne part qu’après « Accepter » ; toutes sont notées. Gardez le téléphone verrouillé ; retirez cette
                        permission quand vous voulez (ou révoquez le téléphone s’il est perdu).
                      </span>
                      <span>
                        <Button small variant="danger" onClick={() => void permettrePc(a, true)}>
                          Permettre
                        </Button>{' '}
                        <Button small variant="ghost" onClick={() => setConfirmerPc(null)}>
                          Annuler
                        </Button>
                      </span>
                    </span>
                  </div>
                ) : null}
                {/* Synchroniser les conversations et fichiers avec cet ordinateur (coupé par défaut) */}
                {a.ordinateur ? <SynchroAppareil<Etat> a={a} surEtat={setEtat} /> : null}
              </div>
            ))
          ) : (
            <p className="caption muted">Aucun appareil jumelé.</p>
          )}

          {etat.journal.length ? (
            <details>
              <summary className="caption muted" style={{ cursor: 'pointer' }}>
                Journal des connexions ({etat.journal.length} dernières)
              </summary>
              <div className="caption mono-sm" style={{ maxHeight: 220, overflow: 'auto', marginTop: 6 }}>
                {etat.journal.map((l, i) => (
                  <div key={i} className={l.statut >= 400 && l.statut !== 499 ? 'danger' : 'muted'}>
                    {new Date(l.t).toLocaleString('fr-FR', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit' })} ·{' '}
                    {l.internet ? 'Internet · ' : ''}
                    {l.nom ?? 'inconnu'} ({l.ip}) · {l.methode} {l.route}
                    {l.modele ? ` · ${l.modele.replace(/^lumen\//, '')}` : ''} · {l.statut === 499 ? 'interrompu' : l.statut} · {l.ms} ms
                  </div>
                ))}
              </div>
            </details>
          ) : null}
        </>
      )}
    </section>
  )
}
