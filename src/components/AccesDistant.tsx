// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Réglages → « Accès depuis le téléphone » : active le serveur de agent/distant.ts (arrêté par défaut), affiche le QR
 * code de jumelage, liste les appareils (révocables) et le journal des connexions.
 * L'appli du téléphone est dans mobile/.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Ban, Copy, QrCode, Smartphone } from 'lucide-react'
import { toast } from '../store'
import { Button, StatusDot, Tag, useCopy } from './ui'

type Adresse = { ip: string; type: 'reseau' | 'prive' | 'nom' | 'internet' }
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
type Appareil = { id: string; nom: string; plateforme: string; cree: string; vu: string | null; ip: string | null; enLigne: boolean }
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
  web: boolean
  journal: Ligne[]
}
type Jumelage = { lien: string; svg: string; expire: string }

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

const TYPES: Record<Adresse['type'], string> = { reseau: 'Wi-Fi / réseau local', prive: 'réseau privé', nom: 'nom Bonjour', internet: 'Internet' }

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
            Le jumelage se fait toujours à la maison (QR code sur le même réseau) ; depuis Internet, seuls les téléphones déjà jumelés
            passent. L’ordinateur doit rester allumé, sans veille. Après un changement d’adresse, ouvrez l’appli une fois à la maison.
          </p>
        </>
      ) : null}
    </>
  )
}

export function AccesDistantSection() {
  const [etat, setEtat] = useState<Etat | null>(null)
  const [indispo, setIndispo] = useState(false)
  const [occupe, setOccupe] = useState(false)
  const [qr, setQr] = useState<Jumelage | null>(null)
  const [copie, copier] = useCopy()
  const nbAppareils = useRef(-1)

  const relire = useCallback(async () => {
    try {
      const e = await appel<Etat>('/etat')
      setIndispo(false)
      setEtat(e)
      // Un nouvel appareil vient de se jumeler : le QR code (à usage unique) disparaît
      if (nbAppareils.current >= 0 && e.appareils.length > nbAppareils.current) {
        setQr(null)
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

  // Le code expire au bout de 5 min
  useEffect(() => {
    if (!qr) return
    const t = setTimeout(() => setQr(null), Math.max(0, Date.parse(qr.expire) - Date.now()))
    return () => clearTimeout(t)
  }, [qr])

  const basculer = async () => {
    if (!etat) return
    setOccupe(true)
    try {
      const e = await appel<Etat>('/activer', { actif: !etat.demande })
      setEtat(e)
      if (!e.demande) setQr(null)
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

  const jumeler = async () => {
    try {
      setQr(await appel<Jumelage>('/jumelage', {}))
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
        seulement) et, si vous le permettez, à la recherche sur Internet : jamais aux commandes, à vos fichiers ni au VPN.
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
              <div className="field-row">
                <Button icon={QrCode} onClick={() => void jumeler()}>
                  {qr ? 'Nouveau QR code' : 'Jumeler un téléphone'}
                </Button>
              </div>
              {qr ? (
                <div className="field-row" style={{ alignItems: 'flex-start', gap: 16 }}>
                  <img
                    src={`data:image/svg+xml;utf8,${encodeURIComponent(qr.svg)}`}
                    alt="QR code de jumelage"
                    width={208}
                    height={208}
                    style={{ borderRadius: 10, background: '#fff', flex: 'none' }}
                  />
                  <span className="toggle-text">
                    <span className="label-sm">Scannez-le avec l’appareil photo du téléphone</span>
                    <span className="caption muted">
                      Il ouvre l’appli Lumen, qui se jumelle toute seule. Code à usage unique, valable 5 minutes. Gardez-le pour vous :
                      il donne accès à vos modèles.
                    </span>
                    <span className="caption muted">Sans appareil photo : copiez le lien et collez-le dans l’appli.</span>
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
              <div className="field-row" key={a.id}>
                <span className="toggle-text">
                  <span className="label-sm">
                    <Smartphone size={14} style={{ verticalAlign: '-2px' }} /> {a.nom}{' '}
                    {a.enLigne ? <Tag tone="success">en ligne</Tag> : null}
                  </span>
                  <span className="caption muted">
                    {a.plateforme === 'ios' ? 'iPhone' : a.plateforme === 'android' ? 'Android' : 'Appareil'} · jumelé{' '}
                    {quand(a.cree)} · vu {quand(a.vu)}
                    {a.ip ? ` · ${a.ip}` : ''}
                  </span>
                </span>
                <Button small variant="danger" icon={Ban} onClick={() => void revoquer(a)}>
                  Révoquer
                </Button>
              </div>
            ))
          ) : (
            <p className="caption muted">Aucun téléphone jumelé.</p>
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
