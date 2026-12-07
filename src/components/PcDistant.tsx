// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * « PC distant » : se servir du Lumen d'un autre ordinateur (le PC à la carte graphique) comme serveur, à la maison
 * comme dehors (agent/pc-distant.ts).
 *  - Réglages → PcDistantSection : jumelage (lien collé, ou adresse + code + empreinte saisis), adresses pour le
 *    joindre dehors, oubli ;
 *  - Modèles → onglet « PC distant » (PcDistantVue) : état du PC (mémoire, carte graphique, modèles chargés) et ses
 *    modèles, à choisir, charger, décharger, préchauffer ; télécharger et supprimer si le PC le permet à cet ordinateur.
 * Ses modèles sont aussi dans le sélecteur, sous le nom « PC · … ».
 */
import { useCallback, useEffect, useState } from 'react'
import { Cpu, Download, Flame, Link, LoaderCircle, MemoryStick, MessageSquare, Play, RefreshCw, Server, Square, Trash, Unplug, X } from 'lucide-react'
import { toast, useStore } from '../store'
import { isPcModel, ollama, type ModelInfo, type RunningModel } from '../lib/ollama'
import { capabilityTags, modelSubtitle, prettyName, type Tone } from '../lib/models'
import { formatBytes, fr } from '../lib/format'
import { entreeCatalogue, startPull } from '../lib/pull'
import { Button, IconButton, LetterTile, Meter, StatusDot, Tag, useArmed } from './ui'
import { CaseSynchroJumelage, SynchroPcDistant } from './Synchro'
import { reglerSynchro } from '../lib/synchro'

type Adresse = { ip: string; type: string }
type Charge = { name: string; size?: number; size_vram?: number; expires_at?: string; context_length?: number; attente?: number }
type Materiel = {
  plateforme: string
  processeur: string
  coeurs: number
  ram_totale: number
  ram_utilisee: number
  carte: { nom: string; vram_totale: number | null; vram_utilisee: number | null; utilisation: number | null } | null
}
export type VuePc = {
  mac: string
  jumele: boolean
  pc: {
    nom: string
    port: number
    adresses: Adresse[]
    manuelles: string[]
    derniere: string | null
    jumele: string
    appareil: { id: string; nom: string }
    revoque: boolean
    empreinte_courte: string
  } | null
  connexion: { etat: 'inconnu' | 'ok' | 'injoignable' | 'empreinte' | 'revoque'; adresse: string | null; internet: boolean; tor?: boolean; ms: number | null; erreur: string | null; quand: number }
  distant: { charges: Charge[]; materiel: Materiel | null; memoire: string | null; permissions: { gestion: boolean; synchro?: boolean } } | null
}

async function appel<T>(chemin: string, corps?: unknown): Promise<T> {
  const r = await fetch(`/pc-distant${chemin}`, {
    method: corps === undefined ? 'GET' : 'POST',
    headers: { 'x-lumen-distant': '1', ...(corps === undefined ? {} : { 'Content-Type': 'application/json' }) },
    body: corps === undefined ? undefined : JSON.stringify(corps),
  })
  const json = (await r.json().catch(() => ({}))) as T & { error?: string }
  if (!r.ok) throw new Error(json.error ?? `Erreur ${r.status}`)
  return json
}

/** État du PC distant, relu toutes les `intervalle` ms tant que la page est visible. */
function usePcDistant(intervalle: number) {
  const [vue, setVue] = useState<VuePc | null>(null)
  const [indispo, setIndispo] = useState(false)
  const relire = useCallback(async (forcer = false) => {
    try {
      setVue(await appel<VuePc>(`/etat${forcer ? '?forcer=1' : ''}`))
      setIndispo(false)
    } catch {
      setIndispo(true)
    }
  }, [])
  useEffect(() => {
    void relire()
    const t = setInterval(() => !document.hidden && void relire(), intervalle)
    return () => clearInterval(t)
  }, [relire, intervalle])
  return { vue, setVue, indispo, relire }
}

const TYPES: Record<string, string> = { reseau: 'réseau local', prive: 'réseau privé', nom: 'nom', internet: 'Internet', tor: 'Tor', lien: 'lien de jumelage' }

function etatConnexion(v: VuePc): { tone: Tone; texte: string } {
  const c = v.connexion
  if (v.pc?.revoque || c.etat === 'revoque') return { tone: 'danger', texte: 'Le PC a retiré l’accès de cet ordinateur : jumelez-le à nouveau.' }
  if (c.etat === 'ok' && v.distant)
    return { tone: 'success', texte: `En ligne ${c.tor ? 'par Tor' : c.internet ? 'par Internet' : 'à la maison'} · ${c.tor ? 'adresse .onion' : (c.adresse ?? '')}${c.ms != null ? ` · connexion en ${c.ms} ms` : ''}` }
  if (c.etat === 'empreinte' || c.etat === 'injoignable') return { tone: 'danger', texte: c.erreur ?? 'PC injoignable.' }
  return { tone: 'neutral', texte: 'Connexion au PC…' }
}

// ---------- Réglages : jumelage

export function PcDistantSection() {
  const { vue, setVue, indispo, relire } = usePcDistant(6000)
  const [mode, setMode] = useState<'lien' | 'main'>('lien')
  const [lien, setLien] = useState('')
  const [adresse, setAdresse] = useState('')
  const [port, setPort] = useState('5180')
  const [code, setCode] = useState('')
  const [empreinte, setEmpreinte] = useState('')
  const [nouvelle, setNouvelle] = useState('')
  // Synchroniser aussi les conversations et fichiers (demandé au PC au jumelage ; coupé par défaut)
  const [synchro, setSynchro] = useState(false)
  const [occupe, setOccupe] = useState(false)
  const [arme, armer] = useArmed(3000)

  const agir = async (fn: () => Promise<VuePc>, ok?: (v: VuePc) => void) => {
    setOccupe(true)
    try {
      const v = await fn()
      setVue(v)
      ok?.(v)
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }

  const jumeler = () =>
    agir(
      () => appel<VuePc>('/jumeler', { ...(mode === 'lien' ? { lien: lien.trim() } : { adresse: adresse.trim(), port: port.trim(), code: code.trim(), empreinte: empreinte.trim() }), ...(synchro ? { synchro: true } : {}) }),
      (v) => {
        setLien('')
        setCode('')
        toast(`« ${v.pc?.nom ?? 'PC'} » est jumelé : ses modèles sont dans le sélecteur (« PC · … »)`, 'success')
        void useStore.getState().refreshRuntime(true)
        if (synchro) void reglerSynchro({ actif: true }).catch((err: Error) => toast(err.message, 'danger'))
      },
    )

  const pret = mode === 'lien' ? lien.trim().startsWith('lumen://') : !!adresse.trim() && !!code.trim() && empreinte.replace(/[^0-9a-fA-F]/g, '').length >= 24

  return (
    <section className="dialog-section">
      <span className="label">PC distant</span>
      <p className="caption muted">
        Servez-vous des modèles d’un autre ordinateur où tourne Lumen (votre PC à carte graphique) comme s’ils étaient ici : les choisir,
        les charger ou les décharger, discuter avec eux (images comprises), voir la mémoire du PC. À la maison par le Wi-Fi, dehors par
        Internet. Connexion chiffrée au certificat épinglé, jeton propre à cet ordinateur, révocable depuis le PC. Les outils de l’agent
        (commandes, fichiers) restent ceux de cet ordinateur : le PC ne fait que générer le texte.
      </p>
      {indispo || !vue ? (
        <p className="caption muted">{indispo ? 'Réglage indisponible : le serveur de Lumen ne répond pas sur /pc-distant.' : 'Chargement…'}</p>
      ) : vue.pc ? (
        <>
          <div className="field-row">
            <span className="toggle-text">
              <span className="label-sm">
                <Server size={14} style={{ verticalAlign: '-2px' }} /> {vue.pc.nom} <StatusDot tone={etatConnexion(vue).tone} />
              </span>
              <span className={`caption ${etatConnexion(vue).tone === 'danger' ? 'danger' : 'muted'}`}>{etatConnexion(vue).texte}</span>
              <span className="caption muted">
                Jumelé sous le nom « {vue.pc.appareil.nom || vue.mac} » · certificat épinglé {vue.pc.empreinte_courte}
              </span>
            </span>
            <Button small variant="ghost" icon={RefreshCw} disabled={occupe} onClick={() => void relire(true)}>
              Réessayer
            </Button>
          </div>
          <SynchroPcDistant permis={vue.distant?.permissions.synchro} />
          <div className="field-row" style={{ alignItems: 'flex-start' }}>
            <span className="toggle-text">
              <span className="label-sm">Adresses du PC</span>
              <span className="caption muted mono-sm">
                {vue.pc.adresses.map((a) => `${a.ip} (${TYPES[a.type] ?? a.type})`).join(' · ') || 'aucune'} — port {vue.pc.port}
              </span>
              {vue.pc.manuelles.map((m) => (
                <span key={m} className="caption mono-sm">
                  {m} (ajoutée ici){' '}
                  <IconButton icon={X} size={12} label={`Retirer ${m}`} disabled={occupe} onClick={() => void agir(() => appel<VuePc>('/adresse', { adresse: m, retirer: true }))} />
                </span>
              ))}
              <span className="caption muted">
                Dehors : activez « Accès depuis Internet » sur le PC, ou « Accès par Tor » si vous ne pouvez rien régler dans sa box ; ses adresses
                arrivent ici d’elles-mêmes à la prochaine connexion à la maison. Sinon, ajoutez son adresse publique ou son nom de domaine (suivi de
                « :port » si la box redirige un autre port).
              </span>
            </span>
          </div>
          <div className="field-row">
            <input className="input mono" value={nouvelle} onChange={(e) => setNouvelle(e.target.value)} placeholder="mon-pc.exemple.fr ou 203.0.113.7:5180" spellCheck={false} />
            <Button
              small
              disabled={occupe || !nouvelle.trim()}
              onClick={() => void agir(() => appel<VuePc>('/adresse', { adresse: nouvelle.trim() }), () => setNouvelle(''))}
            >
              Ajouter
            </Button>
          </div>
          <div className="field-row">
            <span className="caption muted">Modèles, mémoire et carte graphique du PC : page Modèles, onglet « PC distant ».</span>
            <Button
              small
              variant="danger"
              icon={Unplug}
              disabled={occupe}
              onClick={() => {
                if (!armer()) return
                void agir(() => appel<VuePc>('/oublier', {}), () => {
                  toast('PC oublié : cet ordinateur n’y a plus accès', 'success')
                  void useStore.getState().refreshRuntime(true)
                })
              }}
            >
              {arme ? 'Confirmer' : 'Oublier ce PC'}
            </Button>
          </div>
        </>
      ) : (
        <>
          <p className="caption muted">
            Sur le PC : Réglages → « Accès depuis le téléphone » → activez-le, puis « Jumeler un ordinateur ». Ici, collez le lien qu’il affiche (à la maison, ou de
            partout si l’accès par Tor du PC est actif), ou recopiez son adresse, le code et l’empreinte.
          </p>
          <div className="segmented seg-text" role="radiogroup" aria-label="Façon de jumeler">
            <button type="button" role="radio" aria-checked={mode === 'lien'} className={mode === 'lien' ? 'is-on' : ''} onClick={() => setMode('lien')}>
              Coller le lien
            </button>
            <button type="button" role="radio" aria-checked={mode === 'main'} className={mode === 'main' ? 'is-on' : ''} onClick={() => setMode('main')}>
              Saisir à la main
            </button>
          </div>
          {mode === 'lien' ? (
            <textarea className="textarea mono" rows={3} value={lien} onChange={(e) => setLien(e.target.value)} placeholder="lumen://jumeler?v=1&n=…" spellCheck={false} />
          ) : (
            <>
              <div className="field-row">
                <input className="input mono" value={adresse} onChange={(e) => setAdresse(e.target.value)} placeholder="Adresse du PC : 192.168.1.20" spellCheck={false} />
                <input className="input mono" style={{ maxWidth: 96 }} value={port} onChange={(e) => setPort(e.target.value)} placeholder="5180" inputMode="numeric" aria-label="Port" />
              </div>
              <div className="field-row">
                <input className="input mono" value={code} onChange={(e) => setCode(e.target.value)} placeholder="Code : ABCD-EFGH-JKLM" spellCheck={false} autoCapitalize="characters" />
              </div>
              <div className="field-row">
                <input className="input mono" value={empreinte} onChange={(e) => setEmpreinte(e.target.value)} placeholder="Empreinte : 9F3A 12BC 77D0 4E21 A0C5 33E1" spellCheck={false} />
              </div>
              <p className="caption muted">L’empreinte prouve que c’est bien votre PC : recopiez ses 24 chiffres (les 6 groupes affichés).</p>
            </>
          )}
          <CaseSynchroJumelage coche={synchro} surChange={setSynchro} />
          <div className="field-row">
            <Button variant="primary" icon={occupe ? LoaderCircle : Link} disabled={occupe || !pret} onClick={() => void jumeler()}>
              {occupe ? 'Jumelage…' : 'Jumeler'}
            </Button>
          </div>
        </>
      )}
    </section>
  )
}

// ---------- page Modèles : le PC et ses modèles

const pct = (a?: number | null, b?: number | null) => (a != null && b ? a / b : 0)
const go = (o?: number | null) => (o == null ? '—' : fr(o / 2 ** 30, 1))

export function PcDistantVue() {
  const { vue, relire } = usePcDistant(5000)
  const models = useStore((s) => s.runtime.models)
  const running = useStore((s) => s.runtime.running)
  const selected = useStore((s) => s.selectedModel)
  const [source, setSource] = useState('')

  if (!vue) return <div className="empty">Chargement…</div>
  if (!vue.pc)
    return (
      <div className="empty">
        Aucun PC jumelé. Jumelez le PC où tourne Lumen dans Réglages → « PC distant » : ses modèles apparaîtront ici et dans le sélecteur.{' '}
        <Button small variant="secondary" icon={Link} onClick={() => useStore.getState().setSettingsOpen(true)}>
          Ouvrir les réglages
        </Button>
      </div>
    )

  const surPc = models.filter((m) => isPcModel(m.name))
  const charges = new Map(running.filter((r) => isPcModel(r.name)).map((r) => [r.name, r]))
  const mat = vue.distant?.materiel ?? null
  const carte = mat?.carte ?? null
  const gestion = vue.distant?.permissions.gestion === true
  const e = etatConnexion(vue)

  const telecharger = () => {
    const brut = source.trim()
    if (!brut) return
    // Une entrée du catalogue (titre, dépôt) : sa source figée et ses empreintes ; sinon hf.co/… tel quel
    const nom = entreeCatalogue(brut)?.name ?? (brut.startsWith('lumen/') ? brut : `lumen/${brut}`)
    void startPull(`pc/${nom}`)
    setSource('')
  }

  return (
    <>
      <div className="machine">
        <span className="machine-icon">
          <Server size={18} strokeWidth={1.6} />
        </span>
        <div className="tcell-name">
          <span className="label">
            {vue.pc.nom} <StatusDot tone={e.tone} />
          </span>
          <span className={`caption ${e.tone === 'danger' ? 'danger' : 'muted'}`}>{e.texte}</span>
        </div>
        <span className="spacer" />
        <Button small variant="ghost" icon={RefreshCw} onClick={() => void Promise.all([relire(true), useStore.getState().refreshRuntime(true)])}>
          Actualiser
        </Button>
      </div>

      {mat && (
        <div className="stats">
          <div className="stat">
            <div className="stat-label">
              <MemoryStick size={14} />
              <span className="overline">Mémoire du PC</span>
            </div>
            <div className="stat-value">
              <b>{go(mat.ram_utilisee)}</b>
              <span className="caption muted">/ {go(mat.ram_totale)} Go</span>
            </div>
            <Meter value={pct(mat.ram_utilisee, mat.ram_totale)} tone={pct(mat.ram_utilisee, mat.ram_totale) > 0.9 ? 'danger' : 'info'} />
            <span className="caption muted ellipsis" title={mat.processeur}>
              {mat.processeur} · {mat.coeurs} cœurs
            </span>
          </div>
          <div className="stat">
            <div className="stat-label">
              <Cpu size={14} />
              <span className="overline">Carte graphique</span>
            </div>
            {carte && carte.vram_totale ? (
              <>
                <div className="stat-value">
                  <b>{go(carte.vram_utilisee)}</b>
                  <span className="caption muted">/ {go(carte.vram_totale)} Go de VRAM</span>
                </div>
                <Meter value={pct(carte.vram_utilisee, carte.vram_totale)} tone={pct(carte.vram_utilisee, carte.vram_totale) > 0.92 ? 'danger' : 'accent'} />
                <span className="caption muted ellipsis" title={carte.nom}>
                  {carte.nom}
                  {carte.utilisation != null ? ` · ${carte.utilisation} % d’activité` : ''}
                </span>
              </>
            ) : (
              <span className="caption muted">{carte?.nom ?? 'Aucune carte graphique détectée'}</span>
            )}
          </div>
          <div className="stat">
            <div className="stat-label">
              <Server size={14} />
              <span className="overline">Moteur du PC</span>
            </div>
            <div className="stat-value">
              <b>{charges.size}</b>
              <span className="caption muted">modèle{charges.size > 1 ? 's' : ''} chargé{charges.size > 1 ? 's' : ''}</span>
            </div>
            <span className="caption muted">
              {surPc.length} modèle{surPc.length > 1 ? 's' : ''} sur le PC{vue.distant?.memoire ? ` · mode mémoire « ${vue.distant.memoire} »` : ''}
            </span>
          </div>
        </div>
      )}

      <div className="table">
        <div className="thead overline">
          <span>Modèle du PC</span>
          <span>Taille</span>
          <span className="col-caps">Capacités</span>
          <span>Statut</span>
        </div>
        {surPc.map((m) => (
          <RangeePc key={m.name} m={m} run={charges.get(m.name)} selected={m.name === selected} gestion={gestion} />
        ))}
        {!surPc.length && <div className="empty">{vue.connexion.etat === 'ok' ? 'Aucun modèle sur le PC.' : 'Liste des modèles indisponible : le PC ne répond pas.'}</div>}
      </div>

      {gestion ? (
        <form
          className="pull-form"
          onSubmit={(ev) => {
            ev.preventDefault()
            telecharger()
          }}
        >
          <div className="input-icon">
            <Download size={14} className="muted" />
            <input value={source} onChange={(ev) => setSource(ev.target.value)} placeholder="Sur le PC : Qwen3.5 9B, hf.co/auteur/dépôt:Q4_K_M…" aria-label="Modèle à télécharger sur le PC" />
          </div>
          <Button variant="secondary" icon={Download} type="submit" disabled={!source.trim()}>
            Télécharger sur le PC
          </Button>
        </form>
      ) : (
        <p className="caption muted">
          Télécharger ou supprimer des modèles sur le PC depuis cet ordinateur : permission coupée par défaut, à donner sur le PC (Réglages →
          Accès depuis le téléphone, sous « {vue.pc.appareil.nom || vue.mac} »).
        </p>
      )}
    </>
  )
}

function RangeePc({ m, run, selected, gestion }: { m: ModelInfo; run?: RunningModel; selected: boolean; gestion: boolean }) {
  const [busy, setBusy] = useState<'load' | 'unload' | 'warm' | 'delete' | null>(null)
  const [arme, armer] = useArmed()
  const act = async (kind: NonNullable<typeof busy>, fn: () => Promise<unknown>, ok?: string) => {
    setBusy(kind)
    try {
      await fn()
      if (ok) toast(ok, 'success')
      await useStore.getState().refreshRuntime(kind === 'delete')
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setBusy(null)
    }
  }
  const gpu = run && run.size ? Math.round((run.size_vram / run.size) * 100) : 0
  const discuter = () => {
    const s = useStore.getState()
    s.setModel(m.name)
    s.setView('chat')
  }
  return (
    <div className={`trow${selected ? ' is-selected' : ''}`}>
      <div className="tcell-model">
        <LetterTile name={m.name} size={34} />
        <div className="tcell-name">
          <span className="row">
            <span className="label ellipsis" title={m.name}>
              {prettyName(m.name)}
            </span>
            {m.details?.quantization_level && <span className="qbadge">{m.details.quantization_level}</span>}
          </span>
          <span className="caption muted ellipsis">{modelSubtitle(m)}</span>
        </div>
      </div>
      <span className="fit-size">
        <span className="mono-sm secondary">{formatBytes(m.size)}</span>
      </span>
      <div className="tcell-tags col-caps">
        {capabilityTags(m)
          .slice(0, 3)
          .map((t) => (
            <Tag key={t.label} tone={t.tone}>
              {t.label}
            </Tag>
          ))}
      </div>
      <div className="tcell-status">
        {run ? (
          <>
            <StatusDot tone="success" />
            <span className="label-sm success" title={run.expires_at ? `Gardé jusqu’à ${new Date(run.expires_at).toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })}` : undefined}>
              Chargé · {gpu} % VRAM
            </span>
            <span className="spacer" />
            <IconButton icon={busy === 'unload' ? LoaderCircle : Square} label="Décharger de la mémoire du PC" disabled={!!busy} onClick={() => void act('unload', () => ollama.unload(m.name))} />
          </>
        ) : (
          <>
            <span className="label-sm muted">Inactif</span>
            <span className="spacer" />
            <IconButton
              icon={busy === 'warm' ? LoaderCircle : Flame}
              label="Préchauffer (charger et faire le premier passage, en arrière-plan)"
              disabled={!!busy}
              onClick={() => void act('warm', () => appel('/prechauffer', { model: m.name }), `${prettyName(m.name)} se prépare sur le PC`)}
            />
            <Button small variant="secondary" icon={busy === 'load' ? LoaderCircle : Play} disabled={!!busy} onClick={() => void act('load', () => ollama.load(m.name))}>
              {busy === 'load' ? 'Chargement' : 'Charger'}
            </Button>
          </>
        )}
        <IconButton icon={MessageSquare} label="Discuter avec ce modèle" onClick={discuter} />
        {gestion && (
          <IconButton
            icon={Trash}
            label={arme ? 'Cliquer à nouveau pour supprimer du disque du PC' : 'Supprimer du PC'}
            className={arme ? 'is-danger' : ''}
            disabled={!!busy}
            onClick={() => {
              if (!armer()) return
              void act('delete', () => ollama.remove(m.name), `${prettyName(m.name)} supprimé du PC`)
            }}
          />
        )}
      </div>
    </div>
  )
}
