// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useEffect, useMemo, useState, type CSSProperties } from 'react'
import {
  Activity, Brain, Check, Clock, Cpu, Download, HardDrive, Layers, Lightbulb, LoaderCircle, MemoryStick, MessageSquare, PanelLeft, Play, RefreshCw, Scale,
  Search, Sparkles, Square, Target, Trash, X, Zap, type LucideIcon,
} from 'lucide-react'
import { thinkModeOf, toast, useStore, type ThinkMode } from '../store'
import { isPcModel, isRemoteModel, isStrataModel, ollama, type ModelInfo, type RunningModel } from '../lib/ollama'
import { PcDistantVue } from '../components/PcDistant'
import { useMemoireMoteur } from '../lib/moteurMemoire'
import { MemoireBadge, MemoireBascule } from '../components/MemoireMoteur'
import { OccupationMemoire } from '../components/OccupationMemoire'
import { capabilityTags, formatCtx, isGiantModel, modelSubtitle, prettyName, supportsThinking } from '../lib/models'
import {
  BIENTOT_MOTEUR, CATALOG, CATALOGUE_MOTEUR, catalogueInstalle, CATEGORY_HINT, CATEGORY_LABEL, describeMachine, FIT_INFO, fitHint, fitMoteur, fitMoteurHint, fitOf, fluidLimit, GiB, memoryGB,
  recommend, tailleMoteurGB, useHardware, useLiveUsage, VARIANT_LABEL, variantOf,
  type Category, type ModeleMoteurHF, type SystemInfo, type Variant,
} from '../lib/hardware'
import { formatBytes, fr } from '../lib/format'
import { STRENGTHS as STRENGTH_LIST, strengthsOf } from '../lib/strengths'
import { Button, IconButton, LetterTile, Meter, StackMeter, StatusDot, Tag, useArmed } from '../components/ui'
import { cancelPull, entreeCatalogue, pullTitle, startPull } from '../lib/pull'
import type { PullState } from '../store'

export function ModelsView() {
  const runtime = useStore((s) => s.runtime)
  const tpsHistory = useStore((s) => s.tpsHistory)
  const selectedModel = useStore((s) => s.selectedModel)
  const pulls = useStore((s) => s.pulls)
  const sidebarOpen = useStore((s) => s.sidebarOpen)
  const [tab, setTab] = useState<'installed' | 'discover' | 'moteur' | 'pc'>('installed')
  const [filter, setFilter] = useState('')
  const [pullName, setPullName] = useState('')
  const [focus, setFocus] = useState('')
  const [cat, setCat] = useState<Category | 'all'>('all')
  const variant = useStore((s) => s.modelVariant)
  const current = focus || selectedModel

  const running = useMemo(() => new Map(runtime.running.map((r) => [r.name, r])), [runtime.running])
  const q = filter.trim().toLowerCase()
  // Les modèles du PC distant (« pc/… ») ont leur onglet, ceux en ligne (« api/… ») leurs Réglages : ni dans la liste,
  // ni dans le disque, ni dans la mémoire d'ici
  const locaux = runtime.models.filter((m) => !isRemoteModel(m.name))
  const chargesIci = runtime.running.filter((r) => !isPcModel(r.name))
  const models = locaux.filter((m) => !q || m.name.toLowerCase().includes(q) || prettyName(m.name).toLowerCase().includes(q))
  // Espace occupé par les modèles du moteur : une fois chaque fichier (un alias, comme « mon-ia », ne prend rien en plus ;
  // Strata lit ses propres fichiers, souvent les mêmes que ceux du moteur)
  const fichiers = locaux.filter((m) => !isStrataModel(m.name) && !m.alias_de)
  const disk = [...new Map(fichiers.map((m) => [m.digest || m.name, m.size])).values()].reduce((n, x) => n + x, 0)
  const moteur = runtime.moteur
  const vram = chargesIci.reduce((n, r) => n + r.size_vram, 0)
  const loadedSize = chargesIci.reduce((n, r) => n + r.size, 0)
  const recent = tpsHistory.slice(-20)
  const avgTps = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : 0
  const spark = tpsHistory.slice(-18)
  const maxSpark = Math.max(1, ...spark)
  const hw = useHardware()
  const limit = hw ? fluidLimit(hw) : null
  const heavy = hw ? locaux.filter((m) => fitOf(memoryGB(m), hw) === 'lourd').length : 0
  const surPc = runtime.models.length - locaux.length

  return (
    <div className="page">
      <div className="page-main">
        <div className="page-head">
          {!sidebarOpen && <IconButton icon={PanelLeft} label="Afficher la barre latérale" onClick={() => useStore.getState().toggleSidebar()} />}
          <div className="page-head-text">
            <h1 className="h1">Modèles locaux</h1>
            <span className="secondary">
              {fichiers.length} modèles · {formatBytes(disk)} sur disque{runtime.version ? ` · moteur de Lumen ${runtime.version}` : ''}
            </span>
          </div>
          <form
            className="pull-form"
            onSubmit={(e) => {
              e.preventDefault()
              // Un titre du catalogue (« Qwen3.5 4B ») ou son dépôt : l'entrée du catalogue ; sinon le nom tel quel (hf.co/…)
              void startPull(entreeCatalogue(pullName)?.name ?? pullName.trim())
              setPullName('')
            }}
          >
            <div className="input-icon">
              <Download size={14} className="muted" />
              <input value={pullName} onChange={(e) => setPullName(e.target.value)} placeholder="Qwen3.5 4B, hf.co/auteur/dépôt:Q4_K_M…" aria-label="Modèle à télécharger depuis Hugging Face" />
            </div>
            <Button variant="primary" icon={Download} type="submit" disabled={!pullName.trim()}>
              Télécharger
            </Button>
          </form>
        </div>

        {hw && limit && (
          <div className="machine">
            <span className="machine-icon">
              <Cpu size={18} strokeWidth={1.6} />
            </span>
            <div className="tcell-name">
              <span className="label">Votre machine : {describeMachine(hw)}</span>
              <span className="caption muted">
                Modèles fluides jusqu'à ≈ {fr(limit.sizeGB, 0)} Go (environ {Math.round(limit.paramsB)} milliards de paramètres en Q4)
                {hw.diskFreeGB != null ? ` · ${fr(hw.diskFreeGB, 0)} Go libres sur le disque` : ''}
              </span>
            </div>
            <span className="spacer" />
            {heavy > 0 && <Tag tone="danger">{heavy} modèle{heavy > 1 ? 's' : ''} trop lourd{heavy > 1 ? 's' : ''}</Tag>}
            <Button small variant="ghost" icon={Download} onClick={() => useStore.getState().setOnboarding(true)}>
              Assistant
            </Button>
            <Button small variant="secondary" icon={Sparkles} onClick={() => setTab('discover')}>
              Modèles conseillés
            </Button>
          </div>
        )}

        <div className="stats">
          <LiveUsageCard modelsBytes={loadedSize} vramBytes={vram} loadedCount={chargesIci.length} />
          <div className="stat">
            <div className="stat-label"><HardDrive size={14} /><span className="overline">Espace disque</span></div>
            <div className="stat-value"><b>{formatBytes(disk)}</b><span className="caption muted">{fichiers.length} modèles</span></div>
            <Meter value={hw?.diskFreeGB != null && disk ? disk / (disk + hw.diskFreeGB * 2 ** 30) : locaux.length ? 1 : 0} tone="info" />
            <span className="caption muted">
              ~/.lumen/modeles et dossiers du moteur{hw?.diskFreeGB != null ? ` · ${fr(hw.diskFreeGB, 0)} Go libres` : ''}
            </span>
          </div>
          <div className="stat">
            <div className="stat-label"><Activity size={14} /><span className="overline">Débit moyen</span></div>
            <div className="stat-value"><b>{avgTps ? fr(avgTps, 0) : '—'}</b><span className="caption muted">tok/s</span></div>
            <div className="spark" aria-hidden>
              {spark.length ? spark.map((v, i) => <i key={i} style={{ height: `${Math.max(12, (v / maxSpark) * 100)}%`, opacity: 0.45 + 0.55 * (i / Math.max(1, spark.length - 1)) }} />) : <span className="caption muted">Pas encore de mesures</span>}
            </div>
          </div>
          <div className="stat">
            <div className="stat-label"><StatusDot tone={runtime.connected ? 'success' : 'danger'} /><span className="overline">Runtime</span></div>
            <div className="stat-value"><b>{runtime.connected ? 'En ligne' : 'Hors ligne'}</b><span className="caption muted">{runtime.version ? `v${runtime.version}` : ''}</span></div>
            <span className="caption muted ellipsis" title={moteur?.python ? `Python ${moteur.python}` : undefined}>
              Moteur de Lumen{moteur?.calcul ? ` · ${moteur.calcul}` : ''}
            </span>
            <Button small variant="ghost" icon={RefreshCw} onClick={() => void useStore.getState().refreshRuntime(true)}>
              Actualiser
            </Button>
          </div>
        </div>

        {/* Pression mémoire, swap, gros programmes et conteneurs ; risque pour Flash-Next (lecture seule) */}
        <OccupationMemoire />

        <div className="tabs">
          <button type="button" className={`tab${tab === 'installed' ? ' is-on' : ''}`} onClick={() => setTab('installed')}>
            Installés <Tag tone={tab === 'installed' ? 'accent' : 'neutral'}>{locaux.length}</Tag>
          </button>
          <button type="button" className={`tab${tab === 'discover' ? ' is-on' : ''}`} onClick={() => setTab('discover')}>
            Découvrir
          </button>
          <button type="button" className={`tab${tab === 'moteur' ? ' is-on' : ''}`} onClick={() => setTab('moteur')}>
            Ton moteur
          </button>
          <button type="button" className={`tab${tab === 'pc' ? ' is-on' : ''}`} onClick={() => setTab('pc')}>
            PC distant {surPc > 0 && <Tag tone={tab === 'pc' ? 'accent' : 'neutral'}>{surPc}</Tag>}
          </button>
          <span className="spacer" />
          {tab === 'discover' && (
            <div className="segmented seg-text" role="radiogroup" aria-label="Version des modèles">
              {(['standard', 'uncensored'] as Variant[]).map((v) => (
                <button type="button" key={v} role="radio" aria-checked={variant === v} className={variant === v ? 'is-on' : ''} onClick={() => useStore.getState().setModelVariant(v)}>
                  {VARIANT_LABEL[v]}
                </button>
              ))}
            </div>
          )}
          {tab === 'installed' && (
            <div className="input-icon tabs-filter">
              <Search size={14} className="muted" />
              <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filtrer les modèles…" />
            </div>
          )}
        </div>

        {Object.entries(pulls).length > 0 && (
          <div className="table">
            {Object.entries(pulls).map(([name, p]) => (
              <div key={name} className="trow pull-row">
                <div className="tcell-model">
                  <LetterTile name={pullTitle(name)} size={34} />
                  <div className="tcell-name">
                    <span className="label ellipsis" title={name}>{pullTitle(name)}</span>
                    <span className={`caption ${p.error ? 'danger' : 'muted'} ellipsis`}>{p.error ?? p.status}</span>
                  </div>
                </div>
                <div className="progress-cell">
                  <div className="row">
                    <span className="mono-sm secondary">{p.total ? `${formatBytes(p.completed ?? 0)} / ${formatBytes(p.total)}` : '…'}</span>
                    <span className="spacer" />
                    {p.total ? <span className="mono-sm accent">{Math.floor(((p.completed ?? 0) / p.total) * 100)} %</span> : null}
                  </div>
                  <Meter value={p.total ? (p.completed ?? 0) / p.total : 0} />
                </div>
                <IconButton
                  icon={X}
                  label={p.error ? 'Fermer' : 'Annuler le téléchargement'}
                  onClick={() => (p.error ? useStore.getState().setPull(name, null) : cancelPull(name))}
                />
              </div>
            ))}
          </div>
        )}

        {tab === 'installed' && locaux.some(isGiantModel) && <MoteurMemoireBand />}

        {tab === 'pc' ? (
          <PcDistantVue />
        ) : tab === 'moteur' ? (
          <TonMoteur hw={hw} />
        ) : tab === 'installed' ? (
          <div className="table">
            <div className="thead overline">
              <span>Modèle</span>
              <span>Taille</span>
              <span className="col-caps">Capacités</span>
              <span>Statut</span>
            </div>
            {models.map((m) => (
              <ModelRow key={m.name} m={m} run={running.get(m.name)} selected={m.name === current} onSelect={() => setFocus(m.name)} hw={hw} />
            ))}
            {!models.length && (
              <div className="empty">
                {runtime.connected === false
                  ? 'Le moteur de Lumen ne répond pas — relancez Lumen (« lumen » ou « npm run dev »).'
                  : q
                    ? 'Aucun modèle ne correspond.'
                    : 'Aucun modèle installé. Téléchargez-en un depuis « Découvrir ».'}
              </div>
            )}
          </div>
        ) : (
          <>
            {hw && (
              <section className="reco">
                <div className="row">
                  <Sparkles size={15} className="accent" />
                  <span className="label">Conseillés pour votre PC</span>
                  <span className="caption muted">
                    — pour chaque usage, le plus capable qui reste fluide sur cette machine{variant === 'uncensored' ? ' (version non censurée quand elle tient)' : ''}
                  </span>
                </div>
                {variant === 'uncensored' && (
                  <span className="caption muted">
                    Versions modifiées (« abliterated », Dolphin) qui refusent beaucoup moins de demandes. Vous restez responsable de leur usage.
                  </span>
                )}
                <div className="reco-grid">
                  {recommend(hw, variant).map(({ category, model, primary }) => (
                    <MoteurCard
                      key={category}
                      m={model}
                      hw={hw}
                      kicker={CATEGORY_LABEL[category]}
                      note={primary ? undefined : CATEGORY_HINT[category]}
                      installe={catalogueInstalle(model, locaux)}
                      pull={pulls[model.name]}
                    />
                  ))}
                </div>
              </section>
            )}
            <div className="row discover-filters">
              <span className="overline">Toute la sélection</span>
              <span className="spacer" />
              {(['all', ...Object.keys(CATEGORY_LABEL)] as (Category | 'all')[]).map((c) => (
                <button type="button" key={c} className={`chip${cat === c ? ' is-on' : ''}`} onClick={() => setCat(c)}>
                  {c === 'all' ? 'Tous les usages' : CATEGORY_LABEL[c]}
                </button>
              ))}
            </div>
            {cat !== 'all' && <span className="caption muted">{CATEGORY_HINT[cat]}{cat === 'image' ? '. ' + IMAGE_NOTE : ''}</span>}
            <div className="discover-grid">
              {CATALOG.filter((d) => variantOf(d) === variant && (cat === 'all' || d.category === cat || d.alsoFor?.includes(cat))).map((d) => (
                <MoteurCard key={d.name} m={d} hw={hw} kicker={CATEGORY_LABEL[d.category]} installe={catalogueInstalle(d, locaux)} pull={pulls[d.name]} />
              ))}
            </div>
          </>
        )}
      </div>

      {current && runtime.models.some((m) => m.name === current) && <SettingsPanel name={current} />}
    </div>
  )
}

/**
 * Bandeau du moteur de Lumen : son mode mémoire, commun à ses modèles géants (Flash-Next, CYBER-FROST), à changer ici.
 * Moteur en marche : changé à chaud (à défaut, le moteur redémarre) ; arrêté : servira au prochain démarrage.
 */
function MoteurMemoireBand() {
  const { etat } = useMemoireMoteur()
  const tourne = useStore((s) => s.runtime.running.some((r) => !isPcModel(r.name) && isGiantModel(s.runtime.models.find((m) => m.name === r.name))))
  const texte =
    etat === 'indisponible'
      ? 'Réglage indisponible : le serveur de Lumen ne répond pas sur /lumen.'
      : etat === 'changement'
        ? 'Changement du mode…'
        : tourne
          ? 'Un modèle géant tourne : le changement s’applique tout de suite.'
          : 'Aucun modèle géant chargé : le mode choisi servira à son prochain démarrage.'
  return (
    <div className="engine-mem">
      <span className="machine-icon">
        <MemoryStick size={18} strokeWidth={1.6} />
      </span>
      <div className="tcell-name">
        <span className="label">Mémoire du moteur de Lumen</span>
        <span className="caption muted" aria-live="polite">
          Pour les modèles géants (Flash-Next, CYBER-FROST) · {texte}
        </span>
      </div>
      {etat !== 'indisponible' && <MemoireBascule />}
    </div>
  )
}

/** Mémoire, GPU et processeur mesurés en direct (toutes les 2 s) : la part des modèles et celle du reste du système. */
function LiveUsageCard({ modelsBytes, vramBytes, loadedCount }: { modelsBytes: number; vramBytes: number; loadedCount: number }) {
  const u = useLiveUsage(2000)
  const models = GiB(modelsBytes)
  const onGpu = modelsBytes ? vramBytes / modelsBytes : 1
  if (!u)
    return (
      <div className="stat">
        <div className="stat-label"><Layers size={14} /><span className="overline">Mémoire · en direct</span></div>
        <div className="stat-value"><b>{formatBytes(modelsBytes)}</b><span className="caption muted">{loadedCount} modèle{loadedCount > 1 ? 's' : ''} en mémoire</span></div>
        <span className="caption muted">Mesure en direct indisponible (pont local arrêté).</span>
      </div>
    )
  const total = u.ramTotalGB
  const other = Math.max(0, u.ramUsedGB - models)
  const free = Math.max(0, total - u.ramUsedGB)
  return (
    <div className="stat">
      <div className="stat-label">
        <Layers size={14} />
        <span className="overline">Mémoire · en direct</span>
        <span className="spacer" />
        <StatusDot tone="success" pulse />
      </div>
      <div className="stat-value">
        <b>{fr(u.ramUsedGB, 1)} Go</b>
        <span className="caption muted">sur {fr(total, 0)} Go</span>
      </div>
      <StackMeter
        label={`Mémoire : ${fr(models, 1)} Go pour les modèles, ${fr(other, 1)} Go pour le reste, ${fr(free, 1)} Go libres`}
        parts={[
          { value: models / total, className: 'seg-models', title: `Modèles : ${fr(models, 1)} Go` },
          { value: other / total, className: 'seg-other', title: `Système et applications : ${fr(other, 1)} Go` },
        ]}
      />
      <span className="caption muted usage-legend">
        <span><i className="seg-models" />Modèles {fr(models, 1)} Go</span>
        <span><i className="seg-other" />Reste {fr(other, 1)} Go</span>
        <span>Libre {fr(free, 1)} Go</span>
      </span>
      <div className="usage-mini caption">
        {u.gpuPct != null && (
          <>
            <span className="muted">GPU</span>
            <Meter value={u.gpuPct / 100} tone="info" />
            <span className="mono-sm">{u.gpuPct} %</span>
          </>
        )}
        {u.gpuMemTotalGB != null && u.gpuMemUsedGB != null && (
          <>
            <span className="muted">VRAM</span>
            <Meter value={u.gpuMemUsedGB / u.gpuMemTotalGB} tone="violet" />
            <span className="mono-sm">{fr(u.gpuMemUsedGB, 1)}/{fr(u.gpuMemTotalGB, 0)}</span>
          </>
        )}
        <span className="muted">Processeur</span>
        <Meter value={u.cpuPct / 100} tone="success" />
        <span className="mono-sm">{u.cpuPct} %</span>
      </div>
      {modelsBytes > 0 && onGpu < 0.99 && (
        <span className="caption danger">{Math.round(onGpu * 100)} % du modèle sur le GPU : le reste tourne sur le processeur (plus lent).</span>
      )}
    </div>
  )
}

function expiry(r: RunningModel) {
  const ms = new Date(r.expires_at).getTime() - Date.now()
  if (!Number.isFinite(ms)) return ''
  if (ms > 365 * 86_400_000) return 'permanent'
  if (ms <= 0) return 'expire'
  return `${Math.max(1, Math.round(ms / 60_000))} min`
}

const IMAGE_NOTE =
  "Lumen ne génère pas d'images de type photo : ces modèles dessinent en vectoriel, et le dessin s'affiche directement dans la conversation (téléchargeable en SVG ou PNG)."

// ---------- « Ton moteur » : le catalogue du moteur de Lumen, sa bibliothèque (~/.lumen/modeles) et ce qui arrive bientôt

/** Un modèle de la bibliothèque du moteur, tel que GET /lumen/api/bibliotheque le décrit (agent/strata.ts). */
type EntreeBiblio = {
  name: string
  identifiant: string | null
  titre: string | null
  architecture: string | null
  size: number
  origine: 'telecharge' | 'ollama' | 'dossier'
  dossier: string
  pris_en_charge: boolean
  raison: string | null
  vision: boolean
  supprimable: boolean
  calibration: string | null
}
/** vus : modèles d'Ollama restés dans la bibliothèque après la reprise ; retires : ceux que l'utilisateur a retirés (pas repris). */
type Reprise = { etat: 'jamais' | 'en_cours' | 'fait' | 'erreur' | 'desactive' | 'sans_ollama' | 'attente'; date: string | null; vus: number; nouveaux: number; retires?: number; erreur?: string }
type Bibliotheque = {
  dossier: string
  modeles: EntreeBiblio[]
  bientot: EntreeBiblio[]
  reprise: Reprise
  calibration: { etat: 'libre' | 'en_cours'; modele: string | null }
}

/** La bibliothèque du moteur, relue toutes les 15 s (page visible) et quand `cle` change (téléchargement fini, suppression). */
function useBibliotheque(cle: string) {
  const [b, setB] = useState<Bibliotheque | null>(null)
  const [erreur, setErreur] = useState(false)
  const [tour, setTour] = useState(0)
  useEffect(() => {
    let vivant = true
    const lire = () => {
      if (document.hidden) return
      fetch('/lumen/api/bibliotheque', { signal: AbortSignal.timeout(10_000) })
        .then((r) => (r.ok ? (r.json() as Promise<Bibliotheque>) : Promise.reject(new Error(String(r.status)))))
        .then(
          (x) => {
            if (!vivant) return
            setB(x)
            setErreur(false)
          },
          () => vivant && setErreur(true),
        )
    }
    lire()
    const id = setInterval(lire, 15_000)
    return () => {
      vivant = false
      clearInterval(id)
    }
  }, [cle, tour])
  return { b, erreur, relire: () => setTour((t) => t + 1) }
}

function TonMoteur({ hw }: { hw: SystemInfo | null }) {
  const pulls = useStore((s) => s.pulls)
  const models = useStore((s) => s.runtime.models)
  const { b, erreur, relire } = useBibliotheque(`${Object.keys(pulls).sort().join()}|${models.length}`)
  const prets = b?.modeles ?? []
  const octets = prets.reduce((n, e) => n + e.size, 0)
  return (
    <>
      <section className="reco">
        <div className="row">
          <Cpu size={15} className="accent" />
          <span className="label">Ton moteur</span>
          <span className="caption muted">— tous les modèles tournent dans le moteur de Lumen, sur cet ordinateur</span>
        </div>
        <span className="caption muted">
          Bibliothèque : {b?.dossier ?? '~/.lumen/modeles'}
          {b ? ` · ${prets.length} modèles prêts · ${formatBytes(octets)}` : ''}
          {hw?.diskFreeGB != null ? ` · ${fr(hw.diskFreeGB, 0)} Go libres` : ''}. Téléchargés depuis Hugging Face, vérifiés (SHA-256) et préparés
          d'eux-mêmes : prêts à la fin du téléchargement, sans rien régler. Coupure ou annulation : le téléchargement reprend là où il s'était arrêté.
        </span>
        {b?.calibration.etat === 'en_cours' && (
          <span className="caption accent">
            Calibration du profil d'experts en cours{b.calibration.modele ? ` (${b.calibration.modele})` : ''} : elle s'interrompt d'elle-même dès que vous
            envoyez un message.
          </span>
        )}
        {erreur && <span className="caption danger">Bibliothèque du moteur injoignable : le serveur de Lumen ne répond pas sur /lumen.</span>}
        <span className="overline">Modèles géants (experts lus sur le SSD, Mac à puce Apple)</span>
        <div className="discover-grid">
          {CATALOGUE_MOTEUR.filter((m) => m.geant).map((m) => (
            <MoteurCard
              key={m.name}
              m={m}
              hw={hw}
              installe={catalogueInstalle(m, models)}
              // Rangé à la main ailleurs que dans la bibliothèque (~/modeles-geants…) : il se gère là, pas depuis Lumen
              supprimable={b?.modeles.find((e) => e.name === catalogueInstalle(m, models)?.name)?.supprimable ?? false}
              pull={pulls[m.name]}
              apres={relire}
            />
          ))}
        </div>
      </section>

      <section className="reco">
        <div className="row">
          <Clock size={15} className="accent" />
          <span className="label">Bientôt avec ton moteur</span>
          <span className="caption muted">— le moteur les lira dès que leur architecture sera écrite</span>
        </div>
        {b && b.bientot.length > 0 && (
          <>
            <span className="caption muted">Sur cet ordinateur, déjà rangés dans la bibliothèque, mais pas encore lisibles par le moteur :</span>
            <div className="table">
              {b.bientot.map((e) => (
                <BientotRow key={`${e.name}|${e.dossier}`} e={e} apres={relire} />
              ))}
            </div>
          </>
        )}
        <Reprise reprise={b?.reprise} apres={relire} />
        <div className="table">
          <div className="thead overline">
            <span>Familles</span>
            <span>Étape</span>
            <span className="col-caps">Architecture</span>
            <span>Statut</span>
          </div>
          {BIENTOT_MOTEUR.map((f) => (
            <div key={f.architectures} className="trow" style={{ cursor: 'default' }}>
              <span className="label-sm ellipsis" title={f.familles}>{f.familles}</span>
              <span className="mono-sm secondary">{f.lot}</span>
              <span className="caption muted ellipsis col-caps" title={f.architectures}>{f.architectures}</span>
              <span>
                <Tag tone="info">Bientôt</Tag>
              </span>
            </div>
          ))}
        </div>
      </section>
    </>
  )
}

/**
 * Un modèle du catalogue : titre, usage, taille, palier de mémoire, dépôt et révision figée ; téléchargement (progression,
 * annulation) ou, s'il est déjà là (sous son nom, ou le même fichier sous un autre nom), sa suppression.
 */
function MoteurCard({ m, hw, installe, supprimable = true, pull, kicker, note, apres }: {
  m: ModeleMoteurHF
  hw: SystemInfo | null
  installe?: ModelInfo
  supprimable?: boolean
  pull?: PullState
  kicker?: string
  note?: string
  apres?: () => void
}) {
  const fit = hw ? fitMoteur(m, hw) : null
  const taille = tailleMoteurGB(m)
  const [armed, trigger] = useArmed()
  const [occupe, setOccupe] = useState(false)
  const enCours = !!pull && !pull.error
  const manque = !installe && !enCours && hw?.diskFreeGB != null && hw.diskFreeGB < taille + 1
  const supprimer = async () => {
    if (!installe) return
    setOccupe(true)
    try {
      await ollama.remove(installe.name)
      toast(`${m.titre} supprimé`, 'success')
      await useStore.getState().refreshRuntime(true)
      apres?.()
    } catch (e) {
      toast((e as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }
  return (
    <div className={`discover-card${fit === 'lourd' && !installe ? ' is-heavy' : ''}`}>
      <div className="row">
        <LetterTile name={m.titre} size={34} />
        <div className="tcell-name">
          <span className="label">{m.titre}</span>
          <span className="caption muted">
            {kicker ? `${kicker} · ` : ''}≈ {fr(taille, 1)} Go · {m.ramMinGB} Go de mémoire{m.ramRapideGB > m.ramMinGB ? ` (${m.ramRapideGB} conseillés)` : ''}
          </span>
        </div>
        <span className="spacer" />
        {fit && hw && (
          <span title={fitMoteurHint(fit, m, hw)}>
            <Tag tone={FIT_INFO[fit].tone}>{FIT_INFO[fit].label}</Tag>
          </span>
        )}
      </div>
      <span className="secondary">{note ? `${note} — ${m.desc.charAt(0).toLowerCase()}${m.desc.slice(1)}` : m.desc}</span>
      <span className="caption muted ellipsis" title={`${m.depot}, révision ${m.revision}${m.licence ? `, licence ${m.licence}` : ''}`}>
        hf.co/{m.depot} · {m.architecture} · révision {m.revision.slice(0, 7)}
      </span>
      {enCours && pull && (
        <div className="progress-cell">
          <div className="row">
            <span className="caption muted ellipsis">{pull.status}</span>
            <span className="spacer" />
            {pull.total ? <span className="mono-sm accent">{Math.floor(((pull.completed ?? 0) / pull.total) * 100)} %</span> : null}
          </div>
          <Meter value={pull.total ? (pull.completed ?? 0) / pull.total : 0} />
          <span className="mono-sm secondary">{pull.total ? `${formatBytes(pull.completed ?? 0)} / ${formatBytes(pull.total)}` : '…'}</span>
        </div>
      )}
      {pull?.error && <span className="caption danger">{pull.error}</span>}
      {manque && hw?.diskFreeGB != null && (
        <span className="caption danger">
          Pas assez de place sur le disque : il faut ≈ {fr(taille + 1, 0)} Go libres, il en reste {fr(hw.diskFreeGB, 0)}.
        </span>
      )}
      <div className="row tag-row">
        {m.tags.map((t) => (
          <Tag key={t.label} tone={t.tone}>
            {t.label}
          </Tag>
        ))}
        <span className="spacer" />
        {installe ? (
          <>
            <Tag tone="success">Installé</Tag>
            {supprimable && (
              <IconButton
                icon={occupe ? LoaderCircle : Trash}
                label={armed ? 'Cliquer à nouveau pour supprimer du disque' : 'Supprimer'}
                className={armed ? 'is-danger' : ''}
                disabled={occupe}
                onClick={() => {
                  if (trigger()) void supprimer()
                }}
              />
            )}
          </>
        ) : enCours ? (
          <Button small variant="ghost" icon={X} onClick={() => cancelPull(m.name)}>
            Annuler
          </Button>
        ) : (
          <Button
            small
            variant={fit === 'lourd' ? 'ghost' : 'secondary'}
            icon={Download}
            onClick={() => {
              if (pull?.error) useStore.getState().setPull(m.name, null)
              void startPull(m.name)
            }}
          >
            {pull?.error ? 'Réessayer' : 'Télécharger'}
          </Button>
        )}
      </div>
      {installe && installe.name !== m.name && <span className="caption muted">Déjà là sous le nom « {prettyName(installe.name)} » (même fichier).</span>}
    </div>
  )
}

function BientotRow({ e, apres }: { e: EntreeBiblio; apres: () => void }) {
  const [armed, trigger] = useArmed()
  const [occupe, setOccupe] = useState(false)
  const nom = e.identifiant ?? e.titre ?? e.name
  const supprimer = async () => {
    setOccupe(true)
    try {
      await ollama.remove(e.name)
      toast(`${prettyName(nom)} supprimé de ${e.dossier}`, 'success')
      apres()
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }
  return (
    <div className="trow" style={{ cursor: 'default' }}>
      <div className="tcell-model">
        <LetterTile name={nom} size={34} />
        <div className="tcell-name">
          <span className="label ellipsis" title={nom}>{prettyName(nom)}</span>
          <span className="caption muted ellipsis" title={e.raison ?? undefined}>{e.raison ?? 'pas encore lu par le moteur'}</span>
        </div>
      </div>
      <span className="mono-sm secondary">{formatBytes(e.size)}</span>
      <div className="tcell-tags col-caps">
        {e.architecture && <Tag>{e.architecture}</Tag>}
        {e.vision && <Tag tone="violet">Vision</Tag>}
      </div>
      <div className="tcell-status">
        <span className="label-sm muted ellipsis" title={e.dossier}>{e.origine === 'ollama' ? 'Repris d’Ollama' : e.origine === 'telecharge' ? 'Téléchargé' : e.dossier}</span>
        <span className="spacer" />
        {e.origine === 'telecharge' && (
          <IconButton
            icon={occupe ? LoaderCircle : Trash}
            label={armed ? 'Cliquer à nouveau pour supprimer du disque' : 'Supprimer'}
            className={armed ? 'is-danger' : ''}
            disabled={occupe}
            onClick={() => {
              if (trigger()) void supprimer()
            }}
          />
        )}
      </div>
    </div>
  )
}

/** La reprise des modèles d'une ancienne installation d'Ollama (agent/bibliotheque.ts) : liens physiques, rien de recopié. */
const REPRISE: Record<Reprise['etat'], string> = {
  jamais: "Les modèles d'Ollama n'ont pas encore été repris par le moteur.",
  en_cours: "Reprise des modèles d'Ollama en cours…",
  fait: '',
  erreur: '',
  desactive: "Reprise automatique des modèles d'Ollama désactivée (LUMEN_IMPORT_OLLAMA=0).",
  sans_ollama: "Aucun modèle d'Ollama sur cet ordinateur.",
  attente: "Les modèles d'Ollama seront repris au prochain démarrage de Lumen, sans rien recopier.",
}

/** Où en est la reprise des modèles d'une ancienne installation (liens physiques, aucun octet copié), et de quoi la relancer. */
function Reprise({ reprise, apres }: { reprise?: Reprise; apres: () => void }) {
  const [enCours, setEnCours] = useState(false)
  if (!reprise) return null
  const date = reprise.date ? new Date(reprise.date).toLocaleString('fr-FR', { dateStyle: 'short', timeStyle: 'short' }) : ''
  const le = date ? `, le ${date}` : ''
  const retires = reprise.retires ?? 0
  const deCote = retires ? `${retires} retiré${retires > 1 ? 's' : ''} de Lumen, laissé${retires > 1 ? 's' : ''} de côté` : ''
  const texte =
    reprise.etat === 'fait'
      ? reprise.vus
        ? `Modèles d'Ollama repris par le moteur : ${reprise.vus}, sans rien recopier (liens vers ses fichiers)${deCote ? ` ; ${deCote}` : ''}${le}.`
        : `Aucun modèle d'Ollama repris par le moteur${deCote ? ` (${deCote})` : ''}${le}.`
      : reprise.etat === 'erreur'
        ? `Reprise des modèles d'Ollama impossible : ${reprise.erreur ?? 'erreur inconnue'}.`
        : REPRISE[reprise.etat]
  const relancer = async () => {
    setEnCours(true)
    try {
      const r = await fetch('/lumen/api/bibliotheque/reprendre', { method: 'POST' })
      if (!r.ok) throw new Error(`Reprise impossible (${r.status})`)
      await useStore.getState().refreshRuntime(true)
      apres()
    } catch (e) {
      toast((e as Error).message, 'danger')
    } finally {
      setEnCours(false)
    }
  }
  return (
    <div className="row">
      <span className={`caption ${reprise.etat === 'erreur' ? 'danger' : 'muted'}`}>{texte}</span>
      <span className="spacer" />
      {reprise.etat !== 'desactive' && reprise.etat !== 'sans_ollama' && (
        <Button small variant="ghost" icon={enCours || reprise.etat === 'en_cours' ? LoaderCircle : RefreshCw} disabled={enCours || reprise.etat === 'en_cours'} onClick={() => void relancer()}>
          Reprendre maintenant
        </Button>
      )}
    </div>
  )
}

function ModelRow({ m, run, selected, onSelect, hw }: { m: ModelInfo; run?: RunningModel; selected: boolean; onSelect: () => void; hw: SystemInfo | null }) {
  const fit = hw ? fitOf(memoryGB(m), hw) : null
  const [busy, setBusy] = useState<'load' | 'unload' | 'delete' | null>(null)
  const [armed, trigger] = useArmed()
  const refresh = () => useStore.getState().refreshRuntime(true)
  const act = async (kind: 'load' | 'unload' | 'delete', fn: () => Promise<unknown>) => {
    setBusy(kind)
    try {
      await fn()
      await refresh()
    } catch (e) {
      toast((e as Error).message, 'danger')
    } finally {
      setBusy(null)
    }
  }
  const embedding = m.capabilities?.length === 1 && m.capabilities[0] === 'embedding'
  const gpu = run && run.size ? Math.round((run.size_vram / run.size) * 100) : 0

  return (
    <div className={`trow${selected ? ' is-selected' : ''}`} onClick={onSelect} role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && onSelect()}>
      <div className="tcell-model">
        <LetterTile name={m.name} size={34} />
        <div className="tcell-name">
          <span className="row">
            <span className="label ellipsis" title={m.name}>{prettyName(m.name)}</span>
            {m.details?.quantization_level && <span className="qbadge">{m.details.quantization_level}</span>}
          </span>
          {isGiantModel(m) ? (
            // Mode mémoire du moteur sur la 2e ligne : le nom, souvent long, garde sa place
            <span className="row mem-sub">
              <MemoireBadge compact />
              <span className="caption muted ellipsis">{modelSubtitle(m)}</span>
            </span>
          ) : (
            <span className="caption muted ellipsis">
              {m.alias_de ? `Autre nom de ${prettyName(m.alias_de)} · ` : ''}
              {modelSubtitle(m)}
            </span>
          )}
        </div>
      </div>
      <span className="fit-size" title={fit && hw ? `${FIT_INFO[fit].label} — ${fitHint(fit, hw)}` : undefined}>
        {fit && <i className={`fit-dot tone-${FIT_INFO[fit].tone}`} />}
        <span className="mono-sm secondary">{formatBytes(m.size)}</span>
      </span>
      <div className="tcell-tags col-caps">
        {capabilityTags(m).slice(0, 3).map((t) => <Tag key={t.label} tone={t.tone}>{t.label}</Tag>)}
      </div>
      <div className="tcell-status" onClick={(e) => e.stopPropagation()}>
        {run ? (
          <>
            <StatusDot tone="success" />
            <span className="label-sm success" title={run.lumen_epingle ? 'Chargé à la main : gardé jusqu’à « Décharger » ou l’arrêt de Lumen' : `Expire : ${expiry(run)}`}>
              Chargé · {gpu} % GPU
            </span>
            <span className="spacer" />
            <IconButton icon={busy === 'unload' ? LoaderCircle : Square} label="Décharger de la mémoire" disabled={!!busy} onClick={() => void act('unload', () => ollama.unload(m.name))} />
          </>
        ) : (
          <>
            <span className="label-sm muted">{embedding ? 'Embeddings' : 'Inactif'}</span>
            <span className="spacer" />
            {!embedding && (
              <Button
                small
                variant="secondary"
                icon={busy === 'load' ? LoaderCircle : Play}
                disabled={!!busy}
                title="Le garde en mémoire jusqu’à « Décharger » ou l’arrêt de Lumen"
                // Chargé à la main : épinglé, gardé jusqu'à « Décharger » ou l'arrêt de Lumen, quel que soit le keep_alive
                // des messages suivants (agent/moteurs.ts, epingler)
                onClick={() => void act('load', () => ollama.load(m.name, -1, true))}
              >
                {busy === 'load' ? 'Chargement' : 'Charger'}
              </Button>
            )}
          </>
        )}
        <IconButton
          icon={Trash}
          label={armed ? 'Cliquer à nouveau pour supprimer du disque' : 'Supprimer'}
          className={armed ? 'is-danger' : ''}
          disabled={!!busy}
          onClick={() => {
            if (!trigger()) return
            void act('delete', () => ollama.remove(m.name)).then(() => toast(`${prettyName(m.name)} supprimé`, 'success'))
          }}
        />
      </div>
    </div>
  )
}

function Slider({ label, value, min, max, step, onChange, format }: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; format: (v: number) => string }) {
  const pct = ((value - min) / (max - min)) * 100
  return (
    <label className="slider-field">
      <span className="row">
        <span className="label-sm secondary">{label}</span>
        <span className="spacer" />
        <span className="mono-sm">{format(value)}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} style={{ '--pct': `${pct}%` } as CSSProperties} />
    </label>
  )
}

function Toggle({ label, desc, on, onChange }: { label: string; desc: string; on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button type="button" className="toggle-row" onClick={() => onChange(!on)} aria-pressed={on}>
      <span className="toggle-text">
        <span className="label-sm">{label}</span>
        <span className="caption muted">{desc}</span>
      </span>
      <span className={`switch${on ? ' is-on' : ''}`}>
        <i />
      </span>
    </button>
  )
}

const CTX = [2048, 4096, 8192, 16384, 32768, 65536, 131072]

// ---------- Mode simple : des niveaux plutôt que des curseurs ----------
type Level<T extends string> = { id: T; label: string; hint: string; icon?: LucideIcon; sub?: string }

const STYLES = [
  { id: 'precis', label: 'Précis', icon: Target, hint: 'Réponses factuelles et constantes. Idéal pour le code et les calculs.', v: { temperature: 0.2, top_p: 0.85, repeat_penalty: 1.05 } },
  { id: 'equilibre', label: 'Équilibré', icon: Scale, hint: 'Le bon compromis pour la plupart des conversations.', v: { temperature: 0.7, top_p: 0.9, repeat_penalty: 1.1 } },
  { id: 'creatif', label: 'Créatif', icon: Sparkles, hint: 'Plus de variété et d’idées. Pour écrire, imaginer, reformuler.', v: { temperature: 1.1, top_p: 0.95, repeat_penalty: 1.1 } },
] as const

const MEMORY = [
  { id: 'courte', label: 'Courte', ctx: 4096, hint: '≈ 6 pages de texte. Le plus léger pour la mémoire vidéo.' },
  { id: 'normale', label: 'Normale', ctx: 8192, hint: '≈ 12 pages. Suffisant pour une conversation classique.' },
  { id: 'longue', label: 'Longue', ctx: 32768, hint: '≈ 50 pages. Pour de longs fichiers ou projets. Utilise plus de VRAM.' },
  { id: 'max', label: 'Maximale', ctx: 131072, hint: '≈ 200 pages. Très gourmand en mémoire vidéo.' },
] as const

const THINK_LEVELS: Level<ThinkMode>[] = [
  { id: 'off', label: 'Sans', icon: Zap, hint: 'Répond tout de suite, sans réfléchir avant.' },
  { id: 'auto', label: 'Auto', icon: Lightbulb, hint: 'Lumen juge chaque demande : pas de réflexion pour « salut », rapide pour expliquer ou rédiger, moyenne pour du code, poussée (avec vérification) pour calculer, compter, déboguer ou planifier. En mode Agent et Labo, les étapes suivantes réfléchissent selon le besoin.' },
  { id: 'rapide', label: 'Rapide', icon: Brain, hint: 'Quelques lignes de réflexion avant chaque réponse (≈ 1 000 jetons au plus).' },
  { id: 'moyenne', label: 'Moyenne', icon: Brain, hint: 'Réfléchit le temps qu’il faut avant chaque réponse (≈ 3 000 jetons au plus).' },
  { id: 'poussee', label: 'Poussée', icon: Brain, hint: 'Réflexion approfondie et vérifiée (≈ 8 000 jetons au plus). Plus juste, mais plus lent. En mode Agent, les étapes suivantes réfléchissent selon le besoin.' },
]

const near = (a: number, b: number) => Math.abs(a - b) < 0.011

function LevelPicker<T extends string>({ levels, value, onChange }: { levels: readonly Level<T>[]; value: T | null; onChange: (id: T) => void }) {
  const current = levels.find((l) => l.id === value)
  return (
    <div className="level-field">
      <div className="levels" style={{ '--n': levels.length } as CSSProperties}>
        {levels.map((l) => (
          <button type="button" key={l.id} className={`level${l.id === value ? ' is-on' : ''}`} onClick={() => onChange(l.id)} aria-pressed={l.id === value}>
            {l.icon && <l.icon size={17} strokeWidth={1.6} />}
            <span>{l.label}</span>
            {l.sub && <small>{l.sub}</small>}
          </button>
        ))}
      </div>
      <span className="caption muted level-hint">{current ? current.hint : 'Personnalisé — réglé dans le mode avancé.'}</span>
    </div>
  )
}

const MODE_KEY = 'lumen.settingsMode'
function readMode(): 'simple' | 'advanced' {
  try {
    return localStorage.getItem(MODE_KEY) === 'advanced' ? 'advanced' : 'simple'
  } catch {
    return 'simple'
  }
}

function SettingsPanel({ name }: { name: string }) {
  const info = useStore((s) => s.runtime.models.find((m) => m.name === name))
  const custom = useStore((s) => s.modelSettings[name])
  useStore((s) => s.lowMemory) // relu quand il change : il fixe le contexte par défaut
  // Réglés par l'utilisateur, sinon ceux de la fiche du modèle (température, contexte… d'un modèle repris), sinon ceux de Lumen
  const st = custom ?? useStore.getState().settingsFor(name)
  const { updateSettings, resetSettings, setModel, newChat } = useStore.getState()
  const overrides = useStore((s) => s.modelStrengths)
  const setModelStrengths = useStore((s) => s.setModelStrengths)
  const strengths = info ? strengthsOf(info, overrides) : []
  const [mode, setModeState] = useState<'simple' | 'advanced'>(readMode)
  const setMode = (m: 'simple' | 'advanced') => {
    setModeState(m)
    try {
      localStorage.setItem(MODE_KEY, m)
    } catch {
      /* stockage indisponible : le choix vaut pour cette session */
    }
  }
  const set = (p: Partial<typeof st>) => updateSettings(name, p)
  const maxCtx = info?.details?.context_length ?? 131072
  // Le contexte réel du moteur (« --contexte auto » : 114 688 pour Flash-Next en mode rapide, 49 152 en économe) est
  // proposé tel quel, même s'il ne tombe pas sur une puissance de deux
  const options = [...CTX.filter((n) => n < maxCtx), maxCtx]
  const f2 = (v: number) => fr(v, 2)

  const style = STYLES.find((s) => near(s.v.temperature, st.temperature) && near(s.v.top_p, st.top_p) && near(s.v.repeat_penalty, st.repeat_penalty))
  // « Maximale » = tout ce que le moteur peut tenir, dès qu'il dépasse « Longue » (sinon elle restait masquée sous 131 072)
  const memLevels: Level<string>[] = MEMORY.filter((m, i) => m.ctx <= maxCtx || i === 0 || (m.id === 'max' && maxCtx > 32768)).map((m) => ({
    id: m.id,
    label: m.label,
    sub: formatCtx(Math.min(m.ctx, maxCtx)),
    hint: m.id === 'max' ? `≈ ${Math.round(Math.min(m.ctx, maxCtx) / 680)} pages : tout ce que le moteur peut tenir. Plus long à lire au début.` : m.hint,
  }))
  const memory = MEMORY.find((m) => Math.min(m.ctx, maxCtx) === st.num_ctx)

  return (
    <aside className="panel settings-panel">
      <div className="set-head">
        <div className="tcell-name">
          <span className="overline">Paramètres</span>
          <span className="h2 ellipsis" title={name}>{prettyName(name)}</span>
          <span className="mono-sm muted ellipsis">{name}</span>
        </div>
        <div className="segmented seg-text mode-switch" role="tablist" aria-label="Niveau de détail des réglages">
          <button type="button" className={mode === 'simple' ? 'is-on' : ''} onClick={() => setMode('simple')} aria-selected={mode === 'simple'}>
            Simple
          </button>
          <button type="button" className={mode === 'advanced' ? 'is-on' : ''} onClick={() => setMode('advanced')} aria-selected={mode === 'advanced'}>
            Avancé
          </button>
        </div>
      </div>

      {info && (
        <section className="set-section">
          <span className="row">
            <span className="label">Points forts</span>
            <span className="spacer" />
            {overrides[name] && (
              <button type="button" className="link-btn" onClick={() => setModelStrengths(name, null)} title="Revenir aux points forts détectés automatiquement">
                Auto
              </button>
            )}
          </span>
          <div className="str-chips">
            {STRENGTH_LIST.map((x) => {
              const on = strengths.includes(x.id)
              return (
                <button
                  type="button"
                  key={x.id}
                  className={`str-chip${on ? ' is-on' : ''}`}
                  aria-pressed={on}
                  onClick={() => setModelStrengths(name, on ? strengths.filter((y) => y !== x.id) : [...strengths, x.id])}
                >
                  {on && <Check size={12} strokeWidth={2} />}
                  {x.label}
                </button>
              )
            })}
          </div>
          <span className="caption muted">
            {overrides[name] ? 'Personnalisés' : 'Détectés automatiquement'} — servent à vous suggérer le modèle le plus doué.
          </span>
        </section>
      )}

      {mode === 'simple' ? (
        <>
          <section className="set-section">
            <span className="label">Style des réponses</span>
            <LevelPicker levels={STYLES} value={style?.id ?? null} onChange={(id) => set({ ...STYLES.find((s) => s.id === id)!.v })} />
          </section>

          <section className="set-section">
            <span className="label">Mémoire de la conversation</span>
            <LevelPicker
              levels={memLevels}
              value={memory?.id ?? null}
              onChange={(id) => set({ num_ctx: Math.min(MEMORY.find((m) => m.id === id)!.ctx, maxCtx) })}
            />
          </section>

          {supportsThinking(info) && (
            <section className="set-section">
              <span className="label">Réflexion</span>
              <LevelPicker levels={THINK_LEVELS} value={thinkModeOf(st.think)} onChange={(id) => set({ think: id })} />
            </section>
          )}

          <section className="set-section">
            <Toggle label="Toujours prêt" desc="Garde le modèle chargé : réponses immédiates, mais la VRAM reste occupée." on={st.keepLoaded} onChange={(v) => set({ keepLoaded: v })} />
          </section>

          <section className="set-section">
            <span className="label">Consignes</span>
            <textarea
              className="textarea"
              value={st.system}
              placeholder="Ex. : Réponds en français, de façon concise, avec du code commenté."
              onChange={(e) => set({ system: e.target.value })}
            />
          </section>
        </>
      ) : (
        <>
      <section className="set-section">
        <span className="label">Génération</span>
        <Slider label="Température" value={st.temperature} min={0} max={2} step={0.05} onChange={(v) => set({ temperature: v })} format={f2} />
        <Slider label="Top-p" value={st.top_p} min={0} max={1} step={0.01} onChange={(v) => set({ top_p: v })} format={f2} />
        <Slider label="Pénalité de répétition" value={st.repeat_penalty} min={0.8} max={2} step={0.01} onChange={(v) => set({ repeat_penalty: v })} format={f2} />
      </section>

      <section className="set-section">
        <span className="label">Contexte & mémoire</span>
        <div className="slider-field">
          <span className="row">
            <span className="label-sm secondary">Longueur de contexte</span>
            <span className="spacer" />
            <span className="caption muted">max {formatCtx(maxCtx)}</span>
          </span>
          <div className="segmented seg-full">
            {options.map((n) => (
              <button type="button" key={n} className={st.num_ctx === n ? 'is-on' : ''} onClick={() => set({ num_ctx: n })}>
                {formatCtx(n)}
              </button>
            ))}
          </div>
          <span className="caption muted">Plus de contexte = plus de VRAM utilisée.</span>
        </div>
        {supportsThinking(info) && (
          <div className="slider-field">
            <span className="row">
              <span className="label-sm secondary">Réflexion</span>
            </span>
            <div className="segmented seg-full seg-text">
              {(['auto', 'off', 'rapide', 'moyenne', 'poussee'] as const).map((m) => (
                <button type="button" key={m} className={thinkModeOf(st.think) === m ? 'is-on' : ''} onClick={() => set({ think: m })}>
                  {m === 'auto' ? 'Auto' : m === 'off' ? 'Jamais' : m === 'rapide' ? 'Rapide' : m === 'moyenne' ? 'Moyenne' : 'Poussée'}
                </button>
              ))}
            </div>
            <span className="caption muted">
              Auto : Lumen choisit le niveau à chaque demande (aucune, rapide, moyenne, poussée pour les calculs, la logique et le débogage). Un niveau choisi
              ici passe avant.{thinkModeOf(st.think) === 'on' ? ' Réglage actuel : « Toujours » (au moins moyenne).' : ''}
            </span>
          </div>
        )}
        <Toggle label="Garder en mémoire" desc="Ne jamais décharger ce modèle de la VRAM" on={st.keepLoaded} onChange={(v) => set({ keepLoaded: v })} />
      </section>

      <section className="set-section">
        <span className="label">Prompt système</span>
        <textarea
          className="textarea"
          value={st.system}
          placeholder="Ex. : Tu es un assistant de code senior. Réponds en français, avec du code typé et testé."
          onChange={(e) => set({ system: e.target.value })}
        />
      </section>
        </>
      )}

      <div className="set-foot">
        <Button variant="ghost" icon={RefreshCw} onClick={() => resetSettings(name)}>
          Réinitialiser
        </Button>
        <span className="spacer" />
        <Button
          variant="primary"
          icon={MessageSquare}
          onClick={() => {
            setModel(name)
            newChat()
          }}
        >
          Discuter
        </Button>
      </div>
    </aside>
  )
}
