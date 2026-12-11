// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useEffect, useRef, useState } from 'react'
import { BookUser, Check, Download, ExternalLink, FolderOpen, Globe, LoaderCircle, MapPin, Play, Sparkles, Stethoscope, Trash, X } from 'lucide-react'
import { toast, useStore } from '../store'
import { downloadText } from '../lib/files'
import { agentInfo } from '../lib/agent'
import { dossierDonnees } from '../lib/sauvegarde'
import { enregistrerClesWeb, reglagesWeb, type CleWeb, type ReglagesWeb } from '../lib/web'
import { useHardware } from '../lib/hardware'
import { defaultStt, defaultVoice, hasWebGPU, STT, VOICES, voiceInfo, type SttModel } from '../voice/catalog'
import { prepareVoice, previewVoice } from '../voice/conversation'
import { useVoice } from '../voice/state'
import { runDoctor } from '../lib/setup'
import { removeToolByName, useToolbox } from '../lib/toolbox'
import { AUTHOR, COPYRIGHT, REPO_URL } from '../lib/authorship'
import { changerModeMemoire, MODES_MEMOIRE, ORDRE_MODES, useMemoireMoteur } from '../lib/moteurMemoire'
import { Button, IconButton, Logo, useArmed, useClickOutside } from './ui'
import { LabSettings } from './LabSettings'
import { AccesDistantSection } from './AccesDistant'
import { PcDistantSection } from './PcDistant'
import { ApiEnLigneSection } from './ApiEnLigne'
import { autorisation, demanderAutorisation } from '../lib/notifications'
import { ReglageRobot } from './Robot' // robot 3D : réglage du petit robot des conversations

export function SettingsDialog() {
  const count = useStore((s) => s.order.length)
  const projectCount = useStore((s) => Object.keys(s.projects).length)
  const runtime = useStore((s) => s.runtime)
  const suggestOn = useStore((s) => s.suggestModels)
  const handoff = useStore((s) => s.handoffMode)
  const { setSettingsOpen, clearAll, setAgentCwd, setSuggestModels, setHandoffMode } = useStore.getState()
  const [cwd, setCwd] = useState(useStore.getState().agentCwd)
  const [home, setHome] = useState('')
  useEffect(() => {
    agentInfo().then((i) => setHome(i.home), () => setHome(''))
  }, [])
  const webOn = useStore((s) => s.webSearch)
  const [city, setCity] = useState(useStore.getState().userCity)
  const [web, setWeb] = useState<ReglagesWeb | null | undefined>(undefined)
  const [cles, setCles] = useState<Record<CleWeb, string>>({ brave: '', marginalia: '', mwmbl: '' })
  useEffect(() => {
    if (webOn) reglagesWeb().then(setWeb, () => setWeb(null))
  }, [webOn])
  const enregistrerCle = (k: CleWeb, valeur: string | null) =>
    enregistrerClesWeb({ [k]: valeur }).then(
      (r) => {
        setWeb(r)
        setCles((c) => ({ ...c, [k]: '' }))
        toast(valeur ? 'Clé enregistrée' : 'Clé retirée', 'success')
      },
      (e: Error) => toast(`Recherche web : ${e.message}`, 'danger'),
    )
  const autoTools = useStore((s) => s.autoTools)
  const notifyDone = useStore((s) => s.notifyDone)
  const autoStart = useStore((s) => s.autoStart)
  const [permNotif, setPermNotif] = useState(autorisation)
  // Activer demande l'autorisation du navigateur (sur ce clic : c'est exigé) ; déjà actif sans autorisation : la demande
  const basculerNotif = async () => {
    if (notifyDone && permNotif !== 'a-demander') return useStore.getState().setNotifyDone(false)
    useStore.getState().setNotifyDone(true)
    await demanderAutorisation()
    setPermNotif(autorisation())
  }
  const approveAll = useStore((s) => s.approveAll)
  const vp = useStore((s) => s.voice)
  const hw = useHardware()
  const [gpu, setGpu] = useState(false)
  useEffect(() => {
    void hasWebGPU().then(setGpu)
  }, [])
  const voiceId = voiceInfo(vp.voice ?? defaultVoice(hw)).id
  const sttId = vp.stt === 'turbo' && !gpu ? 'small' : (vp.stt ?? defaultStt(hw, gpu))
  const progress = useVoice((s) => s.progress)
  const [voiceBusy, setVoiceBusy] = useState<'prepare' | 'preview' | null>(null)
  const [voiceReady, setVoiceReady] = useState(false)
  const runVoice = async (kind: 'prepare' | 'preview', fn: () => Promise<void>) => {
    setVoiceBusy(kind)
    try {
      await fn()
      if (kind === 'prepare') setVoiceReady(true)
    } catch (e) {
      toast(`Voix : ${(e as Error).message}`, 'danger')
    } finally {
      setVoiceBusy(null)
    }
  }
  const [doctor, setDoctor] = useState<string | null>(null)
  const check = async () => {
    setDoctor('running')
    try {
      setDoctor((await runDoctor()).output)
    } catch (e) {
      setDoctor(`Diagnostic impossible : ${(e as Error).message}`)
    }
  }
  const [armed, trigger] = useArmed()
  const ref = useRef<HTMLDivElement>(null)
  const close = () => setSettingsOpen(false)
  useClickOutside(ref, close)

  const exportAll = () => {
    const { conversations, order } = useStore.getState()
    const data = order.map((id) => conversations[id]).filter(Boolean)
    downloadText(JSON.stringify(data, null, 2), `lumen-conversations-${new Date().toISOString().slice(0, 10)}.json`, 'application/json')
  }

  return (
    <div className="overlay">
      <div ref={ref} className="dialog" role="dialog" aria-label="Réglages">
        <div className="dialog-head">
          <h2 className="h2">Réglages</h2>
          <span className="spacer" />
          <IconButton icon={X} label="Fermer" onClick={close} />
        </div>

        <section className="dialog-section">
          <span className="label">Moteur de Lumen</span>
          <p className="caption muted">
            Tous les modèles tournent dans le moteur de Lumen, sur cet ordinateur : leurs fichiers sont dans ~/.lumen/modeles, et le serveur de
            Lumen démarre et arrête leurs processus tout seul.
          </p>
          <p className={`caption ${runtime.connected ? 'success' : runtime.connected === false ? 'danger' : 'muted'}`}>
            {runtime.connected
              ? `En marche · Lumen ${runtime.version}${runtime.moteur?.calcul ? ` · calcul ${runtime.moteur.calcul}` : ''}${runtime.moteur?.python ? ` · Python ${runtime.moteur.python}` : ''} · ${runtime.models.length} modèles`
              : runtime.connected === false
                ? runtime.error
                : 'Connexion…'}
          </p>
          {runtime.moteur?.installe === false && (
            <p className="caption danger">L’environnement du moteur (moteur/.venv) est introuvable : lancez « ./install.sh » (ou install.ps1 sous Windows) dans le dossier de Lumen.</p>
          )}
        </section>

        <MemoireMoteurSection />

        <AccesDistantSection />

        <PcDistantSection />

        <ApiEnLigneSection />

        <section className="dialog-section">
          <label className="label" htmlFor="agent-cwd">
            Dossier de travail de l'agent
          </label>
          <p className="caption muted">
            En mode Agent, les commandes s'exécutent ici. Lire et lister dans ce dossier se fait sans demander ; toute autre action
            (commande, écriture, ouverture d'app, AppleScript, capture d'écran) attend votre accord, sauf avec « Tout autoriser ».
          </p>
          <div className="field-row">
            <input
              id="agent-cwd"
              className="input mono"
              value={cwd}
              placeholder={home || '~'}
              onChange={(e) => setCwd(e.target.value)}
            />
            <Button
              icon={FolderOpen}
              onClick={() => {
                setAgentCwd(cwd)
                toast('Dossier de travail enregistré', 'success')
              }}
            >
              Enregistrer
            </Button>
          </div>
          <button type="button" className="toggle-row" onClick={() => useStore.getState().setApproveAll(!approveAll)} aria-pressed={approveAll}>
            <span className="toggle-text">
              <span className="label-sm">Tout autoriser : exécuter les actions de l'agent sans demander</span>
              <span className="caption muted">
                Commandes, fichiers, applications, labos, VPN : l'IA agit sans attendre votre accord, comme si vous disiez oui à tout.
                Pratique pour les longues tâches ; à réserver aux modèles et demandes de confiance. Aussi réglable avec le bouton
                sous la zone de saisie.
              </span>
            </span>
            <span className={`switch${approveAll ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
        </section>

        <section className="dialog-section">
          <span className="label">Recherche Internet</span>
          <button type="button" className="toggle-row" onClick={() => useStore.getState().setWebSearch(!webOn)} aria-pressed={webOn}>
            <span className="toggle-text">
              <span className="label-sm">Autoriser les modèles à chercher sur Internet</span>
              <span className="caption muted">
                Météo, actualité, informations récentes : le modèle lance lui-même la recherche et cite ses sources. Les modèles
                restent sur votre machine ; seules les recherches partent sur Internet. Aussi activable avec le bouton « Web ».
              </span>
            </span>
            <span className={`switch${webOn ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
          {webOn && (
            <>
              <div className="field-row">
                <input
                  className="input"
                  value={city}
                  placeholder="Votre ville, pour la météo (ex. Mulhouse)"
                  aria-label="Votre ville"
                  onChange={(e) => setCity(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && (useStore.getState().setUserCity(city), toast('Ville enregistrée', 'success'))}
                />
                <Button
                  icon={MapPin}
                  onClick={() => {
                    useStore.getState().setUserCity(city)
                    toast('Ville enregistrée', 'success')
                  }}
                >
                  Enregistrer
                </Button>
              </div>
              <div className="web-account">
                <Globe size={15} className={web ? 'success' : 'muted'} />
                <span className="toggle-text">
                  <span className="label-sm">Recherche sans compte</span>
                  <span className="caption muted">
                    Mwmbl{web ? ` (${web.mwmbl.utilisees} / ${web.mwmbl.limite} recherches ce mois-ci)` : ''}, Wikipédia, OpenStreetMap,
                    Open-Meteo, Stack Overflow, GitHub… Leur index est plus petit que celui des grands moteurs : l'actualité très
                    récente et les prix du jour peuvent manquer.
                  </span>
                </span>
              </div>
              {(
                [
                  ['brave', 'Clé Brave Search (facultative)'],
                  ['marginalia', 'Clé Marginalia (facultative)'],
                  ['mwmbl', 'Clé Mwmbl (facultative, 2 000 recherches par mois)'],
                ] as const
              ).map(([k, libelle]) => (
                <div className="field-row" key={k}>
                  <input
                    className="input"
                    type="password"
                    autoComplete="off"
                    value={cles[k]}
                    placeholder={web?.cles[k] ? `${libelle} : enregistrée` : libelle}
                    aria-label={libelle}
                    onChange={(e) => setCles((c) => ({ ...c, [k]: e.target.value }))}
                    onKeyDown={(e) => e.key === 'Enter' && cles[k].trim() && void enregistrerCle(k, cles[k].trim())}
                  />
                  {web?.cles[k] && !cles[k] ? (
                    <Button variant="ghost" icon={Trash} onClick={() => void enregistrerCle(k, null)}>
                      Retirer
                    </Button>
                  ) : (
                    <Button icon={Check} disabled={!cles[k].trim()} onClick={() => void enregistrerCle(k, cles[k].trim())}>
                      Enregistrer
                    </Button>
                  )}
                </div>
              ))}
            </>
          )}
        </section>

        <LabSettings />

        <MemoireSection />

        <ToolboxSection />

        <section className="dialog-section">
          <span className="label">Voix (conversation façon Jarvis)</span>
          <p className="caption muted">
            Bouton <b>onde sonore</b> à côté d'Envoyer : vous parlez, Lumen répond à voix haute, puis réécoute. Tout tourne sur votre
            machine (reconnaissance Whisper, voix naturelles Supertonic ou légères Piper), sans ralentir le modèle. Les voix sont les mêmes
            sur tous les ordinateurs ; les plus légères sont choisies d'office sur les petits PC.
          </p>
          <div className="voice-pick">
            {VOICES.map((v) => (
              <button
                type="button"
                key={v.id}
                className={`voice-opt${voiceId === v.id ? ' is-on' : ''}`}
                onClick={() => useStore.getState().setVoicePrefs({ voice: v.id })}
                aria-pressed={voiceId === v.id}
              >
                <span className="label-sm">{v.label}</span>
                <span className="caption muted">
                  {v.desc} · {v.engine === 'supertonic' ? 'modèle commun ' : ''}
                  {v.sizeMB} Mo
                </span>
              </button>
            ))}
          </div>
          <div className="field-row">
            <span className="label-sm">Débit</span>
            <div className="segmented seg-text">
              {([['Posé', 0.9], ['Normal', 1], ['Rapide', 1.15]] as const).map(([label, rate]) => (
                <button type="button" key={label} className={vp.rate === rate ? 'is-on' : ''} onClick={() => useStore.getState().setVoicePrefs({ rate })}>
                  {label}
                </button>
              ))}
            </div>
            <span className="spacer" />
            <Button
              small
              icon={voiceBusy === 'preview' ? LoaderCircle : Play}
              disabled={!!voiceBusy}
              onClick={() => void runVoice('preview', () => previewVoice(voiceId, vp.rate))}
            >
              Écouter
            </Button>
          </div>
          <div className="field-row">
            <span className="label-sm">Compréhension</span>
            <div className="segmented seg-text">
              {(Object.keys(STT) as SttModel[]).map((k) => (
                <button
                  type="button"
                  key={k}
                  disabled={!!STT[k].gpu && !gpu}
                  title={STT[k].gpu && !gpu ? 'Demande une carte graphique accessible au navigateur (WebGPU)' : `${STT[k].desc} · ${STT[k].sizeMB} Mo`}
                  className={sttId === k ? 'is-on' : ''}
                  onClick={() => useStore.getState().setVoicePrefs({ stt: k })}
                >
                  {STT[k].label}
                </button>
              ))}
            </div>
            <span className="caption muted">{STT[sttId].desc}</span>
          </div>
          <div className="field-row">
            <span className="caption muted">
              {voiceBusy === 'prepare' && progress?.total
                ? `Téléchargement ${progress.what === 'stt' ? 'de la reconnaissance' : 'de la voix'} · ${Math.floor((progress.loaded / progress.total) * 100)} %`
                : voiceReady
                  ? 'Voix prête : elle fonctionne maintenant hors ligne.'
                  : `À télécharger une seule fois : ≈ ${(VOICES.find((v) => v.id === voiceId)?.sizeMB ?? 0) + STT[sttId].sizeMB} Mo (gardés dans le navigateur).`}
            </span>
            <span className="spacer" />
            <Button small icon={voiceBusy === 'prepare' ? LoaderCircle : voiceReady ? Check : Download} disabled={!!voiceBusy} onClick={() => void runVoice('prepare', prepareVoice)}>
              {voiceReady ? 'Prête' : 'Préparer la voix'}
            </Button>
          </div>
        </section>

        <section className="dialog-section">
          <span className="label">Modèles</span>
          <button type="button" className="toggle-row" onClick={() => useStore.getState().setAutoTools(!autoTools)} aria-pressed={autoTools}>
            <span className="toggle-text">
              <span className="label-sm">Activer tout seul Agent et Web selon la demande</span>
              <span className="caption muted">
                « Ouvre Discord » active le mode Agent, « cherche… » ou « quelle météo… » la recherche web (au clavier comme à la voix).
                Les actions sur l'ordinateur demandent toujours votre accord.
              </span>
            </span>
            <span className={`switch${autoTools ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
          <button type="button" className="toggle-row" onClick={() => setSuggestModels(!suggestOn)} aria-pressed={suggestOn}>
            <span className="toggle-text">
              <span className="label-sm">Suggérer le modèle le plus doué</span>
              <span className="caption muted">Une petite bulle propose un autre modèle quand il est plus fort pour votre demande (frontend, code…).</span>
            </span>
            <span className={`switch${suggestOn ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
          <button type="button" className="toggle-row" onClick={() => useStore.getState().setAutoStart(!autoStart)} aria-pressed={autoStart}>
            <span className="toggle-text">
              <span className="label-sm">Préparer le modèle dès l’ouverture de Lumen</span>
              <span className="caption muted">
                {autoStart
                  ? 'Le moteur démarre et charge le modèle choisi dès que Lumen s’ouvre : le premier message part tout de suite. Il se décharge après 30 min sans servir (sauf « Toujours prêt »). Jamais deux modèles à la fois, ni un modèle trop lourd.'
                  : 'Désactivé : le moteur démarre au premier message (15 s à une minute la première fois).'}
              </span>
            </span>
            <span className={`switch${autoStart ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
          <button type="button" className="toggle-row" onClick={() => void basculerNotif()} aria-pressed={notifyDone && permNotif === 'accordee'}>
            <span className="toggle-text">
              <span className="label-sm">Me prévenir quand une réponse est prête</span>
              <span className="caption muted">
                {!notifyDone
                  ? 'Désactivé : aucune notification.'
                  : permNotif === 'accordee'
                    ? 'Une notification du système quand une réponse est prête ou qu’une action attend votre accord, si Lumen n’est pas au premier plan. Le texte de la réponse n’y apparaît pas.'
                    : permNotif === 'a-demander'
                      ? 'Cliquez pour autoriser les notifications de Lumen dans ce navigateur.'
                      : permNotif === 'refusee'
                        ? 'Notifications bloquées pour cette page : autorisez-les dans les réglages du navigateur (icône à gauche de l’adresse), puis rouvrez Lumen.'
                        : 'Ce navigateur ne sait pas afficher de notifications.'}
              </span>
            </span>
            <span className={`switch${notifyDone && permNotif === 'accordee' ? ' is-on' : ''}`}>
              <i />
            </span>
          </button>
          <span className="label-sm" style={{ marginTop: 6 }}>
            Quand on change de modèle dans une conversation
          </span>
          <div className="segmented seg-full seg-text">
            <button type="button" className={handoff === 'full' ? 'is-on' : ''} onClick={() => setHandoffMode('full')}>
              Relire tout l'historique
            </button>
            <button type="button" className={handoff === 'summary' ? 'is-on' : ''} onClick={() => setHandoffMode('summary')}>
              Lui donner un résumé
            </button>
          </div>
          <p className="caption muted">
            Dans les deux cas, si la conversation dépasse la mémoire du modèle, elle est résumée automatiquement.
          </p>
          <div className="field-row">
            <Button
              icon={Sparkles}
              onClick={() => {
                setSettingsOpen(false)
                useStore.getState().setOnboarding(true)
              }}
            >
              Assistant de configuration
            </Button>
            <span className="caption muted">Analyse la machine et propose les modèles adaptés.</span>
          </div>
        </section>

        {/* Robot 3D : petit robot des conversations (Robot.tsx) */}
        <ReglageRobot />

        <section className="dialog-section">
          <span className="label">Diagnostic</span>
          <div className="field-row">
            <span className="caption muted">
              Vérifie tout : Node.js, dépendances, moteurs vocaux, moteur de Lumen, et fait répondre un modèle pour de vrai. (Équivalent dans un
              terminal : « lumen doctor ».)
            </span>
            <span className="spacer" />
            <Button small icon={doctor === 'running' ? LoaderCircle : Stethoscope} disabled={doctor === 'running'} onClick={() => void check()}>
              {doctor === 'running' ? 'Vérification…' : 'Vérifier'}
            </Button>
          </div>
          {doctor && doctor !== 'running' && <pre className="doctor-out">{doctor}</pre>}
        </section>

        <section className="dialog-section about">
          <span className="label">À propos</span>
          <div className="about-row">
            <Logo size={34} />
            <span className="toggle-text">
              <span className="label-sm">Lumen — conçu et développé par {AUTHOR}</span>
              <span className="caption muted">
                {COPYRIGHT} Usage personnel autorisé ; republication, revente ou appropriation interdites sans accord (voir LICENSE).
              </span>
            </span>
            <Button small variant="ghost" icon={ExternalLink} onClick={() => window.open(REPO_URL, '_blank', 'noopener,noreferrer')}>
              Dépôt officiel
            </Button>
          </div>
        </section>

        <section className="dialog-section">
          <span className="label">Données</span>
          <p className="caption muted">
            {count} conversation{count > 1 ? 's' : ''} et {projectCount} projet{projectCount > 1 ? 's' : ''} enregistré{count + projectCount > 1 ? 's' : ''} sur cette
            machine : dans le navigateur et sur le disque ({dossierDonnees || '~/.lumen/donnees'}), pour survivre à un redémarrage de Lumen. Rien
            n'est envoyé en ligne. « Tout effacer » supprime les conversations (gardées 30 jours dans la corbeille du dossier), pas les projets.
          </p>
          <div className="field-row">
            <Button icon={Download} onClick={exportAll} disabled={!count}>
              Exporter (.json)
            </Button>
            <Button
              variant="danger"
              icon={Trash}
              disabled={!count}
              onClick={() => {
                if (trigger()) {
                  clearAll()
                  toast('Conversations supprimées', 'success')
                }
              }}
            >
              {armed ? 'Confirmer la suppression' : 'Tout effacer'}
            </Button>
          </div>
        </section>
      </div>
    </div>
  )
}

/**
 * Mémoire du moteur de Lumen (modèles géants : Flash-Next, CYBER-FROST) : auto (économe, grandit jusqu'au mode rapide dans
 * la mémoire libre du Mac ; le défaut sous macOS), rapide (≈ 20 Go) ou économe (12 à 14 Go, comme Strata).
 * État partagé avec le sélecteur de modèles, la page « Modèles locaux » et la barre latérale (src/lib/moteurMemoire.ts).
 */
function MemoireMoteurSection() {
  const { mode, etat, cible } = useMemoireMoteur()

  return (
    <section className="dialog-section">
      <span className="label">Mémoire du moteur de Lumen</span>
      <p className="caption muted">
        Pour les modèles géants du moteur de Lumen (Qwen3.8-Flash-Next, CYBER-FROST). Le modèle entier ne tient pas en
        mémoire : le moteur en garde une partie et lit le reste sur le SSD au moment où il en a besoin.
      </p>
      {etat === 'indisponible' ? (
        <p className="caption muted">Réglage indisponible : le serveur de Lumen ne répond pas sur /lumen.</p>
      ) : (
        ORDRE_MODES.map((id) => {
          const m = MODES_MEMOIRE[id]
          return (
            <button
              key={id}
              type="button"
              className="toggle-row"
              onClick={() => void changerModeMemoire(id)}
              aria-pressed={mode === id}
              disabled={etat === 'chargement' || etat === 'changement'}
            >
              <span className="toggle-text">
                <span className="label-sm">
                  {m.nom} ({m.memoire}){etat === 'changement' && cible === id ? ' · changement…' : ''}
                </span>
                <span className="caption muted">{m.detail}</span>
              </span>
              <span className={`switch${mode === id ? ' is-on' : ''}`}>
                <i />
              </span>
            </button>
          )
        })
      )}
    </section>
  )
}

/** Mémoire de l'utilisateur (lib/memoire.ts) : les deux réglages, et la page qui la montre en entier. */
function MemoireSection() {
  const active = useStore((s) => s.memoireActive)
  const enLigne = useStore((s) => s.memoireEnLigne)
  const n = useStore((s) => Object.keys(s.souvenirs).length)
  const ouvrir = () => {
    useStore.getState().setSettingsOpen(false)
    useStore.getState().setView('memoire')
  }
  return (
    <section className="dialog-section">
      <span className="label">Mémoire</span>
      <button type="button" className="toggle-row" onClick={() => useStore.getState().setMemoireActive(!active)} aria-pressed={active}>
        <span className="toggle-text">
          <span className="label-sm">Mémoire activée</span>
          <span className="caption muted">
            L'IA retient ce que vous lui apprenez d'utile sur vous et s'en sert dans toutes les conversations. Gardée sur cet ordinateur
            (et sa copie dans le dossier de données), jamais envoyée sur Internet sans votre accord.
          </span>
        </span>
        <span className={`switch${active ? ' is-on' : ''}`}>
          <i />
        </span>
      </button>
      <button type="button" className="toggle-row" onClick={() => useStore.getState().setMemoireEnLigne(!enLigne)} aria-pressed={enLigne} disabled={!active}>
        <span className="toggle-text">
          <span className="label-sm">Partager la mémoire avec les modèles en ligne</span>
          <span className="caption muted">
            {enLigne
              ? 'Activé : Claude, GPT… (votre clé d’API) reçoivent vos souvenirs chez leur fournisseur, avec chaque message.'
              : 'Désactivé (par défaut) : les modèles en ligne ne voient pas votre mémoire et ne peuvent pas y écrire.'}
          </span>
        </span>
        <span className={`switch${enLigne && active ? ' is-on' : ''}`}>
          <i />
        </span>
      </button>
      <div className="field-row">
        <span className="caption muted">{n ? `${n} souvenir${n > 1 ? 's' : ''} : voir, modifier, exporter ou effacer.` : 'Aucun souvenir pour l’instant.'}</span>
        <span className="spacer" />
        <Button small icon={BookUser} onClick={ouvrir}>
          Ouvrir la mémoire
        </Button>
      </div>
    </section>
  )
}

/** Boîte à outils que l'IA se fabrique elle-même (install_tool) : liste et retrait. */
function ToolboxSection() {
  const tools = useToolbox()
  return (
    <section className="dialog-section">
      <span className="label">Boîte à outils de l'IA</span>
      <p className="caption muted">
        En mode Agent ou Recherche Internet, l'IA peut se fabriquer ses propres outils réutilisables : une commande du terminal
        (validée à chaque exécution, comme les autres actions) ou une recherche sur Internet. Ils restent d'une conversation à
        l'autre et s'ajoutent tout seuls quand vous lui demandez.
      </p>
      {tools.length === 0 ? (
        <p className="caption muted">
          Aucun outil pour l'instant. Demandez-lui d'en fabriquer un, par exemple « crée un outil qui me donne le cours d'une
          crypto » ou « fabrique un outil qui convertit une vidéo en MP3 ».
        </p>
      ) : (
        tools.map((t) => (
          <div className="field-row" key={t.name}>
            <span className="toggle-text">
              <span className="label-sm">
                {t.name} <span className="caption muted">· {t.kind === 'command' ? 'terminal' : t.web === 'fetch' ? 'page web' : 'recherche web'}</span>
              </span>
              <span className="caption muted">{t.description}</span>
              <span className="caption muted mono-sm ellipsis">{t.template}</span>
            </span>
            <Button
              small
              variant="ghost"
              icon={Trash}
              onClick={() => {
                removeToolByName(t.name)
                toast(`Outil « ${t.name} » retiré`, 'success')
              }}
            >
              Retirer
            </Button>
          </div>
        ))
      )}
    </section>
  )
}
