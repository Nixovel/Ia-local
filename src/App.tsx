// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { Suspense, useEffect } from 'react'
import { useStore, type State } from './store'
import { Sidebar } from './components/Sidebar'
import { Toasts } from './components/Toasts'
import { ChatView } from './views/ChatView'
import { Logo } from './components/ui'
import { fetchHardware, isLowMemory } from './lib/hardware'
import { preparerALOuverture } from './chat'
import { prechargerColoration } from './lib/highlight'
import { prechargerFormules } from './components/Formule'
import { paresseux, prechargerTout } from './components/paresseux'

// Vues et fenêtres rarement ouvertes : chargées à la demande (le démarrage ne lit que la discussion), puis en
// arrière-plan quelques secondes après le démarrage (prechargerTout) pour s'ouvrir aussitôt le moment venu
const ModelsView = paresseux(() => import('./views/ModelsView'), 'ModelsView')
const LibraryView = paresseux(() => import('./views/LibraryView'), 'LibraryView')
const VpnView = paresseux(() => import('./views/VpnView'), 'VpnView')
const ProjectsView = paresseux(() => import('./views/ProjectsView'), 'ProjectsView')
const MemoireView = paresseux(() => import('./views/MemoireView'), 'MemoireView')
const SettingsDialog = paresseux(() => import('./components/SettingsDialog'), 'SettingsDialog')
const Onboarding = paresseux(() => import('./components/Onboarding'), 'Onboarding')

/**
 * Il se passe quelque chose côté moteur : une réponse s'écrit, un modèle démarre ou se télécharge, ou Lumen ne répond
 * pas. L'état du moteur est alors relu toutes les 4 s ; sinon toutes les 12 s (rien ne change au repos).
 */
const actif = (s: State) =>
  s.runtime.connected !== true || Object.keys(s.streaming).length > 0 || Object.keys(s.pulls).length > 0 || !!s.runtime.etat?.demarrages.length

export default function App() {
  const hydrated = useStore((s) => s.hydrated)
  const view = useStore((s) => s.view)
  const sidebarOpen = useStore((s) => s.sidebarOpen)
  const settingsOpen = useStore((s) => s.settingsOpen)
  const showOnboarding = useStore((s) => s.onboardingOpen || (!s.onboarded && s.runtime.connected !== null))

  // Petites machines (≤ 6 Go) : contexte par défaut réduit pour que les modèles tiennent en mémoire.
  useEffect(() => {
    fetchHardware().then(
      (hw) => useStore.getState().setLowMemory(isLowMemory(hw)),
      () => {},
    )
  }, [])

  // Coloration du code et formules : chargées après le premier affichage, quand la page n'a rien d'autre à faire
  useEffect(() => {
    if (!hydrated) return
    prechargerColoration()
    prechargerFormules()
    prechargerTout(() => Object.keys(useStore.getState().streaming).length > 0)
  }, [hydrated])

  // Ouverture de Lumen : le moteur prépare le modèle choisi (chat.ts, preparerALOuverture). Une fois quand la page
  // devient visible pour la première fois (pas pendant une ouverture de session, fenêtre cachée), puis à chaque fois que
  // l'application de bureau ramène sa fenêtre (« lumen:ouverture »). La liste des modèles doit être connue.
  useEffect(() => {
    if (!hydrated) return
    let fait = false
    const essayer = () => {
      if (document.visibilityState !== 'visible') return
      const r = useStore.getState().runtime
      if (r.connected !== true || !r.models.length) return
      fait = true
      void preparerALOuverture()
    }
    const premiereFois = () => !fait && essayer()
    const desabonner = useStore.subscribe(premiereFois)
    document.addEventListener('visibilitychange', premiereFois)
    window.addEventListener('lumen:ouverture', essayer)
    premiereFois()
    return () => {
      desabonner()
      document.removeEventListener('visibilitychange', premiereFois)
      window.removeEventListener('lumen:ouverture', essayer)
    }
  }, [hydrated])

  // État du runtime : modèles chargés toutes les 4 s s'il se passe quelque chose, sinon toutes les 12 s ; liste complète
  // toutes les 30 s. Rien quand la page est cachée ; relu dès qu'elle revient, et au début d'une génération.
  useEffect(() => {
    if (!hydrated) return
    const { refreshRuntime } = useStore.getState()
    const tick = (full: boolean) => !document.hidden && void refreshRuntime(full)
    let dernier = Date.now()
    const a = setInterval(() => {
      if (Date.now() - dernier < (actif(useStore.getState()) ? 3900 : 11_900)) return
      dernier = Date.now()
      tick(false)
    }, 4000)
    const b = setInterval(() => tick(true), 30000)
    const onFocus = () => tick(true)
    const onVisible = () => !document.hidden && tick(false)
    // Une génération commence : l'état du moteur (démarrage, chargement) est suivi de près tout de suite
    const fin = useStore.subscribe((s, p) => {
      if (Object.keys(s.streaming).length > Object.keys(p.streaming).length) {
        dernier = Date.now()
        tick(false)
      }
    })
    window.addEventListener('focus', onFocus)
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      clearInterval(a)
      clearInterval(b)
      fin()
      window.removeEventListener('focus', onFocus)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [hydrated])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey
      const s = useStore.getState()
      if (mod && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        s.focusSearch()
      } else if (mod && e.shiftKey && e.key.toLowerCase() === 'o') {
        e.preventDefault()
        s.newChat()
      } else if (e.key === 'Escape' && s.panel && !s.settingsOpen && !(e.target as HTMLElement)?.closest('input, textarea, .popover')) {
        s.openPanel(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  if (!hydrated)
    return (
      <div className="boot">
        <Aurore />
        <Logo size={40} glow />
      </div>
    )

  return (
    <div className="app">
      <Aurore />
      {sidebarOpen && <Sidebar />}
      <main className="main">
        <Suspense fallback={null}>
          {view === 'models' ? <ModelsView /> : view === 'library' ? <LibraryView /> : view === 'vpn' ? <VpnView /> : view === 'projects' || view === 'project' ? <ProjectsView /> : view === 'memoire' ? <MemoireView /> : <ChatView />}
        </Suspense>
      </main>
      <Toasts />
      <Suspense fallback={null}>
        {settingsOpen && <SettingsDialog />}
        {showOnboarding && !settingsOpen && <Onboarding />}
      </Suspense>
    </div>
  )
}

/**
 * Fond « Aurore » : quatre nappes de couleur (teal, bleu, violet, rose) en dégradés radiaux qui dérivent lentement
 * derrière les îlots de verre, et un fin champ d'étoiles. Décoratif seulement (ignoré par les lecteurs d'écran), sans
 * flou de calque (coûteux) : les dégradés sont déjà doux. Immobile si l'utilisateur réduit les animations.
 */
function Aurore() {
  return (
    <div className="aurore" aria-hidden="true">
      <i className="nappe n1" />
      <i className="nappe n2" />
      <i className="nappe n3" />
      <i className="nappe n4" />
    </div>
  )
}
