// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { useEffect, useState } from 'react'
import {
  AppWindow, ArrowDownUp, ArrowLeft, BookmarkCheck, BookmarkPlus, BookmarkX, Calculator, Camera, Check, ChevronDown, Circle, CircleCheck, CloudSun, Code, Compass, Cpu, Download, Eye, FileDiff, FilePen, FileSearch, FileText, FlaskConical, FolderInput, FolderOpen, Globe, Keyboard, ListChecks, LoaderCircle, MousePointerClick, Package, ScanEye, Search, ShieldCheck, ShieldOff, Smartphone, Terminal, Trash2, Wrench, X,
  type LucideIcon,
} from 'lucide-react'
import { useStore, type Attachment, type Message, type ToolCall } from '../store'
import { decideTool, HELD_TOOL } from '../chat'
import { previewCustom, toolboxTools } from '../lib/toolbox'
import { LAB_LABELS, labAction, type LabId } from '../lib/lab'
import { useLabScreen } from '../lib/labScreen'
import { usePanneauNavigateur } from '../lib/navigateurPanneau'
import { supprimeSurTelephone } from '../lib/agent'
import { donneeSensible, estOutilMemoire } from '../lib/memoire'
import { diffEdition } from '../lib/edition'
import { avancementPlan, etapesDe } from '../lib/plan'

/** Corps de la carte « Plan » : barre de progression en dégradé aurore, puis les étapes (faite, en cours, à faire). */
function PlanCorps({ args }: { args: Record<string, unknown> }) {
  const etapes = etapesDe(args)
  if (!etapes.length) return null
  const faites = etapes.filter((e) => e.etat === 'faite').length
  return (
    <div className="plan-corps">
      <div className="plan-barre" role="progressbar" aria-valuemin={0} aria-valuemax={etapes.length} aria-valuenow={faites} aria-label="Avancement du plan">
        <span style={{ width: `${Math.round((faites / etapes.length) * 100)}%` }} />
      </div>
      <ol className="plan-etapes">
        {etapes.map((e, i) => (
          <li key={i} className={`plan-etape is-${e.etat}`}>
            {e.etat === 'faite' ? <CircleCheck size={15} strokeWidth={1.9} /> : e.etat === 'en_cours' ? <LoaderCircle size={15} strokeWidth={1.9} /> : <Circle size={15} strokeWidth={1.6} />}
            <span>{e.texte}</span>
            {e.etat === 'en_cours' && <span className="plan-encours">en cours</span>}
          </li>
        ))}
      </ol>
    </div>
  )
}
import { Button } from './ui'
import { CarteMemoire } from './MemoireCarte'

const META: Record<string, { label: string; icon: LucideIcon; detail: (a: Record<string, unknown>) => string }> = {
  set_working_dir: { label: 'Changer de dossier', icon: FolderInput, detail: (a) => String(a.path ?? '') },
  system_info: { label: 'Analyser la machine', icon: Cpu, detail: () => 'RAM, GPU, modèles adaptés' },
  install_model: { label: 'Installer un modèle', icon: Download, detail: (a) => String(a.name ?? '') },
  web_search: { label: 'Recherche web', icon: Search, detail: (a) => String(a.query ?? '') },
  web_fetch: { label: 'Lire une page', icon: Globe, detail: (a) => `${a.vue === 'technique' ? 'Fiche technique · ' : a.vue === 'source' ? 'Code source · ' : ''}${String(a.url ?? '')}` },
  web_view: { label: 'Voir la page', icon: ScanEye, detail: (a) => `${String(a.url ?? '')}${Number(a.defiler) > 0 ? ` · écran ${Math.round(Number(a.defiler)) + 1}` : ''}` },
  // Navigateur que l'IA pilote (agent/navigation.ts) : panneau « Navigateur » en direct
  browser_open: { label: 'Navigateur · ouvrir', icon: Compass, detail: (a) => String(a.url ?? '') },
  browser_click: { label: 'Navigateur · cliquer', icon: MousePointerClick, detail: (a) => [numeroDe(a), a.text ? `« ${String(a.text)} »` : ''].filter(Boolean).join(' ') },
  browser_type: {
    label: 'Navigateur · taper',
    icon: Keyboard,
    detail: (a) => `« ${String(a.text ?? '')} »${numeroDe(a) ? ` dans ${numeroDe(a)}` : ''}${a.enter === true || a.enter === 'true' ? ' + Entrée' : ''}`,
  },
  browser_key: { label: 'Navigateur · touche', icon: Keyboard, detail: (a) => String(a.key ?? '') },
  browser_scroll: {
    label: 'Navigateur · défiler',
    icon: ArrowDownUp,
    detail: (a) => `${a.direction === 'up' ? 'vers le haut' : 'vers le bas'}${Number(a.screens) > 1 ? ` · ${Math.round(Number(a.screens))} écrans` : ''}`,
  },
  browser_back: { label: 'Navigateur · retour', icon: ArrowLeft, detail: () => 'page précédente' },
  browser_read: { label: 'Navigateur · relire', icon: ScanEye, detail: () => 'l’écran de l’onglet' },
  weather: { label: 'Météo', icon: CloudSun, detail: (a) => String(a.location ?? '') || useStore.getState().userCity || 'votre ville' },
  run_command: { label: 'Commande', icon: Terminal, detail: (a) => String(a.command ?? '') },
  list_dir: { label: 'Lister un dossier', icon: FolderOpen, detail: (a) => String(a.path ?? '.') },
  read_file: { label: 'Lire un fichier', icon: FileText, detail: (a) => String(a.path ?? '') },
  grep: { label: 'Chercher dans le code', icon: Search, detail: (a) => [String(a.pattern ?? ''), a.glob ? `· ${String(a.glob)}` : '', a.path ? `· ${String(a.path)}` : ''].filter(Boolean).join(' ') },
  glob: { label: 'Chercher des fichiers', icon: FileSearch, detail: (a) => [String(a.pattern ?? ''), a.path ? `· ${String(a.path)}` : ''].filter(Boolean).join(' ') },
  plan: { label: 'Plan', icon: ListChecks, detail: (a) => avancementPlan(a) || 'liste des étapes' },
  write_file: { label: 'Écrire un fichier', icon: FilePen, detail: (a) => String(a.path ?? '') },
  edit_file: { label: 'Modifier un fichier', icon: FileDiff, detail: (a) => String(a.path ?? '') },
  open: { label: 'Ouvrir', icon: AppWindow, detail: (a) => String(a.target ?? '') },
  screenshot: { label: "Capture d'écran", icon: Camera, detail: () => 'écran principal' },
  applescript: { label: 'AppleScript', icon: Code, detail: (a) => String(a.script ?? '').split('\n')[0] },
  lab_run: { label: 'Labo', icon: FlaskConical, detail: (a) => `${labName(a)} · ${String(a.command ?? '')}` },
  lab_write_file: { label: 'Labo · écrire', icon: FilePen, detail: (a) => `${labName(a)} · ${String(a.path ?? '')}` },
  lab_read_file: { label: 'Labo · lire', icon: FileText, detail: (a) => `${labName(a)} · ${String(a.path ?? '')}` },
  lab_edit_file: { label: 'Labo · modifier', icon: FileDiff, detail: (a) => `${labName(a)} · ${String(a.path ?? '')}` },
  lab_screenshot: { label: 'Labo · écran', icon: Camera, detail: (a) => (a.lab === 'android' ? 'téléphone virtuel' : a.lab === 'windows-vm' ? 'écran de Windows (VM)' : `écran virtuel ${labName(a)}`) },
  lab_copy_in: { label: 'Copier dans le labo', icon: FolderInput, detail: (a) => `${String(a.source ?? '')} → ${labName(a)}` },
  android_adb: { label: 'Téléphone virtuel', icon: Smartphone, detail: (a) => `adb ${String(a.args ?? a.command ?? '')}` },
  phone_run: { label: 'Mon téléphone', icon: Smartphone, detail: (a) => String(a.command ?? '').split('\n')[0] },
  phone_screen: { label: 'Mon téléphone · écran', icon: Camera, detail: () => 'capture et éléments affichés' },
  phone_file: {
    label: 'Mon téléphone · fichier',
    icon: Smartphone,
    detail: (a) =>
      a.action === 'to_phone' ? `${String(a.pc_path ?? '')} → ${String(a.path ?? '')}`
      : a.action === 'to_pc' ? `${String(a.path ?? '')} → ${String(a.pc_path || 'ordinateur')}`
      : `${a.action === 'write' ? 'écrire' : 'lire'} ${String(a.path ?? '')}`,
  },
  vpn: {
    label: 'VPN',
    icon: ShieldCheck,
    detail: (a) =>
      a.action === 'connect'
        ? `lancer · ${String(a.country || '') || 'pays le plus rapide'}`
        : ({ disconnect: 'arrêter', new_ip: 'nouvelle adresse IP', status: 'état', countries: 'pays disponibles' } as Record<string, string>)[String(a.action)] ?? String(a.action ?? ''),
  },
  build_exe: {
    label: 'Compiler un .exe',
    icon: Package,
    detail: (a) =>
      [EXE_LANG[String(a.language ?? '')] ?? String(a.language ?? ''), `${String(a.name || 'programme')}.exe`, String(a.arch || 'x64'), a.gui === true ? 'fenêtre' : '']
        .filter(Boolean)
        .join(' · '),
  },
  run_python: { label: 'Calculer', icon: Calculator, detail: (a) => resumeCode(String(a.code ?? '')) },
  install_tool: { label: 'Fabriquer un outil', icon: Wrench, detail: (a) => [String(a.name ?? ''), String(a.kind ?? '') === 'web' ? 'web' : a.kind ? 'terminal' : ''].filter(Boolean).join(' · ') },
  list_tools: { label: 'Boîte à outils', icon: Package, detail: () => 'outils installés' },
  remove_tool: { label: 'Retirer un outil', icon: Trash2, detail: (a) => String(a.name ?? '') },
  inspect_file: {
    label: 'Lire le fichier joint',
    icon: FileSearch,
    detail: (a) =>
      [String(a.path ?? '').split(/[\\/]/).pop() ?? '', a.entree ? String(a.entree) : '', VUES_JOINT[String(a.vue ?? '')] ?? '', a.chercher ? `« ${String(a.chercher)} »` : ''].filter(Boolean).join(' · '),
  },
  // Mémoire de l'utilisateur (carte dédiée : MemoireCarte.tsx ; libellés pour la vue d'ensemble)
  remember: { label: 'Retenir', icon: BookmarkPlus, detail: (a) => factAffichable(a) },
  forget: { label: 'Oublier', icon: BookmarkX, detail: (a) => String(a.match ?? (a.ref ? `[${String(a.ref)}]` : '')) },
  update_memory: { label: 'Corriger la mémoire', icon: BookmarkCheck, detail: (a) => factAffichable(a) },
}

/** browser_click / browser_type : « [12] », le numéro de l'élément dans la liste de la page. */
const numeroDe = (a: Record<string, unknown>) => (Number(a.element) > 0 ? `[${Math.round(Number(a.element))}]` : '')
/** Outils dont la capture est celle d'une page web (miniature, visionneuse). */
const estPage = (nom: string) => nom === 'web_view' || nom.startsWith('browser_')

const VUES_JOINT: Record<string, string> = { fiche: 'fiche', contenu: 'fichiers', texte: 'texte', classes: 'classes', chaines: 'textes du code', hex: 'octets' }

/** Souvenir proposé par le modèle ; une donnée sensible refusée n'est pas réaffichée (vue d'ensemble). */
const factAffichable = (a: Record<string, unknown>) => {
  const fact = String(a.fact ?? '')
  return donneeSensible(fact) && a.explicit !== true ? 'donnée sensible (non retenue)' : fact
}

const EXE_LANG: Record<string, string> = { c: 'C', cpp: 'C++', csharp: 'C#', go: 'Go', rust: 'Rust', python: 'Python' }

/** « Calculer » : la première ligne parlante du programme (pas les import), pour l'en-tête de la carte. */
function resumeCode(code: string): string {
  const lignes = code.split('\n').map((l) => l.trim()).filter((l) => l && !l.startsWith('#'))
  return (lignes.find((l) => !/^(?:import|from)\s/.test(l)) ?? lignes[0] ?? '').slice(0, 160)
}

/** Sortie de run_python (agent/calcul.ts) : le texte pour le modèle, et à part sa dernière ligne « [Python …, isolé…, 0,03 s] ». */
function decouperCalcul(output: string): { texte: string; pied: string } {
  const m = /\n*\[(Python [^\]\n]+)\]\s*$/.exec(output)
  return m ? { texte: output.slice(0, m.index).trimEnd(), pied: m[1].replace(/, /g, ' · ') } : { texte: output, pied: '' }
}

// ---------- Pages vues par l'IA (web_view) : capture en miniature, agrandie dans la visionneuse d'images

const hoteDe = (url: string) => {
  try {
    return new URL(url).hostname
  } catch {
    return ''
  }
}

/** Identifiant, dans la visionneuse d'images, de la capture d'une page vue (web_view). */
export const captureId = (callId: string) => `outil-page-${callId}`

/** Captures des pages vues par l'IA dans un message, comme des images de la conversation (visionneuse, barre du haut). */
export function pageCaptures(m: Message): Attachment[] {
  return (m.toolCalls ?? []).flatMap((c): Attachment[] =>
    estPage(c.name) && c.image
      ? [{
          id: captureId(c.id),
          kind: 'image',
          name: `${c.page?.titre || hoteDe(c.page?.url ?? String(c.args.url ?? '')) || 'Page web'} (capture)`,
          mime: 'image/jpeg',
          size: Math.round(((c.image.length - c.image.indexOf(',') - 1) * 3) / 4),
          dataUrl: c.image,
          width: 1280, // agent/navigateur.ts : LARGEUR × HAUTEUR
          height: 800,
        }]
      : [],
  )
}

/** Miniature cliquable de la capture, titre, adresse finale (ouvrable dans le navigateur de l'utilisateur) et écran vu. */
function PageVue({ call }: { call: ToolCall }) {
  const openPanel = useStore((s) => s.openPanel)
  const url = call.page?.url || String(call.args.url ?? '')
  const lien = /^https?:\/\//i.test(url)
  const ecran = /Écran (\d+) sur (\d+)/.exec(call.output ?? '')
  return (
    <div className="tool-page">
      <button type="button" className="tool-page-shot" onClick={() => openPanel({ type: 'image', id: captureId(call.id) })} title="Agrandir la capture" aria-label="Agrandir la capture de la page">
        <img src={call.image} alt={`Capture de la page ${call.page?.titre || url}`} loading="lazy" draggable={false} />
      </button>
      <div className="tool-page-info">
        <span className="tool-page-title ellipsis" title={call.page?.titre || undefined}>{call.page?.titre || hoteDe(url) || 'Page sans titre'}</span>
        {lien ? (
          <a className="tool-page-url mono-sm ellipsis" href={url} target="_blank" rel="noreferrer noopener" title={`Ouvrir ${url} dans votre navigateur`}>
            {url}
          </a>
        ) : (
          <span className="tool-page-url mono-sm ellipsis">{url}</span>
        )}
        {ecran && <span className="caption muted">Écran {ecran[1]} sur {ecran[2]} · vu par l’IA dans un navigateur isolé</span>}
      </div>
    </div>
  )
}

const isLabId = (x: string): x is LabId => x in LAB_LABELS
function labName(a: Record<string, unknown>) {
  const id = String(a.lab ?? 'linux')
  return isLabId(id) ? LAB_LABELS[id] : id
}

const STATUS: Record<ToolCall['status'], string> = {
  pending: 'À valider',
  running: 'En cours',
  done: 'Terminé',
  error: 'Erreur',
  denied: 'Refusé',
}

/** Libellé, icône et détail d'un outil, y compris ceux fabriqués par l'IA (aussi pour la vue d'ensemble, Deroule.tsx). */
export function toolMeta(name: string): { label: string; icon: LucideIcon; detail: (a: Record<string, unknown>) => string } {
  const custom = META[name] ? undefined : toolboxTools().find((t) => t.name === name)
  return META[name] ?? (custom ? { label: custom.name, icon: Wrench, detail: () => custom.description } : { label: name, icon: Code, detail: () => '' })
}

/** Carte d'un appel d'outil ; ceux de la mémoire ont la leur, discrète (« Retenu : … », Annuler). */
export function ToolCallView({ call, msgId }: { call: ToolCall; msgId: string }) {
  return estOutilMemoire(call.name) ? <CarteMemoire call={call} msgId={msgId} /> : <CarteOutil call={call} msgId={msgId} />
}

function CarteOutil({ call, msgId }: { call: ToolCall; msgId: string }) {
  const openPanel = useStore((s) => s.openPanel)
  // Outil fabriqué par l'IA (boîte à outils) : libellé = son nom, détail = sa description.
  const custom = META[call.name] ? undefined : toolboxTools().find((t) => t.name === call.name)
  const meta = META[call.name] ?? (custom ? { label: custom.name, icon: Wrench as LucideIcon, detail: () => custom.description } : { label: call.name, icon: Code, detail: () => '' })
  const path = String(call.args.path ?? '')
  // edit_file : le passage remplacé, en − / + (aperçu avant validation et carte dépliée)
  const edition = call.name === 'edit_file' || call.name === 'lab_edit_file'
  const viewable = call.status === 'done' && (call.name === 'write_file' || call.name === 'lab_write_file' || (edition && typeof call.contenuApres === 'string'))
  const waiting = call.status === 'pending' && call.needsApproval
  // « Calculer » : ouverte d'emblée, on voit le code exécuté puis son résultat
  const calcul = call.name === 'run_python'
  // Plan : la liste d'étapes s'affiche en clair sous l'en-tête (barre de progression, étapes cochées), toujours visible
  const estPlan = call.name === 'plan'
  const [open, setOpen] = useState(calcul)
  // Le modèle travaille sur un écran (machine Windows, capture, téléphone) : on l'affiche à côté du chat
  const screenLab = call.name === 'android_adb' ? 'android' : call.name.startsWith('lab_') ? String(call.args.lab ?? 'linux') : ''
  const showScreen = call.status === 'running' && (screenLab === 'windows-vm' || screenLab === 'android' || call.name === 'lab_screenshot')
  useEffect(() => {
    if (showScreen && isLabId(screenLab)) useLabScreen.getState().auto(screenLab)
  }, [showScreen, screenLab])
  // L'IA agit sur un site (browser_*) : son onglet s'affiche en direct à côté du chat
  const navigue = call.name.startsWith('browser_')
  const montrerNav = navigue && (call.status === 'running' || waiting)
  useEffect(() => {
    if (montrerNav) usePanneauNavigateur.getState().auto()
  }, [montrerNav])
  // Action sensible sur un site (achat, connexion, publication…) : seulement Refuser / Autoriser, jamais « Tout autoriser »
  const stricte = waiting && !!call.accord
  const preview =
    call.name === 'write_file' || call.name === 'lab_write_file' || call.name === 'phone_file'
      ? String(call.args.content ?? '')
      : call.name === 'applescript'
        ? String(call.args.script ?? '')
        : calcul
          ? String(call.args.code ?? '')
        : call.name === 'run_command' || call.name === 'lab_run' || call.name === 'phone_run'
          ? String(call.args.command ?? '')
          : custom?.kind === 'command'
            ? previewCustom(call.name, call.args) ?? ''
            : ''
  const previewLines = preview.split('\n')

  return (
    <div id={`outil-${call.id}`} className={`tool is-${call.status}${waiting ? ' is-waiting' : ''}`}>
      <button type="button" className="tool-head" onClick={() => setOpen((v) => !v)} aria-expanded={open} disabled={waiting}>
        <span className="tool-icon">
          <meta.icon size={14} strokeWidth={1.7} />
        </span>
        <span className="tool-label">{meta.label}</span>
        <span className="tool-detail mono-sm ellipsis">{meta.detail(call.args)}</span>
        <span className={`tool-status st-${call.status}`}>
          {call.status === 'running' && <LoaderCircle size={12} />}
          {call.status === 'done' && <Check size={12} strokeWidth={2.2} />}
          {(call.status === 'error' || call.status === 'denied') && <X size={12} strokeWidth={2.2} />}
          {call.output === HELD_TOOL ? 'Mis de côté' : STATUS[call.status]}
        </span>
        {!waiting && !estPlan && (call.output || calcul) && <ChevronDown size={13} className={`chev${open ? ' is-open' : ''}`} />}
      </button>
      {estPlan && call.status === 'done' && <PlanCorps args={call.args} />}
      {viewable && (
        <div className="tool-links">
          <Button small variant="ghost" icon={/\.(html?|svg)$/i.test(path) ? Eye : FileText} onClick={() => openPanel({ type: 'code', key: `${msgId}:tool:${call.id}` })}>
            {/\.(html?|svg)$/i.test(path) ? 'Aperçu' : 'Voir le fichier'}
          </Button>
        </div>
      )}
      {navigue && !waiting && call.status !== 'running' && (
        <div className="tool-links">
          <Button small variant="ghost" icon={Compass} onClick={() => usePanneauNavigateur.getState().show()} title="L’onglet de l’IA en direct ; vous pouvez y prendre la main">
            Voir le navigateur
          </Button>
        </div>
      )}
      {stricte && (
        <div className="tool-approve">
          <div className="tool-actions">
            <ShieldCheck size={14} className="danger" />
            <span className="caption secondary">
              Action sensible sur un site : le modèle veut {call.accord}. Vérifiez sur la capture (élément entouré en rouge) avant d’autoriser.
            </span>
            <span className="spacer" />
            <Button small variant="ghost" onClick={() => decideTool(call.id, 'deny')}>
              Refuser
            </Button>
            <Button small variant="primary" icon={Check} onClick={() => decideTool(call.id, 'allow')}>
              Autoriser
            </Button>
          </div>
        </div>
      )}
      {call.name === 'build_exe' && call.output?.startsWith('✓') && (
        <div className="tool-links">
          <Button small variant="ghost" icon={FolderOpen} onClick={() => void labAction('reveal', null, 'exe')} title="~/Lumen Labo/exe">
            Ouvrir le dossier des .exe
          </Button>
        </div>
      )}

      {waiting && !stricte && (
        <div className="tool-approve">
          {edition && <DiffVu call={call} max={30} />}
          {preview && (
            <pre className="tool-preview">
              {previewLines.slice(0, 14).join('\n')}
              {previewLines.length > 14 ? `\n… (${previewLines.length} lignes)` : ''}
            </pre>
          )}
          <div className="tool-actions">
            <ShieldCheck size={14} className="muted" />
            <span className="caption secondary">
              {call.name === 'lab_copy_in'
                ? 'Le modèle veut copier ces fichiers de votre ordinateur dans le labo isolé.'
                : calcul
                  ? 'Le modèle veut exécuter ce code Python. Sur cet ordinateur, il n’est pas isolé : il aurait accès à vos fichiers.'
                  : supprimeSurTelephone(call.name, call.args)
                    ? 'Le modèle veut supprimer ou effacer quelque chose sur votre téléphone, sans retour possible : lisez bien la commande.'
                    : call.name.startsWith('phone_')
                      ? 'Le modèle veut effectuer cette action sur votre téléphone.'
                      : 'Le modèle veut effectuer cette action sur votre ordinateur.'}
            </span>
            <span className="spacer" />
            <Button small variant="ghost" onClick={() => decideTool(call.id, 'deny')}>
              Refuser
            </Button>
            <Button small variant="secondary" onClick={() => decideTool(call.id, 'always')} title="Ne plus demander pour cet outil dans cette conversation">
              Toujours
            </Button>
            <Button
              small
              variant="secondary"
              icon={ShieldOff}
              onClick={() => decideTool(call.id, 'all')}
              title="Oui à tout : cette action et toutes les suivantes, dans toutes les conversations, s'exécutent sans demander (désactivable avec le bouton « Tout autoriser » sous la zone de saisie, ou dans Réglages)"
            >
              Tout autoriser
            </Button>
            <Button small variant="primary" icon={Check} onClick={() => decideTool(call.id, 'allow')}>
              Autoriser
            </Button>
          </div>
        </div>
      )}

      {estPage(call.name) && call.image ? <PageVue call={call} /> : call.image && <img className="tool-image" src={call.image} alt="Capture d'écran prise par l'agent" />}
      {edition && open && !waiting && (
        <div className="tool-calc">
          <DiffVu call={call} max={200} />
        </div>
      )}
      {calcul && open && !waiting ? <CalculVu call={call} /> : open && !estPlan && call.output && <SortieVue call={call} />}
    </div>
  )
}

/** Sortie de l'outil : en entier (sortieComplete) quand le modèle n'en a lu qu'une version raccourcie (agent/sortie.ts). */
function SortieVue({ call }: { call: ToolCall }) {
  if (!call.sortieComplete) return <pre className="tool-output">{call.output}</pre>
  return (
    <>
      <pre className="tool-output">{call.sortieComplete}</pre>
      <span className="tool-note caption muted" title={call.output}>
        L’IA en a lu une version raccourcie ({(call.output ?? '').length.toLocaleString('fr-FR')} caractères sur {call.sortieComplete.length.toLocaleString('fr-FR')}) : {call.name === 'web_fetch' ? 'un passage de la page, la suite à la demande' : 'début, fin et lignes d’erreur'}.
      </span>
    </>
  )
}

/** edit_file : avant / après du passage remplacé (lignes retirées en −, ajoutées en +, contexte commun). */
function DiffVu({ call, max }: { call: ToolCall; max: number }) {
  const lignes = diffEdition(String(call.args.old_string ?? ''), String(call.args.new_string ?? ''))
  const tout = call.args.replace_all === true || call.args.replace_all === 'true'
  return (
    <pre className="tool-preview tool-diff">
      {lignes.slice(0, max).map((l, i) => (
        <span key={i} className={l.type === '-' ? 'diff-del' : l.type === '+' ? 'diff-add' : l.type === '…' ? 'diff-skip' : 'diff-ctx'}>
          {l.type === '…' ? `… ${l.texte}` : `${l.type} ${l.texte}`}
          {'\n'}
        </span>
      ))}
      {lignes.length > max ? `… (${lignes.length - max} lignes de plus)\n` : ''}
      {tout && <span className="diff-skip">(toutes les occurrences)</span>}
    </pre>
  )
}

/** « Calculer » (run_python) : le programme exécuté, puis ce qu'il a imprimé, sa valeur et ses erreurs. */
function CalculVu({ call }: { call: ToolCall }) {
  const code = String(call.args.code ?? '').replace(/\s+$/, '')
  const sortie = call.output ? decouperCalcul(call.output) : null
  return (
    <div className="tool-calc">
      <span className="tool-calc-label">Code Python</span>
      <pre className="tool-preview">{code}</pre>
      {sortie && (
        <>
          <span className="tool-calc-label">
            Résultat
            <span className="spacer" />
            {sortie.pied && <span className="caption muted">{sortie.pied}</span>}
          </span>
          <pre className="tool-output">{sortie.texte}</pre>
        </>
      )}
    </div>
  )
}
