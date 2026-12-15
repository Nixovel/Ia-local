// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Lumen mobile : jumelage, discussion en direct avec les modèles de l'ordinateur (réflexion repliable, photos),
 * assistant qui agit (recherche sur Internet par l'ordinateur, météo, itinéraires, appels, SMS, e-mails, rappels,
 * minuteurs, agenda, applis : voir outils.ts), historique (recherche), réponse régénérée ou question modifiée, lecture à voix haute, partage, consignes pour l'IA,
 * choix du modèle, mode mémoire, état de l'ordinateur. Aucun service tiers : le téléphone ne parle qu'à l'ordinateur.
 */
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { lienDeDemarrage, lireTexteImage, natif, ouvrir as ouvrirLien, parler, partager, plateforme, surChangementReseau, surLienRecu, taire, vibrer } from './lien'
import { lireDocument, regarderImage, texteDocuments, TYPES_DOCUMENTS, type Document } from './pieces'
import {
  agir,
  argumentsDe,
  consignesAssistant,
  estOutilPc,
  executer,
  type AppelOutil,
  joliMoment,
  outilsDe,
  outilsPour,
  rappels as lireRappels,
  reperes,
  supprimerRappel,
  titreEtape,
  type Action,
  type Etape,
  type MessageApi,
  type Rappel,
} from './outils'
import { Superviseur, besoinDeReperes, faitsUtiles } from './superviseur'
import { Connexion, ErreurRevoque, jumeler, lireLien, NOMS_VOIES, oublierPc, pcEnregistre, type EtatPc, type SystemePc, type Fin, type Joint, type ModeMemoire, type Modele, type ModeleACopier, type Pc, type Telechargement } from './pc'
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
import { Icone, joliNom, Logo, Markdown, quantDe, taille, texteParle, type NomIcone } from './texte'
import * as poche from './poche/local'
import { CATALOGUE, conseille, type ModeleCatalogue } from './poche/catalogue'
import { lancerBanc, QUESTIONS as QUESTIONS_BANC, type Resultat as ResultatBanc } from './poche/banc'
import type { Memoire } from './poche/moteur'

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

/** Résultats d'outils renvoyés au modèle : ceux des 2 dernières réponses qui en ont, coupés à 4 000 caractères. */
const OUTILS_GARDES = 2
/** Tours d'outils au plus pour une réponse (le dernier tour part sans outils : le modèle doit conclure). */
const MAX_TOURS = 8
/** Modes mémoire du moteur de l'ordinateur (mêmes textes que src/lib/moteurMemoire.ts de Lumen). */
const MODES_MEMOIRE_PC: Record<ModeMemoire, { nom: string; memoire: string; detail: string }> = {
  auto: {
    nom: 'Auto',
    memoire: '≈ 12 à 20 Go',
    detail:
      'Économe tant que le Mac manque de mémoire ; grandit jusqu’au mode rapide quand elle est vraiment libre, et la rend dès que d’autres applications en ont besoin, sans jamais faire échanger le Mac sur le disque. Sur PC (Windows, Linux), il reste économe.',
  },
  rapide: {
    nom: 'Rapide',
    memoire: '≈ 20 Go',
    detail: 'Garde beaucoup d’experts en mémoire : le plus rapide pour les modèles géants. À choisir quand rien d’autre de lourd ne tourne.',
  },
  econome: {
    nom: 'Économe',
    memoire: '≈ 12 à 14 Go',
    detail: 'Garde moins d’experts en mémoire et en relit davantage sur le SSD : un peu plus lent, de la place pour les autres applications.',
  },
}

/** Pour démarrer une discussion d'un toucher : question complète envoyée tout de suite, ou début à compléter. */
type Suggestion = { titre: string; texte: string; envoyer?: boolean }
const SUGGESTIONS_ASSISTANT: Suggestion[] = [
  { titre: 'Météo de demain', texte: 'Quel temps fera-t-il demain ?', envoyer: true },
  { titre: 'Actualité du jour', texte: 'Quelles sont les principales actualités aujourd’hui ?', envoyer: true },
  { titre: 'Me rappeler', texte: 'Rappelle-moi demain à 9 h de ' },
  { titre: 'Minuteur', texte: 'Lance un minuteur de 10 minutes pour ' },
  { titre: 'Itinéraire', texte: 'Montre-moi l’itinéraire à pied jusqu’à ' },
  { titre: 'Écrire un SMS', texte: 'Prépare un SMS pour dire que ' },
  { titre: 'Expliquer simplement', texte: 'Explique-moi simplement ' },
  { titre: 'Écrire du code', texte: 'Écris une fonction qui ' },
]
const SUGGESTIONS: Suggestion[] = [
  { titre: 'Écrire du code', texte: 'Écris une fonction qui ' },
  { titre: 'Rédiger un mail', texte: 'Rédige un mail poli pour ' },
  { titre: 'Résumer', texte: 'Résume en cinq points : ' },
  { titre: 'Expliquer simplement', texte: 'Explique-moi simplement ' },
  { titre: 'Traduire', texte: 'Traduis en anglais : ' },
  { titre: 'Trouver des idées', texte: 'Donne-moi dix idées pour ' },
]
/** Décor des cartes de l'accueil (direction « Aurore ») : icône et teinte de chaque suggestion. */
const DECOR_SUGGESTION: Record<string, [NomIcone, string]> = {
  'Météo de demain': ['meteo', 'teal'],
  'Actualité du jour': ['journal', 'bleu'],
  'Me rappeler': ['cloche', 'ambre'],
  Minuteur: ['minuteur', 'rose'],
  Itinéraire: ['navigation', 'teal'],
  'Écrire un SMS': ['message', 'bleu'],
  'Expliquer simplement': ['ampoule', 'ambre'],
  'Écrire du code': ['code', 'violet'],
  'Rédiger un mail': ['mail', 'bleu'],
  Résumer: ['page', 'teal'],
  Traduire: ['traduire', 'rose'],
  'Trouver des idées': ['ampoule', 'ambre'],
}

const peutVoir = (m?: Modele) => !!m?.capabilities?.includes('vision')
const peutReflechir = (m?: Modele) => !!m?.capabilities?.includes('thinking')
/** Consignes (system) d'une discussion : celles de l'assistant (outils, date, ville) puis celles de l'utilisateur. Le
 *  préchauffage de l'ordinateur les calcule pareil : son moteur reprend ensuite l'état « consignes lues ». */
const systemeDe = (avecOutils: boolean, ville: string, web: boolean, consignes: string, outils?: unknown[], avecDate = true, pc?: SystemePc | null) =>
  [avecOutils ? consignesAssistant(ville.trim(), web, outils, avecDate, pc) : '', consignes.trim()].filter(Boolean).join('\n\n')
/** L'ordinateur relié, si CE téléphone a la permission d'y agir (donnée sur le PC) et que le modèle tourne là-bas :
 *  son système (outils de l'ordinateur proposés au modèle). */
const pcPermis = (lien: Lien, local: boolean): SystemePc | null =>
  !local && lien.etat === 'joint' && lien.joint.etat.permissions?.pc === true && lien.joint.etat.systeme ? lien.joint.etat.systeme : null
/** Ce qu'on montre avant d'accepter une action sur l'ordinateur. */
function resumeActionPc(appel: AppelOutil): { titre: string; cible: string; contenu?: string } {
  const a = argumentsDe(appel)
  const s = (v: unknown) => (typeof v === 'string' ? v : v == null ? '' : JSON.stringify(v))
  switch (appel.function.name) {
    case 'run_command':
      return { titre: 'Lancer cette commande sur le PC', cible: s(a.command), contenu: a.cwd ? `dans ${s(a.cwd)}` : undefined }
    case 'write_file':
      return { titre: 'Créer ou remplacer ce fichier sur le PC', cible: s(a.path), contenu: s(a.content) }
    case 'edit_file':
      return { titre: 'Modifier ce fichier sur le PC', cible: s(a.path), contenu: `− ${s(a.old_string)}\n+ ${s(a.new_string)}` }
    case 'open':
      return { titre: 'Ouvrir sur l’écran du PC', cible: s(a.target) }
    case 'vpn':
      return { titre: 'VPN de Lumen sur le PC', cible: `${s(a.action)}${a.country ? ` · ${s(a.country)}` : ''}` }
    default:
      return { titre: `${appel.function.name} sur le PC`, cible: JSON.stringify(a).slice(0, 600) }
  }
}
const peutOutils = (m?: Modele) => !!m?.capabilities?.includes('tools')

const ICONE_OUTIL: Record<string, NomIcone> = {
  chercher_web: 'chercher',
  lire_page: 'page',
  meteo: 'meteo',
  itineraire: 'carte',
  appeler: 'telephone',
  envoyer_sms: 'message',
  ecrire_mail: 'mail',
  creer_rappel: 'cloche',
  minuteur: 'minuteur',
  ajouter_agenda: 'agenda',
  ouvrir_appli: 'appli',
  ouvrir_lien: 'lien',
  calculer: 'calcul',
  // sur l'ordinateur
  run_command: 'ordinateur',
  write_file: 'document',
  edit_file: 'document',
  read_file: 'document',
  list_dir: 'ordinateur',
  set_working_dir: 'ordinateur',
  open: 'ordinateur',
  vpn: 'lien',
}
const hote = (u: string) => {
  try {
    return new URL(u).hostname.replace(/^www\./, '')
  } catch {
    return u
  }
}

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
 * seulement (les plus anciennes sont signalées dans le texte : le moteur relit chaque photo à chaque tour), et les
 * outils (appels et résultats) des 2 dernières réponses qui en ont utilisé. Avec l'assistant, la date et l'heure
 * (« Repères ») passent au début du dernier message.
 */
function historique(
  messages: Message[],
  systeme: string,
  avecReperes: boolean,
  avecFaits = avecReperes,
  pieces: { vision: boolean; budgetDocs: number } = { vision: true, budgetDocs: 60_000 },
): MessageApi[] {
  let photos = 0
  let outils = 0
  const sortie: MessageApi[] = []
  let derniereDemande = ''
  for (const m of [...messages].reverse()) {
    if (m.role === 'assistant') {
      const texte = m.outils?.length ? (m.finale ?? m.contenu) : m.contenu
      if (texte) sortie.push({ role: 'assistant', content: texte })
      if (m.outils?.length && outils++ < OUTILS_GARDES)
        for (const t of [...m.outils].reverse()) sortie.push(t.role === 'tool' && t.content.length > 4000 ? { ...t, content: `${t.content.slice(0, 4000)}\n[…]` } : t)
      continue
    }
    if (!derniereDemande) derniereDemande = m.contenu
    // documents joints : leur texte ; images, pour un modèle qui ne voit pas : ce que l'appli en voit (pieces.ts)
    const docs = m.documents?.length ? texteDocuments(m.documents, pieces.budgetDocs) : ''
    const vues = m.vues ?? []
    if (!m.images?.length) sortie.push({ role: 'user', content: [m.contenu, docs].filter(Boolean).join('\n\n') })
    else if (!pieces.vision) sortie.push({ role: 'user', content: [m.contenu, docs, ...vues.map((v) => v.description)].filter(Boolean).join('\n\n') })
    else {
      const comptes = vues.map((v) => v.comptage).filter(Boolean)
      const texte = [m.contenu, docs, ...comptes].filter(Boolean).join('\n\n')
      if (photos++ < PHOTOS_GARDEES) sortie.push({ role: 'user', content: texte, images: m.images })
      else sortie.push({ role: 'user', content: `${texte}\n[photo envoyée plus haut dans la discussion]`.trim() })
    }
  }
  sortie.reverse()
  // avec les faits que l'appli calcule elle-même (dates citées, indices d'arnaque : superviseur.ts)
  const i = sortie.map((x) => x.role).lastIndexOf('user')
  if (i >= 0 && (avecReperes || avecFaits)) {
    const faits = avecFaits ? faitsUtiles(derniereDemande) : ''
    const avant = [avecReperes ? reperes() : '', faits].filter(Boolean).join('\n')
    if (avant) sortie[i] = { ...sortie[i], content: `${avant}\n\n${sortie[i].content}` }
  }
  return systeme.trim() ? [{ role: 'system', content: systeme.trim() }, ...sortie] : sortie
}

// ---------- jumelage

function Jumelage({ message, lienRecu, surPret, surSeul }: { message: string | null; lienRecu: string | null; surPret: (pc: Pc) => void; surSeul?: () => void }) {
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
        <span className="orbe-scene">
          <Logo taille={92} />
        </span>
        <h1>Lumen</h1>
        <p className="muet">{surSeul ? 'L’IA dans votre téléphone, et celle de votre ordinateur quand vous le reliez.' : 'Discutez depuis votre téléphone avec l’IA de votre ordinateur.'}</p>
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
      <button type="button" className="bouton principal grand" disabled={occupe || !lien.trim()} onClick={() => void relier(lien)}>
        {occupe ? <i className="tourne" /> : <Icone nom="ordinateur" taille={18} />}
        {occupe ? 'Connexion…' : 'Relier à l’ordinateur'}
      </button>
      <p className="note muet">
        <Icone nom="cadenas" taille={13} /> Aucun compte, aucun service tiers : le téléphone se connecte directement à votre ordinateur, en chiffré, et ne reconnaît que son
        certificat. Hors de chez vous, activez aussi « Accès depuis Internet » dans Lumen.
      </p>
      {surSeul ? (
        <>
          <button type="button" className="carte-action" onClick={surSeul}>
            <span className="tuile violet">
              <Icone nom="mobile" taille={18} />
            </span>
            <span className="action-texte">
              <b>Utiliser l’IA du téléphone</b>
              <small>sans ordinateur, hors ligne</small>
            </span>
            <Icone nom="droite" taille={16} />
          </button>
          <p className="note muet">
            Les petits modèles tournent dans le téléphone, hors ligne. Vous pourrez relier l’ordinateur plus tard (Réglages) : il donne accès à
            ses gros modèles et vous permet d’y copier des modèles pour le téléphone.
          </p>
        </>
      ) : null}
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

/** Ce que l'assistant a fait pour cette réponse : recherche (sources), lecture, météo, action préparée. */
function Etapes({ etapes }: { etapes: Etape[] }) {
  return (
    <div className="etapes-ia">
      {etapes.map((e) => (
        <div key={e.id} className={`etape-ia ${e.etat}`}>
          <div className="etape-ligne">
            <span className="etape-icone">{e.etat === 'encours' ? <i className="tourne" /> : <Icone nom={ICONE_OUTIL[e.outil] ?? 'outils'} taille={15} />}</span>
            <span className="etape-titre">{e.titre}</span>
            {e.etat === 'echec' ? <span className="etape-etat">échec</span> : e.detail && !e.action ? <span className="etape-etat">{e.detail}</span> : null}
          </div>
          {e.etat === 'echec' && e.detail ? <div className="etape-detail">{e.detail}</div> : null}
          {e.sources?.length ? (
            <div className="sources">
              {e.sources.map((x, i) => (
                <a key={i} href={x.url} className="source" target="_blank" rel="noreferrer">
                  <span>{x.titre}</span>
                  <small>{x.source ?? hote(x.url)}</small>
                </a>
              ))}
            </div>
          ) : null}
        </div>
      ))}
    </div>
  )
}

/** Le bouton d'une action préparée par l'assistant (rien ne part sans ce toucher), ou un rappel programmé (annulable). */
function BoutonAction({ etape, agir: surAgir }: { etape: Etape; agir: Actions['agir'] }) {
  const a = etape.action!
  const [actif, setActif] = useState(() => a.type !== 'rappel' || lireRappels().some((r) => r.id === a.id))
  if (a.type === 'rappel') {
    const minuteur = etape.outil === 'minuteur'
    return (
      <div className={`action-ia rappel${actif ? '' : ' annule'}`}>
        <Icone nom={minuteur ? 'minuteur' : 'cloche'} taille={18} />
        <span className="action-texte">
          <b>{actif ? a.libelle : a.quand < Date.now() ? 'Passé' : 'Annulé'}</b>
          <small>{minuteur ? etape.titre : etape.titre.replace(/^Rappel : /, '')}</small>
        </span>
        {actif && a.quand > Date.now() ? (
          <button type="button" className="lien" onClick={() => (surAgir(a), setActif(false))}>
            Annuler
          </button>
        ) : null}
      </div>
    )
  }
  const icone: NomIcone = a.type === 'lien' ? a.icone : a.type === 'appli' ? 'appli' : a.type === 'fichier' ? 'document' : 'agenda'
  return (
    <button type="button" className="action-ia" onClick={() => surAgir(a)}>
      <Icone nom={icone} taille={18} />
      <span className="action-texte">
        <b>{a.libelle}</b>
        {etape.detail ? <small>{etape.detail}</small> : null}
      </span>
      <Icone nom="droite" taille={16} />
    </button>
  )
}

type Actions = {
  agir: (a: Action) => void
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
        {m.documents?.length ? (
          <div className="msg-documents">
            {m.documents.map((doc, i) => (
              <span key={i} className="puce document-joint">
                <Icone nom="document" taille={13} />
                {doc.nom}
                {doc.pages ? ` · ${doc.pages} p.` : ''}
              </span>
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
  const vide = !m.contenu && !m.reflexion && !m.etapes?.some((e) => e.etat === 'encours')
  const boutons = m.etapes?.filter((e) => e.action) ?? []
  return (
    <div className="msg ia">
      {m.reflexion ? <Reflexion texte={m.reflexion} enCours={enCours} aContenu={!!m.contenu || !!m.etapes?.length} /> : null}
      {m.etapes?.length ? <Etapes etapes={m.etapes} /> : null}
      {vide && enCours ? (
        <div className="attente">
          <i />
          <i />
          <i />
          {m.attente ? <span className="attente-texte">{m.attente}</span> : null}
        </div>
      ) : null}
      {m.contenu ? (
        <div className={`markdown${enCours ? ' ecrit' : ''}`}>
          <Markdown texte={m.contenu} />
        </div>
      ) : null}
      {boutons.length ? (
        <div className="actions-ia">
          {boutons.map((e) => (
            <BoutonAction key={e.id} etape={e} agir={actions.agir} />
          ))}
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

function Feuille({ titre, sousTitre, surFermer, children }: { titre: string; sousTitre?: string; surFermer: () => void; children: ReactNode }) {
  return (
    <div className="voile" onClick={surFermer}>
      <div className="feuille" role="dialog" aria-label={titre} onClick={(e) => e.stopPropagation()}>
        <div className="feuille-tete">
          <div className="feuille-titres">
            <h2>{titre}</h2>
            {sousTitre ? <p>{sousTitre}</p> : null}
          </div>
          <button type="button" className="icone fermer" onClick={surFermer} aria-label="Fermer">
            <Icone nom="fermer" />
          </button>
        </div>
        <div className="feuille-corps">{children}</div>
      </div>
    </div>
  )
}

// ---------- appli

/** seul : aucun ordinateur relié, l'IA du téléphone répond seule */
type Lien = { etat: 'recherche' } | { etat: 'joint'; joint: Joint } | { etat: 'injoignable'; message: string } | { etat: 'seul' }
type Vue = 'tiroir' | 'modeles' | 'reglages' | 'images' | 'banc' | null

/** Sans ordinateur (modèle du téléphone, PC injoignable) : la recherche sur Internet n'est pas possible. */
const SANS_PC = {
  rechercheWeb: async () => {
    throw new Error("Ordinateur injoignable : la recherche sur Internet passe par lui. Réponds sans, ou dis-le à l'utilisateur.")
  },
  pageWeb: async () => {
    throw new Error("Ordinateur injoignable : la lecture des pages passe par lui.")
  },
}

export function App() {
  const [phase, setPhase] = useState<'demarrage' | 'jumelage' | 'pret'>('demarrage')
  const [messageJumelage, setMessageJumelage] = useState<string | null>(null)
  const [lienRecu, setLienRecu] = useState<string | null>(null)
  const connexion = useRef<Connexion | null>(null)
  const [lien, setLien] = useState<Lien>({ etat: 'recherche' })
  const [modeles, setModeles] = useState<Modele[]>([])
  // IA du téléphone (moteur de poche) : modèles posés dans le téléphone, mémoire, mode, banc d'essai
  const [locaux, setLocaux] = useState<Modele[]>([])
  const [memTel, setMemTel] = useState<Memoire | null>(null)
  // Android : modèles de l'ordinateur à copier dans le téléphone, et la copie en cours (import ou depuis l'ordinateur)
  const [aCopier, setACopier] = useState<ModeleACopier[]>([])
  const [copie, setCopie] = useState<poche.Copie | null>(null)
  const [pocheEconome, setPocheEconome] = useState(pref.lire('poche.econome') === 'oui')
  // mémoire des experts d'un modèle à experts trop gros pour la mémoire du téléphone (Go ; 0 : automatique)
  const [pocheExperts, setPocheExperts] = useState(() => {
    const go = Number(pref.lire('poche.experts') ?? 0) || 0
    poche.reglerExperts(go)
    return go
  })
  const [banc, setBanc] = useState<{ modele: string; resultats: ResultatBanc[]; enCours: boolean; erreur?: string; charge?: string } | null>(null)
  const bancCtl = useRef<AbortController | null>(null)
  const [modele, setModele] = useState(pref.lire('modele') ?? '')
  const [reflechirPc, setReflechirPc] = useState(pref.lire('reflechir') !== 'non')
  // modèles du téléphone : sans réflexion par défaut (un petit modèle s'y perd et n'arrive pas à la réponse)
  const [reflechirTel, setReflechirTel] = useState(pref.lire('reflechir.telephone') === 'oui')
  const reflechir = poche.estLocal(modele) ? reflechirTel : reflechirPc
  const [consignes, setConsignes] = useState(pref.lire('consignes') ?? '')
  const [assistant, setAssistant] = useState(pref.lire('assistant') !== 'non')
  const [ville, setVille] = useState(pref.lire('ville') ?? '')
  const [listeRappels, setListeRappels] = useState<Rappel[]>([])
  const [liste, setListe] = useState<Resume[]>([])
  const [recherche, setRecherche] = useState('')
  const [courante, setCourante] = useState<Discussion | null>(null)
  const [enCours, setEnCours] = useState<{ ctl: AbortController; id: string } | null>(null)
  /** Action sur l'ordinateur qui attend « Accepter » ou « Refuser » (agent du PC, depuis ce téléphone). */
  const [approbation, setApprobation] = useState<{ appel: AppelOutil; repondre: (oui: boolean, tout?: boolean) => void } | null>(null)
  /** Dossier de travail sur l'ordinateur, par discussion (le modèle y reprend là où il en était). */
  const dossiersPc = useRef(new Map<string, string>())
  /** Envoi de fichiers à l'ordinateur en cours (progression affichée). */
  const [envoiPc, setEnvoiPc] = useState<{ nom: string; pourcent: number; ctl: AbortController } | null>(null)
  const envoiPcRef = useRef<HTMLInputElement>(null)
  const [vue, setVue] = useState<Vue>(null)
  const [brouillon, setBrouillon] = useState('')
  const [images, setImages] = useState<string[]>([])
  const [documents, setDocuments] = useState<Document[]>([])
  const [avis, setAvis] = useState<string | null>(null)
  const [memoire, setMemoire] = useState<ModeMemoire | null>(null)
  const [telechargements, setTelechargements] = useState<Telechargement[]>([])
  const [confirmer, setConfirmer] = useState<string | null>(null)
  const [lecture, setLecture] = useState<string | null>(null)
  const filRef = useRef<HTMLDivElement>(null)
  const enBas = useRef(true)
  const photoRef = useRef<HTMLInputElement>(null)
  const galerieRef = useRef<HTMLInputElement>(null)
  const documentRef = useRef<HTMLInputElement>(null)
  const saisieRef = useRef<HTMLTextAreaElement>(null)

  const prevenir = useCallback((t: string) => {
    setAvis(t)
    setTimeout(() => setAvis((x) => (x === t ? null : x)), 2600)
  }, [])

  // Fichiers de tout type (photos, vidéos, APK, archives…) envoyés à l'ordinateur : rangés dans Téléchargements\Lumen
  // là-bas (jamais ouverts). Leur chemin est ajouté au message en cours : on peut enchaîner (« installe-le sur le PC »).
  const envoyerAuPc = async (liste: FileList | null) => {
    const c = connexion.current
    const fichiers = [...(liste ?? [])]
    if (!fichiers.length) return
    if (!c || lien.etat !== 'joint') return prevenir('Ordinateur injoignable : reliez-le pour lui envoyer des fichiers.')
    const ctl = new AbortController()
    const chemins: string[] = []
    try {
      for (const f of fichiers) {
        setEnvoiPc({ nom: f.name, pourcent: 0, ctl })
        chemins.push(await c.envoyerFichier(f, (n, t) => setEnvoiPc({ nom: f.name, pourcent: t ? Math.floor((n / t) * 100) : 100, ctl }), ctl.signal))
      }
      void vibrer('succes')
      prevenir(chemins.length > 1 ? `${chemins.length} fichiers envoyés au PC` : 'Fichier envoyé au PC')
    } catch (e) {
      prevenir(ctl.signal.aborted ? 'Envoi annulé' : `Envoi impossible : ${(e as Error).message}`)
    } finally {
      setEnvoiPc(null)
      if (chemins.length)
        setBrouillon((b) => `${b.trim() ? `${b.trimEnd()}\n` : ''}${chemins.length > 1 ? `Fichiers envoyés sur le PC :\n${chemins.join('\n')}` : `Fichier envoyé sur le PC : ${chemins[0]}`}\n`)
    }
  }

  const relireListe = useCallback(async () => setListe(await lireResumes().catch(() => [])), [])

  const revoque = useCallback(async () => {
    connexion.current = null
    await oublierPc()
    setMessageJumelage(MESSAGE_REVOQUE)
    setLienRecu(null)
    setPhase('jumelage')
  }, [])

  // ---- démarrage : PC jumelé ? lien de jumelage qui a ouvert l'appli ?
  // Un code ne sert qu'une fois, et un même lien revient souvent : au démarrage puis par l'événement, et surtout
  // quand Android a fermé l'appli pour libérer de la mémoire puis la relance avec le lien d'origine. Les liens déjà
  // reçus sont donc gardés (les 20 derniers) : sans cela, l'appli retenterait un jumelage périmé.
  const [liensVus] = useState(() => {
    try {
      return { current: new Set<string>(JSON.parse(pref.lire('liensVus') ?? '[]') as string[]) }
    } catch {
      return { current: new Set<string>() }
    }
  })
  useEffect(() => {
    // Lien vers l'ordinateur déjà jumelé (même certificat) : rien à refaire, on s'y connecte
    const memePc = (url: string, pc: Pc | null | undefined) => {
      const l = lireLien(url)
      return !!pc && typeof l !== 'string' && l.empreinte === pc.empreinte
    }
    const nouveauLien = (url: string | null) => {
      if (!url?.startsWith('lumen://') || liensVus.current.has(url)) return false
      liensVus.current.add(url)
      pref.ecrire('liensVus', JSON.stringify([...liensVus.current].slice(-20)))
      return true
    }
    void (async () => {
      const [pc, depart] = await Promise.all([pcEnregistre(), lienDeDemarrage().catch(() => null)])
      void relireListe()
      if (nouveauLien(depart) && !memePc(depart!, pc)) {
        setLienRecu(depart)
        setPhase('jumelage')
      } else if (pc) {
        connexion.current = new Connexion(pc)
        setPhase('pret')
      } else if (poche.disponible && pref.lire('seul') === 'oui') {
        setLien({ etat: 'seul' })
        setPhase('pret')
      } else setPhase('jumelage')
    })()
    return surLienRecu((url) => {
      if (!nouveauLien(url)) return
      if (memePc(url, connexion.current?.pc)) return prevenir(`Déjà relié à ${connexion.current?.pc.nom ?? 'cet ordinateur'}`)
      setLienRecu(url)
      setMessageJumelage(null)
      setPhase('jumelage')
    })
  }, [relireListe, liensVus, prevenir])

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
    // sans ordinateur relié : rien à chercher, l'IA du téléphone répond seule
    if (!connexion.current) return setLien({ etat: 'seul' })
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

  // Réseau du téléphone changé (Wi-Fi de la maison quitté pour la 4G, ou retour à la maison) : l'adresse utilisée ne
  // vaut peut-être plus rien. L'ordinateur est recherché tout de suite sur toutes ses adresses, avant le prochain
  // message (sinon, le premier message attendrait 8 s une adresse morte avant de la changer)
  useEffect(
    () =>
      surChangementReseau(() => {
        const c = connexion.current
        if (!c) return
        c.reseauChange()
        void rafraichir()
      }),
    [rafraichir],
  )

  // Modèle par défaut : celui qui est déjà chargé (rien à recharger), sinon le dernier choisi, sinon le plus léger
  const charges = lien.etat === 'joint' ? lien.joint.etat.charges : []
  useEffect(() => {
    if (!modeles.length || poche.estLocal(modele) || modeles.some((m) => m.name === modele)) return
    const charge = modeles.find((m) => charges.some((c) => c.name === m.name))
    const choix = charge ?? [...modeles].sort((a, b) => a.size - b.size)[0]
    setModele(choix.name)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modeles])

  const infoModele = [...locaux, ...modeles].find((m) => m.name === modele)

  // Préchauffage : le modèle de l'ordinateur choisi se charge dès que l'appli est reliée (ou qu'on le choisit), et lit
  // déjà les consignes et les outils du premier message (calculés comme dans generer) : pour un gros modèle, des
  // dizaines de secondes de moins à attendre. Une fois par modèle et par consignes, et par tranche de 10 min ; un
  // court délai pour ne pas préchauffer à chaque lettre tapée dans les Réglages.
  const prechauffes = useRef(new Map<string, number>())
  useEffect(() => {
    const c = connexion.current
    if (!c || lien.etat !== 'joint' || !modele || poche.estLocal(modele)) return
    const info = modeles.find((m) => m.name === modele)
    if (!info) return
    const avecOutils = assistant && peutOutils(info)
    const web = avecOutils && lien.joint.etat.web === true
    const pc = avecOutils ? pcPermis(lien, false) : null
    const systeme = systemeDe(avecOutils, ville, web, consignes, undefined, avecOutils, pc).trim()
    const prefixe = {
      messages: systeme ? [{ role: 'system', content: systeme }] : [],
      ...(avecOutils ? { tools: outilsDe(web, pc) } : {}),
      ...(peutReflechir(info) ? { think: reflechir ? 'medium' : false } : {}),
    }
    const cle = `${modele}\n${JSON.stringify(prefixe)}`
    if (Date.now() - (prechauffes.current.get(cle) ?? 0) < 10 * 60_000) return
    const t = setTimeout(() => {
      prechauffes.current.set(cle, Date.now())
      void c.prechauffer(modele, prefixe).catch(() => undefined)
    }, 1500)
    return () => clearTimeout(t)
  }, [modele, modeles, lien, assistant, ville, consignes, reflechir])

  const lireLocaux = useCallback(async () => {
    if (!poche.disponible) return
    try {
      const r = await poche.modelesLocaux()
      setLocaux(r.modeles)
      setMemTel(r.memoire)
    } catch {
      /* module absent : rien */
    }
  }, [])
  useEffect(() => {
    if (phase === 'pret') void lireLocaux()
  }, [phase, lireLocaux])
  // sans ordinateur : un modèle du téléphone (le plus petit) si aucun n'est choisi
  useEffect(() => {
    if (connexion.current || !locaux.length || locaux.some((m) => m.name === modele)) return
    setModele([...locaux].sort((a, b) => a.size - b.size)[0].name)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [locaux])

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

  // ---- liens des réponses et des sources : navigateur du téléphone (jamais dans l'appli)
  useEffect(() => {
    if (!natif) return
    const clic = (e: MouseEvent) => {
      const a = (e.target as HTMLElement | null)?.closest?.('a[href]') as HTMLAnchorElement | null
      if (!a || !/^https?:/i.test(a.href)) return
      e.preventDefault()
      void ouvrirLien(a.href)
    }
    document.addEventListener('click', clic)
    return () => document.removeEventListener('click', clic)
  }, [])

  useEffect(() => {
    if (vue === 'reglages') setListeRappels(lireRappels())
  }, [vue])

  // ---- glisser depuis le bord gauche : ouvre la liste des discussions
  const glisse = useRef<{ x: number; y: number } | null>(null)

  /** Texte écrit sur une image, pour un modèle qui ne voit pas : lecture du système (iPhone), sinon le modèle de
   *  l'ordinateur qui voit (Android, ordinateur relié) ; null : rien pour lire. */
  const lireTexte = async (b64: string) => {
    const lignes = await lireTexteImage(b64).catch(() => null)
    if (lignes) return lignes
    const c = connexion.current
    const voyant = lien.etat === 'joint' ? modeles.find((m) => peutVoir(m)) : undefined
    if (!c || !voyant) return null
    let t = ''
    const ctl = new AbortController()
    const minuterie = setTimeout(() => ctl.abort(), 90_000)
    try {
      await c.discuter(
        {
          model: voyant.name,
          think: false,
          options: { temperature: 0 },
          messages: [{ role: 'user', content: 'Recopie mot pour mot tout le texte écrit sur cette image, ligne par ligne, sans rien ajouter. S’il n’y a aucun texte, réponds seulement : (aucun texte)', images: [b64] }],
        },
        (m) => {
          if (m.content) t += m.content
        },
        ctl.signal,
      )
    } catch {
      return null
    } finally {
      clearTimeout(minuterie)
    }
    return /\(aucun texte\)/i.test(t) ? '' : t.trim()
  }

  // ---- réponse du modèle (nouvelle question, réponse régénérée)
  const generer = async (base: Discussion) => {
    const c = connexion.current
    const local = poche.estLocal(modele)
    if ((!c && !local) || !modele) return
    const reponse: Message = { id: nouvelId(), role: 'assistant', contenu: '', date: Date.now() }
    let d: Discussion = { ...base, modele, maj: Date.now(), messages: [...base.messages, reponse] }
    setCourante(d)
    enBas.current = true
    void enregistrer(d)

    const ctl = new AbortController()
    setEnCours({ ctl, id: reponse.id })
    // Assistant : outils (si le modèle sait s'en servir), consignes, date et heure ; recherche web si Lumen la permet.
    // Modèle du téléphone : aides de l'appli (comme le banc) : seuls les outils que la demande réclame (d'après les trois
    // derniers messages de l'utilisateur), consignes à leur mesure, dates réparées, superviseur (une relance au plus).
    const avecOutils = assistant && peutOutils(infoModele)
    const web = avecOutils && lien.etat === 'joint' && lien.joint.etat.web === true
    const aides = local && avecOutils
    const demandes = base.messages.filter((m) => m.role === 'user').map((m) => m.contenu)
    const demande = demandes[demandes.length - 1] ?? ''
    // une image ou un document joint au dernier message : la réponse est dedans (pas de recherche web, pas de date)
    const derniere = [...base.messages].reverse().find((m) => m.role === 'user')
    const piece = !!(derniere?.images?.length || derniere?.documents?.length)
    // l'ordinateur, si ce téléphone a la permission d'y agir (modèle de l'ordinateur seulement)
    const pc = avecOutils ? pcPermis(lien, local) : null
    const outils = avecOutils ? (aides ? outilsPour(demandes.slice(-3).join('\n'), web, { piece }) : outilsDe(web, pc)) : null
    // aides : les repères (date, heure) seulement si la demande en a besoin : un petit modèle les récite sinon
    const avecDate = avecOutils && (!aides || besoinDeReperes(demande, outils ?? [], piece))
    const systeme = systemeDe(avecOutils, ville, web, consignes, aides ? (outils ?? []) : undefined, avecDate, pc)
    // images : ce que l'appli en voit (texte lu, formes), calculé une fois par image et gardé avec le message
    const vision = peutVoir(infoModele)
    if (base.messages.some((m) => m.role === 'user' && m.images?.length && m.vues?.length !== m.images.length)) {
      const messages: Message[] = []
      for (const m of base.messages) {
        if (m.role !== 'user' || !m.images?.length || m.vues?.length === m.images.length) {
          messages.push(m)
          continue
        }
        const vues: NonNullable<Message['vues']> = []
        for (const [k, b] of m.images.entries())
          vues.push(await regarderImage(b, k + 1, vision ? lireTexteImage : lireTexte).catch(() => ({ description: `[Image ${k + 1} illisible]`, comptage: '' })))
        messages.push({ ...m, vues })
      }
      base = { ...base, messages }
      d = { ...d, messages: [...messages, reponse] }
      setCourante(d)
      void enregistrer(d)
    }
    const hist = historique(base.messages, systeme, avecDate, aides, { vision, budgetDocs: local ? 7_000 : 60_000 })
    const think = peutReflechir(infoModele) ? { think: reflechir ? 'medium' : false } : {}

    // Morceaux accumulés, affichés au plus une fois par image (60 fois par seconde) ; vitesse estimée en direct.
    // « tour » : le texte du tour en cours (entre deux séries d'outils), ce que le modèle relira de lui-même.
    const tampon = { contenu: '', reflexion: '', tour: '', reflexionTour: '', morceaux: 0, debut: 0 }
    const pile: MessageApi[] = []
    const relances = new Set<MessageApi>() // messages du superviseur : relus par le modèle, jamais gardés
    let etapes: Etape[] = []
    let image = 0
    // l'ordinateur attend le moteur (modèle à charger, long prompt) : affiché à la place des trois points
    let attente = ''
    const surAttente = (a: { secondes: number; chargement: boolean }) => {
      const nom = connexion.current?.pc.nom ?? 'L’ordinateur'
      attente = a.chargement ? `${nom} charge le modèle… ${a.secondes} s` : `${nom} lit la demande… ${a.secondes} s`
      planifier()
    }
    // Affichage au plus une fois par image, et moins souvent pour une longue réponse (une image tous les 150 caractères
    // de plus d'1 ms, 100 ms au plus) : le dernier bloc, seul redessiné (texte.tsx), peut être un long code à recolorer.
    // image garde toujours l'image demandée : cancelAnimationFrame(image) l'annule, report compris.
    let dernierAffichage = 0
    const planifier = () => {
      if (image) return
      const tour = (t: number) => {
        if (t - dernierAffichage < Math.min(100, (tampon.contenu.length + tampon.reflexion.length) / 150)) {
          image = requestAnimationFrame(tour)
          return
        }
        dernierAffichage = t
        afficher()
      }
      image = requestAnimationFrame(tour)
    }
    const afficher = (fin?: Partial<Message>) => {
      image = 0
      const s = tampon.debut ? (performance.now() - tampon.debut) / 1000 : 0
      const v = s > 1 ? tampon.morceaux / s : undefined
      d = {
        ...d,
        maj: Date.now(),
        messages: d.messages.map((m) =>
          m.id === reponse.id
            ? {
                ...m,
                contenu: tampon.contenu,
                ...(tampon.reflexion ? { reflexion: tampon.reflexion } : {}),
                ...(etapes.length ? { etapes } : {}),
                ...(pile.length ? { outils: pile.filter((x) => !relances.has(x)), finale: tampon.tour } : {}),
                vitesse: v,
                attente: tampon.contenu || tampon.reflexion ? undefined : attente || undefined,
                ...fin,
              }
            : m,
        ),
      }
      setCourante(d)
    }
    const surMorceau = (morceau: { content?: string; thinking?: string }) => {
      tampon.debut ||= performance.now()
      tampon.morceaux++
      if (morceau.thinking) {
        tampon.reflexion += morceau.thinking
        tampon.reflexionTour += morceau.thinking
      }
      if (morceau.content) {
        tampon.contenu += morceau.content
        tampon.tour += morceau.content
      }
      planifier()
    }
    try {
      let stats: Fin = { appels: [] }
      // ce que l'utilisateur a donné, pièces jointes comprises : un numéro lu sur une affiche ou dans un PDF n'est pas inventé
      const paroles = base.messages
        .filter((m) => m.role === 'user')
        .map((m) => [m.contenu, ...(m.documents ?? []).map((x) => x.texte.slice(0, 20_000)), ...(m.vues ?? []).map((v) => v.description)].filter(Boolean).join('\n'))
        .join('\n')
      // superviseur (superviseur.ts, le même que le banc) : appels réparés d'après la partie de la demande qui les
      // réclame ; relances (appel refusé, action oubliée, réponse qui ne donne pas ce que la demande exige) ; action
      // simple préparée par l'appli si le modèle ne la fait toujours pas
      const vuesDerniere = ([...base.messages].reverse().find((m) => m.role === 'user')?.vues ?? []).map((v) => `${v.description}\n${v.comptage}`).join('\n')
      const superviseur = aides ? new Superviseur(demande, outils ?? [], new Date(), paroles, vuesDerniere) : null
      // un site ou une appli sur l'ordinateur : bien plus d'allers-retours (écrire, lancer, corriger) qu'une action
      const maxTours = pc ? 40 : MAX_TOURS
      // actions sur l'ordinateur : chacune acceptée ici, sauf « Tout accepter » (pour cette réponse seulement)
      let toutAccepte = false
      const approuver = (appel: AppelOutil) =>
        toutAccepte
          ? Promise.resolve(true)
          : new Promise<boolean>((resolve) => {
              const repondre = (oui: boolean, tout = false) => {
                ctl.signal.removeEventListener('abort', arret)
                setApprobation(null)
                if (oui && tout) toutAccepte = true
                resolve(oui)
              }
              const arret = () => repondre(false)
              if (ctl.signal.aborted) return resolve(false)
              ctl.signal.addEventListener('abort', arret)
              setApprobation({ appel, repondre })
              void vibrer('leger')
            })
      const pcCtx = pc && c ? { dossier: dossiersPc.current.get(base.id) ?? '', outil: c.outilPc.bind(c) } : undefined
      for (let tour = 0; tour < maxTours; tour++) {
        const dernier = tour === maxTours - 1
        const avant = tampon.contenu.length
        Object.assign(tampon, { tour: '', reflexionTour: '', morceaux: 0, debut: 0 })
        const corpsTour = { model: modele, messages: [...hist, ...pile], ...(outils?.length && !dernier ? { tools: outils } : {}), ...think }
        stats = local ? await poche.discuter(corpsTour, surMorceau, ctl.signal, { econome: pocheEconome }) : await c!.discuter(corpsTour, surMorceau, ctl.signal, surAttente)
        let aFaire = superviseur ? superviseur.reparer(stats.appels) : stats.appels
        const decision = superviseur && !aFaire.length && !dernier ? superviseur.apres(tampon.tour) : null
        if (decision && 'consigne' in decision) {
          cancelAnimationFrame(image)
          tampon.contenu = tampon.contenu.slice(0, avant) // la réponse ratée disparaît, la nouvelle la remplace
          const r1: MessageApi = { role: 'assistant', content: tampon.tour }
          const r2: MessageApi = { role: 'user', content: decision.consigne }
          pile.push(r1, r2)
          relances.add(r1).add(r2)
          afficher()
          continue
        }
        // toujours pas fait après la relance : l'appli prépare elle-même l'action simple que la demande décrit
        if (decision) {
          tampon.contenu = tampon.contenu.slice(0, avant)
          // ou la question qu'il fallait poser (« Quel est le numéro de ton frère ? »)
          if ('texte' in decision) {
            tampon.contenu += decision.texte
            tampon.tour = decision.texte
            break
          }
          aFaire = decision.appels
        }
        if (!aFaire.length || !outils?.length || dernier) break
        // Le modèle demande des outils : on les exécute (recherche par l'ordinateur, action préparée sur le téléphone),
        // puis on lui renvoie les résultats pour qu'il continue
        cancelAnimationFrame(image)
        const appels = aFaire.slice(0, 6)
        pile.push({ role: 'assistant', content: tampon.tour, ...(tampon.reflexionTour ? { thinking: tampon.reflexionTour } : {}), tool_calls: appels })
        for (const appel of appels) {
          const id = nouvelId()
          etapes = [...etapes, { id, outil: appel.function.name, titre: titreEtape(appel), etat: 'encours' }]
          afficher()
          const r = await executer(appel, { connexion: c ?? SANS_PC, ville: ville.trim(), signal: ctl.signal, paroles, demande, pc: pcCtx, approuver })
          if (pcCtx && estOutilPc(appel.function.name)) dossiersPc.current.set(base.id, pcCtx.dossier)
          superviseur?.noter(appel, r.etape.etat === 'echec' ? r.texte : null)
          etapes = etapes.map((e) => (e.id === id ? { ...r.etape, id } : e))
          pile.push({ role: 'tool', tool_name: appel.function.name, content: r.texte })
          afficher()
        }
        if (tampon.contenu.trim()) tampon.contenu = `${tampon.contenu.trimEnd()}\n\n`
      }
      cancelAnimationFrame(image)
      tampon.contenu = tampon.contenu.trim()
      afficher({ jetons: stats.jetons, duree: stats.duree, vitesse: undefined })
      void vibrer('succes')
      void rafraichir()
      // « Ouvre Spotify » : l'appli s'ouvre une fois la réponse finie (pas pendant : la réponse serait coupée)
      const auto = etapes.find((e) => e.action?.type === 'appli' && e.action.auto)?.action
      if (auto) setTimeout(() => void agir(auto).then((m) => m && prevenir(m)), 700)
    } catch (e) {
      cancelAnimationFrame(image)
      etapes = etapes.map((x) => (x.etat === 'encours' ? { ...x, etat: 'echec', detail: 'Arrêté' } : x))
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

  const envoyer = (impose?: string) => {
    const texte = (impose ?? brouillon).trim()
    if ((!connexion.current && !poche.estLocal(modele)) || enCours || (!texte && (impose !== undefined || (!images.length && !documents.length))) || !modele) return
    const maintenant = Date.now()
    const jointes = impose === undefined ? images : []
    const docs = impose === undefined ? documents : []
    const question: Message = { id: nouvelId(), role: 'user', contenu: texte, ...(jointes.length ? { images: jointes } : {}), ...(docs.length ? { documents: docs } : {}), date: maintenant }
    const base: Discussion = courante ?? { id: nouvelId(), titre: titreDe(texte || docs[0]?.nom || 'Image'), modele, cree: maintenant, maj: maintenant, messages: [] }
    setBrouillon('')
    if (impose === undefined) {
      setImages([])
      setDocuments([])
    }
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
    agir: (a) => {
      void vibrer('leger')
      void agir(a).then(
        (m) => m && prevenir(m),
        () => prevenir('Action impossible sur ce téléphone.'),
      )
    },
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
      setDocuments(q.documents ?? [])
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
      // modèle de l'ordinateur : les photos partent tout de suite, pendant qu'on écrit la question (le message ne
      // portera que leur empreinte)
      const c = connexion.current
      if (c && lien.etat === 'joint' && modele && !poche.estLocal(modele)) void c.envoyerImages(nouvelles)
    } catch {
      prevenir('Image illisible.')
    }
  }

  const ajouterDocuments = async (fichiers: FileList | null) => {
    if (!fichiers?.length) return
    for (const f of [...fichiers].slice(0, 3)) {
      try {
        const doc = await lireDocument(f)
        setDocuments((x) => [...x, doc].slice(0, 3))
      } catch (e) {
        prevenir((e as Error).message)
      }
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

  // ---- Android : mettre un modèle dans le téléphone (fichier du téléphone, ou copie depuis l'ordinateur jumelé)
  const lireACopier = useCallback(() => {
    const c = connexion.current
    if (!poche.peutCopier || !c) return setACopier([])
    void c.modelesACopier().then(setACopier, () => setACopier([]))
  }, [])
  useEffect(() => {
    if (vue === 'modeles' && lien.etat === 'joint') lireACopier()
  }, [vue, lien.etat, lireACopier])

  const finCopie = async (nom: string | null, erreur?: unknown) => {
    setCopie(null)
    if (erreur) {
      const e = erreur as { code?: string; message?: string }
      prevenir(e.code === 'annule' ? 'Copie en pause : touchez « Copier » pour reprendre.' : (e.message ?? 'Copie impossible'))
      return
    }
    await lireLocaux()
    if (nom) prevenir(`${joliNom(nom)} est dans le téléphone`)
  }

  const importerModele = async () => {
    if (copie) return
    try {
      const nom = await poche.importer(setCopie)
      await finCopie(nom)
    } catch (e) {
      await finCopie(null, e)
    }
  }

  const telechargerModele = async (m: ModeleCatalogue) => {
    if (copie) return
    const go = (m.octets / 2 ** 30).toFixed(1).replace('.', ',')
    if (!window.confirm(`Télécharger ${m.nom} (${go} Go) depuis Hugging Face ? Mieux vaut être en Wi-Fi. Le téléchargement reprend où il s’était arrêté s’il est coupé.`)) return
    setCopie({ nom: m.fichier, octets: 0, total: m.octets })
    try {
      const nom = await poche.telechargerCatalogue(m, setCopie)
      await finCopie(nom)
    } catch (e) {
      await finCopie(null, e)
    }
  }

  const copierModele = async (m: ModeleACopier) => {
    const c = connexion.current
    if (copie || !c) return
    setCopie({ nom: m.fichier, octets: 0, total: m.octets })
    try {
      const nom = await poche.copierDepuisPc(await c.lienCopie(m.id), m, setCopie)
      await finCopie(nom)
    } catch (e) {
      await finCopie(null, e)
    }
  }

  const retirerModele = async (nom: string) => {
    if (!window.confirm(`Retirer ${joliNom(nom)} du téléphone ? Le fichier sera effacé (il reste sur l’ordinateur s’il en vient).`)) return
    try {
      await poche.retirer(nom)
      if (modele === nom) setModele('')
      await lireLocaux()
    } catch (e) {
      prevenir((e as Error).message)
    }
  }

  const choisirModele = (nom: string) => {
    setModele(nom)
    pref.ecrire('modele', nom)
    setVue(null)
  }

  const changerMemoire = async (m: ModeMemoire) => {
    const c = connexion.current
    if (!c || m === memoire) return
    const avant = memoire
    setMemoire(m)
    try {
      const r = await c.changerMemoire(m)
      prevenir(r.applique ? (r.note ?? `Mode ${MODES_MEMOIRE_PC[m].nom.toLowerCase()} appliqué`) : r.redemarrage ? 'Le moteur redémarre avec ce réglage' : r.note ?? 'Mode enregistré')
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

  const lancerLeBanc = async () => {
    if (!poche.estLocal(modele) || enCours) return
    bancCtl.current?.abort()
    const ctl = new AbortController()
    bancCtl.current = ctl
    setBanc({ modele, resultats: [], enCours: true })
    setVue('banc')
    try {
      const t0 = performance.now()
      await poche.charger(modele, pocheEconome)
      const infos = poche.infosChargees()
      const ex = infos?.experts
      const charge = infos
        ? `Chargé en ${((performance.now() - t0) / 1000).toFixed(1).replace('.', ',')} s · poids ${taille(infos.octets_poids)} (mmap) · état ${taille(infos.octets_etat + infos.octets_kv)} · cache ${infos.cache_kv}` +
          (ex
            ? ex.mode === 'flash'
              ? ` · experts sur la flash (${taille(ex.octets)}) : cache ${taille(ex.octets_cache)}, ${ex.places} sur ${ex.nombre} par couche`
              : ` · ${ex.nombre} experts projetés (${ex.actifs} par jeton)`
            : '')
        : undefined
      setBanc((b) => (b ? { ...b, charge } : b))
      await lancerBanc(modele, pocheEconome, (r) => setBanc((b) => (b ? { ...b, resultats: [...b.resultats, r] } : b)), ctl.signal)
      setBanc((b) => (b ? { ...b, enCours: false } : b))
    } catch (e) {
      setBanc((b) => (b ? { ...b, enCours: false, erreur: (e as Error).message } : b))
    }
    void lireLocaux()
  }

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
            pref.ecrire('seul', 'non')
            setLien({ etat: 'recherche' })
            setMessageJumelage(null)
            setLienRecu(null)
            setPhase('pret')
            prevenir(`Relié à ${pc.nom}`)
          }}
          surSeul={
            poche.disponible
              ? () => {
                  pref.ecrire('seul', 'oui')
                  setLien({ etat: 'seul' })
                  setMessageJumelage(null)
                  setLienRecu(null)
                  setPhase('pret')
                }
              : undefined
          }
        />
      </div>
    )

  const pc = connexion.current?.pc
  const etatPc: EtatPc | null = lien.etat === 'joint' ? lien.joint.etat : null
  const ton = lien.etat === 'joint' || lien.etat === 'seul' ? 'ok' : lien.etat === 'recherche' ? 'attente' : 'ko'
  const sousTitre =
    lien.etat === 'joint'
      ? `${pc?.nom ?? 'Ordinateur'} · ${NOMS_VOIES[lien.joint.voie]}`
      : lien.etat === 'seul'
        ? 'IA du téléphone, hors ligne'
        : lien.etat === 'recherche'
          ? 'Connexion…'
          : 'Ordinateur injoignable'
  const messages = courante?.messages ?? []
  const imagesSansVision = images.length > 0 && !!infoModele && !peutVoir(infoModele)
  const dernierUtilisateur = messages.map((m) => m.role).lastIndexOf('user')
  const trouvees = chercher(liste, recherche)
  const outilsActifs = assistant && peutOutils(infoModele)
  const suggestions = outilsActifs ? SUGGESTIONS_ASSISTANT : SUGGESTIONS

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
        <button type="button" className="choix-modele" onClick={() => (void chargerModeles(), void lireLocaux(), setVue('modeles'))}>
          <Logo taille={26} />
          <span className="choix-textes">
            <span className="choix-nom">
              <span>{infoModele ? joliNom(infoModele.name) : modeles.length ? 'Choisir un modèle' : 'Modèles…'}</span>
              <Icone nom="bas" taille={14} />
            </span>
            <span className="choix-etat">
              <i className={`point ${ton}`} />
              {sousTitre}
            </span>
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
            <span className="orbe-scene anneaux">
              <Logo taille={84} />
            </span>
            <h1>
              {outilsActifs ? (
                <>
                  Que puis-je faire pour vous <em>aujourd’hui</em> ?
                </>
              ) : (
                'Que puis-je faire pour vous ?'
              )}
            </h1>
            <p className="muet">
              {poche.estLocal(modele)
                ? `${joliNom(modele)} tourne dans ce téléphone, même sans l’ordinateur ni Internet.`
                : etatPc?.charges.length
                ? `${joliNom(etatPc.charges[0].name)} est prêt sur ${etatPc.pc}.`
                : lien.etat === 'joint'
                  ? `Le modèle se chargera sur ${etatPc?.pc ?? 'l’ordinateur'} au premier message.`
                  : ' '}
            </p>
            {poche.disponible && !locaux.length && lien.etat !== 'joint' ? (
              <button type="button" className="bouton principal" onClick={() => setVue('modeles')}>
                <Icone nom="telecharger" taille={18} /> Télécharger un modèle pour ce téléphone
              </button>
            ) : null}
            <div className="suggestions">
              {suggestions.map((s) => (
                <button
                  key={s.titre}
                  type="button"
                  className="suggestion"
                  onClick={() => {
                    if (s.envoyer) return envoyer(s.texte)
                    setBrouillon(s.texte)
                    setTimeout(() => {
                      const t = saisieRef.current
                      if (!t) return
                      t.focus()
                      t.setSelectionRange(s.texte.length, s.texte.length)
                    }, 30)
                  }}
                >
                  <span className={`tuile ${(DECOR_SUGGESTION[s.titre] ?? ['', 'bleu'])[1]}`}>
                    <Icone nom={(DECOR_SUGGESTION[s.titre] ?? ['reflexion'])[0]} taille={17} />
                  </span>
                  <span>{s.titre}</span>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      <footer className="saisie">
        {images.length || documents.length || peutReflechir(infoModele) || peutOutils(infoModele) || imagesSansVision ? (
          <div className="saisie-options">
            {documents.map((doc, i) => (
              <span key={`d${i}`} className="puce document-joint">
                <Icone nom="document" taille={13} />
                {doc.nom.length > 24 ? `${doc.nom.slice(0, 22)}…` : doc.nom}
                <button type="button" onClick={() => setDocuments((x) => x.filter((_, j) => j !== i))} aria-label="Retirer le document">
                  <Icone nom="fermer" taille={11} />
                </button>
              </span>
            ))}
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
                  if (poche.estLocal(modele)) {
                    setReflechirTel(!reflechir)
                    pref.ecrire('reflechir.telephone', reflechir ? 'non' : 'oui')
                  } else {
                    setReflechirPc(!reflechir)
                    pref.ecrire('reflechir', reflechir ? 'non' : 'oui')
                  }
                }}
                aria-pressed={reflechir}
              >
                <Icone nom="reflexion" taille={13} />
                Réfléchir
              </button>
            ) : null}
            {peutOutils(infoModele) ? (
              <button
                type="button"
                className={`puce${assistant ? ' active' : ''}`}
                onClick={() => {
                  setAssistant(!assistant)
                  pref.ecrire('assistant', assistant ? 'non' : 'oui')
                }}
                aria-pressed={assistant}
              >
                <Icone nom="outils" taille={13} />
                Outils
              </button>
            ) : null}
            {imagesSansVision ? <span className="avertissement">Ce modèle ne voit pas les images : l’appli lui décrira le texte lu et les formes.</span> : null}
          </div>
        ) : null}
        <div className="saisie-ligne">
          <button
            type="button"
            className="icone"
            // iPhone : iOS propose déjà Photothèque / Prendre une photo / Fichiers ; Android : notre petit menu
            onClick={() => setVue('images')}
            aria-label="Joindre une image ou un document"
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
            <button type="button" className="envoi" onClick={() => envoyer()} disabled={(!brouillon.trim() && !images.length && !documents.length) || !modele} aria-label="Envoyer">
              <Icone nom="envoyer" />
            </button>
          )}
        </div>
        <input ref={photoRef} type="file" accept="image/*" capture="environment" hidden onChange={(e) => (void ajouterImages(e.target.files), (e.target.value = ''))} />
        <input ref={galerieRef} type="file" accept="image/*" multiple hidden onChange={(e) => (void ajouterImages(e.target.files), (e.target.value = ''))} />
        <input ref={documentRef} type="file" accept={TYPES_DOCUMENTS} multiple hidden onChange={(e) => (void ajouterDocuments(e.target.files), (e.target.value = ''))} />
        {/* tout type (photos, vidéos, APK, archives…) : envoyé tel quel à l'ordinateur */}
        <input ref={envoiPcRef} type="file" multiple hidden onChange={(e) => (void envoyerAuPc(e.target.files), (e.target.value = ''))} />
      </footer>

      {avis ? <div className="avis">{avis}</div> : null}
      {envoiPc ? (
        <div className="avis envoi-pc">
          <span className="tuile bleu">
            <Icone nom="partager" taille={18} />
          </span>
          <span className="envoi-pc-texte">
            <span className="envoi-pc-ligne">
              <b>Envoi au PC : {envoiPc.nom}</b>
              <span className="chiffre">{envoiPc.pourcent} %</span>
            </span>
            <span className="progression" aria-hidden="true">
              <i style={{ width: `${Math.max(0, Math.min(100, envoiPc.pourcent))}%` }} />
            </span>
          </span>
          <button type="button" className="icone petite" onClick={() => envoiPc.ctl.abort()} aria-label="Annuler l’envoi">
            <Icone nom="fermer" taille={16} />
          </button>
        </div>
      ) : null}

      {approbation
        ? (() => {
            const r = resumeActionPc(approbation.appel)
            const contenu = r.contenu && r.contenu.length > 4000 ? `${r.contenu.slice(0, 4000)}\n… (${r.contenu.length} caractères en tout)` : r.contenu
            return (
              <div className="voile">
                <div className="accord" role="alertdialog" aria-labelledby="accord-titre">
                  <div className="accord-tete">
                    <span className="accord-icone">
                      <Icone nom="ordinateur" taille={24} />
                    </span>
                    <b id="accord-titre">{r.titre}</b>
                    {pc ? <span className="accord-sous">{pc.nom}</span> : null}
                  </div>
                  <pre className="accord-cible">{r.cible}</pre>
                  {contenu ? <pre className="accord-contenu">{contenu}</pre> : null}
                  <div className="accord-boutons">
                    <button type="button" className="bouton danger" onClick={() => approbation.repondre(false)}>
                      <Icone nom="fermer" taille={16} />
                      Refuser
                    </button>
                    <button type="button" className="bouton" onClick={() => approbation.repondre(true, true)}>
                      <Icone nom="tout" taille={17} />
                      Tout accepter
                    </button>
                    <button type="button" className="bouton principal" onClick={() => approbation.repondre(true)}>
                      <Icone nom="ok" taille={17} />
                      Accepter
                    </button>
                  </div>
                  <p className="accord-note">
                    <Icone nom="bouclier" taille={14} />
                    <span>Tout accepter : les autres actions de cette réponse aussi, sans redemander.</span>
                  </p>
                </div>
              </div>
            )
          })()
        : null}

      {vue === 'images' ? (
        <div className="voile" onClick={() => setVue(null)}>
          <div className="menu-images" role="dialog" aria-label="Joindre" onClick={(e) => e.stopPropagation()}>
            <div className="feuille-tete">
              <div className="feuille-titres">
                <h2>Joindre</h2>
                <p>Photo ou document{lien.etat === 'joint' && lien.joint.etat.permissions?.fichiers ? ', ou envoi direct au PC' : ''}</p>
              </div>
              <button type="button" className="icone fermer" onClick={() => setVue(null)} aria-label="Fermer">
                <Icone nom="fermer" />
              </button>
            </div>
            <div className="tuiles">
              <button type="button" onClick={() => (setVue(null), photoRef.current?.click())}>
                <span className="tuile teal">
                  <Icone nom="photo" />
                </span>
                <b>Prendre une photo</b>
                <small>Appareil photo</small>
              </button>
              <button type="button" onClick={() => (setVue(null), galerieRef.current?.click())}>
                <span className="tuile rose">
                  <Icone nom="image" />
                </span>
                <b>Choisir dans les photos</b>
                <small>Galerie</small>
              </button>
              <button type="button" onClick={() => (setVue(null), documentRef.current?.click())}>
                <span className="tuile ambre">
                  <Icone nom="document" />
                </span>
                <b>Joindre un document</b>
                <small>PDF, texte</small>
              </button>
              {lien.etat === 'joint' && lien.joint.etat.permissions?.fichiers ? (
                <button type="button" className="vers-pc" onClick={() => (setVue(null), envoiPcRef.current?.click())} disabled={!!envoiPc}>
                  <span className="tuile bleu">
                    <Icone nom="partager" />
                  </span>
                  <b>Envoyer des fichiers au PC</b>
                  <small>Tout type</small>
                </button>
              ) : null}
            </div>
          </div>
        </div>
      ) : null}

      {vue === 'tiroir' ? (
        <div className="voile" onClick={() => setVue(null)}>
          <nav className="tiroir" onClick={(e) => e.stopPropagation()}>
            <div className="tiroir-tete">
              <Logo taille={34} />
              <span>Lumen</span>
              {lien.etat === 'joint' ? <span className="etiquette ok">PC</span> : null}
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
        <Feuille titre="Modèles" sousTitre={poche.disponible ? 'Choisissez qui répond, ici ou sur l’ordinateur' : 'Choisissez qui répond'} surFermer={() => setVue(null)}>
          {poche.disponible ? (
            <>
              <h3 className="titre-section">
                Dans ce téléphone{memTel?.totale ? ` · ${taille(memTel.totale)} de mémoire` : ''}
              </h3>
              {locaux.length ? (
                locaux.map((m) => (
                  <button key={m.name} type="button" className={`ligne-modele${m.name === modele ? ' active' : ''}`} onClick={() => choisirModele(m.name)}>
                    <span className="initiale">{joliNom(m.name).charAt(0)}</span>
                    <span className="ligne-modele-texte">
                      <span className="ligne-titre">{joliNom(m.name)}</span>
                      <span className="ligne-sous">{[quantDe(m.name), taille(m.size), 'hors ligne'].filter(Boolean).join(' · ')}</span>
                      <span className="etiquettes">
                        <span className="etiquette ok">Téléphone</span>
                        <span className="etiquette ambre">Outils</span>
                        {memTel?.totale && m.size > memTel.totale * 0.4 ? <span className="etiquette info">Économe conseillé</span> : null}
                      </span>
                    </span>
                    {m.name === modele ? <Icone nom="ok" taille={18} /> : null}
                  </button>
                ))
              ) : (
                <p className="muet petit">
                  {poche.peutCopier
                    ? 'Aucun modèle dans ce téléphone : téléchargez-en un ci-dessous (le modèle conseillé est marqué), copiez-en un depuis l’ordinateur relié, ou ajoutez un fichier GGUF du téléphone.'
                    : 'Aucun modèle dans ce téléphone. Déposez un fichier GGUF Qwen3.5 dans l’app Fichiers → Sur mon iPhone → Lumen → modeles.'}
                </p>
              )}
              {poche.peutCopier ? (
                <>
                  {copie ? (
                    <div className="carte telechargement">
                      <span className="ligne-titre">{joliNom(copie.nom.replace(/\.gguf$/i, ''))}</span>
                      <span className="ligne-sous">
                        {copie.total > 0
                          ? `${taille(copie.octets)} sur ${taille(copie.total)} · ${Math.floor((100 * copie.octets) / copie.total)} %`
                          : `${taille(copie.octets)} copiés`}
                      </span>
                      <progress max={copie.total > 0 ? copie.total : undefined} value={copie.total > 0 ? copie.octets : undefined} />
                      <button type="button" className="bouton" onClick={() => void poche.pauseCopie()}>
                        Mettre en pause
                      </button>
                    </div>
                  ) : (
                    <button type="button" className="bouton nouveau" onClick={() => void importerModele()}>
                      <Icone nom="plus" taille={18} /> Ajouter un fichier GGUF du téléphone
                    </button>
                  )}
                  {locaux.length ? (
                    <details className="retirer-modeles">
                      <summary className="muet petit">Retirer un modèle du téléphone</summary>
                      {locaux.map((m) => (
                        <button key={m.name} type="button" className="bouton danger" onClick={() => void retirerModele(m.name)}>
                          Retirer {joliNom(m.name)} · {taille(m.size)}
                        </button>
                      ))}
                    </details>
                  ) : null}
                  {CATALOGUE.some((m) => !locaux.some((l) => l.name === poche.PREFIXE + m.fichier.replace(/\.gguf$/i, ''))) ? (
                    <>
                      <h3 className="titre-section">À télécharger (Internet)</h3>
                      <p className="muet petit">Modèles testés avec Lumen, vérifiés à la fin du téléchargement ; une coupure reprend où elle s’était arrêtée.</p>
                      {CATALOGUE.filter((m) => !locaux.some((l) => l.name === poche.PREFIXE + m.fichier.replace(/\.gguf$/i, ''))).map((m) => {
                        const conseil = memTel?.totale ? conseille(memTel.totale) : null
                        const tropGros = !!memTel?.totale && memTel.totale / 2 ** 30 + 0.6 < m.memoire
                        return (
                          <button key={m.fichier} type="button" className="ligne-modele" disabled={!!copie} onClick={() => void telechargerModele(m)}>
                            <span className="initiale">{m.nom.charAt(0)}</span>
                            <span className="ligne-modele-texte">
                              <span className="ligne-titre">{m.nom}</span>
                              <span className="ligne-sous">{`${taille(m.octets)} · ${m.memoire} Go de mémoire conseillés`}</span>
                              <span className="ligne-sous">{m.note}</span>
                              <span className="etiquettes">
                                {conseil?.fichier === m.fichier ? <span className="etiquette ok">Conseillé pour ce téléphone</span> : null}
                                {tropGros ? <span className="etiquette info">trop gros pour ce téléphone</span> : null}
                                {m.deconseille ? <span className="etiquette info">déconseillé pour l’assistant</span> : null}
                              </span>
                            </span>
                            <Icone nom="telecharger" taille={18} />
                          </button>
                        )
                      })}
                    </>
                  ) : null}
                  {lien.etat === 'joint' && aCopier.some((m) => !locaux.some((l) => l.name === poche.nomCopie(m))) ? (
                    <>
                      <h3 className="titre-section">À copier depuis {pc?.nom ?? 'l’ordinateur'}</h3>
                      <p className="muet petit">Copie chiffrée, à la maison (même Wi-Fi) ; une copie coupée reprend où elle s’était arrêtée.</p>
                      {aCopier
                        .filter((m) => !locaux.some((l) => l.name === poche.nomCopie(m)))
                        .map((m) => (
                          <button key={m.id} type="button" className="ligne-modele" disabled={!!copie} onClick={() => void copierModele(m)}>
                            <span className="initiale">{joliNom(m.fichier.replace(/\.gguf$/i, '')).charAt(0)}</span>
                            <span className="ligne-modele-texte">
                              <span className="ligne-titre">{joliNom(m.fichier.replace(/\.gguf$/i, ''))}</span>
                              <span className="ligne-sous">{[quantDe(m.fichier), taille(m.octets), m.architecture].filter(Boolean).join(' · ')}</span>
                              <span className="etiquettes">
                                <span className="etiquette accent">Copier sur le téléphone</span>
                                {memTel?.totale && m.octets > memTel.totale * 0.6 && m.architecture !== 'qwen3moe' && !/a\d+b/i.test(m.fichier) ? (
                                  <span className="etiquette info">gros pour ce téléphone</span>
                                ) : null}
                              </span>
                            </span>
                            <Icone nom="telecharger" taille={18} />
                          </button>
                        ))}
                    </>
                  ) : null}
                </>
              ) : null}
              {pc ? <h3 className="titre-section">Sur {pc.nom}</h3> : null}
            </>
          ) : null}
          {modeles.length ? (
            modeles.map((m) => {
              const charge = charges.some((c) => c.name === m.name)
              return (
                <button key={m.name} type="button" className={`ligne-modele${m.name === modele ? ' active' : ''}`} onClick={() => choisirModele(m.name)}>
                  <span className="initiale">{joliNom(m.name).charAt(0)}</span>
                  <span className="ligne-modele-texte">
                    <span className="ligne-titre">{joliNom(m.name)}</span>
                    <span className="ligne-sous">
                      {[quantDe(m.name, m.details?.quantization_level), taille(m.size), m.size > GEANT ? 'géant : chargement long' : ''].filter(Boolean).join(' · ')}
                    </span>
                    <span className="etiquettes">
                      {charge ? <span className="etiquette ok">chargé</span> : null}
                      {peutVoir(m) ? <span className="etiquette rose">Vision</span> : null}
                      {peutReflechir(m) ? <span className="etiquette violet">Réflexion</span> : null}
                      {peutOutils(m) ? <span className="etiquette ambre">Outils</span> : null}
                    </span>
                  </span>
                  {m.name === modele ? <Icone nom="ok" taille={18} /> : null}
                </button>
              )
            })
          ) : (
            pc ? <p className="muet">{lien.etat === 'joint' ? 'Aucun modèle de discussion dans le moteur de Lumen.' : 'L’ordinateur ne répond pas.'}</p> : null
          )}
        </Feuille>
      ) : null}

      {vue === 'banc' && banc ? (
        <Feuille titre={`Banc : ${joliNom(banc.modele)}`} surFermer={() => (bancCtl.current?.abort(), setVue(null))}>
          <p className="muet petit">
            {banc.charge ?? 'Chargement du modèle…'}
            {banc.resultats.length
              ? ` · ${banc.resultats.filter((r) => r.bon).length}/${banc.resultats.length} justes · ${vitesse(
                  banc.resultats.reduce((a, r) => a + r.jetonsParSeconde, 0) / banc.resultats.length,
                )} jetons/s · appli : ${taille(Math.max(...banc.resultats.map((r) => r.memoire.occupee)))}`
              : ''}
          </p>
          <div className="carte">
            {banc.resultats.map((r) => (
              <div className="carte-ligne banc-ligne" key={r.id}>
                <span className={`banc-note${r.bon ? ' ok' : ''}`}>{r.bon ? '✓' : '✗'}</span>
                <span className="carte-texte">
                  <b>
                    {r.theme}{' '}
                    <span className="muet">
                      · {vitesse(r.secondes)} s · {vitesse(r.jetonsParSeconde)} j/s
                      {r.experts ? ` · experts : ${r.experts.lus} lus, ${r.experts.trouves} en cache` : ''}
                    </span>
                  </b>
                  <span className="muet">{(r.appels ? `[${r.appels}] ` : '') + r.texte.replace(/\s+/g, ' ').slice(0, 160)}</span>
                </span>
              </div>
            ))}
            {banc.enCours ? (
              <div className="carte-ligne">
                <i className="tourne" />
                <span className="muet">
                  Question {banc.resultats.length + 1} sur {QUESTIONS_BANC.length} : {QUESTIONS_BANC[banc.resultats.length]?.theme}
                </span>
              </div>
            ) : null}
          </div>
          {banc.erreur ? <p className="bandeau danger">{banc.erreur}</p> : null}
          {banc.enCours ? (
            <button type="button" className="bouton" onClick={() => bancCtl.current?.abort()}>
              Arrêter le banc
            </button>
          ) : null}
        </Feuille>
      ) : null}

      {vue === 'reglages' ? (
        <Feuille titre="Réglages" sousTitre={pc ? `Lumen sur ${pc.appareil.nom}` : 'Lumen sur ce téléphone'} surFermer={() => (setConfirmer(null), setVue(null))}>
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

          {poche.disponible ? (
            <section className="groupe">
              <h3>IA du téléphone</h3>
              <div className="segments" role="radiogroup" aria-label="Mode mémoire du téléphone">
                {([false, true] as const).map((e) => (
                  <button
                    key={String(e)}
                    type="button"
                    role="radio"
                    aria-checked={pocheEconome === e}
                    className={pocheEconome === e ? 'actif' : ''}
                    onClick={() => {
                      setPocheEconome(e)
                      pref.ecrire('poche.econome', e ? 'oui' : 'non')
                    }}
                  >
                    {e ? 'Économe' : 'Rapide'}
                    <span>{e ? 'cache compressé, 1 instantané' : 'cache f16, 3 instantanés'}</span>
                  </button>
                ))}
              </div>
              <p className="muet petit">
                {memTel?.totale ? `Ce téléphone a ${taille(memTel.totale)} de mémoire ; l’appli en occupe ${taille(memTel.occupee)}. ` : ''}
                Les poids du modèle sont lus sur le stockage (mmap) : seuls l’état de la conversation et les calculs comptent dans la mémoire de l’appli.
              </p>
              <h4 className="titre-section">Mémoire des experts</h4>
              <div className="segments" role="radiogroup" aria-label="Mémoire des experts">
                {[0, 2, 3, 4, 6].map((go) => (
                  <button
                    key={go}
                    type="button"
                    role="radio"
                    aria-checked={pocheExperts === go}
                    className={pocheExperts === go ? 'actif' : ''}
                    onClick={() => {
                      setPocheExperts(go)
                      poche.reglerExperts(go)
                      pref.ecrire('poche.experts', String(go))
                    }}
                  >
                    {go ? `${go} Go` : 'Auto'}
                  </button>
                ))}
              </div>
              <p className="muet petit">
                Pour les modèles à experts plus gros que la mémoire du téléphone (Qwen3 30B-A3B…) : les experts restent sur le stockage et
                l’appli garde en mémoire les plus utilisés, dans la taille choisie (Auto : 40 % de la mémoire du téléphone). Plus de
                mémoire, moins de lectures, réponses plus rapides.
              </p>
              <button
                type="button"
                className="bouton"
                disabled={!poche.estLocal(modele) || !!enCours || !!banc?.enCours}
                onClick={() => void lancerLeBanc()}
              >
                {poche.estLocal(modele) ? `Tester ${joliNom(modele)} (${QUESTIONS_BANC.length} questions)` : 'Choisissez un modèle du téléphone pour le tester'}
              </button>
            </section>
          ) : null}

          <section className="groupe">
            <h3>Mémoire du moteur de Lumen</h3>
            <div className="segments" role="radiogroup" aria-label="Mode mémoire">
              {(['auto', 'rapide', 'econome'] as const).map((m) => (
                <button key={m} type="button" role="radio" aria-checked={memoire === m} className={memoire === m ? 'actif' : ''} onClick={() => void changerMemoire(m)} disabled={!etatPc}>
                  {MODES_MEMOIRE_PC[m].nom}
                  <span>{MODES_MEMOIRE_PC[m].memoire}</span>
                </button>
              ))}
            </div>
            {/* Mode inconnu (Lumen d'une autre version) : le texte du mode rapide, comme avant « auto » */}
            <p className="muet petit">{(MODES_MEMOIRE_PC[memoire ?? 'rapide'] ?? MODES_MEMOIRE_PC.rapide).detail}</p>
          </section>

          <section className="groupe">
            <h3>Assistant</h3>
            <button
              type="button"
              className="bascule"
              role="switch"
              aria-checked={assistant}
              onClick={() => {
                setAssistant(!assistant)
                pref.ecrire('assistant', assistant ? 'non' : 'oui')
              }}
            >
              <span className="carte-texte">
                <b>Outils de l’assistant</b>
                <span className="muet petit">Recherche sur Internet, météo, itinéraires, appels, SMS, e-mails, rappels, minuteurs, agenda, applis.</span>
              </span>
              <span className={`interrupteur${assistant ? ' actif' : ''}`}>
                <i />
              </span>
            </button>
            {assistant && etatPc && etatPc.web !== true ? (
              <p className="muet petit">La recherche sur Internet est désactivée dans Lumen, sur l’ordinateur (Réglages → Accès depuis le téléphone).</p>
            ) : null}
            {assistant && infoModele && !peutOutils(infoModele) ? (
              <p className="muet petit">{joliNom(infoModele.name)} ne sait pas utiliser d’outils : choisissez un autre modèle pour que l’assistant agisse.</p>
            ) : null}
            <label className="champ">
              <span>Ma ville (météo, trajets)</span>
              <input
                value={ville}
                maxLength={80}
                placeholder="Par exemple : Lyon"
                autoComplete="address-level2"
                onChange={(e) => {
                  setVille(e.target.value)
                  pref.ecrire('ville', e.target.value)
                }}
              />
            </label>
            {listeRappels.length ? (
              <div className="carte">
                {listeRappels.map((r) => (
                  <div className="carte-ligne" key={r.id}>
                    <Icone nom="cloche" />
                    <span className="carte-texte">
                      <b>{r.texte}</b>
                      <span className="muet">{joliMoment(r.quand)}</span>
                    </span>
                    <button
                      type="button"
                      className="lien"
                      onClick={async () => {
                        await supprimerRappel(r.id)
                        setListeRappels(lireRappels())
                      }}
                    >
                      Annuler
                    </button>
                  </div>
                ))}
              </div>
            ) : null}
            <p className="muet petit">Les recherches passent par l’ordinateur ; les actions (appel, SMS, mail, agenda) attendent toujours votre toucher.</p>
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
              {pc
                ? `Jumelé sous le nom « ${pc.appareil.nom} ». Connexion chiffrée, sans service tiers ; le téléphone n’a accès qu’aux discussions, aux modèles, au mode mémoire, à la copie des modèles pour le téléphone et, si Lumen le permet, à la recherche sur Internet.`
                : 'Aucun ordinateur relié : l’IA du téléphone répond seule, hors ligne.'}
            </p>
            <button
              type="button"
              className="bouton"
              onClick={async () => (confirmer === 'historique' ? (await toutSupprimer(), setListe([]), setCourante(null), setConfirmer(null), prevenir('Historique effacé')) : setConfirmer('historique'))}
            >
              {confirmer === 'historique' ? 'Confirmer : tout effacer' : `Effacer l’historique (${liste.length})`}
            </button>
            {pc ? (
              <button type="button" className="bouton danger" onClick={() => (confirmer === 'oublier' ? void oublier() : setConfirmer('oublier'))}>
                {confirmer === 'oublier' ? 'Confirmer : oublier cet ordinateur' : 'Oublier cet ordinateur'}
              </button>
            ) : (
              <button type="button" className="bouton principal" onClick={() => (setVue(null), setPhase('jumelage'))}>
                Relier à un ordinateur
              </button>
            )}
          </section>
          <p className="muet petit centre">Lumen mobile 0.3 · © 2026 Nixovel</p>
        </Feuille>
      ) : null}
    </div>
  )
}
