// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outils de l'assistant : ce que l'IA peut faire pour l'utilisateur au quotidien.
 *  - Par l'ordinateur (lecture seule, si Lumen le permet) : chercher sur Internet, lire une page, la météo.
 *  - Sur le téléphone : itinéraire, appel, SMS, e-mail, évènement d'agenda, page web (un bouton que l'utilisateur touche
 *    lui-même : rien ne part sans lui), rappel et minuteur (notification programmée, annulable), ouverture d'une appli.
 * L'ordinateur ne fait qu'une chose pour ces outils : lire le web public (agent/distant.ts → agent/web.ts).
 */
import { agenda, annulerRappel, chercherAppli, lancerAppli, ouvrir, partagerFichier, peutOuvrir, plateforme, programmerRappel } from './lien'
import { creerPdf } from './pdf'
import type { Connexion, SystemePc } from './pc'

// ---------- ce que voit le modèle

export type AppelOutil = { id?: string; function: { name: string; arguments: unknown } }
/** Un message au format du moteur (Ollama), tel qu'il part vers l'ordinateur. */
export type MessageApi = { role: string; content: string; thinking?: string; images?: string[]; tool_calls?: AppelOutil[]; tool_name?: string }

type Proprietes = Record<string, { type: string; description: string; enum?: string[] }>
const fn = (name: string, description: string, properties: Proprietes, required: string[]) => ({
  type: 'function',
  function: { name, description, parameters: { type: 'object', properties, required } },
})
const HEURE = 'date et heure locales « AAAA-MM-JJTHH:MM » (calculées à partir des repères)'

const WEB = [
  fn('chercher_web', "Cherche sur Internet : actualité, horaires, prix, adresses, ouvertures, résultats sportifs, tout ce qui change ou dont tu n'es pas sûr. Renvoie titres, liens et extraits.", {
    question: { type: 'string', description: 'La recherche, formulée comme dans un moteur de recherche' },
  }, ['question']),
  fn('lire_page', "Lit le texte d'une page web publique (par exemple un résultat de chercher_web) pour avoir le détail.", {
    url: { type: 'string', description: 'Adresse complète (https://…)' },
  }, ['url']),
  fn('meteo', "Météo actuelle et prévisions des prochains jours pour une ville.", {
    ville: { type: 'string', description: "Ville nommée par l'utilisateur ; sinon laisser vide (sa ville est connue de l'appli, ou on la lui demande). Ne jamais deviner." },
  }, []),
]

const TELEPHONE = [
  fn('itineraire', "Prépare un itinéraire dans l'appli de cartes du téléphone ; l'utilisateur touche le bouton pour partir.", {
    destination: { type: 'string', description: 'Adresse, lieu ou nom (« Gare de Lyon, Paris »)' },
    mode: { type: 'string', description: 'Moyen de transport', enum: ['voiture', 'pied', 'transports', 'velo'] },
  }, ['destination']),
  fn('appeler', "Prépare un appel téléphonique ; l'utilisateur touche le bouton pour appeler.", {
    numero: { type: 'string', description: 'Numéro de téléphone' },
    nom: { type: 'string', description: 'Qui on appelle (pour le bouton)' },
  }, ['numero']),
  fn('envoyer_sms', "Prépare un SMS dans l'appli Messages ; l'utilisateur le relit et l'envoie lui-même.", {
    texte: { type: 'string', description: 'Le message' },
    numero: { type: 'string', description: "Numéro du destinataire, seulement si l'utilisateur l'a donné ; sinon ne pas le mettre" },
  }, ['texte']),
  fn('ecrire_mail', "Prépare un e-mail dans l'appli de mail ; l'utilisateur le relit et l'envoie lui-même.", {
    sujet: { type: 'string', description: 'Objet' },
    texte: { type: 'string', description: 'Corps du message' },
    a: { type: 'string', description: 'Adresse du destinataire (facultative)' },
  }, ['sujet', 'texte']),
  fn('creer_rappel', 'Programme un rappel : une notification sur le téléphone au moment voulu.', {
    texte: { type: 'string', description: 'De quoi se souvenir' },
    quand: { type: 'string', description: HEURE },
  }, ['texte', 'quand']),
  fn('minuteur', 'Lance un minuteur : une notification sonne au bout de ce nombre de minutes.', {
    minutes: { type: 'number', description: 'Durée en minutes (0.5 = 30 secondes)' },
    texte: { type: 'string', description: 'Pour quoi (« pâtes »)' },
  }, ['minutes']),
  fn('ajouter_agenda', "Prépare un évènement dans l'agenda du téléphone ; l'utilisateur le vérifie et l'enregistre.", {
    titre: { type: 'string', description: "Titre de l'évènement" },
    debut: { type: 'string', description: `Début : ${HEURE}` },
    fin: { type: 'string', description: 'Fin, même format (facultative : 1 h par défaut)' },
    lieu: { type: 'string', description: 'Lieu (facultatif)' },
  }, ['titre', 'debut']),
  fn('ouvrir_appli', "Ouvre une application du téléphone (Spotify, WhatsApp, YouTube, Waze, Plans…) à la fin de ta réponse.", {
    nom: { type: 'string', description: "Nom de l'application" },
  }, ['nom']),
  fn('ouvrir_lien', "Propose d'ouvrir une page web dans le navigateur du téléphone.", {
    url: { type: 'string', description: 'Adresse complète (https://…)' },
    titre: { type: 'string', description: 'Titre du bouton' },
  }, ['url']),
]

// Fait par l'appli elle-même, sans rien ouvrir ni envoyer : les petits modèles se trompent en calculant de tête
const CALCUL = [
  fn('calculer', "Calcule une expression exacte (nombres, + - * /, parenthèses, ^, %) : pour tout calcul, plutôt que de compter de tête.", {
    expression: { type: 'string', description: "Une seule expression : les nombres de la question et les opérations + - * / ( ) ^ % qu'elle demande" },
  }, ['expression']),
]

// Fichiers faits par l'appli (pdf.ts) : l'utilisateur les ouvre, les enregistre ou les partage d'un toucher
const FICHIERS = [
  fn('creer_pdf', "Crée un document PDF (A4) que l'utilisateur ouvre, enregistre ou partage : lettre, liste, compte rendu, devis, planning, fiche…", {
    titre: { type: 'string', description: 'Titre du document' },
    contenu: { type: 'string', description: 'Tout le texte du document, en Markdown : ## titres, paragraphes, listes « - » ou « 1. », **gras**, tableaux | a | b |' },
  }, ['titre', 'contenu']),
  fn('creer_fichier', "Crée un fichier texte (.txt, .md ou .csv) que l'utilisateur ouvre, enregistre ou partage.", {
    nom: { type: 'string', description: 'Nom du fichier avec son extension (« courses.txt », « budget.csv »)' },
    contenu: { type: 'string', description: 'Tout le contenu du fichier' },
  }, ['nom', 'contenu']),
]

/**
 * Outils de l'agent de l'ORDINATEUR (permission « pc », donnée sur le PC) : mêmes noms et paramètres que le mode Agent
 * du bureau (src/lib/agent.ts), exécutés là-bas (agent/distant-pc.ts) après « Accepter » sur le téléphone (sauf
 * lectures). Pour créer un site, une appli, un programme, lancer une commande, ouvrir quelque chose, le VPN…
 */
export const NOMS_PC = ['set_working_dir', 'run_command', 'list_dir', 'read_file', 'write_file', 'edit_file', 'open', 'vpn']
const PC = new Set(NOMS_PC)
export const estOutilPc = (nom: string) => PC.has(nom)
/** Sans « Accepter » : lectures et changement de dossier de travail (rien n'est modifié sur le PC). */
const pcSansAccord = (nom: string, a: Record<string, unknown>) =>
  nom === 'list_dir' || nom === 'read_file' || nom === 'set_working_dir' || (nom === 'vpn' && ['status', 'countries'].includes(String(a.action)))

export function outilsPc(s: SystemePc): unknown[] {
  const win = s.plateforme === 'win32'
  const ici = "SUR L'ORDINATEUR de l'utilisateur (pas le téléphone)"
  const ex = win ? '« ~\\Documents\\Lumen\\mon-site »' : '« ~/Documents/Lumen/mon-site »'
  return [
    fn('set_working_dir', `${ici} : change le dossier de travail (comme « cd »). Le dossier doit exister : crée-le d'abord avec run_command.`, {
      path: { type: 'string', description: `Dossier, ex. ${ex}` },
    }, ['path']),
    fn('run_command', `${ici} : exécute une commande ${s.shell}${win ? ' (syntaxe PowerShell, chemins Windows)' : ''} et renvoie sa sortie. Pas de commande interactive.`, {
      command: { type: 'string', description: win ? 'La commande, ex. « New-Item -ItemType Directory -Force ~\\Documents\\Lumen\\site » ou « python app.py »' : 'La commande, ex. « mkdir -p ~/Documents/Lumen/site » ou « python3 app.py »' },
      cwd: { type: 'string', description: 'Dossier où exécuter la commande (optionnel, dossier de travail par défaut)' },
      timeout: { type: 'number', description: 'Durée maximale en secondes (optionnel, 60 par défaut, 300 au plus)' },
    }, ['command']),
    fn('list_dir', `${ici} : liste le contenu d'un dossier (fichiers avec leur taille, sous-dossiers).`, {
      path: { type: 'string', description: '« ~ » = dossier personnel, « . » = dossier de travail' },
    }, ['path']),
    fn('read_file', `${ici} : lit un fichier texte (400 lignes au plus par lecture ; le total et la suite sont indiqués).`, {
      path: { type: 'string', description: 'Chemin du fichier' },
      start_line: { type: 'number', description: 'Première ligne à lire, à partir de 1 (optionnel)' },
      end_line: { type: 'number', description: 'Dernière ligne à lire, incluse (optionnel)' },
    }, ['path']),
    fn('write_file', `${ici} : crée un fichier texte, ou le réécrit en entier (les dossiers manquants sont créés). Pour modifier un fichier existant, utilise plutôt edit_file.`, {
      path: { type: 'string', description: `Chemin du fichier, ex. ${ex.replace('»', win ? '\\index.html »' : '/index.html »')}` },
      content: { type: 'string', description: 'Contenu complet du fichier' },
    }, ['path', 'content']),
    fn('edit_file', `${ici} : modifie un fichier existant en remplaçant un passage exact par un autre. old_string doit être recopié tel quel depuis le fichier et n'y apparaître qu'une fois.`, {
      path: { type: 'string', description: 'Chemin du fichier' },
      old_string: { type: 'string', description: 'Le passage exact à remplacer' },
      new_string: { type: 'string', description: 'Le nouveau texte (vide pour supprimer le passage)' },
    }, ['path', 'old_string', 'new_string']),
    fn('open', `${ici} : ouvre à son écran une application, un fichier, un dossier ou une adresse web (ex. le site créé).`, {
      target: { type: 'string', description: "Nom de l'application, chemin, ou URL" },
    }, ['target']),
    fn('vpn', `Le VPN de Lumen, ${ici} : change le pays d'où il semble se connecter. « connect » (lancer ou changer de pays), « disconnect », « new_ip », « status », « countries ».`, {
      action: { type: 'string', description: 'Ce qu’il faut faire', enum: ['connect', 'disconnect', 'new_ip', 'status', 'countries'] },
      country: { type: 'string', description: 'Pour « connect » : code à 2 lettres (« de », « us »…) ou nom (« Allemagne ») ; vide = le plus rapide' },
    }, ['action']),
  ]
}

/** Les outils proposés au modèle ; sans les outils web si Lumen ne permet pas la recherche sur Internet ; avec ceux de
 *  l'ordinateur (à la fin : le début des consignes, gardé en cache par le moteur, ne change pas) s'il le permet. */
export const outilsDe = (web: boolean, pc?: SystemePc | null) => [...(web ? WEB : []), ...TELEPHONE, ...CALCUL, ...FICHIERS, ...(pc ? outilsPc(pc) : [])]

/** Outils que la demande peut réclamer, d'après ses mots (petits modèles : 12 outils les égarent, ils en appellent pour
 *  un calcul ou un résumé). Aucun mot reconnu : aucun outil, le modèle répond de lui-même. */
const DECLENCHEURS: [RegExp, string[]][] = [
  [/\b(rappel(le|er)?|souviens|n'?oublie|pense[- ]b[eê]te)\b/i, ['creer_rappel']],
  [/\b(minuteur|chrono|timer|compte à rebours)\b|\bsonne(r)? dans\b/i, ['minuteur']],
  // « température » ou « degrés » seuls (« à quelle température l'eau bout-elle ? ») : pas la météo, sauf avec un
  // moment ou un lieu (voir meteoVoulue)
  [/m[ée]t[ée]o|quel temps|\b(pleu(t|voir)|pluie|neige|vent|soleil)\b/i, ['meteo']],
  [/itin[ée]raire|\btrajet|\b(aller|rendre|y aller) (à|au|aux|chez|jusqu)|comment (aller|me rendre|venir)|\broute\b|\bchemin\b|\b(guide|emm[eè]ne|conduis)[- ]moi\b/i, ['itineraire']],
  // « je vais l'appeler », « pour te rappeler » : pas une demande d'appel
  [/(?<!['’]|\b(?:le|la|les|me|te|se|nous|vous|lui|leur|pour|de|à)\s)\b(appel(le|er))\b|\b(t[ée]l[ée]phone(r)? (à|au)|passe(r)? un coup de fil|compose(r)? le)\b/i, ['appeler']],
  // « message » seul (« dois-je répondre à ce message ? ») : pas un SMS à écrire
  [/\b(sms|texto)\b|\b(envoie|envoyer|[ée]cris|[ée]crire|pr[ée]pare|pr[ée]parer|r[ée]dige|r[ée]diger)\b[^.?!]{0,30}\bmessage\b/i, ['envoyer_sms']],
  [/\b(e-?mail|mail|courriel)\b/i, ['ecrire_mail']],
  [/\b(agenda|calendrier)\b|\b(ajoute|note|planifie|programme)\b.*\b(rendez-vous|rdv|r[ée]union|[ée]v[ée]nement)\b/i, ['ajouter_agenda']],
  // « lance un minuteur » : pas une appli
  [/\b(ouvre|ouvrir)\b|\b(lance|lancer|d[ée]marre|d[ée]marrer)\b(?!\s+(?:un|une|le|la|les|mon|ma|mes)?\s*(?:minuteur|chrono|timer|compte|appel|recherche|itin|navigation|calcul))|\b(appli|application)\b/i, ['ouvrir_appli']],
  [/https?:\/\/|\blien\b|\bsite\b|\bpage\b/i, ['ouvrir_lien', 'lire_page']],
  // « fais-moi un PDF », « mets ça en PDF », « exporte en PDF » (pas « lis ce PDF »)
  [/\b(cr[ée]e|cr[ée]er|fais|faire|g[ée]n[èe]re|g[ée]n[ée]rer|exporte|exporter|transforme|mets?|mettre|enregistre|sauvegarde|imprime|r[ée]dige|pr[ée]pare)\b[^.?!]{0,60}\bpdf\b|\b(en|au format) pdf\b/i, ['creer_pdf']],
  [/\b(cr[ée]e|cr[ée]er|fais|faire|g[ée]n[èe]re|exporte|enregistre|sauvegarde)\b[^.?!]{0,40}\b(fichier|csv|\.txt|\.md|\.csv|tableur)\b|\b(en|au format) (csv|txt|texte brut)\b/i, ['creer_fichier']],
  [/\d\s*[+\-*/×÷x]\s*\d|\d[\s\S]*\b(fois|plus|moins|divis[ée]|multipli[ée]|combien|reste|total|somme|moyenne|pourcentage|pour ?cent)\b|\b(fois|plus|moins|divis[ée]|multipli[ée]|combien|reste|total|somme|moyenne)\b[\s\S]*\d|\d\s*%|\b(convertis|convertir|conversion|fahrenheit)\b/i, ['calculer']],
  [/\b(cherche|recherche|internet|web|actualit[ée]s?|news|derni[eè]res?|r[ée]cent|r[ée]cemment|nouvelles|quoi de neuf|horaires?|ouvert|prix|co[uû]te|r[ée]sultats?|score|qui a gagn[ée]|sortie|programme t[ée]l[ée])\b/i, ['chercher_web', 'lire_page']],
]
/** « Quelle température fera-t-il demain à Lyon ? » : la météo ; « en degrés Fahrenheit » : un calcul */
const meteoVoulue = (t: string) =>
  /\b(temp[ée]rature|degr[ée]s)\b/i.test(t) &&
  !/fahrenheit|celsius|convert|conversion/i.test(t) &&
  /\b(demain|aujourd'?hui|ce soir|ce matin|cet apr[eè]s-midi|ce week-end|cette semaine|lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|dehors|fera|fait-il|faire)\b/i.test(t)

/** Texte cité (« … », "…") : le contenu sur lequel on travaille, pas des demandes */
const sansCitations = (t: string) => t.replace(/«[^»]*»|"[^"]*"|“[^”]*”/g, ' ')

// verbes d'action à l'impératif (« …, et envoie un SMS ») ; après « : », un infinitif est le contenu de ce qui précède
// (« un rappel lundi à 8 h : appeler le garage »), pas une autre action
const VERBES =
  "(?:mets|ajoute|envoie|[ée]cris|rappelle|pr[ée]pare|lance|ouvre|appelle|dis|donne|cherche|fais|note|programme|r[ée]serve|cr[ée]e|d[ée]marre|guide|indique|trouve|calcule|montre|t[ée]l[ée]phone|compose|v[ée]rifie|organise|planifie|propose|r[ée]dige|peux-tu|pourrais-tu|n'oublie)(?:-(?:moi|la|le|les|lui|nous|leur))?(?![\\p{L}])"
const COUPURE = new RegExp(`\\n+|;\\s+|:\\s+(?=${VERBES})|[.!?]\\s+|,?\\s+(?:et|puis|ensuite|aussi)\\s+(?=${VERBES})|,\\s+(?=${VERBES})`, 'iu')

/** Les parties d'une demande à plusieurs actions (« rappelle-moi lundi à 9 h …, ajoute … à mon agenda, et envoie un
 *  SMS … ») : coupées aux deux-points, points, points-virgules, et devant un verbe d'action (« et envoie »,
 *  « , mets ») ; le texte cité reste entier. */
export function clauses(texte: string): string[] {
  const cites: string[] = []
  const t = texte.replace(/«[^»]*»|"[^"]*"|“[^”]*”/g, (m) => `\u0001${cites.push(m) - 1}\u0002`)
  return t
    .split(COUPURE)
    .map((c) => c.replace(/\u0001(\d+)\u0002/g, (_, i) => cites[Number(i)]).trim().replace(/[.!?,;:]+$/, '').trim())
    .filter(Boolean)
}

/** Outils qu'une partie de demande réclame, d'après ses mots (hors texte cité) */
function declenches(clause: string): Set<string> {
  const t = sansCitations(clause)
  const noms = new Set<string>()
  for (const [motif, outils] of DECLENCHEURS) if (motif.test(t)) for (const o of outils) noms.add(o)
  if (meteoVoulue(t)) noms.add('meteo')
  // « rappelle-moi d'appeler le garage » : un rappel, pas un appel ni un message à préparer maintenant
  if (noms.has('creer_rappel') || noms.has('minuteur')) for (const o of ['appeler', 'envoyer_sms', 'ecrire_mail']) noms.delete(o)
  // « Quel numéro faut-il appeler ? » : une question, pas un ordre (« Peux-tu appeler… ? » en reste un)
  if (/^\s*(quel|quelle|quels|quelles|qui|o[uù]|quand|comment|combien|pourquoi|est-ce|faut-il|dois-je|que|qu['’])\b/i.test(t) && !/\b(peux-tu|pourrais-tu|tu peux|veux-tu)\b/i.test(t))
    for (const o of ['appeler', 'envoyer_sms', 'ecrire_mail']) noms.delete(o)
  // « fais-moi un PDF de ma liste de courses » : le document, pas les outils de ce qu'il raconte
  if (noms.has('creer_pdf') || noms.has('creer_fichier')) for (const o of ['ajouter_agenda', 'creer_rappel', 'envoyer_sms', 'ecrire_mail', 'appeler', 'ouvrir_appli', 'ouvrir_lien', 'lire_page']) noms.delete(o)
  return noms
}

/** piece : la demande porte sur une image ou un document joint : la réponse est dedans, pas sur Internet (sauf
 *  recherche demandée en toutes lettres). */
export function outilsPour(texte: string, web: boolean, o: { piece?: boolean } = {}): unknown[] {
  // texte donné à traduire, résumer, corriger ou reformuler : le travail porte sur lui, aucun outil (« ce soir » ou
  // « appelle » dans la phrase à traduire ne sont pas des demandes)
  if (/\b(tradui[st]?|traduction|traduire|r[ée]sume|r[ée]sumer|corrige|corriger|reformule|reformuler|r[ée][ée]cris)\b/i.test(texte) && /[«"“:]/.test(texte) && !/https?:\/\//.test(texte))
    return []
  // chaque partie de la demande, à part (« rappelle-moi …, et envoie un SMS … » : le rappel et le SMS)
  const noms = new Set<string>()
  for (const c of clauses(texte)) for (const o of declenches(c)) noms.add(o)
  // un calcul sur des nombres que la demande donne (« 12,99 € par mois ou 129 € par an ») : rien à chercher, sauf
  // si l'utilisateur le demande
  if (noms.has('calculer') && (texte.match(/\d+(?:[.,]\d+)?/g) ?? []).length >= 2 && !/\b(cherche|recherche|internet|web|actualit)/i.test(texte))
    noms.delete('chercher_web'), noms.delete('lire_page')
  if (o.piece && !/\b(cherche|recherche|internet|web|en ligne)/i.test(texte)) for (const x of ['chercher_web', 'lire_page', 'meteo']) noms.delete(x)
  return outilsDe(web).filter((o) => noms.has((o as { function: { name: string } }).function.name))
}

/** Actions que la demande réclame, chacune avec la partie de la demande qui la décrit (parmi les outils proposés).
 *  La recherche web n'y est que si l'utilisateur la demande (« cherche », « actualités ») : ailleurs, elle est permise
 *  mais pas exigée. */
export function actionsVoulues(demande: string, proposes: unknown[]): { outil: string; clause: string }[] {
  const offerts = new Set(proposes.map((o) => (o as { function: { name: string } }).function.name))
  const voulues: { outil: string; clause: string }[] = []
  for (const clause of clauses(demande))
    for (const outil of declenches(clause)) {
      if (!ACTIONS.has(outil) || !offerts.has(outil) || voulues.some((v) => v.outil === outil)) continue
      if (outil === 'chercher_web' && !/\b(cherche|recherche|internet|web|actualit|nouvelles|quoi de neuf|news)/i.test(sansCitations(clause))) continue
      voulues.push({ outil, clause })
    }
  return voulues
}

const MOMENT = /\b(apr[eè]s-demain|demain|aujourd'?hui|ce soir|ce matin|cet apr[eè]s-midi|cette nuit|(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)(?: prochain)?)\b/gi
/** La partie de la demande qui concerne cet outil (pour réparer ou vérifier son appel) : dans « rappelle-moi mardi à
 *  9 h …, ajoute la fête mercredi à 14 h à mon agenda », le rappel est mardi et la fête mercredi. Sans jour dans cette
 *  partie, celui de la demande s'il n'y en a qu'un (« Prépare la réunion de jeudi : ajoute-la à mon agenda à 9 h »).
 *  Outil réclamé par aucune partie, ou par plusieurs : toute la demande. */
export function clausePour(demande: string, outil: string): string {
  const parts = clauses(demande)
  if (parts.length < 2) return demande
  const siennes = parts.filter((c) => declenches(c).has(outil))
  if (siennes.length !== 1) return demande
  const clause = siennes[0]
  if (clause.match(MOMENT) || /\bdans\s+\d/i.test(clause)) return clause
  const jours = [...new Set((sansCitations(demande).match(MOMENT) ?? []).map((j) => j.toLowerCase()))]
  return jours.length === 1 ? `${clause} ${jours[0]}` : clause
}

const JOURS = new Intl.DateTimeFormat('fr-FR', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' })
const HEURES = new Intl.DateTimeFormat('fr-FR', { hour: '2-digit', minute: '2-digit' })
const fuseau = () => Intl.DateTimeFormat().resolvedOptions().timeZone

const JOUR_SEMAINE = new Intl.DateTimeFormat('fr-FR', { weekday: 'long' })

/**
 * Placés au début du dernier message (pas dans les consignes, qui restent identiques d'un tour à l'autre : le moteur
 * garde alors en cache le début de la discussion). Avec les 7 jours suivants et leur date : les modèles se trompent
 * souvent en comptant les jours (« mardi prochain »).
 */
export function reperes(maintenant = new Date()): string {
  const jours = Array.from({ length: 7 }, (_, i) => {
    const d = new Date(maintenant.getFullYear(), maintenant.getMonth(), maintenant.getDate() + i + 1)
    return `${JOUR_SEMAINE.format(d)} ${aIso(d).slice(0, 10)}${i ? '' : ' (demain)'}`
  })
  return `Repères : ${JOURS.format(maintenant)}, ${HEURES.format(maintenant)} (${fuseau()}), soit ${aIso(maintenant)}. Jours suivants : ${jours.join(', ')}.`
}

/** Consignes de l'assistant. outils : ceux qui seront proposés (aiguillage) ; les consignes ne parlent alors que d'eux
 *  (plus courtes, rien qui égare un petit modèle). Sans liste : tous les outils. */
/** avecDate : les repères (date et heure) sont donnés avec la demande ; sans eux (aides des petits modèles, demande
 *  sans rapport avec le temps), les consignes n'en parlent pas. */
export function consignesAssistant(ville: string, web: boolean, outils?: unknown[], avecDate = true, pc?: SystemePc | null): string {
  const noms = new Set((outils ?? outilsDe(web, pc)).map((o) => (o as { function: { name: string } }).function.name))
  const surPc = NOMS_PC.filter((n) => noms.has(n))
  const telephone = ['itineraire', 'appeler', 'envoyer_sms', 'ecrire_mail', 'ajouter_agenda', 'ouvrir_lien'].filter((n) => noms.has(n))
  const notifications = ['creer_rappel', 'minuteur'].filter((n) => noms.has(n))
  const lignes = [
    `Tu es Lumen, l'assistant personnel de l'utilisateur, sur son téléphone : tu l'aides au quotidien (questions, recherches, organisation, trajets, messages, rappels).${avecDate ? ' La date et l\'heure du moment sont au début de son dernier message (« Repères »).' : ''}${ville ? ` Il habite à ${ville}.` : ''}`,
  ]
  if (noms.has('chercher_web') || noms.has('meteo'))
    lignes.push(
      "- Informations récentes ou qui changent (actualité, horaires, prix, adresses, ouvertures, résultats) ou dont tu n'es pas sûr : appelle chercher_web, puis lire_page si les extraits ne suffisent pas. Météo : appelle meteo. Réponds à partir des résultats, sans rien inventer, et cite tes sources en liens Markdown [titre](url).",
    )
  else if (!web && !outils) lignes.push("- Tu n'as pas accès à Internet : pour une information récente, dis-le au lieu d'inventer.")
  if (telephone.length || notifications.length || noms.has('ouvrir_appli'))
    lignes.push(
      `- Sur le téléphone : ${[
        telephone.length ? `${telephone.join(', ')} ${telephone.length > 1 ? 'préparent' : 'prépare'} un bouton que l'utilisateur touche lui-même (rien ne part sans lui)` : '',
        notifications.length ? `${notifications.join(' et ')} ${notifications.length > 1 ? 'programment' : 'programme'} une notification` : '',
        noms.has('ouvrir_appli') ? "ouvrir_appli ouvre l'appli à la fin de ta réponse" : '',
      ]
        .filter(Boolean)
        .join(' ; ')}.`,
    )
  if (noms.has('creer_pdf') || noms.has('creer_fichier'))
    lignes.push(
      `- Fichiers : ${['creer_pdf', 'creer_fichier'].filter((n) => noms.has(n)).join(' ou ')} crée le document complet (tout le contenu, pas un résumé) ; l'utilisateur l'ouvre ou le partage d'un toucher. Ensuite, dis en une phrase ce que contient le document.`,
    )
  if (surPc.length) {
    const os = pc?.plateforme === 'win32' ? 'Windows' : pc?.plateforme === 'darwin' ? 'macOS' : pc?.plateforme === 'linux' ? 'Linux' : ''
    lignes.push(
      `- Sur l'ORDINATEUR de l'utilisateur (pas sur ce téléphone) : ${surPc.join(', ')} agissent sur son PC${os ? ` (${os}, commandes ${pc?.shell}, dossier personnel ${pc?.dossier})` : ''}. Quand il demande de créer un site, une appli, un programme, un jeu, un script, de lancer une commande, d'installer, d'ouvrir quelque chose ou le VPN : fais-le avec ces outils, sur le PC, même s'il ne dit pas « sur le PC ».`,
      `- Projet sur le PC : crée son dossier (${pc?.plateforme === 'win32' ? '~\\Documents\\Lumen\\<nom>' : '~/Documents/Lumen/<nom>'}), écris-y les fichiers COMPLETS avec write_file (chemins complets), teste avec run_command, corrige d'après la sortie, puis dis où il est et comment l'ouvrir (open peut l'ouvrir à l'écran du PC).`,
      "- Chaque action qui change quelque chose sur le PC est montrée à l'utilisateur, qui l'accepte ou la refuse sur le téléphone : s'il refuse, ne la refais pas et demande-lui ce qu'il veut. Ne dis jamais qu'une chose est faite, créée ou lancée sans la sortie de l'outil qui le montre ; en cas d'échec, dis-le.",
    )
  }
  if (noms.has('appeler') || noms.has('envoyer_sms') || noms.has('ecrire_mail'))
    lignes.push(`- Tu n'as accès ni aux contacts, ni aux messages, ni aux fichiers${surPc.length ? ' du téléphone' : ''} : demande le numéro ou l'adresse s'il en faut un.`)
  if (avecDate && ['creer_rappel', 'ajouter_agenda'].some((n) => noms.has(n)))
    lignes.push(
      "- Dates et heures : recopie-les depuis les repères, sans calculer (« demain » = la date marquée « demain » ; « mardi » ou « mardi prochain » = la date écrite juste après « mardi » dans « Jours suivants » ; « dans 20 minutes » = l'heure des repères + 20 min), au format AAAA-MM-JJTHH:MM.",
    )
  else if (avecDate)
    lignes.push("- Dates : sers-toi des repères et, s'il est donné, du calendrier calculé par l'appli (il est exact), sans recompter les jours.")
  lignes.push(
    "- Calcul, logique, culture générale, conseils, rédaction, ou texte donné dans le message (à résumer, traduire, corriger, reformuler) : réponds toi-même, directement, sans aucun outil.",
    noms.has('calculer')
      ? "- Pour un calcul ou un petit problème : écris pour l'outil calculer une seule expression, avec les nombres de la question et les opérations qu'elle demande, puis donne le résultat."
      : "- Pour un calcul ou un petit problème, écris d'abord les étapes en une ou deux lignes (3 × 12 = 36, 36 − 5 = 31…), puis le résultat.",
  )
  if (noms.size) lignes.push("- Quand tu appelles un outil, n'écris rien avant : réponds une seule fois, à la fin, avec tout ce que tu as trouvé. Après une action, dis en une phrase ce que tu as préparé.")
  lignes.push("- Ne devine jamais la ville, l'adresse ou le numéro de l'utilisateur : utilise ce qu'il a dit, sinon demande.", '- Réponds en français, clairement et de façon pratique.')
  return lignes.join('\n')
}

// ---------- aides faites par l'appli (le modèle peut se tromper ; elles, non)

/** Valeur d'une expression (+ - * / ^, parenthèses, % = /100, virgule décimale, × ÷ −) ; null si illisible. */
export function calculerExpression(source: string): number | null {
  const s = source
    .replace(/\s+/g, '')
    .replace(/[×xX·]/g, '*')
    .replace(/[÷:]/g, '/')
    .replace(/[−–]/g, '-')
    .replace(/(\d),(\d)/g, '$1.$2')
  let i = 0
  const nombre = (): number => {
    const m = /^\d+(\.\d+)?/.exec(s.slice(i))
    if (!m) throw new Error()
    i += m[0].length
    let v = Number(m[0])
    if (s[i] === '%') i++, (v /= 100)
    return v
  }
  const facteur = (): number => {
    if (s[i] === '-') return i++, -facteur()
    if (s[i] === '+') return i++, facteur()
    let v: number
    if (s[i] === '(') {
      i++
      v = somme()
      if (s[i] !== ')') throw new Error()
      i++
    } else v = nombre()
    if (s[i] === '^') i++, (v = v ** facteur())
    return v
  }
  const produit = (): number => {
    let v = facteur()
    while (s[i] === '*' || s[i] === '/') {
      const o = s[i++]
      const w = facteur()
      v = o === '*' ? v * w : v / w
    }
    return v
  }
  const somme = (): number => {
    let v = produit()
    while (s[i] === '+' || s[i] === '-') {
      const o = s[i++]
      const w = produit()
      v = o === '+' ? v + w : v - w
    }
    return v
  }
  try {
    if (!s) return null
    const v = somme()
    return i === s.length && Number.isFinite(v) ? v : null
  } catch {
    return null
  }
}

const nombreFr = (v: number) => String(Number(v.toFixed(10))).replace('.', ',')

const JOURS_FR = ['dimanche', 'lundi', 'mardi', 'mercredi', 'jeudi', 'vendredi', 'samedi']

/** Le jour que la demande désigne (« demain », « mardi », « ce soir »…), à minuit ; null si elle n'en dit rien. */
function jourVoulu(demande: string, m: Date): Date | null {
  const s = demande.toLowerCase()
  const jour = (k: number) => new Date(m.getFullYear(), m.getMonth(), m.getDate() + k)
  if (/apr[eè]s-demain/.test(s)) return jour(2)
  if (/\bdemain\b/.test(s)) return jour(1)
  if (/aujourd'?hui|\bce soir\b|\bce matin\b|cet apr[eè]s-midi|cette nuit|tout [àa] l'heure/.test(s)) return jour(0)
  const w = /\b(lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)\b/.exec(s)
  if (!w) return null
  const k = (JOURS_FR.indexOf(w[1]) - m.getDay() + 7) % 7
  return jour(k || 7) // « mardi » : le prochain mardi (jamais aujourd'hui)
}

/** L'heure que la demande donne (« à 9 h », « 18h30 », « 21:00 », « midi ») ; null sinon. */
function heureVoulue(demande: string): [number, number] | null {
  const s = demande.toLowerCase()
  if (/\bmidi\b/.test(s)) return [12, 0]
  if (/\bminuit\b/.test(s)) return [0, 0]
  const h = /\b(\d{1,2})\s*(?:h|heures?)\s*(\d{2})?(?![\d])|\b(\d{1,2}):(\d{2})\b/.exec(s)
  if (!h) return null
  let hh = Number(h[1] ?? h[3])
  const mm = Number(h[2] ?? h[4] ?? 0)
  if (hh > 23 || mm > 59) return null
  if (hh < 12 && /du soir|de l'apr[eè]s-midi|\bpm\b/.test(s)) hh += 12
  return [hh, mm]
}

/** « dans 20 minutes », « dans 2 h » : le délai en millisecondes ; null sinon. */
function delaiVoulu(demande: string): number | null {
  const s = demande.toLowerCase()
  if (/\bdans\s+une\s+demi-heure\b/.test(s)) return 30 * 60_000
  if (/\bdans\s+un\s+quart\s+d'heure\b/.test(s)) return 15 * 60_000
  if (/\bdans\s+(?:trois|3)\s+quarts\s+d'heure\b/.test(s)) return 45 * 60_000
  const d = /\bdans\s+(une|un|deux|trois|\d+(?:[.,]\d+)?)\s*(secondes?|s|minutes?|mn|min|heures?|h)\b(?:\s*(?:et\s+)?(demie|\d{1,2})\b)?/.exec(s)
  if (!d) return null
  const n = ({ une: 1, un: 1, deux: 2, trois: 3 } as Record<string, number>)[d[1]] ?? Number(d[1].replace(',', '.'))
  if (d[2].startsWith('h')) return (n * 60 + (d[3] === 'demie' ? 30 : Number(d[3] ?? 0))) * 60_000
  return n * (d[2].startsWith('s') ? 1_000 : 60_000)
}

/** Durée d'un minuteur que la demande donne (« de 10 minutes », « 1 h 30 ») en minutes ; null sinon. */
function dureeVoulue(demande: string): number | null {
  // « à 8 h », « vers 19 h 30 » : une heure de la journée, pas une durée ; plusieurs durées : la plus proche après
  // « minuteur » (« rappel à 8 h et minuteur de 25 minutes »)
  const toutes = [...demande.matchAll(/\b(\d+(?:[.,]\d+)?)\s*(secondes?|minutes?|mn|min|heures?|h)\b(?:\s*(\d{1,2})\b)?/gi)].filter(
    (d) => !/(?:\b(?:à|a|vers|avant|après|apres|jusqu'à|dès|des)|de \d+\s*h\s*(?:\d+)?\s*à)\s*$/i.test(demande.slice(0, d.index)),
  )
  if (!toutes.length) return null
  const repere = demande.search(/minuteur|chrono|timer|compte à rebours/i)
  const d = (repere >= 0 && toutes.find((x) => (x.index ?? 0) > repere)) || toutes[0]
  const n = Number(d[1].replace(',', '.'))
  const u = d[2].toLowerCase()
  return u.startsWith('s') ? n / 60 : u.startsWith('h') ? n * 60 + Number(d[3] ?? 0) : n
}

const adresseDe = (t: string) => /[^\s@<>«»"',;:]+@[^\s@<>«»"',;:]+\.[a-z]{2,}/i.exec(t)?.[0] ?? ''
/** Le numéro de téléphone que la demande contient, s'il n'y en a qu'un */
export function numeroDe(t: string): string {
  const trouves = [...t.matchAll(/(?:\+|\b)\d[\d .-]{7,}\d\b/g)].map((m) => numeroValide(m[0])).filter((n): n is string => !!n)
  return trouves.length === 1 ? trouves[0] : ''
}
function modeDe(t: string): string {
  if (/(?:^|\s)(à pied|en marchant|marcher)(?=$|[\s?!.,])/i.test(t)) return 'pied'
  if (/\ben v[ée]lo\b/i.test(t)) return 'velo'
  if (/\ben (transports?|m[ée]tro|bus|tram(way)?|train|rer)\b/i.test(t)) return 'transports'
  if (/\ben voiture\b/i.test(t)) return 'voiture'
  return ''
}

/** Le message qu'une demande décrit (« pour dire que j'arrive à 19 h 30 », « pour décaler mon rendez-vous à
 *  jeudi », « pour le remercier du repas »), écrit à la première personne ; '' si elle ne le dit pas assez. */
function messageDe(t: string): string {
  const fin = (x: string) => x.trim().replace(/[.!]*$/, '')
  let m = /\bpour (?:lui |leur )?(?:dire|pr[ée]venir|annoncer) (?:que |qu')(.+)$/i.exec(t)
  if (m) return `Bonjour, ${fin(m[1].replace(/^il /i, 'il ')).replace(/^j'/i, "j'")}.`
  m = /\bpour (?:le |la |les |lui |leur )?remercier (?:du |de la |de l'|des |pour (?:le |la |les )?)?(.+)$/i.exec(t)
  if (m) return `Bonjour, merci beaucoup pour ${/^(repas|dîner|diner|cadeau|accueil|aide)/i.test(m[1]) ? 'le ' : ''}${fin(m[1])} !`
  m = /\bpour (signaler|indiquer) (.+)$/i.exec(t)
  if (m) return `Bonjour, je vous signale ${fin(m[2])}. Merci de votre attention.`
  m = /\bpour (?:lui |leur |te |vous )?souhaiter (.+)$/iu.exec(t)
  if (m) return `Je te souhaite ${fin(m[1])} !`
  m = /\bpour (?:lui |leur |le |la |les |l')?([\p{L}]+er) (.+)$/iu.exec(t)
  if (m) return `Bonjour, je souhaiterais ${m[1].toLowerCase()} ${fin(m[2])}. Merci !`
  return ''
}

/** Action de secours : la demande est une action simple et sans ambiguïté, mais le modèle (petit) ne l'a pas faite
 *  même relancé : l'appli prépare l'appel elle-même, à partir de la demande seule (comme un assistant vocal), parmi
 *  les outils proposés. null : rien de sûr. */
export function appelDeSecours(demande: string, proposes: unknown[], maintenant = new Date(), contexte = demande): AppelOutil | null {
  const noms = new Set(proposes.map((o) => (o as { function: { name: string } }).function.name))
  const appel = (name: string, args: Record<string, unknown>): AppelOutil => ({ function: { name, arguments: args } })
  const t = demande.replace(/[’‘]/g, "'").replace(/[?!.]+\s*$/, '').trim()
  const majuscule = (x: string) => x.charAt(0).toUpperCase() + x.slice(1)
  if (noms.has('appeler') && numeroDe(t)) return appel('appeler', { numero: numeroDe(t) })
  if (noms.has('minuteur')) {
    const m = delaiVoulu(t) !== null ? delaiVoulu(t)! / 60_000 : dureeVoulue(t)
    const pour = /\bpour (?:les |le |la |l')?(.+)$/i.exec(t)?.[1] ?? ''
    if (m && m > 0) return appel('minuteur', { minutes: m, texte: pour })
  }
  if (noms.has('creer_rappel')) {
    // « Rappelle-moi demain à 9 h d'appeler le garage », « Mets-moi un rappel lundi à 8 h : sortir les poubelles »
    const reste = sansMoments(t.replace(/^.*?(?<![\p{L}])(?:rappelle[- ]moi|rappeler|rappel)(?![\p{L}])\s*/iu, ''))
    const objet = /:\s*(.+)$/.exec(t)?.[1] ?? /(?:^|\s)(?:de |d'|qu'|que |pour )(.+)$/i.exec(reste)?.[1]
    const r = reparerAppel(appel('creer_rappel', { texte: '', quand: '' }), t, maintenant)
    const quand = String(argumentsDe(r).quand ?? '')
    if (quand && objet?.trim()) return appel('creer_rappel', { texte: sansMoments(objet).trim(), quand })
  }
  if (noms.has('ajouter_agenda')) {
    // « Ajoute à mon agenda un cours de yoga lundi de 9 h à 10 h » : le titre est ce qui reste sans le verbe, l'agenda,
    // le jour et les heures ; « ajoute-la à mon agenda » : l'objet d'une autre partie de la demande (« la réunion »)
    const nettoyer = (x: string) =>
      sansMoments(
        x
          .replace(/^.*?(?<![\p{L}])(?:ajoute|ajouter|note|noter|mets|mettre|inscris|programme|planifie|pr[ée]pare|organise)(?:-(?:le|la|les|moi))?\s+/iu, '')
          .replace(/(?<![\p{L}])(?:à|a|dans|sur)\s+(?:mon|l')\s*(?:agenda|calendrier)(?![\p{L}])/giu, ''),
      )
        .replace(/(?<![\p{L}])(?:au|à la|à l')\s+[\p{L}' -]+$/iu, '')
        .replace(/(?<![\p{L}])(?:de|du|d')\s*$/iu, '')
        .replace(/\s+/g, ' ')
        .replace(/^(?:(?:une|un|le|la|les)\s+|l')/i, '')
        .trim()
    let titre = nettoyer(t)
    if (titre.length < 3 || /^[a-zà-ÿ]+-(?:la|le|les)\b/i.test(t.replace(/^.*?(?<![\p{L}])(ajoute|note|mets|inscris)/iu, '$1'))) {
      const autre = clauses(contexte).find((c) => !/\b(agenda|calendrier)\b/i.test(c))
      if (autre) titre = nettoyer(autre)
    }
    const lieu = /(?<![\p{L}])(?:au|à la|à l')\s+([\p{L}' -]+)$/iu.exec(sansMoments(t))?.[1]?.trim()
    const r = reparerAppel(appel('ajouter_agenda', { titre, debut: '' }), t, maintenant)
    const debut = String(argumentsDe(r).debut ?? '')
    if (debut && titre.length >= 3) return appel('ajouter_agenda', { ...argumentsDe(r), titre: majuscule(titre), ...(lieu ? { lieu: majuscule(lieu) } : {}) })
  }
  if (noms.has('itineraire')) {
    const m = /\b(?:aller|me rendre|rendre|venir|trajet|itin[ée]raire|chemin|route|guide|emm[eè]ne|conduis|direction)\b.*?(?:^|\s)(?:à|au|aux|vers|chez|jusqu'à|jusqu'au|pour)\s+(.+)$/i.exec(t)
    const destination = m?.[1].replace(/(?:^|\s)(à pied|en marchant|en v[ée]lo|en voiture|en (transports?( en commun)?|m[ée]tro|bus|tram(way)?|train|rer))(?=$|[\s?!.,])/gi, '').trim()
    if (destination) return appel('itineraire', { destination, ...(modeDe(t) ? { mode: modeDe(t) } : {}) })
  }
  if (noms.has('meteo')) {
    const v = /(?:^|\s)(?:à|a|sur|pour|de|du|en)\s+([A-ZÀ-Ý][\p{L}'-]+(?:[ -][A-ZÀ-Ý][\p{L}'-]+)*)/u.exec(t)
    if (v) return appel('meteo', { ville: v[1] })
  }
  if (noms.has('chercher_web')) {
    // la recherche : la demande elle-même, sans « cherche sur internet »
    const question = t.replace(/^(?:peux-tu |pourrais-tu )?(?:fais(?: une)? recherches? |cherche(?:r)? |recherche(?:r)? )(?:sur (?:internet|le web) )?(?:sur |pour )?/i, '').trim()
    if (question.length >= 3) return appel('chercher_web', { question })
  }
  if (noms.has('envoyer_sms') || noms.has('ecrire_mail')) {
    let texte = messageDe(t)
    // « …, et envoie un SMS au 06… pour prévenir » : le message dit ce que le reste de la demande prépare
    if (!texte && /\bpour (?:le |la |les |l'|lui |leur )?(?:pr[ée]venir|informer|confirmer|dire|annoncer|signaler)\s*$/i.test(t)) {
      const autre = clauses(contexte).find((c) => !/\b(sms|texto|message|e-?mail|mail|courriel)\b/i.test(c))
      if (autre) texte = `Bonjour, je te préviens : ${autre.replace(/^\S+?(?:-(?:moi|la|le|les))?\s+/u, '').replace(/(?<![\p{L}])(?:à|a|dans|sur)\s+(?:mon|l')\s*(?:agenda|calendrier)(?![\p{L}])/giu, '').replace(/\s+/g, ' ').trim()}.`
    }
    if (texte) {
      if (noms.has('envoyer_sms')) return appel('envoyer_sms', { texte, ...(numeroDe(contexte) ? { numero: numeroDe(contexte) } : {}) })
      if (adresseDe(contexte)) return appel('ecrire_mail', { a: adresseDe(contexte), sujet: majuscule(texte.split(/[.!:]/)[0].replace(/^Bonjour,\s*/, '').trim().slice(0, 80)), texte })
    }
  }
  if (noms.has('creer_pdf') || noms.has('creer_fichier')) {
    // le contenu est dans la demande : un texte cité, ou une liste après « : » (« un PDF de ma liste de courses :
    // œufs, farine, lait ») ; un document à rédiger (lettre, planning) reste au modèle
    const cite = /«\s*([^»]+?)\s*»|"([^"]+)"/.exec(t)
    const apres = /:\s*(.+)$/.exec(t.replace(/«[^»]*»|"[^"]*"/g, ''))?.[1]
    const elements = apres ? apres.split(/\s*[,;]\s*|\s+et\s+(?=[^,;]+$)/).map((x) => x.trim()).filter(Boolean) : []
    const sujet = /\b(?:pdf|fichier(?: texte| csv)?|csv|document)\s+(?:de |du |des |d'|avec |pour |sur )(?:mon |ma |mes |le |la |les |l'|un |une )?([^:«"]+?)\s*(?::|«|"|$)/i.exec(t)?.[1]?.trim()
    const titre = majuscule(sujet || (cite ? 'Document' : 'Liste'))
    if (noms.has('creer_pdf') && /\bpdf\b/i.test(t) && (cite || elements.length >= 2)) {
      const contenu = cite ? (cite[1] ?? cite[2]) : elements.map((x) => `- ${x}`).join('\n')
      return appel('creer_pdf', { titre, contenu })
    }
    if (noms.has('creer_fichier') && (cite || elements.length >= 2)) {
      const csv = /\bcsv\b|tableur/i.test(t)
      const nom = `${(sujet || 'liste').replace(/\s+/g, '-').toLowerCase().slice(0, 40)}.${csv ? 'csv' : 'txt'}`
      const ligne = (x: string) => {
        const m = /^(.*?)\s*:?\s*(-?\d+(?:[.,]\d+)?)\s*(€|eur|euros?)?$/i.exec(x)
        return m ? `${m[1].trim()};${m[2].replace(',', '.')}` : x
      }
      const contenu = cite ? (cite[1] ?? cite[2]) : csv ? ['Libellé;Valeur', ...elements.map(ligne)].join('\n') : elements.map((x) => `- ${x}`).join('\n')
      return appel('creer_fichier', { nom, contenu })
    }
  }
  if (noms.has('ouvrir_appli')) {
    const a = /\b(?:ouvre|ouvrir|lance|lancer|d[ée]marre)\s+(?:l'appli(?:cation)?\s+|l'app\s+|l'application\s+)?(.+)$/i.exec(t)
    if (a?.[1]) return appel('ouvrir_appli', { nom: a[1].replace(/\s+s'il te pla[iî]t$/i, '').trim() })
  }
  return null
}

/** Le texte sans ses jours et ses heures (« demain », « lundi prochain », « à 9 h 30 », « de 9 h à 10 h », « dans
 *  20 minutes ») */
function sansMoments(t: string): string {
  return t
    .replace(MOMENT, ' ')
    .replace(/(?<![\p{L}])(?:de|à|a|vers|jusqu'à|dès)\s+\d{1,2}\s*(?:h|heures?|:)\s*(?:\d{2})?(?![\p{L}\d])/giu, ' ')
    .replace(/(?<![\p{L}])(?:à|a|vers)\s+(?:midi|minuit)(?![\p{L}])/giu, ' ')
    .replace(/(?<![\p{L}])dans\s+\d+\s*(?:secondes?|minutes?|min|heures?|h|jours?)(?:\s*\d{1,2})?(?![\p{L}])/giu, ' ')
    .replace(/\s+([,.;:])/g, '$1')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Répare un appel dont la date, l'heure ou la durée contredit ce que l'utilisateur a écrit (« demain à 9 h »,
 *  « mardi », « dans 20 minutes », « un minuteur de 10 minutes ») : l'appli connaît la date, le modèle peut se tromper.
 *  Ce que la demande ne précise pas reste tel que le modèle l'a donné. */
export function reparerAppel(appel: AppelOutil, demande: string, maintenant = new Date(), paroles = demande): AppelOutil {
  if (!demande) return appel
  const nom = appel.function.name
  const a = argumentsDe(appel)
  // dates, heures, durées et moyen de transport : ceux de la partie de la demande qui réclame cet outil
  const partie = clausePour(demande, nom)
  const avec = (cle: string, valeur: unknown): AppelOutil => ({ ...appel, function: { name: nom, arguments: { ...a, [cle]: valeur } } })
  // SMS avec un numéro que l'utilisateur n'a jamais écrit : inventé, retiré (il choisira le destinataire lui-même)
  if (nom === 'envoyer_sms' && chaine(a.numero) && !numeroDonne(chaine(a.numero, 40), paroles)) return avec('numero', '')
  // ce que la demande donne elle-même et que le modèle a oublié : l'adresse e-mail, le numéro, le moyen de transport
  if (nom === 'ecrire_mail' && !chaine(a.a) && adresseDe(demande)) return avec('a', adresseDe(demande))
  if ((nom === 'appeler' || nom === 'envoyer_sms') && !chaine(a.numero) && numeroDe(demande)) return avec('numero', numeroDe(demande))
  if (nom === 'itineraire' && modeDe(partie) && chaine(a.mode) !== modeDe(partie)) return avec('mode', modeDe(partie))
  const champ = nom === 'creer_rappel' ? 'quand' : nom === 'ajouter_agenda' ? 'debut' : null
  if (champ) {
    const delai = delaiVoulu(partie)
    let voulu: Date | null = null
    if (delai !== null) voulu = new Date(maintenant.getTime() + delai)
    else {
      const jour = jourVoulu(partie, maintenant)
      const heure = heureVoulue(partie)
      if (!jour && !heure) return appel
      const actuel = lireHeure(a[champ], maintenant)
      const base = jour ?? actuel ?? maintenant
      const h = heure ?? (actuel ? [actuel.getHours(), actuel.getMinutes()] : null)
      if (!h) return appel
      voulu = new Date(base.getFullYear(), base.getMonth(), base.getDate(), h[0], h[1])
      if (!jour && voulu.getTime() <= maintenant.getTime()) voulu.setDate(voulu.getDate() + 1)
    }
    const plage = nom === 'ajouter_agenda' ? /\bde\s+\d{1,2}\s*h(?:\s*\d{2})?\s*(?:à|a|jusqu'à)\s+(\d{1,2})\s*h\s*(\d{2})?/i.exec(partie) : null
    if (plage) {
      const f = new Date(voulu.getFullYear(), voulu.getMonth(), voulu.getDate(), Number(plage[1]), Number(plage[2] ?? 0))
      if (f > voulu && (chaine(a[champ]) !== aIso(voulu) || chaine(a.fin) !== aIso(f)))
        return { ...appel, function: { name: nom, arguments: { ...a, [champ]: aIso(voulu), fin: aIso(f) } } }
    }
    return chaine(a[champ]) === aIso(voulu) ? appel : avec(champ, aIso(voulu))
  }
  if (nom === 'minuteur') {
    const delai = delaiVoulu(partie)
    const minutes = delai !== null ? delai / 60_000 : dureeVoulue(partie)
    return minutes && minutes > 0 && Number(a.minutes) !== minutes ? avec('minutes', minutes) : appel
  }
  return appel
}

const MOTS_COMMANDE = new Set(
  'écris ecris écrire envoie envoyer prépare préparer rédige rédiger message messages court courte poli polie gentil gentille petit petite texto pour avec dans sans mais très bien merci'.split(' '),
)

/** Un message rédigé (SMS, e-mail) qui ne reprend presque rien de la demande : le modèle l'a écrit à côté. Mots de la
 *  demande d'au moins 5 lettres, hors mots de commande et adresses, comparés par leurs 5 premières lettres ; trois au
 *  moins, et un quart au plus retrouvés : l'erreur est rendue au modèle, qui réécrit. */
function horsSujet(redige: string, demande: string | undefined, quoi: string): string | null {
  if (!demande) return null
  const racine = (m: string) => m.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').slice(0, 5)
  const mots = [...new Set(demande.replace(/\S+@\S+/g, ' ').match(/[\p{L}]{5,}/gu) ?? [])].filter((m) => !MOTS_COMMANDE.has(m.toLowerCase()) && !/^(e-?mail|sms)$/i.test(m))
  if (mots.length < 3) return null
  const dans = new Set((redige.match(/[\p{L}]{5,}/gu) ?? []).map(racine))
  const retrouves = mots.filter((m) => dans.has(racine(m))).length
  const erreur = `${quoi} ne dit pas ce que l'utilisateur a demandé (« ${demande.slice(0, 200)} ») : réécris-le pour qu'il le dise clairement.`
  if (retrouves / mots.length <= 0.25) return erreur
  // le but du message (« pour décaler », « pour le remercier ») doit y être, lui ou un mot de même sens
  const but = /\bpour (?:le |la |les |lui |leur |l'|me |te )?([\p{L}]{4,})/iu.exec(demande)?.[1]
  const groupe = but && BUTS.find((g) => g.some((m) => racine(m) === racine(but)))
  return groupe && !groupe.some((m) => dans.has(racine(m)) || redige.toLowerCase().includes(m.slice(0, 5))) ? erreur : null
}

/** Buts d'un message et les mots qui les disent (comparés par leurs 5 premières lettres) */
const BUTS = [
  ['décaler', 'reporter', 'déplacer', 'repousser', 'avancer', 'changer', 'modifier', 'remettre'],
  ['annuler', 'annulation', 'décommander'],
  ['résilier', 'résiliation', 'annuler', 'arrêter', 'mettre fin', 'désabonner'],
  ['confirmer', 'confirmation'],
  ['remercier', 'merci', 'remerciements'],
  ['excuser', 'excuses', 'désolé', 'désolée', 'pardon'],
  ['prévenir', 'informer', 'signaler'],
  ['inviter', 'invitation'],
  ['féliciter', 'félicitations', 'bravo'],
]

/** Ce qu'un appel doit respecter avant d'être exécuté (l'appli le vérifie, le modèle reçoit l'erreur et corrige) :
 *  champs présents, numéro et ville donnés par l'utilisateur, date à venir, adresses valables. null : appel valable.
 *  Même règles que executer, sans rien exécuter (le banc s'en sert aussi). */
export function validerAppel(appel: AppelOutil, ctx: { demande?: string; paroles?: string; ville?: string; maintenant?: Date } = {}): string | null {
  const a = argumentsDe(appel)
  const maintenant = (ctx.maintenant ?? new Date()).getTime()
  switch (appel.function.name) {
    case 'chercher_web':
      return chaine(a.question) ? null : 'Paramètre « question » manquant.'
    case 'meteo':
      return chaine(a.ville) || ctx.ville ? null : "Ville inconnue : demande à l'utilisateur dans quelle ville il est."
    case 'lire_page':
    case 'ouvrir_lien':
      return urlWeb(chaine(a.url)) ? null : 'Adresse invalide : une adresse complète en https:// est attendue.'
    case 'itineraire':
      return chaine(a.destination) ? null : 'Destination manquante.'
    case 'appeler': {
      const numero = numeroValide(chaine(a.numero, 40))
      if (!numero) return "Numéro invalide ou manquant : demande-le à l'utilisateur (tu n'as pas accès aux contacts)."
      return numeroDonne(numero, ctx.paroles ?? ctx.demande) ? null : "Ce numéro n'a pas été donné par l'utilisateur : demande-lui le numéro (n'en invente jamais)."
    }
    case 'envoyer_sms': {
      if (!chaine(a.texte)) return 'Texte du SMS manquant.'
      if (chaine(a.numero) && numeroValide(chaine(a.numero, 40)) === null) return 'Numéro invalide.'
      return horsSujet(chaine(a.texte, 1500), ctx.demande && clausePour(ctx.demande, 'envoyer_sms'), 'Le SMS')
    }
    case 'ecrire_mail': {
      if (!chaine(a.sujet) || !chaine(a.texte)) return "Objet ou texte de l'e-mail manquant."
      const vers = chaine(a.a, 200)
      if (vers && !/^[^\s@,;?&]+@[^\s@,;?&]+\.[^\s@,;?&]+$/.test(vers)) return 'Adresse e-mail invalide.'
      return horsSujet(`${chaine(a.sujet)} ${chaine(a.texte, 6000)}`, ctx.demande && clausePour(ctx.demande, 'ecrire_mail'), "L'e-mail")
    }
    case 'creer_rappel': {
      if (!chaine(a.texte)) return 'Texte du rappel manquant.'
      const d = lireHeure(a.quand, new Date(maintenant))
      if (!d) return 'Heure invalide : utilise le format AAAA-MM-JJTHH:MM (heure locale).'
      return d.getTime() < maintenant + 5_000 ? `Cette heure est déjà passée (${aIso(d)}) : vérifie avec les repères.` : null
    }
    case 'minuteur': {
      const m = Number(a.minutes)
      return Number.isFinite(m) && m > 0 && m <= 24 * 60 ? null : 'Durée invalide : un nombre de minutes entre 0 et 1440.'
    }
    case 'ajouter_agenda':
      return chaine(a.titre) && lireHeure(a.debut, new Date(maintenant)) ? null : 'Titre ou début invalide (format AAAA-MM-JJTHH:MM, heure locale).'
    case 'ouvrir_appli':
      return chaine(a.nom) ? null : "Nom de l'application manquant."
    case 'creer_pdf':
      return chaine(a.contenu, 200000).length >= 2 ? null : 'Contenu du document manquant : donne tout le texte du PDF dans « contenu ».'
    case 'creer_fichier':
      return chaine(a.contenu, 200000).length >= 1 ? null : 'Contenu du fichier manquant.'
    case 'calculer':
      return calculerExpression(chaine(a.expression, 300)) === null ? 'Expression illisible : des nombres, + - * /, des parenthèses (les nombres de la question et les opérations qu’elle demande).' : null
    default:
      return `Outil inconnu : ${appel.function.name}.`
  }
}

const ACTIONS = new Set(['itineraire', 'appeler', 'envoyer_sms', 'ecrire_mail', 'creer_rappel', 'minuteur', 'ajouter_agenda', 'ouvrir_appli', 'meteo', 'chercher_web', 'creer_pdf', 'creer_fichier'])

// ---------- ce que voit l'utilisateur

export type Source = { titre: string; url: string; source?: string }
export type Action =
  | { type: 'lien'; libelle: string; url: string; icone: NomAction }
  | { type: 'appli'; libelle: string; cible: string; auto: boolean }
  | { type: 'agenda'; libelle: string; titre: string; debut: number; fin: number; lieu?: string }
  | { type: 'rappel'; libelle: string; id: string; quand: number }
  | { type: 'fichier'; libelle: string; nom: string; mime: string; base64: string }
export type NomAction = 'carte' | 'telephone' | 'message' | 'mail' | 'lien'
export type Etape = { id: string; outil: string; titre: string; etat: 'encours' | 'ok' | 'echec'; detail?: string; sources?: Source[]; action?: Action }

// ---------- heures

const deux = (n: number) => String(n).padStart(2, '0')
export const aIso = (d: Date) => `${d.getFullYear()}-${deux(d.getMonth() + 1)}-${deux(d.getDate())}T${deux(d.getHours())}:${deux(d.getMinutes())}`

/** « 2026-11-28T09:00 » (heure locale), « 2026-11-28 09:00 », ou « 09:00 » seule (aujourd'hui, sinon demain). */
export function lireHeure(v: unknown, maintenant = new Date()): Date | null {
  const t = String(v ?? '').trim()
  const complet = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{1,2})[:h](\d{2})(?::\d{2}(?:\.\d+)?)?)?$/.exec(t)
  if (complet) {
    const [, a, m, j, h = '9', min = '00'] = complet
    const d = new Date(Number(a), Number(m) - 1, Number(j), Number(h), Number(min))
    return Number.isNaN(d.getTime()) || d.getMonth() !== Number(m) - 1 || Number(h) > 23 || Number(min) > 59 ? null : d
  }
  const heure = /^(\d{1,2})[:h](\d{2})?$/.exec(t)
  if (heure) {
    if (Number(heure[1]) > 23 || Number(heure[2] ?? 0) > 59) return null
    const d = new Date(maintenant)
    d.setHours(Number(heure[1]), Number(heure[2] ?? 0), 0, 0)
    if (d.getTime() <= maintenant.getTime()) d.setDate(d.getDate() + 1)
    return d
  }
  // Heure avec décalage (« Z », « +01:00 ») : JavaScript la lit telle quelle
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})$/.test(t)) {
    const d = new Date(t)
    return Number.isNaN(d.getTime()) ? null : d
  }
  return null
}

const JOUR_HEURE = new Intl.DateTimeFormat('fr-FR', { weekday: 'long', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' })
export const joliMoment = (t: number, maintenant = new Date()) => {
  const d = new Date(t)
  const demain = new Date(maintenant.getFullYear(), maintenant.getMonth(), maintenant.getDate() + 1)
  if (d.toDateString() === maintenant.toDateString()) return `aujourd’hui à ${HEURES.format(d)}`
  if (d.toDateString() === demain.toDateString()) return `demain à ${HEURES.format(d)}`
  return JOUR_HEURE.format(d)
}

// ---------- applis connues (iPhone : schéma d'URL, déclaré dans Info.plist ; Android : nom du paquet)

type Appli = { noms: string[]; nom: string; ios?: string; android?: string }
const APPLIS: Appli[] = [
  { nom: 'Plans', noms: ['plans', 'apple plans', 'maps', 'apple maps', 'cartes'], ios: 'maps://' },
  { nom: 'Google Maps', noms: ['google maps', 'gmaps'], ios: 'comgooglemaps://', android: 'com.google.android.apps.maps' },
  { nom: 'Waze', noms: ['waze'], ios: 'waze://', android: 'com.waze' },
  { nom: 'WhatsApp', noms: ['whatsapp', 'whats app'], ios: 'whatsapp://', android: 'com.whatsapp' },
  { nom: 'Spotify', noms: ['spotify'], ios: 'spotify:', android: 'com.spotify.music' },
  { nom: 'Deezer', noms: ['deezer'], ios: 'deezer://', android: 'deezer.android.app' },
  { nom: 'YouTube', noms: ['youtube', 'you tube'], ios: 'youtube://', android: 'com.google.android.youtube' },
  { nom: 'Netflix', noms: ['netflix'], ios: 'nflx://', android: 'com.netflix.mediaclient' },
  { nom: 'Instagram', noms: ['instagram', 'insta'], ios: 'instagram://', android: 'com.instagram.android' },
  { nom: 'Snapchat', noms: ['snapchat', 'snap'], ios: 'snapchat://', android: 'com.snapchat.android' },
  { nom: 'TikTok', noms: ['tiktok', 'tik tok'], ios: 'tiktok://', android: 'com.zhiliaoapp.musically' },
  { nom: 'Messenger', noms: ['messenger'], ios: 'fb-messenger://', android: 'com.facebook.orca' },
  { nom: 'Facebook', noms: ['facebook', 'fb'], ios: 'fb://', android: 'com.facebook.katana' },
  { nom: 'X', noms: ['x', 'twitter'], ios: 'twitter://', android: 'com.twitter.android' },
  { nom: 'Telegram', noms: ['telegram'], ios: 'tg://', android: 'org.telegram.messenger' },
  { nom: 'Signal', noms: ['signal'], ios: 'sgnl://', android: 'org.thoughtcrime.securesms' },
  { nom: 'Discord', noms: ['discord'], ios: 'discord://', android: 'com.discord' },
  { nom: 'Gmail', noms: ['gmail'], ios: 'googlegmail://', android: 'com.google.android.gm' },
  { nom: 'Uber', noms: ['uber'], ios: 'uber://', android: 'com.ubercab' },
  { nom: 'LinkedIn', noms: ['linkedin'], ios: 'linkedin://', android: 'com.linkedin.android' },
  { nom: 'Reddit', noms: ['reddit'], ios: 'reddit://', android: 'com.reddit.frontpage' },
  { nom: 'Twitch', noms: ['twitch'], ios: 'twitch://', android: 'tv.twitch.android.app' },
  { nom: 'Mail', noms: ['mail', 'mails', 'courriel'], ios: 'message://' },
  { nom: 'Calendrier', noms: ['calendrier', 'agenda'], ios: 'calshow://' },
  { nom: 'Photos', noms: ['photos', 'galerie'], ios: 'photos-redirect://' },
  { nom: 'Musique', noms: ['musique', 'apple music', 'music'], ios: 'music://' },
  { nom: 'Notes', noms: ['notes'], ios: 'mobilenotes://' },
  { nom: 'App Store', noms: ['app store', 'appstore'], ios: 'itms-apps://' },
  { nom: 'Play Store', noms: ['play store', 'google play'], android: 'com.android.vending' },
]
/** Schémas à déclarer dans LSApplicationQueriesSchemes (Info.plist) pour savoir si l'appli est installée. */
export const SCHEMAS_IOS = APPLIS.flatMap((a) => (a.ios ? [a.ios.replace(/:(\/\/)?$/, '')] : []))

export const plier = (t: string) =>
  t
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/^(l'|l’|la |le |les |l )/, '')
    .replace(/^(appli|application|app) /, '')
    .replace(/\s+/g, ' ')
    .trim()

/** L'appli connue qui porte ce nom (« Spotify », « l'appli Waze »), sinon undefined. */
export function appliConnue(nom: string): Appli | undefined {
  const n = plier(nom)
  return APPLIS.find((a) => a.noms.includes(n)) ?? APPLIS.find((a) => a.noms.some((x) => x.length > 3 && (n.includes(x) || (n.length > 3 && x.includes(n)))))
}

/** Trouve l'appli : table des applis connues, puis (Android) les applis installées, par leur nom. */
async function trouverAppli(nom: string): Promise<{ nom: string; cible: string } | null> {
  const connue = appliConnue(nom)
  if (plateforme === 'ios') {
    if (!connue?.ios) return null
    return (await peutOuvrir(connue.ios)) ? { nom: connue.nom, cible: connue.ios } : null
  }
  if (plateforme === 'android') {
    const trouvee = await chercherAppli(plier(nom), connue?.android)
    return trouvee ? { nom: trouvee.nom, cible: trouvee.paquet } : null
  }
  return null
}

// ---------- rappels programmés (gardés sur le téléphone pour la liste des réglages)

export type Rappel = { id: string; texte: string; quand: number }
const CLE_RAPPELS = 'lumen.rappels'
export function rappels(): Rappel[] {
  try {
    const l = JSON.parse(localStorage.getItem(CLE_RAPPELS) ?? '[]') as Rappel[]
    return l.filter((r) => r.quand > Date.now() - 60_000).sort((a, b) => a.quand - b.quand)
  } catch {
    return []
  }
}
const garderRappels = (l: Rappel[]) => {
  try {
    localStorage.setItem(CLE_RAPPELS, JSON.stringify(l.slice(-100)))
  } catch {
    /* rien */
  }
}
export async function supprimerRappel(id: string) {
  await annulerRappel(id).catch(() => undefined)
  garderRappels(rappels().filter((r) => r.id !== id))
}

async function rappeler(texte: string, quand: number, titre: string): Promise<{ ok: boolean; id: string; message?: string }> {
  const id = `rappel-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`
  const r = await programmerRappel({ id, titre, texte, quand })
  if (!r.ok) return { ok: false, id, message: r.message }
  garderRappels([...rappels(), { id, texte: `${titre} : ${texte}`, quand }])
  return { ok: true, id }
}

// ---------- exécution

/** paroles : ce que l'utilisateur a écrit dans la discussion ; un numéro qui n'y figure pas a été inventé par le
 *  modèle : il n'est jamais utilisé (appel refusé, SMS sans destinataire). */
export type Contexte = {
  connexion: Pick<Connexion, 'rechercheWeb' | 'pageWeb'>
  ville: string
  signal: AbortSignal
  paroles?: string
  /** la dernière demande de l'utilisateur, telle qu'il l'a écrite : sert à réparer une date ou une durée (reparerAppel) */
  demande?: string
  /** L'ordinateur, si ce téléphone a la permission d'y agir : outils exécutés là-bas ; dossier : dossier de travail
   *  (gardé d'un appel à l'autre de la discussion). */
  pc?: { dossier: string; outil: Connexion['outilPc'] }
  /** Demande à l'utilisateur, sur le téléphone, d'accepter une action sur l'ordinateur (false : refusée ou arrêtée). */
  approuver?: (appel: AppelOutil) => Promise<boolean>
}

/** Nom du fichier au bout d'un chemin (Windows ou non). */
const nomFichier = (p: string) => p.split(/[\\/]/).filter(Boolean).pop() ?? p

/** Un outil de l'ordinateur : accepté d'abord sur le téléphone (sauf lectures), puis exécuté là-bas. */
async function executerPc(appel: AppelOutil, ctx: Contexte): Promise<Resultat> {
  const nom = appel.function.name
  const a = argumentsDe(appel)
  const etape: Etape = { id: `${nom}-${Math.random().toString(36).slice(2, 8)}`, outil: nom, titre: titreEtape(appel), etat: 'ok' }
  const rate = (texte: string, detail = texte): Resultat => ({ texte, etape: { ...etape, etat: 'echec', detail } })
  if (!ctx.pc)
    return rate(
      "Pas d'accès à l'ordinateur depuis ce téléphone : la permission « Agir sur ce PC » se donne sur le PC (Lumen → Réglages → Accès depuis le téléphone). Dis-le à l'utilisateur.",
      'Permission non donnée sur le PC',
    )
  if (!pcSansAccord(nom, a) && !(ctx.approuver && (await ctx.approuver(appel)))) {
    if (ctx.signal.aborted) throw new DOMException('Arrêté', 'AbortError')
    return rate("L'utilisateur a refusé cette action sur l'ordinateur : ne la refais pas, demande-lui ce qu'il veut à la place.", 'Refusée')
  }
  const r = await ctx.pc.outil(nom, a, ctx.pc.dossier, ctx.signal)
  if (r.dossier) ctx.pc.dossier = r.dossier
  const sortie = r.output.length > 16_000 ? `${r.output.slice(0, 8000)}\n… (sortie coupée) …\n${r.output.slice(-8000)}` : r.output
  const ligne = r.output.trim().split('\n').filter(Boolean).pop()?.slice(0, 160)
  return { texte: sortie || (r.ok ? 'Fait (aucune sortie).' : 'Échec (aucune sortie).'), etape: { ...etape, etat: r.ok ? 'ok' : 'echec', detail: ligne } }
}

/** Le numéro figure-t-il dans ce qu'a écrit l'utilisateur ? (9 derniers chiffres : « 06… » et « +33 6… » sont pareils) */
export function numeroDonne(numero: string, paroles: string | undefined): boolean {
  if (paroles === undefined) return true
  const fin = numero.replace(/\D/g, '').slice(-9)
  return fin.length >= 3 && paroles.replace(/\D/g, '').includes(fin)
}
export type Resultat = { texte: string; etape: Etape }

const chaine = (v: unknown, max = 2000) => (typeof v === 'string' ? v.trim().slice(0, max) : typeof v === 'number' && Number.isFinite(v) ? String(v) : '')
const hote = (u: string) => {
  try {
    return new URL(u).hostname.replace(/^www\./, '')
  } catch {
    return u
  }
}
const urlWeb = (u: string) => {
  try {
    const x = new URL(u)
    return x.protocol === 'https:' || x.protocol === 'http:' ? x.href : null
  } catch {
    return null
  }
}

export function argumentsDe(appel: AppelOutil): Record<string, unknown> {
  const a = appel.function.arguments
  if (a && typeof a === 'object') return a as Record<string, unknown>
  try {
    const j = JSON.parse(String(a ?? '{}'))
    return j && typeof j === 'object' ? j : {}
  } catch {
    return {}
  }
}

/** Le titre de l'étape pendant qu'elle tourne (« Recherche : … »). */
export function titreEtape(appel: AppelOutil): string {
  const a = argumentsDe(appel)
  switch (appel.function.name) {
    case 'chercher_web':
      return `Recherche : ${chaine(a.question, 120)}`
    case 'lire_page':
      return `Lecture de ${hote(chaine(a.url))}`
    case 'meteo':
      return `Météo${chaine(a.ville) ? ` à ${chaine(a.ville, 80)}` : ''}`
    case 'itineraire':
      return `Itinéraire vers ${chaine(a.destination, 120)}`
    case 'appeler':
      return `Appel : ${chaine(a.nom, 60) || chaine(a.numero, 30)}`
    case 'envoyer_sms':
      return 'SMS'
    case 'ecrire_mail':
      return `E-mail : ${chaine(a.sujet, 100)}`
    case 'creer_rappel':
      return `Rappel : ${chaine(a.texte, 100)}`
    case 'minuteur':
      return `Minuteur de ${chaine(a.minutes, 10)} min`
    case 'ajouter_agenda':
      return `Agenda : ${chaine(a.titre, 100)}`
    case 'ouvrir_appli':
      return `Ouvrir ${chaine(a.nom, 60)}`
    case 'ouvrir_lien':
      return `Page : ${chaine(a.titre, 80) || hote(chaine(a.url))}`
    case 'calculer':
      return `Calcul : ${chaine(a.expression, 80)}`
    case 'creer_pdf':
      return `PDF : ${chaine(a.titre, 100) || 'document'}`
    case 'creer_fichier':
      return `Fichier : ${chaine(a.nom, 100)}`
    // sur l'ordinateur
    case 'run_command':
      return `PC › ${chaine(a.command, 90)}`
    case 'write_file':
      return `PC : écrit ${nomFichier(chaine(a.path, 400))}`
    case 'edit_file':
      return `PC : modifie ${nomFichier(chaine(a.path, 400))}`
    case 'read_file':
      return `PC : lit ${nomFichier(chaine(a.path, 400))}`
    case 'list_dir':
      return `PC : dossier ${chaine(a.path, 80) || '.'}`
    case 'set_working_dir':
      return `PC : travaille dans ${chaine(a.path, 80)}`
    case 'open':
      return `PC : ouvre ${chaine(a.target, 80)}`
    case 'vpn':
      return `VPN du PC : ${({ connect: `connexion${chaine(a.country) ? ` (${chaine(a.country, 30)})` : ''}`, disconnect: 'arrêt', new_ip: 'nouvelle adresse', status: 'état', countries: 'pays' } as Record<string, string>)[chaine(a.action)] ?? chaine(a.action, 20)}`
    default:
      return appel.function.name
  }
}

const MODES: Record<string, { ios: string; android: string; nom: string }> = {
  voiture: { ios: 'd', android: 'driving', nom: 'en voiture' },
  pied: { ios: 'w', android: 'walking', nom: 'à pied' },
  transports: { ios: 'r', android: 'transit', nom: 'en transports' },
  velo: { ios: 'c', android: 'bicycling', nom: 'à vélo' },
}

/** Numéro de téléphone seulement : jamais de code de service (*#…#, renvoi d'appel **21*…#) composé par l'IA. */
export const numeroValide = (n: string) => {
  const t = n.replace(/[\s.()-]/g, '')
  return /^\+?\d{2,15}$/.test(t) ? t : null
}

/**
 * Exécute un appel d'outil du modèle. Ne lève jamais (sauf arrêt demandé) : un échec devient un texte pour le modèle,
 * qui peut corriger ou l'expliquer, et une étape « échec » pour l'utilisateur.
 */
export async function executer(appel: AppelOutil, ctx: Contexte): Promise<Resultat> {
  if (estOutilPc(appel.function.name))
    try {
      return await executerPc(appel, ctx)
    } catch (e) {
      if (ctx.signal.aborted) throw e
      const m = (e as Error).message || String(e)
      return { texte: `Échec sur l'ordinateur : ${m}`, etape: { id: `${appel.function.name}-x`, outil: appel.function.name, titre: titreEtape(appel), etat: 'echec', detail: m.slice(0, 160) } }
    }
  appel = reparerAppel(appel, ctx.demande ?? '', new Date(), ctx.paroles ?? ctx.demande)
  const nom = appel.function.name
  const a = argumentsDe(appel)
  const etape: Etape = { id: `${nom}-${Math.random().toString(36).slice(2, 8)}`, outil: nom, titre: titreEtape(appel), etat: 'ok' }
  const rate = (texte: string, detail = texte): Resultat => ({ texte, etape: { ...etape, etat: 'echec', detail } })
  const invalide = validerAppel(appel, { demande: ctx.demande, paroles: ctx.paroles, ville: ctx.ville })
  if (invalide) return rate(invalide)
  try {
    switch (nom) {
      case 'chercher_web':
      case 'meteo': {
        const meteo = nom === 'meteo'
        const ville = chaine(a.ville, 100) || ctx.ville
        if (meteo && !ville) return rate("Ville inconnue : demande à l'utilisateur dans quelle ville il est (il peut aussi la renseigner dans les Réglages de l'appli).", 'Ville inconnue')
        const question = meteo ? `météo ${ville}` : chaine(a.question, 400)
        if (!question) return rate('Paramètre « question » manquant.')
        const r = await ctx.connexion.rechercheWeb({ question, ville: ville || undefined, meteo, max: 5 }, ctx.signal)
        const sources = r.resultats.slice(0, 8)
        return {
          texte: r.output,
          etape: { ...etape, etat: r.ok ? 'ok' : 'echec', sources, detail: meteo ? undefined : `${sources.length} résultat${sources.length > 1 ? 's' : ''}` },
        }
      }
      case 'lire_page': {
        const url = urlWeb(chaine(a.url))
        if (!url) return rate('Adresse invalide : une adresse complète en https:// est attendue.')
        const p = await ctx.connexion.pageWeb(url, ctx.signal)
        if (!p.ok) return rate(p.output, 'Page illisible')
        return { texte: p.output, etape: { ...etape, sources: [{ titre: p.titre || hote(p.url ?? url), url: p.url ?? url }] } }
      }
      case 'itineraire': {
        const destination = chaine(a.destination, 300)
        if (!destination) return rate('Destination manquante.')
        const mode = MODES[chaine(a.mode)] ?? MODES.voiture
        const url =
          plateforme === 'ios'
            ? `maps://?daddr=${encodeURIComponent(destination)}&dirflg=${mode.ios}`
            : `https://www.google.com/maps/dir/?api=1&destination=${encodeURIComponent(destination)}&travelmode=${mode.android}`
        return {
          texte: `Bouton prêt : itinéraire ${mode.nom} vers « ${destination} » dans l'appli de cartes (l'utilisateur le touche pour partir).`,
          etape: { ...etape, action: { type: 'lien', libelle: `Y aller ${mode.nom}`, url, icone: 'carte' } },
        }
      }
      case 'appeler': {
        const numero = numeroValide(chaine(a.numero, 40))
        if (!numero) return rate("Numéro invalide ou manquant : demande-le à l'utilisateur (tu n'as pas accès aux contacts).", 'Numéro manquant')
        if (!numeroDonne(numero, ctx.paroles))
          return rate("Ce numéro n'a pas été donné par l'utilisateur : demande-lui le numéro (n'en invente jamais).", 'Numéro manquant')
        const qui = chaine(a.nom, 60)
        return {
          texte: `Bouton prêt : appeler ${qui || numero} (l'utilisateur le touche pour appeler).`,
          etape: { ...etape, action: { type: 'lien', libelle: `Appeler ${qui || numero}`, url: `tel:${numero}`, icone: 'telephone' } },
        }
      }
      case 'envoyer_sms': {
        const texte = chaine(a.texte, 1500)
        if (!texte) return rate('Texte du SMS manquant.')
        const brut = chaine(a.numero, 40)
        let numero = brut ? numeroValide(brut) : ''
        if (numero === null) return rate('Numéro invalide.')
        if (numero && !numeroDonne(numero, ctx.paroles)) numero = '' // numéro inventé : l'utilisateur choisira le destinataire
        const url = plateforme === 'ios' ? `sms:${numero}&body=${encodeURIComponent(texte)}` : `sms:${numero}?body=${encodeURIComponent(texte)}`
        return {
          texte: "Bouton prêt : SMS rédigé dans l'appli Messages (l'utilisateur le relit et l'envoie lui-même).",
          etape: { ...etape, detail: texte, action: { type: 'lien', libelle: numero ? `Écrire à ${numero}` : 'Écrire le SMS', url, icone: 'message' } },
        }
      }
      case 'ecrire_mail': {
        const sujet = chaine(a.sujet, 300)
        const texte = chaine(a.texte, 6000)
        const vers = chaine(a.a, 200)
        if (vers && !/^[^\s@,;?&]+@[^\s@,;?&]+\.[^\s@,;?&]+$/.test(vers)) return rate('Adresse e-mail invalide.')
        const url = `mailto:${vers}?subject=${encodeURIComponent(sujet)}&body=${encodeURIComponent(texte)}`
        return {
          texte: "Bouton prêt : e-mail rédigé dans l'appli de mail (l'utilisateur le relit et l'envoie lui-même).",
          etape: { ...etape, detail: sujet, action: { type: 'lien', libelle: 'Ouvrir le mail', url, icone: 'mail' } },
        }
      }
      case 'creer_rappel': {
        const texte = chaine(a.texte, 300)
        const d = lireHeure(a.quand)
        if (!texte) return rate('Texte du rappel manquant.')
        if (!d) return rate('Heure invalide : utilise le format AAAA-MM-JJTHH:MM (heure locale).')
        if (d.getTime() < Date.now() + 5_000) return rate(`Cette heure est déjà passée (${aIso(d)}) : vérifie avec les repères.`)
        if (d.getTime() > Date.now() + 366 * 86400_000) return rate("Plus d'un an à l'avance : trop loin pour un rappel.")
        const r = await rappeler(texte, d.getTime(), 'Rappel')
        if (!r.ok) return rate(r.message ?? 'Rappel impossible.', r.message)
        return {
          texte: `Rappel programmé ${joliMoment(d.getTime())} : « ${texte} ». L'utilisateur peut l'annuler.`,
          etape: { ...etape, action: { type: 'rappel', libelle: `Rappel ${joliMoment(d.getTime())}`, id: r.id, quand: d.getTime() } },
        }
      }
      case 'minuteur': {
        const minutes = Number(a.minutes)
        if (!Number.isFinite(minutes) || minutes <= 0 || minutes > 24 * 60) return rate('Durée invalide : un nombre de minutes entre 0 et 1440.')
        const texte = chaine(a.texte, 200) || 'Le temps est écoulé.'
        const quand = Date.now() + Math.max(5_000, Math.round(minutes * 60_000))
        const r = await rappeler(texte, quand, 'Minuteur')
        if (!r.ok) return rate(r.message ?? 'Minuteur impossible.', r.message)
        const duree = minutes < 1 ? `${Math.round(minutes * 60)} s` : `${String(Math.round(minutes * 10) / 10).replace('.', ',')} min`
        return {
          texte: `Minuteur lancé : ${duree}, notification ${joliMoment(quand)}.`,
          etape: { ...etape, titre: `Minuteur de ${duree}`, action: { type: 'rappel', libelle: `Sonne à ${HEURES.format(quand)}`, id: r.id, quand } },
        }
      }
      case 'ajouter_agenda': {
        const titre = chaine(a.titre, 200)
        const debut = lireHeure(a.debut)
        if (!titre || !debut) return rate('Titre ou début invalide (format AAAA-MM-JJTHH:MM, heure locale).')
        const fin = lireHeure(a.fin)
        const finT = fin && fin.getTime() > debut.getTime() ? fin.getTime() : debut.getTime() + 3600_000
        const lieu = chaine(a.lieu, 300) || undefined
        return {
          texte: `Bouton prêt : évènement « ${titre} » ${joliMoment(debut.getTime())} (l'utilisateur le vérifie et l'enregistre dans son agenda).`,
          etape: { ...etape, detail: joliMoment(debut.getTime()), action: { type: 'agenda', libelle: 'Ajouter à l’agenda', titre, debut: debut.getTime(), fin: finT, lieu } },
        }
      }
      case 'creer_pdf': {
        const titre = chaine(a.titre, 200) || 'Document'
        const { octets, pages } = creerPdf(titre, chaine(a.contenu, 200000))
        const nomFichier = `${nomDeFichier(titre)}.pdf`
        return {
          texte: `PDF « ${titre} » créé (${pages} page${pages > 1 ? 's' : ''}) : l'utilisateur le touche pour l'ouvrir, l'enregistrer ou le partager.`,
          etape: { ...etape, detail: `${pages} page${pages > 1 ? 's' : ''} · ${Math.max(1, Math.round(octets.length / 1024))} Ko`, action: { type: 'fichier', libelle: 'Ouvrir ou partager le PDF', nom: nomFichier, mime: 'application/pdf', base64: versBase64(octets) } },
        }
      }
      case 'creer_fichier': {
        const brut = chaine(a.nom, 120) || 'document.txt'
        const ext = /\.(txt|md|csv|json|html)$/i.exec(brut)?.[1]?.toLowerCase() ?? 'txt'
        const nomFichier = `${nomDeFichier(brut.replace(/\.[a-z0-9]+$/i, ''))}.${ext}`
        const mime = ({ txt: 'text/plain', md: 'text/markdown', csv: 'text/csv', json: 'application/json', html: 'text/html' } as Record<string, string>)[ext]
        const octets = new TextEncoder().encode(chaine(a.contenu, 200000))
        return {
          texte: `Fichier « ${nomFichier} » créé : l'utilisateur le touche pour l'ouvrir, l'enregistrer ou le partager.`,
          etape: { ...etape, titre: `Fichier : ${nomFichier}`, detail: `${Math.max(1, Math.round(octets.length / 1024))} Ko`, action: { type: 'fichier', libelle: 'Ouvrir ou partager le fichier', nom: nomFichier, mime: `${mime};charset=utf-8`, base64: versBase64(octets) } },
        }
      }
      case 'calculer': {
        const expression = chaine(a.expression, 300)
        const v = calculerExpression(expression)
        if (v === null) return rate('Expression illisible : des nombres, + - * /, des parenthèses (les nombres de la question et les opérations qu’elle demande).')
        return { texte: `${expression} = ${nombreFr(v)}`, etape: { ...etape, detail: `= ${nombreFr(v)}` } }
      }
      case 'ouvrir_appli': {
        const demande = chaine(a.nom, 80)
        if (!demande) return rate("Nom de l'application manquant.")
        const trouvee = await trouverAppli(demande)
        if (!trouvee) return rate(`L'application « ${demande} » n'est pas installée sur ce téléphone, ou ne s'ouvre pas depuis Lumen.`, 'Introuvable sur ce téléphone')
        return {
          texte: `L'application ${trouvee.nom} s'ouvrira à la fin de ta réponse.`,
          etape: { ...etape, titre: `Ouvrir ${trouvee.nom}`, action: { type: 'appli', libelle: `Ouvrir ${trouvee.nom}`, cible: trouvee.cible, auto: true } },
        }
      }
      case 'ouvrir_lien': {
        const url = urlWeb(chaine(a.url))
        if (!url) return rate('Adresse invalide : une adresse complète en https:// est attendue.')
        return {
          texte: "Bouton prêt : la page s'ouvre dans le navigateur quand l'utilisateur le touche.",
          etape: { ...etape, action: { type: 'lien', libelle: chaine(a.titre, 80) || hote(url), url, icone: 'lien' } },
        }
      }
      default:
        return rate(`Outil inconnu : ${nom}.`)
    }
  } catch (e) {
    if (ctx.signal.aborted) throw e
    const message = (e as Error).message || 'erreur inconnue'
    return rate(`L'outil a échoué : ${message}`, message)
  }
}

/** Le bouton d'une étape, touché par l'utilisateur (ou ouvert tout seul pour une appli demandée). */
export async function agir(action: Action): Promise<string | null> {
  switch (action.type) {
    case 'lien':
      return (await ouvrir(action.url)) ? null : 'Impossible d’ouvrir ce lien sur ce téléphone.'
    case 'appli':
      return (await lancerAppli(action.cible)) ? null : 'Impossible d’ouvrir cette application.'
    case 'agenda': {
      const r = await agenda({ titre: action.titre, debut: action.debut, fin: action.fin, lieu: action.lieu })
      return r.ok ? null : r.message ?? 'Agenda indisponible.'
    }
    case 'rappel':
      await supprimerRappel(action.id)
      return null
    case 'fichier': {
      const r = await partagerFichier(action.nom, action.base64, action.mime)
      return r.ok ? null : r.message ?? 'Impossible d’ouvrir ce fichier sur ce téléphone.'
    }
  }
}

/** Nom de fichier sûr, tiré d'un titre (« Soirée raclette — samedi » → « Soirée raclette - samedi ») */
const nomDeFichier = (t: string) =>
  t.replace(/[\\/:*?"<>|\u0000-\u001f]/g, ' ').replace(/[—–]/g, '-').replace(/\s+/g, ' ').trim().slice(0, 80) || 'document'

function versBase64(octets: Uint8Array): string {
  let s = ''
  for (let i = 0; i < octets.length; i += 8192) s += String.fromCharCode(...octets.subarray(i, i + 8192))
  return btoa(s)
}
