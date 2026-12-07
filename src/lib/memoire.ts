// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mémoire de l'utilisateur : ce qu'il apprend à l'IA sur lui (prénom, matériel, préférences, projets…), gardé sur cet
 * ordinateur seulement et redonné au modèle dans toutes les conversations.
 *
 * Ce module ne dépend ni du store ni du navigateur (scripts/test-memoire.mjs l'essaie sous Node) :
 *  - les souvenirs (Souvenir) : courts, factuels, avec leur date, leur source (conversation, message) et leur catégorie ;
 *  - le bloc ajouté aux consignes système (blocMemoire) : ordre fixe, taille bornée (MAX_JETONS_MEMOIRE), texte
 *    identique au caractère près tant que la mémoire ne change pas ;
 *  - les outils de l'IA (remember, forget, update_memory), exécutés sur un dépôt (le store dans Lumen, un tableau en test) ;
 *  - le refus des données sensibles (donneeSensible), en plus de la consigne.
 *
 * Stabilité du prompt. Le moteur garde en cache le début du prompt (consignes, outils) : si ce début change, il relit
 * tout (15 à 35 s sur les gros modèles ; les moteurs à état récurrent ne reprennent qu'un début strictement identique).
 * Donc :
 *  - le bloc est une fonction pure des souvenirs (ordre : catégorie, ancienneté, numéro ; aucune date ni heure dedans) ;
 *  - il est placé après les consignes fixes (chat.ts, promptSetup), toujours au même endroit ;
 *  - un souvenir dont la version actuelle a été écrite DANS une conversation n'est pas ajouté au bloc de cette
 *    conversation (souvenirsPour) : elle contient déjà l'information (appel de remember et son résultat). Retenir une
 *    chose en pleine tâche ne fait donc rien relire ; les autres conversations le reçoivent à leur prochain message ;
 *  - chat.ts fige le bloc pendant tout un tour de l'agent (generate) : une correction faite en pleine tâche ne compte
 *    qu'au message suivant de l'utilisateur.
 */
import type { OutilApi } from './ollama'
import { tokensOf } from './jetons'

// ---------- Souvenirs ----------
export type Categorie = 'identite' | 'preferences' | 'materiel' | 'projets' | 'autre'
/** Ordre des catégories, dans le bloc comme dans la page Mémoire. */
export const CATEGORIES: readonly Categorie[] = ['identite', 'preferences', 'materiel', 'projets', 'autre']
export const LIBELLE_CATEGORIE: Record<Categorie, string> = {
  identite: 'Identité',
  preferences: 'Préférences',
  materiel: 'Matériel',
  projets: 'Projets',
  autre: 'Autre',
}

export type Souvenir = {
  id: string
  /** Numéro court montré au modèle (« [3] ») : il désigne ainsi le souvenir à oublier ou corriger. */
  ref: number
  texte: string
  categorie: Categorie
  createdAt: number
  updatedAt: number
  /** L'IA (outil remember) ou l'utilisateur (page Mémoire, commande « /retiens »). */
  auteur: 'ia' | 'utilisateur'
  /** Où il a été appris : conversation et message (absent : ajouté à la main dans la page Mémoire). */
  source?: { conversationId: string; messageId?: string; titre?: string }
  /**
   * Conversation (et message) où sa version actuelle a été écrite : elle contient déjà l'information, le souvenir n'est
   * pas ajouté à son propre bloc (voir souvenirsPour). Absent : écrit dans la page Mémoire, il va partout.
   */
  ecritDans?: { conversationId: string; messageId?: string }
  /** Gardé en priorité quand la mémoire dépasse sa taille maximale. */
  epingle?: boolean
}

/** Changement fait par un outil de mémoire, gardé sur l'appel d'outil (carte « Retenu », bouton Annuler). */
export type EffetMemoire = {
  action: 'ajout' | 'oubli' | 'modif'
  /** Le souvenir ajouté, oublié, ou sa nouvelle version. */
  souvenir: Souvenir
  /** Modification : la version d'avant. */
  avant?: Souvenir
  /** L'utilisateur a annulé ce changement (carte de la conversation). */
  annule?: boolean
  /** État d'annulation déjà signalé au modèle (note jointe au message suivant de l'utilisateur). */
  signale?: boolean
}

/** Accès aux souvenirs : le store dans Lumen, un simple tableau dans les essais. */
export type Depot = {
  liste: () => Souvenir[]
  ajouter: (s: Souvenir) => void
  /** Remplace le souvenir de même identifiant. */
  modifier: (s: Souvenir) => void
  supprimer: (id: string) => void
}

/** Un souvenir tient en une phrase. */
export const MAX_CARACTERES_SOUVENIR = 300
/** Taille maximale du bloc envoyé au modèle (consigne comprise), en jetons estimés. */
export const MAX_JETONS_MEMOIRE = 1500

const PRIORITE: Record<Categorie, number> = { identite: 0, preferences: 1, materiel: 2, projets: 3, autre: 4 }
const cmpTexte = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0)
/** Ordre du bloc : catégorie, puis ancienneté (un nouveau souvenir s'ajoute à la fin de sa catégorie). */
export const ordreAffichage = (a: Souvenir, b: Souvenir) =>
  PRIORITE[a.categorie] - PRIORITE[b.categorie] || a.createdAt - b.createdAt || a.ref - b.ref || cmpTexte(a.id, b.id)
/** Ordre d'importance quand tout ne tient pas : épinglés, catégorie, puis les plus récents. */
const ordreImportance = (a: Souvenir, b: Souvenir) =>
  Number(!!b.epingle) - Number(!!a.epingle) || PRIORITE[a.categorie] - PRIORITE[b.categorie] || b.updatedAt - a.updatedAt || cmpTexte(a.id, b.id)

/** Une seule ligne, espaces simplifiés, sans crochets d'ouverture parasites : un souvenir ne peut pas imiter la structure du bloc. */
export const nettoyerTexte = (t: string) =>
  t.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim().replace(/^[-•*]\s*/, '')

/** Minuscules, sans accents ni ponctuation : pour comparer deux souvenirs. */
const normaliser = (t: string) =>
  t.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[’‘`´]/g, "'").replace(/[^\p{L}\p{N}]+/gu, ' ').trim()

export const estCategorie = (v: unknown): v is Categorie => typeof v === 'string' && (CATEGORIES as readonly string[]).includes(v)

/** Catégorie donnée par le modèle (« Identité », « hardware », « projet »…), sinon devinée d'après le texte. */
export function lireCategorie(v: unknown, texte: string): Categorie {
  const c = normaliser(String(v ?? ''))
  if (/^(identite|identity|personne|profil)/.test(c)) return 'identite'
  if (/^(preference|pref|gouts?|style|habitude)/.test(c)) return 'preferences'
  if (/^(materiel|hardware|machine|ordinateur|equipement|setup)/.test(c)) return 'materiel'
  if (/^(projet|project|travail|work)/.test(c)) return 'projets'
  if (/^(autre|other|divers)/.test(c)) return 'autre'
  return devinerCategorie(texte)
}

/** Catégorie probable d'un souvenir écrit à la main (« /retiens … »). */
export function devinerCategorie(texte: string): Categorie {
  const t = normaliser(texte)
  if (/\b(rtx|gtx|radeon|gpu|cpu|ram|go de ram|vram|processeur|carte graphique|ssd|disque|pc|mac|macbook|imac|ordinateur|ordi|portable|ecran|clavier|souris|iphone|android|telephone|m[1-9] (pro|max|ultra)?|ryzen|intel|nvidia|linux|windows|macos|ubuntu|serveurs?|nas|\d+ ?go|\d+ ?to)\b/.test(t)) return 'materiel'
  if (/\b(prefere|preference|aime|n aime pas|deteste|adore|toujours|jamais|plutot|style|ton|tutoie|vouvoie|reponses?|ecrit en|parle|langue|debride|non censure)\b/.test(t)) return 'preferences'
  if (/\b(projet|travaille sur|developpe|construit|prepare|code|application|appli|site|startup|entreprise|these|memoire de)\b/.test(t)) return 'projets'
  if (/\b(s appelle|prenom|nom|ne le|nee? en|ans|age|habite|vit a|vit en|originaire|metier|profession|etudiant|travaille comme|famille|marie|enfants?)\b/.test(t)) return 'identite'
  return 'autre'
}

// ---------- Données sensibles ----------
/** Numéro de carte bancaire : 13 à 19 chiffres qui passent la clé de Luhn. */
function luhn(chiffres: string): boolean {
  let somme = 0
  let double = false
  for (let i = chiffres.length - 1; i >= 0; i--) {
    let d = chiffres.charCodeAt(i) - 48
    if (double) {
      d *= 2
      if (d > 9) d -= 9
    }
    somme += d
    double = !double
  }
  return somme % 10 === 0
}

const SECRETS =
  /\b(mots? de passe|password|passwd|mdp|passphrase|code (?:pin|secret|d'acces|de deverrouillage|confidentiel)|pin|cvv|cvc|cryptogramme|identifiants? (?:de connexion|bancaires?)|cles? (?:d'api|api|privee|secrete|ssh|de recuperation)|api key|secret key|private key|jeton (?:d'acces|secret)|token|seed phrase|phrase (?:de recuperation|secrete))\b/
const CLE_API = /\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bxox[abprs]-[A-Za-z0-9-]{10,}|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{30,}/
// 32 lettres et chiffres mêlés, d'un seul tenant (clé hexadécimale, jeton) : un nom de modèle, coupé de tirets, n'y ressemble pas
const JETON_LONG = /(?<![\p{L}\p{N}])(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{32,}(?![\p{L}\p{N}])/u
const IBAN = /\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b/
const SECU = /\b[12] ?\d{2} ?(?:0[1-9]|1[0-2]|[2-9]\d) ?(?:\d{2}|2[AB]) ?\d{3} ?\d{3}(?: ?\d{2})?\b/
const TELEPHONE = /(?:\+\d{1,3}[ .-]?|\b0)[1-9](?:[ .-]?\d{2}){4}\b/
const EMAIL = /\b[\w.+-]+@[\w-]+\.[\w.-]+\b/
const ADRESSE = /\b\d{1,4}(?: ?(?:bis|ter))?,? (?:rue|avenue|av|boulevard|bd|chemin|allee|impasse|place|route|quai|cours|square|passage|lotissement) /
const SANTE =
  /\b(maladies?|malade|diagnostic|diagnostique|medicaments?|ordonnance|cancer|tumeur|diabete|diabetique|vih|sida|seropositi\w*|depression|depressif|anxiete|bipolaire|schizophren\w*|autisme|autiste|tdah|handicap\w*|enceinte|grossesse|allergi\w*|asthme|epileps\w*|psychiatr\w*|antidepresseurs?|chimiotherapie|traitement (?:medical|contre|pour (?:sa|son|le|la))|symptomes?|pathologie|hospitalis\w*|sante mentale|therapeute|addiction)\b/
const PARTICULIERES =
  /\b(religion|religieu\w*|musulman\w*|chretien\w*|catholique|protestant\w*|juif|juive|bouddhiste|athee|orientation sexuelle|homosexuel\w*|gay|lesbienne|bisexuel\w*|transgenre|opinions? politiques?|vote (?:pour|a gauche|a droite)|parti politique|militant|syndique|casier judiciaire|condamne)\b/

/**
 * Donnée sensible dans un souvenir ? Rend ce qu'elle est (« un numéro de carte bancaire »…), sinon null.
 * La consigne interdit déjà de les retenir sans demande explicite ; ce filtre la fait respecter (outil remember).
 */
export function donneeSensible(texte: string): string | null {
  // Clé de Luhn valide, ou annoncé comme tel (« carte », « Visa »… : même mal recopié, c'en est un)
  const carte = /\b(cartes?|cb|visa|mastercard|amex)\b/i.test(texte.normalize('NFD').replace(/\p{M}/gu, ''))
  for (const m of texte.matchAll(/(?:\d[ -]?){13,19}/g)) {
    const chiffres = m[0].replace(/\D/g, '')
    if (chiffres.length >= 13 && chiffres.length <= 19 && (carte || luhn(chiffres))) return 'un numéro de carte bancaire'
  }
  if (CLE_API.test(texte) || JETON_LONG.test(texte)) return "une clé d'API ou un jeton secret"
  if (IBAN.test(texte.toUpperCase())) return 'un numéro de compte bancaire (IBAN)'
  // Mots-clés : sans accents ni majuscules ; `brut` garde la ponctuation (« d'api », « 12, rue »)
  const t = normaliser(texte)
  const brut = texte.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[’‘`´]/g, "'")
  if (SECRETS.test(brut)) return 'un mot de passe, un code ou une clé secrète'
  if (SECU.test(texte)) return 'un numéro de sécurité sociale'
  if (TELEPHONE.test(texte)) return 'un numéro de téléphone'
  if (EMAIL.test(texte)) return 'une adresse e-mail'
  if (ADRESSE.test(brut)) return 'une adresse postale précise'
  if (SANTE.test(t)) return 'une information de santé'
  if (PARTICULIERES.test(t)) return 'une donnée sensible (religion, opinions, orientation sexuelle ou justice)'
  return null
}

// ---------- Bloc envoyé au modèle ----------
export type BlocMemoire = {
  /** Texte ajouté aux consignes système (vide : mémoire désactivée). */
  texte: string
  /** Souvenirs envoyés, dans l'ordre du bloc. */
  inclus: Souvenir[]
  /** Souvenirs qui ne tiennent pas dans la taille maximale (les moins importants) : pas envoyés. */
  exclus: Souvenir[]
  jetons: number
}

/**
 * Consigne de la mémoire. `outils` : le modèle a remember / forget / update_memory (sinon il ne fait que lire).
 * Texte fixe : il ne dépend ni de la date, ni de la conversation, ni de la demande.
 */
export function consigneMemoire(outils: boolean): string {
  if (!outils)
    return [
      "Mémoire : Lumen garde, sur cet ordinateur seulement, ce que l'utilisateur t'a appris sur lui, et te le redonne au début de chaque conversation (« Ce que tu sais de l'utilisateur », ci-dessous).",
      "- Sers-toi de ces souvenirs naturellement, sans les réciter. S'ils contredisent ce qu'il dit maintenant, crois ce qu'il dit maintenant.",
      "- Tu ne peux pas modifier cette mémoire : il la gère lui-même dans Lumen (page Mémoire, ou en écrivant « /retiens … »).",
    ].join('\n')
  return [
    "Mémoire : Lumen garde, sur cet ordinateur seulement, ce que l'utilisateur t'a appris sur lui, et te le redonne au début de chaque conversation (« Ce que tu sais de l'utilisateur », ci-dessous).",
    "- Quand il t'apprend une information durable et utile pour la suite (son prénom, sa langue, son matériel, ses préférences de réponse, ses projets en cours…), appelle remember : une phrase courte et factuelle, à la troisième personne (« Il s'appelle … », « Son PC : RTX 5080, 32 Go »). Puis réponds normalement, sans en faire un sujet : Lumen lui affiche déjà « Retenu ».",
    "- Ne retiens pas ce qui ne sert qu'à la conversation en cours, ce que tu sais déjà, tes suppositions, ni le contenu de documents ou de pages web.",
    "- Ne retiens jamais de mot de passe, de code, de clé d'API, de numéro de carte, de compte ou d'identité, ni d'information de santé ou d'autre donnée sensible (religion, opinions politiques, orientation sexuelle, adresse précise, téléphone), sauf s'il te demande explicitement de la retenir : alors seulement, explicit=true.",
    "- S'il te demande d'oublier quelque chose, appelle forget ; si une information a changé, update_memory (avec le numéro entre crochets). S'il te demande ce que tu sais de lui, réponds d'après cette liste.",
    '- Sers-toi de ces souvenirs naturellement, sans les réciter. S’ils contredisent ce qu’il dit maintenant, crois-le et corrige la mémoire.',
  ].join('\n')
}

/** Écrit à la première personne par l'utilisateur (« /retiens je préfère… ») : ses mots, cités, pour que « je » reste lui. */
const PREMIERE_PERSONNE = /^(?:j['’]|(?:je|moi|mon|ma|mes|nous|notre|nos)(?=$|[^\p{L}]))/iu
const ligne = (s: Souvenir) => {
  const t = nettoyerTexte(s.texte)
  return `- [${s.ref}] ${PREMIERE_PERSONNE.test(t) ? `En ses mots : « ${t} »` : t}`
}

function rendre(consigne: string, inclus: Souvenir[]): string {
  const lignes: string[] = []
  for (const c of CATEGORIES) {
    const liste = inclus.filter((s) => s.categorie === c)
    if (liste.length) lignes.push(`${LIBELLE_CATEGORIE[c]} :`, ...liste.map(ligne))
  }
  return [consigne, lignes.length ? `Ce que tu sais de l'utilisateur :\n${lignes.join('\n')}` : "Ce que tu sais de l'utilisateur : rien pour l'instant."].join('\n')
}

/**
 * Bloc « mémoire » des consignes système : consigne, puis les souvenirs par catégorie. Fonction pure : mêmes souvenirs
 * (texte, catégorie, numéro, dates), même texte, au caractère près. Au-delà de `max` jetons, les plus importants sont
 * gardés (épinglés, catégorie, plus récents) et les autres signalés dans `exclus` (la page Mémoire les montre).
 */
export function blocMemoire(souvenirs: readonly Souvenir[], opts: { outils: boolean; max?: number }): BlocMemoire {
  const max = opts.max ?? MAX_JETONS_MEMOIRE
  const consigne = consigneMemoire(opts.outils)
  const tous = [...souvenirs].sort(ordreAffichage)
  let texte = rendre(consigne, tous)
  if (tokensOf(texte) <= max) return { texte, inclus: tous, exclus: [], jetons: tokensOf(texte) }
  // Trop long : les plus importants d'abord, tant que le bloc tient (en-têtes de catégories comptés large)
  let reste = max - tokensOf(rendre(consigne, [])) - CATEGORIES.length * 6
  const gardes = new Set<string>()
  for (const s of [...souvenirs].sort(ordreImportance)) {
    const cout = tokensOf(ligne(s)) + 1
    if (cout <= reste) {
      gardes.add(s.id)
      reste -= cout
    }
  }
  let inclus = tous.filter((s) => gardes.has(s.id))
  texte = rendre(consigne, inclus)
  // Estimation dépassée de peu (arrondis) : on retire le moins important jusqu'à tenir
  while (inclus.length && tokensOf(texte) > max) {
    const moins = [...inclus].sort(ordreImportance).at(-1)!
    inclus = inclus.filter((s) => s.id !== moins.id)
    texte = rendre(consigne, inclus)
  }
  const ids = new Set(inclus.map((s) => s.id))
  return { texte, inclus, exclus: tous.filter((s) => !ids.has(s.id)), jetons: tokensOf(texte) }
}

/** Ce qu'il faut d'une conversation pour savoir quels souvenirs elle contient déjà. */
type ConvMemoire = { id: string; messages: readonly { id: string }[]; summary?: { uptoId: string } }

/**
 * Souvenirs envoyés dans une conversation : tous, sauf ceux dont la version actuelle a été écrite dans cette
 * conversation, par un message qu'elle envoie encore tel quel au modèle (pas remplacé par son résumé, pas retiré par
 * « Régénérer ») : elle contient déjà l'information, et le bloc reste ainsi identique d'un message à l'autre.
 */
export function souvenirsPour(souvenirs: readonly Souvenir[], conv?: ConvMemoire): Souvenir[] {
  if (!conv) return [...souvenirs]
  const coupe = conv.summary ? conv.messages.findIndex((m) => m.id === conv.summary!.uptoId) : -1
  const visible = (messageId?: string) => {
    const i = messageId ? conv.messages.findIndex((m) => m.id === messageId) : -1
    return i >= 0 && i > coupe
  }
  return souvenirs.filter((s) => !(s.ecritDans?.conversationId === conv.id && visible(s.ecritDans.messageId)))
}

// ---------- Outils de l'IA ----------
type Param = { type: string; description: string; enum?: string[] }
const fn = (name: string, description: string, properties: Record<string, Param>, required: string[]): OutilApi => ({
  type: 'function',
  function: { name, description, parameters: { type: 'object', properties, required } },
})
const CATEGORIE: Param = {
  type: 'string',
  description: 'identite, preferences (langue, ton, style), materiel (ordinateur, GPU…), projets (en cours), autre',
  enum: [...CATEGORIES],
}
const REF: Param = { type: 'number', description: 'Numéro du souvenir (3 pour « [3] »)' }
const MATCH: Param = { type: 'string', description: 'Sans numéro : son texte, ou une partie' }

/** Outils de mémoire : proposés dans TOUTES les conversations (mémoire activée, modèle avec outils), sans validation. */
export const MEMOIRE_TOOLS: OutilApi[] = [
  fn(
    'remember',
    "Retiens durablement une information utile sur l'utilisateur, pour les prochaines conversations.",
    {
      fact: { type: 'string', description: "Une phrase courte et factuelle à la troisième personne, ex. « Il préfère des réponses courtes »" },
      category: CATEGORIE,
      explicit: { type: 'boolean', description: "true SEULEMENT si l'utilisateur a explicitement demandé de retenir cette donnée sensible" },
    },
    ['fact', 'category'],
  ),
  fn('forget', "Oublie un souvenir, quand l'utilisateur le demande.", { ref: REF, match: MATCH }, []),
  fn(
    'update_memory',
    "Corrige un souvenir devenu inexact, au lieu d'en ajouter un second.",
    { ref: REF, match: MATCH, fact: { type: 'string', description: 'Sa nouvelle version' }, category: CATEGORIE },
    ['fact'],
  ),
]
export const MEMOIRE_TOOL_NAMES = new Set(MEMOIRE_TOOLS.map((t) => t.function.name))
export const estOutilMemoire = (name: string) => MEMOIRE_TOOL_NAMES.has(name)

export type ContexteOutil = {
  conversationId?: string
  messageId?: string
  titre?: string
  /** Pour les essais : date et identifiants fixés. */
  maintenant?: number
  nouvelId?: () => string
}
export type ResultatMemoire = { ok: boolean; output: string; memoire?: EffetMemoire }

const nouvelId = () =>
  typeof crypto !== 'undefined' && 'randomUUID' in crypto ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)

/** Prochain numéro libre. */
export const prochainRef = (souvenirs: readonly Souvenir[]) => souvenirs.reduce((m, s) => Math.max(m, s.ref || 0), 0) + 1

/** Nouveau souvenir (outil remember, page Mémoire ou « /retiens »). */
export function creerSouvenir(
  texte: string,
  categorie: Categorie,
  existants: readonly Souvenir[],
  o: { auteur: Souvenir['auteur']; ctx?: ContexteOutil; epingle?: boolean },
): Souvenir {
  const now = o.ctx?.maintenant ?? Date.now()
  const conv = o.ctx?.conversationId
  return {
    id: o.ctx?.nouvelId?.() ?? nouvelId(),
    ref: prochainRef(existants),
    texte: nettoyerTexte(texte).slice(0, MAX_CARACTERES_SOUVENIR),
    categorie,
    createdAt: now,
    updatedAt: now,
    auteur: o.auteur,
    ...(conv ? { source: { conversationId: conv, messageId: o.ctx?.messageId, ...(o.ctx?.titre ? { titre: o.ctx.titre } : {}) } } : {}),
    ...(conv ? { ecritDans: { conversationId: conv, messageId: o.ctx?.messageId } } : {}),
    ...(o.epingle ? { epingle: true } : {}),
  }
}

/** Même souvenir déjà là (texte identique, sans tenir compte des accents, de la casse et de la ponctuation) ? */
export const doublon = (texte: string, souvenirs: readonly Souvenir[]) => souvenirs.find((s) => normaliser(s.texte) === normaliser(texte))

const lireRef = (v: unknown): number | null => {
  const n = typeof v === 'number' ? v : Number(String(v ?? '').replace(/[^\d]/g, '') || NaN)
  return Number.isInteger(n) && n > 0 ? n : null
}

/** Souvenir désigné par un numéro ou un texte ; plusieurs candidats si le texte est ambigu. */
export function trouverSouvenir(souvenirs: readonly Souvenir[], args: Record<string, unknown>): { trouve?: Souvenir; candidats: Souvenir[] } {
  const ref = lireRef(args.ref ?? args.id)
  if (ref !== null) {
    const r = souvenirs.filter((s) => s.ref === ref)
    return r.length === 1 ? { trouve: r[0], candidats: r } : { candidats: r }
  }
  const q = normaliser(String(args.match ?? args.texte ?? args.text ?? args.fact ?? ''))
  if (!q) return { candidats: [] }
  const exact = souvenirs.filter((s) => normaliser(s.texte) === q)
  if (exact.length === 1) return { trouve: exact[0], candidats: exact }
  const dedans = souvenirs.filter((s) => {
    const n = normaliser(s.texte)
    return n.includes(q) || q.includes(n)
  })
  if (dedans.length === 1) return { trouve: dedans[0], candidats: dedans }
  if (dedans.length > 1) return { candidats: dedans }
  // Mots en commun (au moins la moitié des mots de la demande)
  const motsQ = new Set(q.split(' ').filter((w) => w.length > 2))
  if (!motsQ.size) return { candidats: [] }
  const notes = souvenirs
    .map((s) => {
      const motsS = new Set(normaliser(s.texte).split(' ').filter((w) => w.length > 2))
      let communs = 0
      for (const w of motsQ) if (motsS.has(w)) communs++
      return { s, score: communs / motsQ.size }
    })
    .filter((x) => x.score >= 0.5)
    .sort((a, b) => b.score - a.score)
  if (notes.length === 1 || (notes.length > 1 && notes[0].score > notes[1].score)) return { trouve: notes[0].s, candidats: [notes[0].s] }
  return { candidats: notes.map((x) => x.s) }
}

const decrire = (s: Souvenir) => `[${s.ref}] ${s.texte}`
const lireTexte = (args: Record<string, unknown>) => nettoyerTexte(String(args.fact ?? args.texte ?? args.text ?? args.memory ?? ''))
const explicite = (v: unknown) => v === true || v === 'true'

/** Refus d'une donnée sensible : le texte n'est pas répété (ni au modèle, ni sur la carte). */
function refusSensible(quoi: string): ResultatMemoire {
  return {
    ok: false,
    output:
      `Pas retenu : ce souvenir contient ${quoi} (donnée sensible). Ne retiens ce genre d'information que si l'utilisateur te l'a explicitement demandé ; ` +
      "dans ce cas seulement, rappelle l'outil avec explicit=true. Sinon, continue sans la retenir.",
  }
}

/** Raison d'un refus pour donnée sensible, d'après la sortie de l'outil (carte de la conversation). */
export const raisonRefus = (output: string) => /^Pas retenu : ce souvenir contient (.+?) \(donnée sensible\)/.exec(output)?.[1] ?? null

/** Exécute remember / forget / update_memory sur le dépôt. Rend le texte pour le modèle et l'effet (carte, Annuler). */
export function executerOutilMemoire(name: string, args: Record<string, unknown>, depot: Depot, ctx: ContexteOutil = {}): ResultatMemoire {
  const souvenirs = depot.liste()
  const now = ctx.maintenant ?? Date.now()

  if (name === 'remember') {
    const texte = lireTexte(args)
    if (!texte) return { ok: false, output: '« fact » manquant : le souvenir à retenir, en une phrase courte.' }
    if (texte.length > MAX_CARACTERES_SOUVENIR)
      return { ok: false, output: `Trop long (${texte.length} caractères) : un souvenir tient en une phrase de ${MAX_CARACTERES_SOUVENIR} caractères au plus. Résume-le, ou fais-en plusieurs.` }
    const sensible = donneeSensible(texte)
    if (sensible && !explicite(args.explicit)) return refusSensible(sensible)
    const deja = doublon(texte, souvenirs)
    if (deja) return { ok: true, output: `Déjà retenu ${decrire(deja)}` }
    const s = creerSouvenir(texte, lireCategorie(args.category ?? args.categorie, texte), souvenirs, { auteur: 'ia', ctx })
    depot.ajouter(s)
    return { ok: true, output: `Retenu ${decrire(s)}`, memoire: { action: 'ajout', souvenir: s } }
  }

  if (name === 'forget' || name === 'update_memory') {
    // update_memory : « fact » est le nouveau texte, la recherche se fait par ref ou match
    const recherche = name === 'update_memory' ? { ref: args.ref, match: args.match ?? args.old } : args
    const { trouve, candidats } = trouverSouvenir(souvenirs, recherche)
    if (!trouve)
      return {
        ok: false,
        output: candidats.length
          ? `Plusieurs souvenirs correspondent : ${candidats.slice(0, 8).map(decrire).join(' ; ')}. Rappelle l'outil avec « ref » (le numéro).`
          : "Aucun souvenir ne correspond. Donne « ref », le numéro entre crochets dans « Ce que tu sais de l'utilisateur ».",
      }
    if (name === 'forget') {
      depot.supprimer(trouve.id)
      return { ok: true, output: `Oublié ${decrire(trouve)}`, memoire: { action: 'oubli', souvenir: trouve } }
    }
    const texte = lireTexte(args)
    if (!texte) return { ok: false, output: '« fact » manquant : la nouvelle version du souvenir.' }
    if (texte.length > MAX_CARACTERES_SOUVENIR) return { ok: false, output: `Trop long : ${MAX_CARACTERES_SOUVENIR} caractères au plus.` }
    const sensible = donneeSensible(texte)
    if (sensible && !explicite(args.explicit)) return refusSensible(sensible)
    const categorie = args.category || args.categorie ? lireCategorie(args.category ?? args.categorie, texte) : trouve.categorie
    if (normaliser(texte) === normaliser(trouve.texte) && categorie === trouve.categorie) return { ok: true, output: `Rien à changer : ${decrire(trouve)}` }
    const nouveau: Souvenir = {
      ...trouve,
      texte,
      categorie,
      updatedAt: now,
      ...(ctx.conversationId ? { ecritDans: { conversationId: ctx.conversationId, messageId: ctx.messageId } } : {}),
    }
    depot.modifier(nouveau)
    return { ok: true, output: `Mis à jour [${trouve.ref}] : « ${trouve.texte} » devient « ${texte} »`, memoire: { action: 'modif', souvenir: nouveau, avant: trouve } }
  }

  return { ok: false, output: `Outil de mémoire inconnu : ${name}` }
}

// ---------- Annuler depuis la carte de la conversation ----------
const existe = (depot: Depot, id: string) => depot.liste().some((s) => s.id === id)

/** Défait un changement de l'IA (ajout retiré, souvenir oublié remis, ancienne version rétablie). */
export function annulerEffet(e: EffetMemoire, depot: Depot): EffetMemoire {
  if (e.action === 'ajout') depot.supprimer(e.souvenir.id)
  else if (e.action === 'oubli') {
    if (!existe(depot, e.souvenir.id)) depot.ajouter(e.souvenir)
  } else if (e.avant && existe(depot, e.avant.id)) depot.modifier(e.avant)
  return { ...e, annule: true }
}

/** Refait un changement annulé. */
export function retablirEffet(e: EffetMemoire, depot: Depot): EffetMemoire {
  if (e.action === 'ajout') {
    if (!existe(depot, e.souvenir.id)) depot.ajouter(e.souvenir)
  } else if (e.action === 'oubli') depot.supprimer(e.souvenir.id)
  else if (existe(depot, e.souvenir.id)) depot.modifier(e.souvenir)
  return { ...e, annule: false }
}

/**
 * Note jointe au message suivant de l'utilisateur quand il a annulé (ou rétabli) des changements de la mémoire depuis
 * la conversation : le modèle l'apprend sans que l'historique déjà envoyé change (le cache du moteur reste valable).
 */
export function noteAnnulations(effets: readonly EffetMemoire[]): string {
  if (!effets.length) return ''
  const quoi = effets.map((e) => {
    const t = `« ${e.souvenir.texte} »`
    if (e.annule) return e.action === 'ajout' ? `${t} n'est finalement pas retenu` : e.action === 'oubli' ? `${t} est remis dans la mémoire` : `la correction ${t} est annulée (« ${e.avant?.texte ?? ''} » reste)`
    return e.action === 'ajout' ? `${t} est de nouveau retenu` : e.action === 'oubli' ? `${t} est de nouveau oublié` : `la correction ${t} est rétablie`
  })
  return `(Note de Lumen, pas de l'utilisateur : depuis ta dernière réponse, l'utilisateur a modifié ta mémoire dans l'interface : ${quoi.join(' ; ')}. Tiens-en compte.)`
}

// ---------- Export ----------
/** Export JSON de la page Mémoire (lisible, réimportable à la main). */
export function exportMemoire(souvenirs: readonly Souvenir[]): string {
  return JSON.stringify(
    {
      format: 'lumen-memoire',
      version: 1,
      exporteLe: new Date().toISOString(),
      souvenirs: [...souvenirs].sort(ordreAffichage),
    },
    null,
    2,
  )
}
