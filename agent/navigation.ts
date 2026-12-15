// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Navigateur que l'IA pilote (outils browser_* : ouvrir, cliquer, taper, touche, défiler, revenir, relire), sous les
 * yeux de l'utilisateur (panneau « Navigateur » de Lumen, où il peut aussi prendre la main).
 *
 * Un onglet gardé par conversation (4 au plus, le moins récemment utilisé est fermé), dans le navigateur sans interface
 * de agent/navigateur.ts. Chaque onglet a son propre contexte (profil jetable : cookies et stockage à lui seul, effacés
 * à sa fermeture) et son propre mandataire filtrant (agent/mandataire.ts) : tout son trafic y passe, adresses locales et
 * privées refusées, rien n'est résolu par Chrome lui-même. Il se ferme après LUMEN_NAVIGATEUR_ONGLET_INACTIF_S
 * secondes sans action de l'IA ni de l'utilisateur (600).
 *
 * Chaque action rend la nouvelle capture (numéros des éléments dessinés dessus), le texte visible et la liste numérotée
 * des éléments cliquables : un petit modèle clique par numéro (ou par texte), plus sûr que par coordonnées.
 *
 * Sécurité, en plus de celle du navigateur (aucun téléchargement, aucune permission, dialogues refusés, aucun fichier
 * envoyé, aucun contournement anti-robots) :
 *  - l'IA ne tape jamais de mot de passe, de numéro de carte ni de donnée personnelle : champ de ce genre (type,
 *    autocomplete, nom, étiquette) ou texte qui en a l'air (carte, IBAN, e-mail, téléphone, n° de sécurité sociale,
 *    clé d'API) : refusé, l'utilisateur le tape lui-même dans le panneau. Les valeurs de ces champs ne sont jamais
 *    rendues au modèle, et ils sont masqués sur sa capture ;
 *  - achat ou paiement, connexion, publication ou envoi, envoi d'un formulaire (POST ou avec des données personnelles),
 *    acceptation de conditions : l'action n'est pas faite, le pont rend un jeton d'accord (jamais montré au modèle) et
 *    l'interface demande à l'utilisateur ; elle relance l'action avec le jeton s'il accepte (10 min, une fois, pour
 *    cette action sur cette page). « Tout autoriser » n'en dispense pas ;
 *  - CAPTCHA et vérifications anti-robots : jamais touchés par l'IA (l'utilisateur peut le faire dans le panneau) ;
 *  - quand l'utilisateur a la main (panneau), l'IA ne fait plus rien d'autre que relire l'écran.
 *
 * Routes du pont (agent/bridge.ts vérifie le jeton avant l'appel) :
 *   POST /agent/web/navigateur {conv, outil, args, accord?} → {ok, output, image?, url?, titre?, accord?}
 *   GET  /agent/web/navigateur/ecran?conv=… → image JPEG de l'onglet (en-têtes x-lumen-url, x-lumen-titre, x-lumen-etat),
 *        204 sans onglet
 *   POST /agent/web/navigateur/entree {conv, type, …} → clic, molette, touche, texte, adresse, retour… de l'utilisateur
 *   POST /agent/web/navigateur/fermer {conv}
 * Tests : scripts/test-navigation.mjs.
 */
import { randomBytes } from 'node:crypto'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { cibleVerifiee, demarrerMandataire, LIMITE_OCTETS, type Mandataire } from './mandataire'
import {
  armerArret,
  attendreMs,
  calme,
  defiAntiRobots,
  ErreurVue,
  garderNavigateur,
  HAUTEUR,
  hoteDe,
  instance as navigateur,
  LARGEUR,
  resumeBlocages,
  SCRIPT_INITIAL,
  SCRIPT_LIRE,
  type Instance,
  type Lecture,
} from './navigateur'
import { resoudreDns, type IpResolue } from './web'

type Obj = Record<string, unknown>
type Resoudre = (h: string) => Promise<IpResolue[]>

const MAX_ONGLETS = 4
const DELAI_ACTION_MS = 45_000
const DELAI_CHARGEMENT_MS = 15_000
const ACCORD_MS = 10 * 60_000
const TEXTE_ECRAN = 3000
const MAX_ELEMENTS = 50
const MAX_SAISIE = 2000
const ongletInactifMs = () => Math.max(5, Number(process.env.LUMEN_NAVIGATEUR_ONGLET_INACTIF_S) || 600) * 1000
const CONV_VALIDE = /^[\w-]{1,100}$/
export const ACTIONS = ['open', 'click', 'type', 'key', 'scroll', 'back', 'read'] as const

// ---------- données personnelles et actions sensibles

/** Champ de donnée personnelle ou secrète, d'après son nom, son identifiant, son étiquette ou son texte d'aide. */
const CHAMP_SENSIBLE =
  /mot de passe|passe ?word|passwd|\bpwd\b|\bmdp\b|code (secret|pin|confidentiel|de s[ée]curit[ée])|\bpin\b|\botp\b|carte (bancaire|de cr[ée]dit|bleue)|num[ée]ro de carte|card.?number|credit.?card|cardholder|\bcc.?(num|number|exp|csc|cvv|name)\b|\bcvv|\bcvc|cryptogramme|expiration|\biban\b|\bbic\b|\brib\b|e-?mail|courriel|t[ée]l[ée]phone|\btel\b|phone|\bmobile\b|adresse (postale|de livraison|de facturation|[ée]lectronique|e-?mail|compl[eè]te)|street|address.?line|billing|shipping|code postal|postal.?code|\bzip\b|naissance|birth|\bbday\b|pr[ée]nom|first.?name|last.?name|family.?name|given.?name|nom de famille|surname|full.?name|nom complet|identifiant|username|user.?name|\blogin\b|s[ée]curit[ée] sociale|\bssn\b|passeport|passport|fiscal|\bnir\b/i
/** Valeurs d'autocomplete (HTML) des données personnelles et secrètes. */
const AUTO_SENSIBLE =
  /\b(name|honorific-prefix|given-name|additional-name|family-name|honorific-suffix|nickname|username|new-password|current-password|one-time-code|email|tel|tel-[a-z-]+|street-address|address-line[123]|address-level[1-4]|postal-code|cc-[a-z-]+|bday|bday-[a-z]+|sex|webauthn)\b/i

// Mêmes motifs que src/lib/memoire.ts (donneeSensible), pour le texte que l'IA voudrait taper
const CLE_API = /\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bxox[abprs]-[A-Za-z0-9-]{10,}|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{30,}/
const JETON_LONG = /(?<![\p{L}\p{N}])(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{32,}(?![\p{L}\p{N}])/u
const IBAN = /\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b/
const SECU = /\b[12] ?\d{2} ?(?:0[1-9]|1[0-2]|[2-9]\d) ?(?:\d{2}|2[AB]) ?\d{3} ?\d{3}(?: ?\d{2})?\b/
const TELEPHONE = /(?:\+\d{1,3}[ .-]?|\b0)[1-9](?:[ .-]?\d{2}){4}\b/
const EMAIL = /\b[\w.+-]+@[\w-]+\.[\w.-]+\b/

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

/** Texte qui ressemble à une donnée personnelle ou secrète : ce qu'il est, sinon null. */
export function texteInterdit(t: string): string | null {
  for (const m of t.matchAll(/(?:\d[ -]?){13,19}/g)) {
    const c = m[0].replace(/\D/g, '')
    if (c.length >= 13 && c.length <= 19 && luhn(c)) return 'un numéro de carte bancaire'
  }
  if (CLE_API.test(t) || JETON_LONG.test(t)) return "une clé d'API ou un jeton secret"
  if (IBAN.test(t.toUpperCase())) return 'un numéro de compte bancaire (IBAN)'
  if (SECU.test(t)) return 'un numéro de sécurité sociale'
  if (TELEPHONE.test(t)) return 'un numéro de téléphone'
  if (EMAIL.test(t)) return 'une adresse e-mail'
  return null
}

const sansAccents = (s: string) =>
  s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[’‘`´]/g, "'").replace(/\s+/g, ' ').trim()

const CAPTCHA =
  /captcha|recaptcha|hcaptcha|turnstile|pas un robot|not a robot|i'?m not a robot|verify (you are|that you'?re) human|verifiez que vous etes (un )?humain|prove you'?re human|appuyez (et|puis) maintenez|press (and|&) hold/
const ACHAT =
  /\b(acheter|achetez|achat immediat|payer|payez|paiement|regler|commander|commandez|passer (la |ma |votre )?commande|valider (la |ma |mon |votre )?(commande|panier|paiement|achat)|finaliser|checkout|buy|purchase|pay|place (your )?order|order now|souscrire|s'?abonner|abonnez|subscribe|reserver|reservez|book now|confirmer (la |ma )?reservation|faire un don|donate|encherir|bid)\b/
const CONNEXION =
  /\b(se connecter|connexion|connectez|s'?identifier|identifiez|log ?in|sign ?in|s'?inscrire|inscription|inscrivez|creer (un |mon |votre )?compte|create (an |your )?account|sign ?up|register)\b/
const PUBLICATION =
  /\b(publier|publiez|poster|postez|post|tweeter|tweet|repost|partager|share|commenter|repondre|reply|envoyer|envoyez|send|soumettre|submit|valider|confirmer|confirm|supprimer|delete|effacer|desabonner|unsubscribe|signaler|report|voter|vote|j'?aime|like|suivre|follow|inviter|invite)\b/
const CONDITIONS = /\b(j'?accepte|accepter|accepte|agree|i agree)\b.*\b(conditions|cgu|cgv|terms|contrat|reglement)\b|\bconditions generales\b|\bterms of (service|use)\b/
const MESSAGE = /\b(message|commentaire|comment|reponse|reply|ecrire|ecrivez|tweet|post|publication|chat|discussion)\b/
const RECHERCHE_NOM = /^(q|query|search|s|k|kw|keywords?|recherche|rechercher|search_query|term|text|wd|p|field-keywords)$/i

type Categorie = 'achat' | 'connexion' | 'publication' | 'formulaire' | 'conditions'
const LIBELLES: Record<Categorie, string> = {
  achat: 'achat ou paiement',
  connexion: 'connexion ou création de compte',
  publication: 'publication ou envoi',
  formulaire: "envoi d'un formulaire",
  conditions: 'acceptation de conditions',
}

type FormInfo = { methode: string; action: string; motDePasse: boolean; sensible: boolean; recherche: boolean }
/** Un élément de la page, tel que le script de la page le décrit (voir OUTILS). */
export type Info = {
  n: number
  genre: string
  texte: string
  tag: string
  type: string
  role: string
  champ: boolean
  valeur?: string
  coche?: boolean
  options?: string[]
  choisi?: string
  inactif: boolean
  actif?: boolean
  href: string
  nom: string
  id: string
  auto: string
  place: string
  etiquette: string
  sensible: boolean
  form: FormInfo | null
  soumet: boolean
  x: number
  y: number
  l: number
  h: number
}
type Liste = { elements: Info[]; total: number; mdp: boolean }
type Position = { ecran: number; ecrans: number; fin: boolean; debut: boolean }

/** Champ où l'IA ne tape jamais : ce qu'il est, sinon null. */
export function champInterdit(e: Pick<Info, 'type' | 'auto' | 'genre' | 'nom' | 'id' | 'place' | 'etiquette' | 'texte' | 'sensible'>): string | null {
  if (e.type === 'password') return 'un champ de mot de passe'
  if (e.type === 'email') return "un champ d'adresse e-mail"
  if (e.type === 'tel') return 'un champ de numéro de téléphone'
  if (AUTO_SENSIBLE.test(e.auto)) return `un champ de donnée personnelle (${e.auto})`
  if (e.genre === 'champ de recherche') return null
  if (CHAMP_SENSIBLE.test(`${e.nom} ${e.id} ${e.place} ${e.etiquette} ${e.texte}`)) return `un champ de donnée personnelle ou secrète (« ${e.etiquette || e.texte || e.nom} »)`
  return e.sensible ? 'un champ de donnée personnelle' : null
}

/** Cliquer sur cet élément demande-t-il l'accord de l'utilisateur ? (`mdp` : la page a un champ de mot de passe) */
export function accordClic(e: Info, mdp: boolean): Categorie | null {
  const t = sansAccents(e.texte)
  const court = t.length <= 60
  // Un lien ordinaire ouvre une page (comme une adresse tapée) : seuls l'achat et la suppression demandent l'accord
  if (e.genre === 'lien' && /^https?:/i.test(e.href)) return court && ACHAT.test(t) ? 'achat' : court && /\b(supprimer|delete|desabonner|unsubscribe)\b/.test(t) ? 'publication' : null
  if (e.genre === 'case à cocher' || e.genre === 'bouton radio') return CONDITIONS.test(t) ? 'conditions' : null
  if (court && ACHAT.test(t)) return 'achat'
  if (court && CONNEXION.test(t) && (e.soumet || mdp || e.form?.motDePasse)) return 'connexion'
  if (court && PUBLICATION.test(t)) return 'publication'
  if (court && CONDITIONS.test(t)) return 'conditions'
  if (e.soumet && e.form && !e.form.recherche) {
    if (e.form.motDePasse) return 'connexion'
    if (e.form.methode === 'post' || e.form.sensible) return 'formulaire'
  }
  return null
}

/** Entrée dans ce champ (ou sur cet élément) demande-t-elle l'accord ? Une recherche (formulaire GET) n'en demande pas. */
export function accordEntree(e: Info, mdp: boolean): Categorie | null {
  if (!e.champ) return accordClic(e, mdp)
  if (e.genre === 'champ de recherche' || e.form?.recherche) return null
  if (e.form) {
    if (e.form.motDePasse) return 'connexion'
    if (e.form.methode === 'post' || e.form.sensible) return 'formulaire'
    return null
  }
  // Hors formulaire : messagerie, commentaires (Entrée envoie souvent le message)
  if (e.tag === 'textarea' || e.genre === 'zone de texte') return 'publication'
  if (mdp) return 'connexion'
  if (MESSAGE.test(sansAccents(`${e.texte} ${e.place} ${e.nom}`))) return 'publication'
  return null
}

// ---------- script des outils, dans un monde isolé de la page (ses scripts à elle ne le voient pas)

const VERSION_OUTILS = '1'
/**
 * Installé une fois par document dans le monde isolé « lumen » : la page ne peut ni le voir ni le modifier. Il liste
 * les éléments cliquables visibles (racines fantômes ouvertes comprises), dessine leurs numéros pour la capture, vise
 * un élément (défilement, élément qui le couvre), prépare un champ, choisit dans une liste, fait défiler.
 */
const OUTILS = String.raw`(globalThis.__lumen && globalThis.__lumen.v === '${VERSION_OUTILS}') || (globalThis.__lumen = (() => {
  const SEL = 'a[href], button, input:not([type=hidden]), textarea, select, summary, [role=button], [role=link], [role=checkbox], [role=radio], [role=switch], [role=tab], [role=menuitem], [role=menuitemcheckbox], [role=menuitemradio], [role=option], [role=combobox], [role=searchbox], [role=textbox], [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]'
  const SEC = '[onclick], [tabindex]:not([tabindex="-1"])'
  const SENSIBLE = new RegExp(${JSON.stringify(CHAMP_SENSIBLE.source)}, 'i')
  const AUTO = new RegExp(${JSON.stringify(AUTO_SENSIBLE.source)}, 'i')
  const RECHERCHE = new RegExp(${JSON.stringify(RECHERCHE_NOM.source)}, 'i')
  const MAX = ${MAX_ELEMENTS}
  const etat = { els: [], src: [], marques: null, cible: null }
  const net = (s) => String(s == null ? '' : s).replace(/\s+/g, ' ').trim()
  const court = (s, n) => { s = net(s); return s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s }
  const sans = (s) => net(s).normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase()
  const role = (el) => ((el.getAttribute && el.getAttribute('role')) || '').toLowerCase()
  const attr = (el, k) => (el.getAttribute && el.getAttribute(k)) || ''
  const profond = () => { let a = document.activeElement; for (let k = 0; a && a.shadowRoot && a.shadowRoot.activeElement && k < 10; k++) a = a.shadowRoot.activeElement; return a && a !== document.body && a !== document.documentElement ? a : null }
  const editable = (el) => !!el && (el.isContentEditable || el.tagName === 'TEXTAREA' ||
    (el.tagName === 'INPUT' && !/^(submit|button|reset|image|checkbox|radio|file|color|range|hidden)$/.test(el.type)) ||
    /^(textbox|searchbox)$/.test(role(el)) || (role(el) === 'combobox' && el.tagName === 'INPUT'))
  const visible = (el) => {
    if (!el || !el.isConnected) return false
    if (el.checkVisibility && !el.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return false
    const b = el.getBoundingClientRect()
    return b.width >= 2 && b.height >= 2
  }
  const aLEcran = (b) => b.bottom > 0 && b.right > 0 && b.top < innerHeight && b.left < innerWidth
  const dedans = (el, t) => { for (let n = t, k = 0; n && k < 200; n = n.parentNode || n.host, k++) if (n === el) return true; return false }
  const auPoint = (x, y) => { let t = document.elementFromPoint(x, y); for (let k = 0; t && t.shadowRoot && k < 8; k++) { const u = t.shadowRoot.elementFromPoint(x, y); if (!u || u === t) break; t = u } return t }
  const dessus = (el, b) => {
    const x0 = Math.max(b.left, 0), x1 = Math.min(b.right, innerWidth), y0 = Math.max(b.top, 0), y1 = Math.min(b.bottom, innerHeight)
    if (x1 - x0 < 1 || y1 - y0 < 1) return null
    const pts = [[(x0 + x1) / 2, (y0 + y1) / 2], [x0 + 2, y0 + 2], [x1 - 2, y1 - 2], [x0 + 2, y1 - 2], [x1 - 2, y0 + 2]]
    for (const [x, y] of pts) {
      const t = auPoint(x, y)
      if (!t) continue
      if (dedans(el, t)) return { x: Math.round(x), y: Math.round(y) }
      const lab = t.closest && t.closest('label')
      if (lab && el.labels && [...el.labels].includes(lab)) return { x: Math.round(x), y: Math.round(y) }
    }
    return null
  }
  const racines = () => {
    const out = [document]
    const voir = (r, prof) => {
      if (prof > 5) return
      let k = 0
      for (const h of r.querySelectorAll('*')) { if (++k > 12000) break; if (h.shadowRoot) { out.push(h.shadowRoot); voir(h.shadowRoot, prof + 1) } }
    }
    voir(document, 0)
    return out
  }
  const parId = (el, ids) => net(ids.split(/\s+/).map((id) => { const r = el.getRootNode(); const x = (r && r.getElementById ? r.getElementById(id) : null) || document.getElementById(id); return x ? (x.innerText || x.textContent || '') : '' }).join(' '))
  const libelle = (el) => {
    const tag = el.tagName, aria = attr(el, 'aria-label'), lb = attr(el, 'aria-labelledby')
    let t = lb ? parId(el, lb) : ''
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
      const lab = el.labels && el.labels[0] ? (el.labels[0].innerText || el.labels[0].textContent) : ''
      t = t || aria || lab || attr(el, 'placeholder') || attr(el, 'title') || (/^(submit|button|reset)$/.test(el.type) ? el.value : '') || (el.type === 'image' ? attr(el, 'alt') : '') || attr(el, 'name')
      if (!net(t) && tag === 'INPUT' && el.type === 'submit') t = 'Envoyer'
    } else {
      t = t || el.innerText || aria || attr(el, 'title')
      if (!net(t) && el.querySelector) { const im = el.querySelector('img[alt], [aria-label], svg title, [title]'); if (im) t = attr(im, 'alt') || attr(im, 'aria-label') || attr(im, 'title') || im.textContent || '' }
    }
    if (!net(t)) t = attr(el, 'title') || attr(el, 'data-tooltip') || attr(el, 'data-title')
    const href = typeof el.href === 'string' ? el.href : ''
    if (!net(t) && href) { try { const u = new URL(href); t = u.hostname + u.pathname } catch (e) {} }
    return court(t, 80)
  }
  const genreDe = (el) => {
    const tag = el.tagName, r = role(el), ty = tag === 'INPUT' ? el.type : ''
    if (tag === 'A' || r === 'link') return 'lien'
    if (tag === 'SELECT' || r === 'listbox') return 'liste'
    if (r === 'combobox') return tag === 'INPUT' ? 'champ de recherche' : 'liste'
    if (tag === 'TEXTAREA' || (el.isContentEditable && tag !== 'INPUT') || r === 'textbox') return 'zone de texte'
    if (tag === 'INPUT') {
      if (ty === 'checkbox') return 'case à cocher'
      if (ty === 'radio') return 'bouton radio'
      if (/^(submit|button|reset|image)$/.test(ty)) return 'bouton'
      if (ty === 'search' || r === 'searchbox' || RECHERCHE.test(attr(el, 'name'))) return 'champ de recherche'
      if (ty === 'password') return 'champ mot de passe'
      if (ty === 'email') return 'champ e-mail'
      if (ty === 'tel') return 'champ téléphone'
      if (ty === 'number' || ty === 'range') return 'champ nombre'
      if (/^(date|datetime-local|time|month|week)$/.test(ty)) return 'champ date'
      if (ty === 'file') return 'envoi de fichier'
      if (ty === 'color') return 'couleur'
      return 'champ'
    }
    if (r === 'searchbox') return 'champ de recherche'
    if (/^(checkbox|switch|menuitemcheckbox)$/.test(r)) return 'case à cocher'
    if (/^(radio|menuitemradio)$/.test(r)) return 'bouton radio'
    if (r === 'tab') return 'onglet'
    if (r === 'menuitem') return 'menu'
    if (r === 'option') return 'option'
    if (tag === 'SUMMARY') return 'dépliant'
    if (tag === 'BUTTON' || r === 'button') return 'bouton'
    return 'cliquable'
  }
  const champSensible = (el) => {
    if (!el || !el.tagName) return false
    const ty = el.tagName === 'INPUT' ? el.type : ''
    if (/^(password|email|tel)$/.test(ty)) return true
    if (!(el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return false
    if (/^(submit|button|reset|image|checkbox|radio|hidden|range|color|file)$/.test(ty)) return false
    if (AUTO.test(attr(el, 'autocomplete'))) return true
    if (ty === 'search' || role(el) === 'searchbox' || RECHERCHE.test(attr(el, 'name'))) return false
    const lab = el.labels && el.labels[0] ? el.labels[0].innerText : ''
    return SENSIBLE.test([attr(el, 'name'), el.id, attr(el, 'placeholder'), attr(el, 'aria-label'), lab].join(' '))
  }
  const formDe = (el) => {
    const f = el.form || (el.closest && el.closest('form'))
    if (!f || f.tagName !== 'FORM') return null
    const tous = [...Object.getOwnPropertyDescriptor(HTMLFormElement.prototype, 'elements').get.call(f)]
    const champs = tous.filter((c) => c.tagName !== 'BUTTON' && !/^(hidden|submit|button|reset|image)$/.test(c.type || ''))
    const textes = champs.filter(editable)
    const recherche = attr(f, 'role') === 'search' || !!(f.closest && f.closest('[role=search]')) || champs.some((c) => c.type === 'search') || (textes.length === 1 && RECHERCHE.test(attr(textes[0], 'name')))
    let action = location.href
    try { action = new URL(attr(f, 'action') || '', location.href).href } catch (e) {}
    return { methode: (attr(f, 'method') || 'get').toLowerCase(), action, motDePasse: champs.some((c) => c.type === 'password'), sensible: champs.some(champSensible), recherche }
  }
  const infos = (i) => {
    const el = etat.els[i]
    if (!el || !el.isConnected) return null
    const src = etat.src[i] || el
    const b = el.getBoundingClientRect()
    const tag = src.tagName
    const champ = editable(src)
    const sens = champSensible(src)
    let valeur
    if (champ) { const v = src.isContentEditable ? src.innerText : src.value; valeur = (tag === 'INPUT' && src.type === 'password') || sens ? (net(v) ? '(rempli)' : '') : court(v, 80) }
    let coche
    if (tag === 'INPUT' && (src.type === 'checkbox' || src.type === 'radio')) coche = !!src.checked
    else if (/^(checkbox|switch|radio|menuitemcheckbox|menuitemradio)$/.test(role(src))) { const a = attr(src, 'aria-checked'); if (a) coche = a === 'true' }
    const f = formDe(src)
    const soumet = !!f && ((tag === 'BUTTON' && (attr(src, 'type') || 'submit').toLowerCase() === 'submit') || (tag === 'INPUT' && /^(submit|image)$/.test(src.type)))
    const lab = src.labels && src.labels[0] ? court(src.labels[0].innerText, 80) : ''
    return {
      n: i + 1, genre: genreDe(src), texte: libelle(src) || libelle(el), tag: tag.toLowerCase(), type: tag === 'INPUT' ? src.type : '', role: role(src),
      champ, valeur, coche,
      options: tag === 'SELECT' ? [...src.options].slice(0, 12).map((o) => court(o.text, 30)) : undefined,
      choisi: tag === 'SELECT' && src.selectedOptions[0] ? court(src.selectedOptions[0].text, 40) : undefined,
      inactif: !!src.disabled || attr(src, 'aria-disabled') === 'true' || (champ && !!src.readOnly),
      actif: profond() === src || undefined,
      href: el.tagName === 'A' && typeof el.href === 'string' ? el.href : '',
      nom: attr(src, 'name'), id: src.id || '', auto: attr(src, 'autocomplete'), place: attr(src, 'placeholder'), etiquette: lab,
      sensible: sens, form: f, soumet,
      x: Math.round(b.left), y: Math.round(b.top), l: Math.round(b.width), h: Math.round(b.height),
    }
  }
  const effacer = () => {
    if (etat.marques) { etat.marques.remove(); etat.marques = null }
    for (const m of document.querySelectorAll('lumen-marques')) m.remove()
    return true
  }
  const lister = () => {
    effacer()
    const vus = new Set(), choix = []
    const rs = racines()
    const prim = [], sec = []
    for (const r of rs) { for (const el of r.querySelectorAll(SEL)) prim.push(el); for (const el of r.querySelectorAll(SEC)) sec.push(el) }
    const primSet = new Set(prim)
    const ajouter = (el, src) => {
      if (vus.has(el)) return
      const b = el.getBoundingClientRect()
      if (!aLEcran(b) || !visible(el) || !dessus(el, b)) return
      vus.add(el)
      choix.push({ el, src: src || el, b })
    }
    for (const el of prim) {
      // Case à cocher cachée sous une étiquette stylée : on clique l'étiquette
      if (el.tagName === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio') && !visible(el) && el.labels && el.labels[0]) { ajouter(el.labels[0], el); continue }
      // Dans un autre élément de la liste (bouton dans un lien) : le plus grand suffit, sauf les champs
      const parent = el.parentElement && el.parentElement.closest(SEL)
      if (parent && primSet.has(parent) && !editable(el) && el.tagName !== 'SELECT' && !(el.tagName === 'INPUT' && /^(checkbox|radio)$/.test(el.type))) continue
      ajouter(el)
    }
    for (const el of sec) {
      if (primSet.has(el) || el.querySelector(SEL) || (el.parentElement && el.parentElement.closest(SEL))) continue
      ajouter(el)
    }
    // Éléments « main » au survol (div cliquables des applications web)
    if (choix.length < MAX) {
      let k = 0
      dehors: for (const r of rs) for (const el of r.querySelectorAll('div, span, li, img, svg, td, p, i, label')) {
        if (++k > 6000 || choix.length >= MAX * 2) break dehors
        if (vus.has(el) || primSet.has(el)) continue
        const b = el.getBoundingClientRect()
        if (!aLEcran(b) || b.width < 8 || b.height < 8 || b.width * b.height > (innerWidth * innerHeight) / 4) continue
        if (getComputedStyle(el).cursor !== 'pointer') continue
        const pe = el.parentElement
        if (pe && getComputedStyle(pe).cursor === 'pointer') continue
        if ((el.closest && el.closest(SEL)) || el.querySelector(SEL)) continue
        if (!net(el.innerText || attr(el, 'aria-label') || attr(el, 'title') || attr(el, 'alt'))) continue
        ajouter(el)
      }
    }
    choix.sort((p, q) => Math.round(p.b.top / 12) - Math.round(q.b.top / 12) || p.b.left - q.b.left)
    const garde = choix.slice(0, MAX)
    etat.els = garde.map((c) => c.el)
    etat.src = garde.map((c) => c.src)
    return { elements: etat.els.map((_, i) => infos(i)).filter(Boolean), total: choix.length, mdp: !!document.querySelector('input[type=password]') }
  }
  const dessiner = (mise) => {
    effacer()
    const hote = document.createElement('lumen-marques')
    hote.style.cssText = 'all:initial;position:fixed;left:0;top:0;width:0;height:0;z-index:2147483647;pointer-events:none'
    const ombre = hote.attachShadow({ mode: 'closed' })
    for (let i = 0; i < etat.els.length; i++) {
      const el = etat.els[i]
      if (!el.isConnected) continue
      const b = el.getBoundingClientRect()
      if (!aLEcran(b)) continue
      const fort = mise === i + 1
      const cadre = document.createElement('div')
      cadre.style.cssText = 'position:fixed;box-sizing:border-box;pointer-events:none;left:' + b.left + 'px;top:' + b.top + 'px;width:' + b.width + 'px;height:' + b.height + 'px;border:' + (fort ? '3px solid #e00000' : '1px solid rgba(255,170,0,.9)') + (champSensible(etat.src[i] || el) ? ';background:#6b6b6b' : '')
      ombre.appendChild(cadre)
      const num = document.createElement('div')
      num.textContent = String(i + 1)
      num.style.cssText = 'position:fixed;pointer-events:none;font:bold 11px/12px Arial,Helvetica,sans-serif;padding:0 2px;border-radius:2px;color:#000;border:1px solid #000;background:' + (fort ? '#ff5050' : '#ffd400') + ';left:' + Math.max(0, Math.min(innerWidth - 24, b.left - 1)) + 'px;top:' + Math.max(0, Math.min(innerHeight - 14, b.top - 6)) + 'px'
      ombre.appendChild(num)
    }
    document.documentElement.appendChild(hote)
    etat.marques = hote
    return true
  }
  const montrer = (i) => {
    const el = etat.els[i]
    if (!el || !el.isConnected) return false
    const b = el.getBoundingClientRect()
    if (b.top < 0 || b.bottom > innerHeight || b.left < 0 || b.right > innerWidth) el.scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' })
    return true
  }
  const viser = (i) => {
    const el = etat.els[i]
    if (!el || !el.isConnected) return { erreur: 'perdu' }
    montrer(i)
    const b = el.getBoundingClientRect()
    if (b.width < 1 || b.height < 1 || !visible(el)) return { erreur: 'cache' }
    // Nouvel onglet demandé (target=_blank) : ouvert dans le même onglet (le navigateur n'en ouvre pas d'autre)
    const a = el.closest && el.closest('a[target]')
    if (a && !/^_(self|top|parent)$/i.test(attr(a, 'target'))) a.setAttribute('target', '_self')
    const src = etat.src[i] || el
    const f = src.form || (src.closest && src.closest('form'))
    if (f && attr(f, 'target') && !/^_(self|top|parent)$/i.test(attr(f, 'target'))) f.setAttribute('target', '_self')
    if (attr(src, 'formtarget')) src.setAttribute('formtarget', '_self')
    const p = dessus(el, b)
    if (!p) {
      const t = auPoint(Math.min(innerWidth - 1, Math.max(0, (b.left + b.right) / 2)), Math.min(innerHeight - 1, Math.max(0, (b.top + b.bottom) / 2)))
      return { erreur: 'couvert', par: t ? court(t.innerText || attr(t, 'aria-label') || t.tagName.toLowerCase(), 80) : '' }
    }
    return p
  }
  const enregistrer = (el, src) => { let i = etat.els.indexOf(el); if (i < 0) { etat.els.push(el); etat.src.push(src || el); i = etat.els.length - 1 } return i }
  const chercher = (texte, champs) => {
    const t = sans(texte)
    if (!t) return -1
    const ok = (x) => !champs || editable(x) || x.tagName === 'SELECT'
    const essais = [(x) => x === t, (x) => x.startsWith(t), (x) => x.includes(t)]
    for (const test of essais) for (let i = 0; i < etat.els.length; i++) { const s = etat.src[i] || etat.els[i]; if (etat.els[i].isConnected && ok(s) && test(sans(libelle(s)))) return i }
    // Ailleurs dans la page (plus haut ou plus bas)
    const tous = []
    for (const r of racines()) for (const el of r.querySelectorAll(SEL)) if (ok(el) && visible(el)) tous.push(el)
    for (const test of essais) for (const el of tous) if (test(sans(libelle(el)))) return enregistrer(el)
    if (champs) return -1
    // Simple texte de la page : l'élément qui le porte
    const w = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT)
    let k = 0
    for (let n = w.nextNode(); n && k < 100000; n = w.nextNode(), k++) {
      if (!sans(n.nodeValue).includes(t)) continue
      const p = n.parentElement
      if (p && !/^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE)$/.test(p.tagName) && visible(p)) return enregistrer(p.closest(SEL) || p)
    }
    return -1
  }
  const champParDefaut = () => {
    const a = profond()
    if (a && editable(a)) return enregistrer(a)
    let premier = -1
    for (let i = 0; i < etat.els.length; i++) {
      const s = etat.src[i] || etat.els[i]
      if (!s.isConnected || !editable(s) || s.disabled || s.readOnly) continue
      if (genreDe(s) === 'champ de recherche') return i
      if (premier < 0) premier = i
    }
    return premier
  }
  const actif = () => { const a = profond(); return a ? enregistrer(a) : -1 }
  const selectionner = (el) => {
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') { try { el.select() } catch (e) {} }
    else if (el.isContentEditable) { const r = document.createRange(); r.selectNodeContents(el); const s = getSelection(); s.removeAllRanges(); s.addRange(r) }
  }
  // Après le clic dans un champ : le curseur est là où la page l'a mis (un faux champ ouvre souvent le vrai)
  const apresClic = (i) => {
    const voulu = etat.src[i] || etat.els[i]
    let el = profond()
    if (!el || !editable(el)) {
      el = voulu
      if (!editable(el) && el.querySelector) { const c = el.querySelector('input:not([type=hidden]), textarea, [contenteditable=""], [contenteditable="true"]'); if (c) el = c }
      if (!el || !el.isConnected) return { ok: false }
      el.focus({ preventScroll: true })
    }
    selectionner(el)
    etat.cible = el
    const a = profond()
    const lab = el.labels && el.labels[0] ? court(el.labels[0].innerText, 80) : ''
    return { ok: a === el || dedans(el, a), sensible: champSensible(el), type: el.tagName === 'INPUT' ? el.type : '', auto: attr(el, 'autocomplete'), nom: attr(el, 'name'), id: el.id || '', place: attr(el, 'placeholder'), etiquette: lab, texte: libelle(el), genre: genreDe(el), autre: el !== voulu }
  }
  const valeur = () => { const el = etat.cible; if (!el || !el.isConnected) return null; return el.isContentEditable ? el.innerText : el.value }
  const choisir = (i, texte) => {
    const el = etat.src[i] || etat.els[i]
    if (!el || el.tagName !== 'SELECT') return { erreur: 'liste' }
    const t = sans(texte)
    const opts = [...el.options]
    const o = opts.find((x) => sans(x.text) === t || sans(x.value) === t) || opts.find((x) => sans(x.text).startsWith(t)) || opts.find((x) => sans(x.text).includes(t))
    if (!o) return { erreur: 'option', options: opts.slice(0, 30).map((x) => court(x.text, 40)) }
    el.focus({ preventScroll: true })
    el.value = o.value
    el.dispatchEvent(new Event('input', { bubbles: true }))
    el.dispatchEvent(new Event('change', { bubbles: true }))
    return { choisi: court(o.text, 60) }
  }
  const blocDefilant = () => {
    const doc = document.scrollingElement || document.documentElement
    if (doc.scrollHeight > innerHeight + 4) return null
    let choix = null, aire = 0, vus = 0
    for (const el of document.querySelectorAll('body *')) {
      if (++vus > 6000) break
      if (el.scrollHeight <= el.clientHeight + 40 || el.clientHeight < 200) continue
      const oy = getComputedStyle(el).overflowY
      if (oy !== 'auto' && oy !== 'scroll' && oy !== 'overlay') continue
      const a = el.clientWidth * el.clientHeight
      if (a > aire) { aire = a; choix = el }
    }
    return choix
  }
  const position = (bloc) => {
    if (bloc === undefined) bloc = blocDefilant()
    const doc = document.scrollingElement || document.documentElement
    const haut = bloc ? bloc.scrollTop : doc.scrollTop, total = bloc ? bloc.scrollHeight : doc.scrollHeight, vue = bloc ? bloc.clientHeight : innerHeight
    const pas = Math.max(100, vue - 80)
    return { ecran: Math.round(haut / pas) + 1, ecrans: Math.max(1, Math.ceil((total - vue) / pas) + 1), fin: haut + vue >= total - 4, debut: haut <= 2 }
  }
  const defiler = (sens, n) => {
    const bloc = blocDefilant()
    const doc = document.scrollingElement || document.documentElement
    const vue = bloc ? bloc.clientHeight : innerHeight
    const pas = Math.max(100, vue - 80)
    const avant = bloc ? bloc.scrollTop : doc.scrollTop
    if (bloc) bloc.scrollTop = avant + sens * n * pas
    else window.scrollTo(0, avant + sens * n * pas)
    const apres = bloc ? bloc.scrollTop : doc.scrollTop
    return Object.assign(position(bloc), { bouge: Math.abs(apres - avant) > 2 })
  }
  return { v: '${VERSION_OUTILS}', lister, infos, dessiner, effacer, montrer, viser, chercher, champParDefaut, actif, apresClic, valeur, choisir, position, defiler }
})())`

/** Dans le monde principal de la page, à chaque document : window.open ouvre l'adresse dans le même onglet. */
const SCRIPT_ONGLET = `(() => { if (window.top !== window) return; try { Object.defineProperty(window, 'open', { configurable: true, writable: true, value: function (u) { try { const v = new URL(String(u || ''), location.href); if (u && /^https?:$/.test(v.protocol)) location.assign(v.href) } catch (e) {} return null } }) } catch (e) {} })()`

// ---------- les onglets

type Onglet = {
  conv: string
  inst: Instance
  mandataire: Mandataire
  contexte: string
  cible: string
  session: string
  cadre: string
  requetes: Map<string, number>
  document: Instance['document']
  monde: number | null
  /** Chargements du document principal commencés ; un chargement en cours. */
  debuts: number
  enChargement: boolean
  dialogues: string[]
  accord: { jeton: string; cle: string; quand: number } | null
  /** L'utilisateur a la main (panneau) : l'IA ne fait que relire l'écran. */
  libre: boolean
  /** Une action de l'IA est en cours. */
  occupe: boolean
  /** Page de vérification anti-robots : l'IA n'y touche pas. */
  defi: boolean
  /** La page a un champ de mot de passe (dernière liste). */
  mdp: boolean
  ferme: boolean
  vu: number
  minuteur: NodeJS.Timeout | null
  ecran: { quand: number; jpeg: Buffer; url: string; titre: string } | null
  ecranEnCours: Promise<unknown> | null
  desabonner: () => void
}

type GlobalOnglets = {
  onglets: Map<string, Onglet>
  files: Map<string, Promise<unknown>>
  fermes: Map<string, { url: string; raison: string }>
}
// Gardé sur globalThis : la configuration de Vite rechargée réimporte ce module sans perdre les onglets ouverts
const N = ((globalThis as Obj).__lumenOnglets ??= { onglets: new Map(), files: new Map(), fermes: new Map() }) as GlobalOnglets
garderNavigateur(() => [...N.onglets.values()].some((o) => !o.ferme && !o.inst.cdp.ferme))

const envoyer = (o: Onglet, method: string, params: Obj = {}, delai = 15_000) => o.inst.cdp.envoyer(method, params, o.session, delai)

function toucher(o: Onglet) {
  o.vu = Date.now()
  if (o.minuteur) clearTimeout(o.minuteur)
  const s = Math.round(ongletInactifMs() / 1000)
  o.minuteur = setTimeout(() => void fermerOnglet(o.conv, `${s >= 60 ? `${Math.round(s / 60)} min` : `${s} s`} sans action`), ongletInactifMs())
  o.minuteur.unref?.()
}

/** Une action à la fois par onglet (IA et utilisateur), dans l'ordre. */
function enFile<T>(conv: string, f: () => Promise<T>): Promise<T> {
  const avant = N.files.get(conv) ?? Promise.resolve()
  const tour = avant.then(f, f)
  N.files.set(
    conv,
    tour.catch(() => undefined),
  )
  return tour
}

function evenement(o: Onglet, m: { method?: string; params?: Obj; sessionId?: string }) {
  const p = m.params ?? {}
  if (!m.sessionId) {
    if (m.method === 'Target.detachedFromTarget' && p.sessionId === o.session) o.ferme = true
    else if (m.method === 'Browser.downloadWillBegin' && p.frameId === o.cadre && o.dialogues.length < 6)
      o.dialogues.push(`téléchargement refusé (« ${String(p.suggestedFilename ?? '').slice(0, 80)} ») : le navigateur de Lumen n'enregistre aucun fichier`)
    return
  }
  if (m.sessionId !== o.session) return
  switch (m.method) {
    case 'Page.javascriptDialogOpening': {
      const type = String(p.type ?? '')
      const quoi = type === 'alert' ? 'alerte' : type === 'confirm' ? 'demande de confirmation, refusée' : type === 'prompt' ? 'question, refusée' : 'quitter la page'
      if (o.dialogues.length < 6) o.dialogues.push(`${quoi} : « ${String(p.message ?? '').replace(/\s+/g, ' ').slice(0, 200)} »`)
      void o.inst.cdp.envoyer('Page.handleJavaScriptDialog', { accept: type === 'beforeunload' || type === 'alert' }, o.session).catch(() => {})
      break
    }
    case 'Page.fileChooserOpened':
      if (o.dialogues.length < 6) o.dialogues.push("choix d'un fichier à envoyer : refusé, Lumen n'envoie aucun fichier")
      break
    case 'Page.windowOpen': {
      // Fenêtre surgissante (bloquée par le navigateur) : son adresse s'ouvre dans cet onglet
      const url = String(p.url ?? '')
      if (/^https?:/i.test(url)) void o.inst.cdp.envoyer('Page.navigate', { url }, o.session).catch(() => {})
      break
    }
    case 'Page.frameStartedLoading':
      if (p.frameId === o.cadre) {
        o.debuts++
        o.enChargement = true
      }
      break
    case 'Page.frameStoppedLoading':
      if (p.frameId === o.cadre) o.enChargement = false
      break
    case 'Page.frameNavigated':
      if (!(p.frame as Obj | undefined)?.parentId) o.monde = null
      break
    case 'Network.requestWillBeSent':
      o.requetes.set(String(p.requestId), Date.now())
      break
    case 'Network.loadingFinished':
    case 'Network.loadingFailed':
      o.requetes.delete(String(p.requestId))
      break
    case 'Network.responseReceived': {
      if (p.type !== 'Document' || p.frameId !== o.cadre) break
      const r = (p.response ?? {}) as { status?: number; url?: string; headers?: Record<string, unknown> }
      const entetes: Record<string, string> = {}
      for (const [k, v] of Object.entries(r.headers ?? {})) entetes[k.toLowerCase()] = String(v)
      o.document = { statut: Number(r.status) || 0, url: String(r.url ?? ''), entetes }
      break
    }
  }
}

async function creerOnglet(conv: string, resoudre: Resoudre | null): Promise<Onglet> {
  // Au plus MAX_ONGLETS : le moins récemment utilisé est fermé
  while (N.onglets.size >= MAX_ONGLETS) {
    const vieux = [...N.onglets.values()].sort((a, b) => a.vu - b.vu)[0]
    await fermerOnglet(vieux.conv, 'trop d’onglets ouverts')
  }
  const inst = await navigateur(resoudre)
  const cdp = inst.cdp
  const mandataire = await demarrerMandataire({ resoudre: resoudre ?? resoudreDns })
  let contexte = ''
  try {
    // Contexte à lui (cookies, stockage) et son propre mandataire, par où passe même localhost ; aucun téléchargement
    contexte = String(
      (await cdp.envoyer('Target.createBrowserContext', { disposeOnDetach: true, proxyServer: `http://127.0.0.1:${mandataire.port}`, proxyBypassList: '<-loopback>' })).browserContextId,
    )
    await cdp.envoyer('Browser.setDownloadBehavior', { behavior: 'deny', browserContextId: contexte, eventsEnabled: true })
    const cible = String((await cdp.envoyer('Target.createTarget', { url: 'about:blank', browserContextId: contexte })).targetId)
    const session = String((await cdp.envoyer('Target.attachToTarget', { targetId: cible, flatten: true })).sessionId)
    const o: Onglet = {
      conv,
      inst,
      mandataire,
      contexte,
      cible,
      session,
      cadre: cible,
      requetes: new Map(),
      document: null,
      monde: null,
      debuts: 0,
      enChargement: false,
      dialogues: [],
      accord: null,
      libre: false,
      occupe: false,
      defi: false,
      mdp: false,
      ferme: false,
      vu: Date.now(),
      minuteur: null,
      ecran: null,
      ecranEnCours: null,
      desabonner: () => {},
    }
    o.desabonner = cdp.surEvenement((m) => evenement(o, m))
    await Promise.all([
      envoyer(o, 'Page.enable'),
      envoyer(o, 'Network.enable'),
      envoyer(o, 'Page.setLifecycleEventsEnabled', { enabled: true }),
      envoyer(o, 'Emulation.setDeviceMetricsOverride', { width: LARGEUR, height: HAUTEUR, deviceScaleFactor: 1, mobile: false }),
      envoyer(o, 'Emulation.setFocusEmulationEnabled', { enabled: true }),
      envoyer(o, 'Page.addScriptToEvaluateOnNewDocument', { source: SCRIPT_INITIAL }),
      envoyer(o, 'Page.addScriptToEvaluateOnNewDocument', { source: SCRIPT_ONGLET }),
      envoyer(o, 'Page.setInterceptFileChooserDialog', { enabled: true }),
    ])
    const arbre = (await envoyer(o, 'Page.getFrameTree')).frameTree as { frame?: { id?: string } } | undefined
    o.cadre = String(arbre?.frame?.id ?? cible)
    N.onglets.set(conv, o)
    N.fermes.delete(conv)
    toucher(o)
    return o
  } catch (e) {
    if (contexte && !cdp.ferme) await cdp.envoyer('Target.disposeBrowserContext', { browserContextId: contexte }, undefined, 5000).catch(() => {})
    await mandataire.fermer()
    throw new ErreurVue('lancement', `L'onglet du navigateur n'a pas pu s'ouvrir : ${(e as Error).message}`)
  }
}

/** Ferme l'onglet de la conversation : son contexte (cookies, stockage) est détruit, son mandataire arrêté. */
export async function fermerOnglet(conv: string, raison = 'fermé'): Promise<void> {
  const o = N.onglets.get(conv)
  if (!o) return
  N.onglets.delete(conv)
  N.files.delete(conv)
  o.ferme = true
  if (o.minuteur) clearTimeout(o.minuteur)
  o.desabonner()
  N.fermes.set(conv, { url: o.ecran?.url || o.document?.url || '', raison })
  while (N.fermes.size > 50) N.fermes.delete(N.fermes.keys().next().value as string)
  if (!o.inst.cdp.ferme) await o.inst.cdp.envoyer('Target.disposeBrowserContext', { browserContextId: o.contexte }, undefined, 5000).catch(() => {})
  await o.mandataire.fermer().catch(() => {})
  armerArret() // le navigateur s'arrêtera s'il ne sert plus
}

export async function fermerTousLesOnglets(): Promise<void> {
  await Promise.all([...N.onglets.keys()].map((c) => fermerOnglet(c)))
}

/** Onglets ouverts (tests). */
export const etatOnglets = () =>
  [...N.onglets.values()].map((o) => ({ conv: o.conv, contexte: o.contexte, port: o.mandataire.port, libre: o.libre, connexions: [...o.mandataire.connexions] }))

async function ongletVivant(conv: string): Promise<Onglet | null> {
  const o = N.onglets.get(conv)
  if (!o) return null
  if (o.ferme || o.inst.cdp.ferme) {
    await fermerOnglet(conv, 'le navigateur s’est arrêté')
    return null
  }
  return o
}

// ---------- la page : scripts, capture, attente

async function monde(o: Onglet): Promise<number> {
  if (o.monde) return o.monde
  const r = await envoyer(o, 'Page.createIsolatedWorld', { frameId: o.cadre, worldName: 'lumen' })
  o.monde = Number(r.executionContextId)
  return o.monde
}

async function evaluer<T>(o: Onglet, expression: string, delai = 10_000): Promise<T> {
  for (let essai = 0; ; essai++) {
    try {
      const contextId = await monde(o)
      const r = await envoyer(o, 'Runtime.evaluate', { expression, contextId, returnByValue: true, awaitPromise: true }, delai)
      const ex = r.exceptionDetails as { text?: string; exception?: { description?: string } } | undefined
      if (ex) throw new Error(`script de la page en échec (${String(ex.exception?.description ?? ex.text ?? '').split('\n')[0].slice(0, 200)})`)
      return (r.result as { value?: T } | undefined)?.value as T
    } catch (e) {
      // Document remplacé entre-temps (navigation) : nouveau monde isolé
      if (essai < 2 && /context|contexte|Cannot find|destroyed/i.test((e as Error).message)) {
        o.monde = null
        continue
      }
      throw e
    }
  }
}

const outils = <T>(o: Onglet, appel: string) => evaluer<T>(o, `${OUTILS};globalThis.__lumen.${appel}`)

/** Capture de l'écran, numéros des éléments dessinés dessus (`mise` : celui à valider, en rouge ; -1 : sans numéros). */
async function capturer(o: Onglet, mise = 0): Promise<string> {
  if (mise >= 0) await outils(o, `dessiner(${mise})`).catch(() => {})
  try {
    let cap = await envoyer(o, 'Page.captureScreenshot', { format: 'jpeg', quality: 72, captureBeyondViewport: false, optimizeForSpeed: true })
    if (String(cap.data ?? '').length > 2_000_000) cap = await envoyer(o, 'Page.captureScreenshot', { format: 'jpeg', quality: 45, captureBeyondViewport: false })
    return `data:image/jpeg;base64,${String(cap.data ?? '')}`
  } finally {
    if (mise >= 0) await outils(o, 'effacer()').catch(() => {})
  }
}

/** Après une action : si un chargement du document principal a commencé, il est attendu (15 s au plus). */
async function attendreNavigation(o: Onglet, debuts: number, signal: AbortSignal, delaiDebut: number): Promise<boolean> {
  const t0 = Date.now()
  for (;;) {
    if (signal.aborted || o.ferme) return o.debuts > debuts
    const commence = o.debuts > debuts
    if (commence && !o.enChargement) return true
    if (!commence && Date.now() - t0 > delaiDebut) return false
    if (Date.now() - t0 > DELAI_CHARGEMENT_MS) return commence
    await attendreMs(80, signal)
  }
}

async function apresAction(o: Onglet, debuts: number, signal: AbortSignal): Promise<boolean> {
  const nav = await attendreNavigation(o, debuts, signal, 700)
  await attendreMs(nav ? 150 : 250, signal)
  await calme(o, signal, nav ? 3000 : 1500)
  return nav
}

const MESSAGE_ROBOTS =
  "Ce site affiche une vérification anti-robots (CAPTCHA, « je ne suis pas un robot »…) : Lumen ne la contourne pas et tu n'y touches pas. L'utilisateur peut la faire lui-même dans le panneau du navigateur (il prend la main), ou cherche une autre source."

/** L'écran de l'onglet : texte, éléments numérotés, capture. `action` : ce qui vient d'être fait (première ligne). */
async function vue(o: Onglet, action: string, signal: AbortSignal, ok = true): Promise<ResultatNav> {
  if (signal.aborted) throw new Error('annulé')
  const lu = await evaluer<Lecture>(o, SCRIPT_LIRE)
  const liste = await outils<Liste>(o, 'lister()')
  const pos = await outils<Position>(o, 'position()')
  o.mdp = liste.mdp
  const image = await capturer(o, 0)
  const url = lu.url
  const titre = lu.titre.trim()
  if (/^chrome-error:/.test(url)) {
    const refus = o.mandataire.refus.at(-1)
    const pourquoi = refus
      ? `Adresse refusée par Lumen (${refus.hote}) : ${refus.raison} Seules les adresses publiques d'Internet sont ouvertes.`
      : 'La page a fini sur une erreur de chargement (adresse injoignable ?).'
    return { ok: false, output: [action, pourquoi, 'browser_back pour revenir à la page précédente.'].filter(Boolean).join('\n\n'), image, url, titre }
  }
  const texte = [lu.ecran, lu.suite].filter(Boolean).join('\n')
  o.defi = defiAntiRobots(o.document, titre, texte) || (CAPTCHA.test(sansAccents(`${titre} ${lu.ecran.slice(0, 400)}`)) && lu.ecran.length < 1500)
  const sortie = texteVue(o, lu, liste, pos, action)
  return { ok: ok && !o.defi, output: o.defi ? `${MESSAGE_ROBOTS}\n\n${sortie}` : sortie, image, url, titre }
}

const couper = (s: string, n: number) => (s.length > n ? `${s.slice(0, n).trimEnd()}…` : s)

function cheminCourt(href: string, hote: string): string {
  try {
    const u = new URL(href)
    const c = u.hostname === hote ? `${u.pathname}${u.search}` : `${u.hostname}${u.pathname === '/' ? '' : u.pathname}`
    let lisible = c
    try {
      lisible = decodeURI(c)
    } catch {
      /* adresse mal encodée : gardée telle quelle */
    }
    return couper(lisible, 70)
  } catch {
    return couper(href, 70)
  }
}

function ligneElement(e: Info, hote: string): string {
  let l = `[${e.n}] ${e.genre} « ${e.texte || '(sans texte)'} »`
  if (e.champ) l += e.valeur ? ` = « ${e.valeur} »` : ' (vide)'
  if (e.tag === 'select') l += `${e.choisi ? ` = « ${e.choisi} »` : ''}${e.options?.length ? ` (choix : ${e.options.join(' | ')})` : ''}`
  if (typeof e.coche === 'boolean') l += e.coche ? ' (coché)' : ' (non coché)'
  if (e.inactif) l += ' (inactif)'
  if (e.actif) l += ' (curseur ici)'
  if (e.href && /^https?:/i.test(e.href)) l += ` → ${cheminCourt(e.href, hote)}`
  return l
}

function texteVue(o: Onglet, lu: Lecture, liste: Liste, pos: Position, action: string): string {
  const hote = hoteDe(lu.url)
  const parties: string[] = []
  if (action) parties.push(action)
  parties.push(`${lu.titre.trim() || hote}\n${lu.url}`)
  const statut = o.document?.statut ?? 0
  if (statut >= 400) parties.push(`La page a répondu ${statut}.`)
  const fin = pos.fin ? (pos.ecrans > 1 ? ' (bas de la page)' : ' (toute la page tient à l’écran)') : ''
  parties.push(`Écran ${pos.ecran} sur ${pos.ecrans}${fin}. Capture jointe : chaque élément cliquable y porte son numéro.`)
  parties.push(lu.ecran ? `Texte visible à l'écran :\n${couper(lu.ecran, TEXTE_ECRAN)}` : "Texte visible à l'écran : (aucun : image, vidéo, ou page encore vide)")
  if (liste.elements.length)
    parties.push(
      `Éléments à l'écran (numéro pour browser_click et browser_type) :\n${liste.elements.map((e) => ligneElement(e, hote)).join('\n')}${liste.total > liste.elements.length ? `\n(et ${liste.total - liste.elements.length} autres)` : ''}`,
    )
  else parties.push("Aucun élément cliquable à l'écran.")
  if (!pos.fin) parties.push('La page continue plus bas : browser_scroll pour la suite.')
  if (o.dialogues.length) parties.push(`Fenêtres de la page : ${o.dialogues.join(' ; ')}.`)
  const bloquees = o.mandataire.refus
  if (bloquees.length) parties.push(`Bloqué par Lumen (${bloquees.length} ressource${bloquees.length > 1 ? 's' : ''}) : ${resumeBlocages(bloquees)}.`)
  if (o.mandataire.coupe()) parties.push(`(Page coupée : plus de ${LIMITE_OCTETS / 1048576} Mo téléchargés.)`)
  return parties.join('\n\n')
}

// ---------- les actions

export type ResultatNav = {
  ok: boolean
  output: string
  image?: string
  url?: string
  titre?: string
  /** Action sensible pas faite : l'interface demande à l'utilisateur, puis la relance avec ce jeton. */
  accord?: { jeton: string; categorie: Categorie; texte: string }
}
export type OptionsNav = {
  /** Jeton d'accord rendu par une demande précédente (l'utilisateur a accepté dans l'interface). */
  accord?: string
  signal?: AbortSignal
  /** Tests : faux DNS, pour la vérification préalable ET le mandataire de l'onglet. */
  resoudre?: Resoudre
}

const echecNav = (output: string): ResultatNav => ({ ok: false, output })

const MAIN_UTILISATEUR =
  "L'utilisateur a pris la main sur le navigateur (panneau « Navigateur » de Lumen) : n'agis plus sur la page. Attends qu'il te rende la main ou qu'il t'écrive ; browser_read reste possible pour voir où il en est."

const refusPerso = (quoi: string) =>
  `Refusé : c'est ${quoi}. Lumen ne laisse jamais l'IA taper de mot de passe, de numéro de carte ni de donnée personnelle. Rien n'a été tapé. Demande à l'utilisateur de le remplir lui-même dans le panneau du navigateur (bouton « Prendre la main »), puis continue quand il te le dit.`

/** Adresse donnée par le modèle : https:// ajouté devant un simple nom de domaine. */
function adresse(v: unknown): URL | string {
  let s = String(v ?? '').trim()
  if (!s) return 'Paramètre « url » manquant.'
  if (/^[\w-]+(\.[\w-]+)+(:\d+)?([/?#]|$)/.test(s)) s = `https://${s}`
  try {
    const u = new URL(s)
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return 'Seules les adresses http(s) sont acceptées.'
    return u
  } catch {
    return `Adresse invalide : ${s.slice(0, 200)}`
  }
}

const numero = (v: unknown): number => {
  const n = Number(String(v ?? '').replace(/[^\d]/g, ''))
  return Number.isInteger(n) && n > 0 && n < 10_000 ? n : 0
}

/** Clé de l'accord : la même action sur le même élément de la même page. */
const cleAccord = (o: Onglet, quoi: string, e: Info) => `${quoi}|${o.document?.url ?? ''}|${e.n}|${e.genre}|${e.texte}|${e.href}`

function accordValide(o: Onglet, cle: string, jeton?: string): boolean {
  const a = o.accord
  if (!jeton || !a || a.jeton !== jeton || a.cle !== cle || Date.now() - a.quand > ACCORD_MS) return false
  o.accord = null // une seule fois
  return true
}

async function demanderAccord(o: Onglet, i: number, categorie: Categorie, cle: string, texte: string): Promise<ResultatNav> {
  const jeton = randomBytes(18).toString('base64url')
  o.accord = { jeton, cle, quand: Date.now() }
  await outils(o, `montrer(${i})`).catch(() => {})
  const image = await capturer(o, i + 1)
  const info = await o.inst.cdp.envoyer('Target.getTargetInfo', { targetId: o.cible }).catch(() => ({}) as Obj)
  const t = (info.targetInfo ?? {}) as { url?: string; title?: string }
  return {
    ok: false,
    output: `Action en attente de la validation de l'utilisateur (${LIBELLES[categorie]}) : ${texte}.`,
    image,
    url: t.url,
    titre: t.title,
    accord: { jeton, categorie, texte },
  }
}

/** L'élément visé : par numéro, par texte, ou (champ) celui qui a le curseur, sinon le premier champ de recherche. */
async function trouverCible(o: Onglet, args: Obj, champ: boolean): Promise<{ i: number; e: Info } | { erreur: string }> {
  const n = numero(args.element)
  if (n) {
    const e = await outils<Info | null>(o, `infos(${n - 1})`)
    return e ? { i: n - 1, e } : { erreur: `Pas d'élément [${n}] : la page a changé, ou ce numéro n'existe pas. Reprends un numéro de la liste à jour ci-dessous.` }
  }
  const texte = champ ? '' : String(args.text ?? args.texte ?? '').trim()
  if (texte) {
    const i = await outils<number>(o, `chercher(${JSON.stringify(texte.slice(0, 200))}, false)`)
    const e = i >= 0 ? await outils<Info | null>(o, `infos(${i})`) : null
    return e ? { i, e } : { erreur: `Aucun élément « ${texte.slice(0, 100)} » dans la page. Choisis un numéro de la liste ci-dessous.` }
  }
  if (champ) {
    const i = await outils<number>(o, 'champParDefaut()')
    const e = i >= 0 ? await outils<Info | null>(o, `infos(${i})`) : null
    return e ? { i, e } : { erreur: "Aucun champ où taper à l'écran : donne element (le numéro du champ)." }
  }
  return { erreur: "Donne element (le numéro entre crochets dans la liste) ou text (le texte de l'élément)." }
}

/** L'élément dans la ligne d'action, sans son numéro : la liste qui suit est renumérotée (la page a pu changer). */
const decrire = (e: Info) => `${e.genre} « ${e.texte || '(sans texte)'} »`

async function verifierLien(e: Info, resoudre: Resoudre): Promise<string | null> {
  if (!e.href || e.genre !== 'lien') return null
  if (/^(javascript:|#)/i.test(e.href)) return null
  if (!/^https?:/i.test(e.href)) return `Ce lien n'est pas une page web (${e.href.split(':')[0]}:) : Lumen ne l'ouvre pas.`
  let u: URL
  try {
    u = new URL(e.href)
  } catch {
    return null
  }
  const ip = await cibleVerifiee(u, resoudre)
  return 'refus' in ip ? `Lien refusé par Lumen (${u.hostname}) : ${ip.refus}` : null
}

async function cliquerA(o: Onglet, x: number, y: number, clics = 1) {
  await envoyer(o, 'Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none' })
  await envoyer(o, 'Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', buttons: 1, clickCount: clics })
  await envoyer(o, 'Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', buttons: 0, clickCount: clics })
}

type Touche = { key: string; code: string; kc: number; text?: string }
const TOUCHES: Record<string, Touche> = {
  Enter: { key: 'Enter', code: 'Enter', kc: 13, text: '\r' },
  Tab: { key: 'Tab', code: 'Tab', kc: 9 },
  Escape: { key: 'Escape', code: 'Escape', kc: 27 },
  Backspace: { key: 'Backspace', code: 'Backspace', kc: 8 },
  Delete: { key: 'Delete', code: 'Delete', kc: 46 },
  ArrowDown: { key: 'ArrowDown', code: 'ArrowDown', kc: 40 },
  ArrowUp: { key: 'ArrowUp', code: 'ArrowUp', kc: 38 },
  ArrowLeft: { key: 'ArrowLeft', code: 'ArrowLeft', kc: 37 },
  ArrowRight: { key: 'ArrowRight', code: 'ArrowRight', kc: 39 },
  PageDown: { key: 'PageDown', code: 'PageDown', kc: 34 },
  PageUp: { key: 'PageUp', code: 'PageUp', kc: 33 },
  Home: { key: 'Home', code: 'Home', kc: 36 },
  End: { key: 'End', code: 'End', kc: 35 },
  Space: { key: ' ', code: 'Space', kc: 32, text: ' ' },
}
export const NOMS_TOUCHES = Object.keys(TOUCHES)

/** « entrée », « Return », « flèche bas »… → nom de TOUCHES, ou null. */
function normaliserTouche(v: unknown): string | null {
  const brut = String(v ?? '').trim()
  if (TOUCHES[brut]) return brut
  const s = sansAccents(brut).replace(/[^a-z ]/g, '').trim()
  const table: Record<string, string> = {
    enter: 'Enter', entree: 'Enter', return: 'Enter', retour: 'Enter', valider: 'Enter',
    tab: 'Tab', tabulation: 'Tab',
    escape: 'Escape', esc: 'Escape', echap: 'Escape', echappement: 'Escape',
    backspace: 'Backspace', effacer: 'Backspace', delete: 'Delete', suppr: 'Delete', supprimer: 'Delete',
    arrowdown: 'ArrowDown', down: 'ArrowDown', bas: 'ArrowDown', 'fleche bas': 'ArrowDown',
    arrowup: 'ArrowUp', up: 'ArrowUp', haut: 'ArrowUp', 'fleche haut': 'ArrowUp',
    arrowleft: 'ArrowLeft', left: 'ArrowLeft', gauche: 'ArrowLeft', 'fleche gauche': 'ArrowLeft',
    arrowright: 'ArrowRight', right: 'ArrowRight', droite: 'ArrowRight', 'fleche droite': 'ArrowRight',
    pagedown: 'PageDown', 'page down': 'PageDown', 'page suivante': 'PageDown',
    pageup: 'PageUp', 'page up': 'PageUp', 'page precedente': 'PageUp',
    home: 'Home', debut: 'Home', end: 'End', fin: 'End',
    space: 'Space', espace: 'Space',
  }
  return table[s] ?? table[s.replace(/ /g, '')] ?? null
}

async function touche(o: Onglet, nom: string, modifiers = 0) {
  const t = TOUCHES[nom]
  await envoyer(o, 'Input.dispatchKeyEvent', {
    type: t.text ? 'keyDown' : 'rawKeyDown',
    key: t.key,
    code: t.code,
    windowsVirtualKeyCode: t.kc,
    nativeVirtualKeyCode: t.kc,
    modifiers,
    ...(t.text ? { text: t.text, unmodifiedText: t.text } : {}),
  })
  await envoyer(o, 'Input.dispatchKeyEvent', { type: 'keyUp', key: t.key, code: t.code, windowsVirtualKeyCode: t.kc, nativeVirtualKeyCode: t.kc, modifiers })
}

/** Tout sélectionner dans le champ qui a le curseur (commande d'édition du navigateur, quel que soit le système). */
async function toutSelectionner(o: Onglet) {
  await envoyer(o, 'Input.dispatchKeyEvent', { type: 'rawKeyDown', key: 'a', code: 'KeyA', windowsVirtualKeyCode: 65, commands: ['selectAll'] })
  await envoyer(o, 'Input.dispatchKeyEvent', { type: 'keyUp', key: 'a', code: 'KeyA', windowsVirtualKeyCode: 65 })
}

/** Navigation vers une adresse dans l'onglet ; rend un échec si elle est refusée ou ne charge pas. */
async function naviguerOnglet(o: Onglet, url: string, signal: AbortSignal): Promise<{ ok: true } | { ok: false; output: string }> {
  o.document = null
  const debuts = o.debuts
  const nav = await envoyer(o, 'Page.navigate', { url }, DELAI_CHARGEMENT_MS + 2000)
  const erreur = String(nav.errorText ?? '')
  if (erreur || nav.isDownload) {
    const refus = o.mandataire.refus.find((r) => r.hote === hoteDe(url)) ?? o.mandataire.refus.at(-1)
    if (nav.isDownload || (/ERR_ABORTED/.test(erreur) && !refus))
      return { ok: false, output: "Cette adresse lance le téléchargement d'un fichier (ou a été interrompue) : refusé, le navigateur de Lumen n'enregistre rien. web_fetch peut lire un fichier texte." }
    if (refus) return { ok: false, output: `Adresse refusée par Lumen (${refus.hote}) : ${refus.raison} Seules les adresses publiques d'Internet sont ouvertes.` }
    return { ok: false, output: `Page injoignable (${erreur.replace(/^net::/, '')}).` }
  }
  if (nav.loaderId) await attendreNavigation(o, debuts, signal, 2000)
  await calme(o, signal, 3000)
  const doc = o.document as Instance['document']
  const refusDoc = doc?.entetes['x-lumen-refus']
  if (refusDoc) return { ok: false, output: `Adresse refusée par Lumen (${hoteDe(doc?.url ?? url)}) : ${decodeURIComponent(refusDoc)} Seules les adresses publiques d'Internet sont ouvertes.` }
  return { ok: true }
}

async function ouvrir(conv: string, args: Obj, options: OptionsNav, signal: AbortSignal): Promise<ResultatNav> {
  const u = adresse(args.url)
  if (typeof u === 'string') return echecNav(u)
  // Vérifiée avant tout, avec les règles du mandataire : un refus est immédiat, rien n'est lancé
  const ip = await cibleVerifiee(u, options.resoudre ?? resoudreDns)
  if ('refus' in ip) return echecNav(`Adresse refusée par Lumen : ${ip.refus}`)
  const o = (await ongletVivant(conv)) ?? (await creerOnglet(conv, options.resoudre ?? null))
  toucher(o)
  if (o.libre) return echecNav(MAIN_UTILISATEUR)
  o.occupe = true
  try {
    o.mandataire.remettreAZero()
    o.dialogues = []
    o.defi = false
    const n = await naviguerOnglet(o, u.href, signal)
    if (!n.ok) return { ...n, image: await capturer(o, -1).catch(() => undefined) }
    return await vue(o, '', signal)
  } finally {
    o.occupe = false
  }
}

async function cliquer(o: Onglet, args: Obj, options: OptionsNav, signal: AbortSignal): Promise<ResultatNav> {
  const c = await trouverCible(o, args, false)
  if ('erreur' in c) return vue(o, c.erreur, signal, false)
  const { i, e } = c
  if (e.inactif) return vue(o, `${decrire(e)} est inactif : il ne réagit pas au clic.`, signal, false)
  if (e.type === 'file' || e.genre === 'envoi de fichier') return echecNav("Refusé : c'est un envoi de fichier. Lumen n'envoie aucun fichier de l'ordinateur à un site.")
  if (CAPTCHA.test(sansAccents(e.texte)) || o.defi) return echecNav(MESSAGE_ROBOTS)
  const lien = await verifierLien(e, options.resoudre ?? resoudreDns)
  if (lien) return vue(o, lien, signal, false)
  const categorie = accordClic(e, o.mdp)
  if (categorie) {
    const cle = cleAccord(o, 'clic', e)
    if (!accordValide(o, cle, options.accord))
      return demanderAccord(o, i, categorie, cle, `cliquer sur ${e.genre === 'lien' ? 'le lien' : `le ${e.genre}`} « ${e.texte} » (${hoteDe(o.document?.url ?? '')})`)
  }
  const p = await outils<{ x: number; y: number } | { erreur: string; par?: string }>(o, `viser(${i})`)
  if ('erreur' in p)
    return vue(
      o,
      p.erreur === 'couvert'
        ? `${decrire(e)} est caché par autre chose${p.par ? ` (« ${p.par} »)` : ''} : une fenêtre ou une bannière (cookies ?) est par-dessus. Ferme-la d'abord (refuse les cookies non nécessaires).`
        : `${decrire(e)} n'est plus visible : la page a changé.`,
      signal,
      false,
    )
  const debuts = o.debuts
  await cliquerA(o, p.x, p.y)
  const nav = await apresAction(o, debuts, signal)
  return vue(o, `Clic sur ${decrire(e)}${nav ? ' : nouvelle page.' : '.'}`, signal)
}

async function taper(o: Onglet, args: Obj, options: OptionsNav, signal: AbortSignal): Promise<ResultatNav> {
  const texte = String(args.text ?? args.texte ?? '')
  if (texte.length > MAX_SAISIE) return echecNav(`Texte trop long (${texte.length} caractères, ${MAX_SAISIE} au plus).`)
  // Les petits modèles envoient parfois « "True" », « "1" » ou « "oui" » au lieu de true
  const entree = args.enter === true || args.enter === 1 || /^(true|1|oui|yes)$/i.test(String(args.enter ?? '').trim())
  if (o.defi) return echecNav(MESSAGE_ROBOTS)
  const c = await trouverCible(o, args, true)
  if ('erreur' in c) return vue(o, c.erreur, signal, false)
  const { i, e } = c
  if (!e.champ && e.tag !== 'select') return vue(o, `${decrire(e)} n'est pas un champ où taper. Choisis un champ de la liste.`, signal, false)
  if (e.inactif) return vue(o, `${decrire(e)} est inactif ou en lecture seule.`, signal, false)
  const interdit = champInterdit(e) ?? texteInterdit(texte)
  if (interdit) return echecNav(refusPerso(interdit))
  if (CAPTCHA.test(sansAccents(`${e.texte} ${e.nom} ${e.id}`))) return echecNav(MESSAGE_ROBOTS)
  if (e.tag === 'select') {
    const debuts = o.debuts
    const r = await outils<{ choisi: string } | { erreur: string; options?: string[] }>(o, `choisir(${i}, ${JSON.stringify(texte)})`)
    if ('erreur' in r) return vue(o, `Aucun choix « ${texte} » dans ${decrire(e)}${r.options?.length ? ` (choix : ${r.options.join(' | ')})` : ''}.`, signal, false)
    const nav = await apresAction(o, debuts, signal)
    return vue(o, `Choisi « ${r.choisi} » dans ${decrire(e)}${nav ? ' : nouvelle page.' : '.'}`, signal)
  }
  const categorie = entree ? accordEntree(e, o.mdp) : null
  if (categorie) {
    const cle = cleAccord(o, `taper ${texte}`, e)
    if (!accordValide(o, cle, options.accord))
      return demanderAccord(o, i, categorie, cle, `taper « ${couper(texte, 200)} » dans « ${e.texte} » puis appuyer sur Entrée (${hoteDe(o.document?.url ?? '')})`)
  }
  const p = await outils<{ x: number; y: number } | { erreur: string; par?: string }>(o, `viser(${i})`)
  if ('erreur' in p)
    return vue(o, p.erreur === 'couvert' ? `${decrire(e)} est caché par autre chose${p.par ? ` (« ${p.par} »)` : ''} : ferme d'abord ce qui est par-dessus.` : `${decrire(e)} n'est plus visible.`, signal, false)
  await cliquerA(o, p.x, p.y)
  await attendreMs(200, signal)
  // Le curseur est peut-être allé ailleurs (faux champ qui ouvre le vrai) : revérifié avant de taper
  type Prep = { ok: boolean; sensible?: boolean; type?: string; auto?: string; nom?: string; id?: string; place?: string; etiquette?: string; texte?: string; genre?: string; autre?: boolean }
  const prep = await outils<Prep>(o, `apresClic(${i})`)
  if (!prep.ok) return vue(o, `${decrire(e)} ne prend pas le curseur : rien n'a été tapé.`, signal, false)
  const ailleurs = champInterdit({
    type: prep.type ?? '',
    auto: prep.auto ?? '',
    genre: prep.genre ?? '',
    nom: prep.nom ?? '',
    id: prep.id ?? '',
    place: prep.place ?? '',
    etiquette: prep.etiquette ?? '',
    texte: prep.texte ?? '',
    sensible: !!prep.sensible,
  })
  if (ailleurs) return echecNav(refusPerso(ailleurs))
  await toutSelectionner(o)
  if (texte) await envoyer(o, 'Input.insertText', { text: texte })
  else await touche(o, 'Backspace')
  const valeur = await outils<string | null>(o, 'valeur()')
  const note = valeur === null || valeur.trim() === texte.trim() ? '' : ` Le champ contient maintenant « ${couper(valeur.replace(/\s+/g, ' '), 120)} » (la page l'a peut-être mis en forme).`
  const ou = prep.autre ? `le champ « ${prep.texte} » (ouvert par ${decrire(e)})` : decrire(e)
  if (!entree) {
    await attendreMs(300, signal) // suggestions qui s'affichent
    await calme(o, signal, 1500)
    return vue(o, `Tapé « ${couper(texte, 200)} » dans ${ou}.${note}`, signal)
  }
  const debuts = o.debuts
  await touche(o, 'Enter')
  const nav = await apresAction(o, debuts, signal)
  return vue(o, `Tapé « ${couper(texte, 200)} » dans ${ou}, puis Entrée${nav ? ' : nouvelle page.' : '.'}${note}`, signal)
}

async function appuyer(o: Onglet, args: Obj, options: OptionsNav, signal: AbortSignal): Promise<ResultatNav> {
  const nom = normaliserTouche(args.key ?? args.touche)
  if (!nom) return echecNav(`Touche inconnue : « ${String(args.key ?? '').slice(0, 40)} ». Touches possibles : ${NOMS_TOUCHES.join(', ')}.`)
  if (o.defi && (nom === 'Enter' || nom === 'Space')) return echecNav(MESSAGE_ROBOTS)
  // Entrée ou Espace : comme un clic sur l'élément qui a le curseur, ou l'envoi de son formulaire
  if (nom === 'Enter' || nom === 'Space') {
    const i = await outils<number>(o, 'actif()')
    const e = i >= 0 ? await outils<Info | null>(o, `infos(${i})`) : null
    if (e) {
      if (CAPTCHA.test(sansAccents(e.texte))) return echecNav(MESSAGE_ROBOTS)
      const categorie = e.champ ? (nom === 'Enter' ? accordEntree(e, o.mdp) : null) : accordClic(e, o.mdp)
      if (categorie) {
        const cle = cleAccord(o, `touche ${nom}`, e)
        if (!accordValide(o, cle, options.accord))
          return demanderAccord(o, i, categorie, cle, `appuyer sur ${nom === 'Enter' ? 'Entrée' : 'Espace'} dans « ${e.texte} » (${hoteDe(o.document?.url ?? '')})`)
      }
    }
  }
  const debuts = o.debuts
  await touche(o, nom)
  const nav = await apresAction(o, debuts, signal)
  return vue(o, `Touche ${nom}${nav ? ' : nouvelle page.' : '.'}`, signal)
}

async function defilerOnglet(o: Onglet, args: Obj, signal: AbortSignal): Promise<ResultatNav> {
  const haut = /^(up|haut|monter|remonter|top)/i.test(sansAccents(String(args.direction ?? 'down')))
  const n = Math.min(10, Math.max(1, Math.round(Number(args.screens ?? args.ecrans) || 1)))
  const r = await outils<Position & { bouge: boolean }>(o, `defiler(${haut ? -1 : 1}, ${n})`)
  await attendreMs(300, signal) // images et suites chargées au défilement
  await calme(o, signal, 2000)
  const sens = haut ? 'haut' : 'bas'
  return vue(o, r.bouge ? `Défilé de ${n} écran${n > 1 ? 's' : ''} vers le ${sens}.` : `La page ne défile plus vers le ${sens} (${haut ? 'début' : 'fin'} de la page).`, signal)
}

async function retour(o: Onglet, signal: AbortSignal): Promise<ResultatNav> {
  const h = await envoyer(o, 'Page.getNavigationHistory')
  const i = Number(h.currentIndex)
  const entrees = (h.entries ?? []) as { id: number; url: string }[]
  const avant = i > 0 ? entrees[i - 1] : undefined
  if (!avant || /^about:blank/.test(avant.url)) return vue(o, 'Pas de page précédente dans cet onglet.', signal, false)
  o.document = null
  o.defi = false
  const debuts = o.debuts
  await envoyer(o, 'Page.navigateToHistoryEntry', { entryId: avant.id })
  await attendreNavigation(o, debuts, signal, 1500)
  await calme(o, signal, 2500)
  return vue(o, 'Retour à la page précédente.', signal)
}

async function agir(conv: string, action: string, args: Obj, options: OptionsNav, signal: AbortSignal): Promise<ResultatNav> {
  if (action === 'open') return ouvrir(conv, args, options, signal)
  const o = await ongletVivant(conv)
  if (!o) {
    const f = N.fermes.get(conv)
    return echecNav(
      f
        ? `L'onglet du navigateur a été fermé (${f.raison})${f.url ? ` ; il montrait ${f.url}` : ''}. Rouvre une page avec browser_open.`
        : 'Aucune page ouverte dans le navigateur : commence par browser_open avec une adresse.',
    )
  }
  toucher(o)
  if (action === 'read') return vue(o, '', signal)
  if (o.libre) return echecNav(MAIN_UTILISATEUR)
  o.occupe = true
  o.mandataire.remettreAZero()
  o.dialogues = []
  try {
    switch (action) {
      case 'click':
        return await cliquer(o, args, options, signal)
      case 'type':
        return await taper(o, args, options, signal)
      case 'key':
        return await appuyer(o, args, options, signal)
      case 'scroll':
        return await defilerOnglet(o, args, signal)
      case 'back':
        return await retour(o, signal)
      default:
        return echecNav(`Action inconnue : ${action}`)
    }
  } finally {
    o.occupe = false
  }
}

/** Une action de l'IA dans l'onglet de la conversation `conv` (outil browser_<action>). */
export async function actionNavigateur(conv: string, outil: string, args: Obj, options: OptionsNav = {}): Promise<ResultatNav> {
  if (!CONV_VALIDE.test(conv)) return echecNav('Conversation inconnue : le navigateur ne peut pas lui garder un onglet.')
  const action = outil.replace(/^browser_/, '')
  if (!(ACTIONS as readonly string[]).includes(action)) return echecNav(`Outil inconnu : ${outil}`)
  const minuterie = AbortSignal.timeout(DELAI_ACTION_MS)
  const signal = options.signal ? AbortSignal.any([options.signal, minuterie]) : minuterie
  return enFile(conv, async () => {
    try {
      return await agir(conv, action, args, options, signal)
    } catch (e) {
      if (options.signal?.aborted) return echecNav('Action annulée.')
      if (minuterie.aborted) return echecNav(`L'action n'a pas abouti à temps (${DELAI_ACTION_MS / 1000} s au plus).`)
      if (e instanceof ErreurVue) return echecNav(e.message)
      return echecNav(`Navigateur : ${(e as Error).message}`)
    } finally {
      armerArret()
    }
  })
}

// ---------- le panneau de l'utilisateur

/**
 * Image de l'onglet pour le panneau (sans numéros), gardée 150 ms : plusieurs regards ne la refont pas. Regarder ne
 * compte pas comme une activité : l'onglet se ferme quand même après le délai sans action (de l'IA ou de l'utilisateur).
 */
export async function ecranOnglet(conv: string): Promise<{ jpeg: Buffer; url: string; titre: string; etat: 'libre' | 'ia' | 'pret' } | null> {
  const o = await ongletVivant(conv)
  if (!o) return null
  if (!o.ecran || Date.now() - o.ecran.quand > 150) {
    o.ecranEnCours ??= (async () => {
      const [cap, info] = await Promise.all([
        envoyer(o, 'Page.captureScreenshot', { format: 'jpeg', quality: 60, captureBeyondViewport: false, optimizeForSpeed: true }, 8000),
        o.inst.cdp.envoyer('Target.getTargetInfo', { targetId: o.cible }, undefined, 5000).catch(() => ({}) as Obj),
      ])
      const t = (info.targetInfo ?? {}) as { url?: string; title?: string }
      o.ecran = { quand: Date.now(), jpeg: Buffer.from(String(cap.data ?? ''), 'base64'), url: String(t.url ?? ''), titre: String(t.title ?? '') }
    })().finally(() => {
      o.ecranEnCours = null
    })
    await o.ecranEnCours
  }
  const e = o.ecran
  if (!e) return null
  return { jpeg: e.jpeg, url: e.url, titre: e.titre, etat: o.libre ? 'libre' : o.occupe ? 'ia' : 'pret' }
}

const MODIFICATEURS = (b: Obj) => (b.alt ? 1 : 0) | (b.ctrl ? 2 : 0) | (b.meta ? 4 : 0) | (b.shift ? 8 : 0)
const COMMANDES: Record<string, string> = { a: 'selectAll', c: 'copy', x: 'cut', v: 'paste', z: 'undo', y: 'redo' }

/**
 * Ce que fait l'utilisateur dans le panneau. La barre (adresse, retour, avant, recharger) marche toujours ; la page
 * elle-même (clic, molette, touches, texte) seulement quand il a pris la main (« main », libre : true).
 */
export async function entreeUtilisateur(conv: string, b: Obj, options: Pick<OptionsNav, 'resoudre'> = {}): Promise<{ ok: boolean; output?: string; libre?: boolean }> {
  if (!CONV_VALIDE.test(conv)) return { ok: false, output: 'Conversation inconnue.' }
  const type = String(b.type ?? '')
  if (type === 'aller') {
    const u = adresse(b.url)
    if (typeof u === 'string') return { ok: false, output: u }
    const ip = await cibleVerifiee(u, options.resoudre ?? resoudreDns)
    if ('refus' in ip) return { ok: false, output: `Adresse refusée par Lumen : ${ip.refus}` }
    return enFile(conv, async () => {
      const o = (await ongletVivant(conv)) ?? (await creerOnglet(conv, options.resoudre ?? null))
      toucher(o)
      o.mandataire.remettreAZero()
      const n = await naviguerOnglet(o, u.href, AbortSignal.timeout(DELAI_ACTION_MS))
      return n.ok ? { ok: true } : { ok: false, output: n.output }
    })
  }
  const o = await ongletVivant(conv)
  if (!o) return { ok: false, output: 'Aucun onglet ouvert pour cette conversation.' }
  toucher(o)
  if (type === 'main') {
    o.libre = !!b.libre
    return { ok: true, libre: o.libre }
  }
  if (type === 'retour' || type === 'avant' || type === 'recharger')
    return enFile(conv, async () => {
      if (type === 'recharger') await envoyer(o, 'Page.reload')
      else {
        const h = await envoyer(o, 'Page.getNavigationHistory')
        const entrees = (h.entries ?? []) as { id: number; url: string }[]
        const cible = entrees[Number(h.currentIndex) + (type === 'retour' ? -1 : 1)]
        if (!cible || /^about:blank/.test(cible.url)) return { ok: false, output: type === 'retour' ? 'Pas de page précédente.' : 'Pas de page suivante.' }
        await envoyer(o, 'Page.navigateToHistoryEntry', { entryId: cible.id })
      }
      return { ok: true }
    })
  if (!o.libre) return { ok: false, output: 'Prenez la main pour cliquer et taper dans la page.' }
  const x = Math.round(Math.min(1, Math.max(0, Number(b.x) || 0)) * (LARGEUR - 1))
  const y = Math.round(Math.min(1, Math.max(0, Number(b.y) || 0)) * (HAUTEUR - 1))
  return enFile(conv, async () => {
    switch (type) {
      case 'clic':
        await cliquerA(o, x, y, b.double ? 2 : 1)
        break
      case 'molette':
        await envoyer(o, 'Input.dispatchMouseEvent', { type: 'mouseWheel', x, y, deltaX: 0, deltaY: Math.max(-20, Math.min(20, Number(b.dy) || 0)) * 100 })
        break
      case 'texte':
        await envoyer(o, 'Input.insertText', { text: String(b.text ?? '').slice(0, 10_000) })
        break
      case 'touche': {
        const cle = String(b.key ?? '')
        const mods = MODIFICATEURS(b)
        const raccourci = (b.ctrl || b.meta) && COMMANDES[cle.toLowerCase()]
        const nom = cle === ' ' ? 'Space' : cle
        if (raccourci) {
          const code = `Key${cle.toUpperCase()}`
          const kc = cle.toUpperCase().charCodeAt(0)
          await envoyer(o, 'Input.dispatchKeyEvent', { type: 'rawKeyDown', key: cle, code, windowsVirtualKeyCode: kc, modifiers: mods, commands: [raccourci] })
          await envoyer(o, 'Input.dispatchKeyEvent', { type: 'keyUp', key: cle, code, windowsVirtualKeyCode: kc, modifiers: mods })
        } else if (TOUCHES[nom]) await touche(o, nom, mods)
        else if ([...cle].length === 1 && !b.ctrl && !b.meta) await envoyer(o, 'Input.insertText', { text: cle })
        break
      }
      default:
        return { ok: false, output: 'Commande inconnue.' }
    }
    return { ok: true }
  })
}

// ---------- routes du pont (agent/bridge.ts)

type Send = (res: ServerResponse, status: number, data: unknown) => void
const objet = (v: unknown): Obj => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {})

/** /agent/web/navigateur… (le jeton est vérifié par le pont avant l'appel). `essai` : tests seulement (faux DNS). */
export async function routeNavigateur(
  req: IncomingMessage,
  res: ServerResponse,
  send: Send,
  readBody: (req: IncomingMessage) => Promise<unknown>,
  essai: Pick<OptionsNav, 'resoudre'> = {},
) {
  const u = new URL(req.url ?? '', 'http://127.0.0.1')
  try {
    if (u.pathname === '/agent/web/navigateur/ecran') {
      if (req.method !== 'GET') return send(res, 405, { ok: false, output: 'Méthode non permise' })
      const e = await ecranOnglet(u.searchParams.get('conv') ?? '')
      res.setHeader('Cache-Control', 'no-store')
      if (!e) {
        res.statusCode = 204
        return res.end()
      }
      res.statusCode = 200
      res.setHeader('Content-Type', 'image/jpeg')
      res.setHeader('x-lumen-url', encodeURIComponent(e.url))
      res.setHeader('x-lumen-titre', encodeURIComponent(e.titre.slice(0, 300)))
      res.setHeader('x-lumen-etat', e.etat)
      return res.end(e.jpeg)
    }
    if (req.method !== 'POST') return send(res, 405, { ok: false, output: 'Méthode non permise' })
    const b = objet(await readBody(req))
    const conv = String(b.conv ?? '')
    if (u.pathname === '/agent/web/navigateur') {
      // « Arrêter » dans Lumen (ou page rechargée) : l'action s'arrête aussi
      const ctl = new AbortController()
      res.on('close', () => {
        if (!res.writableEnded) ctl.abort()
      })
      const r = await actionNavigateur(conv, String(b.outil ?? ''), objet(b.args), {
        accord: typeof b.accord === 'string' ? b.accord : undefined,
        signal: ctl.signal,
        resoudre: essai.resoudre,
      })
      return send(res, 200, r)
    }
    if (u.pathname === '/agent/web/navigateur/entree') return send(res, 200, await entreeUtilisateur(conv, b, essai))
    if (u.pathname === '/agent/web/navigateur/fermer') {
      await enFile(conv, () => fermerOnglet(conv, "fermé par l'utilisateur"))
      return send(res, 200, { ok: true })
    }
    return send(res, 404, { ok: false, output: 'Route inconnue' })
  } catch (e) {
    return send(res, 500, { ok: false, output: `Navigateur : ${(e as Error).message}` })
  }
}
