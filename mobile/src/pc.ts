// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * L'ordinateur jumelé : lien de jumelage (QR code), adresses à essayer (réseau local d'abord, puis l'adresse publique
 * de la box, en direct), état, modèles, mode mémoire, discussion en flux (avec les outils de l'assistant), recherche
 * sur Internet par l'ordinateur. Aucun service tiers. Routes :
 * agent/distant.ts (côté ordinateur).
 */
import { demander, ErreurLien, plateforme, secretEcrire, secretEffacer, secretLire, type Reponse } from './lien'
import type { AppelOutil, Source } from './outils'

export type Pc = {
  nom: string
  adresses: string[]
  port: number
  empreinte: string
  jeton: string
  appareil: { id: string; nom: string }
}

export type Charge = { name: string; size: number; size_vram?: number; expires_at?: string; context_length?: number; attente?: number }
/**
 * Mode mémoire du moteur de l'ordinateur (agent/moteurs.ts) : auto (économe, grandit jusqu'au mode rapide dans la
 * mémoire libre du Mac et la rend sous la pression ; le défaut sous macOS), rapide ou économe.
 */
export type ModeMemoire = 'auto' | 'rapide' | 'econome'
export type EtatPc = {
  pc: string
  appareil: { id: string; nom: string }
  adresses: { ip: string; type: 'reseau' | 'prive' | 'nom' | 'internet' }[]
  port: number
  memoire: ModeMemoire | null
  charges: Charge[]
  /** Lumen permet la recherche sur Internet pour l'assistant (absent : ancienne version de Lumen, sans recherche). */
  web?: boolean
  /** L'ordinateur garde les photos reçues : le téléphone n'envoie ensuite que leur empreinte (« ref:… »). */
  images_ref?: boolean
  /** L'ordinateur accepte les corps de requête compressés (gzip). */
  gzip?: boolean
  /** L'ordinateur reçoit les photos en avance (POST /v1/images), dès qu'elles sont jointes. */
  images_avance?: boolean
  /** Ce que CE téléphone peut faire sur l'ordinateur (donné sur le PC) : pc = agir sur lui (commandes, fichiers, VPN,
   *  chaque action acceptée ici) ; fichiers = lui envoyer des fichiers. Absent : ancienne version de Lumen. */
  permissions?: { gestion?: boolean; synchro?: boolean; pc?: boolean; fichiers?: boolean }
  /** Système de l'ordinateur (seulement avec la permission « pc ») : ses commandes et ses chemins. */
  systeme?: SystemePc
}
export type SystemePc = { plateforme: string; shell: string; dossier: string }

/** Morceau d'un fichier envoyé à l'ordinateur (avant base64) : le module natif garde le corps en mémoire. */
const MORCEAU = 3 * 1024 * 1024
const pause = (ms: number) => new Promise((r) => setTimeout(r, ms))

/** Contenu d'un morceau de fichier, en base64. */
const base64De = (b: Blob) =>
  new Promise<string>((resolve, reject) => {
    const l = new FileReader()
    l.onload = () => resolve(String(l.result).replace(/^data:[^,]*,/, ''))
    l.onerror = () => reject(l.error ?? new Error('Fichier illisible'))
    l.readAsDataURL(b)
  })
export type Fin = { jetons?: number; duree?: number; appels: AppelOutil[] }
export type Modele = {
  name: string
  size: number
  capabilities?: string[]
  details?: { quantization_level?: string; context_length?: number; parameter_size?: string }
}
export type Telechargement = { model: string; status: string; total?: number; completed?: number }
/** Un modèle de l'ordinateur que le moteur du téléphone peut faire tourner (à copier sur le téléphone) */
export type ModeleACopier = { id: string; nom: string; fichier: string; octets: number; architecture: string }

/** Comment le téléphone joint l'ordinateur : réseau local (Wi-Fi, nom Bonjour), réseau privé (100.64/10), Internet en
 *  direct, ou Tor (adresse .onion de l'ordinateur, par le Tor intégré à l'appli Android : sans rien ouvrir dans la box). */
export type Voie = 'wifi' | 'bonjour' | 'prive' | 'internet' | 'tor'
export const voieDe = (adresse: string): Voie => {
  if (/\.local$/i.test(adresse)) return 'bonjour'
  if (/\.onion$/i.test(adresse)) return 'tor'
  // IPv6 : locale (fe80::, fc00::/7) ou publique
  if (adresse.includes(':')) return /^(fe[89ab]|f[cd])/i.test(adresse) ? 'wifi' : 'internet'
  if (!/^\d+\.\d+\.\d+\.\d+$/.test(adresse)) return 'internet' // nom de domaine choisi par l'utilisateur
  const [a, b] = adresse.split('.').map(Number)
  if (a === 10 || a === 127 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)) return 'wifi'
  if (a === 100 && b >= 64 && b <= 127) return 'prive'
  return 'internet'
}
export const NOMS_VOIES: Record<Voie, string> = { wifi: 'le Wi-Fi', bonjour: 'le réseau local', prive: 'un réseau privé', internet: 'Internet (direct)', tor: 'Tor' }
/** Ordre de préférence quand plusieurs adresses répondent : le réseau local est plus rapide que le détour par la box, et
 *  Tor, le plus lent, ne sert que si rien d'autre ne répond. */
const RANG: Record<Voie, number> = { wifi: 0, bonjour: 1, prive: 2, internet: 3, tor: 4 }

/** Routes auxquelles l'ordinateur répond tout de suite (la discussion ouvre sa réponse avant le moteur) : sans en-têtes
 *  au bout de quelques secondes, l'adresse est morte (réseau changé : Wi-Fi de la maison quitté pour la 4G…). */
const RAPIDES = new Set(['/v1/etat', '/lumen/api/chat', '/v1/images', '/v1/prechauffer', '/lumen/api/tags', '/lumen/api/ps', '/lumen/api/reglages', '/lumen/api/telechargements', '/v1/oublier'])

/** Le téléphone n'est plus autorisé (révoqué dans Lumen) : il faut le jumeler à nouveau. */
export class ErreurRevoque extends Error {}

// ---------- jumelage

type LienJumelage = { nom: string; adresses: string[]; port: number; empreinte: string; code: string }

export function lireLien(texte: string): LienJumelage | string {
  const t = texte.trim().replace(/\s+/g, '')
  let u: URL
  try {
    u = new URL(t)
  } catch {
    return 'Ce n’est pas un lien de jumelage Lumen (il commence par « lumen://jumeler »).'
  }
  if (u.protocol !== 'lumen:' || (u.hostname !== 'jumeler' && !u.pathname.replace(/^\/+/, '').startsWith('jumeler'))) return 'Ce n’est pas un lien de jumelage Lumen (il commence par « lumen://jumeler »).'
  const p = u.searchParams
  const adresses = (p.get('a') ?? '').split(',').map((x) => x.trim()).filter((x) => /^[A-Za-z0-9.:-]{1,253}$/.test(x))
  const port = Number(p.get('p'))
  const empreinte = p.get('e') ?? ''
  const code = p.get('c') ?? ''
  if (!adresses.length || !Number.isInteger(port) || port < 1 || port > 65535 || !/^[A-Za-z0-9_-]{43}$/.test(empreinte) || !/^[A-Za-z0-9_-]{22}$/.test(code))
    return 'Lien de jumelage incomplet : affichez un nouveau QR code dans Lumen et réessayez.'
  return { nom: (p.get('n') ?? 'Ordinateur').slice(0, 60), adresses: adresses.slice(0, 8), port, empreinte, code }
}

const url = (adresse: string, port: number, chemin: string) => `https://${adresse.includes(':') ? `[${adresse}]` : adresse}:${port}${chemin}`

const erreurDe = (texte: string, statut: number) => {
  try {
    const j = JSON.parse(texte) as { error?: string }
    if (j.error) return j.error
  } catch {
    /* pas du JSON */
  }
  return `Erreur ${statut} de l’ordinateur.`
}

const MESSAGE_EMPREINTE =
  'L’appareil qui répond n’a pas le certificat de votre ordinateur : connexion refusée par sécurité. Vérifiez le réseau, ou affichez un nouveau QR code.'

/**
 * Échange le code du QR code contre un jeton propre à ce téléphone. Les adresses sont essayées une à une : une
 * erreur réseau veut dire que la requête n'est pas arrivée, le code (à usage unique) reste donc valable pour la suivante.
 */
export async function jumeler(texte: string, nomAppareil: string): Promise<Pc> {
  const l = lireLien(texte)
  if (typeof l === 'string') throw new Error(l)
  let derniere = l.adresses.some((a) => voieDe(a) === 'tor')
    ? 'Ordinateur injoignable, même par Tor : vérifiez que Lumen est ouvert sur l’ordinateur avec l’accès par Tor activé, puis réessayez (le premier contact par Tor peut prendre une minute).'
    : 'Ordinateur injoignable : le jumelage se fait sur le même Wi-Fi que l’ordinateur, avec l’accès activé dans Lumen.'
  for (const adresse of l.adresses) {
    try {
      const r = await demander({
        url: url(adresse, l.port, '/v1/jumeler'),
        methode: 'POST',
        corps: { code: l.code, nom: nomAppareil, plateforme },
        empreinte: l.empreinte,
        delai: 6,
      })
      if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
      const j = JSON.parse(r.texte) as { jeton: string; appareil: { id: string; nom: string }; pc: string }
      // Adresse qui a répondu en tête : c'est la plus probable la prochaine fois
      const pc: Pc = { nom: j.pc || l.nom, adresses: [adresse, ...l.adresses.filter((a) => a !== adresse)], port: l.port, empreinte: l.empreinte, jeton: j.jeton, appareil: j.appareil }
      await enregistrer(pc)
      return pc
    } catch (e) {
      if (!(e instanceof ErreurLien)) throw e
      if (e.code === 'empreinte') derniere = MESSAGE_EMPREINTE
    }
  }
  throw new Error(derniere)
}

export async function pcEnregistre(): Promise<Pc | null> {
  try {
    const t = await secretLire('pc')
    return t ? (JSON.parse(t) as Pc) : null
  } catch {
    return null
  }
}

const enregistrer = (pc: Pc) => secretEcrire('pc', JSON.stringify(pc))
export const oublierPc = () => secretEffacer('pc')

// ---------- connexion

export type Joint = { adresse: string; voie: Voie; etat: EtatPc }

/** Empreinte SHA-256 (hexadécimal) d'un texte : celle des photos en base64, comme l'ordinateur la calcule */
const empreinteHex = async (t: string) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(t)))].map((b) => b.toString(16).padStart(2, '0')).join('')

export class Connexion {
  pc: Pc
  adresse: string | null = null
  /** Photos que l'ordinateur a déjà reçues (empreintes) : renvoyées par leur empreinte seulement */
  private imagesConnues = new Set<string>()
  private refsImages = false
  private imagesAvance = false
  /** Photos en cours d'envoi en avance (empreinte → envoi) : le message les attend au lieu de les renvoyer */
  private envois = new Map<string, Promise<void>>()
  private gzip = false
  constructor(pc: Pc) {
    this.pc = pc
  }

  /**
   * Essaie toutes les adresses en même temps. Une adresse du réseau local qui répond l'emporte tout de suite ; une
   * adresse Internet qui répond attend 600 ms qu'une adresse locale réponde aussi (à la maison, la box renvoie souvent
   * vers l'ordinateur par les deux chemins : le local est plus rapide).
   */
  /** Recherche en cours : un message envoyé pendant ce temps l'attend au lieu d'en lancer une autre */
  private recherche: Promise<Joint> | null = null
  trouver(): Promise<Joint> {
    this.recherche ??= this.chercher().finally(() => (this.recherche = null))
    return this.recherche
  }

  /** Réseau du téléphone changé : l'adresse utilisée ne vaut peut-être plus rien, on cherchera sur toutes. */
  reseauChange() {
    this.adresse = null
  }

  private async chercher(): Promise<Joint> {
    const essais = this.pc.adresses.map((adresse) =>
      demander({ url: url(adresse, this.pc.port, '/v1/etat'), jeton: this.pc.jeton, empreinte: this.pc.empreinte, delai: 5 }).then((r) => {
        if (r.statut === 401) throw new ErreurRevoque(erreurDe(r.texte, r.statut))
        if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
        return { adresse, etat: JSON.parse(r.texte) as EtatPc }
      }),
    )
    let joint: { adresse: string; etat: EtatPc }
    try {
      joint = await new Promise((resolve, reject) => {
        const reussis: { adresse: string; etat: EtatPc }[] = []
        const erreurs: unknown[] = []
        let restants = essais.length
        let attente: ReturnType<typeof setTimeout> | null = null
        const meilleur = () => reussis.sort((x, y) => RANG[voieDe(x.adresse)] - RANG[voieDe(y.adresse)])[0]
        const fini = () => {
          if (--restants > 0) return
          if (attente) clearTimeout(attente)
          if (reussis.length) resolve(meilleur())
          else reject(new AggregateError(erreurs))
        }
        for (const p of essais) {
          p.then(
            (j) => {
              reussis.push(j)
              if (RANG[voieDe(j.adresse)] <= 1) resolve(j)
              else attente ??= setTimeout(() => resolve(meilleur()), 600)
              fini()
            },
            (e) => {
              erreurs.push(e)
              fini()
            },
          )
        }
      })
    } catch (e) {
      const erreurs = (e as AggregateError).errors ?? []
      const revoque = erreurs.find((x) => x instanceof ErreurRevoque)
      if (revoque) throw revoque
      this.adresse = null
      if (erreurs.length && erreurs.every((x) => x instanceof ErreurLien && x.code === 'empreinte')) throw new Error(MESSAGE_EMPREINTE)
      throw new Error('Ordinateur injoignable')
    }
    this.adresse = joint.adresse
    this.refsImages = joint.etat.images_ref === true
    this.imagesAvance = joint.etat.images_avance === true
    this.gzip = joint.etat.gzip === true
    await this.memoriserAdresses(joint.adresse, joint.etat)
    return { ...joint, voie: voieDe(joint.adresse) }
  }

  /** Les adresses de l'ordinateur changent (box, adresse publique) : on garde à jour celles qu'il annonce. */
  private async memoriserAdresses(active: string, e: EtatPc) {
    const annoncees = e.adresses.map((a) => a.ip)
    const nouvelles = [active, ...annoncees.filter((a) => a !== active), ...this.pc.adresses.filter((a) => a !== active && !annoncees.includes(a))].slice(0, 8)
    if (nouvelles.join() === this.pc.adresses.join() && e.pc === this.pc.nom) return
    this.pc = { ...this.pc, adresses: nouvelles, nom: e.pc || this.pc.nom }
    await enregistrer(this.pc)
  }

  private async appel(chemin: string, options: { methode?: string; corps?: unknown; delai?: number; signal?: AbortSignal; surLigne?: (l: string) => void; gzip?: boolean } = {}, reprise = false): Promise<Reponse> {
    if (!this.adresse) await this.trouver()
    try {
      // la discussion n'ouvre sa réponse tout de suite qu'avec un Lumen récent (celui qui garde les photos)
      const rapide = RAPIDES.has(chemin) && (chemin !== '/lumen/api/chat' || this.refsImages) ? { delaiEntetes: 8 } : {}
      const r = await demander({ url: url(this.adresse!, this.pc.port, chemin), jeton: this.pc.jeton, empreinte: this.pc.empreinte, gzip: this.gzip, ...rapide, ...options })
      if (r.statut === 401) throw new ErreurRevoque(erreurDe(r.texte, r.statut))
      return r
    } catch (e) {
      if (e instanceof ErreurLien && e.code !== 'annule') this.adresse = null // à rechercher au prochain appel
      // l'ordinateur n'a rien reçu (adresse morte : réseau changé) : on le cherche sur ses autres adresses et on refait
      // la demande, une fois, sans que l'utilisateur ait à réessayer
      if (!reprise && e instanceof ErreurLien && e.sansReponse && (e.code === 'reseau' || e.code === 'delai') && !options.signal?.aborted) {
        await this.trouver()
        return this.appel(chemin, options, true)
      }
      throw e
    }
  }

  private async json<T>(chemin: string, options: { methode?: string; corps?: unknown } = {}): Promise<T> {
    const r = await this.appel(chemin, options)
    if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
    return JSON.parse(r.texte) as T
  }

  async modeles(): Promise<Modele[]> {
    const { models } = await this.json<{ models: Modele[] }>('/lumen/api/tags')
    // Modèles de discussion seulement (pas ceux d'embeddings)
    return models.filter((m) => !m.capabilities?.length || m.capabilities.includes('completion'))
  }

  /** État du PC sur l'adresse qui répond déjà (sinon, recherche sur toutes les adresses). */
  async etat(): Promise<Joint> {
    if (!this.adresse) return this.trouver()
    const etat = await this.json<EtatPc>('/v1/etat')
    this.refsImages = etat.images_ref === true
    this.imagesAvance = etat.images_avance === true
    this.gzip = etat.gzip === true
    const adresse = this.adresse ?? this.pc.adresses[0]
    return { adresse, voie: voieDe(adresse), etat }
  }

  changerMemoire = (memoire: ModeMemoire) =>
    this.json<{ memoire: string; redemarrage?: boolean; applique?: boolean; note?: string; error?: string }>('/lumen/api/reglages', { methode: 'POST', corps: { memoire } })
  telechargements = () => this.json<{ telechargements: Telechargement[] }>('/lumen/api/telechargements').then((x) => x.telechargements)
  oublier = () => this.json<object>('/v1/oublier', { methode: 'POST', corps: {} })

  /** Demande à l'ordinateur de charger ce modèle maintenant (en arrière-plan) : le premier message n'attendra pas le
   *  chargement, long pour un gros modèle. Sans effet sur une ancienne version de Lumen. */
  /** Le modèle se charge et lit les consignes et les outils (prefixe : messages system, tools, think) avant le premier
   *  message : la vraie requête reprend là. */
  async prechauffer(modele: string, prefixe: object = {}): Promise<void> {
    const r = await this.appel('/v1/prechauffer', { methode: 'POST', corps: { ...prefixe, model: modele }, delai: 10 })
    if (r.statut !== 202 && r.statut !== 404) throw new Error(erreurDe(r.texte, r.statut))
  }

  /** Modèles de l'ordinateur que le téléphone peut faire tourner lui-même (vide : ancienne version de Lumen). */
  async modelesACopier(): Promise<ModeleACopier[]> {
    const r = await this.appel('/v1/telephone/modeles')
    if (r.statut === 404) return []
    if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
    return (JSON.parse(r.texte) as { modeles: ModeleACopier[] }).modeles
  }

  /** Ce qu'il faut au téléphone pour copier ce modèle lui-même (téléchargement natif, certificat épinglé). */
  async lienCopie(id: string): Promise<{ url: string; jeton: string; empreinte: string }> {
    if (!this.adresse) await this.trouver()
    return { url: url(this.adresse!, this.pc.port, `/v1/telephone/modele?id=${encodeURIComponent(id)}`), jeton: this.pc.jeton, empreinte: this.pc.empreinte }
  }

  /** Recherche sur Internet faite par l'ordinateur (agent/web.ts) ; `meteo` : prévisions d'Open-Meteo seulement. */
  async rechercheWeb(q: { question: string; ville?: string; meteo?: boolean; max?: number }, signal?: AbortSignal) {
    const r = await this.appel('/v1/web/recherche', { methode: 'POST', corps: q, delai: 30, signal })
    if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
    return JSON.parse(r.texte) as { ok: boolean; output: string; resultats: Source[] }
  }

  /** Un outil de l'agent exécuté SUR L'ORDINATEUR (agent/distant-pc.ts) : commande, fichier, dossier, VPN. Seulement
   *  avec la permission « pc » (sinon 403, avec l'explication). `dossier` : dossier de travail (vide = personnel). */
  async outilPc(nom: string, args: Record<string, unknown>, dossier: string, signal?: AbortSignal) {
    const r = await this.appel('/v1/pc/outil', { methode: 'POST', corps: { nom, arguments: args, dossier }, delai: 330, signal })
    if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
    return JSON.parse(r.texte) as { ok: boolean; output: string; dossier?: string }
  }

  /**
   * Envoie un fichier (photo, APK, archive… tout type) à l'ordinateur, par morceaux : il arrive dans
   * Téléchargements\Lumen (jamais ouvert ni exécuté là-bas). Après une coupure, reprend où l'ordinateur s'est arrêté.
   * Renvoie son chemin sur l'ordinateur.
   */
  async envoyerFichier(fichier: File, progression?: (envoyes: number, total: number) => void, signal?: AbortSignal): Promise<string> {
    const id = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`
    const total = fichier.size
    let debut = 0
    let echecs = 0
    for (;;) {
      if (signal?.aborted) throw new ErreurLien('annule', 'Envoi annulé')
      const fin = Math.min(total, debut + MORCEAU)
      const donnees = fin > debut ? await base64De(fichier.slice(debut, fin)) : ''
      let r: Reponse
      try {
        // base64 : la compression n'y gagnerait presque rien
        r = await this.appel('/v1/pc/fichier', { methode: 'POST', corps: { id, nom: fichier.name, total, debut, donnees }, delai: 180, signal, gzip: false })
      } catch (e) {
        if (++echecs > 5 || signal?.aborted || e instanceof ErreurRevoque) throw e
        await pause(1500 * echecs)
        continue
      }
      const v = (() => {
        try {
          return JSON.parse(r.texte || '{}') as { recu?: number; chemin?: string; occupe?: boolean }
        } catch {
          return {}
        }
      })()
      // reprise : l'ordinateur a déjà (ou pas encore) ce morceau, on repart de ce qu'il a
      if (r.statut === 409 && (typeof v.recu === 'number' || v.occupe)) {
        if (++echecs > 8) throw new Error(erreurDe(r.texte, r.statut))
        if (typeof v.recu === 'number') debut = v.recu
        else await pause(1000)
        continue
      }
      if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
      echecs = 0
      debut = typeof v.recu === 'number' ? v.recu : fin
      progression?.(debut, total)
      if (v.chemin) return v.chemin
      if (debut >= total) throw new Error("L'ordinateur n'a pas confirmé la fin de l'envoi.")
    }
  }

  /** Texte d'une page web publique, lu par l'ordinateur. */
  async pageWeb(adresse: string, signal?: AbortSignal) {
    const r = await this.appel('/v1/web/page', { methode: 'POST', corps: { url: adresse }, delai: 30, signal })
    if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
    return JSON.parse(r.texte) as { ok: boolean; url?: string; titre?: string; output: string }
  }

  private requeteDiscussion(corps: object, signal: AbortSignal, surLigne: (l: string) => void) {
    return this.appel('/lumen/api/chat', { methode: 'POST', corps, delai: 900, signal, surLigne })
  }

  /** La discussion avec les photos que l'ordinateur a déjà reçues remplacées par « ref:<empreinte> » ; nouvelles : les
   *  empreintes des photos envoyées en entier (connues de l'ordinateur une fois la réponse reçue). */
  /**
   * Photos jointes au message en préparation : envoyées tout de suite, pendant qu'on écrit la question (loin de la
   * maison, 0,5 à 2 s de montée en 4G pour une photo). Le message ne portera que leur empreinte. Sans effet si
   * l'ordinateur ne sait pas les recevoir en avance ; un échec ne gêne rien : le message les enverra en entier.
   */
  async envoyerImages(images: string[]): Promise<void> {
    if (!this.refsImages || !this.imagesAvance || !images.length) return
    const empreintes = await Promise.all(images.map(empreinteHex))
    const choix = images.map((b, i) => ({ b, h: empreintes[i] })).filter(({ h }) => !this.imagesConnues.has(h) && !this.envois.has(h))
    if (!choix.length) return
    const hs = choix.map((x) => x.h)
    const envoi = (async () => {
      try {
        const r = await this.appel('/v1/images', { methode: 'POST', corps: { images: choix.map((x) => x.b) }, delai: 120 })
        if (r.statut !== 200) return
        const refs = (JSON.parse(r.texte) as { refs?: string[] }).refs ?? []
        for (const h of refs) this.imagesConnues.add(h)
      } catch {
        /* le message enverra les photos en entier */
      } finally {
        for (const h of hs) this.envois.delete(h)
      }
    })()
    for (const h of hs) this.envois.set(h, envoi)
    await envoi
  }

  private async avecRefs(corps: object): Promise<{ corps: object; nouvelles: string[] }> {
    const c = corps as { messages?: { images?: string[] }[] }
    if (!c.messages?.some((m) => m.images?.length)) return { corps, nouvelles: [] }
    const nouvelles: string[] = []
    const messages = await Promise.all(
      c.messages.map(async (m) => {
        if (!m.images?.length) return m
        const images = await Promise.all(
          m.images.map(async (b) => {
            const h = await empreinteHex(b)
            if (this.imagesConnues.has(h)) return `ref:${h}`
            nouvelles.push(h)
            return b
          }),
        )
        return { ...m, images }
      }),
    )
    return { corps: { ...c, messages }, nouvelles }
  }

  /**
   * Discussion en flux : chaque morceau (texte, réflexion) dès qu'il arrive, et à la fin les appels d'outils que le
   * modèle demande. Le moteur peut mettre plusieurs minutes à charger un gros modèle avant le premier mot : 15 min
   * sans rien recevoir avant d'abandonner.
   */
  async discuter(corps: object, surMorceau: (m: { content?: string; thinking?: string }) => void, signal: AbortSignal, surAttente?: (a: { secondes: number; chargement: boolean }) => void): Promise<Fin> {
    let fin: Fin = { appels: [] }
    const appels: AppelOutil[] = []
    let erreur: string | null = null
    let terminee = false
    // photos déjà reçues par l'ordinateur : leur empreinte seulement (loin de la maison, chaque photo renvoyée coûte
    // 0,5 à 2 s de montée en 4G) ; s'il les a oubliées (409), elles repartent en entier, une fois
    // photos encore en route vers l'ordinateur (envoyées en avance) : on attend la fin de leur envoi plutôt que de
    // les renvoyer
    if (this.envois.size) await Promise.all([...new Set(this.envois.values())])
    let envoi = this.refsImages ? await this.avecRefs(corps) : { corps, nouvelles: [] as string[] }
    let r = await this.requeteDiscussion(envoi.corps, signal, (l) => surLigne(l))
    if (r.statut === 409) {
      let manquantes: string[] = []
      try {
        manquantes = (JSON.parse(r.texte) as { manquantes?: string[] }).manquantes ?? []
      } catch {
        /* illisible */
      }
      for (const h of manquantes) this.imagesConnues.delete(h)
      if (!manquantes.length) this.imagesConnues.clear()
      envoi = await this.avecRefs(corps)
      r = await this.requeteDiscussion(envoi.corps, signal, (l) => surLigne(l))
    }
    if (r.statut === 200) for (const h of envoi.nouvelles) this.imagesConnues.add(h)
    function surLigne(l: string) {
      let j: { message?: { content?: string; thinking?: string; tool_calls?: AppelOutil[] }; done?: boolean; error?: string; eval_count?: number; eval_duration?: number; lumen_attente?: number; chargement?: boolean }
      try {
        j = JSON.parse(l)
      } catch {
        return
      }
      // l'ordinateur attend le moteur (modèle en cours de chargement, long prompt) : signe de vie toutes les 2 s
      if (typeof j.lumen_attente === 'number') surAttente?.({ secondes: j.lumen_attente, chargement: j.chargement === true })
      if (j.error) erreur = j.error
      if (j.message && (j.message.content || j.message.thinking)) surMorceau(j.message)
      for (const a of j.message?.tool_calls ?? []) if (a?.function?.name) appels.push(a)
      if (j.done) {
        terminee = true
        fin = { jetons: j.eval_count, duree: j.eval_duration ? j.eval_duration / 1e9 : undefined, appels }
      }
    }
    if (r.statut !== 200) throw new Error(erreurDe(r.texte, r.statut))
    if (erreur) throw new Error(erreur)
    // Flux fermé sans la ligne finale : connexion coupée en route (réseau, révocation, ordinateur arrêté)
    if (!terminee) {
      this.adresse = null
      throw new ErreurLien('reseau', 'Réponse interrompue')
    }
    return fin
  }
}
