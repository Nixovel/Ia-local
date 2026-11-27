// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * L'ordinateur jumelé : lien de jumelage (QR code), adresses à essayer (réseau local d'abord, puis l'adresse publique
 * de la box, en direct), état, modèles, mode mémoire, discussion en flux. Aucun service tiers. Routes :
 * agent/distant.ts (côté ordinateur).
 */
import { demander, ErreurLien, plateforme, secretEcrire, secretEffacer, secretLire } from './lien'

export type Pc = {
  nom: string
  adresses: string[]
  port: number
  empreinte: string
  jeton: string
  appareil: { id: string; nom: string }
}

export type Charge = { name: string; size: number; size_vram?: number; expires_at?: string; context_length?: number; attente?: number }
export type EtatPc = {
  pc: string
  appareil: { id: string; nom: string }
  adresses: { ip: string; type: 'reseau' | 'prive' | 'nom' | 'internet' }[]
  port: number
  memoire: 'rapide' | 'econome' | null
  charges: Charge[]
}
export type Modele = {
  name: string
  size: number
  capabilities?: string[]
  details?: { quantization_level?: string; context_length?: number; parameter_size?: string }
}
export type Telechargement = { model: string; status: string; total?: number; completed?: number }

/** Comment le téléphone joint l'ordinateur : réseau local (Wi-Fi, nom Bonjour), réseau privé (100.64/10), Internet en direct. */
export type Voie = 'wifi' | 'bonjour' | 'prive' | 'internet'
export const voieDe = (adresse: string): Voie => {
  if (/\.local$/i.test(adresse)) return 'bonjour'
  // IPv6 : locale (fe80::, fc00::/7) ou publique
  if (adresse.includes(':')) return /^(fe[89ab]|f[cd])/i.test(adresse) ? 'wifi' : 'internet'
  if (!/^\d+\.\d+\.\d+\.\d+$/.test(adresse)) return 'internet' // nom de domaine choisi par l'utilisateur
  const [a, b] = adresse.split('.').map(Number)
  if (a === 10 || a === 127 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)) return 'wifi'
  if (a === 100 && b >= 64 && b <= 127) return 'prive'
  return 'internet'
}
export const NOMS_VOIES: Record<Voie, string> = { wifi: 'le Wi-Fi', bonjour: 'le réseau local', prive: 'un réseau privé', internet: 'Internet (direct)' }
/** Ordre de préférence quand plusieurs adresses répondent : le réseau local est plus rapide que le détour par la box. */
const RANG: Record<Voie, number> = { wifi: 0, bonjour: 1, prive: 2, internet: 3 }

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
  let derniere = 'Ordinateur injoignable : le jumelage se fait sur le même Wi-Fi que l’ordinateur, avec l’accès activé dans Lumen.'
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

export class Connexion {
  pc: Pc
  adresse: string | null = null
  constructor(pc: Pc) {
    this.pc = pc
  }

  /**
   * Essaie toutes les adresses en même temps. Une adresse du réseau local qui répond l'emporte tout de suite ; une
   * adresse Internet qui répond attend 600 ms qu'une adresse locale réponde aussi (à la maison, la box renvoie souvent
   * vers l'ordinateur par les deux chemins : le local est plus rapide).
   */
  async trouver(): Promise<Joint> {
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

  private async appel(chemin: string, options: { methode?: string; corps?: unknown; delai?: number; signal?: AbortSignal; surLigne?: (l: string) => void } = {}) {
    if (!this.adresse) await this.trouver()
    try {
      const r = await demander({ url: url(this.adresse!, this.pc.port, chemin), jeton: this.pc.jeton, empreinte: this.pc.empreinte, ...options })
      if (r.statut === 401) throw new ErreurRevoque(erreurDe(r.texte, r.statut))
      return r
    } catch (e) {
      if (e instanceof ErreurLien && e.code !== 'annule') this.adresse = null // à rechercher au prochain appel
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
    const adresse = this.adresse ?? this.pc.adresses[0]
    return { adresse, voie: voieDe(adresse), etat }
  }

  changerMemoire = (memoire: 'rapide' | 'econome') =>
    this.json<{ memoire: string; redemarrage?: boolean; applique?: boolean; note?: string; error?: string }>('/lumen/api/reglages', { methode: 'POST', corps: { memoire } })
  telechargements = () => this.json<{ telechargements: Telechargement[] }>('/lumen/api/telechargements').then((x) => x.telechargements)
  oublier = () => this.json<object>('/v1/oublier', { methode: 'POST', corps: {} })

  /**
   * Discussion en flux : chaque morceau (texte, réflexion) dès qu'il arrive. Le moteur peut mettre plusieurs minutes
   * à charger un gros modèle avant le premier mot : 15 min sans rien recevoir avant d'abandonner.
   */
  async discuter(corps: object, surMorceau: (m: { content?: string; thinking?: string }) => void, signal: AbortSignal): Promise<{ jetons?: number; duree?: number }> {
    let fin: { jetons?: number; duree?: number } = {}
    let erreur: string | null = null
    let terminee = false
    const r = await this.appel('/lumen/api/chat', {
      methode: 'POST',
      corps,
      delai: 900,
      signal,
      surLigne: (l) => {
        let j: { message?: { content?: string; thinking?: string }; done?: boolean; error?: string; eval_count?: number; eval_duration?: number }
        try {
          j = JSON.parse(l)
        } catch {
          return
        }
        if (j.error) erreur = j.error
        if (j.message && (j.message.content || j.message.thinking)) surMorceau(j.message)
        if (j.done) {
          terminee = true
          fin = { jetons: j.eval_count, duree: j.eval_duration ? j.eval_duration / 1e9 : undefined }
        }
      },
    })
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
