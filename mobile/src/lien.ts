// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Lien avec l'ordinateur. Dans l'appli, tout passe par le module natif « Lien » (écrit pour Lumen : Swift dans
 * ios/App/App/LienPlugin.swift, Java dans android/…/LienPlugin.java) :
 *  - requêtes HTTPS dont le certificat doit avoir EXACTEMENT l'empreinte SHA-256 lue dans le QR code (sinon refus) ;
 *    réponse transmise au fil de l'eau, ligne par ligne (discussion en direct) ;
 *  - secret (jeton de l'appareil) gardé dans le trousseau de l'iPhone ou le Keystore d'Android ;
 *  - lien « lumen://jumeler?… » qui a ouvert l'appli (QR code scanné avec l'appareil photo) ;
 *  - outils de l'assistant : ouvrir un lien ou une appli, rappels (notifications locales), évènement d'agenda,
 *    fichier fait par l'appli (PDF…) à ouvrir ou partager.
 * Dans un navigateur (npm run dev, pour travailler l'interface), on passe par le relais /pc de vite.config.ts.
 */
import { Capacitor, registerPlugin, type PluginListenerHandle } from '@capacitor/core'

type EvenementLien =
  | { id: string; type: 'entetes'; statut: number }
  | { id: string; type: 'donnees'; texte: string }
  | { id: string; type: 'fin' }
  | { id: string; type: 'erreur'; code: 'empreinte' | 'reseau' | 'delai' | 'annule'; message: string }

interface LienNatif {
  demander(o: { id: string; url: string; methode: string; entetes: Record<string, string>; corps?: string; corps64?: string; empreinte: string; delai: number }): Promise<void>
  annuler(o: { id: string }): Promise<void>
  secretLire(o: { cle: string }): Promise<{ valeur: string | null }>
  secretEcrire(o: { cle: string; valeur: string }): Promise<void>
  secretEffacer(o: { cle: string }): Promise<void>
  lienDeDemarrage(): Promise<{ url: string | null }>
  parler(o: { texte: string; langue: string }): Promise<void>
  taire(): Promise<void>
  vibrer(o: { force: Vibration }): Promise<void>
  partager(o: { texte: string }): Promise<void>
  ouvrir(o: { url: string }): Promise<{ ok: boolean }>
  peutOuvrir(o: { url: string }): Promise<{ ok: boolean }>
  chercherAppli(o: { nom: string; paquet?: string }): Promise<{ nom?: string; paquet?: string }>
  lancerAppli(o: { cible: string }): Promise<{ ok: boolean }>
  programmerRappel(o: { id: string; titre: string; texte: string; quand: number }): Promise<{ ok: boolean; message?: string }>
  annulerRappel(o: { id: string }): Promise<void>
  agenda(o: { titre: string; debut: number; fin: number; lieu?: string }): Promise<{ ok: boolean; message?: string }>
  partagerFichier(o: { nom: string; base64: string; type: string }): Promise<{ ok: boolean; message?: string }>
  lireTexteImage(o: { base64: string }): Promise<{ lignes: { texte: string; x: number; y: number; w: number; h: number }[] }>
  addListener(evenement: 'lien', f: (e: EvenementLien) => void): Promise<PluginListenerHandle>
  addListener(evenement: 'lienRecu', f: (e: { url: string }) => void): Promise<PluginListenerHandle>
  addListener(evenement: 'parole', f: (e: { etat: 'fin' }) => void): Promise<PluginListenerHandle>
  addListener(evenement: 'reseau', f: () => void): Promise<PluginListenerHandle>
}

export type Vibration = 'leger' | 'succes'

export const natif = Capacitor.isNativePlatform()
export const plateforme = Capacitor.getPlatform() as 'ios' | 'android' | 'web'
const Lien = registerPlugin<LienNatif>('Lien')

export class ErreurLien extends Error {
  code: string
  /** L'ordinateur n'a pas répondu du tout (aucun en-tête reçu) : la demande peut être refaite ailleurs sans risque */
  sansReponse: boolean
  constructor(code: string, message: string, sansReponse = false) {
    super(message)
    this.code = code
    this.sansReponse = sansReponse
  }
}

type Suivi = { surEntetes: (s: number) => void; surDonnees: (t: string) => void; surFin: () => void; surErreur: (e: ErreurLien) => void }
const suivis = new Map<string, Suivi>()
let ecoute: Promise<PluginListenerHandle> | null = null

function ecouter() {
  ecoute ??= Lien.addListener('lien', (e) => {
    const s = suivis.get(e.id)
    if (!s) return
    if (e.type === 'entetes') s.surEntetes(e.statut)
    else if (e.type === 'donnees') s.surDonnees(e.texte)
    else if (e.type === 'fin') s.surFin()
    else s.surErreur(new ErreurLien(e.code, e.message))
  })
  return ecoute
}

let compteur = 0

export type Demande = {
  /** https://<adresse>:<port><chemin> */
  url: string
  methode?: string
  jeton?: string
  corps?: unknown
  empreinte: string
  /** Secondes sans rien recevoir avant d'abandonner. */
  delai?: number
  signal?: AbortSignal
  /** Chaque ligne complète, dès qu'elle arrive (NDJSON en flux). */
  surLigne?: (ligne: string) => void
  /** l'ordinateur accepte les corps compressés (gzip) : les gros corps partent compressés */
  gzip?: boolean
  /** Secondes pour joindre l'ordinateur et lui remettre la demande, jusqu'aux en-têtes de sa réponse (plus le temps
   *  d'envoi du corps) : au-delà, l'adresse est morte (réseau changé). Pour les routes auxquelles il répond tout de suite. */
  delaiEntetes?: number
}

export type Reponse = { statut: number; texte: string }

/** Découpe un flux en lignes complètes ; la dernière, inachevée, attend la suite. */
function decoupeur(surLigne?: (l: string) => void) {
  let reste = ''
  return {
    ajouter(t: string) {
      if (!surLigne) return
      reste += t
      const lignes = reste.split('\n')
      reste = lignes.pop() ?? ''
      for (const l of lignes) if (l.trim()) surLigne(l)
    },
    finir() {
      if (surLigne && reste.trim()) surLigne(reste)
      reste = ''
    },
  }
}

/** Une requête vers l'ordinateur. Rejette avec ErreurLien (empreinte, reseau, delai, annule). */
export async function demander(d: Demande): Promise<Reponse> {
  // Adresse .onion : la requête passe par le Tor intégré (Android), qui démarre à la première (20 à 40 s) et met 10 à
  // 15 s à joindre le service la première fois ; ensuite, une à deux secondes par aller-retour
  if (/^https:\/\/[^/]+\.onion(:\d+)?\//i.test(d.url)) d = { ...d, delai: Math.max(d.delai ?? 20, 90), ...(d.delaiEntetes ? { delaiEntetes: Math.max(d.delaiEntetes, 75) } : {}) }
  const entetes: Record<string, string> = { Accept: 'application/json' }
  if (d.jeton) entetes.Authorization = `Bearer ${d.jeton}`
  const corps = d.corps === undefined ? undefined : JSON.stringify(d.corps)
  if (corps) entetes['Content-Type'] = 'application/json'
  if (!natif) return demanderWeb(d, entetes, corps)

  await ecouter()
  const id = `r${Date.now().toString(36)}${(compteur++).toString(36)}`
  const lignes = decoupeur(d.surLigne)
  return new Promise<Reponse>((resolve, reject) => {
    let statut = 0
    let texte = ''
    let entetesRecus = false
    let veille: ReturnType<typeof setTimeout> | null = null
    const arreter = () => void Lien.annuler({ id })
    const finir = () => {
      suivis.delete(id)
      d.signal?.removeEventListener('abort', arreter)
      if (veille) clearTimeout(veille)
    }
    suivis.set(id, {
      surEntetes: (s) => {
        statut = s
        entetesRecus = true
        if (veille) clearTimeout(veille)
      },
      surDonnees: (t) => {
        texte += t
        lignes.ajouter(t)
      },
      surFin: () => {
        lignes.finir()
        finir()
        resolve({ statut, texte })
      },
      surErreur: (e) => {
        finir()
        e.sansReponse = !entetesRecus
        reject(e)
      },
    })
    if (d.signal?.aborted) {
      finir()
      return reject(new ErreurLien('annule', 'Annulé'))
    }
    d.signal?.addEventListener('abort', arreter)
    // gros corps (photos, long historique) compressé : loin de la maison, la montée en 4G est lente
    const envoi = corps && d.gzip && corps.length >= 4096 ? compresser(corps) : Promise.resolve(null)
    void envoi
      .then((corps64) => {
        if (corps64) entetes['Content-Encoding'] = 'gzip'
        // garde-temps jusqu'aux en-têtes : sur iPhone, le délai de la requête (15 min pour une discussion) vaut aussi
        // pour la connexion ; une adresse morte (Wi-Fi de la maison quitté) ferait attendre d'autant. Temps d'envoi du
        // corps compté à 25 Ko/s (4G très faible)
        if (d.delaiEntetes) {
          const octets = corps64 ? (corps64.length * 3) / 4 : (corps?.length ?? 0)
          veille = setTimeout(
            () => {
              if (entetesRecus || !suivis.has(id)) return
              finir()
              void Lien.annuler({ id })
              reject(new ErreurLien('delai', 'Ordinateur injoignable à cette adresse', true))
            },
            (d.delaiEntetes + octets / 25_000) * 1000,
          )
        }
        return Lien.demander({ id, url: d.url, methode: d.methode ?? 'GET', entetes, ...(corps64 ? { corps64 } : { corps }), empreinte: d.empreinte, delai: d.delai ?? 20 })
      })
      .catch((e: Error) => {
        finir()
        reject(new ErreurLien('reseau', e.message, !entetesRecus))
      })
  })
}

/** Texte compressé en gzip, en base64 (pour le module natif) ; null si le navigateur ne sait pas compresser. */
async function compresser(texte: string): Promise<string | null> {
  if (typeof CompressionStream === 'undefined') return null
  try {
    const flux = new Blob([texte]).stream().pipeThrough(new CompressionStream('gzip'))
    const octets = new Uint8Array(await new Response(flux).arrayBuffer())
    let s = ''
    for (let i = 0; i < octets.length; i += 8192) s += String.fromCharCode(...octets.subarray(i, i + 8192))
    return btoa(s)
  } catch {
    return null
  }
}

/** Navigateur de développement : relais /pc (vite.config.ts), sans épinglage (le relais est local). */
async function demanderWeb(d: Demande, entetes: Record<string, string>, corps?: string): Promise<Reponse> {
  const u = new URL(d.url)
  const ctl = new AbortController()
  const minuterie = setTimeout(() => ctl.abort(), (d.delai ?? 20) * 1000)
  d.signal?.addEventListener('abort', () => ctl.abort())
  const lignes = decoupeur(d.surLigne)
  let recu = false
  try {
    const r = await fetch(`/pc${u.pathname}`, { method: d.methode ?? 'GET', headers: entetes, body: corps, signal: ctl.signal })
    recu = true
    clearTimeout(minuterie)
    let texte = ''
    const lecteur = r.body?.getReader()
    const decodeur = new TextDecoder()
    for (;;) {
      const lu = await lecteur?.read()
      if (!lu || lu.done) break
      const t = decodeur.decode(lu.value, { stream: true })
      texte += t
      lignes.ajouter(t)
    }
    lignes.finir()
    return { statut: r.status, texte }
  } catch (e) {
    clearTimeout(minuterie)
    throw new ErreurLien(d.signal?.aborted ? 'annule' : ctl.signal.aborted ? 'delai' : 'reseau', (e as Error).message, !recu)
  }
}

// ---------- secrets (jeton de l'appareil et adresses de l'ordinateur)

export async function secretLire(cle: string): Promise<string | null> {
  if (!natif) {
    try {
      return localStorage.getItem(`lumen.${cle}`)
    } catch {
      return null
    }
  }
  return (await Lien.secretLire({ cle })).valeur
}

export async function secretEcrire(cle: string, valeur: string) {
  if (!natif) {
    try {
      localStorage.setItem(`lumen.${cle}`, valeur)
    } catch {
      /* navigateur privé */
    }
    return
  }
  await Lien.secretEcrire({ cle, valeur })
}

export async function secretEffacer(cle: string) {
  if (!natif) {
    try {
      localStorage.removeItem(`lumen.${cle}`)
    } catch {
      /* navigateur privé */
    }
    return
  }
  await Lien.secretEffacer({ cle })
}

// ---------- lien de jumelage qui a ouvert l'appli

export async function lienDeDemarrage(): Promise<string | null> {
  if (!natif) return null
  return (await Lien.lienDeDemarrage()).url
}

export function surLienRecu(f: (url: string) => void): () => void {
  if (!natif) return () => undefined
  const h = Lien.addListener('lienRecu', (e) => f(e.url))
  return () => void h.then((x) => x.remove())
}

/** Le réseau du téléphone a changé (Wi-Fi ↔ 4G : Android ; ailleurs, retour du réseau seulement). */
export function surChangementReseau(f: () => void): () => void {
  window.addEventListener('online', f)
  const h = natif && plateforme === 'android' ? Lien.addListener('reseau', f) : null
  return () => {
    window.removeEventListener('online', f)
    void h?.then((x) => x.remove())
  }
}

// ---------- voix, vibrations, partage (natifs : synthèse vocale du système, hors ligne)

/** Lit un texte à voix haute en français ; `fin` est appelé quand la lecture s'arrête (finie ou interrompue). */
export async function parler(texte: string, fin: () => void): Promise<void> {
  if (!natif) {
    const u = new SpeechSynthesisUtterance(texte)
    u.lang = 'fr-FR'
    u.onend = fin
    u.onerror = fin
    speechSynthesis.cancel()
    speechSynthesis.speak(u)
    return
  }
  const h = await Lien.addListener('parole', () => {
    void h.remove()
    fin()
  })
  await Lien.parler({ texte, langue: 'fr-FR' }).catch((e) => {
    void h.remove()
    fin()
    throw e
  })
}

export const taire = () => (natif ? Lien.taire() : Promise.resolve(speechSynthesis.cancel()))

export const vibrer = (force: Vibration = 'leger') => (natif ? Lien.vibrer({ force }).catch(() => undefined) : Promise.resolve())

export async function partager(texte: string): Promise<void> {
  if (natif) return Lien.partager({ texte })
  if (navigator.share) return navigator.share({ text: texte })
  await navigator.clipboard?.writeText(texte)
}

// ---------- outils de l'assistant (outils.ts)

/** Ouvre un lien : page web, itinéraire (maps://), appel (tel:), SMS, e-mail. Faux si rien ne sait l'ouvrir. */
export async function ouvrir(url: string): Promise<boolean> {
  if (!natif) return !!window.open(url, '_blank', 'noopener')
  return (await Lien.ouvrir({ url })).ok
}

/** iPhone : une appli sait-elle ouvrir ce schéma (« spotify: ») ? Le schéma doit être déclaré dans Info.plist. */
export async function peutOuvrir(url: string): Promise<boolean> {
  if (!natif) return false
  return (await Lien.peutOuvrir({ url }).catch(() => ({ ok: false }))).ok
}

/** Android : l'appli installée dont le nom ressemble le plus à `nom` (ou dont le paquet est `paquet`). */
export async function chercherAppli(nom: string, paquet?: string): Promise<{ nom: string; paquet: string } | null> {
  if (plateforme !== 'android') return null
  const r = await Lien.chercherAppli({ nom, ...(paquet ? { paquet } : {}) })
  return r.nom && r.paquet ? { nom: r.nom, paquet: r.paquet } : null
}

/** Lance une appli : schéma d'URL (iPhone) ou nom de paquet (Android). */
export async function lancerAppli(cible: string): Promise<boolean> {
  if (!natif) return false
  return (await Lien.lancerAppli({ cible })).ok
}

/** Notification locale à l'heure dite (rappel, minuteur) ; demande la permission la première fois. */
export async function programmerRappel(o: { id: string; titre: string; texte: string; quand: number }): Promise<{ ok: boolean; message?: string }> {
  if (!natif) return { ok: false, message: 'Les rappels marchent dans l’appli du téléphone seulement.' }
  return Lien.programmerRappel(o)
}

export const annulerRappel = (id: string) => (natif ? Lien.annulerRappel({ id }) : Promise.resolve())

/** Ouvre l'éditeur d'évènement du téléphone, prérempli : l'utilisateur vérifie et enregistre. */
export async function agenda(o: { titre: string; debut: number; fin: number; lieu?: string }): Promise<{ ok: boolean; message?: string }> {
  if (!natif) return { ok: false, message: 'L’agenda s’ouvre dans l’appli du téléphone seulement.' }
  return Lien.agenda(o)
}

/** Un fichier fait par l'appli (PDF, texte) : feuille du système pour l'ouvrir, l'enregistrer ou le partager.
 *  Dans un navigateur : téléchargé. */
export async function partagerFichier(nom: string, base64: string, type: string): Promise<{ ok: boolean; message?: string }> {
  if (natif) return Lien.partagerFichier({ nom, base64, type })
  const octets = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0))
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([octets], { type }))
  a.download = nom
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
  return { ok: true }
}

/** Texte écrit sur une image, lu par le système (Vision, sur l'iPhone) ; null : pas de lecture sur cette plateforme. */
export async function lireTexteImage(base64: string): Promise<{ texte: string; x: number; y: number; w: number; h: number }[] | null> {
  if (plateforme !== 'ios') return null
  return (await Lien.lireTexteImage({ base64 })).lignes
}
