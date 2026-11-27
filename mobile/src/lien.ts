// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Lien avec l'ordinateur. Dans l'appli, tout passe par le module natif « Lien » (écrit pour Lumen : Swift dans
 * ios/App/App/LienPlugin.swift, Java dans android/…/LienPlugin.java) :
 *  - requêtes HTTPS dont le certificat doit avoir EXACTEMENT l'empreinte SHA-256 lue dans le QR code (sinon refus) ;
 *    réponse transmise au fil de l'eau, ligne par ligne (discussion en direct) ;
 *  - secret (jeton de l'appareil) gardé dans le trousseau de l'iPhone ou le Keystore d'Android ;
 *  - lien « lumen://jumeler?… » qui a ouvert l'appli (QR code scanné avec l'appareil photo).
 * Dans un navigateur (npm run dev, pour travailler l'interface), on passe par le relais /pc de vite.config.ts.
 */
import { Capacitor, registerPlugin, type PluginListenerHandle } from '@capacitor/core'

type EvenementLien =
  | { id: string; type: 'entetes'; statut: number }
  | { id: string; type: 'donnees'; texte: string }
  | { id: string; type: 'fin' }
  | { id: string; type: 'erreur'; code: 'empreinte' | 'reseau' | 'delai' | 'annule'; message: string }

interface LienNatif {
  demander(o: { id: string; url: string; methode: string; entetes: Record<string, string>; corps?: string; empreinte: string; delai: number }): Promise<void>
  annuler(o: { id: string }): Promise<void>
  secretLire(o: { cle: string }): Promise<{ valeur: string | null }>
  secretEcrire(o: { cle: string; valeur: string }): Promise<void>
  secretEffacer(o: { cle: string }): Promise<void>
  lienDeDemarrage(): Promise<{ url: string | null }>
  parler(o: { texte: string; langue: string }): Promise<void>
  taire(): Promise<void>
  vibrer(o: { force: Vibration }): Promise<void>
  partager(o: { texte: string }): Promise<void>
  addListener(evenement: 'lien', f: (e: EvenementLien) => void): Promise<PluginListenerHandle>
  addListener(evenement: 'lienRecu', f: (e: { url: string }) => void): Promise<PluginListenerHandle>
  addListener(evenement: 'parole', f: (e: { etat: 'fin' }) => void): Promise<PluginListenerHandle>
}

export type Vibration = 'leger' | 'succes'

export const natif = Capacitor.isNativePlatform()
export const plateforme = Capacitor.getPlatform() as 'ios' | 'android' | 'web'
const Lien = registerPlugin<LienNatif>('Lien')

export class ErreurLien extends Error {
  code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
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
    const arreter = () => void Lien.annuler({ id })
    const finir = () => {
      suivis.delete(id)
      d.signal?.removeEventListener('abort', arreter)
    }
    suivis.set(id, {
      surEntetes: (s) => (statut = s),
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
        reject(e)
      },
    })
    if (d.signal?.aborted) {
      finir()
      return reject(new ErreurLien('annule', 'Annulé'))
    }
    d.signal?.addEventListener('abort', arreter)
    Lien.demander({ id, url: d.url, methode: d.methode ?? 'GET', entetes, corps, empreinte: d.empreinte, delai: d.delai ?? 20 }).catch((e: Error) => {
      finir()
      reject(new ErreurLien('reseau', e.message))
    })
  })
}

/** Navigateur de développement : relais /pc (vite.config.ts), sans épinglage (le relais est local). */
async function demanderWeb(d: Demande, entetes: Record<string, string>, corps?: string): Promise<Reponse> {
  const u = new URL(d.url)
  const ctl = new AbortController()
  const minuterie = setTimeout(() => ctl.abort(), (d.delai ?? 20) * 1000)
  d.signal?.addEventListener('abort', () => ctl.abort())
  const lignes = decoupeur(d.surLigne)
  try {
    const r = await fetch(`/pc${u.pathname}`, { method: d.methode ?? 'GET', headers: entetes, body: corps, signal: ctl.signal })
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
    throw new ErreurLien(d.signal?.aborted ? 'annule' : ctl.signal.aborted ? 'delai' : 'reseau', (e as Error).message)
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
