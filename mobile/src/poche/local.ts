// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * L'IA dans le téléphone : comme Strata devant le moteur du Mac, cette couche parle au moteur de poche (moteur.ts) et
 * rend exactement ce que rend l'ordinateur (pc.ts, Connexion.discuter) : morceaux de texte et de réflexion au fil de
 * l'eau, puis {jetons, duree, appels}. La boucle d'outils de l'appli (App.tsx) marche donc à l'identique.
 * Les modèles du téléphone s'appellent « poche/<fichier> » ; un seul est chargé à la fois.
 * Familles : Qwen3.5 (gabarit à appels XML, découpage « qwen35 »), Qwen3, dense ou à experts (gabarit à appels JSON,
 * découpage « qwen2 ») et Gemma 4 (tours <|turn>, appels call:nom{…}, BPE à métaespace), d'après l'architecture et le
 * tokenizer.ggml.pre que le moteur lit dans le fichier.
 * Modèle à experts plus gros que la mémoire qu'on peut lui donner : ses experts restent sur la flash et le moteur en
 * garde les plus servis dans un cache de cette taille (budgetExperts), comme le moteur du Mac.
 */
import { ErreurLien } from '../lien'
import type { AppelOutil } from '../outils'
import type { Fin, Modele, ModeleACopier } from '../pc'
import { disponible, Moteur, peutCopier, type InfosModele, type Memoire, type StatsProduction } from './moteur'
import { aIsoler, preparerDemande, type CorpsDemande, type Evenement } from './texte'
import { urlDe, type ModeleCatalogue } from './catalogue'

export const PREFIXE = 'poche/'
export const estLocal = (nom: string) => nom.startsWith(PREFIXE)
export { disponible, peutCopier }

type Charge = { nom: string; econome: boolean; experts: number; infos: InfosModele; isoles: [string, number][] }
let charge: Charge | null = null
let chargement: Promise<Charge> | null = null
let chemins: Record<string, string> = {}
let tailles: Record<string, number> = {}
let memoireTel: Memoire = { occupee: 0, disponible: 0, totale: 0 }
let reglageExperts = 0 // Go ; 0 : automatique

const GO = 2 ** 30

/** Mémoire des experts choisie dans les réglages (Go ; 0 : automatique). Prise en compte au prochain chargement. */
export function reglerExperts(go: number) {
  reglageExperts = go > 0 ? go : 0
}

/** Mémoire donnée aux experts d'un modèle à experts de `taille` octets : le réglage, sinon rien si le modèle tient
 *  (tout projeté : le système garde en mémoire ce qu'il peut), sinon 40 % de la mémoire du téléphone (au plus ce qui
 *  reste libre moins 1,5 Go), au moins 1 Go. Sans effet sur un modèle dense. */
export function budgetExperts(taille: number, m: Memoire): number {
  if (reglageExperts > 0) return reglageExperts * GO
  if (!m.totale || taille <= m.totale * 0.45) return 0
  let b = m.totale * 0.4
  if (m.disponible > 0) b = Math.min(b, m.disponible - 1.5 * GO)
  return Math.max(Math.floor(b), GO)
}

/** Les modèles posés dans le téléphone (Documents/modeles, ou l'app Fichiers), et sa mémoire. */
export async function modelesLocaux(): Promise<{ modeles: (Modele & { local: true })[]; memoire: Memoire; dossier: string }> {
  if (!disponible) return { modeles: [], memoire: { occupee: 0, disponible: 0, totale: 0 }, dossier: '' }
  const r = await Moteur.modeles()
  chemins = Object.fromEntries(r.modeles.map((m) => [PREFIXE + m.nom, m.chemin]))
  tailles = Object.fromEntries(r.modeles.map((m) => [PREFIXE + m.nom, m.octets]))
  memoireTel = { occupee: r.occupee, disponible: r.disponible, totale: r.totale }
  return {
    modeles: r.modeles.map((m) => ({
      name: PREFIXE + m.nom,
      size: m.octets,
      capabilities: ['completion', 'tools', 'thinking'],
      local: true as const,
    })),
    memoire: { occupee: r.occupee, disponible: r.disponible, totale: r.totale },
    dossier: r.dossier,
  }
}

// ---------- mettre un modèle dans le téléphone (Android)

export type Copie = { nom: string; octets: number; total: number }

/** Choisir un fichier GGUF dans le téléphone : copié dans le dossier des modèles. null : rien choisi. */
export async function importer(surProgres: (c: Copie) => void): Promise<string | null> {
  const ecoute = await Moteur.addListener('copie', surProgres)
  try {
    const r = await Moteur.importer()
    return r.annule || !r.nom ? null : PREFIXE + r.nom
  } finally {
    await ecoute.remove()
  }
}

/** Copier un modèle de l'ordinateur jumelé (lien : Connexion.lienCopie). Reprend une copie coupée. */
export async function copierDepuisPc(lien: { url: string; jeton: string; empreinte: string }, m: ModeleACopier, surProgres: (c: Copie) => void): Promise<string> {
  const ecoute = await Moteur.addListener('copie', surProgres)
  try {
    const r = await Moteur.recevoir({ ...lien, nom: m.fichier, octets: m.octets })
    return PREFIXE + r.nom
  } finally {
    await ecoute.remove()
  }
}

/** Télécharger un modèle du catalogue (Hugging Face, révision figée, SHA-256 vérifié). Reprend une copie coupée. */
export async function telechargerCatalogue(m: ModeleCatalogue, surProgres: (c: Copie) => void): Promise<string> {
  const ecoute = await Moteur.addListener('copie', surProgres)
  try {
    const r = await Moteur.recevoir({ url: urlDe(m), nom: m.fichier, octets: m.octets, sha256: m.sha256 })
    return PREFIXE + r.nom
  } finally {
    await ecoute.remove()
  }
}

/** Met en pause la copie en cours (elle reprendra où elle s'est arrêtée). */
export const pauseCopie = () => Moteur.annulerCopie()

/** Nom qu'aura dans le téléphone un modèle copié depuis l'ordinateur */
export const nomCopie = (m: ModeleACopier) => PREFIXE + m.fichier.replace(/\.gguf$/i, '')

/** Retire un modèle du téléphone (pas celui qui est chargé). */
export async function retirer(nom: string): Promise<void> {
  if (charge?.nom === nom) await decharger()
  await Moteur.supprimer({ chemin: chemins[nom] ?? '' })
}

/** Charge le modèle s'il ne l'est pas déjà (ou dans l'autre mode mémoire, ou avec une autre mémoire d'experts). */
export async function charger(nom: string, econome: boolean): Promise<Charge> {
  const pret = () => charge && charge.nom === nom && charge.econome === econome && charge.experts === budgetExperts(tailles[nom] ?? 0, memoireTel)
  if (pret()) return charge!
  if (chargement) await chargement.catch(() => undefined)
  if (pret()) return charge!
  if (!chemins[nom] || !memoireTel.totale) await modelesLocaux()
  const chemin = chemins[nom]
  if (!chemin) throw new Error(`Modèle « ${nom.slice(PREFIXE.length)} » introuvable sur ce téléphone`)
  const experts = budgetExperts(tailles[nom] ?? 0, memoireTel)
  // 4 096 positions dans les deux modes : les consignes et les 12 outils en prennent déjà ≈ 2 000 ; Économe compresse
  // le cache (q8_0) et ne garde qu'un instantané
  chargement = Moteur.charger({ chemin, contexte: 4096, econome, experts }).then((infos) => {
    charge = { nom, econome, experts, infos, isoles: aIsoler(infos.speciaux) }
    return charge
  })
  try {
    return await chargement
  } finally {
    chargement = null
  }
}

export async function decharger() {
  charge = null
  if (disponible) await Moteur.decharger()
}

export const infosChargees = () => charge?.infos ?? null

type Corps = CorpsDemande & { messages: (CorpsDemande['messages'][number] & { tool_calls?: AppelOutil[] })[] }

export type FinLocale = Fin & { stats: StatsProduction }

/** Discussion avec le modèle du téléphone, même contrat que Connexion.discuter (pc.ts). */
export async function discuter(
  corps: Corps,
  surMorceau: (m: { content?: string; thinking?: string }) => void,
  signal: AbortSignal,
  options: { econome?: boolean; max?: number; graine?: number } = {},
): Promise<FinLocale> {
  const c = await charger(corps.model, !!options.econome)
  if (signal.aborted) throw new ErreurLien('annule', 'Arrêté')
  const d = preparerDemande(c.infos, c.isoles, corps)
  const a = await Moteur.encoder({ morceaux: d.stable })
  const b = await Moteur.encoder({ morceaux: d.reste })
  const appels: AppelOutil[] = []
  const recevoir = (evs: Evenement[]) => {
    for (const ev of evs) {
      if (ev[0] === 'outil') appels.push({ function: { name: ev[1].name, arguments: ev[1].arguments } })
      else if (ev[0] === 'reflexion') surMorceau({ thinking: ev[1] })
      else surMorceau({ content: ev[1] })
    }
  }
  const ecoute = await Moteur.addListener('jeton', ({ id, texte }) => recevoir(d.analyseur.ajouter(id, texte)))
  const arreter = () => void Moteur.arreter()
  signal.addEventListener('abort', arreter)
  try {
    const stats = await Moteur.generer({
      ids: [...a.ids, ...b.ids],
      stable: a.ids.length,
      arrets: d.arrets,
      temperature: d.temperature,
      top_p: d.top_p,
      top_k: d.top_k,
      max: options.max ?? 2048,
      ...(options.graine ? { graine: options.graine } : {}),
    })
    recevoir(d.analyseur.finir())
    if (signal.aborted) throw new ErreurLien('annule', 'Arrêté')
    return { jetons: stats.produits, duree: stats.s_production, appels, stats }
  } finally {
    signal.removeEventListener('abort', arreter)
    void ecoute.remove()
  }
}
