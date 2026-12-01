// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Pont vers le module natif « Moteur » (iPhone : mobile/poche/ios/MoteurPlugin.swift ; Android :
 * android/…/MoteurPlugin.java) : le moteur de poche, l'IA qui tourne dans le téléphone. Hors de l'appli (navigateur de
 * développement), il n'existe pas : disponible = false. Android sait aussi importer un fichier GGUF du téléphone et
 * recevoir un modèle de l'ordinateur jumelé (peutCopier).
 */
import { Capacitor, registerPlugin, type PluginListenerHandle } from '@capacitor/core'

export type Memoire = { occupee: number; disponible: number; totale: number }
export type FichierModele = { nom: string; chemin: string; octets: number }
export type InfosModele = {
  architecture: string
  nom: string
  pre: string
  contexte: number
  contexte_max: number
  vocabulaire: number
  couches: number
  fin_de_texte: number
  octets_poids: number
  octets_etat: number
  octets_kv: number
  cache_kv: string
  /** modèle à experts : « projetes » (tout en mmap) ou « flash » (lus sur la flash dans un cache en mémoire) */
  experts?: { nombre: number; actifs: number; mode: 'projetes' | 'flash'; octets: number; places: number; places_zone: number; zones: number; octets_cache: number }
  speciaux: Record<string, number>
  chargement_s: number
  memoire: Memoire
}
export type StatsProduction = {
  produits: number
  jetons_prompt: number
  jetons_repris: number
  s_prompt: number
  s_production: number
  /** experts sur la flash : lus pendant la demande, déjà dans le cache, octets et secondes de lecture */
  experts_lus: number
  experts_trouves: number
  octets_lus: number
  s_lecture: number
  memoire: Memoire
}
export type Reglages = { temperature?: number; top_p?: number; top_k?: number; min_p?: number; graine?: number; max?: number }

interface MoteurNatif {
  modeles(): Promise<Memoire & { modeles: FichierModele[]; dossier: string; charge: string | null; libre?: number }>
  /** experts : mémoire donnée aux experts d'un modèle à experts (octets ; 0 ou absent : tout projeté) */
  charger(o: { chemin: string; contexte?: number; econome?: boolean; fils?: number; experts?: number }): Promise<InfosModele>
  decharger(): Promise<void>
  encoder(o: { morceaux: (string | number)[] }): Promise<{ ids: number[] }>
  generer(o: { ids: number[]; stable: number; arrets: number[] } & Reglages): Promise<StatsProduction>
  arreter(): Promise<void>
  memoire(): Promise<Memoire>
  /** Android : choisir un fichier GGUF du téléphone, copié dans le dossier des modèles */
  importer(): Promise<{ nom?: string; chemin?: string; octets?: number; annule?: boolean }>
  /** Android : télécharger un modèle de l'ordinateur jumelé (certificat épinglé, reprise, SHA-256 vérifié) */
  recevoir(o: { url: string; empreinte?: string; jeton?: string; nom: string; octets: number; sha256?: string }): Promise<{ nom: string; chemin: string; octets: number }>
  annulerCopie(): Promise<void>
  supprimer(o: { chemin: string }): Promise<void>
  addListener(evenement: 'jeton', f: (e: { id: number; texte: string }) => void): Promise<PluginListenerHandle>
  addListener(evenement: 'copie', f: (e: { nom: string; octets: number; total: number }) => void): Promise<PluginListenerHandle>
}

export const Moteur = registerPlugin<MoteurNatif>('Moteur')
export const disponible = Capacitor.isNativePlatform() && ['ios', 'android'].includes(Capacitor.getPlatform())
export const peutCopier = Capacitor.isNativePlatform() && Capacitor.getPlatform() === 'android'
