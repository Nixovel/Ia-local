// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Types de scripts/reconstruction.mjs (importé par agent/reconstruction.ts, donc par vite.config.ts).

export const MARQUE: string

export interface EtatDependances {
  aJour: boolean
  /** SHA-256 de package-lock.json */
  attendue: string | null
  /** SHA-256 du package-lock.json avec lequel node_modules a été installé, s'il est connu */
  installee: string | null
  raison: string | null
}

export interface Diagnostic {
  racine: string
  dependances: EtatDependances
  interface: { aConstruire: boolean; empreinte: string; raison: string | null; marque: Record<string, unknown> | null }
  moteur: { installe: boolean; aVerifier: boolean; empreinte: string | null }
  ggml: { problemes: { dossier: string; fichiers: string[] }[] }
  travail: boolean
}

export interface OptionsPreparer {
  racine?: string
  /** Port de Lumen : une page « Lumen se met à jour » y répond pendant le travail */
  port?: number
  hote?: string
  journal?: string
  /** Appelé par `vite preview` lui-même (bibliothèques natives chargées, relance après un nouveau node_modules) */
  dansVite?: boolean
  /** false : la corbeille n'est pas vidée (la ligne de commande, qui s'arrête juste après) */
  nettoyer?: boolean
  env?: NodeJS.ProcessEnv
  log?: (message: string) => void
  avertir?: (message: string) => void
  pauseEchecMs?: number
  /** Essais : bibliothèques « chargées » à déplacer avant l'échange de node_modules */
  bibliotheques?: string[]
}

export interface ResultatPreparer {
  fait: string[]
  echecs: string[]
  avertissements: string[]
  /** node_modules a été remplacé sous `vite preview` : relancerServeur() */
  relancer: boolean
  annule: boolean
  journal: string | null
  nettoyage: Promise<unknown>
}

export function empreinteSources(racine: string): string
export function verrouCacheConcorde(racine: string): boolean
export function etatDependances(racine: string, options?: { ecrire?: boolean }): EtatDependances
export function empreinteConstruction(racine: string, dependances?: EtatDependances): string
export function marquerConstruction(racine: string, sortie: string, empreinte: string, par?: string): boolean
export function etatMoteur(racine: string): Diagnostic['moteur']
export function etatGgml(racine: string, options?: { ecrire?: boolean }): Diagnostic['ggml']
export function diagnostiquer(racine: string, options?: { ecrire?: boolean }): Diagnostic
export function bibliothequesChargees(dossier: string): string[]
export function deplacerBibliotheques(racine: string, fichiers: string[]): { de: string; vers: string }[] | null
export function remettreBibliotheques(deplaces: { de: string; vers: string }[]): void
export function reparerLiens(nodeModules: string, avant: string, apres: string): string[]
export function dossierLumen(racine: string, env?: NodeJS.ProcessEnv): string | null
export function preparer(options?: OptionsPreparer): Promise<ResultatPreparer>
export function relancerServeur(env?: NodeJS.ProcessEnv): Promise<never>
