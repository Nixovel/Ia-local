// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Lumen à jour après un simple « git pull » (détails : scripts/reconstruction.mjs).
 *
 * - `vite preview` (Lumen installé : lumen.ps1, Lumen.exe, Lumen.app, ~/.lumen/bin/lumen, y compris les lanceurs
 *   installés AVANT ce plugin, qui appellent vite preview directement) : avant de servir dist/, vérifie que dist/
 *   correspond aux sources, node_modules à package-lock.json et les paquets du moteur à ses exigences ; refait ce qui
 *   manque (page « Lumen se met à jour » sur le port pendant ce temps). Si node_modules a été remplacé, ce processus
 *   relance vite preview (le nouveau Vite) et le suit. En cas d'échec, l'ancien dist/ est servi, avec un avertissement.
 * - `vite build` (npm run build, install.ps1, install.sh, la reconstruction elle-même) : marque le dossier construit
 *   (dist/.lumen-build.json : empreinte des sources et des dépendances, commit).
 * - `vite` (développement) : rien.
 */
import path from 'node:path'
import type { Plugin } from 'vite'
import { empreinteConstruction, marquerConstruction, preparer, relancerServeur } from '../scripts/reconstruction.mjs'

export function reconstruction(): Plugin {
  let apercu = false
  let construction = false
  let racine = process.cwd()
  let sortie = path.join(racine, 'dist')
  let empreinte: string | null = null
  return {
    name: 'lumen-reconstruction',
    config(_config, env) {
      apercu = env.command === 'serve' && env.isPreview === true
      construction = env.command === 'build'
    },
    async configResolved(config) {
      racine = config.root
      sortie = path.resolve(config.root, config.build.outDir)
      if (!apercu) return
      const hote = typeof config.preview.host === 'string' ? config.preview.host : undefined
      const r = await preparer({ racine, port: config.preview.port, hote, dansVite: true })
      if (r.annule) process.exit(130) // Ctrl-C ou arrêt pendant la mise à jour : rien n'est servi
      if (r.relancer) await relancerServeur()
    },
    buildStart() {
      if (construction) empreinte = empreinteConstruction(racine)
    },
    writeBundle() {
      if (empreinte) marquerConstruction(racine, sortie, empreinte)
    },
  }
}
