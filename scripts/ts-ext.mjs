// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Chargeur pour les scripts d'essai en TypeScript : les imports sans extension (« ./distant-certificat ») trouvent leur
// fichier .ts. Node lit le TypeScript lui-même (types retirés). Usage : node --import ./scripts/ts-ext.mjs script.ts
import { registerHooks } from 'node:module'

registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context)
    } catch (e) {
      if (!/^\.{1,2}\/|^\//.test(specifier)) throw e
      for (const ext of ['.ts', '.tsx', '/index.ts']) {
        try {
          return nextResolve(specifier + ext, context)
        } catch {
          /* suivant */
        }
      }
      throw e
    }
  },
})
