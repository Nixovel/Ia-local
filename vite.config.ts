// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import { agentBridge } from './agent/bridge'
import { voiceAssets } from './agent/voice-assets'
import { localEngines } from './agent/strata'
import { accesDistant } from './agent/distant'
import { pcDistant } from './agent/pc-distant'
import { apiEnLigne } from './agent/api-en-ligne'
import { synchro } from './agent/synchro'
import { reconstruction } from './agent/reconstruction'

const BANNER = '/*! Lumen — © 2026 Nixovel — https://github.com/Nixovel/Ia-local — Tous droits réservés (voir LICENSE). */'

/**
 * onnxruntime-web désigne ses fichiers WebAssembly par « new URL('ort-wasm-…wasm', import.meta.url) » : Vite en copiait
 * donc une seconde fois dans dist/assets (43 Mo) alors que la voix les prend toujours sous /vendor/ort/ (wasmPaths de
 * src/voice/worker.ts et src/voice/mic.ts ; servis et copiés par voiceAssets). Ces adresses par défaut pointent
 * désormais là aussi : mêmes fichiers, une seule copie.
 */
function ortSansDoublon(): Plugin {
  const ADRESSE = /new URL\((["'`])(ort-wasm-simd-threaded(?:\.[a-z]+)?\.(?:wasm|mjs))\1,\s*import\.meta\.url\)/g
  return {
    name: 'lumen-ort-sans-doublon',
    enforce: 'pre',
    transform(code, id) {
      if (!/[\\/]onnxruntime-web[\\/]dist[\\/]/.test(id) || !code.includes('ort-wasm-simd-threaded')) return null
      const out = code.replace(ADRESSE, (_m, _q, nom) => `new URL("/vendor/ort/${nom}", self.location.href)`)
      return out === code ? null : { code: out, map: null }
    },
  }
}

/**
 * Paquets : la page ne charge au démarrage que la discussion (index) ; les vues rares, les réglages, le robot 3D
 * (three.js), la coloration du code (highlight.js), les formules (lib/latex.ts) et la voix (onnxruntime-web,
 * transformers.js, dans leur worker) sont des imports dynamiques, chargés à la demande. React a son propre paquet : il
 * ne change pas d'une version de Lumen à l'autre (cache du navigateur).
 */
const PAQUETS = { groups: [{ name: 'react', test: /[\\/]node_modules[\\/](react|react-dom|scheduler)[\\/]/, priority: 10 }] }

// Isolation cross-origin : autorise le calcul multi-cœur (SharedArrayBuffer) de la voix et de la reconnaissance vocale.
// « credentialless » laisse charger les ressources d'autres sites (CDN des aperçus, Hugging Face) sans cookies.
const headers = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' }

export default defineConfig({
  // reconstruction : Lumen à jour après un simple « git pull ». Au démarrage de `vite preview` (Lumen installé, même
  // avec un ancien lanceur), refait avant de servir ce qui ne correspond plus : node_modules (npm ci), dist/ (vite
  // build), paquets du moteur ; l'ancien dist/ reste servi si ça échoue. Chaque `vite build` marque dist/ (empreinte).
  // Rien en développement (`vite`). Détails : scripts/reconstruction.mjs.
  // agentBridge : exécute les outils de l'agent (commandes, fichiers, apps) pour l'interface, en local uniquement.
  // voiceAssets : fichiers des moteurs vocaux (onnxruntime, détection de parole, phonémiseur) servis en local.
  // localEngines : tous les modèles passent par le moteur de Lumen, sous /lumen (et Strata, s'il est installé, sous
  // /strata) ; Lumen démarre et arrête leurs processus tout seul (agent/strata.ts et agent/moteurs.ts). Aucun proxy vers
  // un autre serveur de modèles.
  // accesDistant : accès depuis l'appli du téléphone (mobile/), ARRÊTÉ par défaut ; serveur HTTPS à part, activé dans
  // Réglages → « Accès depuis le téléphone » (agent/distant.ts).
  // pcDistant : l'inverse, se servir d'un PC distant comme serveur (son Lumen, par son accès distant) : ses modèles
  // « pc/lumen/… » sous /pc, jumelage dans Réglages → « PC distant » (agent/pc-distant.ts). Rien sans jumelage.
  // apiEnLigne : modèles en ligne (Claude, GPT, Gemini…) avec la clé de l'utilisateur, « api/<fournisseur>/… » sous
  // /api-en-ligne (agent/api-en-ligne.ts). Rien sans clé ; les messages partent alors chez le fournisseur choisi.
  // synchro : conversations, projets et fichiers joints synchronisés avec le PC jumelé, dans les deux sens, si
  // l'utilisateur l'active (Réglages → PC distant) et que le PC le permet (agent/synchro.ts). Coupée par défaut.
  plugins: [reconstruction(), ortSansDoublon(), react(), agentBridge(), voiceAssets(), localEngines(), accesDistant(), pcDistant(), apiEnLigne(), synchro()],
  // Seule la page de Lumen : l'appli du téléphone (mobile/index.html) a ses propres dépendances, hors de l'optimiseur
  optimizeDeps: { entries: ['index.html'] },
  // Cache des dépendances : node_modules/.vite, sauf pour les serveurs de scripts/test-moteurs.mjs (LUMEN_VITE_CACHE),
  // qui ne doivent pas réoptimiser celui du Lumen qui tourne à côté
  cacheDir: process.env.LUMEN_VITE_CACHE || undefined,
  server: { port: 5173, host: '127.0.0.1', headers },
  preview: { port: 4173, host: '127.0.0.1', headers },
  worker: { format: 'es', plugins: () => [ortSansDoublon()], rolldownOptions: { output: { postBanner: BANNER } } },
  // Mention d'auteur conservée dans le JavaScript compilé (commentaire légal /*! … */)
  build: { rolldownOptions: { output: { postBanner: BANNER, codeSplitting: PAQUETS } } },
})
