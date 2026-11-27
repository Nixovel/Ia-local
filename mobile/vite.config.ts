// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const BANNER = '/*! Lumen mobile — © 2026 Nixovel — https://github.com/Nixovel/Ia-local — Tous droits réservés (voir LICENSE). */'

// En développement dans un navigateur (npm run dev), /pc relaie vers l'accès distant de Lumen sur cet ordinateur
// (certificat auto-signé accepté ici seulement) ; dans l'appli, c'est le module natif qui épingle le certificat.
export default defineConfig({
  plugins: [react()],
  base: './',
  server: {
    port: 5190,
    host: '127.0.0.1',
    proxy: { '/pc': { target: 'https://127.0.0.1:5180', secure: false, changeOrigin: true, rewrite: (p) => p.replace(/^\/pc/, '') } },
  },
  build: { target: 'es2022', assetsInlineLimit: 0, rolldownOptions: { output: { postBanner: BANNER } } },
})
