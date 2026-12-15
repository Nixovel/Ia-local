// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import soraLatin from '@fontsource-variable/sora/files/sora-latin-wght-normal.woff2?url'
import soraLatinExt from '@fontsource-variable/sora/files/sora-latin-ext-wght-normal.woff2?url'
import interLatin from '@fontsource-variable/inter/files/inter-latin-wght-normal.woff2?url'
import interLatinExt from '@fontsource-variable/inter/files/inter-latin-ext-wght-normal.woff2?url'
import monoLatin from '@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2?url'
import monoLatinExt from '@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-ext-wght-normal.woff2?url'
import { App } from './App'
import './styles.css'

// Polices de la direction « Aurore », embarquées dans l'appli (latin et latin étendu seulement) :
// Sora pour les titres, Inter pour le texte, JetBrains Mono pour le code et les chiffres.
const LATIN = 'U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD'
const LATIN_ETENDU =
  'U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF'
for (const [famille, url, plage, graisses] of [
  ['Sora Variable', soraLatin, LATIN, '100 800'],
  ['Sora Variable', soraLatinExt, LATIN_ETENDU, '100 800'],
  ['Inter Variable', interLatin, LATIN, '100 900'],
  ['Inter Variable', interLatinExt, LATIN_ETENDU, '100 900'],
  ['JetBrains Mono Variable', monoLatin, LATIN, '100 800'],
  ['JetBrains Mono Variable', monoLatinExt, LATIN_ETENDU, '100 800'],
]) {
  const f = new FontFace(famille, `url(${url}) format('woff2')`, { weight: graisses, style: 'normal', display: 'swap', unicodeRange: plage })
  document.fonts.add(f)
  void f.load().catch(() => undefined)
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {/* Nappes d'aurore du fond (décor, derrière toute l'appli) */}
    <div className="aurore" aria-hidden="true">
      <i />
      <i />
      <i />
    </div>
    <App />
  </StrictMode>,
)
