// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
// Direction « Aurore » : Inter (texte), Sora (titres), JetBrains Mono (code et chiffres)
import '@fontsource-variable/inter'
import '@fontsource-variable/sora'
import '@fontsource-variable/jetbrains-mono'
import './styles.css'
import App from './App'
import { signature } from './lib/authorship'

signature()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
