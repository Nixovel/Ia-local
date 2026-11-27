// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import type { CapacitorConfig } from '@capacitor/cli'

/**
 * Lumen mobile : l'interface (React) est embarquée dans l'appli ; elle ne parle qu'au module natif « Lien »
 * (src/lien.ts), qui joint l'ordinateur en HTTPS avec certificat épinglé.
 */
const config: CapacitorConfig = {
  appId: 'fr.nixovel.lumen',
  appName: 'Lumen',
  webDir: 'dist',
  backgroundColor: '#09090b',
  ios: { contentInset: 'never', backgroundColor: '#09090b', scrollEnabled: false },
  android: { backgroundColor: '#09090b' },
  // Barres du système en clair sur le fond sombre de Lumen ; marges des encoches en variables CSS (--safe-area-inset-*)
  plugins: { SystemBars: { style: 'DARK', insetsHandling: 'css', initialViewportFitValueHint: 'cover' } },
}

export default config
