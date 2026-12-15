// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Exécution des appels d'outils d'une étape de l'agent (chat.ts, executeTools).
 *
 * Le modèle en demande souvent plusieurs d'un coup (lire trois fichiers, chercher puis ouvrir deux pages). Ceux en
 * lecture seule et sans validation partent ensemble ; les écritures, les commandes et les outils à valider restent
 * dans l'ordre, un par un, chacun avec sa validation. Barrières : un appel qui ne part pas en parallèle attend la fin
 * de tout ce qui a été lancé avant lui, et rien de ce qui le suit ne part avant sa fin (lire un fichier juste écrit lit
 * la nouvelle version ; set_working_dir change le dossier des lectures suivantes). Chaque appel est décidé quand on y
 * arrive, dans l'ordre, avec l'état du moment (dossier de travail, outils toujours permis).
 *
 * Les résultats gardent leur place : chaque appel a la sienne dans la réponse (Message.toolCalls), et ils repartent au
 * modèle dans l'ordre des appels (lib/historique.ts), quel que soit l'ordre dans lequel ils arrivent.
 *
 * Arrêt (bouton Arrêter) : les appels pas encore lancés sont marqués arrêtés, comme avant ; les lectures en cours sont
 * abandonnées tout de suite (sans effet sur l'ordinateur ; leur résultat, s'il arrive, est ignoré) ; une écriture ou une
 * commande en cours va au bout, comme avant (ce qu'elle a fait compte).
 *
 * Aucune dépendance au navigateur : testé par scripts/test-outils-paralleles.mjs.
 */

/**
 * Outils qui ne font que lire (fichiers, dossiers, pages web, recherche, météo, machine, boîte à outils) : avec ceux
 * de la boîte à outils de genre « web » (chat.ts), ils partent en parallèle s'ils n'ont pas besoin de validation.
 * web_view passe par le navigateur du pont, qui sert ses pages une à une (agent/navigateur.ts : file d'attente).
 */
export const OUTILS_LECTURE = new Set([
  'read_file', 'list_dir', 'lab_read_file', 'web_search', 'web_fetch', 'web_view', 'weather', 'system_info', 'list_tools',
  'inspect_file', 'grep', 'glob',
])

const LECTURES_WEB = new Set(['web_search', 'web_fetch', 'web_view'])
/** Nombre de recherches et de pages lues dans ces appels. */
export const lecturesWeb = (appels: { name: string }[]) => appels.filter((a) => LECTURES_WEB.has(a.name)).length

/** Tous les combien de lectures web, dans une même demande, le modèle est invité à conclure. */
export const RAPPEL_LECTURES = 12
/**
 * Rappel ajouté au résultat qui franchit 12, 24, 36… lectures web pour une même demande, '' sinon. Un rappel, pas un
 * arrêt : chaque page en propose d'autres (liens, « Suite »), et Flash-Next lisait tout sans jamais écrire sa réponse.
 */
export function rappelLectures(avant: number, apres: number): string {
  if (Math.floor(apres / RAPPEL_LECTURES) <= Math.floor(avant / RAPPEL_LECTURES)) return ''
  return (
    `\n\n(Note de Lumen : ${apres} lectures web déjà faites pour cette demande. Si elles suffisent pour répondre, écris maintenant ta réponse finale. ` +
    "Sinon, une lecture seulement pour chaque point précis qui manque encore, sans relire une page déjà lue ; ce qui reste inconnu, dis-le dans la réponse.)"
  )
}

/**
 * Ce qu'on fait d'un appel, décidé quand on y arrive : null s'il est déjà réglé (outil inconnu, mode coupé…), sinon
 * `parallele` (lecture sans validation) et `lancer`, qui l'exécute et enregistre son résultat. `vivant()` devient faux
 * quand une lecture parallèle est abandonnée (arrêt) : son résultat tardif ne doit plus être enregistré.
 */
export type Prepare = { parallele: boolean; lancer: (vivant: () => boolean) => Promise<void> } | null

export async function executerAppels<C>(
  appels: C[],
  o: {
    preparer: (c: C) => Promise<Prepare>
    /** Appel pas lancé (arrêt avant lui) ou lecture abandonnée en cours (arrêt pendant) : à marquer arrêté. */
    arreter: (c: C) => void
    signal: AbortSignal
  },
): Promise<void> {
  const enCours = new Map<C, Promise<void>>()
  const abandonnes = new Set<C>()
  const arret = new Promise<void>((r) => (o.signal.aborted ? r() : o.signal.addEventListener('abort', () => r(), { once: true })))
  /** Attend les lectures lancées ; à l'arrêt, abandonne celles qui ne sont pas finies. */
  const attendre = async () => {
    if (!enCours.size) return
    await Promise.race([Promise.all(enCours.values()), arret])
    if (o.signal.aborted)
      for (const c of enCours.keys()) {
        abandonnes.add(c)
        o.arreter(c)
      }
    enCours.clear()
  }
  for (const c of appels) {
    if (o.signal.aborted) {
      o.arreter(c)
      continue
    }
    const p = await o.preparer(c)
    if (!p) continue
    if (o.signal.aborted) {
      o.arreter(c)
      continue
    }
    if (p.parallele) {
      const fin = p.lancer(() => !abandonnes.has(c)).catch(() => {})
      // Finie : elle sort de la liste (un abandon ne la marque plus arrêtée)
      enCours.set(c, fin.then(() => void enCours.delete(c)))
      continue
    }
    await attendre()
    if (o.signal.aborted) {
      o.arreter(c)
      continue
    }
    await p.lancer(() => true)
  }
  await attendre()
}
