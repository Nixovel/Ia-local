// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outils de fichiers de l'agent sur l'ordinateur (appelés par agent/bridge.ts) : read_file par plage de lignes,
 * edit_file (remplacer un passage), list_dir plafonné, et l'enregistrement des sorties de commandes raccourcies.
 * Tout ce qui raccourcit le texte est dans agent/edition.ts et agent/sortie.ts ; ici, seulement le disque.
 * Testé par scripts/test-outils.mjs (dossier temporaire).
 */
import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { editerOctets, LECTURE_MAX, lectureFichier } from './edition'

export type ResultatFichier = { ok: boolean; output: string; complet?: string; contenu?: string }

// ---------- read_file ----------
export async function lireFichier(p: string, a: Record<string, unknown>): Promise<ResultatFichier> {
  const st = await fs.stat(p)
  if (st.isDirectory()) return { ok: false, output: `${p} est un dossier : utilisez list_dir.` }
  const fh = await fs.open(p, 'r')
  let buf: Buffer
  try {
    const n = Math.min(st.size, LECTURE_MAX)
    buf = Buffer.alloc(n)
    let lus = 0
    while (lus < n) {
      const { bytesRead } = await fh.read(buf, lus, n - lus, lus)
      if (!bytesRead) break
      lus += bytesRead
    }
    buf = buf.subarray(0, lus)
  } finally {
    await fh.close()
  }
  return lectureFichier(buf, a, p, {
    taille: st.size,
    decoder: (b) => (b.includes(0) ? null : b.toString('utf8')),
    binaire: `${p} est un fichier binaire (${st.size} octets).`,
  })
}

// ---------- edit_file ----------
export async function editerFichier(p: string, a: Record<string, unknown>): Promise<ResultatFichier> {
  const st = await fs.stat(p).catch(() => null)
  if (!st) return { ok: false, output: `Fichier introuvable : ${p}. Pour créer un fichier, utilise write_file.` }
  if (st.isDirectory()) return { ok: false, output: `${p} est un dossier : edit_file modifie un fichier.` }
  const r = editerOctets(await fs.readFile(p), a, p)
  if (!r.ok) return r
  await fs.writeFile(p, r.octets) // fichier existant : ses droits sont gardés
  return { ok: true, output: r.output, contenu: r.contenu }
}

// ---------- list_dir ----------
/** Dossiers d'outils ou de dépendances : comptés, pas listés (le modèle n'a presque jamais besoin de leur contenu). */
export const DOSSIERS_LOURDS = new Set([
  'node_modules', '.git', '__pycache__', '.venv', 'venv', '.tox', '.mypy_cache', '.pytest_cache', '.ruff_cache', '.next', '.nuxt',
  '.svelte-kit', '.turbo', '.parcel-cache', '.gradle', 'Pods', 'DerivedData', 'bower_components', '.cache', '.terraform',
])
/** Entrées montrées au modèle au plus (l'interface en montre 300, comme avant). */
export const ENTREES_MAX = 100
const ENTREES_AFFICHEES = 300

const tailleLisible = (size: number) =>
  size < 1024 ? `${size} o` : size < 1048576 ? `${(size / 1024).toFixed(1)} Ko` : `${(size / 1048576).toFixed(1)} Mo`

export async function listerDossier(p: string, a: Record<string, unknown>): Promise<ResultatFichier> {
  const entries = await fs.readdir(p, { withFileTypes: true })
  const hidden = a.show_hidden === true
  const tries = entries
    .filter((e) => hidden || !e.name.startsWith('.'))
    .sort((x, y) => Number(y.isDirectory()) - Number(x.isDirectory()) || x.name.localeCompare(y.name))
  const ligne = async (e: (typeof entries)[number], compter: boolean) => {
    if (e.isDirectory()) {
      if (!compter || !DOSSIERS_LOURDS.has(e.name)) return `${e.name}/`
      const n = await fs.readdir(path.join(p, e.name)).then((l) => l.length, () => null)
      return n === null ? `${e.name}/` : `${e.name}/  (${n} élément${n > 1 ? 's' : ''}, non listés)`
    }
    const size = await fs.stat(path.join(p, e.name)).then((s) => s.size, () => 0)
    return `${e.name}  (${tailleLisible(size)})`
  }
  // Comme avant, pour l'interface : 300 entrées au plus
  const avant = await Promise.all(tries.slice(0, ENTREES_AFFICHEES).map((e) => ligne(e, false)))
  const plusAvant = entries.length > ENTREES_AFFICHEES ? `\n… et ${entries.length - ENTREES_AFFICHEES} autres éléments` : ''
  const ancien = `${p}\n${avant.join('\n') || '(dossier vide)'}${plusAvant}`
  // Pour le modèle : dossiers lourds comptés, ENTREES_MAX entrées au plus, le reste résumé
  const montrees = await Promise.all(tries.slice(0, ENTREES_MAX).map((e) => ligne(e, true)))
  let resume = ''
  const reste = tries.slice(ENTREES_MAX)
  if (reste.length) {
    const dossiers = reste.filter((e) => e.isDirectory()).length
    const ext = new Map<string, number>()
    for (const e of reste) if (!e.isDirectory()) ext.set(path.extname(e.name) || '(sans extension)', (ext.get(path.extname(e.name) || '(sans extension)') ?? 0) + 1)
    const types = [...ext].sort((x, y) => y[1] - x[1]).slice(0, 6).map(([k, n]) => `${k} ×${n}`).join(', ')
    resume =
      `\n[… et ${reste.length} autres éléments non listés : ${dossiers} dossier${dossiers > 1 ? 's' : ''}, ${reste.length - dossiers} fichier${reste.length - dossiers > 1 ? 's' : ''}${types ? ` (${types})` : ''}. ` +
      'Liste un sous-dossier précis, ou filtre avec une commande (« ls | grep motif »).]'
  }
  const caches = entries.length - tries.length
  const noteCaches = caches && !hidden && reste.length ? ` [${caches} élément${caches > 1 ? 's' : ''} caché${caches > 1 ? 's' : ''} : show_hidden=true]` : ''
  const output = `${p}\n${montrees.join('\n') || '(dossier vide)'}${resume}${noteCaches}`
  return output === ancien ? { ok: true, output } : { ok: true, output, complet: ancien }
}

// ---------- Sorties de commandes complètes ----------
/** Dossier des sorties complètes (une par commande raccourcie), propre à l'utilisateur, vidé au bout d'un jour. */
export const DOSSIER_SORTIES = (() => {
  let nom = 'lumen-sorties'
  try {
    nom += `-${os.userInfo().username.replace(/[^\w.-]/g, '')}`
  } catch {
    /* pas d'utilisateur nommé : le nom simple suffit */
  }
  return path.join(os.tmpdir(), nom)
})()

/** Enregistre la sortie complète d'une commande raccourcie ; renvoie son chemin, ou null si c'est impossible. */
export async function enregistrerSortie(texte: string, dossier = DOSSIER_SORTIES): Promise<string | null> {
  try {
    await fs.mkdir(dossier, { recursive: true, mode: 0o700 })
    const fichier = path.join(dossier, `sortie-${new Date().toISOString().replace(/[:.]/g, '-')}-${randomBytes(3).toString('hex')}.txt`)
    await fs.writeFile(fichier, texte, { encoding: 'utf8', mode: 0o600 })
    // Ménage : les sorties de plus d'un jour
    const limite = Date.now() - 24 * 3600_000
    for (const f of await fs.readdir(dossier).catch(() => [])) {
      const q = path.join(dossier, f)
      const s = await fs.stat(q).catch(() => null)
      if (s && s.mtimeMs < limite) await fs.rm(q, { force: true }).catch(() => {})
    }
    return fichier
  } catch {
    return null
  }
}
