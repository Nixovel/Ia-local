// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Recherche de code pour l'agent (outils grep et glob, appelés par agent/bridge.ts) : explorer un projet sans passer
 * par le shell. En pur Node (ni « rg », ni « find », ni « grep » système requis), comme le reste de Lumen : marche aussi
 * sous Windows, et donne une sortie identique partout.
 *
 *  - glob  : liste les fichiers dont le chemin correspond à un motif (« **\/*.ts », « src/**\/test-*.mjs »), triés du plus
 *            récemment modifié au plus ancien (ce que le modèle cherche d'abord est souvent ce qu'il vient de toucher).
 *  - grep  : lignes qui correspondent à une expression régulière, avec fichier et numéro de ligne (comme ripgrep).
 *
 * Les deux ignorent les dossiers lourds (node_modules, .git… : DOSSIERS_LOURDS), ne suivent pas les liens symboliques de
 * dossier (pas de boucle), sautent les fichiers binaires et très gros, et plafonnent leur sortie (le reste est résumé,
 * avec un conseil pour affiner). Lecture seule : dans le dossier de travail, sans validation (comme read_file/list_dir).
 * Testé par scripts/test-recherche.mjs (dossier temporaire).
 */
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { DOSSIERS_LOURDS } from './fichiers'

export type ResultatRecherche = { ok: boolean; output: string; complet?: string }

// Plafonds : assez pour se repérer, sans noyer le modèle ni le disque.
const FICHIERS_PARCOURUS_MAX = 20_000 // fichiers visités au plus (projet immense : on s'arrête et on le dit)
const OCTETS_FICHIER_MAX = 2 * 1024 * 1024 // au-delà : fichier ignoré (données, minifié, médias)
const GLOB_RESULTATS_MAX = 200 // chemins rendus au plus
const GREP_LIGNES_MAX = 150 // lignes correspondantes rendues au plus
const GREP_FICHIERS_MAX = 60 // fichiers avec correspondance rendus au plus
const LIGNE_MAX = 240 // une ligne trop longue est coupée

// ---------- Motifs glob ----------
const echapper = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * Transforme un motif glob en expression régulière. « * » ne traverse pas « / », « ** » le traverse, « ? » = un
 * caractère (hors « / »), « {a,b} » = a ou b, le reste est littéral. Appliqué au chemin relatif (séparateurs « / »).
 */
function globEnRegExp(glob: string): RegExp {
  let re = ''
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i]
    if (c === '*') {
      if (glob[i + 1] === '*') {
        // « ** » : n'importe quoi, « / » compris ; « **/ » absorbe aussi zéro dossier (« **/x » trouve « x »)
        i++
        if (glob[i + 1] === '/') {
          i++
          re += '(?:.*/)?'
        } else re += '.*'
      } else re += '[^/]*'
    } else if (c === '?') re += '[^/]'
    else if (c === '{') {
      const fin = glob.indexOf('}', i)
      if (fin === -1) re += '\\{'
      else {
        re += '(?:' + glob.slice(i + 1, fin).split(',').map(echapper).join('|') + ')'
        i = fin
      }
    } else re += echapper(c)
  }
  return new RegExp('^' + re + '$')
}

/** Motif de nom de fichier (grep, paramètre « glob » : « *.ts », « *.{js,ts} ») appliqué au seul nom, pas au chemin. */
function filtreNom(motif: string | undefined): ((nom: string) => boolean) | null {
  if (!motif || !motif.trim()) return null
  const re = globEnRegExp(motif.trim())
  return (nom) => re.test(nom)
}

// ---------- Parcours ----------
/** Visite récursivement les fichiers sous `base` (dossiers lourds et liens de dossier ignorés). */
async function parcourir(
  base: string,
  onFichier: (abs: string, rel: string, mtime: number, taille: number) => void | Promise<void>,
): Promise<{ complet: boolean }> {
  let parcourus = 0
  const pile: string[] = [base]
  while (pile.length) {
    const dossier = pile.pop() as string
    let entrees: import('node:fs').Dirent[]
    try {
      entrees = await fs.readdir(dossier, { withFileTypes: true })
    } catch {
      continue // dossier illisible (droits) : on passe
    }
    for (const e of entrees) {
      const abs = path.join(dossier, e.name)
      if (e.isSymbolicLink()) continue // ni fichier ni dossier suivi : pas de boucle, pas de sortie du projet
      if (e.isDirectory()) {
        if (!DOSSIERS_LOURDS.has(e.name)) pile.push(abs)
        continue
      }
      if (!e.isFile()) continue
      if (++parcourus > FICHIERS_PARCOURUS_MAX) return { complet: false }
      let st: import('node:fs').Stats
      try {
        st = await fs.stat(abs)
      } catch {
        continue
      }
      const rel = path.relative(base, abs).split(path.sep).join('/')
      await onFichier(abs, rel, st.mtimeMs, st.size)
    }
  }
  return { complet: true }
}

// ---------- glob ----------
export async function globFichiers(a: Record<string, unknown>, base: string): Promise<ResultatRecherche> {
  const motif = typeof a.pattern === 'string' ? a.pattern.trim() : ''
  if (!motif) return { ok: false, output: 'Paramètre « pattern » manquant (ex. « **/*.ts »).' }
  const st = await fs.stat(base).catch(() => null)
  if (!st) return { ok: false, output: `Dossier introuvable : ${base}.` }
  if (!st.isDirectory()) return { ok: false, output: `${base} n'est pas un dossier.` }
  const re = globEnRegExp(motif)
  const trouves: { rel: string; mtime: number }[] = []
  const { complet } = await parcourir(base, (_abs, rel, mtime) => {
    if (re.test(rel)) trouves.push({ rel, mtime })
  })
  if (!trouves.length)
    return { ok: true, output: `Aucun fichier ne correspond à « ${motif} » sous ${base}${complet ? '' : ' (recherche écourtée : dossier très volumineux)'}.` }
  trouves.sort((x, y) => y.mtime - x.mtime) // du plus récent au plus ancien
  const montres = trouves.slice(0, GLOB_RESULTATS_MAX)
  const reste = trouves.length - montres.length
  const entete = `${trouves.length} fichier${trouves.length > 1 ? 's' : ''} pour « ${motif} » sous ${base} (du plus récent au plus ancien)${reste ? `, ${GLOB_RESULTATS_MAX} montrés` : ''} :`
  const corps = montres.map((f) => f.rel).join('\n')
  const note = reste ? `\n… et ${reste} autre${reste > 1 ? 's' : ''} : affine le motif.` : complet ? '' : '\n[recherche écourtée : dossier très volumineux]'
  return { ok: true, output: `${entete}\n${corps}${note}` }
}

// ---------- grep ----------
export async function grepCode(a: Record<string, unknown>, base: string): Promise<ResultatRecherche> {
  const motif = typeof a.pattern === 'string' ? a.pattern : ''
  if (!motif) return { ok: false, output: 'Paramètre « pattern » manquant (expression régulière à chercher).' }
  let re: RegExp
  try {
    re = new RegExp(motif, typeof a.ignore_case === 'boolean' && a.ignore_case ? 'i' : '')
  } catch (e) {
    return { ok: false, output: `Expression régulière invalide : ${(e as Error).message}` }
  }
  const nomOk = filtreNom(typeof a.glob === 'string' ? a.glob : undefined)
  const st = await fs.stat(base).catch(() => null)
  if (!st) return { ok: false, output: `Chemin introuvable : ${base}.` }

  type Corr = { rel: string; ligne: number; texte: string }
  const corrs: Corr[] = []
  const fichiersAvec = new Set<string>()
  let tropDeLignes = false

  const chercherDans = async (abs: string, rel: string, taille: number) => {
    if (tropDeLignes || taille > OCTETS_FICHIER_MAX) return
    if (nomOk && !nomOk(path.basename(abs))) return
    let buf: Buffer
    try {
      buf = await fs.readFile(abs)
    } catch {
      return
    }
    if (buf.includes(0)) return // binaire : on saute (comme read_file)
    const lignes = buf.toString('utf8').split('\n')
    for (let i = 0; i < lignes.length; i++) {
      re.lastIndex = 0
      if (!re.test(lignes[i])) continue
      if (corrs.length >= GREP_LIGNES_MAX) {
        tropDeLignes = true
        return
      }
      if (!fichiersAvec.has(rel) && fichiersAvec.size >= GREP_FICHIERS_MAX) {
        tropDeLignes = true
        return
      }
      fichiersAvec.add(rel)
      let t = lignes[i].replace(/\t/g, '  ').trimEnd()
      if (t.length > LIGNE_MAX) t = t.slice(0, LIGNE_MAX) + ' …'
      corrs.push({ rel: rel || path.basename(abs), ligne: i + 1, texte: t })
    }
  }

  let complet = true
  if (st.isFile()) {
    await chercherDans(base, path.basename(base), st.size)
  } else if (st.isDirectory()) {
    const r = await parcourir(base, (abs, rel, _mtime, taille) => chercherDans(abs, rel, taille))
    complet = r.complet
  } else return { ok: false, output: `${base} n'est ni un fichier ni un dossier.` }

  if (!corrs.length)
    return { ok: true, output: `Aucune correspondance pour « ${motif} » sous ${base}${nomOk ? ` (fichiers « ${a.glob} »)` : ''}${complet ? '' : ' (recherche écourtée)'}.` }

  // Groupé par fichier, comme ripgrep : « chemin » puis « ligne: texte »
  const parFichier = new Map<string, Corr[]>()
  for (const c of corrs) {
    const liste = parFichier.get(c.rel)
    if (liste) liste.push(c)
    else parFichier.set(c.rel, [c])
  }
  const blocs: string[] = []
  for (const [rel, cs] of parFichier) blocs.push(`${rel}\n${cs.map((c) => `  ${c.ligne}: ${c.texte}`).join('\n')}`)
  const entete = `${corrs.length} ligne${corrs.length > 1 ? 's' : ''} dans ${parFichier.size} fichier${parFichier.size > 1 ? 's' : ''} pour « ${motif} » sous ${base}${nomOk ? ` (fichiers « ${a.glob} »)` : ''} :`
  const note = tropDeLignes
    ? `\n\n[arrêté à ${GREP_LIGNES_MAX} lignes / ${GREP_FICHIERS_MAX} fichiers : affine le motif, restreins avec « glob » ou « path », ou lis un fichier précis avec read_file.]`
    : complet ? '' : '\n\n[recherche écourtée : dossier très volumineux]'
  return { ok: true, output: `${entete}\n\n${blocs.join('\n\n')}${note}` }
}
