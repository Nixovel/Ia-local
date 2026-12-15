// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Recherche de code de l'agent (agent/recherche.ts : outils grep et glob) + branchements (src/lib/agent.ts,
 * src/lib/executionOutils.ts).
 *
 *   node scripts/test-recherche.mjs
 *
 *  1. glob : motifs **\/*.ext, src/**\/*, tri du plus récent au plus ancien, node_modules et .git ignorés.
 *  2. grep : fichier + numéro de ligne, respect de la casse puis ignore_case, filtre « glob », binaire et lourds sautés.
 *  3. Erreurs : expression régulière invalide, dossier introuvable, paramètre manquant.
 *  4. Branchements : grep/glob ajoutés en dernier dans TOOLS, dans OUTILS_LECTURE, sans validation dans le dossier de
 *     travail et avec validation en dehors (needsApproval).
 * Tout se passe dans un dossier temporaire, effacé à la fin. Aucun modèle n'est appelé.
 */
import './ts-ext.mjs'
import { mkdtempSync, rmSync, mkdirSync, writeFileSync, utimesSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (...p) => import(pathToFileURL(path.join(RACINE, ...p)).href)
const rec = await imp('agent', 'recherche.ts')
const ag = await imp('src', 'lib', 'agent.ts')
const exo = await imp('src', 'lib', 'executionOutils.ts')

let reussis = 0
let echecs = 0
const ok = (cond, msg) => {
  if (cond) reussis++
  else {
    echecs++
    console.error(`  ✗ ${msg}`)
  }
}

// ---------- Projet temporaire ----------
const tmp = mkdtempSync(path.join(os.tmpdir(), 'lumen-recherche-'))
const ecrire = (rel, contenu) => {
  const abs = path.join(tmp, rel)
  mkdirSync(path.dirname(abs), { recursive: true })
  writeFileSync(abs, contenu)
  return abs
}
try {
  const ats = ecrire('src/a.ts', 'export function maFonction() {\n  return 1\n}\n// TODO: corriger\n')
  const bts = ecrire('src/b.ts', "import { maFonction } from './a'\nmaFonction()\n")
  const cts = ecrire('src/deep/c.ts', "const x = 'MAFONCTION en majuscules'\n")
  ecrire('notes.md', 'maFonction est aussi citée ici.\n')
  ecrire('bin.dat', Buffer.concat([Buffer.from('maFonction'), Buffer.from([0, 1, 2, 3])])) // binaire : sauté
  ecrire('node_modules/dep/index.ts', 'maFonction dans node_modules à ignorer\n')
  ecrire('.git/config', 'maFonction dans .git à ignorer\n')

  // Tri par date, avec des dates fixées (pas celles de l'écriture : Date.now() est à la milliseconde, la date d'un
  // fichier à la nanoseconde, un fichier écrit dans la même milliseconde pouvait passer devant) : c.ts, puis b.ts, puis a.ts
  const t0 = Math.floor(Date.now() / 1000) + 3600
  utimesSync(cts, t0, t0)
  utimesSync(bts, t0 - 60, t0 - 60)
  utimesSync(ats, t0 - 120, t0 - 120)

  // ---------- 1. glob ----------
  {
    const r = await rec.globFichiers({ pattern: '**/*.ts' }, tmp)
    ok(r.ok, 'glob **/*.ts aboutit')
    ok(/src\/a\.ts/.test(r.output) && /src\/b\.ts/.test(r.output) && /src\/deep\/c\.ts/.test(r.output), 'glob **/*.ts trouve les 3 .ts')
    ok(!/node_modules/.test(r.output) && !/\.git/.test(r.output), 'glob ignore node_modules et .git')
    ok(/^3 fichiers/.test(r.output), `glob compte 3 fichiers (${r.output.split('\n')[0]})`)
    // Tri du plus récent au plus ancien : deep/c.ts d'abord
    const premiers = r.output.split('\n').slice(1, 2).join('')
    ok(/src\/deep\/c\.ts/.test(premiers), 'glob trie du plus récent au plus ancien (c.ts en tête)')
  }
  {
    const r = await rec.globFichiers({ pattern: '**/*.md' }, tmp)
    ok(r.ok && /notes\.md/.test(r.output) && /^1 fichier /.test(r.output), 'glob **/*.md → notes.md seul')
  }
  {
    const r = await rec.globFichiers({ pattern: 'src/**/*.ts' }, tmp)
    ok(r.ok && /src\/deep\/c\.ts/.test(r.output) && !/notes\.md/.test(r.output), 'glob src/**/*.ts cible src')
  }
  {
    const r = await rec.globFichiers({ pattern: '**/*.rs' }, tmp)
    ok(r.ok && /Aucun fichier/.test(r.output), 'glob sans correspondance le dit sans erreur')
  }

  // ---------- 2. grep ----------
  {
    const r = await rec.grepCode({ pattern: 'maFonction' }, tmp)
    ok(r.ok, 'grep aboutit')
    ok(/src\/a\.ts/.test(r.output) && /src\/b\.ts/.test(r.output) && /notes\.md/.test(r.output), 'grep trouve a.ts, b.ts, notes.md')
    ok(!/node_modules/.test(r.output) && !/\.git/.test(r.output) && !/bin\.dat/.test(r.output), 'grep ignore node_modules, .git et le binaire')
    ok(!/MAJUSCULES|MAFONCTION/.test(r.output), 'grep respecte la casse par défaut (pas MAFONCTION)')
    ok(/1:|2:|3:/.test(r.output), 'grep donne des numéros de ligne')
    ok(/4 lignes dans 3 fichiers/.test(r.output), `grep compte 4 lignes / 3 fichiers (${r.output.split('\n')[0]})`)
  }
  {
    const r = await rec.grepCode({ pattern: 'mafonction', ignore_case: true }, tmp)
    ok(r.ok && /c\.ts/.test(r.output), 'grep ignore_case trouve aussi MAFONCTION (c.ts)')
    ok(/dans 4 fichiers/.test(r.output), 'grep ignore_case → 4 fichiers')
  }
  {
    const r = await rec.grepCode({ pattern: 'maFonction', glob: '*.md' }, tmp)
    ok(r.ok && /notes\.md/.test(r.output) && !/\.ts/.test(r.output), 'grep filtre « glob » = *.md')
  }
  {
    const r = await rec.grepCode({ pattern: 'TODO' }, tmp)
    ok(r.ok && /src\/a\.ts/.test(r.output) && /corriger/.test(r.output), 'grep trouve TODO avec le texte de la ligne')
  }

  // ---------- 3. Erreurs ----------
  {
    const r = await rec.grepCode({ pattern: '(' }, tmp)
    ok(!r.ok && /invalide/i.test(r.output), 'grep : expression régulière invalide refusée proprement')
  }
  {
    const r = await rec.grepCode({}, tmp)
    ok(!r.ok && /pattern/.test(r.output), 'grep sans pattern : paramètre manquant')
  }
  {
    const r = await rec.globFichiers({ pattern: '*' }, path.join(tmp, 'absent'))
    ok(!r.ok && /introuvable/i.test(r.output), 'glob : dossier introuvable signalé')
  }

  // ---------- 4. Branchements ----------
  {
    ok(ag.TOOL_NAMES.has('grep') && ag.TOOL_NAMES.has('glob'), 'grep et glob dans TOOL_NAMES')
    const noms = ag.TOOLS.map((t) => t.function.name)
    ok(noms.at(-2) === 'grep' && noms.at(-1) === 'glob', 'grep/glob ajoutés en dernier dans TOOLS (cache préservé)')
    ok(exo.OUTILS_LECTURE.has('grep') && exo.OUTILS_LECTURE.has('glob'), 'grep/glob dans OUTILS_LECTURE (parallèle)')
    const home = os.homedir()
    ok(ag.needsApproval('grep', {}, tmp, home, []) === false, 'grep sans chemin (dossier de travail) : pas de validation')
    ok(ag.needsApproval('glob', { path: path.join(tmp, 'src') }, tmp, home, []) === false, 'glob dans le dossier de travail : pas de validation')
    ok(ag.needsApproval('grep', { path: '/etc' }, tmp, home, []) === true, 'grep hors du dossier de travail : validation demandée')
  }
} finally {
  rmSync(tmp, { recursive: true, force: true })
}

console.log(`recherche ${reussis}/${echecs}`)
process.exit(echecs ? 1 : 0)
