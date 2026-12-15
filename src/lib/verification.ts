// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Code plus fiable sans réentraîner le modèle :
 *  - réglages d'échantillonnage pour le code (ceux que Qwen recommande en réflexion), sauf si l'utilisateur a choisi
 *    les siens ;
 *  - une consigne courte, toujours la même, dans les consignes système (préfixe gardé en cache) ;
 *  - la vérification du code AVANT de le rendre : les blocs d'une réponse qui forment des fichiers entiers sont lus par
 *    le pont (agent/verif-code.ts : analyse statique, rien n'est exécuté). S'il y a des erreurs, src/chat.ts les renvoie
 *    au modèle (ligne + message, deux tours au plus) et remplace les fichiers fautifs par leur version corrigée.
 *
 * Aucune dépendance au navigateur hors de verifierBlocs (fetch) : testé par scripts/test-verification.mjs, et utilisé
 * tel quel par le banc scripts/banc-code.ts.
 */
import type { DiagnosticCode, RapportVerif, ResultatFichier } from '../../agent/verif-code'
import { agentInfo, resetAgentInfo } from './agent'
import { extractBlocks, fileFromComment, fileFromLabel, normCode, parseInfo } from './codeblocks'
import { niveauReflexion } from './reflexion'

export type { DiagnosticCode, RapportVerif, ResultatFichier }
export type LangageVerifie = 'python' | 'javascript' | 'typescript' | 'json' | 'bash' | 'zsh'

// ---------- 1. Réglages d'échantillonnage pour le code ----------
/**
 * Qwen (réflexion activée, tâches de code précises) : temperature 0.6, top_p 0.95, top_k 20, min_p 0. Pas plus bas :
 * Qwen déconseille le décodage glouton avec la réflexion (répétitions sans fin). Le moteur de Lumen applique
 * temperature, top_p et top_k (il ignore repeat_penalty ; min_p vaut 0).
 */
export const ECHANTILLONNAGE_CODE = { temperature: 0.6, top_p: 0.95, top_k: 20 } as const

type Echantillonnage = { temperature: number; top_p: number; top_k?: number }

/**
 * Réglages envoyés pour une réponse. `reglages` : ceux du modèle (store.settingsFor) ; `defauts` : ceux qu'il aurait
 * sans réglage de l'utilisateur (store.defaultsFor). Pour du code, la température et le top_p de l'utilisateur sont
 * gardés s'il les a changés (style « Précis », « Créatif » ou valeurs à lui) ; sinon ceux du code.
 */
export function echantillonnagePour(reglages: Echantillonnage, defauts: Echantillonnage, code: boolean): Echantillonnage {
  if (!code) return { temperature: reglages.temperature, top_p: reglages.top_p }
  const choisi = Math.abs(reglages.temperature - defauts.temperature) > 1e-6 || Math.abs(reglages.top_p - defauts.top_p) > 1e-6
  return choisi ? { temperature: reglages.temperature, top_p: reglages.top_p, top_k: ECHANTILLONNAGE_CODE.top_k } : { ...ECHANTILLONNAGE_CODE }
}

const RAISONS_CODE = new Set(['code', 'code complexe', 'débogage'])
const FICHIER_CODE = /\.(?:py|pyw|js|mjs|cjs|jsx|ts|tsx|java|kt|swift|c|h|cpp|hpp|cs|go|rs|rb|php|sh|bash|zsh|sql|html?|css|scss|vue|svelte|lua|dart)$/i

/** Le dernier message de l'assistant contient-il un bloc de code (une suite de demande de code : « ajoute !ban ») ? */
export const contientDuCode = (texte: string | undefined) => !!texte && extractBlocks(texte).some((b) => b.code.trim() && parseInfo(b.info).lang !== 'math')

/**
 * La demande porte-t-elle sur du code ? D'après son texte (motifs de lib/reflexion.ts), ses fichiers joints, ou la
 * conversation : la réponse précédente contenait du code et le message n'est pas une simple politesse.
 */
export function demandeDeCode(texte: string, o: { fichiers?: string[]; precedentAvecCode?: boolean } = {}): boolean {
  const j = niveauReflexion(texte, { fichiers: o.fichiers })
  if (RAISONS_CODE.has(j.raison)) return true
  if ((o.fichiers ?? []).some((f) => FICHIER_CODE.test(f))) return true
  return !!o.precedentAvecCode && j.raison !== 'conversation' && j.raison !== 'message vide'
}

// ---------- 2. Consigne courte (consignes système : toujours la même, le préfixe reste en cache) ----------
export const CONSIGNE_CODE = [
  'Quand tu écris du code :',
  "- reprends exactement les mêmes noms d'un bout à l'autre (si tu crées `client`, n'écris pas `bot` plus loin) ;",
  "- définis ou importe chaque nom avant de t'en servir ;",
  '- écris des fichiers complets et exécutables, avec tous leurs imports, sans « … » ni partie à compléter ;',
  '- relis ton code ligne par ligne avant de conclure.',
].join('\n')

/**
 * Consigne d'honnêteté, jointe à toutes les requêtes juste après CONSIGNE_CODE (texte fixe : le début du prompt reste le
 * même d'un message à l'autre). Les modèles « abliterated » disent moins souvent « je ne sais pas » : sans elle, ils
 * comblent un trou de mémoire (passage résumé ou plus envoyé) ou un fait inconnu par une invention dite avec assurance.
 */
export const CONSIGNE_HONNETETE = [
  "N'invente jamais : ni fait, ni chiffre, ni source, ni nom de fichier, ni fonction, ni passage de la conversation.",
  "- Si tu ne sais pas, ou si un passage de la conversation ne t'est plus envoyé, dis-le simplement ;",
  '- pour un fait vérifiable (actualité, prix, version, date), cherche sur Internet si tu en as l’outil, sinon dis que tu n’es pas sûr ;',
  '- distingue ce que tu sais de ce que tu supposes.',
].join('\n')

// ---------- 3. Blocs à vérifier ----------
export function langageVerifiable(langage: string, nom = ''): LangageVerifie | null {
  const l = langage.trim().toLowerCase()
  const ext = nom.toLowerCase().match(/\.([a-z0-9]+)$/)?.[1] ?? ''
  if (['python', 'py', 'python3', 'py3'].includes(l) || ext === 'py' || ext === 'pyw') return 'python'
  if (['typescript', 'ts', 'tsx', 'mts', 'cts'].includes(l) || ['ts', 'tsx', 'mts', 'cts'].includes(ext)) return 'typescript'
  if (['javascript', 'js', 'jsx', 'mjs', 'cjs', 'node', 'nodejs'].includes(l) || ['js', 'jsx', 'mjs', 'cjs'].includes(ext)) return 'javascript'
  if (['json', 'jsonc'].includes(l) || ext === 'json') return 'json'
  if (l === 'zsh' || ext === 'zsh') return 'zsh'
  if (['bash', 'sh', 'shell'].includes(l) || ext === 'sh' || ext === 'bash') return 'bash'
  return null
}

const LIBELLE: Record<LangageVerifie, string> = { python: 'Python', javascript: 'JavaScript', typescript: 'TypeScript', json: 'JSON', bash: 'shell', zsh: 'zsh' }

/** Ligne qui annonce un fichier entier (titre, « Fichier `bot.py` : »), pas un morceau à insérer quelque part. */
const TITRE = /^(?:#{1,6}\s|\*\*|__|\d+[.)]\s|`[^`]+`\s*:?\s*$|(?:fichier|file)\b)/i
const MORCEAU = /\b(?:ajout\w*|remplac\w*|modifi\w*|ins[eè]r\w*|extrait|partie|section|morceau|passage|bout|exemple|dans (?:ton|votre|le) fichier|add|replace|update|change|snippet|excerpt|in your|example)\b/i
/** « Voici le code complet : » : un fichier entier, même annoncé avec un mot de MORCEAU (« exemple complet »). */
const ENTIER = /\b(?:complet|compl[eè]te|entier|enti[eè]re|full|complete|whole)\b/i

/**
 * Le bloc est-il un fichier entier (vérifié en entier) ou un extrait ? Un extrait (« ajoute ceci dans bot.py ») utilise
 * des noms définis ailleurs : on n'y cherche pas les noms non définis.
 */
export function estFichierComplet(langage: LangageVerifie, code: string, nommeFort: boolean): boolean {
  if (nommeFort) return true
  if (langage === 'python') return /^(?:import\s+\w|from\s+[\w.]+\s+import\s)/m.test(code) || /^if\s+__name__\s*==/m.test(code) || code.startsWith('#!')
  if (langage === 'javascript' || langage === 'typescript')
    return /^\s*(?:import\s+[\w{*'"]|export\s+(?:default|const|function|class|async|let|type|interface|\{))/m.test(code) || /\brequire\(\s*['"]/.test(code) || code.startsWith('#!')
  if (langage === 'json') return !/\.\.\.|…|^\s*\/\/|\/\*/m.test(code)
  return true
}

/** `nom` : le fichier annoncé, sinon « bloc Python n°1 » (lu tel quel par le modèle et par l'utilisateur). */
export type BlocCode = { index: number; nom: string; langage: LangageVerifie; code: string; complet: boolean; nommeFort: boolean }

/** Blocs de code d'une réponse à faire vérifier (finis, d'un langage vérifiable ; les extraits JS et JSON douteux sont laissés). */
export function blocsAVerifier(md: string): BlocCode[] {
  const out: BlocCode[] = []
  let anonymes = 0
  extractBlocks(md).forEach((b, index) => {
    if (!b.complete) return
    const code = normCode(b.code)
    if (!code.trim()) return
    const { lang, filename } = parseInfo(b.info)
    const annonce = [b.label, b.heading].find((l) => l && TITRE.test(l) && !MORCEAU.test(l))
    const fort = filename ?? fileFromComment(code) ?? fileFromLabel(annonce, lang)
    const nom = fort ?? fileFromLabel(b.label, lang) ?? fileFromLabel(b.heading, lang)
    const langage = langageVerifiable(lang, nom ?? '')
    if (!langage) return
    // « Remplace ta fonction par : » : un morceau d'un fichier de l'utilisateur, même s'il contient des imports
    const morceau = !!b.label && MORCEAU.test(b.label) && !ENTIER.test(b.label)
    const complet = !morceau && estFichierComplet(langage, code, !!fort)
    // Extraits : syntaxe Python seulement (pas d'indentation de départ) ; JS / TS : rien (« { ... } » y serait une erreur)
    if (!complet && !(langage === 'python' && !/^\s/.test(code))) return
    if ((langage === 'bash' || langage === 'zsh') && (/^\s*[$%>] /m.test(code) || /<[\w .-]+>/.test(code))) return // session de terminal, « <url> » à remplacer
    if (langage === 'json' && !complet) return
    out.push({ index, nom: nom ?? `bloc ${LIBELLE[langage]} n°${++anonymes}`, langage, code, complet, nommeFort: !!fort })
  })
  return out
}

// ---------- 4. Appel au pont ----------
/** Vérifie des blocs (POST /agent/verifier). Lève une erreur si le pont est injoignable. */
export async function verifierBlocs(blocs: Pick<BlocCode, 'nom' | 'langage' | 'code' | 'complet'>[], retry = true): Promise<RapportVerif> {
  const info = await agentInfo()
  const res = await fetch('/agent/verifier', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-lumen-token': info.token },
    body: JSON.stringify({ fichiers: blocs.map((b) => ({ nom: b.nom, langage: b.langage, code: b.code, complet: b.complet })) }),
  })
  if (res.status === 401 && retry) {
    resetAgentInfo()
    return verifierBlocs(blocs, false)
  }
  if (!res.ok) throw new Error(`Vérification du code indisponible (${res.status})`)
  return (await res.json()) as RapportVerif
}

// ---------- 5. Lecture du rapport ----------
export type Erreur = { fichier: ResultatFichier; diag: DiagnosticCode; position: number }

/** Erreurs (pas les avertissements) des fichiers vérifiés, dans l'ordre des fichiers. */
export function erreursDe(rapport: RapportVerif | null | undefined): Erreur[] {
  return (rapport?.fichiers ?? []).flatMap((f, position) => (f.verifie ? f.diagnostics.filter((d) => d.gravite === 'erreur').map((diag) => ({ fichier: f, diag, position })) : []))
}

export const fichiersVerifies = (rapport: RapportVerif | null | undefined) => (rapport?.fichiers ?? []).filter((f) => f.verifie).length

/** Une erreur sur une ligne, pour l'interface et pour le modèle : « bot.py, ligne 9 : « bot » n'est pas défini ». */
export const texteErreur = (e: Pick<Erreur, 'fichier' | 'diag'>) => `${e.fichier.nom}, ligne ${e.diag.ligne} : ${e.diag.message}${e.diag.aide ? ` (${e.diag.aide})` : ''}`

/**
 * Note jointe à la réponse fautive pour la faire corriger : erreurs précises (ligne, message, la ligne elle-même, les
 * noms définis du module) et ce qu'il faut renvoyer : seulement les fichiers corrigés, en entier.
 */
export function noteCorrection(rapport: RapportVerif, blocs: BlocCode[]): string {
  const erreurs = erreursDe(rapport)
  const parFichier = new Map<number, Erreur[]>()
  for (const e of erreurs) parFichier.set(e.position, [...(parFichier.get(e.position) ?? []), e])
  const parts: string[] = []
  const noms: string[] = []
  for (const [position, liste] of parFichier) {
    const bloc = blocs[position]
    const lignes = bloc?.code.split('\n') ?? []
    noms.push(liste[0].fichier.nom)
    const details = liste.slice(0, 12).map((e) => {
      const texte = lignes[e.diag.ligne - 1]?.trim()
      return `- ligne ${e.diag.ligne} : ${e.diag.message}${e.diag.aide ? ` (${e.diag.aide})` : ''}${texte ? `\n  > ${texte.slice(0, 160)}` : ''}`
    })
    const definis = liste[0].fichier.nomsModule?.length && liste.some((e) => e.diag.code === 'nom-non-defini')
      ? `\n  Noms définis dans ce fichier : ${liste[0].fichier.nomsModule!.slice(0, 20).join(', ')}.`
      : ''
    parts.push(`${liste[0].fichier.nom} :\n${details.join('\n')}${definis}`)
  }
  const un = noms.length === 1
  return [
    "(Note de Lumen, pas de l'utilisateur : avant de montrer ta réponse, Lumen a vérifié ton code (analyse statique, sans l'exécuter) et y a trouvé des erreurs :",
    parts.join('\n'),
    `Corrige-les. Réponds UNIQUEMENT avec ${un ? `le code corrigé (${noms[0]})` : `le code corrigé de chacun (${noms.join(', ')}), dans cet ordre`}, ` +
      `${un ? 'en entier, dans un bloc de code' : 'chacun en entier dans son bloc de code'} avec le même langage, sans explication. ` +
      "Garde les mêmes noms d'un bout à l'autre et ne change rien d'autre.)",
  ].join('\n')
}

/**
 * Remplace, dans la réponse `md`, le code des blocs fautifs par celui des blocs de `reponse` (la correction). Les blocs
 * de la correction vont aux fautifs de même nom, sinon dans l'ordre, à langage égal. Rend la réponse corrigée et le
 * nombre de blocs remplacés (0 : correction inutilisable, la réponse reste telle quelle).
 */
export function appliquerCorrections(md: string, fautifs: BlocCode[], reponse: string): { contenu: string; remplaces: number } {
  const corrections = extractBlocks(reponse)
    .filter((b) => b.complete && b.code.trim())
    .map((b) => {
      const { lang, filename } = parseInfo(b.info)
      const code = normCode(b.code)
      const nom = filename ?? fileFromComment(code) ?? fileFromLabel(b.label, lang) ?? fileFromLabel(b.heading, lang)
      return { code, nom, langage: langageVerifiable(lang, nom ?? '') }
    })
  const pris = new Set<number>()
  const choix = new Map<number, string>() // index du bloc dans md → nouveau code
  for (const f of fautifs) {
    let k = corrections.findIndex((c, i) => !pris.has(i) && !!c.nom && c.nom === f.nom)
    if (k < 0) k = corrections.findIndex((c, i) => !pris.has(i) && (!c.nom || !f.nommeFort) && (c.langage === f.langage || !c.langage))
    if (k < 0) continue
    pris.add(k)
    choix.set(f.index, corrections[k].code)
  }
  if (!choix.size) return { contenu: md, remplaces: 0 }
  const lignes = md.split('\n')
  const blocs = extractBlocks(md)
  // De la fin vers le début : les numéros de ligne des blocs précédents restent justes
  for (const [index, code] of [...choix].sort((a, b) => b[0] - a[0])) {
    const b = blocs[index]
    if (!b?.complete) continue
    const marge = ' '.repeat(b.indent)
    lignes.splice(b.debut, b.fin - b.debut, ...code.split('\n').map((l) => (l ? marge + l : l)))
  }
  return { contenu: lignes.join('\n'), remplaces: choix.size }
}

// ---------- 6. Ce que l'interface affiche ----------
/** État de la vérification d'une réponse (lib/verifEtat.ts) : en cours, en correction, puis le résultat. */
export type EtatVerif = {
  etat: 'verification' | 'correction' | 'ok' | 'erreurs'
  /** Fichiers vérifiés. */
  fichiers: number
  /** Tours de correction faits (0 à 2). */
  corrections: number
  /** Erreurs trouvées au départ (avant correction). */
  trouvees?: number
  /** Erreurs qui restent, lisibles (« bot.py, ligne 9 : … »). */
  restantes?: string[]
  /** Outils utilisés (« Python 3.15 (compile + analyse des noms) »…). */
  outils?: string[]
  debut?: number
}

export function etatFinal(rapport: RapportVerif, corrections: number, trouvees: number): EtatVerif {
  const erreurs = erreursDe(rapport)
  return {
    etat: erreurs.length ? 'erreurs' : 'ok',
    fichiers: fichiersVerifies(rapport),
    corrections,
    trouvees,
    ...(erreurs.length ? { restantes: erreurs.slice(0, 20).map(texteErreur) } : {}),
    outils: [...new Set(rapport.fichiers.filter((f) => f.verifie && f.outil).map((f) => f.outil!))],
  }
}

/**
 * Fichier écrit ou modifié par l'agent (write_file, lab_write_file, edit_file, lab_edit_file : le fichier entier) : le
 * résultat de la vérification, ajouté à la sortie de l'outil. Le modèle le lit à l'étape suivante et corrige lui-même,
 * par une modification ciblée (edit_file) ; rien si le fichier n'est pas d'un langage vérifié.
 */
export function noteFichierEcrit(rapport: RapportVerif, outil = 'write_file'): string {
  const f = rapport.fichiers[0]
  if (!f?.verifie) return ''
  const erreurs = f.diagnostics.filter((d) => d.gravite === 'erreur')
  if (!erreurs.length) return '\n\nVérification de Lumen (analyse statique) : aucune erreur trouvée.'
  const definis = f.nomsModule?.length && erreurs.some((d) => d.code === 'nom-non-defini') ? `\nNoms définis dans ce fichier : ${f.nomsModule.slice(0, 20).join(', ')}.` : ''
  return (
    `\n\nVérification de Lumen (analyse statique, sans exécuter) : ${erreurs.length} erreur${erreurs.length > 1 ? 's' : ''} dans ce fichier :\n` +
    erreurs.slice(0, 12).map((d) => `- ligne ${d.ligne} : ${d.message}${d.aide ? ` (${d.aide})` : ''}`).join('\n') +
    `${definis}\nCorrige-les avec ${outil.startsWith('lab_') ? 'lab_edit_file' : 'edit_file'} (seulement les lignes fautives, sans réécrire tout le fichier).`
  )
}
