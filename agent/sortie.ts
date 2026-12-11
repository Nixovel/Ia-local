// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Sorties de commandes raccourcies pour le MODÈLE (run_command, applescript, lab_run, android_adb).
 *
 * Le moteur relit chaque résultat d'outil (≈ 50 jetons/s) : 20 000 caractères de `pip install` coûtaient ≈ 5 000
 * jetons, soit ≈ 1 min 40 de lecture, pour quelques lignes utiles. Ce qui part au modèle :
 *  1. sans codes ANSI, barres de progression repliées (« \r », pip, npm, curl, docker…), retours arrière appliqués ;
 *  2. si c'est encore long (≈ 4 000 caractères visés) : lignes répétées dédoublonnées (« … [×37] »), lignes
 *     semblables repliées, puis le début, la fin et TOUTES les lignes d'erreur (Traceback, Error, error:, failed,
 *     FAIL…) avec un peu de contexte, et les avertissements ;
 *  3. ce qui est omis est signalé (« [… 245 lignes omises (lignes 16 à 260) …] ») avec la façon de le lire : la sortie
 *     complète est enregistrée dans un fichier (l'appelant le fait), lisible par passages (read_file, start_line).
 * L'interface, elle, garde la sortie complète (au plus MAX_AFFICHAGE caractères, comme avant).
 *
 * Aucune dépendance : testé par scripts/test-outils.mjs, mesuré par scripts/mesure-outils.ts.
 */

/** Caractères visés pour le texte envoyé au modèle (hors note finale). */
export const BUDGET_SORTIE = 4000
/** Plafond quand les lignes d'erreur à garder dépassent le budget : au-delà, même elles sont résumées. */
const PLAFOND = 10_000
/** Ce que l'interface affiche au plus (comme avant : les 20 000 premiers caractères), plus la fin de la sortie. */
export const MAX_AFFICHAGE = 20_000
const FIN_AFFICHEE = 5000
/** Une ligne plus longue (JSON minifié, base64…) est coupée en son milieu. */
const LIGNE_MAX = 800

// ---------- 1. Nettoyage (sans perte de sens) ----------
// CSI (couleurs, effacements), OSC (titres, liens), DCS/PM/APC, échappements simples, CSI sur 8 bits
// eslint-disable-next-line no-control-regex
const ANSI = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[PX^_][^\x1b]*\x1b\\|\x1b[@-Z\\-_]|\x9b[0-?]*[ -/]*[@-~]/g
// eslint-disable-next-line no-control-regex
const CONTROLE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g

/** « abc\b\bx » → « ax » (ce qu'affiche un terminal). */
function retoursArriere(l: string): string {
  if (!l.includes('\b')) return l
  const out: string[] = []
  for (const c of l) {
    if (c === '\b') out.pop()
    else out.push(c)
  }
  return out.join('')
}

/** Ligne réécrite sur place (« \r ») : ce que le terminal montre à la fin, la dernière version non vide. */
function derniereVersion(l: string): string {
  if (!l.includes('\r')) return l
  const parts = l.split('\r')
  for (let i = parts.length - 1; i >= 0; i--) if (parts[i].trim()) return parts[i]
  return ''
}

/** Sortie telle qu'un terminal l'afficherait : ni couleurs, ni barres réécrites, ni caractères de contrôle. */
export function nettoyerSortie(brut: string): string {
  let s = brut.replace(ANSI, '').replace(/\r\n/g, '\n')
  if (s.includes('\b')) s = s.split('\n').map(retoursArriere).join('\n')
  if (s.includes('\r')) s = s.split('\n').map(derniereVersion).join('\n')
  return s.replace(CONTROLE, '')
}

// ---------- 2. Reconnaître les lignes ----------
const BARRE = /[━─═█▉▊▋▌▍▎▏░▒▓■□▪▮▯⣿]{3,}|\[[=#>\-. ]{5,}\]|\|[█#=>\- ]{5,}\|/
const MESURE = /\d{1,3}(?:[.,]\d+)?\s?%|\d+(?:[.,]\d+)?\s?[kKMGT]i?B?\s*\/\s*\d+(?:[.,]\d+)?\s?[kKMGT]i?B|\beta\b|\bETA\b|\d+(?:[.,]\d+)?\s?[kKMG]i?B\/s/
// curl : l'en-tête de son tableau et ses lignes (« 100  1234  100  1234    0     0   5678      0 --:--:-- … »)
const CURL = /^\s*\d{1,3}\s+\d+(?:\.\d+)?[kMG]?\s+\d{1,3}\s+\d+(?:\.\d+)?[kMG]?\s+\d{1,3}\s+\d+(?:\.\d+)?[kMG]?\s+\d+(?:\.\d+)?[kMG]?\s+\d/
const ENTETE_CURL = /^\s*% Total\s+% Received|^\s*Dload\s+Upload\s+Total/
// npm (« ⸨░░░░⸩ ⠙ reify:… »), toupies en braille
const TOUPIE = /⸨[░▒▓█#\s]*⸩|^\s*[⠀-⣿]\s/

/** Ligne de barre de progression (pip, npm, curl, wget, docker pull, tqdm…). */
export function estProgression(l: string): boolean {
  return (BARRE.test(l) && MESURE.test(l)) || CURL.test(l) || ENTETE_CURL.test(l) || TOUPIE.test(l)
}

// Erreurs : mots-clés isolés (« error: », « FAILED », « npm ERR! »…), exceptions nommées (TypeError, IOException),
// lignes « E   … » et « >   … » de pytest, compilateurs (« file.c:12:5: error »), échecs en symboles
const ERREUR_MOT =
  /(?:^|[^\p{L}\p{N}_])(?:errors?|err!|fail(?:ed|ure|ures|s)?|fatal|panic(?:ked)?|traceback|exception|abort(?:ed)?|segmentation fault|core dumped|killed|permission denied|access denied|refused|undefined reference|unresolved|no such file|not found|cannot|can't|could not|unable to)(?=$|[^\p{L}\p{N}_])/iu
const ERREUR_NOM = /[A-Za-z]*(?:Error|Exception|Fault)\b(?!\w)|^E\s{2,}\S|^>\s{2,}\S|[✗✘❌]/
const AVERT = /(?:^|[^\p{L}\p{N}_])(?:warn|warning|warnings|deprecated|deprecation)(?=$|[^\p{L}\p{N}_])|[A-Za-z]*Warning\b|⚠/iu
// Rien de grave : « 0 errors », « found 0 vulnerabilities », « 0 failed »
const RIEN = /(?:^|[^\d])0 (?:errors?|failed|failures?|warnings?)\b|\bno errors?\b|\bwithout errors?\b/i

// npm (≥ 10) préfixe TOUTE la sortie d'un script qui échoue par « npm error » (gyp info, lignes de compilation…) :
// on juge le reste de la ligne. Ses lignes d'en-tête (code, path, command, errno…) restent des erreurs.
const PREFIXE_NPM = /^npm (?:error|ERR!)\s+/
const ENTETE_NPM = /^(?:code|errno|syscall|path|command|signal|A complete log)\b/

/** 2 = erreur, 1 = avertissement, 0 = rien de particulier. */
export function gravite(l: string): 0 | 1 | 2 {
  if (!l.trim() || estProgression(l)) return 0
  if (PREFIXE_NPM.test(l)) {
    const reste = l.replace(PREFIXE_NPM, '')
    return ENTETE_NPM.test(reste) ? 2 : reste.trim() ? gravite(reste) : 0
  }
  if ((ERREUR_MOT.test(l) || ERREUR_NOM.test(l)) && !RIEN.test(l)) return 2
  if (AVERT.test(l) && !RIEN.test(l)) return 1
  return 0
}

const DEBUT_TRACE = /^\s*Traceback \(most recent call last\):/

// ---------- 3. Raccourcir ----------
/** Un morceau de la sortie : une ligne, ou plusieurs repliées (debut…fin : numéros des lignes d'origine, à partir de 1). */
type Morceau = { debut: number; fin: number; texte: string; grav: 0 | 1 | 2; garde?: boolean; resume?: boolean }

const coupeLigne = (l: string) =>
  l.length > LIGNE_MAX ? `${l.slice(0, LIGNE_MAX - 250)} [… ${l.length - LIGNE_MAX + 50} caractères …] ${l.slice(-200)}` : l
const masque = (l: string) => l.trimEnd().replace(/\d+/g, '#')

/** Lignes répétées dédoublonnées, barres de progression repliées, lignes semblables (aux nombres près) repliées. */
function replier(lignes: string[]): Morceau[] {
  const out: Morceau[] = []
  let i = 0
  while (i < lignes.length) {
    const l = lignes[i]
    const g = gravite(l)
    // Barres de progression qui se suivent : la dernière seulement
    if (estProgression(l)) {
      let j = i
      while (j + 1 < lignes.length && (estProgression(lignes[j + 1]) || !lignes[j + 1].trim())) j++
      while (j > i && !lignes[j].trim()) j--
      const n = lignes.slice(i, j + 1).filter((x) => x.trim()).length
      out.push({ debut: i + 1, fin: j + 1, texte: n > 1 ? `${coupeLigne(lignes[j].trim())}  [barre de progression : ${n} états repliés]` : coupeLigne(l), grav: 0 })
      i = j + 1
      continue
    }
    // Lignes identiques qui se suivent : une seule, avec le nombre (aussi pour les erreurs : rien n'est perdu)
    let j = i
    while (j + 1 < lignes.length && lignes[j + 1].trimEnd() === l.trimEnd()) j++
    if (j - i >= 2 && l.trim()) {
      out.push({ debut: i + 1, fin: j + 1, texte: `${coupeLigne(l.trimEnd())}  [×${j - i + 1}]`, grav: g })
      i = j + 1
      continue
    }
    // Lignes semblables aux nombres près (« Downloading x (1/240) »…) : la première, le nombre, la dernière.
    // Jamais pour les erreurs et avertissements : on les garde toutes.
    if (g === 0 && l.trim() && /\d/.test(l)) {
      const m = masque(l)
      let k = i
      while (k + 1 < lignes.length && gravite(lignes[k + 1]) === 0 && masque(lignes[k + 1]) === m) k++
      if (k - i >= 3) {
        out.push({ debut: i + 1, fin: i + 1, texte: coupeLigne(l), grav: 0 })
        out.push({ debut: i + 2, fin: k, texte: `[… ${k - i - 1} lignes semblables (lignes ${i + 2} à ${k}) …]`, grav: 0, resume: true })
        out.push({ debut: k + 1, fin: k + 1, texte: coupeLigne(lignes[k]), grav: 0 })
        i = k + 1
        continue
      }
    }
    out.push({ debut: i + 1, fin: i + 1, texte: coupeLigne(l), grav: g })
    i++
  }
  return out
}

const taille = (ms: Morceau[]) => ms.reduce((t, m) => t + m.texte.length + 1, 0)

/** Garde le début, la fin, les erreurs (contexte ±2, traces Python entières) et les avertissements. */
function choisir(ms: Morceau[], budget: number) {
  const garder = (a: number, b: number) => {
    for (let k = Math.max(0, a); k <= Math.min(ms.length - 1, b); k++) ms[k].garde = true
  }
  // Début : ≈ 20 % du budget ; fin : ≈ 35 % (c'est souvent là que tout se joue : résumé, dernière erreur)
  let t = 0
  for (let k = 0; k < ms.length && (k < 3 || t + ms[k].texte.length < budget * 0.2); k++) {
    ms[k].garde = true
    t += ms[k].texte.length + 1
  }
  t = 0
  for (let k = ms.length - 1; k >= 0 && (k > ms.length - 6 || t + ms[k].texte.length < budget * 0.35); k--) {
    ms[k].garde = true
    t += ms[k].texte.length + 1
  }
  const erreurs: number[] = []
  const avertissements: number[] = []
  for (let k = 0; k < ms.length; k++) {
    if (DEBUT_TRACE.test(ms[k].texte)) {
      // Trace Python : jusqu'à la ligne de l'exception (première ligne non indentée après l'en-tête), 60 lignes au plus
      let f = k + 1
      while (f < ms.length && f - k < 60 && (/^\s/.test(ms[f].texte) || !ms[f].texte.trim())) f++
      garder(k - 1, Math.min(ms.length - 1, f))
      erreurs.push(k)
    } else if (ms[k].grav === 2) erreurs.push(k)
    else if (ms[k].grav === 1) avertissements.push(k)
  }
  for (const k of erreurs) garder(k - 2, k + 2)
  for (const k of avertissements) garder(k, k)
  const gardes = () => taille(ms.filter((m) => m.garde))
  if (gardes() <= PLAFOND) return
  // Trop d'avertissements : les 6 premiers et les 6 derniers seulement (hors contexte d'une erreur)
  const proches = new Set(erreurs.flatMap((k) => [k - 2, k - 1, k, k + 1, k + 2]))
  for (const k of avertissements.slice(6, -6)) if (!proches.has(k)) ms[k].garde = false
  if (gardes() <= PLAFOND) return
  // Encore trop : les erreurs sans contexte, puis seulement les premières et les dernières
  for (const k of proches) if (ms[k] && ms[k].grav === 0 && !erreurs.includes(k)) ms[k].garde = false
  let n = erreurs.length
  while (gardes() > PLAFOND && n > 4) {
    n = Math.floor(n * 0.7)
    const moitie = Math.ceil(n / 2)
    const gardees = new Set([...erreurs.slice(0, moitie), ...erreurs.slice(-moitie)])
    for (const k of erreurs) if (!gardees.has(k)) ms[k].garde = false
  }
}

export type SortieCompacte = {
  /** Texte pour le modèle (avec la note finale s'il a été raccourci). */
  texte: string
  raccourci: boolean
  lignes: number
  caracteres: number
}

/**
 * Sortie (déjà nettoyée par nettoyerSortie) pour le modèle. `aide` : comment lire ce qui est omis (fichier où la
 * sortie complète est enregistrée, ou commande à relancer avec un filtre), ajoutée à la note finale.
 */
export function compacterSortie(nette: string, o: { budget?: number; aide?: string } = {}): SortieCompacte {
  const budget = o.budget ?? BUDGET_SORTIE
  const brut = nette.replace(/\s+$/, '')
  const lignes = brut.split('\n')
  const base = { lignes: lignes.length, caracteres: brut.length }
  if (brut.length <= budget) return { texte: brut, raccourci: false, ...base }
  const ms = replier(lignes)
  let texte: string
  let gardees = 0
  const montrees = (m: Morceau) => (m.resume ? 0 : m.fin - m.debut + 1)
  if (taille(ms) <= budget) {
    texte = ms.map((m) => m.texte).join('\n')
    gardees = ms.reduce((t, m) => t + montrees(m), 0)
  } else {
    choisir(ms, budget)
    const out: string[] = []
    let omis: Morceau[] = []
    const vider = () => {
      if (!omis.length) return
      const n = omis[omis.length - 1].fin - omis[0].debut + 1
      const a = omis[0].debut
      const b = omis[omis.length - 1].fin
      const e = omis.filter((m) => m.grav === 2).length
      const w = omis.filter((m) => m.grav === 1).length
      const dont = [e ? `${e} d'erreur` : '', w ? `${w} d'avertissement` : ''].filter(Boolean).join(', ')
      out.push(`[… ${n} ligne${n > 1 ? 's' : ''} omise${n > 1 ? 's' : ''} (${a === b ? `ligne ${a}` : `lignes ${a} à ${b}`})${dont ? `, dont ${dont}` : ''} …]`)
      omis = []
    }
    for (const m of ms) {
      if (m.garde) {
        vider()
        out.push(m.texte)
        gardees += montrees(m)
      } else omis.push(m)
    }
    vider()
    texte = out.join('\n')
  }
  const note =
    `[Sortie raccourcie par Lumen pour toi : ${lignes.length} lignes (${brut.length} caractères), ${gardees} gardées ` +
    `(début, fin, toutes les erreurs et avertissements avec leur contexte ; lignes répétées et barres de progression repliées).` +
    `${o.aide ? ` ${o.aide}` : ''}]`
  return { texte: `${texte}\n${note}`, raccourci: true, ...base }
}

/** Ce que l'interface affiche : la sortie nettoyée, au plus MAX_AFFICHAGE caractères du début et la fin. */
export function pourAffichage(nette: string): string {
  const s = nette.replace(/\s+$/, '')
  if (s.length <= MAX_AFFICHAGE + FIN_AFFICHEE) return s
  return `${s.slice(0, MAX_AFFICHAGE)}\n… (${s.length - MAX_AFFICHAGE - FIN_AFFICHEE} caractères non affichés) …\n${s.slice(-FIN_AFFICHEE)}`
}

/** Comment lire la sortie complète enregistrée dans `fichier` (ou, à défaut, relancer la commande avec un filtre). */
export function aideSortie(o: { fichier?: string | null; outil: 'read_file' | 'lab_read_file'; lab?: string; shell: 'posix' | 'powershell' }): string {
  const lab = o.lab ? `lab « ${o.lab} », ` : ''
  if (o.fichier)
    return (
      `Sortie complète (lignes numérotées comme ci-dessus) : ${o.fichier} — lis un passage avec ${o.outil} (${lab}path, start_line, end_line)` +
      (o.shell === 'powershell' ? ` ou cherche avec « Select-String -Path '${o.fichier}' -Pattern motif »` : ` ou cherche avec « grep -n motif ${o.fichier} »`) +
      '.'
    )
  return o.shell === 'powershell'
    ? 'Pour voir un passage, relance la commande avec « | Select-String motif » ou « | Select-Object -Skip 99 -First 100 ».'
    : "Pour voir un passage, relance la commande avec « | grep -n motif », « | sed -n '100,200p' » ou « | tail -n 100 »."
}

/**
 * Résultat d'une commande pour l'outil : `output` pour le modèle (raccourci au-delà de BUDGET_SORTIE, la sortie complète
 * enregistrée par `enregistrer` si possible), `complet` pour l'interface (la sortie nettoyée, comme avant), seulement
 * s'il diffère. `pied` : ce qui suit la sortie (code de sortie, état de l'écran…), gardé tel quel.
 */
export async function sortiePourOutil(
  brut: string,
  o: {
    pied?: string
    vide?: string
    enregistrer?: (texte: string) => Promise<string | null>
    outil: 'read_file' | 'lab_read_file'
    lab?: string
    shell: 'posix' | 'powershell'
    /** Remplace l'aide par défaut quand rien n'est enregistré (android_adb : filtres de logcat). */
    aide?: string
  },
): Promise<{ output: string; complet?: string }> {
  const net = nettoyerSortie(brut).trim()
  const pied = o.pied ?? ''
  if (!net) return { output: (o.vide ?? '(aucune sortie)') + pied }
  if (net.length <= BUDGET_SORTIE) return { output: net + pied }
  const fichier = o.enregistrer ? await o.enregistrer(net).catch(() => null) : null
  const aide = !fichier && o.aide ? o.aide : aideSortie({ fichier, outil: o.outil, lab: o.lab, shell: o.shell })
  const c = compacterSortie(net, { aide })
  return { output: c.texte + pied, complet: pourAffichage(net) + (fichier ? `\n[Sortie complète enregistrée : ${fichier}]` : '') + pied }
}

/**
 * Texte d'un processus : le début (jusqu'à `tete` caractères), puis la fin (les `queue` derniers) ; le milieu d'une
 * sortie énorme est perdu, signalé. Avant, seul le début était gardé : la fin (l'erreur finale) disparaissait.
 */
export function collecteur(tete = 1_000_000, queue = 200_000) {
  let debut = ''
  let fin = ''
  let perdus = 0
  const rogner = (garde: number) => {
    if (fin.length > garde) {
      perdus += fin.length - garde
      fin = fin.slice(-garde)
    }
  }
  return {
    ajouter(s: string) {
      if (debut.length < tete) {
        const place = tete - debut.length
        debut += s.slice(0, place)
        s = s.slice(place)
      }
      if (!s) return
      fin += s
      if (fin.length > queue * 2) rogner(queue)
    },
    texte(): string {
      rogner(queue)
      return perdus ? `${debut}\n[… ${perdus} caractères non conservés par Lumen …]\n${fin}` : debut + fin
    },
  }
}
