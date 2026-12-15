// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outils de fichiers économes en jetons, partagés par l'ordinateur (agent/fichiers.ts), les labos Docker (agent/lab.ts)
 * et Windows complet (agent/winvm.ts) :
 *  - edit_file / lab_edit_file : remplacer un passage exact au lieu de retaper tout le fichier (à ≈ 9 jetons/s en
 *    écriture, une ligne corrigée dans un fichier de 400 lignes coûtait ≈ 4 000 jetons, soit ≈ 7 min, avec des fautes
 *    de recopie possibles) ;
 *  - read_file / lab_read_file : une plage de lignes, ≈ 400 lignes ou 30 Ko au plus par défaut, avec la suite indiquée.
 *
 * Fins de ligne : le passage cherché trouve « \n » comme « \r\n » ; le texte remplacé prend la fin de ligne du fichier
 * (le pont tourne aussi sous Windows). Espaces en fin de ligne : ignorés seulement si la correspondance reste unique.
 * Aucune dépendance (Buffer est celui de Node) : testé par scripts/test-outils.mjs.
 */

// ---------- Texte d'un fichier : encodage gardé tel quel ----------
export type Encodage = 'utf8' | 'utf16le'
export type TexteDecode = { texte: string; encodage: Encodage }

/**
 * Texte d'un fichier, ou null s'il n'est pas du texte qu'on sait réécrire à l'identique : binaire (octet nul), ou
 * octets qui ne sont pas de l'UTF-8 valide (Latin-1…). L'UTF-8 avec BOM garde son BOM (caractère U+FEFF en tête).
 */
export function decoderTexte(buf: Buffer): TexteDecode | null {
  if (buf.length >= 2 && buf[0] === 0xff && buf[1] === 0xfe) return { texte: buf.subarray(2).toString('utf16le'), encodage: 'utf16le' }
  if (buf.includes(0)) return null
  const texte = buf.toString('utf8')
  if (!Buffer.from(texte, 'utf8').equals(buf)) return null
  return { texte, encodage: 'utf8' }
}

export function encoderTexte(t: TexteDecode): Buffer {
  return t.encodage === 'utf16le' ? Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(t.texte, 'utf16le')]) : Buffer.from(t.texte, 'utf8')
}

// ---------- Remplacer un passage ----------
const echapper = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const versLF = (s: string) => s.replace(/\r\n?/g, '\n')
const sauts = (s: string) => (s.match(/\n/g) ?? []).length

/**
 * Normalise les signes que les modèles recopient souvent autrement que le fichier, chacun en UN caractère (la longueur
 * est gardée, donc les index d'une version normalisée tombent sur les mêmes positions que le texte d'origine) :
 * guillemets typographiques → ' ou ", tirets Unicode → -, espaces insécables ou fins → espace ordinaire. Ni les « »,
 * ni l'accent grave `, ne sont touchés (caractères à part entière dans du code).
 */
const SIGNES: [RegExp, string][] = [
  [/[‘’‚′‵]/g, "'"],
  [/[“”„″]/g, '"'],
  [/[‐‑‒–—―−]/g, '-'],
  [/[      ]/g, ' '],
]
function normaliser(s: string): string {
  let r = s
  for (const [re, c] of SIGNES) r = r.replace(re, c)
  return r
}

/** Numéro de ligne (à partir de 1) d'une position du texte : recherche dichotomique dans les débuts de ligne. */
function numeroteur(t: string): (pos: number) => number {
  const nl: number[] = []
  for (let i = t.indexOf('\n'); i >= 0; i = t.indexOf('\n', i + 1)) nl.push(i)
  return (pos) => {
    let lo = 0
    let hi = nl.length
    while (lo < hi) {
      const m = (lo + hi) >> 1
      if (nl[m] < pos) lo = m + 1
      else hi = m
    }
    return lo + 1
  }
}

/** Fin de ligne la plus fréquente du fichier. */
export function finDeLigne(t: string): '\n' | '\r\n' {
  const crlf = (t.match(/\r\n/g) ?? []).length
  return crlf > sauts(t) - crlf ? '\r\n' : '\n'
}

export type Edition =
  | {
      ok: true
      contenu: string
      remplacements: number
      /** Lignes (à partir de 1) du nouveau texte, dans le fichier modifié : [début, fin] de chaque remplacement. */
      plages: [number, number][]
      /** Non vide si le passage n'a été trouvé qu'en tolérant une différence : le texte de cette différence (espaces de fin, guillemets/tirets/espaces spéciaux). */
      tolerance: string
    }
  | { ok: false; erreur: string }

/** Expression qui trouve `ancien` avec n'importe quelle fin de ligne ; `souple` : espaces en fin de ligne ignorés. */
function motif(ancien: string, souple: boolean): RegExp {
  const parts = ancien.split('\n').map((l) => echapper(souple ? l.replace(/[ \t]+$/, '') : l))
  return new RegExp(parts.join(souple ? '[ \\t]*\\r?\\n' : '\\r?\\n'), 'g')
}

/** Débuts de toutes les occurrences, même chevauchantes (« aa » est deux fois dans « aaa » : pas unique). */
function positions(texte: string, re: RegExp, max = 1000): number[] {
  const out: number[] = []
  re.lastIndex = 0
  for (let m = re.exec(texte); m && out.length < max; m = re.exec(texte)) {
    out.push(m.index)
    re.lastIndex = m.index + 1
  }
  return out
}

/**
 * Remplace `ancien` par `nouveau` dans `texte`. `ancien` doit être unique, sauf si `tout` (toutes les occurrences).
 * En cas d'échec, l'erreur dit pourquoi et montre les lignes les plus proches (avec leur numéro), pour que le modèle
 * recopie le passage exact au lieu de deviner.
 */
export function appliquerEdition(texte: string, ancienBrut: string, nouveauBrut: string, tout = false, ecrire = 'write_file'): Edition {
  const ancien = versLF(ancienBrut)
  const nouveau = versLF(nouveauBrut)
  if (!ancien) return { ok: false, erreur: `old_string est vide : pour créer un fichier ou le réécrire en entier, utilise ${ecrire}.` }
  if (ancien === nouveau) return { ok: false, erreur: 'old_string et new_string sont identiques : rien à changer.' }
  const ancienUtile = ancien.replace(/[ \t]+$/gm, '').trim()
  // Essais du plus strict au plus tolérant ; une tolérance ne sert que si rien de plus strict ne correspond, et
  // seulement si le passage reste UNIQUE. Les index d'une version normalisée (guillemets/tirets/espaces) tombent sur
  // les mêmes positions que le texte d'origine (chaque remplacement est un caractère pour un caractère).
  const na = normaliser(ancien)
  const nt = normaliser(texte)
  const essais: { source: string; re: RegExp; tol: string; unique: boolean }[] = [{ source: texte, re: motif(ancien, false), tol: '', unique: false }]
  if (ancienUtile) {
    essais.push({ source: texte, re: motif(ancien, true), tol: 'les espaces en fin de ligne', unique: true })
    if (na !== ancien || nt !== texte) {
      essais.push({ source: nt, re: motif(na, false), tol: 'les guillemets, tirets ou espaces spéciaux', unique: true })
      essais.push({ source: nt, re: motif(na, true), tol: 'les guillemets, tirets ou espaces spéciaux', unique: true })
    }
  }
  let source = texte
  let re = essais[0].re
  let pos: number[] = []
  let tolerance = ''
  for (const e of essais) {
    const p = positions(e.source, e.re, e.unique ? 2 : 1000)
    if (!p.length || (e.unique && p.length !== 1)) continue
    source = e.source
    re = e.re
    pos = p
    tolerance = e.tol
    break
  }
  if (!pos.length) return { ok: false, erreur: introuvable(texte, ancien) }
  const ligneDe = numeroteur(texte)
  if (pos.length > 1 && !tout) {
    const lignes = [...new Set(pos.map(ligneDe))]
    return {
      ok: false,
      erreur:
        `old_string apparaît ${pos.length} fois (ligne${lignes.length > 1 ? 's' : ''} ${lignes.slice(0, 12).join(', ')}${lignes.length > 12 ? ', …' : ''}) : ` +
        'ajoute des lignes voisines à old_string (et à new_string) pour ne viser que le bon passage, ou mets replace_all à true pour les remplacer toutes.',
    }
  }
  const fdlFichier = finDeLigne(texte)
  // Le texte remplacé prend la fin de ligne du passage trouvé (sinon celle du fichier)
  const remplacement = (trouve: string) => {
    const fdl = trouve.includes('\r\n') ? '\r\n' : trouve.includes('\n') ? '\n' : fdlFichier
    return fdl === '\n' ? nouveau : nouveau.replace(/\n/g, fdl)
  }
  const plages: [number, number][] = []
  let decalage = 0
  let contenu = ''
  let fin = 0
  re.lastIndex = 0
  // On itère sur la version qui a trouvé (`source`), mais on découpe le texte d'origine (index identiques) : le fichier
  // garde ses vrais caractères, seul le passage visé est remplacé.
  for (const m of source.matchAll(re)) {
    const i = m.index ?? 0
    const trouve = texte.slice(i, i + m[0].length)
    const r = remplacement(trouve)
    contenu += texte.slice(fin, i) + r
    fin = i + m[0].length
    const debut = ligneDe(i) + decalage
    plages.push([debut, Math.max(debut, debut + sauts(r) - (r.endsWith('\n') ? 1 : 0))])
    decalage += sauts(r) - sauts(trouve)
  }
  contenu += texte.slice(fin)
  return { ok: true, contenu, remplacements: plages.length, plages, tolerance }
}

// ---------- Passage introuvable : les lignes les plus proches ----------
/** Ressemblance de deux lignes (Dice sur les paires de caractères, espaces de bord ignorés), de 0 à 1. */
function ressemblance(a: string, b: string): number {
  const x = a.trim()
  const y = b.trim()
  if (x === y) return 1
  if (x.length < 2 || y.length < 2) return 0
  const paires = new Map<string, number>()
  for (let i = 0; i < x.length - 1; i++) {
    const p = x.slice(i, i + 2)
    paires.set(p, (paires.get(p) ?? 0) + 1)
  }
  let communes = 0
  for (let i = 0; i < y.length - 1; i++) {
    const p = y.slice(i, i + 2)
    const n = paires.get(p) ?? 0
    if (n > 0) {
      communes++
      paires.set(p, n - 1)
    }
  }
  return (2 * communes) / (x.length - 1 + (y.length - 1))
}

/** Lignes numérotées (« 41│ … »), pour les messages d'erreur et le résultat d'une modification. */
export function numeroter(lignes: string[], premiere: number): string {
  const l = String(premiere + lignes.length - 1).length
  return lignes.map((t, i) => `${String(premiere + i).padStart(l)}│ ${t.length > 300 ? `${t.slice(0, 300)} […]` : t}`).join('\n')
}

function introuvable(texte: string, ancien: string): string {
  const lignes = versLF(texte).split('\n')
  const cherche = ancien.split('\n')
  // Fenêtre de la taille du passage (30 lignes au plus pour la comparaison), placée d'après ses lignes les plus
  // parlantes (la première et la plus longue) : on ne compare en entier que les 20 meilleures places de chacune
  const utiles = cherche.slice(0, 30).map((l, i) => ({ l, i })).filter((x) => x.l.trim().length >= 2)
  let meilleur = { score: 0, debut: 0 }
  if (utiles.length) {
    const longue = utiles.reduce((a, b) => (b.l.trim().length > a.l.trim().length ? b : a))
    const places = new Set<number>()
    for (const u of new Set([utiles[0], longue])) {
      const notes = lignes.map((l, k) => [ressemblance(u.l, l), k] as const).filter(([s]) => s > 0.2)
      notes.sort((x, y) => y[0] - x[0])
      for (const [, k] of notes.slice(0, 20)) if (k - u.i >= 0) places.add(k - u.i)
    }
    for (const d of places) {
      let s = 0
      for (const u of utiles) s += ressemblance(u.l, lignes[d + u.i] ?? '')
      s /= utiles.length
      if (s > meilleur.score) meilleur = { score: s, debut: d }
    }
  }
  const raisons: string[] = []
  // Numéros de ligne recopiés depuis un affichage (« 41│ », « 41: », « 41| »)
  if (cherche.filter((l) => l.trim()).every((l) => /^\s*\d+\s*[│|:→]/.test(l)))
    raisons.push('old_string commence par des numéros de ligne : retire-les, ils ne sont pas dans le fichier')
  // Indentation différente (tabulations / espaces, niveau)
  const sansIndent = (s: string) => versLF(s).split('\n').map((l) => l.trim()).join('\n')
  if (!raisons.length && sansIndent(texte).includes(sansIndent(ancien)))
    raisons.push("le texte existe mais l'indentation diffère (espaces, tabulations ou niveau) : recopie-la exactement")
  // Échappements recopiés (« \\n », « \" ») au lieu des vrais caractères
  if (!raisons.length && /\\[n"t]/.test(ancien)) {
    const vrai = ancien.replace(/\\n/g, '\n').replace(/\\t/g, '\t').replace(/\\"/g, '"')
    if (versLF(texte).includes(vrai)) raisons.push('old_string contient des échappements (« \\n », « \\" ») : écris les vrais caractères')
  }
  let msg = 'Passage introuvable : old_string doit reprendre le texte exact du fichier (espaces, indentation, guillemets compris).'
  if (raisons.length) msg += ` Cause probable : ${raisons.join(' ; ')}.`
  if (meilleur.score >= 0.35) {
    const n = Math.min(Math.max(cherche.length, 1), 8)
    const de = Math.max(0, meilleur.debut - (cherche.length <= 2 ? 1 : 0))
    const a = Math.min(lignes.length, de + n + (cherche.length <= 2 ? 1 : 0))
    msg +=
      `\nLignes les plus proches dans le fichier (${de + 1} à ${a}, ressemblance ${Math.round(meilleur.score * 100)} %) :\n${numeroter(lignes.slice(de, a), de + 1)}` +
      `\nRecopie ces lignes à l'identique dans old_string (sans les numéros), ou relis le passage avec start_line=${de + 1}.`
  } else msg += ` Rien de ressemblant dans le fichier (${lignes.length} lignes) : relis-le (start_line, end_line) avant de réessayer.`
  return msg
}

/** Résumé d'une modification réussie, pour le modèle : où, et les lignes obtenues (avec un peu de contexte). */
export function resumeEdition(chemin: string, e: Extract<Edition, { ok: true }>): string {
  const lignes = versLF(e.contenu).split('\n')
  if (lignes.length > 1 && lignes[lignes.length - 1] === '') lignes.pop()
  const tete = `Modifié : ${chemin} (${e.remplacements} remplacement${e.remplacements > 1 ? 's' : ''}${e.tolerance ? `, trouvé en ignorant ${e.tolerance}` : ''} ; ${lignes.length} lignes au total).`
  if (e.remplacements > 3) return `${tete}\nLignes modifiées : ${e.plages.map(([a]) => a).slice(0, 20).join(', ')}${e.plages.length > 20 ? ', …' : ''}.`
  const extraits = e.plages.map(([a, b]) => {
    const de = Math.max(1, a - 2)
    const fin = Math.min(lignes.length, b + 2)
    // Long passage : son début et sa fin seulement
    if (fin - de + 1 > 16) return `${numeroter(lignes.slice(de - 1, de + 6), de)}\n   […]\n${numeroter(lignes.slice(fin - 6, fin), fin - 5)}`
    return numeroter(lignes.slice(de - 1, fin), de)
  })
  const une = e.plages.length === 1 && e.plages[0][0] === e.plages[0][1]
  return `${tete}\nRésultat (ligne${une ? '' : 's'} ${e.plages.map(([a, b]) => (a === b ? a : `${a}-${b}`)).join(', ')}, avec 2 lignes de contexte) :\n${extraits.join('\n   ⋯\n')}`
}

/** Résultat d'edit_file / lab_edit_file : le texte pour le modèle, et en cas de succès les octets à écrire. */
export type ResultatEdition = { ok: false; output: string } | { ok: true; output: string; octets: Buffer; contenu: string }

/** Taille au-delà de laquelle edit_file refuse (un fichier de données, pas du code). */
export const EDITION_MAX = 8_000_000

/**
 * edit_file sur le contenu d'un fichier (lu par l'appelant : disque, labo Docker, Windows) : paramètres vérifiés,
 * encodage et fins de ligne gardés. `ecrire` : l'outil qui réécrit tout (write_file ou lab_write_file).
 */
export function editerOctets(buf: Buffer, a: Record<string, unknown>, chemin: string, ecrire = 'write_file'): ResultatEdition {
  if (typeof a.old_string !== 'string') return { ok: false, output: 'Paramètre « old_string » manquant : le passage exact à remplacer.' }
  if (typeof a.new_string !== 'string') return { ok: false, output: 'Paramètre « new_string » manquant (chaîne vide pour supprimer le passage).' }
  if (buf.length > EDITION_MAX) return { ok: false, output: `${chemin} est trop gros pour edit_file (${buf.length} octets) : modifie-le avec une commande (sed…).` }
  const dec = decoderTexte(buf)
  if (!dec)
    return { ok: false, output: `${chemin} n'est pas un fichier texte UTF-8 (binaire ou autre encodage) : edit_file ne pourrait pas le réécrire à l'identique. Utilise ${ecrire} ou une commande.` }
  const tout = a.replace_all === true || a.replace_all === 'true'
  const e = appliquerEdition(dec.texte, a.old_string, a.new_string, tout, ecrire)
  if (!e.ok) return { ok: false, output: `${chemin} n'a pas été modifié. ${e.erreur}` }
  return { ok: true, output: resumeEdition(chemin, e), octets: encoderTexte({ texte: e.contenu, encodage: dec.encodage }), contenu: e.contenu }
}

// ---------- Lire une plage de lignes ----------
/** read_file sans plage : ≈ 400 lignes ou 30 Ko au plus. */
export const LIGNES_MAX = 400
export const OCTETS_MAX = 30 * 1024

export type Extrait = { texte: string; total: number; de: number; a: number; coupe: boolean }

const entier = (v: unknown): number | undefined => {
  const n = typeof v === 'string' ? Number(v.trim()) : typeof v === 'number' ? v : NaN
  return Number.isFinite(n) ? Math.trunc(n) : undefined
}

/**
 * Lignes `debut` à `fin` (à partir de 1, incluses) d'un texte, au plus LIGNES_MAX lignes et OCTETS_MAX octets.
 * Sans plage et pour un fichier court : le texte tel quel, sans en-tête (comme avant).
 */
export function extraitLignes(texte: string, debutBrut?: unknown, finBrut?: unknown, chemin = ''): Extrait {
  const lignes = versLF(texte).split('\n')
  if (lignes.length > 1 && lignes[lignes.length - 1] === '') lignes.pop() // fin de fichier
  const total = lignes.length
  const debutDemande = entier(debutBrut)
  const finDemandee = entier(finBrut)
  const plage = debutDemande !== undefined || finDemandee !== undefined
  // Sans plage : le fichier entier s'il dépasse à peine (10 %) les 400 lignes, plutôt qu'une suite de quelques lignes
  if (!plage && total <= LIGNES_MAX * 1.1 && Buffer.byteLength(texte) <= OCTETS_MAX) return { texte, total, de: 1, a: total, coupe: false }
  const de = Math.max(1, debutDemande ?? 1)
  if (de > total) return { texte: `[${chemin || 'Le fichier'} n'a que ${total} ligne${total > 1 ? 's' : ''} : start_line=${de} est au-delà de la fin.]`, total, de, a: de - 1, coupe: false }
  // end_line négatif : compté depuis la fin (-1 = dernière ligne)
  let a = finDemandee === undefined ? total : finDemandee < 0 ? total + finDemandee + 1 : finDemandee
  a = Math.min(total, Math.max(de, a))
  let octets = 0
  let fin = de - 1
  while (fin < a && fin - de + 1 < LIGNES_MAX) {
    const l = Buffer.byteLength(lignes[fin]) + 1
    if (octets + l > OCTETS_MAX && fin >= de) break
    octets += l
    fin++
  }
  const coupe = fin < a
  const corps = lignes.slice(de - 1, fin).map((l) => (l.length > 4000 ? `${l.slice(0, 4000)} [… ${l.length - 4000} caractères sur cette ligne …]` : l))
  const nom = chemin ? `${chemin} : ` : ''
  const entete = `[${nom}lignes ${de} à ${fin} sur ${total}]`
  const suite = coupe
    ? `\n[… lecture arrêtée à ${fin === de - 1 + LIGNES_MAX ? `${LIGNES_MAX} lignes` : `${Math.round(OCTETS_MAX / 1024)} Ko`} : ${a - fin} ligne${a - fin > 1 ? 's' : ''} de plus jusqu'à la ligne ${a}. Suite : start_line=${fin + 1}${a < total || finDemandee !== undefined ? `, end_line=${a}` : ''}.]`
    : fin < total
      ? `\n[${total - fin} ligne${total - fin > 1 ? 's' : ''} après celles-ci (fichier de ${total} lignes).]`
      : ''
  return { texte: `${entete}\n${corps.join('\n')}${suite}`, total, de, a: fin, coupe }
}

/** Ce que read_file montrait avant (et que l'interface affiche encore) : les 200 premiers Ko. */
export const LECTURE_AFFICHEE = 200 * 1024
/** Ce qu'on lit au plus pour une lecture par plage (au-delà : une commande, sed -n ou tail). */
export const LECTURE_MAX = 16 * 1024 * 1024

/**
 * read_file / lab_read_file sur les octets lus (au plus LECTURE_MAX) d'un fichier de `taille` octets : pour le modèle,
 * une plage de lignes (≈ 400 lignes ou 30 Ko par défaut, la suite indiquée) ; pour l'interface (`complet`),
 * l'affichage d'avant (200 Ko) quand le modèle a reçu moins. Un fichier court sans plage : rien ne change.
 */
export function lectureFichier(
  buf: Buffer,
  a: Record<string, unknown>,
  chemin: string,
  o: { taille: number; decoder: (b: Buffer) => string | null; binaire: string },
): { ok: boolean; output: string; complet?: string } {
  const affiche = o.decoder(buf.subarray(0, LECTURE_AFFICHEE))
  if (affiche === null) return { ok: false, output: o.binaire }
  const ancien = affiche + (o.taille > LECTURE_AFFICHEE ? `\n… (fichier tronqué : ${o.taille} octets au total)` : '')
  const texte = buf.length > LECTURE_AFFICHEE ? (o.decoder(buf) ?? affiche) : affiche
  const x = extraitLignes(texte, a.start_line, a.end_line, chemin)
  let output = x.texte
  if (buf.length < o.taille && x.a >= x.total - 1)
    output += `\n[Seuls les ${Math.round(buf.length / 2 ** 20)} premiers Mo du fichier (${o.taille} octets) sont lus ici : pour la suite, utilise une commande (sed -n, tail).]`
  const plage = [a.start_line, a.end_line].some((v) => v !== undefined && v !== null && v !== '')
  return output === ancien || plage ? { ok: true, output } : { ok: true, output, complet: ancien }
}
