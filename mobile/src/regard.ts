// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Ce que l'appli voit d'une image, pour un modèle qui ne voit pas (les modèles du téléphone) : une description en
 * texte jointe à la demande.
 *  - texte lu dans l'image (lecture du système : Vision sur l'iPhone ; lignes reçues du module natif), remis en
 *    lignes comme sur l'image (un libellé et son prix sur la même ligne, colonnes dans l'ordre) ;
 *  - formes nettes (aplats de couleur) : comptées par couleur et par sorte (disque, carré, rectangle, triangle,
 *    étoile, octogone), avec leur place de gauche à droite ; couleurs principales et couleur du fond.
 * Calcul en pur TypeScript sur les pixels RVBA (canvas dans l'appli, décodeur PNG dans le banc) : rien à télécharger.
 * Une photo (dégradés, ombres) donne peu de formes nettes : la description le dit, sans rien inventer.
 */

export type LigneLue = { texte: string; x: number; y: number; w?: number; h: number }
export type Forme = { couleur: string; sorte: string; x: number; y: number; aire: number; largeur: number; hauteur: number; bas: number; gauche: number; droite: number }

// ---------- couleurs

/** Nom français d'une couleur (teinte, saturation, luminosité) */
export function nomCouleur(r: number, g: number, b: number): string {
  const max = Math.max(r, g, b) / 255
  const min = Math.min(r, g, b) / 255
  const l = (max + min) / 2
  const d = max - min
  if (l < 0.13) return 'noir'
  if (l > 0.93 && d < 0.12) return 'blanc'
  const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1))
  if (s < 0.2 || d < 0.08) return l > 0.75 ? 'blanc' : l < 0.3 ? 'noir' : 'gris'
  const rr = r / 255
  const gg = g / 255
  const bb = b / 255
  let h = 0
  if (max === rr) h = ((gg - bb) / d) % 6
  else if (max === gg) h = (bb - rr) / d + 2
  else h = (rr - gg) / d + 4
  h = (h * 60 + 360) % 360
  if ((h < 15 || h >= 345) && l < 0.35) return 'marron'
  if (h < 15 || h >= 345) return 'rouge'
  if (h < 40) return l < 0.4 ? 'marron' : 'orange'
  if (h < 68) return l > 0.85 ? 'crème' : 'jaune'
  if (h < 165) return 'vert'
  if (h < 255) return 'bleu'
  if (h < 290) return 'violet'
  return 'rose'
}

const PLURIEL: Record<string, string> = { cercle: 'cercles', disque: 'disques', carré: 'carrés', rectangle: 'rectangles', triangle: 'triangles', étoile: 'étoiles', octogone: 'octogones', forme: 'formes' }
const FEMININ = new Set(['étoile', 'forme'])
const accord = (couleur: string, sorte: string, n: number) => {
  const f = FEMININ.has(sorte)
  let c = couleur
  if (f && c === 'vert') c = 'verte'
  else if (f && c === 'gris') c = 'grise'
  else if (f && c === 'blanc') c = 'blanche'
  else if (f && c === 'violet') c = 'violette'
  if (n > 1 && !/[sx]$/.test(c) && c !== 'orange' && c !== 'marron' && c !== 'crème') c += 's'
  // « flèche vers la gauche » : « 1 flèche blanche vers la gauche »
  const fleche = /^flèche (.+)$/.exec(sorte)
  if (fleche) return `${n} ${n > 1 ? 'flèches' : 'flèche'} ${c.replace(/^blanc(s?)$/, 'blanche$1').replace(/^vert(s?)$/, 'verte$1').replace(/^gris$/, 'grise').replace(/^violet(s?)$/, 'violette$1')} ${fleche[1]}`
  return `${n} ${n > 1 ? PLURIEL[sorte] ?? sorte : sorte} ${c}`
}

// ---------- formes nettes

/** Une flèche : sa tête est la colonne (ou la ligne) la plus haute, nettement plus que la tige, dans un tiers du bord.
 *  Rend « flèche vers la gauche » (droite, haut, bas), ou null. */
function sensDeFleche(pts: [number, number][], x0: number, y0: number, lw: number, lh: number): string | null {
  const essai = (long: number, travers: number, position: (p: [number, number]) => number, debut: string, fin: string) => {
    if (long < 8) return null
    const profil = new Array(long).fill(0)
    for (const p of pts) profil[position(p)]++
    const tri = [...profil].sort((a, b) => a - b)
    const mediane = tri[Math.floor(long / 2)]
    const iMax = profil.indexOf(Math.max(...profil))
    if (profil[iMax] < 1.6 * mediane || profil[iMax] < travers * 0.6) return null
    // la base de la tête est du côté où la flèche pointe
    if (iMax < long * 0.45) return `flèche vers la ${debut}`
    if (iMax > long * 0.55) return `flèche vers la ${fin}`
    return null
  }
  return lw >= lh
    ? essai(lw, lh, (p) => p[0] - x0, 'gauche', 'droite')
    : (essai(lh, lw, (p) => p[1] - y0, 'haut', 'bas')?.replace('la haut', 'le haut').replace('la bas', 'le bas') ?? null)
}

/** Enveloppe convexe (chaîne monotone) : aire */
function aireEnveloppe(points: [number, number][]): number {
  if (points.length < 3) return 0
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const croix = (o: [number, number], a: [number, number], b: [number, number]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const bas: [number, number][] = []
  for (const q of p) {
    while (bas.length >= 2 && croix(bas[bas.length - 2], bas[bas.length - 1], q) <= 0) bas.pop()
    bas.push(q)
  }
  const haut: [number, number][] = []
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i]
    while (haut.length >= 2 && croix(haut[haut.length - 2], haut[haut.length - 1], q) <= 0) haut.pop()
    haut.push(q)
  }
  const e = [...bas.slice(0, -1), ...haut.slice(0, -1)]
  let a = 0
  for (let i = 0; i < e.length; i++) {
    const [x1, y1] = e[i]
    const [x2, y2] = e[(i + 1) % e.length]
    a += x1 * y2 - x2 * y1
  }
  return Math.abs(a) / 2
}

/** Aplats de couleur assez grands (au moins 0,4 % de l'image), hors zones de texte lu et hors fond. */
export function formesNettes(px: ArrayLike<number>, largeur: number, hauteur: number, texte: LigneLue[] = []): { fond: string; formes: Forme[]; couleurs: [string, number][] } {
  // image réduite (240 px au plus sur le grand côté), une couleur nommée par point
  const k = Math.max(1, Math.ceil(Math.max(largeur, hauteur) / 240))
  const W = Math.floor(largeur / k)
  const H = Math.floor(hauteur / k)
  const noms: string[] = new Array(W * H)
  const compte = new Map<string, number>()
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = ((y * k + (k >> 1)) * largeur + x * k + (k >> 1)) * 4
      const n = px[i + 3] < 128 ? 'blanc' : nomCouleur(px[i], px[i + 1], px[i + 2])
      noms[y * W + x] = n
      compte.set(n, (compte.get(n) ?? 0) + 1)
    }
  // fond : la couleur la plus fréquente sur le bord
  const bord = new Map<string, number>()
  for (let x = 0; x < W; x++) for (const y of [0, H - 1]) bord.set(noms[y * W + x], (bord.get(noms[y * W + x]) ?? 0) + 1)
  for (let y = 0; y < H; y++) for (const x of [0, W - 1]) bord.set(noms[y * W + x], (bord.get(noms[y * W + x]) ?? 0) + 1)
  const fond = [...bord].sort((a, b) => b[1] - a[1])[0][0]
  // composantes de même couleur (4-voisinage)
  const vu = new Uint8Array(W * H)
  const formes: Forme[] = []
  const min = Math.max(12, Math.round(W * H * 0.004))
  const dansTexte = (cx: number, cy: number) =>
    texte.some((l) => cx >= l.x - 0.01 && cx <= l.x + (l.w ?? 1) + 0.01 && cy >= l.y - 0.01 && cy <= l.y + l.h + 0.01)
  for (let depart = 0; depart < W * H; depart++) {
    if (vu[depart] || noms[depart] === fond) continue
    const c = noms[depart]
    const pile = [depart]
    vu[depart] = 1
    const pts: [number, number][] = []
    let x0 = W
    let x1 = 0
    let y0 = H
    let y1 = 0
    while (pile.length) {
      const p = pile.pop()!
      const x = p % W
      const y = (p - x) / W
      pts.push([x, y])
      if (x < x0) x0 = x
      if (x > x1) x1 = x
      if (y < y0) y0 = y
      if (y > y1) y1 = y
      for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, y > 0 ? p - W : -1, y < H - 1 ? p + W : -1])
        if (q >= 0 && !vu[q] && noms[q] === c) {
          vu[q] = 1
          pile.push(q)
        }
    }
    if (pts.length < min) continue
    const lw = x1 - x0 + 1
    const lh = y1 - y0 + 1
    const cx = (x0 + lw / 2) / W
    const cy = (y0 + lh / 2) / H
    // lettres d'un texte lu : pas des formes ; cadre qui touche le bord : un fond de zone, pas une forme
    if (dansTexte(cx, cy) && pts.length < W * H * 0.05) continue
    if (x0 === 0 && y0 === 0 && x1 === W - 1 && y1 === H - 1) continue
    const remplissage = pts.length / (lw * lh)
    const enveloppe = aireEnveloppe(pts)
    const solidite = enveloppe > 0 ? pts.length / enveloppe : 1
    const rapport = lw / lh
    const carreish = rapport > 0.85 && rapport < 1.18
    let sorte = 'forme'
    if (remplissage > 0.9) sorte = carreish ? 'carré' : 'rectangle'
    else if (solidite < 0.8 && remplissage > 0.3 && remplissage < 0.6 && carreish) sorte = 'étoile'
    else if (solidite > 0.85 && remplissage >= 0.73 && remplissage < 0.805 && carreish) sorte = 'cercle'
    else if (solidite > 0.85 && remplissage >= 0.805 && remplissage <= 0.9 && carreish) sorte = 'octogone'
    else if (solidite > 0.85 && remplissage >= 0.4 && remplissage < 0.62) sorte = 'triangle'
    if (sorte === 'forme' && solidite > 0.55 && solidite < 0.9) sorte = sensDeFleche(pts, x0, y0, lw, lh) ?? 'forme'
    formes.push({ couleur: c, sorte, x: cx, y: cy, aire: pts.length / (W * H), largeur: lw / W, hauteur: lh / H, bas: (y1 + 1) / H, gauche: x0 / W, droite: (x1 + 1) / W })
  }
  const total = W * H
  const couleurs = [...compte].sort((a, b) => b[1] - a[1]).filter(([, v]) => v / total >= 0.03).map(([c, v]) => [c, Math.round((100 * v) / total)] as [string, number])
  return { fond, formes, couleurs }
}

// ---------- texte lu, remis en lignes

/** Les morceaux lus sur une même ligne de l'image, réunis de gauche à droite (« Café moulu      5,49 ») */
export function lignesDeTexte(lignes: LigneLue[]): string[] {
  const tri = [...lignes].sort((a, b) => a.y + a.h / 2 - (b.y + b.h / 2))
  const rangs: LigneLue[][] = []
  for (const l of tri) {
    const r = rangs[rangs.length - 1]
    const centre = l.y + l.h / 2
    if (r && Math.abs(r[0].y + r[0].h / 2 - centre) < Math.min(r[0].h, l.h) * 0.6) r.push(l)
    else rangs.push([l])
  }
  return rangs.map((r) => r.sort((a, b) => a.x - b.x).map((l) => l.texte.trim()).join('   '))
}

const place = (x: number) => (x < 0.36 ? 'à gauche' : x > 0.64 ? 'à droite' : 'au milieu')
const hauteurDe = (y: number) => (y < 0.36 ? 'en haut' : y > 0.64 ? 'en bas' : 'au centre')

/** Description de l'image pour le modèle (texte lu, formes nettes, couleurs). */
export function decrireImage(px: ArrayLike<number>, largeur: number, hauteur: number, texte: LigneLue[] = [], numero = 1, texteLibre = ''): string {
  const { fond, formes, couleurs } = formesNettes(px, largeur, hauteur, texte)
  const parties: string[] = [`[Image ${numero}, décrite par l'appli : réponds d'après cette description, sans inventer ce qu'elle ne dit pas]`]
  const lu = lignesDeTexte(texte)
  if (lu.length) parties.push(`Texte écrit sur l'image, ligne par ligne :\n${lu.map((l) => `  ${l}`).join('\n')}`)
  else if (texteLibre.trim()) parties.push(`Texte écrit sur l'image (lu par le modèle de l'ordinateur) :\n${texteLibre.trim()}`)
  else parties.push("Aucun texte lisible sur l'image (ou lecture du texte indisponible sur ce téléphone).")
  if (formes.length) {
    const groupes = new Map<string, number>()
    for (const f of formes) groupes.set(`${f.couleur}|${f.sorte}`, (groupes.get(`${f.couleur}|${f.sorte}`) ?? 0) + 1)
    const liste = [...groupes].map(([g, n]) => accord(g.split('|')[0], g.split('|')[1], n))
    parties.push(
      `Formes nettes : ${liste.join(', ')}${groupes.size > 1 ? ` (${formes.length} formes en tout)` : ''} ; fond ${fond}.${[...groupes.keys()].some((g) => g.endsWith('|cercle')) ? ' Les cercles sont pleins : des ronds, des points.' : ''}`,
    )
    if (formes.length <= 4) {
      const ordre = [...formes].sort((a, b) => a.x - b.x)
      parties.push(`De gauche à droite : ${ordre.map((f) => `${f.sorte} ${f.couleur} (${place(f.x)}, ${hauteurDe(f.y)})`).join(' ; ')}.`)
    }
    // diagramme en barres : au moins 3 rectangles de même couleur, posés sur la même ligne
    const parCouleur = new Map<string, Forme[]>()
    for (const f of formes) if (f.sorte === 'rectangle' || f.sorte === 'carré') parCouleur.set(f.couleur, [...(parCouleur.get(f.couleur) ?? []), f])
    for (const [couleur, barres] of parCouleur) {
      if (barres.length < 3) continue
      const bas = barres.map((b) => b.bas).sort((a, b) => a - b)[Math.floor(barres.length / 2)]
      const posees = barres.filter((b) => Math.abs(b.bas - bas) < 0.03).sort((a, b) => a.x - b.x)
      if (posees.length < 3) continue
      const max = Math.max(...posees.map((b) => b.hauteur))
      const etiquettes = (b: Forme) =>
        texte
          .filter((l) => {
            const centre = l.x + (l.w ?? 0) / 2
            // un titre large n'est pas l'étiquette d'une barre
            return (l.w ?? 0) <= 2.5 * (b.droite - b.gauche) && centre >= b.gauche - 0.01 && centre <= b.droite + 0.01
          })
          .sort((a, b2) => a.y - b2.y)
          .map((l) => l.texte.trim())
      parties.push(
        `Diagramme en barres (${couleur}), de gauche à droite : ${posees
          .map((b, i) => `barre ${i + 1}${etiquettes(b).length ? ` [${etiquettes(b).join(' ; ')}]` : ''} hauteur ${Math.round((100 * b.hauteur) / max)} %`)
          .join(' ; ')}.`,
      )
    }
  } else if (!lu.length && !texteLibre.trim()) parties.push(`Pas de forme nette (photo ou dessin sans aplats) ; fond ${fond}.`)
  // les couleurs, quand l'image n'est pas qu'un texte (elles égareraient une traduction ou une lecture)
  if (formes.length || (!lu.length && !texteLibre.trim())) parties.push(`Couleurs principales : ${couleurs.map(([c, p]) => `${c} ${p} %`).join(', ')}.`)
  return parties.join('\n')
}

/** Pour un modèle qui voit : le seul comptage des formes nettes (les modèles de vision comptent mal) ; '' sans forme. */
export function comptageFormes(px: ArrayLike<number>, largeur: number, hauteur: number, texte: LigneLue[] = []): string {
  const { formes } = formesNettes(px, largeur, hauteur, texte)
  if (!formes.length) return ''
  const groupes = new Map<string, number>()
  for (const f of formes) groupes.set(`${f.couleur}|${f.sorte}`, (groupes.get(`${f.couleur}|${f.sorte}`) ?? 0) + 1)
  return `Formes nettes comptées par l'appli (comptage exact) : ${[...groupes].map(([g, n]) => accord(g.split('|')[0], g.split('|')[1], n)).join(', ')}.`
}

const NOMBRES_MOTS: Record<string, number> = { un: 1, une: 1, deux: 2, trois: 3, quatre: 4, cinq: 5, six: 6, sept: 7, huit: 8, neuf: 9, dix: 10, onze: 11, douze: 12 }
const mot = (m: string) => new RegExp(`(?<![\\p{L}])(${m})(?![\\p{L}])`, 'iu')
const SYNONYMES: Record<string, RegExp> = {
  cercle: mot('cercles?|ronds?|points?|disques?|boules?|pastilles?'),
  carré: mot('carr[ée]s?'),
  rectangle: mot('rectangles?|barres?'),
  triangle: mot('triangles?'),
  étoile: mot('[ée]toiles?'),
  octogone: mot('octogones?'),
}
const sansAccents = (t: string) => t.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase()

/** Les comptes d'une description de l'appli (« 3 cercles rouges, 2 carrés bleus ») */
export function comptesDe(description: string): { n: number; sorte: string; couleur: string }[] {
  const ligne = (/Formes nettes[^:]*: ([^\n;(]+)/.exec(description)?.[1] ?? '').trim()
  return [...ligne.matchAll(/(\d+) ([\p{L}]+) ([\p{L} ]+?)(?=,|$)/gu)].map((m) => ({ n: Number(m[1]), sorte: m[2].replace(/s$/, ''), couleur: m[3].trim() }))
}

/** Une relance si la réponse donne un autre compte que celui de l'appli pour les formes demandées (« combien de
 *  cercles rouges ? ») ; null sinon. descriptions : ce que l'appli a vu des images jointes. */
export function controleComptage(demande: string, texte: string, descriptions: string): string | null {
  if (!/\bcombien\b/i.test(demande) || !descriptions) return null
  const comptes = comptesDe(descriptions)
  if (!comptes.length) return null
  const q = sansAccents(demande)
  const voulus = comptes.filter((c) => {
    const motif = SYNONYMES[c.sorte]
    if (!motif?.test(demande)) return false
    const memeSorte = comptes.filter((x) => x.sorte === c.sorte)
    return memeSorte.length === 1 || q.includes(sansAccents(c.couleur).slice(0, 4))
  })
  if (!voulus.length) return null
  const nombres = [...sansAccents(texte).matchAll(/\b(\d+|un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze)\b/g)].map((m) => NOMBRES_MOTS[m[1]] ?? Number(m[1]))
  const manquants = voulus.filter((c) => !nombres.includes(c.n))
  if (!manquants.length) return null
  return `Ta réponse ne correspond pas au comptage exact de l'appli : ${comptes.map((c) => `${c.n} ${PLURIEL[c.sorte] && c.n > 1 ? PLURIEL[c.sorte] : c.sorte} ${c.couleur}`).join(', ')}. Réponds en reprenant ces nombres, simplement.`
}
