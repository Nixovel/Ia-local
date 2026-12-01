// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Pièces jointes d'un message, préparées pour le modèle :
 *  - documents (PDF, texte, Markdown, CSV, JSON) : leur texte, extrait dans l'appli (pdf.ts pour les PDF), joint à la
 *    demande, coupé selon la place du modèle (un modèle du téléphone a 4 096 jetons en tout) ;
 *  - images : ce que l'appli en voit (regard.ts) : texte lu (Vision sur l'iPhone ; sur Android, le modèle de
 *    l'ordinateur qui voit, s'il est relié), formes nettes et couleurs. Pour un modèle qui ne voit pas, c'est sa seule
 *    vue de l'image ; pour un modèle qui voit, le comptage exact des formes s'ajoute à l'image.
 */
import { lirePdf } from './pdf'
import { comptageFormes, decrireImage, type LigneLue } from './regard'

export type Document = { nom: string; texte: string; pages?: number }
export const TYPES_DOCUMENTS = '.pdf,.txt,.md,.csv,.json,.tsv,.log,application/pdf,text/*'

/** Le texte d'un fichier joint ; erreur si son type n'est pas pris en charge. */
export async function lireDocument(f: File): Promise<Document> {
  if (f.size > 40 * 2 ** 20) throw new Error(`« ${f.name} » est trop gros (40 Mo au plus).`)
  const octets = new Uint8Array(await f.arrayBuffer())
  if (/\.pdf$/i.test(f.name) || f.type === 'application/pdf') {
    const { pages, chiffre } = await lirePdf(octets)
    const texte = pages
      .map((p, i) => (pages.length > 1 ? `— page ${i + 1} —\n${p}` : p))
      .join('\n\n')
      .trim()
    if (!pages.some((p) => p.trim()))
      return {
        nom: f.name,
        pages: pages.length,
        texte: chiffre ? '[PDF protégé par un mot de passe : son texte ne peut pas être lu.]' : '[PDF sans texte : ce sont des images (document scanné). Joignez plutôt une photo de la page.]',
      }
    return { nom: f.name, pages: pages.length, texte }
  }
  if (/\.(txt|md|csv|tsv|json|log)$/i.test(f.name) || f.type.startsWith('text/') || f.type === 'application/json')
    return { nom: f.name, texte: new TextDecoder('utf-8').decode(octets) }
  throw new Error(`« ${f.name} » : seuls les PDF et les fichiers texte (.txt, .md, .csv, .json) se lisent.`)
}

/** Les documents d'un message, tels que le modèle les lit, dans `budget` caractères au plus en tout. */
export function texteDocuments(docs: Document[], budget: number): string {
  const part = Math.max(800, Math.floor(budget / Math.max(1, docs.length)))
  return docs
    .map((d) => {
      const coupe = d.texte.length > part
      const t = coupe ? d.texte.slice(0, part) : d.texte
      return `[Document joint « ${d.nom} »${d.pages ? ` (${d.pages} page${d.pages > 1 ? 's' : ''})` : ''}, texte extrait par l'appli]\n${t}${coupe ? `\n[… suite coupée : ${Math.round(d.texte.length / 1000)} 000 caractères en tout, trop long pour ce modèle]` : ''}`
    })
    .join('\n\n')
}

/** Les pixels d'une image (JPEG en base64), réduite à 480 px au plus sur le grand côté. */
async function pixels(b64: string): Promise<{ px: Uint8ClampedArray; largeur: number; hauteur: number }> {
  const img = new Image()
  img.src = `data:image/jpeg;base64,${b64}`
  await img.decode()
  const k = Math.min(1, 480 / Math.max(img.naturalWidth, img.naturalHeight))
  const largeur = Math.max(1, Math.round(img.naturalWidth * k))
  const hauteur = Math.max(1, Math.round(img.naturalHeight * k))
  const c = document.createElement('canvas')
  c.width = largeur
  c.height = hauteur
  const g = c.getContext('2d', { willReadFrequently: true })!
  g.drawImage(img, 0, 0, largeur, hauteur)
  return { px: g.getImageData(0, 0, largeur, hauteur).data, largeur, hauteur }
}

/** Ce que l'appli voit d'une image. lireTexte : lecture du texte (positions en fractions de l'image), ou un texte
 *  libre (lu par un autre modèle) ; null : indisponible. */
export async function regarderImage(
  b64: string,
  numero: number,
  lireTexte: (b64: string) => Promise<LigneLue[] | string | null>,
): Promise<{ description: string; comptage: string }> {
  const [{ px, largeur, hauteur }, lu] = await Promise.all([pixels(b64), lireTexte(b64).catch(() => null)])
  const lignes = Array.isArray(lu) ? lu : []
  return {
    description: decrireImage(px, largeur, hauteur, lignes, numero, typeof lu === 'string' ? lu : ''),
    comptage: comptageFormes(px, largeur, hauteur, lignes),
  }
}
