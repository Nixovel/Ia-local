// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Modèles du téléphone qu'on peut télécharger dans l'appli : ceux qui ont passé les bancs du moteur de poche
 * (docs/ia-sur-telephone.md, § 11). Chaque fichier est figé : dépôt Hugging Face, révision, taille et SHA-256 vérifiés
 * à la fin du téléchargement (les mêmes octets que ceux mesurés). memoire : mémoire du téléphone conseillée, en Go.
 */
export type ModeleCatalogue = {
  nom: string
  depot: string
  revision: string
  fichier: string
  octets: number
  sha256: string
  memoire: number
  note: string
  deconseille?: boolean
}

export const CATALOGUE: ModeleCatalogue[] = [
  {
    nom: 'Qwen3.5 0.8B débridé',
    depot: 'mradermacher/Huihui-Qwen3.5-0.8B-abliterated-GGUF',
    revision: 'a8afb4737641a05ee0d02b0cef43ac3b6404db28',
    fichier: 'Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf',
    octets: 527503840,
    sha256: '411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0',
    memoire: 2,
    note: 'Le plus léger, très rapide : actions du quotidien sûres avec les aides de l’appli.',
  },
  {
    nom: 'Qwen3.5 2B débridé',
    depot: 'mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF',
    revision: '7f5aee7d2dc4df18bd67eab85ea81e0bc2e98a2c',
    fichier: 'Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf',
    octets: 1270809024,
    sha256: 'aa25eea787afe56a097268f7ed3460cb623e1901d2e89cd2b654cabb42f80636',
    memoire: 4,
    note: 'Bon équilibre pour un téléphone de 4 Go.',
  },
  {
    nom: 'Qwen3.5 4B débridé',
    depot: 'mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF',
    revision: '9d3aebb998fcf084086a3d1c60c31035fcfbf8e1',
    fichier: 'Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf',
    octets: 2707514688,
    sha256: '423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c',
    memoire: 6,
    note: 'Le meilleur rapport pour 6 à 8 Go : raisonne mieux, lit bien les images décrites.',
  },
  {
    nom: 'Qwen3.5 9B débridé',
    depot: 'mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF',
    revision: '419ca34f424adbd9276c09e0271cb6b718e8da1d',
    fichier: 'Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf',
    octets: 5627045248,
    sha256: 'ea1858ef4dc4b648b8dbb44612962a0333e945060dd0545ac0f28d7c4416e4b3',
    memoire: 12,
    note: 'Plus savant, plus lent : pour les téléphones de 12 Go et plus.',
  },
  {
    nom: 'Gemma 4 12B débridé',
    depot: 'HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced',
    revision: 'ae8045ac2bd216293ca49a3065da2c942dde4b68',
    fichier: 'Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf',
    octets: 7381381760,
    sha256: '59656d7494d6376ca97e9e20b64ea2e16cd97f12ec6d47bfccba91cb785b5134',
    memoire: 12,
    note: 'Dense : ses poids sont lus sur le stockage, réponses lentes ; 12 Go et plus.',
  },
  {
    nom: 'Gemma 4 26B-A4B débridé',
    depot: 'HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP',
    revision: 'f9093662a2e7ae0503f637088bc96f77a1a70c83',
    fichier: 'Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf',
    octets: 16796015520,
    sha256: '3c13133469e431312fffb8b1d9c85ae42199e6bb5746ea1da84e8ddf2097d73c',
    memoire: 6,
    note: 'Le plus fort testé (10/10) : ses experts restent sur le stockage. Il faut 17 Go de place libre.',
  },
  {
    nom: 'Qwen3 30B-A3B',
    depot: 'Qwen/Qwen3-30B-A3B-GGUF',
    revision: 'e4d4bafdfb96a411a163846265362aceb0b9c63a',
    fichier: 'Qwen3-30B-A3B-Q4_K_M.gguf',
    octets: 18556685824,
    sha256: '0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5',
    memoire: 8,
    note: 'Modèle d’origine (non débridé), experts sur le stockage ; 19 Go de place libre.',
  },
  {
    nom: 'Qwen3-MoE 6×0,6B débridé',
    depot: 'mradermacher/Qwen3-MOE-6x0.6B-3.6B-Writing-On-Fire-Uncensored-GGUF',
    revision: '9290441757458060b6bf8687e6d04317ef07e740',
    fichier: 'Qwen3-MOE-6x0.6B-3.6B-Writing-On-Fire-Uncensored.Q4_K_M.gguf',
    octets: 1197347232,
    sha256: 'fc78dff5d4f342fde314e308663b3eeb414e5976f4fa277c78c3987b49b2985c',
    memoire: 4,
    note: 'Écriture créative ; n’appelle pas les outils (rappels, SMS…) : déconseillé pour l’assistant.',
    deconseille: true,
  },
]

export const urlDe = (m: ModeleCatalogue) => `https://huggingface.co/${m.depot}/resolve/${m.revision}/${m.fichier}`

/** Le modèle conseillé pour un téléphone de `totale` octets : le plus capable qui y tient (hors déconseillés) */
export function conseille(totale: number): ModeleCatalogue | null {
  const go = totale / 2 ** 30
  const ordre = ['Qwen3.5 0.8B débridé', 'Qwen3.5 2B débridé', 'Qwen3.5 4B débridé', 'Qwen3.5 9B débridé']
  let choix: ModeleCatalogue | null = null
  for (const nom of ordre) {
    const m = CATALOGUE.find((x) => x.nom === nom)!
    if (go + 0.6 >= m.memoire) choix = m
  }
  return choix
}
