// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Estimation du nombre de jetons d'un texte, partagée par chat.ts (mémoire du modèle) et lib/memoire.ts (taille du bloc
// « mémoire de l'utilisateur »). Sans dépendance : importable aussi par les scripts d'essai sous Node.

/**
 * Jetons estimés d'un texte. Un chiffre ou un retour à la ligne coûte ~1 jeton (Qwen découpe les nombres chiffre par
 * chiffre), un symbole ~2/3, le reste ~1/3,5. Mesuré le 2026-11-24 sur le tokeniseur de Qwen : sortie de `seq` 100 %, texte et code
 * 111–121 %, sortie de `ls -la` 85 % — alors que « 3 caractères par jeton » ne comptait que 33 % d'une sortie chiffrée.
 */
export function tokensOf(s: string): number {
  let digits = 0
  let newlines = 0
  let symbols = 0
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i)
    if (c >= 48 && c <= 57) digits++
    else if (c === 10) newlines++
    else if (c < 128 && c !== 32 && !((c | 32) >= 97 && (c | 32) <= 122)) symbols++
  }
  return digits + newlines + symbols / 1.5 + (s.length - digits - newlines - symbols) / 3.5
}
