// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Ce que demande le message : agir sur l'ordinateur (mode Agent) ou chercher sur Internet (Web).
// Sert à activer ces modes tout seuls à l'envoi (au clavier comme à la voix) et à les allumer pendant la saisie.

// « ouvre / lance / ferme … », « crée un dossier », « mets de la musique », « fais une capture d'écran »…
const ACTION =
  /(?:^|[^\p{L}])(?:ouvr\w*|lance[rsz]?|ferme[rsz]?|quitte[rsz]?|d[ée]marre[rsz]?|ex[ée]cute[rsz]?|installe[rsz]?|d[ée]sinstalle[rsz]?|supprime[rsz]?|d[ée]place[rsz]?|renomme[rsz]?|copie[rsz]?\s+(?:le|les|ce)\s+fichier|range[rsz]?\s+(?:mes|le|les)|cr[ée]+e?r?\s+(?:un|le|des|une)\s+(?:dossier|fichier|projet)|travaille[rsz]?\s+dans|mets?\s+(?:de\s+la\s+|la\s+)?musique|capture\s+d['’]?[ée]cran|liste[rsz]?\s+(?:les\s+)?(?:fichiers|dossiers))(?=$|[^\p{L}])/iu

// « cherche / recherche », météo, actualité, prix, horaires, résultats sportifs, « sur internet »… ; une adresse
// (https://…, www.…), « page web », « regarde ce site » : l'IA peut alors lire ou VOIR la page (web_fetch, web_view)
const WEB =
  /(?:^|[^\p{L}])(?:https?:\/\/\S+|www\.[\p{L}\d-]+\.\S+|pages?\s+(?:web|internet)|sites?\s+(?:web|internet)|(?:regarde|consulte|visite)[rsz]?\s+(?:la\s+page|le\s+site|cette\s+page|ce\s+site)|cherche[rsz]?|recherche[rsz]?|trouve[rsz]?[- ]moi|google|sur\s+(?:internet|le\s+web|le\s+net)|en\s+ligne|m[ée]t[ée]o|quel\s+temps|temp[ée]rature|pr[ée]visions?|actu(?:alit[ée]s?)?|news|derni[èe]res?\s+(?:nouvelles|infos)|aujourd['’]hui|cette\s+semaine|ce\s+week-?end|prix\s+(?:de|du|des)|combien\s+co[ûu]te|cours\s+(?:de|du)\s+(?:la\s+)?(?:bourse|bitcoin|l['’]action)|horaires?|score|r[ée]sultats?\s+(?:du|des|de\s+la)|qui\s+a\s+gagn[ée]|quand\s+sort|sortie\s+(?:de|du)|derni[èe]re\s+version)(?=$|[^\p{L}])/iu

// « teste ce programme », « compile », « dans le labo », « sous Windows / Linux / Android », « .exe / .apk »…
const LAB =
  /(?:^|[^\p{L}])(?:labos?|laboratoire|bac\s+à\s+sable|sandbox|machine\s+virtuelle|[ée]mulateur|t[ée]l[ée]phone\s+virtuel|compile[rsz]?|compilation|d[ée]bogue[rsz]?|teste[rsz]?\s+(?:ce|cette|mon|ma|mes|le|la|les|un|une|l['’])\s*(?:code|programme|script|appli\w*|logiciel|projet|site|jeu|fonction|exe|apk|outil|bot)|ex[ée]cute[rsz]?\s+(?:ce|cette|mon|ma|le|la|un|une)\s+(?:code|programme|script|fichier|fonction)|(?:sous|sur|dans|pour)\s+(?:un\s+)?(?:linux|windows|ubuntu|android)|appli(?:cation)?\s+android|\S+\.(?:exe|apk|msi)|apk)(?=$|[^\p{L}])/iu

// VPN : « lance / arrête le VPN », « change de pays », « mets-moi en Allemagne », « nouvelle adresse IP »…
const VPN =
  /(?:^|[^\p{L}])(?:vpn|(?:change[rsz]?|modifie[rsz]?)\s+(?:de\s+|ma\s+|mon\s+|l['’]\s*)?(?:pays|localisation|position|adresse\s+ip|ip)|nouvelle\s+(?:adresse\s+)?ip|(?:mets?|passe[rsz]?|place[rsz]?)[- ]moi\s+(?:en|au|aux)\s+(?!forme|place|courant|relief|avant|attente|ordre|t[êe]te|plus)\p{L}{3,}|masque[rsz]?\s+(?:mon|ma)\s+(?:adresse|ip|position|localisation))(?=$|[^\p{L}])/iu

// « crée / fabrique / ajoute un outil », « ajoute-le à ta boîte », « boîte à outils »…
const TOOLMAKE =
  /(?:^|[^\p{L}])(?:(?:cr[ée]+e?r?|fabriqu\w+|ajoute[rsz]?|bricole[rsz]?|enregistre[rsz]?)\s+(?:(?:un|des|toi|moi|le|les|ton|ta|nouvel\w*)\s+)*outils?|bo[iî]te\s+à\s+outils?)(?=$|[^\p{L}])/iu

// « sur mon Mac », « mon ordinateur », « dans le Finder »… : l'utilisateur parle de SON ordinateur, pas du labo
const HOST =
  /(?:^|[^\p{L}])(?:(?:mon|ce|le)\s+(?:mac|macbook|imac|ordi|ordinateur|pc)|macos|finder|sur\s+le\s+mac)(?=$|[^\p{L}])/iu

// Ce qu'on lui interdit n'est pas une demande : « n'exécute plus de commande », « lance pas le VPN », « sans rien installer »
// allumaient le mode Agent (2026-12-12), avec « Tout autoriser » resté actif. Seulement un ordre adressé à l'IA (début de
// phrase, après une ponctuation, « et », « tu »…) : « Safari ne démarre pas » reste un problème à régler sur l'ordinateur.
const DEBUT_ORDRE = String.raw`(^|[.,;:!?()«»"\n–—]\s*|(?:^|[^\p{L}])(?:et|mais|puis|surtout|alors|donc|stp|svp|tu|vous)\s+)`
const PRONOMS = String.raw`(?:(?:me|te|se|le|la|les|lui|leur|y|en)\s+|[mtsl]['’]\s*)*`
const ET_LE_VPN = String.raw`(?:\s+(?:le|la|mon|ton|de|du)?\s*vpn)?(?=$|[^\p{L}])`
const INTERDITS = [
  // D'abord les infinitifs : « ne pas lancer », « sans ouvrir », « sans rien installer »
  new RegExp(`(^|[^\\p{L}])(?:ne\\s+(?:pas|plus|jamais|rien)|sans(?:\\s+rien)?)\\s+${PRONOMS}\\p{L}+(?:er|ir|re)${ET_LE_VPN}`, 'giu'),
  // « n'exécute plus », « ne le lance surtout pas », et à l'oral « lance pas », « ouvre rien »
  new RegExp(`${DEBUT_ORDRE}(?:ne\\s+|n['’]\\s*)${PRONOMS}\\p{L}+\\s+(?:surtout\\s+)?(?:pas|plus|jamais|rien|aucune?)${ET_LE_VPN}`, 'giu'),
  new RegExp(`${DEBUT_ORDRE}${PRONOMS}\\p{L}+\\s+(?:surtout\\s+)?(?:pas|jamais|rien)${ET_LE_VPN}`, 'giu'),
]
/** Le texte sans les ordres négatifs (« n'oublie pas de lancer… » : seul « n'oublie pas » part, l'ordre reste). */
const sansInterdits = (text: string) => INTERDITS.reduce((t, re) => t.replace(re, '$1 '), text)

const veutAction = (t: string) => ACTION.test(t) || VPN.test(t) || TOOLMAKE.test(t)
export const wantsAction = (text: string) => veutAction(sansInterdits(text))

/**
 * Mode Agent (ordinateur de l'utilisateur) voulu ? Quand il regarde l'écran d'un labo avec le Labo activé, « ouvre /
 * lance… » vise ce labo (sauf s'il parle de son Mac) ; le VPN et la boîte à outils restent sur l'ordinateur.
 */
export const wantsHostAction = (text: string, watchingLab: boolean) => {
  if (!watchingLab) return wantsAction(text)
  const t = sansInterdits(text)
  return VPN.test(t) || TOOLMAKE.test(t) || (ACTION.test(t) && HOST.test(t))
}
export const wantsWeb = (text: string) => WEB.test(text)
export const wantsLab = (text: string) => LAB.test(text)

// « t'en es où ? », « tu fais quoi ? », « ça avance ? », « c'est fini ? » : l'utilisateur veut une réponse, pas une action
const UPDATE =
  /(?:^|[^\p{L}])(?:o[uù]\s+(?:tu\s+)?en\s+es|(?:t['’]?|tu)\s*en\s+es\s+o[uù]|o[uù]\s+[çc]a\s+en\s+est|tu\s+fais\s+quoi|que\s+fais[- ]tu|qu['’]est[- ]ce\s+que\s+tu\s+fais|[çc]a\s+(?:avance|donne\s+quoi)|avancement|(?:c['’]est|t['’]as|tu\s+as)\s+(?:fini|termin[ée])|r[ée]sume|r[ée]capitule|explique)(?=$|[^\p{L}])/iu
// « continue », « reprends », « vas-y » : il veut que le travail reprenne
const GO_ON = /(?:^|[^\p{L}])(?:continue[rsz]?|reprends?|poursui[st]|vas[- ]?y|recommence[rsz]?|refai[st])(?=$|[^\p{L}])/iu

/** Une question (où en est la tâche, pourquoi…) sans demande d'action ni de reprise : elle appelle d'abord une réponse. */
export const asksForUpdate = (text: string) =>
  (text.includes('?') || UPDATE.test(text)) && !GO_ON.test(text) && !wantsAction(text) && !wantsLab(text) && !wantsWeb(text)

// ---------- Calculs, maths, dates et données : l'outil « Calculer » (run_python) s'active tout seul ----------
// Le texte est d'abord normalisé (minuscules, accents retirés, apostrophes droites) : les motifs s'écrivent sans accents.
// Les blocs de code ``` sont retirés avant de chercher des opérations : « x = 3 * 4 » dans un code à expliquer n'est pas
// une demande de calcul. Ces motifs servent aussi au niveau de réflexion automatique (lib/reflexion.ts).

/** Minuscules, sans accents ni ligatures, apostrophes simplifiées. */
export const normaliser = (s: string) =>
  s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[’‘`´]/g, "'").replace(/œ/g, 'oe').replace(/æ/g, 'ae')

/** Le texte sans ses blocs de code (```…```, même non refermé). */
export const sansCode = (s: string) => s.replace(/```[\s\S]*?(?:```|$)/g, ' ')

/** Motif de mots entiers sur du texte normalisé (lettres et chiffres comptent comme des lettres de mot). */
export const mots = (corps: string | string[]) =>
  new RegExp(`(?:^|[^\\p{L}\\d])(?:${Array.isArray(corps) ? corps.join('|') : corps})(?=$|[^\\p{L}\\d])`, 'u')

// Opérations entre deux nombres : « 347 × 892 », « 2^100 », « 3**4 ». « - », « / », « x » et « : » sont ambigus
// (dates, années, résolutions d'écran, heures) : ils ne comptent qu'avec un signe de calcul dans la phrase.
const OP_FORT = /\d\s*(?:\*\*|[+*×÷^])\s*\(?\s*-?\d/u
const OP_FAIBLE = /\d\s*[-/x:]\s*\(?\s*\d/u
const OP_MOTS =
  /\d\s+(?:fois|multiplie par|divise par|plus|moins|puissance|times|multiplied by|divided by|minus|plus|to the power of|modulo|mod)\s+-?\d/u
const INDICE_CALCUL = mots(["combien", 'font', 'fait', 'vaut', 'valent', 'egale?', 'resultat', "what(?:'s| is)", 'how much', 'equals?'])
/** Opération chiffrée (« 347 × 892 », « 15 times 23 », « 12 / 4 = ? ») : les blocs de code doivent déjà être retirés. */
export const operationChiffree = (t: string) =>
  OP_FORT.test(t) || OP_MOTS.test(t) || (OP_FAIBLE.test(t) && (INDICE_CALCUL.test(t) || t.includes('=')))

const CALCUL = mots([
  'calcul(?!atrice)\\w*', 'recalcul\\w*', 'compute[sd]?', 'computing', 'calculat(?:e[sd]?|ing|ions?)',
  'equations?', 'inequations?', 'integrales?', 'integrals?', 'derivees?', 'deriver', 'derivatives?', 'primitives? (?:de|d\')',
  "limites? (?:quand|en l'infini|en [+-]|d(?:e|'une) (?:la )?(?:fonction|suite))", 'factorielles?', 'factorials?', 'pgcd', 'ppcm', 'gcd', 'lcm',
  'modulo', 'nombres? premiers?', 'prime numbers?', 'racines? (?:carrees?|cubiques?|de \\d)', 'square roots?', 'logarithmes?', 'exponentielles?',
  'probabilites?', 'probabilit(?:y|ies)', 'combinatoires?', 'denombre\\w*', 'pourcentages?', 'percent(?:age)?s?', 'interets? composes?',
  'compound interest', "taux d'(?:interet|evolution)", 'moyennes? (?:de|des|du|ponderee|geometrique|harmonique)', 'average of', 'medianes?',
  'medians?', 'ecarts?[- ]types?', 'standard deviation', 'variances?', 'statistiques?', 'statistics?', 'regression lineaire', 'linear regression',
  'correlations?', 'matrices?', 'vecteurs?', 'vectors?', 'trigonometr\\w*', 'cosinus', "sinus (?:de|d'|du)", 'theoremes?', 'theorems?',
  'maths?', 'mathematiques?', 'mathematics?', 'algebre', 'algebra', 'arithmetique', 'somme (?:de|des|du)', 'sum of',
  'produit (?:scalaire|vectoriel|en croix)', 'divisibles?', 'diviseurs?', 'pythagore', 'hypotenuse', 'regle de trois', 'imc', 'bmi',
  'indice de masse corporelle', 'body mass index', '\\d+ (?:est|is)(?:-il)? (?:un nombre |a )?(?:premier|prime)',
])
// Géométrie chiffrée : « l'aire d'un cercle de rayon 3 », pas « le périmètre du projet »
const GEOMETRIE = mots(['aire', 'perimetre', 'volume', 'surface', 'diagonale', 'rayon', 'diametre', 'circonference', 'area', 'perimeter', 'radius'])
// Pourcentage appliqué : « 15 % de 2 340 », « 17% of 4,560 »
const POURCENT = /\d\s?%\s*(?:de|d'|du|des|of|sur)(?![\p{L}])/u
// Dates et durées : « combien de jours entre… », « quel jour de la semaine… », « quel âge aura… »
const DUREE = mots("combien (?:de|d') ?(?:jours|semaines|mois|annees|ans|heures|minutes|secondes)|how many (?:days|weeks|months|years|hours|minutes|seconds)")
const REPERE_DUREE = mots(['entre', 'avant', 'apres', 'depuis', "jusqu'?(?:a|au|en)?", 'separent', 'reste-t-il', 'il reste', 'until', 'before', 'after', 'since', 'between', 'left'])
const DATES = mots([
  'quel jour (?:de la semaine|etait|sera|serons|serait|tombe|tombait|tombera|on sera|on etait)',
  "quelle date (?:sera|serons|etait|tombe|tombera|tombait|dans|il y a)", 'quel age (?:aura|avait|a|aurait|aurai)',
  'what day of the week', 'days? between', 'jours? (?:entre|separent)', 'how old will',
  'quelle heure (?:sera|serait|etait)', 'what time will it be',
])
// Conversions d'unités chiffrées, posées en question : « 72 °F en Celsius ? », « 5 miles en km »
const CONVERSION =
  /\d\s*(?:°\s*[cf]|degres?|km\/h|mph|km|kg|lbs?|livres?|miles?|pieds?|feet|foot|pouces?|inch(?:es)?|litres?|gallons?|onces?|oz|m2|m²|m3|cm|mm|kcal|calories?|euros?|dollars?|\$|€|£)(?![\p{L}]).*(?:^|[^\p{L}])(?:en|in|to|vers)(?![\p{L}])/u
const QUESTION_CONVERSION = /\?|convert|combien|equiva|ca fait|how many|how much|what is|=/u
const CONVERTIR = mots('convert\\w*|conversion')
// Compter des lettres, des mots, des façons… : « combien de r dans strawberry », « how many r's »
const COMPTAGE = mots([
  "combien (?:de |d')(?:lettres?|mots?|fois|caracteres?|syllabes?|voyelles?|consonnes?|chiffres?|occurrences?|carres?|triangles?|rectangles?|cercles?|cubes?|segments?|facons?|manieres?|combinaisons?|possibilites?|chemins?|solutions?|diviseurs?|zeros?|anagrammes?|tirages?|nombres?|entiers?)",
  'combien de\\s+(?:la lettre\\s+)?["\'«]?\\s?[a-z]\\s?["\'»]?\\s+(?:dans|y a|il y)',
  'compte[rsz]?\\s+(?:le nombre|les|combien|chaque|toutes?|tous)', "nombre (?:de|d') ?(?:lettres|mots|caracteres|voyelles|consonnes|syllabes|occurrences)",
  "how many (?:times|letters?|words?|characters?|vowels?|consonants?|syllables?|digits?|ways|combinations|squares|triangles|[a-z](?:'?s)?)",
  'count (?:the|how|all|every|each)', 'number of (?:letters|words|characters|vowels|ways|occurrences)',
])
// Problème chiffré : au moins deux nombres et une question de calcul (« combien m'en reste-t-il ? », « quelle distance… »)
const QUESTION_CHIFFREE = mots([
  'combien', 'reste-t-il', 'en reste', 'how many', 'how much', 'how long', 'how far', 'what is the total',
  "quel(?:le)?s? (?:est|sont|sera|seront|serait) (?:la |le |l'|les )?(?:distance|vitesse|duree|surface|aire|volume|quantite|somme|total|valeur|moyenne|prix total|reste|resultat|benefice|cout total|part)",
  'quelle (?:distance|vitesse|duree|somme|part|quantite)', 'partage\\w*', 'repartir|repartis|repartition', 'au prorata',
])
const MOTS_NOMBRES =
  /(?:^|[^\p{L}])(?:deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|quinze|vingt|trente|cent|mille|moitie|tiers|quart|double|triple|two|three|four|five|seven|eight|nine|ten|twelve|twenty|hundred|thousand|half|third|quarter|twice)(?=$|[^\p{L}])/gu
/** Nombres écrits en chiffres ou en lettres (« un » et « une », articles, ne comptent pas). */
export const nombresDans = (t: string) => (t.match(/\d+(?:[.,]\d+)*/g)?.length ?? 0) + (t.match(MOTS_NOMBRES)?.length ?? 0)
// Comparer des nombres : « le plus grand : 9.11 ou 9.9 ? » (« 2^100 ou 10^30 » est déjà une opération)
const COMPARAISON = mots(['plus grand', 'plus petit', 'plus eleve', 'superieure?', 'inferieure?', 'bigger', 'larger', 'greater', 'smaller'])
// Données : tableaux de chiffres, CSV, statistiques
const DONNEES = mots(['donnees chiffrees', 'tableau de (?:chiffres|valeurs|donnees|nombres)', 'csv', 'tsv', 'tableur', 'jeu de donnees', 'dataset', 'series? de (?:nombres|valeurs|mesures)'])
const FICHIER_DONNEES = /\.(?:csv|tsv|json|xlsx?|ods|dat)$/i

/**
 * La demande contient un calcul, des maths, des dates à calculer, un comptage ou des données ? Rend la raison (affichée,
 * et reprise par le niveau de réflexion), ou null. `fichiers` : noms des pièces jointes (un .csv compte comme données).
 */
export function calcReason(text: string, fichiers: string[] = []): string | null {
  const t = normaliser(sansCode(text))
  if (!t.trim() && !fichiers.length) return null
  const n = nombresDans(t)
  if (operationChiffree(t)) return 'calcul'
  if (DATES.test(t) || (DUREE.test(t) && (/\d/.test(t) || REPERE_DUREE.test(t)))) return 'dates'
  if (COMPTAGE.test(t)) return 'comptage'
  if (POURCENT.test(t) || CALCUL.test(t)) return 'calcul'
  if (n >= 2 && /\d/.test(t) && COMPARAISON.test(t)) return 'comparaison de nombres'
  if (n >= 2 && QUESTION_CHIFFREE.test(t)) return 'problème chiffré'
  if ((CONVERSION.test(t) && QUESTION_CONVERSION.test(t)) || (CONVERTIR.test(t) && /\d/.test(t))) return 'conversion'
  if (GEOMETRIE.test(t) && /\d/.test(t) && QUESTION_CONVERSION.test(t)) return 'calcul'
  if (DONNEES.test(t) || fichiers.some((f) => FICHIER_DONNEES.test(f))) return 'données'
  return null
}

/** L'outil « Calculer » (Python isolé) servirait-il ? Calcul, maths, dates, comptage ou données. */
export const wantsCalc = (text: string, fichiers: string[] = []) => calcReason(text, fichiers) !== null
