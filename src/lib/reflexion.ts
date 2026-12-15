// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Réflexion automatique : Lumen juge lui-même la difficulté de chaque demande, sans appeler de modèle (motifs locaux,
 * français et anglais, quelques microsecondes), et choisit le niveau de réflexion :
 *  - « aucune » : salutation, remerciement, question simple, conversation, commande (« ouvre Safari ») ;
 *  - « rapide » : explication, conseil, rédaction, traduction, petit calcul (« 7 × 8 ») : réflexion courte ;
 *  - « moyenne » : code, image à décrire, document joint, longue demande ;
 *  - « poussée » : calcul, maths, dates à calculer, comptage, logique et énigmes, code complexe ou débogage,
 *    planification, image où il faut compter ou lire, demande explicite (« réfléchis bien », « étape par étape »).
 * Le plus haut niveau trouvé l'emporte. Le choix de l'utilisateur passe avant (niveauSelonMode) : réflexion coupée,
 * « toujours » (au moins moyenne), ou un niveau choisi à la main (rapide, moyenne, poussée). Mesuré : Flash-Next compte
 * faux sans réflexion et juste avec.
 *
 * Ce que le niveau change dans la requête (thinkPour, et la consigne de chat.ts) :
 *  - aucune → think: false ;
 *  - rapide, moyenne, poussée → think: true (moteur de Lumen : « medium » pour les gabarits à niveaux comme Qwen3.8,
 *    voir ollama.ts). Modèles en ligne : « low », « medium » ou « high ».
 *  - rapide : une consigne de brièveté jointe au message de l'utilisateur (NOTE_RAPIDE) ; poussée : une consigne de
 *    vérification (NOTE_POUSSEE). Pas « low » ni « high » pour le moteur local : sur Qwen3.8, ces niveaux ajoutent une
 *    consigne EN TÊTE du prompt ; passer d'un niveau à l'autre ferait relire consignes, outils et historique (35 s
 *    mesurées en mode Agent sur le 27B). La consigne dans le message garde le début du prompt identique.
 *  - un plafond de jetons de réflexion par étape (BUDGET_REFLEXION), tenu par le moteur de Lumen (lumen_reflexion) : au
 *    plafond, il referme lui-même la réflexion et le modèle écrit sa réponse à la suite, avec tout son brouillon en tête.
 *    Sans 25 minutes de réflexion (13 936 jetons de Flash-Next sur un bot Discord, 08/12/2026).
 *
 * Mode Agent et Labo, « comme un humain » (niveauEtape) : la première étape réfléchit selon la difficulté jugée ; les
 * suivantes (après un résultat d'outil) partent d'une réflexion rapide. Le modèle peut demander plus ou moins pour
 * l'étape suivante (« [réflexion : poussée] », demandeDeReflexion) ; Lumen monte d'un cran tout seul après un échec
 * (outil en erreur, test raté, vérification du code qui trouve des erreurs).
 *
 * Aucune dépendance au navigateur : testé par scripts/test-reflexion.mjs.
 */
import { calcReason, mots, nombresDans, normaliser, operationChiffree, sansCode } from './intent'

export type NiveauReflexion = 'aucune' | 'rapide' | 'moyenne' | 'poussee'
/**
 * Réglage de l'utilisateur pour le modèle (store.ThinkMode) : auto, jamais (off), un niveau choisi à la main (rapide,
 * moyenne, poussée), ou « toujours » (on : réglage des premières versions, gardé tel quel : au moins moyenne).
 */
export type ModeReflexion = 'auto' | 'on' | 'off' | 'rapide' | 'moyenne' | 'poussee'
export type Jugement = { niveau: NiveauReflexion; raison: string }

export const NIVEAUX: readonly NiveauReflexion[] = ['aucune', 'rapide', 'moyenne', 'poussee']
const RANG: Record<NiveauReflexion, number> = { aucune: 0, rapide: 1, moyenne: 2, poussee: 3 }
export const plusHaut = (a: NiveauReflexion, b: NiveauReflexion): NiveauReflexion => (RANG[a] >= RANG[b] ? a : b)
export const plusBas = (a: NiveauReflexion, b: NiveauReflexion): NiveauReflexion => (RANG[a] <= RANG[b] ? a : b)
/** Un cran plus haut (poussée reste poussée). */
export const monter = (n: NiveauReflexion, crans = 1): NiveauReflexion => NIVEAUX[Math.min(NIVEAUX.length - 1, RANG[n] + crans)]

/** Libellés de l'interface (puce Réflexion, en-tête de la réflexion d'une réponse). */
export const LIBELLE_NIVEAU: Record<NiveauReflexion, string> = { aucune: 'aucune', rapide: 'rapide', moyenne: 'moyenne', poussee: 'poussée' }

/** Niveau choisi à la main (puce du compositeur, réglages du modèle) : il passe avant le jugement automatique. */
export const estManuel = (mode: ModeReflexion): mode is NiveauReflexion & ModeReflexion => mode === 'rapide' || mode === 'moyenne' || mode === 'poussee'

/** Réglage enregistré → mode : les anciennes versions stockaient un booléen (true = ancien défaut → auto). */
export const modeReflexionDe = (v: unknown): ModeReflexion =>
  v === 'on' || v === 'off' || v === 'auto' || v === 'rapide' || v === 'moyenne' || v === 'poussee' ? v : v === false ? 'off' : 'auto'

// ---------- Signaux de réflexion poussée (en plus des calculs, dates, comptages et données de intent.ts) ----------

// Logique, énigmes, suites, menteurs, sudoku
const LOGIQUE = mots([
  'enigmes?', 'devinettes?', 'casse[- ]tetes?', 'riddles?', 'puzzles?', 'brain ?teasers?', 'paradoxes?', 'syllogismes?', 'sudoku', 'kakuro',
  'logique', 'logic(?:al)?', 'qui (?:ment|mentent|dit la verite|a menti)', 'menteurs?', 'liars?', 'knights? and knaves?', 'chevaliers? et (?:les )?(?:fripons|valets)',
  'suite logique', 'prochain nombre', 'nombre suivant', 'next number', 'what comes next', 'quel nombre (?:suit|vient)', 'deduction', 'deduis', 'en deduire',
  'raisonnement', 'demontre\\w*', 'demonstration', 'prouve[rz]? que', 'prove that', 'proof (?:of|that)', 'preuve (?:que|par)', 'par recurrence',
  "par l'absurde", 'by induction', 'contradiction', 'echecs? (?:et mat|en \\d)', 'mat en \\d', 'tour de hanoi', 'traverser (?:la|une) riviere',
])
// Résoudre : seulement un problème posé (équation, énigme, grille, chiffres), pas « résoudre un conflit au travail »
const RESOUDRE = mots(['resou[dst]\\w*', 'resolu\\w*', 'solve[sd]?', 'solving'])
const OBJET_A_RESOUDRE = mots(['equations?', 'systemes? d\'equations', 'problemes? de (?:maths|logique|geometrie)', 'exercices?', 'grilles?', 'enigmes?', 'for x', 'pour x', 'x'])
// Débogage, erreurs, code qui plante (« ne marche pas » seulement avec du code : « mon wifi ne marche pas » reste moyen)
const DEBOGAGE = mots([
  'debog\\w*', 'debug\\w*', 'bugs?', 'beugue?\\w*', 'plante[nt]?', 'crash\\w*', 'segfault', 'segmentation fault', 'stack ?trace', 'traceback',
  'stack ?overflow', 'core dumped', 'race conditions?', 'conditions? de course', 'fuites? (?:de )?memoire', 'memory leaks?', 'deadlocks?', 'interblocages?',
  '\\w+(?:error|exception)', 'undefined is not', 'null pointer', 'nullpointer\\w*', 'erreur de (?:compilation|segmentation|syntaxe)', 'fix (?:this|my|the) (?:bug|error|code|issue)',
])
const PANNE_CODE = mots(['ne (?:marche|fonctionne|compile|s\'execute|demarre) (?:pas|plus)', "doesn'?t (?:work|compile|run)", 'not working', 'erreur', 'error', 'corrige', 'fix'])
const CONTEXTE_CODE = mots([
  'code', 'script', 'programme', 'fonction', 'function', 'compil\\w*', 'python', 'javascript', 'typescript', 'node(?:\\.js)?', 'react', 'java', 'kotlin',
  'swift', 'rust', 'golang', 'c\\+\\+', 'c#', 'php', 'ruby', 'bash', 'sql', 'api', 'serveur', 'server', 'boucle', 'loop', 'variable', 'classe', 'class',
  'methode', 'method', 'module', 'import', 'npm', 'pip', 'gradle', 'cargo', 'docker', 'requete', 'query', 'regex', 'recursi\\w*', 'thread\\w*', 'async',
])
// Code complexe : algorithme, architecture, optimisation, gros projet complet
const CODE_COMPLEXE = mots([
  'algorithmes?', 'algorithms?', 'complexite (?:algorithmique|en temps|en memoire)', 'time complexity', 'big[- ]?o', 'o\\(n', 'architecture', 'refactor\\w*',
  'concurren\\w+', 'multithread\\w*', 'paralleli\\w+', 'programmation dynamique', 'dynamic programming', 'graphe', 'graph traversal', 'dijkstra', 'a\\*',
  'arbre (?:binaire|rouge|avl|b)', 'binary (?:tree|search)', 'compilateur', 'compiler', 'interpreteur', 'interpreter', 'parseur', 'parser', 'emulateur', 'emulator',
  'optimis\\w* (?:ce|cet|cette|mon|ma|le|la|l\'|un|une) ?(?:algo\\w*|code|fonction|requete|programme|boucle)', 'optimi[sz]e (?:this|my|the)',
  'systeme distribue', 'distributed system', 'cryptograph\\w*', 'chiffrement', 'encryption',
])
const VERBE_CREER = mots([
  'ecri[st]\\w*', 'ecrire', 'cree[rsz]?', 'creer', 'code[rsz]?', 'programme[rsz]?', 'developpe[rsz]?', 'fai[st]', 'faire', 'implemente[rsz]?',
  'construi[st]\\w*', 'build', 'write', 'create', 'make', 'develop', 'implement', 'code up',
])
const GROS_PROJET = mots([
  'jeux?', 'games?', 'applications?', 'applis?', 'apps?', 'sites? (?:web|complets?)', 'websites?', 'serveurs?', 'servers?', 'api(?: rest)?', 'rest api',
  'backend', 'compilateur', 'compiler', 'interpreteur', 'interpreter', 'moteur (?:de|3d|physique)', 'engine', 'emulateur', 'emulator', 'bot', 'chatbot',
  'systeme de', 'plateforme', 'platform', 'extension', 'plugin',
])
const PROJET_SERIEUX = mots([
  'complete?s?', 'full', 'entiere?', 'avec (?:authentification|connexion|base de donnees)', 'jwt', 'oauth', 'base de donnees', 'database', 'postgres\\w*',
  'mysql', 'sqlite', 'mongodb', 'redis', 'react', 'vue', 'angular', 'svelte', 'django', 'flask', 'fastapi', 'express', 'spring', 'pygame', 'unity',
  'godot', 'opengl', 'vulkan', 'websockets?', 'multijoueurs?', 'multiplayer', 'en (?:python|rust|go|c\\+\\+|java|javascript|typescript|kotlin|swift|c#|c)',
  'in (?:python|rust|go|c\\+\\+|java|javascript|typescript|kotlin|swift|c#)',
])
// Planification : voyage, révisions, emploi du temps, stratégie
const PLANIFICATION = mots([
  'planifi\\w*', 'plan (?:detaille|d\'action|de (?:travail|revision|projet|voyage|entrainement|marketing|affaires|financement|bataille|charge))',
  'emploi du temps', 'planning', 'itineraires?', 'itinerary', 'roadmap', 'feuille de route', 'strategies?', 'strategy', 'retro-?planning',
  'organise[rsz]? (?:mon|ma|mes|un|une|le|la|les|notre|nos)', 'programme (?:de|d\') ?(?:entrainement|revision|voyage|musculation)',
  'business plan', 'study plan', 'workout plan', 'schedule', 'plan (?:a|my|the|out)', 'budget (?:mensuel|annuel|previsionnel|pour)',
])
// Demande explicite de soin
const EXPLICITE = mots([
  'etape par etape', 'pas a pas', 'step[- ]by[- ]step', 'reflechi[st]? (?:bien|soigneusement|longuement|serieusement|avant)', 'prends? (?:bien )?ton temps',
  'think (?:carefully|hard|step|it through|before)', 'take your time', 'raisonne[rz]?', 'verifie (?:bien|tes calculs|ta reponse|deux fois)',
  'double[- ]check', 'sois (?:precis|rigoureux|exact)', 'be (?:precise|rigorous|careful)',
])
// Image à lire ou à compter (avec une image jointe)
const LIRE_IMAGE = mots([
  'combien', 'compte\\w*', 'denombre\\w*', 'lis', 'lire', 'lit', 'texte', 'ecrit', 'ecriture', 'transcri\\w*', 'ocr', 'chiffres?', 'nombres?', 'montant',
  'total', 'tableau', 'graphique', 'courbe', 'diagramme', 'schema', 'plan', 'carte', 'heure', 'horloge', 'prix', 'factures?', 'tickets?', 'recus?',
  'formules?', 'equations?', 'exercices?', 'how many', 'count', 'read', 'text', 'transcribe', 'what does (?:it|this) say', 'chart', 'graph', 'table',
  'diagram', 'receipt', 'invoice', 'price', 'numbers?',
])

// ---------- Signaux de réflexion moyenne ----------
const EXPLICATION = mots([
  'expliqu\\w*', 'explication', 'pourquoi', 'comment (?:fonctionne|fonctionnent|marche|marchent|fait-on|on fait|puis-je|peut-on|faut-il|ca marche|\\w+(?:er|ir|re))',
  'quelle?s? (?:est|sont) la difference', 'difference entre', 'differences entre', 'compare[rsz]?', 'comparaison', 'avantages', 'inconvenients', 'pour et contre',
  'analyse[rsz]?', 'resume[rsz]?', 'synthese', 'synthetise\\w*', 'decri[st]\\w*', 'decrire', 'interprete\\w*', 'commente[rsz]?', 'que penses?-tu', 'ton avis',
  'conseil\\w*', 'recommand\\w*', 'quelle est la meilleure', 'quel est le meilleur', 'aide-moi a (?:comprendre|choisir|decider)',
  'par ou commencer', 'que (?:dois-je|faut-il|puis-je) faire', 'que faire', 'quoi faire', 'what should i do', 'where (?:do i|to) start',
  'explain\\w*', 'why', 'how (?:does|do|can|could|should|would|to|is|are (?:\\w+ )?(?:made|built|used))', 'differences? between', 'compare', 'pros and cons',
  'summari[sz]e', 'summary', 'analy[sz]e', 'describe', 'what do you think', 'recommend\\w*', 'advice', 'tips', 'help me (?:understand|choose|decide)',
])
const REDACTION = mots([
  'redige[rsz]?', 'rediger', 'ecri[st]', 'ecris-moi', 'ecrire', 'compose[rsz]?', 'reformule[rsz]?', 'paraphrase\\w*', 'traduis', 'tradui\\w+', 'traduction',
  'corrige[rsz]? (?:ce|cette|mon|ma|mes|le|la|les|l)', 'orthographe', 'grammaire', 'relis', 'relire', 'ameliore[rsz]? (?:ce|cette|mon|ma|le|la)', 'mails?', 'e-?mails?', 'courriels?',
  'lettres? (?:de|a|pour)', 'lettre de motivation', 'cv', 'poemes?', 'poesie', 'haiku', 'histoires?', 'contes?', 'discours', 'articles?', 'dissertations?',
  'essais?', 'slogans?', 'paroles', 'chanson', 'post (?:linkedin|instagram|facebook)', 'tweets?', 'write', 'draft', 'rewrite', 'rephrase', 'translate',
  'essays?', 'poems?', 'stor(?:y|ies)', 'cover letter', 'proofread',
])
const CODE_PETIT = mots([
  'code', 'fonction', 'function', 'script', 'programme', 'regex', 'expression reguliere', 'requete sql', 'sql', 'python', 'javascript', 'typescript', 'java',
  'c\\+\\+', 'rust', 'golang', 'bash', 'shell', 'powershell', 'html', 'css', 'json', 'yaml', 'classe', 'methode', 'boucle', 'one-liner', 'snippet',
  'class', 'method', 'loop', 'array', 'tableau en', 'liste en', 'commande (?:linux|git|terminal)', 'git',
  // Bibliothèques et cadres courants : « un bot discord.js », « une app Flask », « mon composant React »
  'discord(?:\\.py|\\.js)?', 'telegram', 'node(?:\\.?js)?', 'npm', 'pip', 'react', 'vue(?:\\.js)?', 'svelte', 'angular', 'flask', 'django', 'fastapi',
  'express(?:\\.js)?', 'api rest', 'rest api', 'endpoints?', 'package\\.json',
])
// Pure politesse : « merci », « salut », « ok » — même avec un mot comme « explication » (« merci pour l'explication »)
const SOCIAL =
  /^\s*(?:salut|bonjour|bonsoir|coucou|hello|hi|hey|yo|merci|thanks|thank you|thx|ok|okay|d'accord|dac|super|parfait|genial|cool|top|bravo|nickel|excellent|good (?:morning|evening|night)|bonne (?:nuit|journee|soiree)|a plus|au revoir|bye|ca marche|entendu|oui|non|yes|no)(?=$|[^\p{L}])/u

/** Lignes d'un code collé : blocs ``` et lignes qui ressemblent à du code. */
function lignesDeCode(texte: string): number {
  let n = 0
  for (const bloc of texte.match(/```[\s\S]*?(?:```|$)/g) ?? []) n += bloc.split('\n').length - 2
  if (n > 0) return n
  // Code collé sans ``` : lignes finies par ; { } ou qui commencent par def / function / import / #include…
  return texte.split('\n').filter((l) => /(?:[;{}]\s*$|^\s*(?:def |class |function |import |from \S+ import|#include|public |private |const |let |var |fn |func |if \(|for \(|while \())/.test(l)).length
}

/**
 * Niveau de réflexion que mérite une demande, avec sa raison (affichée dans l'interface). `images` / `fichiers` :
 * pièces jointes du message (images ; noms des fichiers texte).
 */
export function niveauReflexion(texte: string, pj: { images?: number; fichiers?: string[] } = {}): Jugement {
  const brut = texte ?? ''
  const t = normaliser(brut)
  const sans = normaliser(sansCode(brut)) // sans les blocs de code (les opérations d'un code ne sont pas des calculs)
  const images = pj.images ?? 0
  const fichiers = pj.fichiers ?? []
  const code = lignesDeCode(brut)
  const vide = !t.trim()
  if (vide && !images && !fichiers.length) return { niveau: 'aucune', raison: 'message vide' }

  // ----- poussée
  const calcul = calcReason(brut, fichiers)
  // « Écris un script qui calcule la moyenne d'une liste » : c'est du code à écrire, pas un calcul à faire (l'outil reste proposé)
  const codeAEcrire = calcul === 'calcul' && !/\d/.test(sans) && VERBE_CREER.test(t) && CODE_PETIT.test(t)
  if (calcul && !codeAEcrire) {
    // « Combien font 2 + 2 ? », « 7 × 8 » : une seule opération sur des chiffres seuls, réflexion moyenne suffit
    const petits = (sans.match(/\d+(?:[.,]\d+)?/g) ?? []).every((x) => /^\d$/.test(x))
    const uneOp = (sans.match(/\d\s*(?:\*\*|[-+*×÷^/x])\s*\d/g) ?? []).length <= 1
    const trivial = calcul === 'calcul' && operationChiffree(sans) && petits && uneOp && nombresDans(sans) <= 2 && !EXPLICITE.test(t)
    if (!trivial) return { niveau: 'poussee', raison: calcul }
  }
  if (images && LIRE_IMAGE.test(t)) return { niveau: 'poussee', raison: "lecture d'image" }
  if (LOGIQUE.test(sans) || (RESOUDRE.test(sans) && (OBJET_A_RESOUDRE.test(sans) || /\d|=/.test(sans)))) return { niveau: 'poussee', raison: 'logique' }
  if (DEBOGAGE.test(t) || (PANNE_CODE.test(t) && (CONTEXTE_CODE.test(t) || code > 0))) return { niveau: 'poussee', raison: 'débogage' }
  if (CODE_COMPLEXE.test(t) || (VERBE_CREER.test(t) && GROS_PROJET.test(t) && PROJET_SERIEUX.test(t)) || code >= 30) return { niveau: 'poussee', raison: 'code complexe' }
  if (PLANIFICATION.test(sans)) return { niveau: 'poussee', raison: 'planification' }
  if (EXPLICITE.test(t)) return { niveau: 'poussee', raison: 'demande de rigueur' }
  if (calcul) return codeAEcrire ? { niveau: 'moyenne', raison: 'code' } : { niveau: 'rapide', raison: 'calcul simple' }

  // ----- aucune : politesse courte (« merci pour l'explication », « bonjour, ça va ? »)
  const longueur = brut.trim().length
  if (!images && !fichiers.length && !code && SOCIAL.test(t) && (longueur < 25 || (!t.includes('?') && longueur < 80)))
    return { niveau: 'aucune', raison: 'conversation' }

  // ----- moyenne
  // « Crée un bot Discord qui répond à !ping », « fais un site web pour mon resto » : du code à écrire, même sans langage nommé
  if (code > 0 || CODE_PETIT.test(sans) || (VERBE_CREER.test(t) && GROS_PROJET.test(t))) return { niveau: 'moyenne', raison: 'code' }
  if (images) return { niveau: 'moyenne', raison: 'image' }
  if (fichiers.length) return { niveau: 'moyenne', raison: 'document joint' }
  const longue = longueur >= 220 || brut.trim().split('\n').length > 3
  if (longue) return { niveau: 'moyenne', raison: 'demande longue' }

  // ----- rapide : expliquer, conseiller, rédiger une courte demande : quelques lignes de réflexion suffisent
  if (EXPLICATION.test(sans)) return { niveau: 'rapide', raison: 'explication' }
  if (REDACTION.test(sans)) return { niveau: 'rapide', raison: 'rédaction' }

  return { niveau: 'aucune', raison: 'question simple' }
}

/**
 * Le réglage de l'utilisateur passe avant : « jamais » coupe tout, « toujours » réfléchit au moins moyennement, un
 * niveau choisi à la main s'applique tel quel ; « auto » suit le jugement.
 */
export function niveauSelonMode(mode: ModeReflexion, niveau: NiveauReflexion): NiveauReflexion {
  if (mode === 'off') return 'aucune'
  if (mode === 'on') return plusHaut('moyenne', niveau)
  if (estManuel(mode)) return mode
  return niveau
}

/**
 * Valeur de `think` envoyée au moteur. Local (moteur de Lumen, Strata, PC distant) : true pour rapide, moyenne et
 * poussée, pour garder le début du prompt identique (voir l'en-tête) ; la différence passe par les consignes jointes
 * au message (NOTE_RAPIDE, NOTE_POUSSEE) et par le plafond de réflexion. En ligne : « low », « medium » ou « high »
 * (agent/api-en-ligne.ts les traduit en effort de réflexion).
 */
export function thinkPour(niveau: NiveauReflexion, enLigne = false): boolean | 'low' | 'medium' | 'high' {
  if (niveau === 'aucune') return false
  if (!enLigne) return true
  return niveau === 'poussee' ? 'high' : niveau === 'rapide' ? 'low' : 'medium'
}

/**
 * Plafond de jetons de réflexion d'une étape, selon son niveau. Flash-Next écrit ≈ 10 jetons/s sur un Mac de 32 Go :
 * rapide ≈ 1 min 40, moyenne ≈ 5 min, poussée ≈ 14 min au plus (bien moins sur une carte graphique). Au plafond, le
 * moteur de Lumen referme la réflexion (FIN_REFLEXION_BUDGET) et le modèle répond à la suite, son brouillon en tête ;
 * un moteur qui ne sait pas le faire est coupé par Lumen un peu plus loin, et la réponse s'écrit à partir du brouillon
 * (chat.ts).
 */
export const BUDGET_REFLEXION: Record<NiveauReflexion, number> = { aucune: 0, rapide: 1024, moyenne: 3072, poussee: 8192 }
// Plus aucun modèle n'est plafonné : chat.ts envoie plafond = 0 pour TOUS (petits comme géants), donc ils réfléchissent
// autant qu'ils veulent, seulement bornés par le contexte du moteur. Ces valeurs restent là pour réactiver un plafond.

/** Phrase que le moteur écrit dans la réflexion, juste avant de la refermer, quand le plafond est atteint. */
export const FIN_REFLEXION_BUDGET =
  "Temps de réflexion écoulé pour cette étape : je m'appuie sur ce que j'ai déjà décidé et je passe à la réponse (ou à l'action) maintenant."
/** Même chose quand l'utilisateur clique « Répondre directement ». */
export const FIN_REFLEXION_UTILISATEUR =
  "L'utilisateur veut la réponse tout de suite : je m'appuie sur ce que j'ai déjà décidé et je réponds (ou j'agis) maintenant."

/**
 * Consigne jointe aux messages de l'utilisateur jugés difficiles (niveau « poussée » retenu à l'envoi, Message.reflexion).
 * Elle dépend du message seul, jamais des réglages du moment : l'historique se réécrit à l'identique d'un tour à l'autre
 * et le moteur reprend son cache (comme RESUME_NOTE dans chat.ts).
 */
export const NOTE_POUSSEE =
  "(Note de Lumen, pas de l'utilisateur : demande difficile. Raisonne avec soin avant de répondre : pose les données, " +
  'avance étape par étape, compte un par un quand il faut compter, et vérifie ton résultat par une seconde méthode ' +
  "(ou avec l'outil run_python s'il t'est proposé) avant de conclure. Si tu trouves une erreur, corrige-la avant de répondre.)"

/** Consigne jointe aux messages de niveau « rapide » (même règle que NOTE_POUSSEE : elle dépend du message seul). */
export const NOTE_RAPIDE =
  "(Note de Lumen, pas de l'utilisateur : réflexion rapide. Réfléchis brièvement, en quelques lignes, puis réponds.)"

/** Consigne d'un message de l'utilisateur selon le niveau retenu à son envoi. */
export const noteDuNiveau = (n?: NiveauReflexion): string => (n === 'poussee' ? NOTE_POUSSEE : n === 'rapide' ? NOTE_RAPIDE : '')

// ---------- Étapes de l'agent et du Labo : réfléchir « comme un humain »

/**
 * Où en est le tour : `etape` 0 = la réponse au message de l'utilisateur ; ensuite une étape par résultat d'outil.
 * `demande` : niveau demandé par le modèle à l'étape d'avant (« [réflexion : poussée] ») ; `echecs` : étapes ratées de
 * suite juste avant (outil en erreur, test raté, fichier écrit où la vérification trouve des erreurs).
 */
export type Pas = { etape: number; demande?: NiveauReflexion; echecs?: number }

/**
 * Niveau d'une étape. `premier` : niveau de la demande (jugé, ou choisi à la main). La première étape le prend tel
 * quel ; les suivantes partent d'une réflexion rapide (aucune si la demande était jugée simple), suivent ce que demande
 * le modèle, et montent d'un cran après un échec (moyenne au moins), de deux après deux échecs de suite (poussée).
 * Un niveau choisi à la main sert aussi de plafond ; « jamais » coupe tout.
 */
export function niveauEtape(mode: ModeReflexion, premier: NiveauReflexion, pas: Pas): { niveau: NiveauReflexion; raison?: string } {
  if (mode === 'off') return { niveau: 'aucune' }
  if (pas.etape <= 0) return { niveau: premier }
  let niveau: NiveauReflexion = premier === 'aucune' && mode !== 'on' ? 'aucune' : 'rapide'
  let raison = 'étape suivante'
  if (pas.demande) {
    niveau = pas.demande
    raison = 'demandée par le modèle'
  }
  const echecs = pas.echecs ?? 0
  if (echecs >= 2) {
    niveau = 'poussee'
    raison = `après ${echecs} échecs`
  } else if (echecs === 1) {
    niveau = plusHaut(monter(niveau), 'moyenne')
    raison = 'après un échec'
  }
  if (estManuel(mode)) niveau = plusBas(niveau, mode)
  return { niveau, raison }
}

/**
 * Niveau demandé par le modèle pour l'étape suivante : une ligne « [réflexion : poussée] » (ou rapide, moyenne,
 * aucune / sans) dans sa réponse. Rend le dernier demandé et le texte sans ces lignes (ni affichées, ni renvoyées).
 */
export function demandeDeReflexion(texte: string): { niveau?: NiveauReflexion; texte: string } {
  const re = /^[ \t>*_]*\[\s*(?:r[ée]flexion|reflection|thinking)\s*:\s*(aucune|sans|none|rapide|quick|moyenne|medium|pouss[ée]e|deep|high)\s*\][ \t*_]*(?:\r?\n|$)/gim
  let niveau: NiveauReflexion | undefined
  const propre = texte.replace(re, (_, mot: string) => {
    const m = mot.toLowerCase()
    niveau = m === 'aucune' || m === 'sans' || m === 'none' ? 'aucune' : m === 'rapide' || m === 'quick' ? 'rapide' : m === 'moyenne' || m === 'medium' ? 'moyenne' : 'poussee'
    return ''
  })
  return niveau ? { niveau, texte: propre.replace(/\n{3,}/g, '\n\n').trim() } : { texte }
}
