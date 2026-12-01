// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Aides de l'appli pour les petits modèles du téléphone : ce que l'appli sait faire mieux qu'un modèle de 1 à 4
 * milliards de paramètres, et qui ne dépend que de la demande, jamais d'une liste de réponses.
 *  - Faits calculés par l'appli, ajoutés aux repères : dates citées (« dans 45 jours », « le 6 juillet 2027 »,
 *    « Noël ») avec leur jour de la semaine et le nombre de jours d'ici là ; indices d'arnaque dans un message cité ;
 *    ordre que des comparaisons imposent (« A est plus grand que B ») ; règle d'une suite de nombres à compléter.
 *  - Superviseur, après chaque tour du modèle : un appel refusé par l'appli est à refaire ; une action demandée (une
 *    partie de la demande : « …, et envoie un SMS ») n'a pas été faite ; la réponse ne donne pas ce que la demande
 *    exige (le nombre d'idées demandé, le code, le format de date, un calcul vérifié, un résumé sans recopie). Une
 *    relance de chaque sorte au plus ; puis, pour une action simple toujours pas faite, l'appli la prépare elle-même.
 * L'appli (App.tsx) et le banc (poche/banc.ts) s'en servent de la même façon.
 */
import { actionsVoulues, appelDeSecours, argumentsDe, calculerExpression, numeroDe, reparerAppel, type AppelOutil } from './outils'
import { controleComptage } from './regard'

// ---------- faits calculés par l'appli

const MOIS = ['janvier', 'février', 'mars', 'avril', 'mai', 'juin', 'juillet', 'août', 'septembre', 'octobre', 'novembre', 'décembre']
const JOUR_DATE = new Intl.DateTimeFormat('fr-FR', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' })
const minuit = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate())
const ecart = (de: Date, a: Date) => Math.round((minuit(a).getTime() - minuit(de).getTime()) / 86_400_000)
const sansAccents = (t: string) => t.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase()

/** Fêtes à date fixe qu'une demande peut nommer */
const FETES: [RegExp, number, number][] = [
  [/\bno[eë]l\b/i, 11, 25],
  [/\b(jour de l'an|nouvel an)\b/i, 0, 1],
  [/\bsaint[- ]valentin\b/i, 1, 14],
  [/\bhalloween\b/i, 9, 31],
  [/\bf[êe]te nationale\b/i, 6, 14],
  [/\bsaint[- ]sylvestre\b/i, 11, 31],
]

type DateCitee = { libelle: string; date: Date; decalage: boolean }

/** Les dates que la demande cite, résolues : « dans 45 jours », « le 6 juillet 2027 », « Noël » */
function datesCitees(demande: string, maintenant: Date): DateCitee[] {
  const dates: DateCitee[] = []
  for (const m of demande.matchAll(/\bdans\s+(\d{1,4})\s+(jours?|semaines?|mois|ans?)\b/gi)) {
    const n = Number(m[1])
    const u = m[2].toLowerCase()
    const d = minuit(maintenant)
    if (u.startsWith('jour')) d.setDate(d.getDate() + n)
    else if (u.startsWith('semaine')) d.setDate(d.getDate() + 7 * n)
    else if (u === 'mois') d.setMonth(d.getMonth() + n)
    else d.setFullYear(d.getFullYear() + n)
    dates.push({ libelle: `dans ${m[1]} ${m[2]}`, date: d, decalage: true })
  }
  for (const m of sansAccents(demande).matchAll(/\b(1er|\d{1,2})\s+(janvier|fevrier|mars|avril|mai|juin|juillet|aout|septembre|octobre|novembre|decembre)(?:\s+(\d{4}))?\b/g)) {
    const mois = MOIS.map(sansAccents).indexOf(m[2])
    const jour = m[1] === '1er' ? 1 : Number(m[1])
    let d = new Date(m[3] ? Number(m[3]) : maintenant.getFullYear(), mois, jour)
    if (d.getMonth() !== mois) continue // 31 février
    if (!m[3] && ecart(maintenant, d) < 0) d = new Date(maintenant.getFullYear() + 1, mois, jour)
    dates.push({ libelle: `le ${m[1]} ${MOIS[mois]}${m[3] ? ` ${m[3]}` : ''}`, date: d, decalage: false })
  }
  for (const [motif, mois, jour] of FETES) {
    const nom = motif.exec(demande)?.[0]
    if (!nom) continue
    let d = new Date(maintenant.getFullYear(), mois, jour)
    if (ecart(maintenant, d) < 0) d = new Date(maintenant.getFullYear() + 1, mois, jour)
    dates.push({ libelle: nom, date: d, decalage: false })
  }
  return dates
}

/** Dates que la demande cite, résolues par l'appli (les petits modèles comptent mal les jours) ; '' si aucune. */
export function faitsCalendrier(demande: string, maintenant = new Date()): string {
  const faits = datesCitees(demande, maintenant).map(({ libelle, date, decalage }) => {
    const n = ecart(maintenant, date)
    const quand = n === 0 ? "aujourd'hui" : n > 0 ? `dans ${n} jour${n > 1 ? 's' : ''}` : `il y a ${-n} jour${n < -1 ? 's' : ''}`
    return decalage ? `${libelle} : ${JOUR_DATE.format(date)}` : `${libelle} : ${JOUR_DATE.format(date)} (${quand})`
  })
  return faits.length ? `Calendrier (calculé par l'appli) : ${[...new Set(faits)].join(' ; ')}.` : ''
}

/** Signes d'arnaque dans un message que l'utilisateur cite (« J'ai reçu ça : « … » ») ; '' s'il n'y en a pas deux. */
export function indicesArnaque(demande: string): string {
  const cite = [...demande.matchAll(/«([^»]+)»|"([^"]+)"|“([^”]+)”/g)].map((m) => m[1] ?? m[2] ?? m[3]).join(' ')
  if (!cite) return ''
  const signes: [RegExp, string][] = [
    [/\b(lien|cliqu|ici|https?:)/i, 'un lien à suivre'],
    [/\b(pay|r[ée]gl|frais|virement|envoyer \d|\d+\s*€|€\s*\d)/i, 'une demande de paiement'],
    [/\b(identifiant|mot de passe|code (re[çc]u|sms|secret)|carte bancaire|coordonn[ée]es|rib|iban)/i, 'des données personnelles ou bancaires à donner'],
    [/\b(urgen|imm[ée]diatement|sous 24|expire|bloqu|suspend|major[ée]|dernier d[ée]lai|vite)/i, "de l'urgence"],
    [/\b(gagn[ée]|f[ée]licitations|cadeau offert|remboursement|droits? [àa]|garanti|doublez)/i, 'un gain trop beau'],
    [/\b(chang[ée] de num[ée]ro|nouveau num[ée]ro)/i, 'un proche qui « change de numéro »'],
    [/\b08\s?9\d/i, 'un numéro surtaxé'],
  ]
  const vus = signes.filter(([m]) => m.test(cite)).map(([, s]) => s)
  return vus.length >= 2 ? `Indices relevés par l'appli dans le message cité : ${vus.join(', ')}. Ce sont des signes typiques d'arnaque (hameçonnage).` : ''
}

/** Comparaisons « A est plus grand que B » : sens et nom des deux bouts */
const ECHELLES: [RegExp, number, string, string][] = [
  [/grand|haut|long/, 1, 'grand', 'petit'],
  [/petit|bas|court/, -1, 'grand', 'petit'],
  [/[âa]g[ée]|vieux|vieille|vieil/, 1, 'âgé', 'jeune'],
  [/jeune/, -1, 'âgé', 'jeune'],
  [/rapide/, 1, 'rapide', 'lent'],
  [/lent/, -1, 'rapide', 'lent'],
  [/lourd/, 1, 'lourd', 'léger'],
  [/l[ée]g[eè]r/, -1, 'lourd', 'léger'],
  [/riche/, 1, 'riche', 'pauvre'],
  [/pauvre/, -1, 'riche', 'pauvre'],
  [/fort/, 1, 'fort', 'faible'],
  [/faible/, -1, 'fort', 'faible'],
  [/cher|ch[èe]re/, 1, 'cher', 'bon marché'],
]

/** Ordre que des comparaisons de la demande imposent (« Chloé est plus âgée que Lucas, et Lucas est plus âgé
 *  qu'Emma ») : l'appli le déduit (les petits modèles se trompent) ; '' s'il n'y a pas d'ordre complet. */
export function ordreDeduit(demande: string): string {
  const o = ordreDe(demande)
  return o
    ? `Ordre déduit par l'appli (du plus ${o.echelle[0]} au plus ${o.echelle[1]}) : ${o.ordre.join(', ')}. Le plus ${o.echelle[0]} : ${o.ordre[0]} ; le plus ${o.echelle[1]} : ${o.ordre[o.ordre.length - 1]}.`
    : ''
}

function ordreDe(demande: string): { ordre: string[]; echelle: [string, string] } | null {
  const liens: [string, string][] = []
  let echelle: [string, string] | null = null
  for (const m of demande.matchAll(/([A-ZÀ-Ý][\p{L}-]+)\s+(?:est|sont|court|roule|va|p[èe]se)\s+(?:un peu |beaucoup |bien )?plus\s+([\p{L}]+)\s+qu(?:e\s+|')([A-ZÀ-Ý][\p{L}-]+)/gu)) {
    const e = ECHELLES.find(([motif]) => motif.test(m[2].toLowerCase()))
    if (!e) continue
    if (echelle && (echelle[0] !== e[2] || echelle[1] !== e[3])) return null
    echelle = [e[2], e[3]]
    liens.push(e[1] > 0 ? [m[1], m[3]] : [m[3], m[1]]) // [plus, moins]
  }
  if (liens.length < 2 || !echelle) return null
  // tri topologique : un seul ordre possible, sinon rien
  const noms = [...new Set(liens.flat())]
  const ordre: string[] = []
  const restants = new Set(noms)
  while (restants.size) {
    const tetes = [...restants].filter((n) => !liens.some(([a, b]) => b === n && restants.has(a)))
    if (tetes.length !== 1) return null
    ordre.push(tetes[0])
    restants.delete(tetes[0])
  }
  return { ordre, echelle }
}

/** Suite de nombres à compléter (« 5, 9, 13, 17, … ») : la règle et le terme suivant, si la suite ajoute ou
 *  multiplie toujours par le même nombre ; '' sinon. */
export function suiteDeduite(demande: string): string {
  return suiteDe(demande)?.texte ?? ''
}

function suiteDe(demande: string): { texte: string; suivant: number } | null {
  const m = /((?:-?\d+(?:[.,]\d+)?\s*[,;]\s*){3,}-?\d+(?:[.,]\d+)?)\s*(?:[,;]\s*)?(?:…|\.\.\.|\?|_)/.exec(demande)
  if (!m || !/\b(suite|suivant|suivante|compl[eè]te|prochain|logique)\b/i.test(demande)) return null
  const v = m[1].split(/\s*[;,]\s*(?=-?\d)/).map((x) => Number(x.replace(',', '.')))
  if (v.length < 4 || v.some((x) => !Number.isFinite(x))) return null
  const d = v[1] - v[0]
  if (v.every((x, i) => i === 0 || Math.abs(x - v[i - 1] - d) < 1e-9))
    return { texte: `Suite analysée par l'appli : chaque nombre est le précédent ${d >= 0 ? '+' : '−'} ${Math.abs(d)}, donc le suivant est ${v[v.length - 1] + d}.`, suivant: v[v.length - 1] + d }
  const r = v[0] !== 0 ? v[1] / v[0] : NaN
  if (Number.isFinite(r) && v.every((x, i) => i === 0 || Math.abs(x - v[i - 1] * r) < 1e-9))
    return { texte: `Suite analysée par l'appli : chaque nombre est le précédent × ${r}, donc le suivant est ${v[v.length - 1] * r}.`, suivant: v[v.length - 1] * r }
  // écarts qui augmentent toujours du même nombre (1, 4, 9, 16 : +3, +5, +7)
  const e = v.slice(1).map((x, i) => x - v[i])
  const d2 = e[1] - e[0]
  if (e.length >= 3 && d2 !== 0 && e.every((x, i) => i === 0 || Math.abs(x - e[i - 1] - d2) < 1e-9))
    return { texte: `Suite analysée par l'appli : les écarts sont ${e.join(', ')} (ils augmentent de ${d2} à chaque fois), donc le prochain écart est ${e[e.length - 1] + d2} et le suivant est ${v[v.length - 1] + e[e.length - 1] + d2}.`, suivant: v[v.length - 1] + e[e.length - 1] + d2 }
  return null
}

/** Ce que l'appli ajoute aux repères du dernier message (une ligne par sorte de fait) */
export function faitsUtiles(demande: string, maintenant = new Date()): string {
  return [faitsCalendrier(demande, maintenant), indicesArnaque(demande), ordreDeduit(demande), suiteDeduite(demande)].filter(Boolean).join('\n')
}

/** La demande a besoin de la date et de l'heure : une action datée, la météo, l'actualité, ou des mots de temps. Sans
 *  elles, un petit modèle récite les repères au lieu de répondre (« Voici les repères : vendredi… »). */
export function besoinDeReperes(demande: string, proposes: unknown[], piece = false): boolean {
  const noms = new Set(proposes.map((o) => (o as { function: { name: string } }).function.name))
  if (['creer_rappel', 'ajouter_agenda', 'minuteur', 'meteo', 'chercher_web'].some((n) => noms.has(n))) return true
  // question sur une image ou un document joint (« quelle heure affiche l'écran ? ») : la date du jour égarerait
  if (piece) return false
  // « 14,99 € par mois », « en 5 heures » : des quantités, pas des dates
  return (
    /\b(date|demain|hier|aujourd'?hui|ce soir|ce matin|maintenant|lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|novembre|d[ée]cembre|no[eë]l|calendrier|week-end|quand|quelle heure|semaine prochaine|mois prochain|ann[ée]e prochaine)\b|\b(19|20)\d{2}\b/i.test(demande) ||
    /\b(dans|il y a|depuis)\s+\d+\s*(jours?|semaines?|mois)\b/i.test(demande)
  )
}

// ---------- la réponse concorde-t-elle avec les faits calculés par l'appli ?

const JOURS_SEMAINE = ['dimanche', 'lundi', 'mardi', 'mercredi', 'jeudi', 'vendredi', 'samedi']
const nombresTexte = (t: string) => (t.replace(/(\d)[\s  ](?=\d{3}\b)/g, '$1').match(/-?\d+(?:[.,]\d+)?/g) ?? []).map((x) => Number(x.replace(',', '.')))

/** Une relance si la réponse contredit ce que l'appli a calculé (jour de la semaine ou date demandés, nombre de jours,
 *  ordre déduit de comparaisons, terme suivant d'une suite) ; null sinon. Le modèle reçoit le fait exact. */
export function controleFaits(demande: string, texte: string, maintenant = new Date()): string | null {
  const t = sansAccents(texte)
  if (!t.trim()) return null
  const relance = (fait: string) => `Ta réponse ne correspond pas au résultat exact calculé par l'appli : ${fait} Réponds en reprenant ce résultat, simplement.`
  const dates = datesCitees(demande, maintenant)
  if (dates.length === 1) {
    const { date } = dates[0]
    const fait = faitsCalendrier(demande, maintenant)
    const jour = JOURS_SEMAINE[date.getDay()]
    if (/jour de la semaine|quel jour/i.test(demande) && !t.includes(jour)) return relance(fait)
    if (/quelle date|la date|date de/i.test(demande)) {
      const iso = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
      const dite = sansAccents(`${date.getDate()} ${MOIS[date.getMonth()]}`)
      if (!texte.includes(iso) && !t.includes(dite) && !(date.getDate() === 1 && t.includes(sansAccents(`1er ${MOIS[date.getMonth()]}`)))) return relance(fait)
    }
    if (/combien de jours/i.test(demande)) {
      const n = ecart(maintenant, date)
      if (!nombresTexte(texte).some((x) => x === n || x === n - 1)) return relance(fait)
    }
  }
  const o = ordreDe(demande)
  const plus = /\bqui est (?:le |la )?plus ([\p{L}]+)/iu.exec(demande)?.[1]?.toLowerCase()
  if (o && plus) {
    const e = ECHELLES.find(([motif]) => motif.test(plus))
    if (e) {
      // « le plus grand », « le plus âgé » : le premier de l'ordre ; « le plus petit », « le plus jeune » : le dernier
      const voulu = (e[1] > 0) === (o.echelle[0] === e[2]) ? o.ordre[0] : o.ordre[o.ordre.length - 1]
      const cites = o.ordre.map((n) => ({ n, i: t.indexOf(sansAccents(n)) })).filter((x) => x.i >= 0).sort((a, b) => a.i - b.i)
      if (!cites.length || cites[0].n !== voulu) return relance(ordreDeduit(demande))
    }
  }
  const suite = suiteDe(demande)
  if (suite && !nombresTexte(texte).some((x) => Math.abs(x - suite.suivant) < 1e-9)) return relance(suite.texte)
  return null
}

// ---------- ce que la réponse doit contenir, d'après la demande

const NOMBRES: Record<string, number> = { deux: 2, trois: 3, quatre: 4, cinq: 5, six: 6, sept: 7, huit: 8, neuf: 9, dix: 10 }
const CHOSES =
  'idées|idees|étapes|etapes|séances|seances|jours|parties|exemples|conseils|questions|noms|points|raisons|astuces|exercices|plats|recettes|activités|activites|cadeaux|façons|facons|lieux|endroits|choses|méthodes|methodes|solutions|arguments|titres|slogans|phrases|options|menus|repas|sorties|livres|films'
/** Lignes de liste : « 1. », « - », « • », « # titre », « **Jour 1** » */
export const lignesDeListe = (t: string) => (t.match(/(^|\n)[ \t]*(\d+[.)][ \t]|[-•*][ \t]|#+[ \t]|\*\*\S)/g) ?? []).length

/** Une relance si la réponse ne donne pas ce que la demande exige ; null sinon. calculs : la réponse s'appuie sur un
 *  appel de calculer accepté. */
export function controleForme(demande: string, texte: string, calculs: boolean, calculerPropose: boolean): string | null {
  const t = texte.trim()
  if (!t) return null
  const hors = demande.replace(/«[^»]*»|"[^"]*"|“[^”]*”/g, ' ')
  // résumé qui recopie le texte cité
  const cite = /«\s*([^»]{40,}?)\s*»|"([^"]{40,})"/.exec(demande)
  if (cite && /r[ée]sum/i.test(hors)) {
    const source = (cite[1] ?? cite[2]).trim()
    for (let i = 0; i + 40 <= source.length; i += 10)
      if (t.includes(source.slice(i, i + 40))) return 'Ta réponse recopie le texte. Résume-le en une phrase de 20 mots au plus, avec tes propres mots, sans recopier de morceau de phrase.'
  }
  // « donne-moi 5 idées », « un planning de 7 jours », « un plan en 3 parties » : autant d'éléments, en liste
  const voulu = new RegExp(`(?<!dans |depuis |il y a |avant |pour )\\b(\\d{1,2}|deux|trois|quatre|cinq|six|sept|huit|neuf|dix)\\s+(${CHOSES})\\b`, 'i').exec(hors)
  if (voulu && /\b(donne|fais|propose|[ée]cris|r[ée]dige|liste|pr[ée]pare|cite|trouve|sugg[eè]re|imagine|organise|planning|programme|plan)\b/i.test(hors)) {
    const n = NOMBRES[voulu[1].toLowerCase()] ?? Number(voulu[1])
    if (n >= 2 && n <= 15 && lignesDeListe(t) < n)
      return `Ta réponse doit donner ${n} ${voulu[2]} : écris-les en liste numérotée, un par ligne (1. … 2. … jusqu'à ${n}.).`
  }
  // code demandé : un bloc de code, avec la fonction nommée
  const code = /\b(fonction|script|programme|code|requ[êe]te sql|classe)\b/i.test(hors) && /\b(python|javascript|js|typescript|sql|java|bash|html|css|c\+\+|rust|go)\b/i.test(hors)
  if (code) {
    const nom = /\b([A-Za-z_][A-Za-z0-9_]*)\s*\(/.exec(hors)?.[1]
    if (!/```/.test(t)) return 'Donne le code complet dans un bloc ``` … ```, puis explique-le en une phrase.'
    if (nom && !t.includes(nom)) return `Le code doit définir la fonction ${nom}(…) demandée, avec exactement ce nom.`
  }
  // format de date imposé
  if (/AAAA-MM-JJ/i.test(hors) && !/\b\d{4}-\d{2}-\d{2}\b/.test(t)) return 'Donne la date au format AAAA-MM-JJ (par exemple 2026-12-01), recopiée depuis les repères ou le calendrier.'
  // calcul sur des nombres donnés, fait de tête : à vérifier avec la calculatrice
  if (calculerPropose && !calculs && (hors.match(/\d+(?:[.,]\d+)?/g) ?? []).length >= 2 && /\d/.test(t))
    return "Vérifie ce calcul avec l'outil calculer : une seule expression, avec les nombres de la question et les opérations qu'elle demande, puis donne le résultat."
  return null
}

/** Les nombres d'un texte (virgule décimale, espaces de milliers) */
const nombresDe = (t: string) => (t.replace(/(\d)[\s\u202f\u00a0](?=\d{3}\b)/g, '$1').match(/\d+(?:[.,]\d+)?/g) ?? []).map((x) => Number(x.replace(',', '.')))

/** Un calcul fait avec calculer mais qui ne répond pas à la question : un nombre donné par la question n'y est pas
 *  (« 300 g pour 4 personnes… pour 3 personnes » calculé « 300 / 4 »), ou un reste négatif. null : rien à redire. */
export function controleCalcul(demande: string, expressions: string[]): string | null {
  if (!expressions.length) return null
  const hors = demande.replace(/«[^»]*»|"[^"]*"|“[^”]*”/g, ' ').replace(/(?<![\p{L}])(?:à|vers|de)\s+\d{1,2}\s*h(?:\s*\d{2})?/giu, ' ')
  const utilises = expressions.flatMap(nombresDe)
  const present = (v: number) => utilises.some((u) => Math.abs(u - v) < 1e-9)
  const pourcents = new Set([...hors.matchAll(/(\d+(?:[.,]\d+)?)\s*%/g)].map((m) => Number(m[1].replace(',', '.'))))
  const manquants = [...new Set(nombresDe(hors))].filter((n) =>
    pourcents.has(n) ? ![n, n / 100, 1 - n / 100, 100 - n, (100 - n) / 100].some(present) : !present(n),
  )
  if (manquants.length)
    return `Ton calcul n'utilise pas tous les nombres de la question (il manque : ${manquants.join(', ').replace(/\./g, ',')}). Relis la question, puis appelle calculer avec l'expression complète qui y répond.`
  const dernier = calculerExpression(expressions[expressions.length - 1])
  if (dernier !== null && dernier < 0 && /\b(rend|reste|[ée]conomis|gagn|rembours|monnaie)/i.test(hors))
    return "Le résultat est négatif : vérifie l'ordre de la soustraction (ce qu'on a, moins ce qu'on dépense), puis appelle calculer avec l'expression corrigée."
  return null
}

// ---------- le superviseur

/** consigne : relancer le modèle ; appels : l'appli fait l'action elle-même ; texte : la réponse que l'appli donne à la
 *  place du modèle (une question qu'il fallait poser) ; null : la réponse du modèle est finale. */
export type Decision = { consigne: string } | { appels: AppelOutil[] } | { texte: string } | null

const cle = (a: AppelOutil) => `${a.function.name} ${JSON.stringify(argumentsDe(a))}`
/** « Appelle mon frère » → « ton frère » ; « le plombier » → « du plombier » */
function quiAppeler(demande: string): string {
  const qui = /(?:appelle|appeler|coup de fil (?:à|a)|t[ée]l[ée]phone(?:r)? (?:à|a))\s+(.+?)\s*[.?!]*$/i.exec(demande)?.[1]?.trim()
  if (!qui) return ''
  const t = qui.replace(/^mon /i, 'ton ').replace(/^ma /i, 'ta ').replace(/^mes /i, 'tes ')
  return /^le /i.test(t) ? `du ${t.slice(3)}` : /^les /i.test(t) ? `des ${t.slice(4)}` : /^[aeiouyàâéèêh]/i.test(t) ? `d'${t}` : `de ${t}`
}

/** Suit une demande d'un bout à l'autre de la boucle d'outils : répare les appels du modèle, note ceux que l'appli
 *  refuse, et décide après chaque tour sans appel s'il faut relancer le modèle, préparer l'action à sa place, ou si
 *  la réponse est finale. */
export class Superviseur {
  readonly voulues: { outil: string; clause: string }[]
  private readonly faits: AppelOutil[] = []
  private readonly erreurs = new Map<AppelOutil, string>()
  private readonly relances = new Set<'refus' | 'action' | 'forme' | 'calcul' | 'question' | 'faits'>()
  private readonly refuses = new Set<string>()
  private secours = false
  private readonly noms: Set<string>

  readonly demande: string
  readonly proposes: unknown[]
  readonly maintenant: Date
  readonly paroles: string
  /** ce que l'appli a vu des images jointes (regard.ts) : ses comptes de formes sont exacts */
  readonly pieces: string

  constructor(demande: string, proposes: unknown[], maintenant = new Date(), paroles = demande, pieces = '') {
    this.pieces = pieces
    this.demande = demande
    this.proposes = proposes
    this.maintenant = maintenant
    this.paroles = paroles
    this.voulues = actionsVoulues(demande, proposes)
    this.noms = new Set(proposes.map((o) => (o as { function: { name: string } }).function.name))
  }

  /** Les appels du modèle, réparés d'après la partie de la demande qui les réclame (dates, durées, numéro, adresse) */
  reparer(appels: AppelOutil[]): AppelOutil[] {
    // un appel déjà refusé, refait à l'identique (le modèle tourne en rond) : pas exécuté de nouveau
    return appels.map((a) => reparerAppel(a, this.demande, this.maintenant, this.paroles)).filter((a) => !this.refuses.has(cle(a)))
  }

  /** Un appel exécuté, et l'erreur que l'appli a rendue au modèle (null : accepté) */
  noter(appel: AppelOutil, erreur: string | null) {
    this.faits.push(appel)
    if (erreur) {
      this.erreurs.set(appel, erreur)
      this.refuses.add(cle(appel))
    }
  }

  /** L'action a été faite (un appel accepté par l'appli) */
  private faite(outil: string) {
    return this.faits.some((f) => !this.erreurs.has(f) && (f.function.name === outil || (outil === 'meteo' && f.function.name === 'chercher_web')))
  }

  private secoursPour(v: { outil: string; clause: string }): AppelOutil | null {
    const seul = this.proposes.filter((o) => (o as { function: { name: string } }).function.name === v.outil)
    const a = appelDeSecours(v.clause, seul, this.maintenant, this.demande) ?? (v.clause !== this.demande ? appelDeSecours(this.demande, seul, this.maintenant) : null)
    return a && this.reparer([a])[0]
  }

  /** Après un tour où le modèle n'a appelé aucun outil (texte : sa réponse de ce tour) */
  apres(texte: string): Decision {
    // l'appli a refusé le dernier appel (numéro inventé, heure passée…) et le modèle n'a rien refait
    const dernier = this.faits[this.faits.length - 1]
    if (dernier && this.erreurs.has(dernier) && !this.relances.has('refus') && !/\?\s*$/.test(texte.trim())) {
      this.relances.add('refus')
      return { consigne: `L'appel précédent a été refusé : ${this.erreurs.get(dernier)} Refais l'appel corrigé maintenant, ou pose la question à l'utilisateur.` }
    }
    const question = /\?\s*$/.test(texte.trim())
    // un appel sans numéro (« Appelle mon frère ») : il faut le demander, l'appli n'a pas accès aux contacts
    const sansNumero = this.voulues.some((v) => v.outil === 'appeler') && !numeroDe(this.paroles) && !this.faits.some((f) => f.function.name === 'appeler' && !this.erreurs.has(f))
    if (sansNumero && !question) {
      const qui = quiAppeler(this.demande)
      if (!this.relances.has('question')) {
        this.relances.add('question')
        return { consigne: `Tu n'as pas le numéro${qui ? ` ${qui}` : ''} et tu n'as pas accès aux contacts : demande-le à l'utilisateur, en une seule question courte.` }
      }
      return { texte: `Quel est le numéro${qui ? ` ${qui}` : ''} ? Je n'ai pas accès à tes contacts.` }
    }
    // actions demandées pas encore faites (jamais tentées, ou refusées et pas refaites)
    const manquantes = this.voulues.filter((v) => !this.faite(v.outil) && !(v.outil === 'appeler' && sansNumero))
    if (manquantes.length) {
      const possibles = manquantes.map((v) => this.secoursPour(v)).filter((a): a is AppelOutil => !!a && !this.refuses.has(cle(a)))
      // une question en retour (« quelle ville ? ») est légitime, sauf si la demande dit déjà tout
      if (!this.relances.has('action') && (!question || possibles.length)) {
        this.relances.add('action')
        const quoi = manquantes.map((v) => v.outil)
        return {
          consigne: this.faits.length
            ? `Il reste à faire : ${manquantes.map((v) => `${v.outil} (« ${v.clause} »)`).join(' ; ')}. Appelle ${quoi.length > 1 ? 'ces outils' : "l'outil"} maintenant, sans écrire de réponse avant.`
            : `Fais-le maintenant : appelle l'outil ${quoi.join(' puis ')}, sans écrire de réponse avant.`,
        }
      }
      if (this.relances.has('action') && !this.secours && possibles.length) {
        this.secours = true
        return { appels: possibles }
      }
    }
    // une réponse qui contredit ce que l'appli a calculé (date, ordre, suite, formes comptées sur une image)
    if (!this.relances.has('faits')) {
      const c = controleFaits(this.demande, texte, this.maintenant) ?? controleComptage(this.demande, texte, this.pieces)
      if (c) {
        this.relances.add('faits')
        return { consigne: c }
      }
    }
    // un calcul qui ne répond pas à la question (un nombre oublié, un reste négatif)
    if (!this.relances.has('calcul')) {
      const expressions = this.faits.filter((f) => f.function.name === 'calculer' && !this.erreurs.has(f)).map((f) => String(argumentsDe(f).expression ?? ''))
      const c = controleCalcul(this.demande, expressions)
      if (c) {
        this.relances.add('calcul')
        return { consigne: c }
      }
    }
    if (!this.relances.has('forme')) {
      const c = controleForme(this.demande, texte, this.faits.some((f) => f.function.name === 'calculer' && !this.erreurs.has(f)), this.noms.has('calculer'))
      if (c) {
        this.relances.add('forme')
        return { consigne: c }
      }
    }
    return null
  }
}
