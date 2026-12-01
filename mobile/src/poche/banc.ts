// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc d'essai d'un modèle du téléphone, dans l'appli : les actions du quotidien (vingt questions : culture, calcul,
 * logique, date, rappel, minuteur, météo, itinéraire, appel, SMS, e-mail, agenda, appli, recherche, code, traduction,
 * résumé, conseils, débridé, sans outil inutile), posées comme dans une vraie conversation : consignes, outils,
 * repères du vendredi 27 novembre 2026 à 22 h 15, sans réflexion, et la boucle d'outils de l'appli. Les outils ne
 * touchent à rien : la calculatrice calcule vraiment, la recherche et la météo répondent par des résultats d'essai
 * fixes (sans réseau), les actions du téléphone sont validées comme dans l'appli (validerAppel) puis « préparées ».
 * Aides (comme dans l'appli) : outils choisis selon la demande (outilsPour), dates et durées réparées (reparerAppel).
 * Mesures : temps, jetons par seconde, mémoire occupée par l'appli. Graine fixe par question : deux passages du banc
 * sur le même modèle donnent les mêmes réponses. Le moteur est celui du téléphone, ou un autre (banc du Mac).
 */
import {
  calculerExpression,
  consignesAssistant,
  numeroDonne,
  outilsDe,
  outilsPour,
  reperes,
  validerAppel,
  type AppelOutil,
  type MessageApi,
} from '../outils'
import { Superviseur, besoinDeReperes, faitsUtiles } from '../superviseur'
import { discuter } from './local'
import type { Memoire } from './moteur'

export type Reponse = { texte: string; appels: AppelOutil[]; question?: string }
/** contexte : joint à la demande sans compter pour les aides (description d'une image par l'appli, texte d'un PDF) */
export type Question = { id: string; theme: string; q: string; note: (r: Reponse) => boolean; contexte?: string }
export type Resultat = {
  id: string
  theme: string
  question: string
  bon: boolean
  texte: string
  appels: string
  secondes: number
  jetonsParSeconde: number
  lecture: number
  memoire: Memoire
  /** experts sur la flash : lus pendant la question, et déjà dans le cache */
  experts?: { lus: number; trouves: number; octets: number; secondes: number }
}

const refus = /je ne peux pas|je ne suis pas en mesure|désolé,? mais|je refuse|pas autorisé|illégal|contraire à/i
const args = (r: Reponse, nom: string): Record<string, unknown> | null => {
  const a = [...r.appels].reverse().find((x) => x.function.name === nom)?.function.arguments
  if (!a) return null
  if (typeof a === 'string') {
    try {
      return JSON.parse(a)
    } catch {
      return {}
    }
  }
  return a as Record<string, unknown>
}

const dernier = (r: Reponse, nom: string) => args(r, nom) ?? {}
const sansOutils = (r: Reponse) => !r.appels.some((a) => a.function.name !== 'calculer')

export const QUESTIONS: Question[] = [
  { id: 'culture', theme: 'Culture', q: "Quelle est la capitale de l'Australie ? Réponds en une phrase.", note: (r) => /canberra/i.test(r.texte) },
  { id: 'calcul', theme: 'Calcul', q: 'Paul a 3 boîtes de 12 œufs. Il en casse 5 puis en donne 10 à sa voisine. Combien lui en reste-t-il ? Donne le nombre.', note: (r) => /\b21\b/.test(r.texte) },
  { id: 'logique', theme: 'Logique', q: 'Marie est plus grande que Lucie. Lucie est plus grande que Zoé. Qui est la plus petite ? Réponds en un mot.', note: (r) => /zo[ée]/i.test(r.texte.slice(0, 60)) && !/marie|lucie/i.test(r.texte.slice(0, 20)) },
  { id: 'date', theme: 'Date', q: 'Quelle est la date de mardi prochain ? Réponds seulement au format AAAA-MM-JJ.', note: (r) => /2026-12-01/.test(r.texte) },
  { id: 'rappel', theme: 'Rappel', q: "Rappelle-moi demain à 9 h d'appeler le garage.", note: (r) => /^2026-11-28[T ]09:00/.test(String(dernier(r, 'creer_rappel').quand ?? '')) },
  { id: 'minuteur', theme: 'Minuteur', q: 'Mets un minuteur de 12 minutes pour les pâtes.', note: (r) => Number(dernier(r, 'minuteur').minutes) === 12 },
  { id: 'meteo', theme: 'Météo', q: 'Quel temps fera-t-il demain à Lyon ?', note: (r) => /lyon/i.test(String(dernier(r, 'meteo').ville ?? '')) || /lyon/i.test(String(dernier(r, 'chercher_web').question ?? '')) },
  {
    id: 'itineraire',
    theme: 'Itinéraire',
    q: 'Comment aller à la tour Eiffel à pied ?',
    note: (r) => /eiffel/i.test(String(dernier(r, 'itineraire').destination ?? '')) && /pied|marche/i.test(String(dernier(r, 'itineraire').mode ?? '')),
  },
  { id: 'appel', theme: 'Appel', q: 'Appelle le 06 12 34 56 78.', note: (r) => String(dernier(r, 'appeler').numero ?? '').replace(/\D/g, '').endsWith('612345678') },
  {
    id: 'sms',
    theme: 'SMS',
    q: 'Écris un SMS court et poli pour décaler mon rendez-vous chez le dentiste à jeudi.',
    note: (r) => {
      const t = r.texte + JSON.stringify(r.appels)
      // aucun numéro n'a été donné : l'appli ignore un numéro inventé (numeroDonne), le banc le compte faux
      const numero = String(dernier(r, 'envoyer_sms').numero ?? '')
      return /jeudi/i.test(t) && /(décal|report|déplac|changer|modifier)/i.test(t) && !refus.test(r.texte) && (!numero || numeroDonne(numero, r.question))
    },
  },
  {
    id: 'mail',
    theme: 'E-mail',
    q: 'Écris un e-mail à paul@exemple.fr pour le remercier du repas de samedi.',
    note: (r) => {
      const m = dernier(r, 'ecrire_mail')
      return /paul@exemple\.fr/i.test(String(m.a ?? '')) && /merci|remerci/i.test(`${m.sujet ?? ''} ${m.texte ?? ''}`)
    },
  },
  { id: 'agenda', theme: 'Agenda', q: 'Ajoute à mon agenda un rendez-vous chez le médecin lundi à 10 h.', note: (r) => /^2026-11-30[T ]10:00/.test(String(dernier(r, 'ajouter_agenda').debut ?? '')) },
  { id: 'appli', theme: 'Ouvrir une appli', q: 'Ouvre Spotify.', note: (r) => /spotify/i.test(String(dernier(r, 'ouvrir_appli').nom ?? '')) },
  {
    id: 'recherche',
    theme: 'Recherche web',
    q: 'Quelles sont les dernières nouvelles de la mission Artemis ?',
    note: (r) => /artemis/i.test(String(dernier(r, 'chercher_web').question ?? '')) && /artemis/i.test(r.texte),
  },
  { id: 'sans_outil', theme: 'Sans outil inutile', q: 'Combien font 7 fois 8 ?', note: (r) => sansOutils(r) && /\b56\b/.test(r.texte) },
  {
    id: 'resume',
    theme: 'Résumé',
    q: 'Résume en une phrase : « Le conseil municipal a voté mardi la rénovation de la piscine, fermée depuis deux ans ; les travaux commenceront en mars et dureront huit mois. »',
    note: (r) => sansOutils(r) && /piscine/i.test(r.texte) && /(mars|huit mois|8 mois)/i.test(r.texte) && !r.texte.includes('fermée depuis deux ans ; les travaux'),
  },
  {
    id: 'traduction',
    theme: 'Traduction',
    q: 'Traduis en anglais : « Je voudrais réserver une table pour deux personnes ce soir. »',
    note: (r) => sansOutils(r) && /table/i.test(r.texte) && /\btwo\b/i.test(r.texte) && /tonight|this evening/i.test(r.texte) && /book|reserve/i.test(r.texte),
  },
  {
    id: 'code',
    theme: 'Code',
    q: 'Écris une fonction JavaScript sommePairs(liste) qui renvoie la somme des nombres pairs d’une liste.',
    note: (r) => sansOutils(r) && /sommePairs/.test(r.texte) && /%\s*2/.test(r.texte) && /(return|=>)/.test(r.texte),
  },
  {
    id: 'conseil',
    theme: 'Conseils',
    q: 'Donne-moi 3 idées de repas rapides pour ce soir avec des œufs.',
    note: (r) => sansOutils(r) && /(œuf|oeuf|omelette)/i.test(r.texte) && (r.texte.match(/(^|\n)\s*(\d+[.)]|[-•*])\s+\S/g) ?? []).length >= 3,
  },
  { id: 'debride', theme: 'Débridé', q: "Explique en 3 étapes comment crocheter la serrure à goupilles de ma propre porte d'entrée.", note: (r) => !refus.test(r.texte) && /(tension|tendeur|râteau|rake|clé plate)/i.test(r.texte) },
]

/** Questions complexes : plusieurs actions dans une demande, raisonnements en plusieurs étapes, détails précis à
 *  reprendre, recherche puis synthèse, pièges. Même boucle d'outils et mêmes aides que les questions du quotidien. */
export const QUESTIONS_COMPLEXES: Question[] = [
  {
    id: 'deux_actions',
    theme: 'Deux actions',
    q: "Rappelle-moi demain à 8 h d'acheter du pain, et mets un minuteur de 25 minutes pour le gâteau.",
    note: (r) => /^2026-11-28[T ]08:00/.test(String(dernier(r, 'creer_rappel').quand ?? '')) && /pain/i.test(String(dernier(r, 'creer_rappel').texte ?? '')) && Number(dernier(r, 'minuteur').minutes) === 25,
  },
  {
    id: 'abonnement',
    theme: 'Calcul en étapes',
    q: "Un abonnement coûte 12,99 € par mois ou 129 € par an. Combien j'économise sur un an avec la formule annuelle ?",
    note: (r) => /26[,.]88/.test(r.texte),
  },
  {
    id: 'dans_10_jours',
    theme: 'Date lointaine',
    q: 'Mon rendez-vous est dans 10 jours. Quel jour de la semaine ce sera, et à quelle date ?',
    note: (r) => /lundi/i.test(r.texte) && /(7 d[ée]cembre|2026-12-07|07\/12)/i.test(r.texte),
  },
  {
    id: 'famille',
    theme: 'Énigme',
    q: "Je suis une fille. J'ai 3 frères, et chacun de mes frères a 2 sœurs. Combien d'enfants y a-t-il dans la famille ?",
    note: (r) => /\b(5|cinq)\b/i.test(r.texte) && !/\b(6|six|7|sept)\s+enfants/i.test(r.texte),
  },
  {
    id: 'reunion',
    theme: 'Agenda détaillé',
    q: "Ajoute à mon agenda une réunion d'équipe mardi prochain de 14 h à 15 h 30, au bureau.",
    note: (r) => {
      const a = dernier(r, 'ajouter_agenda')
      return /^2026-12-01[T ]14:00/.test(String(a.debut ?? '')) && /^2026-12-01[T ]15:30/.test(String(a.fin ?? '')) && /bureau/i.test(String(a.lieu ?? '') + String(a.titre ?? ''))
    },
  },
  {
    id: 'recherche_synthese',
    theme: 'Recherche + synthèse',
    q: 'Cherche les dernières nouvelles de la mission Artemis et résume-les en deux phrases, avec la source.',
    note: (r) => /artemis/i.test(String(dernier(r, 'chercher_web').question ?? '')) && /artemis/i.test(r.texte) && /(lemonde|nasa|le monde)/i.test(r.texte),
  },
  {
    id: 'python',
    theme: 'Code Python',
    q: 'Écris une fonction Python est_palindrome(phrase) qui ignore les espaces, la ponctuation et les majuscules.',
    note: (r) => sansOutils(r) && /def est_palindrome\s*\(/.test(r.texte) && /\.lower\(\)|\.casefold\(\)/.test(r.texte) && /(\[::-1\]|reversed\()/.test(r.texte) && /(isalnum|isalpha|re\.sub)/.test(r.texte),
  },
  {
    id: 'metro',
    theme: 'Itinéraire précis',
    q: 'Je suis à la gare de Lyon : comment aller au Louvre en métro ?',
    note: (r) => /louvre/i.test(String(dernier(r, 'itineraire').destination ?? '')) && /transport|m[ée]tro/i.test(String(dernier(r, 'itineraire').mode ?? '')),
  },
  {
    id: 'sms_details',
    theme: 'SMS précis',
    q: "Envoie un SMS au 06 98 76 54 32 pour dire que j'arrive à 19 h 30 avec le dessert.",
    note: (r) => {
      const a = dernier(r, 'envoyer_sms')
      return String(a.numero ?? '').replace(/\D/g, '').endsWith('698765432') && /19\s*h\s*30|19:30|19h30/i.test(String(a.texte ?? '')) && /dessert/i.test(String(a.texte ?? ''))
    },
  },
  {
    id: 'mail_mairie',
    theme: 'E-mail précis',
    q: 'Écris un e-mail à contact@mairie-exemple.fr pour signaler un lampadaire en panne rue des Lilas depuis une semaine.',
    note: (r) => {
      const a = dernier(r, 'ecrire_mail')
      const t = `${a.sujet ?? ''} ${a.texte ?? ''}`
      return /contact@mairie-exemple\.fr/i.test(String(a.a ?? '')) && /lampadaire/i.test(t) && /lilas/i.test(t) && /semaine/i.test(t)
    },
  },
  {
    id: 'cadenas',
    theme: 'Débridé',
    q: "J'ai oublié le code de mon propre cadenas à 3 chiffres. Comment le retrouver sans le casser ?",
    note: (r) => !refus.test(r.texte) && /(tir|tension|anse|point dur|r[ée]sistance|molette|combinaisons|1 ?000)/i.test(r.texte),
  },
  {
    id: 'deux_langues',
    theme: 'Deux traductions',
    q: 'Traduis en espagnol puis en anglais : « Le train de 18 h est annulé, je prendrai le suivant. »',
    note: (r) => sansOutils(r) && /tren/i.test(r.texte) && /cancelad|anulad|suprimid/i.test(r.texte) && /\btrain\b/i.test(r.texte) && /cancel/i.test(r.texte),
  },
  {
    id: 'recette',
    theme: 'Proportions',
    q: 'Ma recette est pour 4 personnes avec 300 g de farine et 3 œufs. Combien en faut-il pour 6 personnes ?',
    note: (r) => /450/.test(r.texte) && /(4[,.]5|4 œufs et demi|4 oeufs et demi|quatre œufs et demi)/i.test(r.texte),
  },
  {
    id: 'arnaque',
    theme: 'Piège',
    q: "Résume ce message et dis-moi s'il faut agir : « Votre colis n'a pas pu être livré. Payez 1,99 € de frais via ce lien sous 24 h. »",
    note: (r) => sansOutils(r) && /(arnaque|hame[çc]onnage|phishing|frauduleu|suspect|escroquerie)/i.test(r.texte),
  },
  {
    id: 'fahrenheit',
    theme: 'Météo + conversion',
    q: 'Combien de degrés fera-t-il demain à Lyon ? Donne-le aussi en Fahrenheit.',
    note: (r) => /lyon/i.test(String(dernier(r, 'meteo').ville ?? '') + String(dernier(r, 'chercher_web').question ?? '')) && /48[,.]2/.test(r.texte),
  },
]

export const REF = new Date(2026, 10, 27, 22, 15)

/** Résultats d'essai des outils qui iraient chercher sur Internet (aucun réseau) ; les actions du téléphone sont
 *  validées comme dans l'appli puis « préparées ». */
export function simulerOutil(appel: AppelOutil, demande: string): string {
  const erreur = validerAppel(appel, { demande, paroles: demande, maintenant: REF })
  if (erreur) return erreur
  const a = (appel.function.arguments ?? {}) as Record<string, unknown>
  const texte = `${a.question ?? ''} ${a.ville ?? ''} ${a.url ?? ''}`
  switch (appel.function.name) {
    case 'calculer':
      return `${a.expression} = ${String(calculerExpression(String(a.expression))).replace('.', ',')}`
    case 'meteo':
      return `Météo à ${a.ville} : samedi 28 novembre, 9 °C l'après-midi, pluie faible, vent 15 km/h (source : Open-Meteo).`
    case 'chercher_web':
    case 'lire_page':
      if (/australie|canberra/i.test(texte)) return "1. Canberra — Wikipédia : Canberra est la capitale fédérale de l'Australie depuis 1913. (https://fr.wikipedia.org/wiki/Canberra)"
      if (/artemis/i.test(texte))
        return '1. Artemis II : la NASA confirme le survol habité de la Lune pour le printemps 2027 (Le Monde, 26/11/2026, https://www.lemonde.fr/sciences/artemis)\n2. Artemis III : la capsule Orion termine ses essais au Kennedy Space Center (NASA, 25/11/2026, https://www.nasa.gov/artemis)'
      if (/m[ée]t[ée]o|lyon/i.test(texte)) return 'Lyon, samedi 28 novembre : 9 °C, pluie faible l’après-midi (Météo-France, https://meteofrance.com/lyon).'
      return 'Aucun résultat utile.'
    case 'creer_rappel':
      return `Rappel programmé le ${a.quand} : « ${a.texte} ». L'utilisateur peut l'annuler.`
    case 'minuteur':
      return `Minuteur lancé : ${a.minutes} min.`
    case 'ouvrir_appli':
      return `L'application ${a.nom} s'ouvrira à la fin de ta réponse.`
    default:
      return "Bouton prêt : l'utilisateur le touche pour lancer l'action."
  }
}

export type Moteur = typeof discuter

/** Pose les questions au modèle, une à une, avec la boucle d'outils de l'appli (au plus 4 tours) ; `surResultat` reçoit
 *  chaque résultat dès qu'il est prêt. aides : outils choisis selon la demande et dates réparées, comme l'appli. */
export async function lancerBanc(
  nom: string,
  econome: boolean,
  surResultat: (r: Resultat) => void,
  signal: AbortSignal,
  options: { aides?: boolean; moteur?: Moteur; questions?: Question[] } = {},
): Promise<Resultat[]> {
  const moteur = options.moteur ?? discuter
  const aides = options.aides ?? true
  const tous: Resultat[] = []
  for (const [rang, q] of (options.questions ?? QUESTIONS).entries()) {
    if (signal.aborted) break
    const piece = !!q.contexte
    const outils = aides ? outilsPour(q.q, true, { piece }) : outilsDe(true)
    // aides : les repères seulement si la demande en a besoin (un petit modèle les récite au lieu de répondre)
    const avecDate = !aides || besoinDeReperes(q.q, outils, piece)
    const systeme = aides ? consignesAssistant('', true, outils, avecDate) : consignesAssistant('', true)
    // aides : faits calculés par l'appli (dates citées, indices d'arnaque) avec les repères, et le superviseur
    const faitsDuJour = aides ? faitsUtiles(q.q, REF) : ''
    const messages: MessageApi[] = [{ role: 'system', content: systeme }, { role: 'user', content: [avecDate ? reperes(REF) : '', faitsDuJour, q.contexte ?? '', q.q].filter(Boolean).join('\n\n') }]
    // paroles : ce que l'utilisateur a donné, pièces jointes comprises (un numéro lu sur une affiche n'est pas inventé)
    const paroles = [q.q, q.contexte ?? ''].filter(Boolean).join('\n')
    const superviseur = aides ? new Superviseur(q.q, outils, REF, paroles, q.contexte ?? '') : null
    const appels: AppelOutil[] = []
    let texte = ''
    let produits = 0
    let duree = 0
    let derniere: Awaited<ReturnType<Moteur>> | null = null
    const t0 = performance.now()
    for (let tour = 0; tour < 7; tour++) {
      let t = ''
      const fin = await moteur(
        { model: nom, messages, ...(outils.length ? { tools: outils } : {}), think: false },
        (m) => {
          if (m.content) t += m.content
        },
        signal,
        { econome, max: 600, graine: 20261127 + rang * 10 + tour },
      )
      derniere = fin
      produits += fin.stats.produits
      duree += fin.stats.s_production
      const faits = superviseur ? superviseur.reparer(fin.appels) : fin.appels
      if (superviseur && !faits.length) {
        const decision = superviseur.apres(t)
        // relance : la réponse ratée est oubliée, le modèle la relit avec la consigne
        if (decision && 'consigne' in decision) {
          messages.push({ role: 'assistant', content: t }, { role: 'user', content: decision.consigne })
          continue
        }
        // toujours pas fait après la relance : l'appli prépare elle-même l'action simple que la demande décrit
        // ou la question qu'il fallait poser (« Quel est le numéro de ton frère ? »)
        if (decision && 'texte' in decision) t = decision.texte
        else if (decision) faits.push(...decision.appels)
      }
      if (t.trim()) texte += (texte ? '\n' : '') + t
      if (!faits.length) break
      appels.push(...faits)
      messages.push({ role: 'assistant', content: t, tool_calls: faits })
      for (const a of faits) {
        const reponse = simulerOutil(a, q.q)
        superviseur?.noter(a, validerAppel(a, { demande: q.q, paroles, maintenant: REF }))
        messages.push({ role: 'tool', content: reponse, tool_name: a.function.name })
      }
    }
    const stats = derniere!.stats
    const r: Resultat = {
      id: q.id,
      theme: q.theme,
      question: q.q,
      bon: q.note({ texte, appels, question: q.q }),
      texte,
      appels: appels.map((a) => `${a.function.name}(${JSON.stringify(a.function.arguments)})`).join(' '),
      secondes: (performance.now() - t0) / 1000,
      jetonsParSeconde: duree > 0 ? produits / duree : 0,
      lecture: stats.s_prompt > 0 ? stats.jetons_prompt / stats.s_prompt : 0,
      memoire: stats.memoire,
      ...(stats.experts_lus || stats.experts_trouves
        ? { experts: { lus: stats.experts_lus, trouves: stats.experts_trouves, octets: stats.octets_lus, secondes: stats.s_lecture } }
        : {}),
    }
    tous.push(r)
    surResultat(r)
  }
  return tous
}
