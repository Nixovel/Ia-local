// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outil « plan » de l'agent (modes Agent et Labo) : la liste d'étapes d'une tâche longue, que le modèle tient à jour et
 * que l'utilisateur voit avancer. Équivalent du « todowrite » d'OpenCode, mais au format qu'un petit modèle écrit le
 * mieux : une liste cochable en texte, une étape par ligne (« [ ] à faire », « [>] en cours », « [x] faite »).
 *
 * Lecture tolérante : puces et numéros devant, cases [ ] [x] [>] [~] [/], symboles ☐ ▶ ☑ ✅, et aussi le tableau JSON
 * d'objets que d'autres agents emploient ({content, status: pending|in_progress|completed}). Chaque appel remplace tout
 * le plan (comme todowrite). Exécuté dans l'interface : rien ne touche l'ordinateur, aucune validation.
 * Aucune dépendance au navigateur : testé par scripts/test-plan.mjs.
 */

export type EtatEtape = 'a_faire' | 'en_cours' | 'faite'
export type EtapePlan = { texte: string; etat: EtatEtape }

/** Étapes gardées au plus (au-delà : coupé, et dit). */
export const PLAN_ETAPES_MAX = 30
const TEXTE_MAX = 200

const SYMBOLE: Record<EtatEtape, string> = { faite: '☑', en_cours: '▶', a_faire: '☐' }

/** État d'après la marque d'une case « [ … ] » ; null si ce n'en est pas une. */
function etatDeMarque(m: string): EtatEtape | null {
  const c = m.trim().toLowerCase()
  if (c === '') return 'a_faire'
  if (/^[x✓✔✅]$/u.test(c)) return 'faite'
  if (/^[>~/.o*▶→➜⏳]$/u.test(c)) return 'en_cours'
  return null
}

/** État d'après un mot de statut (tableaux JSON des autres agents). */
function etatDeMot(s: unknown): EtatEtape {
  const m = String(s ?? '').trim().toLowerCase()
  if (/^(?:completed?|done|finished|faite?s?|termin[ée]e?s?|ok|x)$/.test(m)) return 'faite'
  if (/^(?:in[_ -]?progress|doing|active|started|running|en[_ -]?cours|current)$/.test(m)) return 'en_cours'
  return 'a_faire'
}

const propre = (t: string) => {
  const s = t.replace(/\s+/g, ' ').trim()
  return s.length > TEXTE_MAX ? `${s.slice(0, TEXTE_MAX)}…` : s
}

/** Une ligne de texte → une étape (null pour une ligne vide ou un simple titre « Plan : »). */
function lireLigne(brute: string): EtapePlan | null {
  let l = brute.trim()
  if (!l) return null
  // Puce ou numéro devant : « - », « * », « • », « 1. », « 1) »
  l = l.replace(/^(?:[-*•+]\s+|\d{1,3}[.)]\s+)/u, '')
  let etat: EtatEtape = 'a_faire'
  const caseM = l.match(/^\[([^\]]{0,2})\]\s*/u)
  if (caseM) {
    const e = etatDeMarque(caseM[1])
    if (e) {
      etat = e
      l = l.slice(caseM[0].length)
    }
  } else {
    const symM = l.match(/^([☐☑✅✔✓▶→➜⏳])️?\s*/u)
    if (symM) {
      etat = symM[1] === '☐' ? 'a_faire' : /[☑✅✔✓]/u.test(symM[1]) ? 'faite' : 'en_cours'
      l = l.slice(symM[0].length)
    }
  }
  l = propre(l)
  if (!l || /^plan\s*(?:\(.*\))?\s*:?$/i.test(l)) return null
  return { texte: l, etat }
}

/** Les étapes données à l'outil (« items » en texte, ou tableau de textes / d'objets). */
export function etapesDe(args: Record<string, unknown>): EtapePlan[] {
  const v = args.items ?? args.todos ?? args.steps ?? args.plan
  let etapes: EtapePlan[] = []
  if (typeof v === 'string') {
    // Tableau JSON écrit en texte par certains modèles
    const t = v.trim()
    if (t.startsWith('[') && t.endsWith(']') && /^\[\s*[{"]/.test(t)) {
      try {
        return etapesDe({ items: JSON.parse(t) })
      } catch {
        /* pas du JSON : liste en texte */
      }
    }
    etapes = v.replace(/\r\n?/g, '\n').split('\n').map(lireLigne).filter((e): e is EtapePlan => !!e)
  } else if (Array.isArray(v)) {
    for (const x of v) {
      if (typeof x === 'string') {
        const e = lireLigne(x)
        if (e) etapes.push(e)
      } else if (x && typeof x === 'object') {
        const o = x as Record<string, unknown>
        const texte = propre(String(o.content ?? o.texte ?? o.text ?? o.task ?? o.title ?? o.step ?? ''))
        if (texte) etapes.push({ texte, etat: etatDeMot(o.status ?? o.etat ?? o.state ?? (o.done === true ? 'done' : '')) })
      }
    }
  }
  return etapes
}

/** Le plan tel que le modèle et l'utilisateur le lisent : « Plan (2/5 faites) : » puis ☑ / ▶ / ☐ par étape. */
export function textePlan(etapes: EtapePlan[]): string {
  const faites = etapes.filter((e) => e.etat === 'faite').length
  return `Plan (${faites}/${etapes.length} faite${faites > 1 ? 's' : ''}) :\n${etapes.map((e) => `${SYMBOLE[e.etat]} ${e.texte}`).join('\n')}`
}

/** Avancement court, pour l'en-tête de l'appel dans l'interface : « 2/5 · Écrire la fonction ». */
export function avancementPlan(args: Record<string, unknown>): string {
  const etapes = etapesDe(args)
  if (!etapes.length) return ''
  const faites = etapes.filter((e) => e.etat === 'faite').length
  const cours = etapes.find((e) => e.etat === 'en_cours')
  return `${faites}/${etapes.length}${cours ? ` · ${cours.texte}` : faites === etapes.length ? ' · terminé' : ''}`
}

/** L'outil plan : relit la liste, la renvoie mise en forme, avec une note seulement quand elle aide. */
export function executerPlan(args: Record<string, unknown>): { ok: boolean; output: string } {
  let etapes = etapesDe(args)
  if (!etapes.length)
    return {
      ok: false,
      output: 'Plan vide : donne dans « items » la liste complète, une étape par ligne, chacune commençant par [ ] (à faire), [>] (en cours) ou [x] (faite).',
    }
  const notes: string[] = []
  if (etapes.length > PLAN_ETAPES_MAX) {
    notes.push(`Plan coupé à ${PLAN_ETAPES_MAX} étapes : regroupe les petites étapes.`)
    etapes = etapes.slice(0, PLAN_ETAPES_MAX)
  }
  const enCours = etapes.filter((e) => e.etat === 'en_cours').length
  const faites = etapes.filter((e) => e.etat === 'faite').length
  if (enCours > 1) notes.push('Une seule étape devrait être en cours à la fois : termine-la ([x]) avant de passer à la suivante.')
  if (faites === etapes.length) notes.push('Toutes les étapes sont faites : vérifie le résultat, puis résume à l’utilisateur ce que tu as fait.')
  return { ok: true, output: textePlan(etapes) + (notes.length ? `\n\n(${notes.join(' ')})` : '') }
}
