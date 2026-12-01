// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le rôle de serveur.py et de Strata pour le moteur de poche : ce qui se fait en texte, avant et après le calcul.
 * Portage du moteur du Mac (moteur/lumen_moteur), même comportement :
 *  - partitionner, decouper : tokeniseurs/commun.py (jetons spéciaux isolés du plus long au plus court, puis
 *    pré-découpage de la famille, « qwen35 » ou « qwen2 » (Qwen3), trous gardés) ; le BPE de chaque morceau est fait
 *    par le moteur natif ;
 *  - gabaritQwen35, gabaritQwen3 : les gabarits de discussion inscrits dans les fichiers Qwen3.5 et Qwen3
 *    (tokenizer.chat_template), outils en JSON comme le tojson de gabarit.py (sans échappement HTML, séparateurs
 *    « , » et « : » de Python) ;
 *  - Decoupeur, lireAppelOutil, lireAppelsJson : outils_appel/qwen35.py, qwen2.py et commun.py (réflexion <think>,
 *    appels <tool_call> en XML pour Qwen3.5, en JSON pour Qwen3).
 */

// ---------- pré-découpage (tokeniseurs/decoupages.py, QWEN35) : \s de Python (White_Space d'Unicode)
const S = '\\t\\n\\v\\f\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000'
const QWEN35 = new RegExp(
  [
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    '[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+',
    '\\p{N}',
    ` ?[^${S}\\p{L}\\p{M}\\p{N}]+[\\r\\n]*`,
    `[${S}]*[\\r\\n]+`,
    `[${S}]+(?![^${S}])`,
    `[${S}]+`,
  ].join('|'),
  'gu',
)

// Qwen2 et Qwen3 (QWEN2) : les lettres n'emportent pas leurs marques (\p{M})
const QWEN2 = new RegExp(
  [
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    '[^\\r\\n\\p{L}\\p{N}]?\\p{L}+',
    '\\p{N}',
    ` ?[^${S}\\p{L}\\p{N}]+[\\r\\n]*`,
    `[${S}]*[\\r\\n]+`,
    `[${S}]+(?![^${S}])`,
    `[${S}]+`,
  ].join('|'),
  'gu',
)

// Gemma 4 (tokeniseurs/gemma4.py) : les espaces sont déjà écrits « ▁ » ; suites de retours à la ligne et le reste
const GEMMA4 = /[^\n]+|[\n]+/gu
const METAESPACE = '\u2581'

/** Famille de pré-découpage (tokenizer.ggml.pre du modèle, ou son architecture pour Gemma 4) */
export type Famille = 'qwen35' | 'qwen2' | 'gemma4'
const MOTIFS: Record<Famille, RegExp> = { qwen35: QWEN35, qwen2: QWEN2, gemma4: GEMMA4 }
export const familleDe = (pre: string, architecture = ''): Famille =>
  architecture === 'gemma4' ? 'gemma4' : pre === 'qwen2' || pre === 'deepseek-r1-qwen' ? 'qwen2' : 'qwen35'

/** Jetons spéciaux à isoler : [texte, identifiant], les plus longs d'abord (jetons_a_isoler). */
export function aIsoler(speciaux: Record<string, number>): [string, number][] {
  return Object.entries(speciaux)
    .filter(([t]) => t)
    .sort((a, b) => b[0].length - a[0].length || a[1] - b[1])
}

/** Texte → morceaux de texte et jetons spéciaux (partitionner). */
export function partitionner(texte: string, isoles: [string, number][]): (string | number)[] {
  let morceaux: (string | number)[] = texte ? [texte] : []
  for (const [motif, id] of isoles) {
    if (!morceaux.some((m) => typeof m === 'string' && m.includes(motif))) continue
    const nouveaux: (string | number)[] = []
    for (const m of morceaux) {
      if (typeof m !== 'string' || !m.includes(motif)) {
        nouveaux.push(m)
        continue
      }
      m.split(motif).forEach((bout, k) => {
        if (k) nouveaux.push(id)
        if (bout) nouveaux.push(bout)
      })
    }
    morceaux = nouveaux
  }
  return morceaux
}

/** Pré-découpage d'un morceau de texte ; ce que l'expression ne reconnaît pas reste un morceau (decouper). */
export function decouper(texte: string, famille: Famille = 'qwen35'): string[] {
  const sortie: string[] = []
  let pos = 0
  for (const x of texte.matchAll(MOTIFS[famille])) {
    const debut = x.index ?? 0
    if (debut > pos) sortie.push(texte.slice(pos, debut))
    if (x[0]) sortie.push(x[0])
    pos = debut + x[0].length
  }
  if (pos < texte.length) sortie.push(texte.slice(pos))
  return sortie
}

/** Ce que le moteur natif reçoit : morceaux pré-découpés (chaînes) et jetons spéciaux (nombres). */
export const morceauxPour = (texte: string, isoles: [string, number][], famille: Famille = 'qwen35'): (string | number)[] =>
  partitionner(texte, isoles).flatMap((m): (string | number)[] =>
    typeof m === 'number' ? [m] : decouper(famille === 'gemma4' ? m.replaceAll(' ', METAESPACE) : m, famille),
  )

// ---------- gabarit de discussion de Qwen3.5

/** JSON comme json.dumps(…, ensure_ascii=False) de Python : séparateurs « , » et « : ». */
export function jsonPython(v: unknown): string {
  if (v === null || v === undefined) return 'null'
  if (Array.isArray(v)) return `[${v.map(jsonPython).join(', ')}]`
  if (typeof v === 'object')
    return `{${Object.entries(v as Record<string, unknown>)
      .map(([k, x]) => `${JSON.stringify(k)}: ${jsonPython(x)}`)
      .join(', ')}}`
  return JSON.stringify(v)
}

/** Valeur d'un argument d'outil comme le gabarit l'écrit : objets et listes en JSON, le reste par str() de Python. */
const valeurArgument = (v: unknown) =>
  v !== null && typeof v === 'object' ? jsonPython(v) : typeof v === 'boolean' ? (v ? 'True' : 'False') : v === null ? 'None' : String(v)

export type MessageGabarit = {
  role: string
  content: string
  thinking?: string
  tool_calls?: { function: { name: string; arguments: unknown } }[]
  tool_name?: string
}

const REPONSE_OUTIL = /^<tool_response>[\s\S]*<\/tool_response>$/

/** Le prompt : consignes (et outils), messages, puis l'invite de réponse (avec ou sans réflexion). `stable` : le début
 *  qui ne change pas d'une demande à l'autre (consignes et outils), où le moteur prend un instantané. */
export function gabaritQwen35(messages: MessageGabarit[], outils: unknown[] | null, reflexion: boolean): { prompt: string; stable: string } {
  if (!messages.length) throw new Error('Aucun message')
  let systeme = ''
  if (outils?.length) {
    systeme +=
      '<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>' +
      outils.map((o) => `\n${jsonPython(o)}`).join('') +
      '\n</tools>' +
      '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>'
    if (messages[0].role === 'system') {
      const c = messages[0].content.trim()
      if (c) systeme += `\n\n${c}`
    }
    systeme += '<|im_end|>\n'
  } else if (messages[0].role === 'system') {
    systeme += `<|im_start|>system\n${messages[0].content.trim()}<|im_end|>\n`
  }
  // dernière vraie question de l'utilisateur (pas une réponse d'outil)
  let derniere = -1
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (m.role === 'user' && !REPONSE_OUTIL.test(m.content.trim())) {
      derniere = i
      break
    }
  }
  if (derniere < 0) throw new Error('Aucune question dans la discussion')
  let corps = ''
  messages.forEach((m, i) => {
    let contenu = m.content.trim()
    if (m.role === 'system') {
      if (i) throw new Error('Les consignes doivent venir en premier')
    } else if (m.role === 'user') {
      corps += `<|im_start|>user\n${contenu}<|im_end|>\n`
    } else if (m.role === 'assistant') {
      let raisonnement = typeof m.thinking === 'string' ? m.thinking : ''
      if (typeof m.thinking !== 'string' && contenu.includes('</think>')) {
        raisonnement = contenu.split('</think>')[0].replace(/\n+$/, '').split('<think>').pop()!.replace(/^\n+/, '')
        contenu = contenu.split('</think>').pop()!.replace(/^\n+/, '')
      }
      raisonnement = raisonnement.trim()
      corps += i > derniere ? `<|im_start|>assistant\n<think>\n${raisonnement}\n</think>\n\n${contenu}` : `<|im_start|>assistant\n${contenu}`
      ;(m.tool_calls ?? []).forEach((a, k) => {
        const f = a.function
        corps += k ? '\n<tool_call>\n' : contenu.trim() ? '\n\n<tool_call>\n' : '<tool_call>\n'
        corps += `<function=${f.name}>\n`
        const args = f.arguments && typeof f.arguments === 'object' ? (f.arguments as Record<string, unknown>) : {}
        for (const [cle, valeur] of Object.entries(args)) corps += `<parameter=${cle}>\n${valeurArgument(valeur)}\n</parameter>\n`
        corps += '</function>\n</tool_call>'
      })
      corps += '<|im_end|>\n'
    } else if (m.role === 'tool') {
      const avant = messages[i - 1]
      if (avant && avant.role !== 'tool') corps += '<|im_start|>user'
      corps += `\n<tool_response>\n${contenu}\n</tool_response>`
      const apres = messages[i + 1]
      if (!apres || apres.role !== 'tool') corps += '<|im_end|>\n'
    } else throw new Error(`Rôle de message inconnu : ${m.role}`)
  })
  corps += `<|im_start|>assistant\n${reflexion ? '<think>\n' : '<think>\n\n</think>\n\n'}`
  return { prompt: systeme + corps, stable: systeme }
}

// ---------- gabarit de discussion de Qwen3 (et Qwen3 à experts)

const finSans = (t: string, c: string) => {
  let f = t.length
  while (f > 0 && c.includes(t[f - 1])) f--
  return t.slice(0, f)
}
const debutSans = (t: string, c: string) => {
  let d = 0
  while (d < t.length && c.includes(t[d])) d++
  return t.slice(d)
}

/** Le gabarit inscrit dans les fichiers Qwen3 : consignes PUIS outils dans le message système, appels en JSON,
 *  réflexion que le modèle ouvre lui-même (sans réflexion : « <think>\n\n</think>\n\n » d'avance). */
export function gabaritQwen3(messages: MessageGabarit[], outils: unknown[] | null, reflexion: boolean): { prompt: string; stable: string } {
  if (!messages.length) throw new Error('Aucun message')
  let systeme = ''
  if (outils?.length) {
    systeme += '<|im_start|>system\n'
    if (messages[0].role === 'system') systeme += `${messages[0].content}\n\n`
    systeme +=
      '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' +
      outils.map((o) => `\n${jsonPython(o)}`).join('') +
      '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
  } else if (messages[0].role === 'system') {
    systeme += `<|im_start|>system\n${messages[0].content}<|im_end|>\n`
  }
  // dernière vraie question (pas une réponse d'outil) ; à défaut, le dernier message
  let derniere = messages.length - 1
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (m.role === 'user' && !(m.content.includes('<tool_response>') && m.content.includes('</tool_response>'))) {
      derniere = i
      break
    }
  }
  let corps = ''
  messages.forEach((m, i) => {
    if (m.role === 'user' || (m.role === 'system' && i > 0)) {
      corps += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`
    } else if (m.role === 'assistant') {
      let contenu = m.content
      let raisonnement = ''
      if (typeof m.thinking === 'string') raisonnement = m.thinking
      else if (m.content.includes('</think>')) {
        contenu = debutSans(m.content.split('</think>').pop()!, '\n')
        raisonnement = debutSans(finSans(m.content.split('</think>')[0], '\n').split('<think>').pop()!, '\n')
      }
      if (i > derniere && (i === messages.length - 1 || raisonnement))
        corps += `<|im_start|>assistant\n<think>\n${debutSans(finSans(raisonnement, '\n'), '\n')}\n</think>\n\n${debutSans(contenu, '\n')}`
      else corps += `<|im_start|>assistant\n${contenu}`
      ;(m.tool_calls ?? []).forEach((a, k) => {
        if (k || contenu) corps += '\n'
        const f = a.function
        const args = typeof f.arguments === 'string' ? f.arguments : jsonPython(f.arguments ?? {})
        corps += `<tool_call>\n{"name": "${f.name}", "arguments": ${args}}\n</tool_call>`
      })
      corps += '<|im_end|>\n'
    } else if (m.role === 'tool') {
      if (!i || messages[i - 1].role !== 'tool') corps += '<|im_start|>user'
      corps += `\n<tool_response>\n${m.content}\n</tool_response>`
      if (i === messages.length - 1 || messages[i + 1].role !== 'tool') corps += '<|im_end|>\n'
    } else if (m.role !== 'system') throw new Error(`Rôle de message inconnu : ${m.role}`)
  })
  corps += `<|im_start|>assistant\n${reflexion ? '' : '<think>\n\n</think>\n\n'}`
  return { prompt: systeme + corps, stable: systeme }
}

// ---------- gabarit de discussion de Gemma 4

const GUILLEMET = '<|"|>'
/** Tri des clés comme dictsort de Jinja (sans tenir compte de la casse) */
const triees = (o: Record<string, unknown>) =>
  Object.entries(o).sort(([a], [b]) => (a.toLowerCase() < b.toLowerCase() ? -1 : a.toLowerCase() > b.toLowerCase() ? 1 : 0))

/** format_argument du gabarit : chaînes entre <|"|>, objets aux clés triées, listes, le reste tel quel */
function argumentGemma(v: unknown, clesEntreGuillemets = true): string {
  if (typeof v === 'string') return GUILLEMET + v + GUILLEMET
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (Array.isArray(v)) return `[${v.map((x) => argumentGemma(x, clesEntreGuillemets)).join(',')}]`
  if (v && typeof v === 'object')
    return `{${triees(v as Record<string, unknown>)
      .map(([k, x]) => `${clesEntreGuillemets ? GUILLEMET + k + GUILLEMET : k}:${argumentGemma(x, clesEntreGuillemets)}`)
      .join(',')}}`
  return v === null || v === undefined ? 'None' : String(v)
}

type Schema = { type?: string; description?: string; enum?: unknown[]; items?: Record<string, unknown>; properties?: Record<string, Schema>; required?: string[]; nullable?: boolean }
const MAJ = (t: unknown) => String(t ?? '').toUpperCase()

/** format_parameters du gabarit */
function parametresGemma(proprietes: Record<string, Schema>, filtrer = false): string {
  const standard = ['description', 'type', 'properties', 'required', 'nullable']
  let s = ''
  let premier = true
  for (const [cle, v] of triees(proprietes) as [string, Schema][]) {
    if (filtrer && standard.includes(cle)) continue
    if (!premier) s += ','
    premier = false
    s += `${cle}:{`
    let virgule = false
    const sep = () => {
      if (virgule) s += ','
      virgule = true
    }
    if (v.description) {
      s += `description:${GUILLEMET}${v.description}${GUILLEMET}`
      virgule = true
    }
    if (MAJ(v.type) === 'STRING') {
      if (v.enum?.length) {
        sep()
        s += `enum:${argumentGemma(v.enum)}`
      }
    } else if (MAJ(v.type) === 'ARRAY' && v.items && typeof v.items === 'object' && Object.keys(v.items).length) {
      sep()
      s += 'items:{'
      let p2 = true
      for (const [k2, x2] of triees(v.items)) {
        if (x2 === null || x2 === undefined) continue
        if (!p2) s += ','
        p2 = false
        if (k2 === 'properties') s += `properties:{${x2 && typeof x2 === 'object' ? parametresGemma(x2 as Record<string, Schema>) : ''}}`
        else if (k2 === 'required') s += `required:[${(x2 as string[]).map((r) => GUILLEMET + r + GUILLEMET).join(',')}]`
        else if (k2 === 'type') s += `type:${argumentGemma(typeof x2 === 'string' ? x2.toUpperCase() : (x2 as string[]).map(MAJ))}`
        else s += `${k2}:${argumentGemma(x2)}`
      }
      s += '}'
    }
    if (v.nullable) {
      sep()
      s += 'nullable:true'
    }
    if (MAJ(v.type) === 'OBJECT') {
      if (v.properties && typeof v.properties === 'object') {
        sep()
        s += `properties:{${parametresGemma(v.properties)}}`
      } else {
        sep()
        s += `properties:{${parametresGemma(v as Record<string, Schema>, true)}}`
      }
      if (v.required?.length) {
        sep()
        s += `required:[${v.required.map((r) => GUILLEMET + r + GUILLEMET).join(',')}]`
      }
    }
    sep()
    s += `type:${GUILLEMET}${MAJ(v.type)}${GUILLEMET}}`
  }
  return s
}

/** format_function_declaration du gabarit */
function declarationGemma(outil: unknown): string {
  const f = ((outil as { function?: unknown }).function ?? outil) as { name: string; description?: string; parameters?: Schema }
  let s = `declaration:${f.name}{description:${GUILLEMET}${f.description ?? ''}${GUILLEMET}`
  const p = f.parameters
  if (p && Object.keys(p).length) {
    s += ',parameters:{'
    if (p.properties && Object.keys(p.properties).length) s += `properties:{${parametresGemma(p.properties)}},`
    if (p.required?.length) s += `required:[${p.required.map((r) => GUILLEMET + r + GUILLEMET).join(',')}],`
    if (p.type) s += `type:${GUILLEMET}${MAJ(p.type)}${GUILLEMET}}`
  }
  return `${s}}`.trim()
}

/** strip_thinking du gabarit : retire les canaux <|channel>…<channel|> */
const sansReflexion = (t: string) =>
  t
    .split('<channel|>')
    .map((part) => (part.includes('<|channel>') ? part.split('<|channel>')[0] : part))
    .join('')
    .trim()

/** Le gabarit inscrit dans les fichiers Gemma 4 : tours <|turn>rôle … <turn|>, outils déclarés dans le tour système,
 *  appels <|tool_call>call:nom{…}<tool_call|> et réponses <|tool_response>…<tool_response|> dans le tour du modèle ;
 *  sans réflexion, un canal de pensée vide à la fin. La réponse d'un outil reprend le nom de l'appel de même rang. */
export function gabaritGemma4(messages: MessageGabarit[], outils: unknown[] | null, reflexion: boolean): { prompt: string; stable: string } {
  if (!messages.length) throw new Error('Aucun message')
  let systeme = '<bos>'
  let suite = messages
  let precedent: string | null = null
  if (reflexion || outils?.length || messages[0].role === 'system') {
    systeme += '<|turn>system\n'
    if (reflexion) {
      systeme += '<|think|>\n'
      precedent = 'think'
    }
    if (messages[0].role === 'system') {
      systeme += messages[0].content.trim()
      suite = messages.slice(1)
    }
    if (outils?.length) {
      for (const o of outils) systeme += `<|tool>${declarationGemma(o)}<tool|>`
      precedent = 'tool'
    }
    systeme += '<turn|>\n'
  }
  let derniereQuestion = -1
  suite.forEach((m, i) => {
    if (m.role === 'user') derniereQuestion = i
  })
  let corps = ''
  suite.forEach((m, i) => {
    if (m.role === 'tool') return
    precedent = null
    const role = m.role === 'assistant' ? 'model' : m.role
    let avant: string | null = null
    for (let j = i - 1; j >= 0; j--)
      if (suite[j].role !== 'tool') {
        avant = suite[j].role
        break
      }
    if (!(role === 'model' && avant === 'assistant')) corps += `<|turn>${role}\n`
    const appels = m.tool_calls ?? []
    if (m.thinking && i > derniereQuestion && appels.length) corps += `<|channel>thought\n${m.thinking}\n<channel|>`
    for (const a of appels) {
      const f = a.function
      const args =
        typeof f.arguments === 'string'
          ? f.arguments
          : triees((f.arguments ?? {}) as Record<string, unknown>)
              .map(([k, v]) => `${k}:${argumentGemma(v, false)}`)
              .join(',')
      corps += `<|tool_call>call:${f.name}{${args}}<tool_call|>`
      precedent = 'tool_call'
    }
    let reponses = false
    if (appels.length)
      for (let k = i + 1, rang = 0; k < suite.length && suite[k].role === 'tool'; k++, rang++) {
        const nom = suite[k].tool_name ?? appels[Math.min(rang, appels.length - 1)]?.function.name ?? 'unknown'
        corps += `<|tool_response>response:${nom}{value:${argumentGemma(suite[k].content, false)}}<tool_response|>`
        reponses = true
        precedent = 'tool_response'
      }
    const contenu = role === 'model' ? sansReflexion(m.content) : m.content.trim()
    corps += contenu
    if (precedent === 'tool_call' && !reponses) corps += '<|tool_response>'
    else if (!(reponses && !contenu.trim())) corps += '<turn|>\n'
  })
  if (precedent !== 'tool_response' && precedent !== 'tool_call') corps += `<|turn>model\n${reflexion ? '' : '<|channel>thought\n<channel|>'}`
  return { prompt: systeme + corps, stable: systeme }
}

// ---------- analyse de la sortie (outils_appel/qwen35.py)

export type AppelLu = { name: string; arguments: Record<string, unknown> }
export type Evenement = ['texte' | 'reflexion', string] | ['outil', AppelLu]

const RE_FONCTION = /<function=([^>\n]+)>([\s\S]*?)(?:<\/function>|$)/
const RE_PARAMETRE = /<parameter=([^>\n]+)>\n?([\s\S]*?)\n?<\/parameter>/g
const NON_TEXTE = new Set(['integer', 'number', 'boolean', 'object', 'array', 'null'])

/** « <function=meteo>\n<parameter=ville>\nLyon\n</parameter>\n</function> » → {name, arguments}. */
type OutilDecrit = { function?: { name?: string; parameters?: { properties?: Record<string, { type?: string }> } } }

/** Appel sans « <function=nom> » (petit modèle) : le seul outil proposé qui a tous ces paramètres. */
function outilDesParametres(texte: string, outils: unknown[] | null): string | null {
  const cles = [...texte.matchAll(/<parameter=([^>\n]+)>/g)].map((p) => p[1].trim())
  if (!cles.length) return null
  const possibles = ((outils ?? []) as OutilDecrit[]).filter((o) => {
    const proprietes = o.function?.parameters?.properties ?? {}
    return cles.every((c) => c in proprietes)
  })
  return possibles.length === 1 ? (possibles[0].function?.name ?? null) : null
}

export function lireAppelOutil(texte: string, outils: unknown[] | null): AppelLu | null {
  let m = RE_FONCTION.exec(texte)
  if (!m) {
    const nom = outilDesParametres(texte, outils)
    if (!nom) return null
    m = RE_FONCTION.exec(`<function=${nom}>${texte}`)
    if (!m) return null
  }
  const nom = m[1].trim()
  const types: Record<string, string | undefined> = {}
  for (const o of (outils ?? []) as { function?: { name?: string; parameters?: { properties?: Record<string, { type?: string }> } } }[]) {
    const f = o.function ?? (o as never)
    if (f?.name === nom) for (const [k, v] of Object.entries(f.parameters?.properties ?? {})) types[k] = v?.type
  }
  const args: Record<string, unknown> = {}
  for (const p of m[2].matchAll(RE_PARAMETRE)) {
    const cle = p[1].trim()
    if (NON_TEXTE.has(types[cle] ?? '')) {
      try {
        args[cle] = JSON.parse(p[2])
        continue
      } catch {
        /* texte brut */
      }
    }
    args[cle] = p[2]
  }
  return { name: nom, arguments: args }
}

// ---------- appels écrits en JSON (outils_appel/commun.py : objets_json, appel_json, appels_json)

const BLANC = /\s/

/** Fin de la valeur JSON qui commence à i (comme raw_decode : la suite peut être autre chose), -1 si illisible. */
function finValeur(t: string, i: number): number {
  const c = t[i]
  if (c === '{' || c === '[') {
    let profondeur = 0
    let chaine = false
    for (let j = i; j < t.length; j++) {
      const x = t[j]
      if (chaine) {
        if (x === '\\') j++
        else if (x === '"') chaine = false
      } else if (x === '"') chaine = true
      else if (x === '{' || x === '[') profondeur++
      else if ((x === '}' || x === ']') && --profondeur === 0) return j + 1
    }
    return -1
  }
  if (c === '"') {
    for (let j = i + 1; j < t.length; j++) {
      if (t[j] === '\\') j++
      else if (t[j] === '"') return j + 1
    }
    return -1
  }
  const m = /^(?:-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)/.exec(t.slice(i))
  return m ? i + m[0].length : -1
}

/** Suite de valeurs JSON séparées par des blancs, « ; » ou « , » ; null si le texte n'est pas que cela. */
function valeursJson(texte: string): unknown[] | null {
  const valeurs: unknown[] = []
  let i = 0
  for (;;) {
    while (i < texte.length && (BLANC.test(texte[i]) || texte[i] === ';' || texte[i] === ',')) i++
    if (i >= texte.length) return valeurs
    const fin = finValeur(texte, i)
    if (fin < 0) return null
    try {
      valeurs.push(JSON.parse(texte.slice(i, fin)))
    } catch {
      return null
    }
    i = fin
  }
}

const estObjet = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

/** {"name", "arguments" | "parameters" | "args"} (ou {"function": {…}}) → appel ; null si ce n'en est pas un. */
function appelJson(objet: unknown): AppelLu | null {
  if (!estObjet(objet)) return null
  const f = estObjet(objet.function) ? objet.function : objet
  const nom = f.name
  if (typeof nom !== 'string' || !nom.trim()) return null
  let args: unknown = 'arguments' in f ? f.arguments : 'parameters' in f ? f.parameters : 'args' in f ? f.args : {}
  if (typeof args === 'string') {
    try {
      args = JSON.parse(args || '{}')
    } catch {
      return null
    }
  }
  if (args === null || args === undefined) args = {}
  return estObjet(args) ? { name: nom, arguments: args } : null
}

/** Tous les appels d'un bloc JSON (un objet, plusieurs, ou une liste) ; [] si un seul morceau n'en est pas un. */
export function lireAppelsJson(texte: string): AppelLu[] {
  const valeurs = valeursJson(texte.trim())
  if (!valeurs?.length) return []
  const appels: AppelLu[] = []
  for (const v of valeurs)
    for (const x of Array.isArray(v) ? v : [v]) {
      const a = appelJson(x)
      if (!a) return []
      appels.push(a)
    }
  return appels
}

/**
 * Reçoit les jetons produits (identifiant et texte UTF-8 complet) et rend des évènements : réflexion, texte, appel
 * d'outil. Chaque segment commence sans blancs ; les blancs de fin attendent qu'un texte les suive (DecoupeurBase).
 */
export class Decoupeur {
  private mode: 'texte' | 'reflexion' | 'outil'
  private debut = true
  private retenue = ''
  private outil = ''
  private ids: { think: number; finThink: number; appel: number; finAppel: number }
  private speciaux: Set<number>
  private outils: unknown[] | null
  private format: 'xml' | 'json'
  constructor(
    ids: { think: number; finThink: number; appel: number; finAppel: number },
    speciaux: Set<number>,
    reflexionOuverte: boolean,
    outils: unknown[] | null,
    format: 'xml' | 'json' = 'xml',
  ) {
    this.ids = ids
    this.speciaux = speciaux
    this.outils = outils
    this.format = format
    this.mode = reflexionOuverte ? 'reflexion' : 'texte'
  }

  /** Appel écrit dans le texte sans le jeton <tool_call> (petits modèles) : le texte est retenu tant qu'il peut être le
   *  début de « <function= » ou « <parameter= », et l'appel est lu comme s'il était balisé. */
  private attente = ''
  private static MARQUES = ['<function=', '<parameter=']

  private texte(morceau: string): Evenement[] {
    if (this.mode === 'outil') {
      this.outil += morceau
      return []
    }
    if (this.mode === 'texte' && this.format === 'xml') {
      const tout = this.attente + morceau
      this.attente = ''
      const positions = Decoupeur.MARQUES.map((x) => tout.indexOf(x)).filter((i) => i >= 0)
      if (positions.length) {
        const i = Math.min(...positions)
        const sortie = this.emettre(tout.slice(0, i))
        this.mode = 'outil'
        this.debut = true
        this.retenue = ''
        this.outil = tout.slice(i)
        return sortie
      }
      let k = 0
      for (const x of Decoupeur.MARQUES)
        for (let n = Math.min(x.length - 1, tout.length); n > k; n--) if (tout.endsWith(x.slice(0, n))) k = n
      this.attente = tout.slice(tout.length - k)
      morceau = tout.slice(0, tout.length - k)
    }
    return this.emettre(morceau)
  }

  private emettre(morceau: string): Evenement[] {
    if (this.debut) {
      morceau = morceau.trimStart()
      if (!morceau) return []
      this.debut = false
    }
    morceau = this.retenue + morceau
    const coeur = morceau.trimEnd()
    this.retenue = morceau.slice(coeur.length)
    return coeur ? [[this.mode === 'reflexion' ? 'reflexion' : 'texte', coeur]] : []
  }

  private changer(mode: 'texte' | 'reflexion' | 'outil'): Evenement[] {
    const reste = this.attente && this.mode !== 'outil' ? this.emettre(this.attente) : []
    this.attente = ''
    this.mode = mode
    this.debut = true
    this.retenue = ''
    return reste
  }

  private appels(): Evenement[] {
    const lus = this.format === 'json' ? lireAppelsJson(this.outil) : [lireAppelOutil(this.outil, this.outils)].filter((a): a is AppelLu => !!a)
    return lus.length ? lus.map((a): Evenement => ['outil', a]) : [['texte', this.outil]]
  }

  ajouter(id: number, texte: string): Evenement[] {
    if (id === this.ids.think) return this.changer('reflexion')
    if (id === this.ids.finThink) return this.changer('texte')
    if (id === this.ids.appel) {
      const sortie = this.changer('outil')
      this.outil = ''
      return sortie
    }
    if (id === this.ids.finAppel) {
      if (this.mode !== 'outil') return [] // « </tool_call> » isolé : rien à refermer
      const sortie = this.appels()
      this.changer('texte')
      return sortie
    }
    if (this.speciaux.has(id)) return []
    return this.texte(texte)
  }

  finir(): Evenement[] {
    if (this.mode === 'outil' && this.outil) return this.appels()
    const reste = this.attente ? this.emettre(this.attente) : []
    this.attente = ''
    return reste
  }
}

// ---------- analyse de la sortie de Gemma 4 (outils_appel/gemma4.py)

const blancs = (t: string, i: number) => {
  while (i < t.length && /\s/.test(t[i])) i++
  return i
}

/** Une valeur à la position i → [valeur, position après elle] ; lève une erreur si elle est mal formée. */
function valeurGemma(t: string, i: number): [unknown, number] {
  i = blancs(t, i)
  if (t.startsWith(GUILLEMET, i)) {
    const fin = t.indexOf(GUILLEMET, i + GUILLEMET.length)
    if (fin < 0) throw new Error('chaîne non refermée')
    return [t.slice(i + GUILLEMET.length, fin), fin + GUILLEMET.length]
  }
  if (t.startsWith('{', i)) {
    const objet: Record<string, unknown> = {}
    i = blancs(t, i + 1)
    if (t.startsWith('}', i)) return [objet, i + 1]
    for (;;) {
      i = blancs(t, i)
      let cle: string
      if (t.startsWith(GUILLEMET, i)) [cle, i] = valeurGemma(t, i) as [string, number]
      else {
        const dp = t.indexOf(':', i)
        if (dp < 0) throw new Error('clé sans valeur')
        cle = t.slice(i, dp).trim()
        i = dp
      }
      i = blancs(t, i)
      if (!t.startsWith(':', i) || !cle) throw new Error('clé mal formée')
      ;[objet[cle], i] = valeurGemma(t, i + 1)
      i = blancs(t, i)
      if (t.startsWith(',', i)) i++
      else if (t.startsWith('}', i)) return [objet, i + 1]
      else throw new Error('objet mal formé')
    }
  }
  if (t.startsWith('[', i)) {
    const liste: unknown[] = []
    i = blancs(t, i + 1)
    if (t.startsWith(']', i)) return [liste, i + 1]
    for (;;) {
      const [v, j] = valeurGemma(t, i)
      liste.push(v)
      i = blancs(t, j)
      if (t.startsWith(',', i)) i++
      else if (t.startsWith(']', i)) return [liste, i + 1]
      else throw new Error('liste mal formée')
    }
  }
  let fin = i
  while (fin < t.length && !',}]'.includes(t[fin])) fin++
  const brut = t.slice(i, fin).trim()
  if (!brut) throw new Error('valeur vide')
  try {
    return [JSON.parse(brut), fin]
  } catch {
    return [brut, fin]
  }
}

/** « call:nom{cle:<|"|>…<|"|>,n:3} » → appel ; null si illisible. */
export function lireAppelGemma4(texte: string): AppelLu | null {
  let t = texte.trim()
  if (t.startsWith('call:')) t = t.slice(5)
  const acc = t.indexOf('{')
  const nom = (acc >= 0 ? t.slice(0, acc) : t).trim()
  if (!nom || /\s/.test(nom)) return null
  if (acc < 0) return { name: nom, arguments: {} }
  try {
    const [args, fin] = valeurGemma(t, acc)
    if (t.slice(fin).trim() || !args || typeof args !== 'object' || Array.isArray(args)) return null
    return { name: nom, arguments: args as Record<string, unknown> }
  } catch {
    return null
  }
}

/** Modes : texte, reflexion, canal (nom du canal jusqu'au retour à la ligne : caché), outil (caché). */
export class DecoupeurGemma4 {
  private mode: 'texte' | 'reflexion' | 'canal' | 'outil'
  private debut = true
  private retenue = ''
  private outil: string
  private ids: { canal: number; finCanal: number; appel: number; finAppel: number; guillemet: number }
  private speciaux: Set<number>
  constructor(
    ids: { canal: number; finCanal: number; appel: number; finAppel: number; guillemet: number },
    speciaux: Set<number>,
    mode: 'texte' | 'reflexion' | 'canal' = 'texte',
    canal = '',
  ) {
    this.ids = ids
    this.speciaux = speciaux
    this.mode = mode
    this.outil = canal
  }

  private texte(morceau: string): Evenement[] {
    if (this.mode === 'outil' || this.mode === 'canal') {
      this.outil += morceau
      return []
    }
    if (this.debut) {
      morceau = morceau.trimStart()
      if (!morceau) return []
      this.debut = false
    }
    morceau = this.retenue + morceau
    const coeur = morceau.trimEnd()
    this.retenue = morceau.slice(coeur.length)
    return coeur ? [[this.mode, coeur]] : []
  }

  private changer(mode: 'texte' | 'reflexion' | 'canal' | 'outil') {
    this.mode = mode
    this.debut = true
    this.retenue = ''
  }

  private appel(): Evenement[] {
    const a = lireAppelGemma4(this.outil)
    return a ? [['outil', a]] : [['texte', this.outil]]
  }

  ajouter(id: number, texte: string): Evenement[] {
    const I = this.ids
    if (id === I.canal || id === I.finCanal || id === I.appel) {
      this.changer(id === I.canal ? 'canal' : id === I.appel ? 'outil' : 'texte')
      this.outil = ''
      return []
    }
    if (id === I.finAppel) {
      if (this.mode !== 'outil') return []
      const sortie = this.appel()
      this.changer('texte')
      this.outil = ''
      return sortie
    }
    if (id === I.guillemet && this.mode === 'outil') return this.texte(texte)
    if (this.speciaux.has(id)) return []
    const sortie = this.texte(texte)
    if (this.mode === 'canal' && this.outil.includes('\n')) {
      const reste = this.outil.slice(this.outil.indexOf('\n') + 1)
      this.outil = ''
      this.mode = 'reflexion'
      this.debut = true
      this.retenue = ''
      sortie.push(...this.texte(reste))
    }
    return sortie
  }

  finir(): Evenement[] {
    return this.mode === 'outil' && this.outil ? this.appel() : []
  }
}

// ---------- une demande prête pour le moteur (local.ts, et le banc du Mac)

export type MessageDemande = {
  role: string
  content: string
  thinking?: string
  images?: string[]
  tool_calls?: { function: { name: string; arguments: unknown } }[]
  tool_name?: string
}
export type CorpsDemande = { model: string; messages: MessageDemande[]; tools?: unknown[]; think?: unknown }
export type InfosTexte = { architecture: string; pre: string; speciaux: Record<string, number>; fin_de_texte: number }
export type Demande = {
  /** morceaux à encoder (chaînes pré-découpées, nombres = jetons spéciaux) : le début stable, puis le reste */
  stable: (string | number)[]
  reste: (string | number)[]
  arrets: number[]
  analyseur: { ajouter(id: number, texte: string): Evenement[]; finir(): Evenement[] }
  temperature: number
  top_p: number
  top_k: number
}

/** Tout ce qui précède le calcul, selon la famille du modèle : gabarit, pré-découpage, jetons d'arrêt, analyseur de
 *  la sortie (réflexion, appels d'outils), réglages d'échantillonnage conseillés. */
export function preparerDemande(infos: InfosTexte, isoles: [string, number][], corps: CorpsDemande): Demande {
  const reflexion = corps.think !== undefined && corps.think !== false
  const outils = corps.tools?.length ? corps.tools : null
  const messages: MessageGabarit[] = corps.messages.map((m) => ({
    role: m.role,
    content: m.images?.length ? `${m.content}\n[photo : ce modèle du téléphone ne voit pas encore les images]`.trim() : m.content,
    ...(m.thinking ? { thinking: m.thinking } : {}),
    ...(m.tool_calls ? { tool_calls: m.tool_calls } : {}),
    ...(m.tool_name ? { tool_name: m.tool_name } : {}),
  }))
  // Qwen3 (dense ou à experts) : appels en JSON, réflexion ouverte par le modèle lui-même ; Qwen3.5 : appels en XML ;
  // Gemma 4 : son propre format (tours, canaux, call:nom{…})
  const arch = infos.architecture
  const qwen3 = arch === 'qwen3' || arch === 'qwen3moe'
  const gemma4 = arch === 'gemma4'
  const famille = familleDe(infos.pre, arch)
  const { prompt, stable } = (gemma4 ? gabaritGemma4 : qwen3 ? gabaritQwen3 : gabaritQwen35)(messages, outils, reflexion)
  const sp = infos.speciaux
  const arrets = (gemma4 ? ['<eos>', '<turn|>', '<|tool_response>', '<|turn>', '<bos>'] : ['<|im_end|>', '<|endoftext|>'])
    .map((j) => sp[j])
    .concat(infos.fin_de_texte)
    .filter((x): x is number => typeof x === 'number' && x >= 0)
  const analyseur = gemma4
    ? new DecoupeurGemma4(
        { canal: sp['<|channel>'] ?? -1, finCanal: sp['<channel|>'] ?? -1, appel: sp['<|tool_call>'] ?? -1, finAppel: sp['<tool_call|>'] ?? -1, guillemet: sp['<|"|>'] ?? -1 },
        new Set(Object.values(sp)),
        'texte', // avec réflexion, le modèle ouvre lui-même son canal de pensée
      )
    : new Decoupeur(
        { think: sp['<think>'] ?? -1, finThink: sp['</think>'] ?? -1, appel: sp['<tool_call>'] ?? -1, finAppel: sp['</tool_call>'] ?? -1 },
        new Set(Object.values(sp)),
        reflexion && !qwen3,
        outils,
        qwen3 ? 'json' : 'xml',
      )
  return {
    stable: morceauxPour(stable, isoles, famille),
    reste: morceauxPour(prompt.slice(stable.length), isoles, famille),
    arrets,
    analyseur,
    // réglages conseillés : Qwen avec réflexion 0,6 / 0,95, sans 0,7 / 0,8, top_k 20 ; Gemma 1,0 / 0,95, top_k 64,
    // mais 0,7 sans réflexion : à 1,0, Gemma 4 se trompe parfois dans un calcul simple (banc : 19 œufs au lieu de 21)
    temperature: gemma4 ? (reflexion ? 1.0 : 0.7) : reflexion ? 0.6 : 0.7,
    top_p: gemma4 || reflexion ? 0.95 : 0.8,
    top_k: gemma4 ? 64 : 20,
  }
}
