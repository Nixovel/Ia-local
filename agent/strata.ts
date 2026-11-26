// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Moteurs locaux compatibles OpenAI dans Lumen : les modèles « mélange d'experts » géants qui gardent en mémoire les
 * experts les plus utilisés et lisent les autres sur le SSD (Qwen3.8-Flash-Next, 63 Go, sur un Mac de 32 Go), servis par
 *  - Strata (https://github.com/Niko1221/Strata), http://127.0.0.1:8080, modèles « strata/<id> » sous /strata ;
 *  - le moteur de Lumen (dossier moteur/), http://127.0.0.1:8081, modèles « lumen/<id> » sous /lumen.
 *
 * L'interface parle l'API d'Ollama ; ces moteurs parlent l'API compatible OpenAI (/v1/models, /props, /v1/chat/completions).
 * Ce module traduit l'une vers l'autre sous <chemin>/api/… : src/lib/ollama.ts y envoie les modèles selon leur préfixe,
 * tout le reste continue de passer par /ollama sans aucun changement.
 * Démarrage, arrêt, un seul moteur à la fois, arrêt après inactivité et modèles visibles moteur arrêté : agent/moteurs.ts.
 *
 * En plus de l'API d'Ollama, pour notre moteur seulement, son réglage de mémoire (« rapide » ou « econome ») :
 *   GET  /lumen/api/reglages                       → 200 {"memoire": "rapide"|"econome"}
 *   POST /lumen/api/reglages {"memoire": "econome"} → enregistré dans ~/.lumen/moteurs.json, puis :
 *     moteur arrêté                                 → 200 {"memoire", "redemarrage": false}
 *     lancé par Lumen, même mode                    → 200 {"memoire", "redemarrage": false}
 *     lancé par Lumen, autre mode                   → redémarré avec le même modèle ; la réponse attend qu'il soit
 *                                                     prêt (180 s au plus) : 200 {"memoire", "redemarrage": true}, ou
 *                                                     502/503/504 {"error", "memoire", "redemarrage": false} (réglage gardé)
 *     lancé hors de Lumen                           → pas touché : 200 {"memoire", "redemarrage": false, "note"}
 *     mode inconnu ou JSON illisible                → 400 {"error"} (rien d'enregistré)
 * Ses modèles dans /api/tags portent aussi « memoire » : l'interface en déduit la mémoire qu'ils occuperont.
 * Tout reste sur cet ordinateur (127.0.0.1) : aucun compte, aucune clé, rien de payant.
 */
import type { Connect, Plugin } from 'vite'
import type { IncomingMessage, ServerResponse } from 'node:http'
import {
  assurer,
  changerMemoire,
  debut,
  decharger,
  echeance,
  enCache,
  ErreurMoteur,
  estModeMemoire,
  fin,
  memoire,
  modeles,
  modelesActifs,
  MOTEURS,
  reglageMemoire,
  surveillerSortie,
  type ModeleMoteur,
  type Moteur,
} from './moteurs'

const MAX_BODY = 64 * 1024 * 1024

type Obj = Record<string, unknown>

type OllamaToolCall = { id?: string; function: { index?: number; name: string; arguments: unknown } }

type OllamaMessage = {
  role: string
  content?: string
  images?: string[]
  thinking?: string
  tool_calls?: OllamaToolCall[]
  tool_name?: string
  tool_call_id?: string
}

type OllamaRequest = {
  model?: string
  messages?: OllamaMessage[]
  options?: { temperature?: number; top_p?: number; top_k?: number; num_predict?: number; repeat_penalty?: number; seed?: number; stop?: string[] }
  think?: boolean | string
  tools?: unknown[]
  stream?: boolean
  keep_alive?: string | number
  prompt?: string
}

type OpenAIToolCall = { index?: number; id?: string; function?: { name?: string; arguments?: string } }
type OpenAIDelta = { content?: string | null; reasoning_content?: string | null; reasoning?: string | null; tool_calls?: OpenAIToolCall[] }
type OpenAIChoice = { delta?: OpenAIDelta; message?: OpenAIDelta; finish_reason?: string | null }
type OpenAIReply = {
  choices?: OpenAIChoice[]
  usage?: { prompt_tokens?: number; completion_tokens?: number }
  error?: { message?: string } | string
}

// ---------- petits outils

const send = (res: ServerResponse, status: number, data: unknown) => {
  res.statusCode = status
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.end(JSON.stringify(data))
}

/** Seules les pages servies en local (ou un outil sans en-tête Origin, comme curl) peuvent l'appeler. */
function localOrigin(req: IncomingMessage): boolean {
  const origin = req.headers.origin
  if (!origin) return true
  try {
    return ['127.0.0.1', 'localhost', '[::1]'].includes(new URL(origin).hostname)
  } catch {
    return false
  }
}

function readJson(req: IncomingMessage): Promise<OllamaRequest> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    let size = 0
    req.on('data', (c: Buffer) => {
      size += c.length
      if (size > MAX_BODY) {
        reject(new Error('Requête trop volumineuse'))
        req.destroy()
      } else chunks.push(c)
    })
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as OllamaRequest)
      } catch (e) {
        reject(e)
      }
    })
    req.on('error', reject)
  })
}

const nameOf = (m: Moteur, id: string) => m.prefixe + id
const idOf = (m: Moteur, name = '') => (name.startsWith(m.prefixe) ? name.slice(m.prefixe.length) : name)
const now = () => new Date().toISOString()

/** Erreur de démarrage (moteur absent, trop long, modèle inconnu) : son statut et son message ; sinon 500. */
const sendError = (res: ServerResponse, m: Moteur, e: unknown) => {
  if (res.headersSent) return void res.end()
  if (e instanceof ErreurMoteur) send(res, e.statut, { error: e.message })
  else send(res, 500, { error: `${m.nom} (Lumen) : ${(e as Error).message}` })
}

const capabilities = (x: ModeleMoteur) => [
  'completion',
  ...(x.tools ? ['tools'] : []),
  ...(x.thinking ? ['thinking'] : []),
  ...(x.vision ? ['vision'] : []),
]

function details(m: Moteur, x: ModeleMoteur) {
  return {
    format: 'gguf',
    family: m.famille,
    families: [m.cle],
    // Qwen3.8-Flash-Next : ≈ 125 milliards de paramètres (512 experts par couche, 10 utilisés par mot)
    parameter_size: /flash-next/i.test(x.id) ? '125B' : '',
    quantization_level: (x.id.match(/(i?q\d\w*|bf16|f16)$/i)?.[1] ?? '').toUpperCase(),
    context_length: x.ctx,
  }
}

// ---------- traduction Ollama → OpenAI

function toOpenAI(m: Moteur, body: OllamaRequest): Obj {
  const messages: Obj[] = []
  // Ollama relie un résultat d'outil à son appel par le nom de l'outil, OpenAI par un identifiant : on en donne un à chaque appel
  const pending: { id: string; name: string }[] = []
  let n = 0
  for (const msg of body.messages ?? []) {
    if (msg.role === 'assistant') {
      const calls = (msg.tool_calls ?? []).map((c) => {
        const id = c.id || `call_${++n}`
        pending.push({ id, name: c.function.name })
        const args = typeof c.function.arguments === 'string' ? c.function.arguments : JSON.stringify(c.function.arguments ?? {})
        return { id, type: 'function', function: { name: c.function.name, arguments: args } }
      })
      messages.push({
        role: 'assistant',
        content: msg.content ?? '',
        ...(msg.thinking ? { reasoning_content: msg.thinking } : {}),
        ...(calls.length ? { tool_calls: calls } : {}),
      })
    } else if (msg.role === 'tool') {
      const match = pending.find((p) => (msg.tool_call_id ? p.id === msg.tool_call_id : p.name === msg.tool_name)) ?? pending[0]
      const id = msg.tool_call_id || match?.id || `call_${++n}`
      if (match) pending.splice(pending.indexOf(match), 1)
      messages.push({ role: 'tool', tool_call_id: id, content: msg.content ?? '' })
    } else {
      const images = msg.images ?? []
      const content = images.length
        ? [
            { type: 'text', text: msg.content ?? '' },
            ...images.map((b) => ({ type: 'image_url', image_url: { url: b.startsWith('data:') ? b : `data:image/png;base64,${b}` } })),
          ]
        : (msg.content ?? '')
      messages.push({ role: msg.role, content })
    }
  }

  const o = body.options ?? {}
  // Réflexion : false = aucune ; true = celle du modèle ; « low » / « medium » / « high » = ce niveau (gabarit Qwen3.8).
  // preserve_thinking n'est PAS forcé à false : avec false, le gabarit réécrit les anciens tours de l'assistant sans leur
  // bloc <think> dès qu'une nouvelle question arrive ; le texte du prompt change alors juste avant les résultats d'outils
  // et le moteur doit tout relire depuis là (3 000 jetons, 29 s mesurées). Par défaut, le gabarit garde ces blocs :
  // chaque tour se réécrit à l'identique et la conversation se reprend là où elle s'était arrêtée.
  const kwargs: Obj = {}
  if (body.think === false) kwargs.enable_thinking = false
  else if (body.think !== undefined) {
    kwargs.enable_thinking = true
    if (typeof body.think === 'string') kwargs.reasoning_effort = body.think
  }
  const streaming = body.stream !== false
  return {
    model: idOf(m, body.model),
    messages,
    stream: streaming,
    ...(streaming ? { stream_options: { include_usage: true } } : {}),
    ...(o.num_predict && o.num_predict > 0 ? { max_tokens: o.num_predict } : {}),
    ...(o.temperature !== undefined ? { temperature: o.temperature } : {}),
    ...(o.top_p !== undefined ? { top_p: o.top_p } : {}),
    ...(o.top_k !== undefined ? { top_k: o.top_k } : {}),
    ...(o.repeat_penalty !== undefined ? { repeat_penalty: o.repeat_penalty } : {}),
    ...(o.seed !== undefined ? { seed: o.seed } : {}),
    ...(o.stop?.length ? { stop: o.stop } : {}),
    ...(body.tools?.length ? { tools: body.tools } : {}),
    chat_template_kwargs: kwargs,
  }
}

function parseArgs(raw: string): Record<string, unknown> {
  try {
    const v = JSON.parse(raw || '{}') as unknown
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : { value: v }
  } catch {
    return { _texte: raw }
  }
}

const errorText = (e: OpenAIReply['error']) => (typeof e === 'string' ? e : e?.message) ?? 'erreur inconnue'

/** Lit un flux SSE d'OpenAI (« data: {…} » par ligne, « data: [DONE] » à la fin). */
async function* sse(res: Response): AsyncGenerator<OpenAIReply> {
  if (!res.body) return
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let nl: number
    while ((nl = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, nl).trim()
      buffer = buffer.slice(nl + 1)
      if (!line.startsWith('data:')) continue
      const data = line.slice(5).trim()
      if (data === '[DONE]') return
      try {
        yield JSON.parse(data) as OpenAIReply
      } catch {
        /* commentaire ou ligne coupée : ignorée */
      }
    }
  }
}

// ---------- routes

async function chat(m: Moteur, req: IncomingMessage, res: ServerResponse, body: OllamaRequest) {
  const ctl = new AbortController()
  // « Arrêter » dans Lumen (ou page rechargée) : on coupe aussi le moteur, sinon il continue d'écrire pour personne
  res.on('close', () => {
    if (!res.writableEnded) ctl.abort()
  })
  req.on('aborted', () => ctl.abort())
  const started = process.hrtime.bigint()
  debut(m)
  try {
    // Moteur arrêté : Lumen le démarre et la requête attend (l'interface affiche « Génération… »)
    try {
      await assurer(m, idOf(m, body.model))
    } catch (e) {
      if (!ctl.signal.aborted) sendError(res, m, e)
      return
    }
    if (ctl.signal.aborted) return
    const loaded = process.hrtime.bigint()
    let upstream: Response
    try {
      upstream = await fetch(`${m.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(toOpenAI(m, body)),
        signal: ctl.signal,
      })
    } catch {
      if (!ctl.signal.aborted) send(res, 502, { error: `${m.nom} ne répond pas (${m.url}).` })
      return
    }
    if (!upstream.ok) {
      const text = await upstream.text().catch(() => '')
      let msg = text || upstream.statusText
      try {
        msg = errorText((JSON.parse(text) as OpenAIReply).error)
      } catch {
        /* corps non JSON */
      }
      return send(res, upstream.status === 404 ? 404 : 502, { error: `${m.nom} : ${msg.slice(0, 500)}` })
    }

    const base = { model: body.model, created_at: now() }

    if (body.stream === false) {
      const j = (await upstream.json()) as OpenAIReply
      if (j.error) return send(res, 502, { error: `${m.nom} : ${errorText(j.error)}` })
      const choice = j.choices?.[0]
      const msg = choice?.message ?? {}
      const thinking = msg.reasoning_content ?? msg.reasoning
      const calls = (msg.tool_calls ?? []).map((c, index) => ({
        ...(c.id ? { id: c.id } : {}),
        function: { index, name: c.function?.name ?? '', arguments: parseArgs(c.function?.arguments ?? '') },
      }))
      return send(res, 200, {
        ...base,
        message: { role: 'assistant', content: msg.content ?? '', ...(thinking ? { thinking } : {}), ...(calls.length ? { tool_calls: calls } : {}) },
        done: true,
        done_reason: choice?.finish_reason === 'length' ? 'length' : 'stop',
        total_duration: Number(process.hrtime.bigint() - started),
        load_duration: Number(loaded - started),
        prompt_eval_count: j.usage?.prompt_tokens ?? 0,
        eval_count: j.usage?.completion_tokens ?? 0,
      })
    }

    res.statusCode = 200
    res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8')
    res.setHeader('Cache-Control', 'no-cache')
    const write = (o: Obj) => res.write(`${JSON.stringify({ ...base, created_at: now(), ...o })}\n`)

    // Les appels d'outils arrivent en morceaux (nom, puis arguments par bouts) : on les assemble, puis on les envoie d'un bloc
    const calls = new Map<number, { id: string; name: string; args: string }>()
    let firstAt: bigint | null = null
    let usage: OpenAIReply['usage'] | null = null
    let finish = 'stop'
    let pieces = 0
    try {
      for await (const ev of sse(upstream)) {
        if (ev.error) throw new Error(errorText(ev.error))
        if (ev.usage) usage = ev.usage
        for (const choice of ev.choices ?? []) {
          const d = choice.delta ?? {}
          const thinking = d.reasoning_content ?? d.reasoning
          if (d.content || thinking) {
            firstAt ??= process.hrtime.bigint()
            pieces++
            write({ message: { role: 'assistant', content: d.content ?? '', ...(thinking ? { thinking } : {}) }, done: false })
          }
          for (const tc of d.tool_calls ?? []) {
            firstAt ??= process.hrtime.bigint()
            const i = tc.index ?? 0
            const cur = calls.get(i) ?? { id: '', name: '', args: '' }
            if (tc.id) cur.id = tc.id
            if (tc.function?.name) cur.name += tc.function.name
            if (tc.function?.arguments) cur.args += tc.function.arguments
            calls.set(i, cur)
          }
          if (choice.finish_reason) finish = choice.finish_reason
        }
      }
    } catch (e) {
      if (ctl.signal.aborted) return
      write({ error: `${m.nom} : ${(e as Error).message}`, done: true })
      return res.end()
    }
    if (ctl.signal.aborted) return
    if (calls.size) {
      const toolCalls = [...calls.entries()]
        .sort(([a], [b]) => a - b)
        .map(([index, c]) => ({ ...(c.id ? { id: c.id } : {}), function: { index, name: c.name, arguments: parseArgs(c.args) } }))
      write({ message: { role: 'assistant', content: '', tool_calls: toolCalls }, done: false })
    }
    const end = process.hrtime.bigint()
    write({
      message: { role: 'assistant', content: '' },
      done: true,
      done_reason: finish === 'length' ? 'length' : 'stop',
      total_duration: Number(end - started),
      load_duration: Number(loaded - started),
      prompt_eval_count: usage?.prompt_tokens ?? 0,
      eval_count: usage?.completion_tokens ?? pieces,
      eval_duration: Number(end - (firstAt ?? end)),
    })
    res.end()
  } finally {
    // Fin de la requête : arrêt programmé après keep_alive (30 min par défaut) si Lumen a lancé le moteur
    fin(m, body.keep_alive)
  }
}

async function handler(m: Moteur, req: Connect.IncomingMessage, res: ServerResponse) {
  if (!localOrigin(req)) return send(res, 403, { error: 'Origine refusée' })
  const url = (req.url ?? '/').split('?')[0]
  try {
    if (req.method === 'GET' && url === '/api/version') return send(res, 200, { version: m.cle })

    // Tous ses modèles, même moteur arrêté : Lumen le démarrera au premier message
    if (req.method === 'GET' && url === '/api/tags') {
      const [{ tous }, mode] = await Promise.all([modeles(m), m.cle === 'lumen' ? reglageMemoire() : undefined])
      return send(res, 200, {
        models: tous.map((x) => ({
          name: nameOf(m, x.id),
          model: nameOf(m, x.id),
          size: x.size,
          digest: `${m.cle}-${x.id}`,
          modified_at: x.modified,
          details: details(m, x),
          capabilities: capabilities(x),
          // Notre moteur : son réglage de mémoire (src/lib/hardware.ts en déduit ce qu'il occupera)
          ...(mode ? { memoire: mode } : {}),
        })),
      })
    }

    // Réglage de mémoire de notre moteur (voir l'en-tête et changerMemoire dans agent/moteurs.ts)
    if (url === '/api/reglages' && m.cle === 'lumen') {
      if (req.method === 'GET') return send(res, 200, { memoire: await reglageMemoire() })
      if (req.method !== 'POST') return send(res, 405, { error: 'Méthode non prise en charge' })
      let corps: unknown
      try {
        corps = await readJson(req)
      } catch {
        return send(res, 400, { error: 'Réglages illisibles : JSON attendu, par exemple {"memoire": "econome"}.' })
      }
      const mode = (corps as { memoire?: unknown } | null)?.memoire
      if (!estModeMemoire(mode)) {
        const lu = mode === undefined ? '' : ` : « ${String(typeof mode === 'string' ? mode : JSON.stringify(mode)).slice(0, 40)} »`
        return send(res, 400, { error: `Mode de mémoire inconnu${lu}. Choisissez « rapide » ou « econome ».` })
      }
      try {
        return send(res, 200, await changerMemoire(m, mode))
      } catch (e) {
        if (!(e instanceof ErreurMoteur)) throw e
        return send(res, e.statut, { error: `${e.message}\n(Le mode « ${mode} » est enregistré.)`, memoire: mode, redemarrage: false })
      }
    }

    // Seulement ceux qui tournent
    if (req.method === 'GET' && url === '/api/ps') {
      const actifs = (await modelesActifs(m)) ?? []
      const used = actifs.length ? await memoire(m) : 0
      return send(res, 200, {
        models: actifs.map((x) => ({
          name: nameOf(m, x.id),
          model: nameOf(m, x.id),
          // Mémoire vraiment occupée (experts gardés + reste du modèle), pas les 63 Go du fichier : le reste est lu sur le SSD
          size: used,
          size_vram: used,
          // Arrêt programmé si Lumen l'a lancé, sinon il garde le modèle tant qu'il tourne
          expires_at: echeance(m),
          context_length: x.ctx,
          details: details(m, x),
        })),
      })
    }

    if (req.method !== 'POST' && req.method !== 'DELETE') return send(res, 405, { error: 'Méthode non prise en charge' })
    const body = await readJson(req)
    const id = idOf(m, body.model)

    if (url === '/api/chat') return await chat(m, req, res, body)

    if (url === '/api/show') {
      // Moteur arrêté : ce qu'on en a gardé la dernière fois qu'il tournait (sans le démarrer pour si peu)
      const x = ((await modelesActifs(m)) ?? []).find((y) => y.id === id) ?? (await enCache(m, id))
      if (!x) {
        const { tous } = await modeles(m)
        return tous.some((y) => y.id === id)
          ? send(res, 503, { error: `${m.nom} est arrêté : les capacités de « ${id} » seront connues après son premier démarrage.` })
          : send(res, 404, { error: `Modèle « ${body.model} » introuvable dans ${m.nom}` })
      }
      return send(res, 200, {
        // Le vrai gabarit : Lumen y lit les niveaux de réflexion (« reasoning_effort », « xhigh ») pour choisir « medium »
        template: x.template,
        details: details(m, x),
        model_info: { 'general.architecture': m.cle, [`${m.cle}.context_length`]: x.ctx },
        capabilities: capabilities(x),
        modified_at: x.modified,
      })
    }

    if (url === '/api/generate') {
      // « Décharger » : le moteur s'arrête et rend sa mémoire
      if (body.keep_alive === 0 || body.keep_alive === '0') {
        await decharger(m)
        return send(res, 200, { model: body.model, created_at: now(), response: '', done: true, done_reason: 'unload' })
      }
      if (body.prompt) return send(res, 400, { error: `${m.nom} : seule la discussion (/api/chat) est prise en charge.` })
      // « Charger » : démarre le moteur s'il le faut, puis arrêt programmé selon keep_alive
      debut(m)
      try {
        await assurer(m, id)
      } finally {
        fin(m, body.keep_alive)
      }
      return send(res, 200, { model: body.model, created_at: now(), response: '', done: true, done_reason: 'load' })
    }

    if (['/api/delete', '/api/pull', '/api/copy', '/api/create', '/api/push'].includes(url)) return send(res, 400, { error: m.geres })
    return send(res, 404, { error: `Route inconnue pour ${m.nom} : ${url}` })
  } catch (e) {
    sendError(res, m, e)
  }
}

/** Monte le traducteur de chaque moteur sous son chemin (/strata, /lumen) dans le serveur Vite (dev et preview). */
export function localEngines(): Plugin {
  const mount = (server: { middlewares: Connect.Server }) => {
    surveillerSortie()
    for (const m of MOTEURS) server.middlewares.use(m.chemin, (req, res) => void handler(m, req, res))
  }
  return { name: 'lumen-moteurs', configureServer: mount, configurePreviewServer: mount }
}
