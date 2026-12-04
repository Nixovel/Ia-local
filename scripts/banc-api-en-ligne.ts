// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc des modèles en ligne (agent/api-en-ligne.ts), sans vraie clé ni Internet : le greffon, vrai, devant deux FAUX
 * fournisseurs locaux qui répondent comme l'API d'OpenAI (chat completions, flux SSE) et comme l'API Messages
 * d'Anthropic (évènements SSE). Dossier d'état temporaire (LUMEN_ETAT_DIR) : les clés de l'utilisateur ne sont pas touchées.
 *
 * Vérifie : réglages (garde, clé refusée sans la clé dans le message, clé masquée, fichier en 600), liste des modèles
 * (filtrée, titres, capacités, contexte), show, discussion en flux et rassemblée, appels d'outils et leurs résultats
 * (identifiants), images, réflexion de Claude (adaptative et résumée sur un Claude récent, ni budget ni température ; budget
 * et température sur un ancien), erreurs du fournisseur, garde de la page (Origin, JSON), désactivation, retrait.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-api-en-ligne.ts
 */
import fs from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'

const ETAT = fs.mkdtempSync(path.join(os.tmpdir(), 'lumen-banc-api-'))
process.env.LUMEN_ETAT_DIR = ETAT
const { apiEnLigne } = await import('../agent/api-en-ligne.ts')

type Obj = Record<string, unknown>
type Gestion = (req: http.IncomingMessage, res: http.ServerResponse) => void

let reussis = 0
const echecs: string[] = []
function verifier(nom: string, ok: unknown, detail?: unknown) {
  if (ok) {
    reussis++
    console.log(`  ok   ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC ${nom}${detail === undefined ? '' : ` : ${typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 500)}`}`)
  }
}

const lireTout = (req: http.IncomingMessage) =>
  new Promise<string>((r) => {
    let t = ''
    req.setEncoding('utf8')
    req.on('data', (c: string) => (t += c))
    req.on('end', () => r(t))
  })
const ecouter = (s: http.Server) => new Promise<number>((r) => s.listen(0, '127.0.0.1', () => r((s.address() as { port: number }).port)))
const sse = (res: http.ServerResponse, evenements: (Obj | string)[], avecNom = false) => {
  res.writeHead(200, { 'Content-Type': 'text/event-stream' })
  for (const e of evenements) {
    if (typeof e === 'string') res.write(`data: ${e}\n\n`)
    else res.write(`${avecNom ? `event: ${String(e.type)}\n` : ''}data: ${JSON.stringify(e)}\n\n`)
  }
  res.end()
}

// ---------- faux OpenAI
const CLE_OPENAI = 'sk-test-openai-1234'
const recusOpenAI: Obj[] = []
const fauxOpenAI = http.createServer(async (req, res) => {
  const json = (o: unknown, statut = 200) => (res.writeHead(statut, { 'Content-Type': 'application/json' }), res.end(JSON.stringify(o)))
  const cle = String(req.headers.authorization ?? '').replace(/^Bearer /, '')
  if (cle !== CLE_OPENAI) return json({ error: { message: `Incorrect API key provided: ${cle}.` } }, 401)
  if (req.method === 'GET' && req.url === '/v1/models') return json({ data: [{ id: 'gpt-test' }, { id: 'gpt-limite' }, { id: 'text-embedding-3-small' }, { id: 'tts-1' }] })
  if (req.method === 'POST' && req.url === '/v1/chat/completions') {
    const b = JSON.parse(await lireTout(req)) as Obj
    recusOpenAI.push(b)
    if (b.model === 'gpt-limite') return json({ error: { message: 'Rate limit reached' } }, 429)
    const outils = Array.isArray(b.tools) && b.tools.length > 0
    const derniers = (b.messages as Obj[]).at(-1)
    if (!b.stream) return json({ choices: [{ message: { role: 'assistant', content: 'Réponse entière' }, finish_reason: 'stop' }], usage: { prompt_tokens: 7, completion_tokens: 2 } })
    if (outils && derniers?.role === 'user')
      return sse(res, [
        { choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: 'list_dir', arguments: '' } }] } }] },
        { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '{"chemin":' } }] } }] },
        { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '"/tmp"}' } }] } }] },
        { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
        { choices: [], usage: { prompt_tokens: 30, completion_tokens: 9 } },
        '[DONE]',
      ])
    return sse(res, [
      { choices: [{ index: 0, delta: { role: 'assistant', content: 'Bon' } }] },
      { choices: [{ index: 0, delta: { content: 'jour' } }] },
      { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
      { choices: [], usage: { prompt_tokens: 11, completion_tokens: 2 } },
      '[DONE]',
    ])
  }
  json({ error: { message: 'inconnu' } }, 404)
})

// ---------- faux Anthropic
const CLE_ANTHROPIC = 'sk-ant-test-5678'
const recusAnthropic: Obj[] = []
const fauxAnthropic = http.createServer(async (req, res) => {
  const json = (o: unknown, statut = 200) => (res.writeHead(statut, { 'Content-Type': 'application/json' }), res.end(JSON.stringify(o)))
  if (req.headers['x-api-key'] !== CLE_ANTHROPIC) return json({ type: 'error', error: { type: 'authentication_error', message: 'invalid x-api-key' } }, 401)
  if (req.headers['anthropic-version'] !== '2023-06-01') return json({ type: 'error', error: { message: 'version manquante' } }, 400)
  if (req.method === 'GET' && req.url?.startsWith('/v1/models'))
    return json({
      data: [
        { id: 'claude-opus-5-5', display_name: 'Claude Opus 5.5', max_input_tokens: 1_000_000, max_tokens: 128_000 },
        { id: 'claude-3-5-haiku-test', display_name: 'Claude Haiku 3.5' },
      ],
    })
  if (req.method === 'POST' && req.url === '/v1/messages') {
    const b = JSON.parse(await lireTout(req)) as Obj
    recusAnthropic.push(b)
    const tours = b.messages as { role: string; content: Obj[] }[]
    const dernier = tours.at(-1)!
    const demandeOutil = Array.isArray(b.tools) && b.tools.length > 0 && !dernier.content.some((x) => x.type === 'tool_result') && dernier.content.some((x) => x.type === 'image')
    const blocs: Obj[] = [{ type: 'message_start', message: { usage: { input_tokens: 12 } } }]
    let i = 0
    if (b.thinking)
      blocs.push(
        { type: 'content_block_start', index: i, content_block: { type: 'thinking', thinking: '' } },
        { type: 'content_block_delta', index: i, delta: { type: 'thinking_delta', thinking: 'Je réfléchis.' } },
        { type: 'content_block_delta', index: i, delta: { type: 'signature_delta', signature: 'sig' } },
        { type: 'content_block_stop', index: i++ },
      )
    blocs.push(
      { type: 'content_block_start', index: i, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: i, delta: { type: 'text_delta', text: 'Sal' } },
      { type: 'content_block_delta', index: i, delta: { type: 'text_delta', text: 'ut' } },
      { type: 'content_block_stop', index: i++ },
    )
    if (demandeOutil)
      blocs.push(
        { type: 'content_block_start', index: i, content_block: { type: 'tool_use', id: 'toolu_9', name: 'list_dir', input: {} } },
        { type: 'content_block_delta', index: i, delta: { type: 'input_json_delta', partial_json: '{"chemin": "/' } },
        { type: 'content_block_delta', index: i, delta: { type: 'input_json_delta', partial_json: 'home"}' } },
        { type: 'content_block_stop', index: i++ },
      )
    blocs.push({ type: 'message_delta', delta: { stop_reason: demandeOutil ? 'tool_use' : 'end_turn' }, usage: { output_tokens: 5 } }, { type: 'message_stop' })
    return sse(res, blocs, true)
  }
  json({ type: 'error', error: { message: 'inconnu' } }, 404)
})

// ---------- faux Lumen (le greffon monté comme dans Vite)
const routes: [string, Gestion][] = []
const lumen = http.createServer((req, res) => {
  for (const [p, f] of routes) {
    const u = req.url ?? '/'
    if (u === p || u.startsWith(`${p}/`) || u.startsWith(`${p}?`)) {
      req.url = u.slice(p.length) || '/'
      return f(req, res)
    }
  }
  res.writeHead(404)
  res.end()
})
;(apiEnLigne() as unknown as { configureServer: (s: unknown) => void }).configureServer({ middlewares: { use: (p: string, f: Gestion) => routes.push([p, f]) } })

const [portOpenAI, portAnthropic, portLumen] = await Promise.all([ecouter(fauxOpenAI), ecouter(fauxAnthropic), ecouter(lumen)])

type Rep = { statut: number; json: Obj; texte: string; lignes: Obj[] }
function appel(methode: string, chemin: string, corps?: unknown, entetes: Record<string, string> = {}): Promise<Rep> {
  return new Promise((ok, ko) => {
    const d = corps === undefined ? undefined : Buffer.from(typeof corps === 'string' ? corps : JSON.stringify(corps))
    const r = http.request(
      {
        host: '127.0.0.1',
        port: portLumen,
        method: methode,
        path: chemin,
        headers: { Host: `127.0.0.1:${portLumen}`, ...(d ? { 'Content-Type': 'application/json', 'Content-Length': String(d.length) } : {}), ...entetes },
      },
      async (res) => {
        const texte = await lireTout(res)
        let json: Obj = {}
        try {
          json = JSON.parse(texte) as Obj
        } catch {
          /* flux NDJSON */
        }
        const lignes = texte.split('\n').filter((l) => l.trim()).map((l) => {
          try {
            return JSON.parse(l) as Obj
          } catch {
            return {}
          }
        })
        ok({ statut: res.statusCode ?? 0, json, texte, lignes })
      },
    )
    r.on('error', ko)
    r.end(d)
  })
}
const reglages = (chemin: string, corps?: unknown) => appel(corps === undefined ? 'GET' : 'POST', `/api-en-ligne${chemin}`, corps, { 'x-lumen-api': '1' })
const moteur = (methode: string, chemin: string, corps?: unknown, entetes: Record<string, string> = {}) => appel(methode, `/api-en-ligne/api${chemin}`, corps, entetes)
const texteDe = (r: Rep) => r.lignes.map((l) => (l.message as Obj | undefined)?.content ?? '').join('')
const reflexionDe = (r: Rep) => r.lignes.map((l) => (l.message as Obj | undefined)?.thinking ?? '').join('')
const appelsDe = (r: Rep) => r.lignes.flatMap((l) => ((l.message as Obj | undefined)?.tool_calls as Obj[] | undefined) ?? [])

console.log(`Banc des modèles en ligne · état dans ${ETAT} · OpenAI ${portOpenAI} · Anthropic ${portAnthropic} · Lumen ${portLumen}`)

// ---------- 1. réglages
console.log('\n1. Réglages et clés')
let r = await appel('GET', '/api-en-ligne/reglages')
verifier('réglages sans l’en-tête de la page : refusés (403)', r.statut === 403, r.json)
r = await reglages('/reglages')
verifier('fournisseurs connus (Anthropic, OpenAI, Gemini, Mistral…), aucun configuré', (r.json.connus as Obj[]).length >= 8 && (r.json.fournisseurs as Obj[]).length === 0, r.json)
r = await reglages('/reglages', { id: 'openai', url: `http://127.0.0.1:${portOpenAI}/v1`, cle: 'sk-mauvaise-cle-0000' })
verifier('clé refusée par le fournisseur : 400, message clair', r.statut === 400 && /Clé refusée par OpenAI/.test(String(r.json.error)), r.json)
verifier('la clé refusée n’apparaît pas dans le message', !String(r.json.error).includes('sk-mauvaise-cle-0000'), r.json)
r = await reglages('/reglages', { id: 'openai', url: 'http://exemple.fr/v1', cle: CLE_OPENAI })
verifier('adresse en http vers un autre ordinateur : refusée', r.statut === 400, r.json)
r = await reglages('/reglages', { id: 'openai', url: `http://127.0.0.1:${portOpenAI}/v1`, cle: CLE_OPENAI })
const openai = ((r.json.fournisseurs as Obj[]) ?? []).find((f) => f.id === 'openai') ?? {}
verifier('clé OpenAI acceptée : 2 modèles de discussion (plongements et voix écartés)', r.statut === 200 && openai.modeles === 2, r.json)
verifier('clé masquée dans la réponse (…1234), jamais en entier', openai.cle === '…1234' && !r.texte.includes(CLE_OPENAI), openai)
r = await reglages('/reglages', { id: 'anthropic', url: `http://127.0.0.1:${portAnthropic}`, cle: CLE_ANTHROPIC })
verifier('clé Anthropic acceptée', r.statut === 200 && ((r.json.fournisseurs as Obj[]) ?? []).some((f) => f.id === 'anthropic' && f.modeles === 2), r.json)
const fichier = path.join(ETAT, 'api-en-ligne', 'fournisseurs.json')
if (process.platform !== 'win32') verifier('fichier des clés en droits 600', (fs.statSync(fichier).mode & 0o777) === 0o600)
r = await reglages('/reglages')
verifier('relecture des réglages : toujours aucune clé en entier', !r.texte.includes(CLE_OPENAI) && !r.texte.includes(CLE_ANTHROPIC))

// ---------- 2. modèles
console.log('\n2. Liste des modèles')
r = await moteur('GET', '/tags')
const modeles = (r.json.models as Obj[]) ?? []
const nom = (m: Obj) => String(m.name)
verifier('modèles « api/<fournisseur>/<modèle> », sans plongements ni voix', modeles.map(nom).sort().join(',') === 'api/anthropic/claude-3-5-haiku-test,api/anthropic/claude-opus-5-5,api/openai/gpt-limite,api/openai/gpt-test', modeles.map(nom))
const opus = modeles.find((m) => m.name === 'api/anthropic/claude-opus-5-5') ?? {}
verifier('titre lisible et fournisseur', opus.titre === 'Anthropic · Claude Opus 5.5' && (opus.en_ligne as Obj)?.nom === 'Anthropic (Claude)', opus)
verifier('capacités : outils, vision, réflexion ; contexte lu dans la liste (1 M)', ['tools', 'vision', 'thinking'].every((c) => (opus.capabilities as string[]).includes(c)) && (opus.details as Obj).context_length === 1_000_000, opus)
r = await moteur('GET', '/ps')
verifier('aucun modèle « chargé » ici', r.statut === 200 && (r.json.models as Obj[]).length === 0)
r = await moteur('POST', '/show', { model: 'api/anthropic/claude-opus-5-5' })
verifier('show : architecture api, contexte', (r.json.model_info as Obj)?.['api.context_length'] === 1_000_000 && (r.json.capabilities as string[]).includes('thinking'), r.json)
r = await moteur('POST', '/generate', { model: 'api/openai/gpt-test', keep_alive: '30m' })
verifier('charger : sans objet, { done: true }', r.statut === 200 && r.json.done === true)

// ---------- 3. OpenAI
console.log('\n3. Discussion au format d’OpenAI')
r = await moteur('POST', '/chat', { model: 'api/openai/gpt-test', messages: [{ role: 'system', content: 'Sois bref.' }, { role: 'user', content: 'Salut', images: ['iVBORw0KGgoAAAA'] }], stream: true, options: { temperature: 0.6, num_ctx: 8192 } })
const fin = r.lignes.at(-1) ?? {}
verifier(`texte en flux : « ${texteDe(r)} »`, r.statut === 200 && texteDe(r) === 'Bonjour' && fin.done === true, r.texte.slice(0, 300))
verifier('jetons comptés par le fournisseur (2 écrits, 11 lus)', fin.eval_count === 2 && fin.prompt_eval_count === 11 && Number(fin.eval_duration) > 0, fin)
let envoye = recusOpenAI.at(-1) ?? {}
const contenuUser = ((envoye.messages as Obj[])[1]?.content ?? []) as Obj[]
verifier('image envoyée en data:image/png;base64, température transmise, compte des jetons demandé', contenuUser[1]?.type === 'image_url' && String((contenuUser[1]?.image_url as Obj)?.url).startsWith('data:image/png;base64,') && envoye.temperature === 0.6 && (envoye.stream_options as Obj)?.include_usage === true, envoye)
const outils = [{ type: 'function', function: { name: 'list_dir', description: 'Liste un dossier', parameters: { type: 'object', properties: { chemin: { type: 'string', description: 'dossier' } }, required: ['chemin'] } } }]
r = await moteur('POST', '/chat', { model: 'api/openai/gpt-test', messages: [{ role: 'user', content: 'Liste /tmp' }], tools: outils, stream: true })
let appels = appelsDe(r)
verifier('appel d’outil rassemblé (morceaux d’arguments), arguments en objet, identifiant gardé', appels.length === 1 && (appels[0].function as Obj).name === 'list_dir' && ((appels[0].function as Obj).arguments as Obj).chemin === '/tmp' && appels[0].id === 'call_1', appels)
r = await moteur('POST', '/chat', {
  model: 'api/openai/gpt-test',
  messages: [
    { role: 'user', content: 'Liste /tmp' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', function: { name: 'list_dir', arguments: { chemin: '/tmp' } } }] },
    { role: 'tool', tool_name: 'list_dir', tool_call_id: 'call_1', content: 'a.txt', images: ['/9j/AAAA'] },
  ],
  tools: outils,
  stream: true,
})
envoye = recusOpenAI.at(-1) ?? {}
const msgs = envoye.messages as Obj[]
verifier('historique : appel (arguments en JSON), résultat avec son identifiant, puis la capture en image JPEG', ((msgs[1].tool_calls as Obj[])[0].function as Obj).arguments === '{"chemin":"/tmp"}' && msgs[2].role === 'tool' && msgs[2].tool_call_id === 'call_1' && msgs[3].role === 'user' && String((((msgs[3].content as Obj[])[1]?.image_url) as Obj)?.url).startsWith('data:image/jpeg'), msgs)
r = await moteur('POST', '/chat', { model: 'api/openai/gpt-test', messages: [{ role: 'user', content: 'Salut' }], stream: false })
verifier('réponse rassemblée (stream false)', r.statut === 200 && (r.json.message as Obj)?.content === 'Réponse entière' && r.json.done === true, r.json)
r = await moteur('POST', '/chat', { model: 'api/openai/gpt-limite', messages: [{ role: 'user', content: 'Salut' }], stream: true })
verifier('limite du fournisseur : 429 et message clair', r.statut === 429 && /limite atteinte chez OpenAI/.test(String(r.json.error)), r.json)
const envoisOpenAI = recusOpenAI.length

// ---------- 4. Anthropic
console.log('\n4. Discussion avec Claude (API Messages)')
r = await moteur('POST', '/chat', { model: 'api/anthropic/claude-opus-5-5', messages: [{ role: 'system', content: 'Consigne' }, { role: 'user', content: 'Salut' }], think: true, stream: true, options: { temperature: 0.7 } })
verifier(`réflexion puis texte en flux : « ${reflexionDe(r)} » / « ${texteDe(r)} »`, reflexionDe(r) === 'Je réfléchis.' && texteDe(r) === 'Salut' && r.lignes.at(-1)?.done === true, r.texte.slice(0, 400))
envoye = recusAnthropic.at(-1) ?? {}
verifier('Claude récent : réflexion adaptative résumée, effort « high », ni budget ni température', JSON.stringify(envoye.thinking) === '{"type":"adaptive","display":"summarized"}' && (envoye.output_config as Obj)?.effort === 'high' && !('temperature' in envoye) && !JSON.stringify(envoye).includes('budget_tokens'), envoye)
verifier('consigne dans « system », réponse jusqu’à 32 000 jetons', envoye.system === 'Consigne' && envoye.max_tokens === 32_000, envoye)
r = await moteur('POST', '/chat', { model: 'api/anthropic/claude-opus-5-5', messages: [{ role: 'user', content: 'Salut' }], stream: true })
envoye = recusAnthropic.at(-1) ?? {}
verifier('sans réflexion demandée : effort au plus bas, aucun paramètre thinking', !('thinking' in envoye) && (envoye.output_config as Obj)?.effort === 'low', envoye)
r = await moteur('POST', '/chat', { model: 'api/anthropic/claude-3-5-haiku-test', messages: [{ role: 'user', content: 'Salut' }], think: true, stream: true, options: { temperature: 0.5 } })
envoye = recusAnthropic.at(-1) ?? {}
verifier('ancien Claude : température transmise, pas de réflexion, réponse ≤ 8192', envoye.temperature === 0.5 && !('thinking' in envoye) && !('output_config' in envoye) && envoye.max_tokens === 8192, envoye)
r = await moteur('POST', '/chat', { model: 'api/anthropic/claude-opus-5-5', messages: [{ role: 'user', content: 'Liste /home', images: ['iVBORw0KGgo'] }], tools: outils, stream: true })
appels = appelsDe(r)
verifier('appel d’outil de Claude (JSON en morceaux), identifiant gardé', appels.length === 1 && appels[0].id === 'toolu_9' && ((appels[0].function as Obj).arguments as Obj).chemin === '/home', appels)
envoye = recusAnthropic.at(-1) ?? {}
const t0 = (envoye.messages as { content: Obj[] }[])[0].content
verifier('image en bloc base64 avant le texte ; outils avec input_schema', t0[0].type === 'image' && (t0[0].source as Obj).media_type === 'image/png' && t0[1].type === 'text' && ((envoye.tools as Obj[])[0].input_schema as Obj).type === 'object', envoye)
r = await moteur('POST', '/chat', {
  model: 'api/anthropic/claude-opus-5-5',
  messages: [
    { role: 'user', content: 'Liste /home' },
    { role: 'assistant', content: 'Je regarde.', tool_calls: [{ id: 'toolu_9', function: { name: 'list_dir', arguments: { chemin: '/home' } } }] },
    { role: 'tool', tool_name: 'list_dir', tool_call_id: 'toolu_9', content: 'arthur' },
    { role: 'user', content: 'Et ensuite ?' },
  ],
  tools: outils,
  think: true,
  stream: true,
})
envoye = recusAnthropic.at(-1) ?? {}
const tours = envoye.messages as { role: string; content: Obj[] }[]
verifier('historique : tool_use puis tool_result (même identifiant) en tête du tour suivant, rôles alternés', tours.map((t) => t.role).join(',') === 'user,assistant,user' && tours[1].content[1].type === 'tool_use' && tours[1].content[1].id === 'toolu_9' && tours[2].content[0].type === 'tool_result' && tours[2].content[0].tool_use_id === 'toolu_9' && tours[2].content[1].type === 'text', tours)
verifier('aucun bloc de réflexion renvoyé dans l’historique', !JSON.stringify(tours).includes('"thinking"'), tours)

// ---------- 5. gardes, désactivation, retrait
console.log('\n5. Gardes, désactivation, retrait')
r = await moteur('POST', '/chat', { model: 'api/openai/gpt-test', messages: [{ role: 'user', content: 'x' }] }, { Origin: 'http://site-malveillant.example' })
verifier('autre page (Origin étranger) : 403, rien n’est envoyé au fournisseur', r.statut === 403 && recusOpenAI.length === envoisOpenAI, recusOpenAI.length)
r = await appel('POST', '/api-en-ligne/api/chat', JSON.stringify({ model: 'api/openai/gpt-test', messages: [] }), { 'Content-Type': 'text/plain' })
verifier('requête « text/plain » (formulaire d’un autre site) : 403', r.statut === 403)
r = await reglages('/reglages', { id: 'openai', actif: false })
r = await moteur('GET', '/tags')
verifier('OpenAI désactivé : ses modèles disparaissent', !((r.json.models as Obj[]) ?? []).some((m) => String(m.name).startsWith('api/openai/')), r.json)
r = await moteur('POST', '/chat', { model: 'api/openai/gpt-test', messages: [{ role: 'user', content: 'x' }] })
verifier('modèle d’un fournisseur désactivé : 404 clair', r.statut === 404 && /désactivé/.test(String(r.json.error)), r.json)
r = await reglages('/retirer', { id: 'anthropic' })
verifier('Anthropic retiré : clé oubliée (fichier compris)', !((r.json.fournisseurs as Obj[]) ?? []).some((f) => f.id === 'anthropic') && !fs.readFileSync(fichier, 'utf8').includes(CLE_ANTHROPIC), r.json)

console.log(`\n${reussis} vérifications réussies, ${echecs.length} en échec${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
fs.rmSync(ETAT, { recursive: true, force: true })
process.exit(echecs.length ? 1 : 0)
