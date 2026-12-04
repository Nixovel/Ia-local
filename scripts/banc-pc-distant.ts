// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc du PC distant : le Lumen d'un Mac (agent/pc-distant.ts) se sert du Lumen d'un PC (agent/distant.ts) comme
 * serveur. Les deux greffons, vrais, dans ce processus : le serveur HTTPS du PC sur 127.0.0.1 seulement (rien d'ouvert
 * sur le réseau), devant un faux moteur ; le relais du Mac sur un faux serveur de Lumen. Dossier d'état temporaire
 * (LUMEN_ETAT_DIR) : ni l'état, ni le certificat, ni les appareils de l'utilisateur ne sont touchés.
 *
 * Vérifie : jumelage (lien, saisie à la main, mauvaise empreinte → rien n'est envoyé, mauvais code, adresses en
 * cascade), liste et état des modèles du PC, charger / décharger / préchauffer, discussion en flux (images, signes de
 * vie du PC retirés) et rassemblée, état du PC (mémoire, permissions), permission de télécharger et de supprimer (coupée
 * par défaut), routes interdites, jeton faux, révocation, gardes du relais (Origin, en-tête), autre certificat refusé.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-pc-distant.ts [--port 5191]
 */
import fs from 'node:fs'
import http from 'node:http'
import https from 'node:https'
import os from 'node:os'
import path from 'node:path'

const arg = (k: string, d: string) => {
  const i = process.argv.indexOf(k)
  return i >= 0 ? process.argv[i + 1] : d
}
const PORT_PC = Number(arg('--port', '5191'))

// ---------- dossier d'état temporaire, AVANT d'importer les greffons (ils lisent LUMEN_ETAT_DIR au chargement)
const ETAT = fs.mkdtempSync(path.join(os.tmpdir(), 'lumen-banc-pc-distant-'))
process.env.LUMEN_ETAT_DIR = ETAT
process.env.LUMEN_DISTANT_HOTE = '127.0.0.1'
fs.mkdirSync(path.join(ETAT, 'distant'), { recursive: true })
fs.writeFileSync(path.join(ETAT, 'distant', 'etat.json'), JSON.stringify({ actif: true, port: PORT_PC, appareils: [], internet: false, publique: '', regle: false, web: false }))
const { accesDistant } = await import('../agent/distant.ts')
const { pcDistant } = await import('../agent/pc-distant.ts')
const { creerCertificat } = await import('../agent/distant-certificat.ts')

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
    console.log(`  ÉCHEC ${nom}${detail === undefined ? '' : ` : ${typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 400)}`}`)
  }
}

/** Routes montées comme Connect : préfixe suivi de « / », « ? » ou de rien ; le préfixe est retiré de req.url. */
function routeur(routes: [string, Gestion][]) {
  return (req: http.IncomingMessage, res: http.ServerResponse) => {
    for (const [p, f] of routes) {
      const u = req.url ?? '/'
      if (u === p || u.startsWith(`${p}/`) || u.startsWith(`${p}?`)) {
        req.url = u.slice(p.length) || '/'
        f(req, res)
        return true
      }
    }
    return false
  }
}

// ---------- faux moteur de Lumen (côté PC) : ce que le serveur du PC lui relaie

const recu: { methode: string; url: string; corps: Obj }[] = []
const charges = new Set<string>()
let pullsCoupes = 0
const MODELE = 'lumen/lumen-faux-27b'
const lireTout = (req: http.IncomingMessage) =>
  new Promise<string>((r) => {
    let t = ''
    req.setEncoding('utf8')
    req.on('data', (c: string) => (t += c))
    req.on('end', () => r(t))
  })
const routesPc: [string, Gestion][] = []
const servirPc = routeur(routesPc)
const fauxMoteur = http.createServer(async (req, res) => {
  if (servirPc(req, res)) return
  const texte = await lireTout(req)
  const corps = (texte ? JSON.parse(texte) : {}) as Obj
  recu.push({ methode: req.method ?? '', url: req.url ?? '', corps })
  const json = (o: unknown, statut = 200) => {
    res.writeHead(statut, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify(o))
  }
  const u = req.url ?? ''
  if (u === '/lumen/api/tags')
    return json({
      models: [
        { name: MODELE, model: MODELE, size: 17e9, digest: 'abc', identifiant: 'hf.co/auteur/Faux-27B-GGUF:Q4_K_M', details: { family: 'qwen35', parameter_size: '27B' }, capabilities: ['completion', 'vision', 'thinking'], params: { temperature: 0.6, texte: 'non' }, system: 'secret de la fiche' },
      ],
    })
  if (u === '/lumen/api/ps') return json({ models: [...charges].map((name) => ({ name, model: name, size: 17e9, size_vram: 14e9, expires_at: new Date(Date.now() + 1800e3).toISOString(), context_length: 16384, lumen_port: 18100, lumen_attente: 0 })) })
  if (u === '/lumen/api/reglages') return json({ memoire: 'rapide' })
  if (u === '/lumen/api/show') return json({ template: '{{ reasoning_effort }} xhigh', details: { family: 'qwen35' }, model_info: { 'general.architecture': 'qwen35', 'qwen35.context_length': 262144 }, capabilities: ['completion', 'vision'], system: 'x' })
  if (u === '/lumen/api/generate') {
    if (corps.keep_alive === 0) charges.delete(String(corps.model))
    else charges.add(String(corps.model))
    return json({ done: true })
  }
  if (u === '/lumen/api/chat' && (corps.messages as Obj[])?.at(-1)?.content === 'silence') {
    // un mot, puis 20 s sans rien (comme un long appel d'outil assemblé en silence), puis la fin
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson' })
    res.write(`${JSON.stringify({ model: corps.model, message: { role: 'assistant', content: 'Un' }, done: false })}\n`)
    const t = setTimeout(() => res.end(`${JSON.stringify({ model: corps.model, message: { role: 'assistant', content: ' mot' }, done: true })}\n`), 20_000)
    res.on('close', () => clearTimeout(t))
    return
  }
  if (u === '/lumen/api/chat') {
    charges.add(String(corps.model))
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson' })
    // 2,5 s de « chargement » : le serveur du PC envoie ses signes de vie (lumen_attente), que le Mac doit retirer
    await new Promise((r) => setTimeout(r, 2500))
    for (const mot of ['Bon', 'jour', ' é', 'tranger']) {
      res.write(`${JSON.stringify({ model: corps.model, message: { role: 'assistant', content: mot }, done: false })}\n`)
      await new Promise((r) => setTimeout(r, 20))
    }
    res.end(`${JSON.stringify({ model: corps.model, message: { role: 'assistant', content: '' }, done: true, eval_count: 4 })}\n`)
    return
  }
  if (u === '/lumen/api/pull') {
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson' })
    res.write(`${JSON.stringify({ status: 'pulling manifest' })}\n`)
    // téléchargement « lent » : 10 s avant la fin (pour lui retirer la permission en route)
    if (String(corps.source).includes('lent')) {
      const t = setTimeout(() => res.end(`${JSON.stringify({ status: 'success' })}\n`), 10_000)
      res.on('close', () => {
        clearTimeout(t)
        pullsCoupes++
      })
      return
    }
    res.end(`${JSON.stringify({ status: 'success' })}\n`)
    return
  }
  if (u === '/lumen/api/delete') return json({})
  return json({ error: 'inconnu' }, 404)
})
await new Promise<void>((r) => fauxMoteur.listen(0, '127.0.0.1', r))
const portMoteur = (fauxMoteur.address() as { port: number }).port
;(accesDistant() as unknown as { configureServer: (s: unknown) => void }).configureServer({
  middlewares: { use: (p: string, f: Gestion) => routesPc.push([p, f]) },
  httpServer: fauxMoteur,
  config: { server: { port: portMoteur }, preview: {} },
})

// ---------- faux Lumen du Mac : le relais du PC distant

const routesMac: [string, Gestion][] = []
const servirMac = routeur(routesMac)
const faux_mac = http.createServer((req, res) => void (servirMac(req, res) || (res.writeHead(404), res.end())))
await new Promise<void>((r) => faux_mac.listen(0, '127.0.0.1', r))
const portMac = (faux_mac.address() as { port: number }).port
;(pcDistant() as unknown as { configureServer: (s: unknown) => void }).configureServer({ middlewares: { use: (p: string, f: Gestion) => routesMac.push([p, f]) } })

type Rep = { statut: number; json: Obj; texte: string; lignes: Obj[] }
function appel(port: number, methode: string, chemin: string, corps?: unknown, entetes: Record<string, string> = {}): Promise<Rep> {
  return new Promise((ok, ko) => {
    const d = corps === undefined ? undefined : Buffer.from(JSON.stringify(corps))
    const r = http.request(
      { host: '127.0.0.1', port, method: methode, path: chemin, headers: { Host: `127.0.0.1:${port}`, ...(d ? { 'Content-Type': 'application/json', 'Content-Length': String(d.length) } : {}), ...entetes } },
      async (res) => {
        const texte = await lireTout(res)
        let json: Obj = {}
        try {
          json = JSON.parse(texte) as Obj
        } catch {
          /* flux NDJSON */
        }
        const lignes = texte
          .split('\n')
          .filter((l) => l.trim())
          .map((l) => {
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
const reglagesPc = (chemin: string, corps?: unknown) => appel(portMoteur, corps === undefined ? 'GET' : 'POST', `/distant${chemin}`, corps, { 'x-lumen-distant': '1' })
const reglagesMac = (chemin: string, corps?: unknown) => appel(portMac, corps === undefined ? 'GET' : 'POST', `/pc-distant${chemin}`, corps, { 'x-lumen-distant': '1' })
const mac = (methode: string, chemin: string, corps?: unknown) => appel(portMac, methode, `/pc${chemin}`, corps)

/** Requête directe au serveur HTTPS du PC, comme un appareil (jeton donné ou non). */
function directPc(methode: string, chemin: string, jeton?: string, corps?: unknown): Promise<{ statut: number; json: Obj }> {
  return new Promise((ok, ko) => {
    const d = corps === undefined ? undefined : Buffer.from(JSON.stringify(corps))
    const r = https.request(
      { host: '127.0.0.1', port: PORT_PC, method: methode, path: chemin, rejectUnauthorized: false, headers: { ...(jeton ? { Authorization: `Bearer ${jeton}` } : {}), ...(d ? { 'Content-Type': 'application/json', 'Content-Length': String(d.length) } : {}) } },
      async (res) => {
        const t = await lireTout(res)
        let json: Obj = {}
        try {
          json = JSON.parse(t) as Obj
        } catch {
          /* pas du JSON */
        }
        ok({ statut: res.statusCode ?? 0, json })
      },
    )
    r.on('error', ko)
    r.end(d)
  })
}

for (let k = 0; k < 100 && !(await reglagesPc('/etat')).json.actif; k++) await new Promise((r) => setTimeout(r, 100))
console.log(`Banc du PC distant · état dans ${ETAT} · PC sur 127.0.0.1:${PORT_PC} · faux moteur ${portMoteur} · Mac ${portMac}`)

// ---------- 1. jumelage
console.log('\n1. Jumelage')
let code = (await reglagesPc('/jumelage', { ordinateur: true })).json
verifier('le PC donne un code d’ordinateur « XXXX-XXXX-XXXX » et une empreinte courte', /^[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}$/.test(String(code.code)) && /^([0-9A-F]{4} ){5}[0-9A-F]{4}$/.test(String(code.empreinte_courte)), code)
const avant = recu.length
const lignesJournal = () => ((reglagesPc('/etat') as Promise<Rep>).then((r) => (r.json.journal as Obj[]).length))
const journalAvant = await lignesJournal()
let r = await reglagesMac('/jumeler', { adresse: '127.0.0.1', port: PORT_PC, code: code.code, empreinte: '0000 0000 0000 0000 0000 0000' })
verifier('mauvaise empreinte : refusé (400 empreinte)', r.statut === 400 && r.json.code === 'empreinte', r.json)
verifier('mauvaise empreinte : rien n’est arrivé au PC (journal inchangé)', (await lignesJournal()) === journalAvant && recu.length === avant)
r = await reglagesMac('/jumeler', { adresse: '127.0.0.1', port: PORT_PC, code: code.code, empreinte: String(code.empreinte_courte).slice(0, 19) })
verifier('empreinte trop courte (16 chiffres) : refusée avant toute connexion', r.statut === 400 && r.json.code === 'refus' && (await lignesJournal()) === journalAvant, r.json)
r = await reglagesMac('/jumeler', { adresse: '127.0.0.1', port: PORT_PC, code: 'AAAA-BBBB-CCCC', empreinte: String(code.empreinte_courte) })
verifier('mauvais code : refusé par le PC (401)', r.statut === 401, r.json)
code = (await reglagesPc('/jumelage', { ordinateur: true })).json
// saisi à la main : minuscules, espaces, les 24 chiffres d'empreinte affichés
r = await reglagesMac('/jumeler', { adresse: '127.0.0.1', port: String(PORT_PC), code: ` ${String(code.code).toLowerCase().replace(/-/g, ' ')} `, empreinte: String(code.empreinte_courte).toLowerCase() })
verifier('jumelage à la main (code en minuscules, 24 chiffres d’empreinte)', r.statut === 200 && (r.json.pc as Obj)?.nom, r.json)
const appareils = (await reglagesPc('/etat')).json.appareils as Obj[]
const moi = appareils.at(-1) ?? {}
verifier('le PC voit un ordinateur, sans permission de gestion', moi.ordinateur === true && moi.gestion === false && ['mac', 'windows', 'linux'].includes(String(moi.plateforme)), moi)
const etatMac = JSON.parse(fs.readFileSync(path.join(ETAT, 'pc-distant', 'pc.json'), 'utf8')) as Obj
const jeton = String(etatMac.jeton)
verifier('le Mac garde jeton et empreinte complète (fichier pc.json)', /^[A-Za-z0-9_-]{43}$/.test(jeton) && etatMac.empreinte === code.empreinte)
if (process.platform !== 'win32') verifier('pc.json en droits 600', (fs.statSync(path.join(ETAT, 'pc-distant', 'pc.json')).mode & 0o777) === 0o600)

// ---------- 2. modèles et état
console.log('\n2. Modèles et état du PC')
r = await mac('GET', '/api/tags')
const liste = (r.json.models as Obj[]) ?? []
verifier('liste des modèles du PC, nommés « pc/lumen/… »', liste.length === 1 && liste[0].name === `pc/${MODELE}` && liste[0].identifiant === 'hf.co/auteur/Faux-27B-GGUF:Q4_K_M', r.json)
verifier('la consigne de la fiche ne sort pas du PC ; seuls les réglages numériques', liste[0] && !('system' in liste[0]) && JSON.stringify(liste[0].params) === '{"temperature":0.6}', liste[0])
r = await mac('POST', '/api/show', { model: `pc/${MODELE}` })
verifier('capacités et gabarit (show)', r.statut === 200 && String(r.json.template).includes('xhigh') && !('system' in r.json), r.json)
r = await mac('GET', '/api/ps')
verifier('aucun modèle chargé au départ', r.statut === 200 && (r.json.models as Obj[]).length === 0, r.json)
r = await reglagesMac('/etat?forcer=1')
const distant = r.json.distant as Obj
verifier('état du PC : mémoire, permissions (gestion coupée)', !!distant && Number((distant.materiel as Obj)?.ram_totale) > 0 && (distant.permissions as Obj)?.gestion === false, r.json)
verifier('connexion notée : à la maison, adresse 127.0.0.1', (r.json.connexion as Obj)?.etat === 'ok' && (r.json.connexion as Obj)?.internet === false, r.json.connexion)

// ---------- 3. changer de modèle
console.log('\n3. Changer de modèle à distance')
r = await mac('POST', '/api/generate', { model: `pc/${MODELE}`, keep_alive: '30m', options: { num_ctx: 16384 } })
verifier('charger un modèle du PC', r.statut === 200 && r.json.done_reason === 'load', r.json)
verifier('le moteur du PC a reçu { model, keep_alive } seulement', JSON.stringify(recu.at(-1)?.corps) === JSON.stringify({ model: MODELE, keep_alive: '30m' }), recu.at(-1))
r = await mac('GET', '/api/ps')
verifier('le modèle apparaît chargé (« pc/… »)', (r.json.models as Obj[]).some((m) => m.name === `pc/${MODELE}` && Number(m.size_vram) > 0), r.json)
r = await mac('POST', '/api/generate', { model: `pc/${MODELE}`, keep_alive: -1 })
verifier('« garder toujours » ramené à 24 h sur le PC', r.statut === 200 && recu.at(-1)?.corps.keep_alive === '24h', recu.at(-1))
r = await mac('POST', '/api/generate', { model: `pc/${MODELE}`, keep_alive: 0 })
verifier('décharger', r.statut === 200 && r.json.done_reason === 'unload', r.json)
r = await mac('GET', '/api/ps')
verifier('plus rien de chargé', (r.json.models as Obj[]).length === 0, r.json)
r = await mac('POST', '/api/generate', { model: 'pc/lumen/inconnu', keep_alive: '5m' })
verifier('modèle inconnu du PC : 404', r.statut === 404, r.json)
r = await mac('POST', '/api/generate', { model: `pc/${MODELE}`, prompt: 'génère' })
verifier('generate avec prompt : refusé (400)', r.statut === 400, r.json)
r = await reglagesMac('/prechauffer', { model: `pc/${MODELE}` })
verifier('préchauffer : accepté (202), en arrière-plan', r.statut === 202, r.json)
await new Promise((res) => setTimeout(res, 3000))

// ---------- 4. discussion
console.log('\n4. Discussion')
const image = Buffer.from('fausse image').toString('base64')
r = await mac('POST', '/api/chat', { model: `pc/${MODELE}`, messages: [{ role: 'user', content: 'Salut', images: [image] }], options: { temperature: 0.2, num_ctx: 16384 }, think: false, keep_alive: '30m', tools: [{ type: 'function', function: { name: 'lire_fichier', description: 'Lit un fichier sur le Mac', parameters: { type: 'object', properties: {} } } }], stream: true })
const contenu = r.lignes.map((l) => ((l.message as Obj)?.content as string) ?? '').join('')
verifier('réponse en flux, texte complet (accents compris)', r.statut === 200 && contenu === 'Bonjour étranger' && r.lignes.at(-1)?.done === true, r.texte)
verifier('signes de vie du PC (lumen_attente) retirés', !r.texte.includes('lumen_attente'), r.texte)
const envoye = recu.filter((x) => x.url === '/lumen/api/chat').at(-1)?.corps ?? {}
verifier('le PC a reçu l’image, l’outil (décrit, pas exécuté), keep_alive', ((envoye.messages as Obj[])?.[0]?.images as string[])?.[0] === image && (envoye.tools as Obj[])?.length === 1 && envoye.keep_alive === '30m', envoye)
r = await mac('POST', '/api/chat', { model: `pc/${MODELE}`, messages: [{ role: 'user', content: 'x' }], stream: false, options: { num_predict: 1 } })
verifier('stream false (préchauffage de l’interface) : une seule réponse rassemblée', r.statut === 200 && (r.json.message as Obj)?.content === 'Bonjour étranger' && r.json.done === true, r.texte)
r = await mac('POST', '/api/chat', { model: 'lumen/pas-du-pc', messages: [{ role: 'user', content: 'x' }] })
verifier('modèle sans « pc/ » refusé par le relais', r.statut === 400, r.json)
// le PC donne signe de vie pendant un long silence (appel d'outil assemblé), le Mac ne le montre pas
const direct = await new Promise<string>((ok) => {
  const d = Buffer.from(JSON.stringify({ model: MODELE, messages: [{ role: 'user', content: 'silence' }] }))
  const q = https.request({ host: '127.0.0.1', port: PORT_PC, method: 'POST', path: '/lumen/api/chat', rejectUnauthorized: false, headers: { Authorization: `Bearer ${jeton}`, 'Content-Type': 'application/json', 'Content-Length': String(d.length) } }, (s) => void lireTout(s).then(ok))
  q.end(d)
})
verifier('20 s de silence du moteur : le PC envoie des signes de vie (lumen_vie) à l’ordinateur', direct.includes('"lumen_vie"') && direct.includes(' mot'), direct)
process.env.LUMEN_PC_SILENCE_S = '6'
const tSilence = Date.now()
r = await mac('POST', '/api/chat', { model: `pc/${MODELE}`, messages: [{ role: 'user', content: 'silence' }] })
process.env.LUMEN_PC_SILENCE_S = ''
verifier(`PC muet au-delà du délai (6 s ici, 90 s d’habitude) : réponse arrêtée avec un message, en ${((Date.now() - tSilence) / 1000).toFixed(1)} s`, r.lignes.at(-1)?.error && String(r.lignes.at(-1)?.error).includes('ne répond plus') && Date.now() - tSilence < 15_000, r.texte)

// ---------- 5. télécharger, supprimer : permission
console.log('\n5. Télécharger et supprimer (permission par appareil)')
r = await mac('DELETE', '/api/delete', { model: `pc/${MODELE}` })
verifier('supprimer sans permission : 403', r.statut === 403, r.json)
r = await mac('POST', '/api/pull', { model: 'pc/lumen/lumen-hf.co-a-b-gguf-q4_k_m', source: 'https://huggingface.co/a/b/resolve/main/b.gguf', stream: true })
verifier('télécharger sans permission : 403', r.statut === 403, r.json)
r = await reglagesPc('/permission', { id: moi.id, gestion: true })
verifier('permission donnée sur le PC', r.statut === 200 && (r.json.appareils as Obj[]).find((a) => a.id === moi.id)?.gestion === true, r.json)
r = await mac('POST', '/api/pull', { model: 'pc/lumen/x', source: 'https://exemple.com/virus.gguf' })
verifier('source hors Hugging Face refusée', r.statut === 400, r.json)
r = await mac('POST', '/api/pull', { model: 'pc/lumen/lumen-hf.co-a-b-gguf-q4_k_m', source: 'https://huggingface.co/a/b/resolve/main/b.gguf', sha256: { 'b.gguf': 'a'.repeat(64) }, vision: false, identifiant: 'hf.co/a/b:Q4_K_M', stream: true })
verifier('télécharger avec permission : progression relayée', r.statut === 200 && r.lignes.at(-1)?.status === 'success', r.texte)
r = await mac('DELETE', '/api/delete', { model: `pc/${MODELE}` })
verifier('supprimer avec permission', r.statut === 200 && recu.at(-1)?.url === '/lumen/api/delete' && JSON.stringify(recu.at(-1)?.corps) === JSON.stringify({ model: MODELE }), recu.at(-1))
// permission retirée pendant un téléchargement : il s'arrête tout de suite
const tPull = Date.now()
const lent = mac('POST', '/api/pull', { model: 'pc/lumen/lumen-lent', source: 'hf.co/auteur/lent-GGUF:Q4_K_M', stream: true })
await new Promise((res) => setTimeout(res, 800))
await reglagesPc('/permission', { id: moi.id, gestion: false })
r = await lent
await new Promise((res) => setTimeout(res, 300))
verifier(`permission retirée en plein téléchargement : arrêté en ${((Date.now() - tPull) / 1000).toFixed(1)} s (10 s prévues)`, Date.now() - tPull < 5000 && pullsCoupes === 1 && !!r.lignes.at(-1)?.error, r.texte)

// ---------- 6. ce qui reste interdit
console.log('\n6. Routes interdites, jeton faux')
for (const [m, c] of [
  ['POST', '/agent/run'],
  ['GET', '/agent/fichier'],
  ['GET', '/lumen/api/bibliotheque'],
  ['POST', '/lumen/api/copy'],
  ['POST', '/lumen/api/embed'],
  ['GET', '/strata/api/tags'],
  ['GET', '/distant/etat'],
  ['GET', '/index.html'],
] as const) {
  const x = await directPc(m, c, jeton, m === 'POST' ? {} : undefined)
  verifier(`${m} ${c} avec le jeton : 404`, x.statut === 404, x)
}
let x = await directPc('GET', '/v1/etat', 'A'.repeat(43))
verifier('jeton faux : 401', x.statut === 401 && x.json.revoque === true, x)
x = await directPc('GET', '/v1/etat')
verifier('sans jeton : 401', x.statut === 401, x)
r = await appel(portMac, 'GET', '/pc/api/tags', undefined, { Origin: 'https://site-malveillant.example' })
verifier('relais du Mac : page d’un autre site refusée (403)', r.statut === 403, r.json)
r = await appel(portMac, 'GET', '/pc/api/tags', undefined, { Host: 'site-malveillant.example' })
verifier('relais du Mac : autre nom d’hôte refusé (403, « DNS rebinding »)', r.statut === 403, r.json)
r = await appel(portMac, 'POST', '/pc/api/generate', { model: `pc/${MODELE}`, keep_alive: 0 }, { Origin: 'http://localhost:3000' })
verifier('relais du Mac : autre page servie en local (localhost:3000) refusée (403)', r.statut === 403, r.json)
r = await appel(portMac, 'POST', '/pc/api/generate', { model: `pc/${MODELE}`, keep_alive: 0 }, { 'Content-Type': 'text/plain' })
verifier('relais du Mac : requête « simple » en text/plain refusée (403, pas de CSRF)', r.statut === 403, r.json)
r = await appel(portMac, 'POST', '/pc/api/show', { model: `pc/${MODELE}` }, { Origin: `http://127.0.0.1:${portMac}` })
verifier('relais du Mac : la page de Lumen elle-même passe', r.statut === 200, r.json)
r = await appel(portMac, 'GET', '/pc-distant/etat')
verifier('réglages du Mac sans l’en-tête x-lumen-distant : 403', r.statut === 403, r.json)
// Vite accorde la pré-vérification CORS à toute origine localhost : l'en-tête seul ne suffit pas
r = await appel(portMoteur, 'POST', '/distant/jumelage', { ordinateur: true }, { 'x-lumen-distant': '1', Origin: 'http://localhost:3000' })
verifier('réglages du PC : autre page servie en local (localhost:3000) refusée (403), aucun code donné', r.statut === 403 && !r.json.code, r.json)
r = await appel(portMoteur, 'GET', '/distant/etat', undefined, { 'x-lumen-distant': '1', Origin: 'http://127.0.0.1:8188', 'Sec-Fetch-Site': 'same-site' })
verifier('réglages du PC : page d’un autre port de 127.0.0.1 refusée (403)', r.statut === 403, r.json)
r = await appel(portMac, 'GET', '/pc-distant/etat', undefined, { 'x-lumen-distant': '1', Origin: 'http://localhost:3000' })
verifier('réglages du Mac : autre page servie en local (localhost:3000) refusée (403)', r.statut === 403, r.json)
r = await appel(portMoteur, 'GET', '/distant/etat', undefined, { 'x-lumen-distant': '1', Origin: `http://127.0.0.1:${portMoteur}`, 'Sec-Fetch-Site': 'same-origin' })
verifier('réglages du PC : la page de Lumen elle-même passe', r.statut === 200, r.json)

// ---------- 7. adresses en cascade, autre certificat
console.log('\n7. Adresses en cascade, autre certificat')
await reglagesMac('/oublier', {})
verifier('oublier : le PC retire cet ordinateur', !((await reglagesPc('/etat')).json.appareils as Obj[]).some((a) => a.id === moi.id))
code = (await reglagesPc('/jumelage', { ordinateur: true })).json
// lien collé, première adresse injoignable (réseau non routé), la bonne ensuite
const lien = new URL(String(code.lien))
lien.searchParams.set('a', `10.255.255.1,127.0.0.1`)
const t0 = Date.now()
r = await reglagesMac('/jumeler', { lien: lien.toString() })
verifier(`jumelage par lien, adresse injoignable d’abord : jumelé en ${Date.now() - t0} ms`, r.statut === 200 && (r.json.connexion as Obj)?.adresse === `127.0.0.1:${PORT_PC}`, r.json)
r = await mac('GET', '/api/tags') // comme l'interface juste après le jumelage : la liste est gardée
// un autre serveur HTTPS (autre certificat) sur une adresse ajoutée ; le vrai PC arrêté
const autre = creerCertificat('Imposteur', ['127.0.0.1'])
let requetesImposteur = 0
const imposteur = https.createServer({ key: autre.cle, cert: autre.certificat }, (_q, s) => {
  requetesImposteur++
  s.end('{}')
})
await new Promise<void>((res) => imposteur.listen(0, '127.0.0.1', res))
const portImposteur = (imposteur.address() as { port: number }).port
await reglagesMac('/adresse', { adresse: `127.0.0.1:${portImposteur}` })
await reglagesPc('/activer', { actif: false })
r = await mac('POST', '/api/generate', { model: `pc/${MODELE}`, keep_alive: '5m' })
verifier('PC arrêté, autre certificat à l’autre adresse : refusé (empreinte)', r.statut === 502 && r.json.code === 'empreinte', r.json)
verifier('l’imposteur n’a reçu aucune requête (ni jeton ni contenu)', requetesImposteur === 0)
// liste gardée 15 s : au-delà, le relais redemande au PC, qui ne répond plus
await new Promise((res) => setTimeout(res, 15_500))
r = await mac('GET', '/api/tags')
verifier('PC injoignable : sa dernière liste de modèles reste', (r.json.models as Obj[])?.[0]?.name === `pc/${MODELE}`, r.json)
r = await mac('GET', '/api/ps')
verifier('PC injoignable : aucun modèle chargé, sans erreur', r.statut === 200 && (r.json.models as Obj[]).length === 0, r.json)
imposteur.close()
await reglagesPc('/activer', { actif: true })
await new Promise((res) => setTimeout(res, 300))

// ---------- 8. révocation
console.log('\n8. Révocation par le PC')
const id = ((await reglagesPc('/etat')).json.appareils as Obj[]).at(-1)?.id
await reglagesPc('/revoquer', { id })
r = await reglagesMac('/etat?forcer=1')
verifier('le Mac voit l’accès retiré', (r.json.pc as Obj)?.revoque === true, r.json)
r = await mac('GET', '/api/tags')
verifier('plus de modèles du PC dans le sélecteur', (r.json.models as Obj[]).length === 0, r.json)

console.log(`\n${reussis} vérifications réussies, ${echecs.length} en échec${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
await reglagesPc('/activer', { actif: false })
fauxMoteur.close()
faux_mac.close()
fs.rmSync(ETAT, { recursive: true, force: true })
process.exit(echecs.length ? 1 : 0)
