// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Un Mac qui se sert des modèles d'un PC (agent/pc-distant.ts → agent/distant.ts) : le PC ne fait que réfléchir, les
 * outils (commandes, fichiers, labo) agissent sur le Mac.
 *
 *   node scripts/test-mac-pc.mjs
 *
 *  1. Vraie chaîne, dans un seul processus : pont et relais du Mac, connexion chiffrée au certificat épinglé, accès
 *     distant du PC, faux moteur. Une longue séance de labo (captures d'écran, fichier de 60 Ko, douze actions à la fois)
 *     arrive entière au moteur, outils compris.
 *  2. L'action demandée par le modèle s'exécute par le pont du Mac : le fichier est créé chez lui. Le PC n'ouvre aucune
 *     route d'outil à distance.
 *  3. Les limites du téléphone restent les siennes.
 *  4. Conversation commencée sur le PC puis continuée sur le Mac (synchronisation) : chaque ordinateur garde SON dossier de
 *     travail, et le modèle est prévenu du changement d'ordinateur.
 *  5. Dossier de travail absent de cet ordinateur : la commande est refusée, jamais lancée ailleurs.
 *  6. Modèles de Strata (géants) : vus par le Mac et le téléphone sous « lumen/strata-… », servis par Strata ; Strata absent
 *     ou en panne, la liste du moteur de Lumen reste entière.
 * Tout se passe sur 127.0.0.1 et dans un dossier temporaire ; aucun modèle n'est appelé.
 */
import { mkdirSync, mkdtempSync, existsSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import { request } from 'node:https'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { isDeepStrictEqual } from 'node:util'

const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-test-mac-pc-'))
const MAISON = path.join(TMP, 'maison')
mkdirSync(MAISON)
const portLibre = () =>
  new Promise((ok) => {
    const s = net.createServer().listen(0, '127.0.0.1', () => {
      const { port } = s.address()
      s.close(() => ok(port))
    })
  })
const PORT_PC = await portLibre()
Object.assign(process.env, { HOME: MAISON, USERPROFILE: MAISON, LUMEN_ETAT_DIR: path.join(TMP, 'etat'), LUMEN_DONNEES_DIR: path.join(TMP, 'donnees'), LUMEN_DISTANT_HOTE: '127.0.0.1' })
mkdirSync(path.join(TMP, 'etat', 'distant'), { recursive: true })
writeFileSync(path.join(TMP, 'etat', 'distant', 'etat.json'), JSON.stringify({ actif: true, port: PORT_PC, appareils: [], eveil: false }))

await import('./ts-ext.mjs')
const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (...p) => import(pathToFileURL(path.join(RACINE, ...p)).href)
const { accesDistant } = await imp('agent', 'distant.ts')
const { pcDistant } = await imp('agent', 'pc-distant.ts')
const { agentBridge } = await imp('agent', 'bridge.ts')
const ag = await imp('src', 'lib', 'agent.ts')
const { buildMessages } = await imp('src', 'lib', 'historique.ts')

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`.slice(0, 600) : ''}`)
  }
}

/** Serveur HTTP local qui monte des greffons de Lumen comme le fait Vite. */
async function serveur(greffons, reste) {
  const couches = []
  const srv = http.createServer((req, res) => {
    const suivante = (i) => {
      const c = couches[i]
      if (!c) return reste ? reste(req, res) : void res.writeHead(404).end()
      if (c.chemin && !(req.url === c.chemin || req.url.startsWith(`${c.chemin}/`))) return suivante(i + 1)
      const url = req.url
      if (c.chemin) req.url = url.slice(c.chemin.length) || '/'
      c.f(req, res, () => {
        req.url = url
        suivante(i + 1)
      })
    }
    suivante(0)
  })
  await new Promise((r) => srv.listen(0, '127.0.0.1', r))
  const vite = { httpServer: srv, config: { server: {}, preview: {} }, middlewares: { use: (a, b) => couches.push(b ? { chemin: a, f: b } : { f: a }) } }
  for (const g of greffons) g.configurePreviewServer(vite)
  return { srv, base: `http://127.0.0.1:${srv.address().port}` }
}

const MODELE = 'lumen/lumen-essai'
const recues = []
const GEANT = 'strata/geant-v1'
const ALIAS = 'lumen/strata-geant-v1'
let strata = 'absent' // absent | present | panne
const versStrata = []
let reponse = [{ message: { role: 'assistant', content: 'Bien reçu.' }, done: true }]
const moteur = async (req, res) => {
  let t = ''
  for await (const c of req) t += c
  const json = (o) => res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(o))
  if (req.url === '/lumen/api/tags') return json({ models: [{ name: MODELE, model: MODELE, size: 1, details: {}, capabilities: ['completion', 'tools', 'vision'] }] })
  if (req.url === '/lumen/api/ps') return json({ models: [] })
  if (req.url.startsWith('/strata/')) {
    if (strata === 'absent') return void res.writeHead(404).end('<!doctype html>')
    if (strata === 'panne') return void req.socket.destroy()
    if (req.url === '/strata/api/tags') return json({ models: [{ name: GEANT, model: GEANT, size: 0, details: {}, capabilities: ['completion', 'thinking'] }] })
    if (req.url === '/strata/api/ps') return json({ models: [{ name: GEANT, model: GEANT, size: 0, size_vram: 0 }] })
    versStrata.push({ url: req.url, ...JSON.parse(t) })
    if (req.url !== '/strata/api/chat') return json({ capabilities: ['completion', 'thinking'], done: true })
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson' })
    return void res.end(`${JSON.stringify({ model: GEANT, message: { role: 'assistant', content: 'Réponse du géant.' }, done: true })}\n`)
  }
  if (req.url !== '/lumen/api/chat') return void res.writeHead(404).end('{}')
  recues.push(JSON.parse(t))
  res.writeHead(200, { 'Content-Type': 'application/x-ndjson' })
  res.end(reponse.map((l) => `${JSON.stringify(l)}\n`).join(''))
}

const pc = await serveur([accesDistant()], moteur)
const mac = await serveur([agentBridge(), pcDistant()])
const JSON_SEUL = { 'Content-Type': 'application/json' }
const REGLAGES = { 'x-lumen-distant': '1', ...JSON_SEUL }
const poster = (url, corps, entetes = JSON_SEUL) => fetch(url, { method: 'POST', headers: entetes, body: JSON.stringify(corps) })

/** Une discussion du Mac avec le modèle du PC : statut, lignes reçues, et ce que le moteur du PC a lu. */
async function discuter(messages, tools) {
  recues.length = 0
  const r = await poster(`${mac.base}/pc/api/chat`, { model: `pc/${MODELE}`, messages, ...(tools ? { tools } : {}), stream: true })
  const lignes = (await r.text()).split('\n').filter(Boolean).map((l) => JSON.parse(l))
  return { statut: r.status, lignes, erreur: lignes.find((l) => l.error)?.error ?? '', lu: recues[0] }
}

/** Requête directe à l'accès distant du PC, comme un appareil jumelé (`jeton`). */
const auPc = (methode, chemin, corps, jeton) =>
  new Promise((fini, rate) => {
    const r = request({ host: '127.0.0.1', port: PORT_PC, path: chemin, method: methode, rejectUnauthorized: false, headers: { ...JSON_SEUL, ...(jeton ? { Authorization: `Bearer ${jeton}` } : {}) } }, (rep) => {
      let t = ''
      rep.on('data', (c) => (t += c)).on('end', () => fini({ statut: rep.statusCode, texte: t }))
    })
    r.on('error', rate)
    r.end(corps === undefined ? undefined : JSON.stringify(corps))
  })

try {
  // ---------- Jumelage ----------
  let etat = {}
  for (let i = 0; i < 100 && !etat.actif; i++) {
    etat = await (await fetch(`${pc.base}/distant/etat`, { headers: REGLAGES })).json()
    if (!etat.actif) await new Promise((r) => setTimeout(r, 100))
  }
  const j = await (await poster(`${pc.base}/distant/jumelage`, { ordinateur: true }, REGLAGES)).json()
  const vue = await poster(`${mac.base}/pc-distant/jumeler`, { adresse: '127.0.0.1', port: PORT_PC, code: j.code, empreinte: j.empreinte_courte }, REGLAGES)
  verifier('le Mac se jumelle au PC', vue.status === 200, await vue.clone().text())

  // ---------- 1. Séance de labo ----------
  const PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='
  const appel = (id, name, args, output = 'fait', image = false) => ({ id, name, args, status: 'done', output, ...(image ? { image: `data:image/png;base64,${PNG}` } : {}) })
  const gros = 'print("bonjour")\n'.repeat(3600)
  const etapes = [
    [appel('a1', 'lab_write_file', { lab: 'linux', path: 'jeu.py', content: gros })],
    Array.from({ length: 12 }, (_, i) => appel(`b${i}`, 'lab_run', { lab: 'linux', command: `echo ${i}` })),
    ...Array.from({ length: 20 }, (_, i) => [appel(`c${i}`, 'lab_screenshot', { lab: 'linux' }, `écran ${i}`, true)]),
  ]
  const conversation = [
    { id: 'u1', role: 'user', content: 'Écris un jeu et teste-le dans le labo.', createdAt: 1, dossier: '' },
    ...etapes.map((toolCalls, i) => ({ id: `r${i}`, role: 'assistant', content: '', createdAt: 2 + i, toolCalls })),
    { id: 'u2', role: 'user', content: 'Continue.', createdAt: 50, dossier: '' },
  ]
  const messages = buildMessages(conversation, 'Tu es Lumen.', true)
  const outils = [...ag.TOOLS, ...ag.WEB_TOOLS, ...ag.LAB_TOOLS, ...ag.CALC_TOOLS, ...(ag.PHONE_TOOLS ?? [])]
  // Chaque cas seul : les messages sans outil, et l'étape (appels et résultats) dont les numéros commencent ainsi
  const avec = (debut) => messages.filter((m) => {
    const id = m.tool_call_id ?? m.tool_calls?.[0].id
    return !id || id.startsWith(debut)
  })
  for (const [nom, debut] of [['une capture d’écran du labo', 'c0'], ['un fichier de 60 Ko écrit par l’IA', 'a1'], ['douze actions à la fois', 'b']]) {
    const r = await discuter(avec(debut), outils)
    verifier(`${nom} : accepté par le PC`, r.statut === 200 && !r.erreur, r.erreur || r.statut)
  }
  const tout = await discuter(messages, outils)
  const ecart = messages.findIndex((m, i) => !isDeepStrictEqual(JSON.parse(JSON.stringify(m)), tout.lu?.messages?.[i]))
  verifier('séance de labo entière : lue telle quelle par le moteur du PC', ecart < 0 && tout.lu?.messages?.length === messages.length, tout.erreur || [ecart, messages[ecart], tout.lu?.messages?.[ecart]].map((x) => JSON.stringify(x)?.slice(0, 180)).join(' / '))
  verifier(`les ${outils.length} outils arrivent au modèle`, JSON.stringify(tout.lu?.tools) === JSON.stringify(outils), tout.erreur)

  // 40 captures de 1 Mo : plus que la limite du téléphone (32 Mo), moins que celle d'un ordinateur (64 Mo)
  const lourd = await discuter([{ role: 'user', content: 'Regarde.' }, ...Array.from({ length: 40 }, (_, i) => ({ role: 'tool', tool_name: 'lab_screenshot', tool_call_id: `l${i}`, content: 'écran', images: ['A'.repeat(1_048_576)] }))])
  verifier('40 Mo de captures : acceptés par le PC', lourd.statut === 200 && !lourd.erreur && lourd.lu?.messages?.length === 41, lourd.erreur || lourd.statut)

  // ---------- 2. Les outils agissent sur le Mac ----------
  const chantier = path.join(MAISON, 'chantier')
  mkdirSync(chantier)
  reponse = [
    { message: { role: 'assistant', content: '', tool_calls: [{ id: 'x1', function: { name: 'write_file', arguments: { path: 'depuis-le-pc.txt', content: 'écrit sur le Mac' } } }] }, done: false },
    { message: { role: 'assistant', content: '' }, done: true },
  ]
  const demande = (await discuter([{ role: 'user', content: 'Crée un fichier.' }], outils)).lignes.flatMap((l) => l.message?.tool_calls ?? [])[0]?.function
  const { token } = await (await fetch(`${mac.base}/agent/token`)).json()
  const outil = async (name, args, cwd) => (await poster(`${mac.base}/agent/tool`, { name, args, cwd }, { ...JSON_SEUL, 'x-lumen-token': token })).json()
  await outil(demande?.name, demande?.arguments, chantier)
  const cree = path.join(chantier, 'depuis-le-pc.txt')
  verifier('fichier demandé par l’IA du PC : créé sur le Mac', existsSync(cree) && readFileSync(cree, 'utf8') === 'écrit sur le Mac')
  const jeton = JSON.parse(readFileSync(path.join(TMP, 'etat', 'pc-distant', 'pc.json'), 'utf8')).jeton
  const portes = [await auPc('GET', '/agent/token', undefined, jeton), await auPc('POST', '/agent/tool', {}, jeton)].map((r) => r.statut)
  verifier('le PC n’ouvre aucun outil à distance', portes.every((s) => s === 404), portes)

  // ---------- 3. Le téléphone garde ses limites ----------
  const tel = await (await poster(`${pc.base}/distant/jumelage`, {}, REGLAGES)).json()
  const jumele = await auPc('POST', '/v1/jumeler', { code: new URL(tel.lien).searchParams.get('c'), nom: 'Téléphone', plateforme: 'android' })
  const refus = await auPc('POST', '/lumen/api/chat', { model: MODELE, messages }, JSON.parse(jumele.texte).jeton)
  verifier('la même séance venue d’un téléphone est refusée', jumele.statut === 200 && refus.statut === 400, refus)

  // ---------- 6. Modèles de Strata à distance ----------
  const tele = JSON.parse(jumele.texte).jeton
  const noms = async (quoi = 'tags') => JSON.parse((await auPc('GET', `/lumen/api/${quoi}`, undefined, tele)).texte).models?.map((m) => m.name)
  verifier('Strata absent : la liste du moteur de Lumen seule', isDeepStrictEqual(await noms(), [MODELE]), await noms())
  strata = 'panne'
  verifier('Strata en panne : la liste du moteur de Lumen reste', isDeepStrictEqual(await noms(), [MODELE]), await noms())
  strata = 'present'
  verifier('téléphone : le géant est dans la liste', isDeepStrictEqual(await noms(), [MODELE, ALIAS]), await noms())
  verifier('téléphone : le géant chargé est vu chargé', isDeepStrictEqual(await noms('ps'), [ALIAS]), await noms('ps'))
  const avantChat = recues.length
  const dit = await auPc('POST', '/lumen/api/chat', { model: ALIAS, messages: [{ role: 'user', content: 'Bonjour' }] }, tele)
  verifier('téléphone : Strata répond, sous son vrai nom, et lui seul', /Réponse du géant/.test(dit.texte) && versStrata.at(-1)?.model === GEANT && recues.length === avantChat, dit)
  const charge = await auPc('POST', '/lumen/api/generate', { model: ALIAS, keep_alive: 0 }, tele)
  verifier('téléphone : le géant se décharge à distance', charge.statut === 200 && versStrata.at(-1)?.url === '/strata/api/generate' && versStrata.at(-1)?.keep_alive === 0, charge)
  const chauffe = await auPc('POST', '/v1/prechauffer', { model: ALIAS }, tele)
  await new Promise((r) => setTimeout(r, 200))
  verifier('téléphone : le géant se prépare à l’avance', chauffe.statut === 202 && versStrata.at(-1)?.url === '/strata/api/chat' && versStrata.at(-1)?.options?.num_predict === 1, chauffe)
  const brut = await auPc('POST', '/lumen/api/chat', { model: GEANT, messages: [{ role: 'user', content: 'Bonjour' }] }, tele)
  const direct = await auPc('GET', '/strata/api/tags', undefined, tele)
  verifier('les chemins de Strata restent fermés à distance', brut.statut === 400 && direct.statut === 404, [brut.statut, direct.statut])
  const inconnu = versStrata.length
  await auPc('POST', '/lumen/api/chat', { model: 'lumen/strata-autre', messages: [{ role: 'user', content: 'Bonjour' }] }, tele)
  verifier('un modèle que Strata n’annonce pas ne l’atteint jamais', versStrata.length === inconnu, versStrata.at(-1))
  const surMac = await poster(`${mac.base}/pc/api/chat`, { model: `pc/${ALIAS}`, messages: [{ role: 'user', content: 'Bonjour' }], stream: true })
  verifier('Mac : le géant répond', surMac.status === 200 && /Réponse du géant/.test(await surMac.text()) && versStrata.at(-1)?.model === GEANT, surMac.status)
  const fiche = await (await poster(`${mac.base}/pc/api/show`, { model: `pc/${ALIAS}` })).json()
  verifier('Mac : ses capacités arrivent', fiche.capabilities?.includes('thinking'), fiche)

  // ---------- 5. Dossier de travail absent ----------
  const absent = await outil('run_command', { command: 'echo lance' }, path.join(MAISON, 'absent'))
  verifier('dossier absent : commande refusée, avec la marche à suivre', !absent.ok && /set_working_dir/.test(absent.output) && !/lance\s/.test(absent.output), absent)
  const retour = await outil('set_working_dir', { path: chantier }, path.join(MAISON, 'absent'))
  verifier('dossier absent : set_working_dir remet en route', retour.ok && retour.cwd === chantier, retour)

  // ---------- 4. Conversation passée du PC au Mac ----------
  const conv = { cwd: 'C:\\Users\\moi\\projet' }
  verifier('dossier du PC ignoré sur le Mac', ag.dossierDe(conv, 'macOS') === undefined)
  verifier('dossier du PC gardé sur le PC', ag.dossierDe(conv, 'Windows') === conv.cwd)
  Object.assign(conv, ag.noterDossier(conv, '/Users/moi/projet', 'macOS'))
  verifier('chaque ordinateur garde le sien', ag.dossierDe(conv, 'macOS') === '/Users/moi/projet' && ag.dossierDe(conv, 'Windows') === 'C:\\Users\\moi\\projet', conv)
  const suite = [
    { id: 'm1', role: 'user', content: 'Crée le projet.', createdAt: 1, dossier: 'C:\\Users\\moi\\projet' },
    { id: 'm2', role: 'assistant', content: 'Fait.', createdAt: 2, toolCalls: [appel('z1', 'run_command', { command: 'mkdir projet' })] },
    { id: 'm3', role: 'user', content: 'Continue ici.', createdAt: 3, dossier: '', poste: 'macOS' },
    { id: 'm4', role: 'assistant', content: 'D’accord.', createdAt: 4 },
    { id: 'm5', role: 'user', content: 'Encore.', createdAt: 5, dossier: '', poste: 'macOS' },
  ]
  const dits = buildMessages(suite, '', false).filter((m) => m.role === 'user').map((m) => /autre ordinateur/.test(m.content))
  verifier('le modèle est prévenu du changement d’ordinateur, une seule fois', JSON.stringify(dits) === '[false,true,false]', dits)
  verifier('sans changement d’ordinateur : historique inchangé', !messages.some((m) => /autre ordinateur/.test(m.content)))
} catch (e) {
  echecs.push(`exception : ${e.stack}`)
} finally {
  pc.srv.close()
  mac.srv.close()
  setTimeout(() => {
    rmSync(TMP, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
    console.log(echecs.length ? `\n${echecs.length} échec(s), ${ok} réussis\n${echecs.join('\n')}` : `\nTout est bon : ${ok} vérifications`)
    process.exit(echecs.length ? 1 : 0)
  }, 500)
}
