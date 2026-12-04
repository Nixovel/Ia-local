// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc de l'accès par Tor (agent/tor.ts) : le PC publie un service .onion (agent/distant.ts), le Mac le joint par son
 * client tor (agent/pc-distant.ts). Les deux greffons, vrais, dans ce processus, avec le VRAI réseau Tor (il faut
 * Internet et le programme tor : brew install tor) ; le PC devant un faux moteur, le Mac sur un faux serveur de Lumen.
 * Dossier d'état temporaire (LUMEN_ETAT_DIR) : ni l'état, ni le certificat, ni les appareils de l'utilisateur ne sont
 * touchés ; le serveur direct du PC n'écoute que sur 127.0.0.1.
 *
 * Le jumelage passe par un relais local (127.0.0.1) qui est ensuite coupé : il ne reste au Mac que l'adresse .onion.
 * Vérifie : service publié (adresse .onion stable), jumelage à la maison, puis par Tor seulement : liste des modèles,
 * discussion en flux, état « par Tor », journal du PC (« tor », Internet) ; par Tor : jeton faux et jumelage d'un
 * téléphone refusés, jumelage d'un ordinateur accepté une seule fois avec son code, jetons faux en rafale bloqués sans
 * bloquer le Mac jumelé ; arrêt de Tor.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-tor.ts [--port 5193]
 */
import fs from 'node:fs'
import http from 'node:http'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import tls from 'node:tls'

const arg = (k: string, d: string) => {
  const i = process.argv.indexOf(k)
  return i >= 0 ? process.argv[i + 1] : d
}
const PORT_PC = Number(arg('--port', '5193'))

const ETAT = fs.mkdtempSync(path.join(os.tmpdir(), 'lumen-banc-tor-'))
process.env.LUMEN_ETAT_DIR = ETAT
process.env.LUMEN_DISTANT_HOTE = '127.0.0.1'
fs.mkdirSync(path.join(ETAT, 'distant'), { recursive: true })
fs.writeFileSync(path.join(ETAT, 'distant', 'etat.json'), JSON.stringify({ actif: true, port: PORT_PC, appareils: [], internet: false, publique: '', regle: false, web: false, tor: true }))
const { accesDistant } = await import('../agent/distant.ts')
const { pcDistant } = await import('../agent/pc-distant.ts')
const { connecterSocks } = await import('../agent/tor.ts')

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
const pause = (ms: number) => new Promise((r) => setTimeout(r, ms))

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
const lireTout = (req: http.IncomingMessage) =>
  new Promise<string>((r) => {
    let t = ''
    req.setEncoding('utf8')
    req.on('data', (c: string) => (t += c))
    req.on('end', () => r(t))
  })

// ---------- faux moteur de Lumen (côté PC)
const MODELE = 'lumen/lumen-faux-27b'
const routesPc: [string, Gestion][] = []
const servirPc = routeur(routesPc)
const fauxMoteur = http.createServer(async (req, res) => {
  if (servirPc(req, res)) return
  const texte = await lireTout(req)
  const corps = (texte ? JSON.parse(texte) : {}) as Obj
  const json = (o: unknown, statut = 200) => {
    res.writeHead(statut, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify(o))
  }
  const u = req.url ?? ''
  if (u === '/lumen/api/tags') return json({ models: [{ name: MODELE, model: MODELE, size: 17e9, digest: 'abc', details: { family: 'qwen35', parameter_size: '27B' }, capabilities: ['completion'] }] })
  if (u === '/lumen/api/ps') return json({ models: [] })
  if (u === '/lumen/api/reglages') return json({ memoire: 'rapide' })
  if (u === '/lumen/api/chat') {
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson' })
    for (const mot of ['Bon', 'jour', ' par', ' Tor']) {
      res.write(`${JSON.stringify({ model: corps.model, message: { role: 'assistant', content: mot }, done: false })}\n`)
      await pause(20)
    }
    res.end(`${JSON.stringify({ model: corps.model, message: { role: 'assistant', content: '' }, done: true, eval_count: 4 })}\n`)
    return
  }
  return json({ error: 'inconnu' }, 404)
})
await new Promise<void>((r) => fauxMoteur.listen(0, '127.0.0.1', r))
const portMoteur = (fauxMoteur.address() as { port: number }).port
;(accesDistant() as unknown as { configureServer: (s: unknown) => void }).configureServer({
  middlewares: { use: (p: string, f: Gestion) => routesPc.push([p, f]) },
  httpServer: fauxMoteur,
  config: { server: { port: portMoteur }, preview: {} },
})

// ---------- faux Lumen du Mac
const routesMac: [string, Gestion][] = []
const servirMac = routeur(routesMac)
const fauxMac = http.createServer((req, res) => void (servirMac(req, res) || (res.writeHead(404), res.end())))
await new Promise<void>((r) => fauxMac.listen(0, '127.0.0.1', r))
const portMac = (fauxMac.address() as { port: number }).port
;(pcDistant() as unknown as { configureServer: (s: unknown) => void }).configureServer({ middlewares: { use: (p: string, f: Gestion) => routesMac.push([p, f]) } })

type Rep = { statut: number; json: Obj; texte: string; lignes: Obj[]; ms: number }
function appel(port: number, methode: string, chemin: string, corps?: unknown, entetes: Record<string, string> = {}): Promise<Rep> {
  const debut = Date.now()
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
        const lignes = texte.split('\n').filter((l) => l.trim()).map((l) => {
          try {
            return JSON.parse(l) as Obj
          } catch {
            return {}
          }
        })
        ok({ statut: res.statusCode ?? 0, json, texte, lignes, ms: Date.now() - debut })
      },
    )
    r.on('error', ko)
    r.end(d)
  })
}
const reglagesPc = (chemin: string, corps?: unknown) => appel(portMoteur, corps === undefined ? 'GET' : 'POST', `/distant${chemin}`, corps, { 'x-lumen-distant': '1' })
const reglagesMac = (chemin: string, corps?: unknown) => appel(portMac, corps === undefined ? 'GET' : 'POST', `/pc-distant${chemin}`, corps, { 'x-lumen-distant': '1' })
const mac = (methode: string, chemin: string, corps?: unknown) => appel(portMac, methode, `/pc${chemin}`, corps)

console.log(`Banc de l'accès par Tor · état dans ${ETAT} · PC sur 127.0.0.1:${PORT_PC}`)

// ---------- 1. service .onion du PC
console.log('\n1. Service .onion du PC (connexion au réseau Tor, jusqu’à 2 min)')
let tor: Obj = {}
const t0 = Date.now()
for (let k = 0; k < 240; k++) {
  tor = ((await reglagesPc('/etat')).json.tor ?? {}) as Obj
  if (tor.etat === 'pret' || tor.etat === 'erreur') break
  await pause(500)
}
verifier(`tor prêt côté PC en ${((Date.now() - t0) / 1000).toFixed(1)} s`, tor.etat === 'pret', tor)
const onion = String(tor.onion ?? '')
verifier('adresse .onion v3 (56 signes)', /^[a-z2-7]{56}\.onion$/.test(onion), onion)
const adressesPc = (await reglagesPc('/etat')).json.adresses as Obj[]
verifier('l’adresse .onion est dans les adresses du PC (type tor, en dernier)', adressesPc.at(-1)?.ip === onion && adressesPc.at(-1)?.type === 'tor', adressesPc)
if (process.platform !== 'win32') verifier('dossier du service en droits 700', (fs.statSync(path.join(ETAT, 'distant', 'tor', 'service')).mode & 0o777) === 0o700)

// ---------- 2. jumelage à la maison, par un relais local ensuite coupé
console.log('\n2. Jumelage à la maison')
const relais = net.createServer((c) => {
  const v = net.connect(PORT_PC, '127.0.0.1')
  c.pipe(v).pipe(c)
  c.on('error', () => v.destroy())
  v.on('error', () => c.destroy())
})
const connexionsRelais = new Set<net.Socket>()
relais.on('connection', (s) => (connexionsRelais.add(s), s.on('close', () => connexionsRelais.delete(s))))
await new Promise<void>((r) => relais.listen(0, '127.0.0.1', r))
const portRelais = (relais.address() as { port: number }).port
const code = (await reglagesPc('/jumelage', { ordinateur: true })).json
verifier('le lien de jumelage d’un ordinateur porte l’adresse .onion', String(code.lien).includes(onion), code.lien)
let r = await reglagesMac('/jumeler', { adresse: `127.0.0.1:${portRelais}`, code: code.code, empreinte: code.empreinte_courte })
verifier('jumelé à la maison', r.statut === 200, r.json)
const pcMac = (r.json.pc ?? {}) as Obj
verifier('le Mac a appris l’adresse .onion du PC, avec le port de son service', ((pcMac.adresses as Obj[]) ?? []).some((a) => String(a.ip) === `${onion}:${PORT_PC}` && a.type === 'tor'), pcMac.adresses)
const fermeture = new Promise<void>((res) => relais.close(() => res()))
for (const s of connexionsRelais) s.destroy()
await fermeture

// ---------- 3. par Tor seulement
console.log('\n3. Par Tor seulement (relais coupé ; le premier passage peut prendre une minute)')
// L'interface n'attend la liste que 4 s (elle garde l'ancienne en attendant) : la première, par Tor, arrive à un
// passage suivant, une fois tor connecté et le service du PC trouvé
const t1 = Date.now()
for (let k = 0; k < 30; k++) {
  r = await mac('GET', '/api/tags')
  if (((r.json.models as Obj[]) ?? []).length) break
  await pause(1000)
}
verifier(`liste des modèles par Tor, première connexion en ${((Date.now() - t1) / 1000).toFixed(1)} s`, r.statut === 200 && ((r.json.models as Obj[]) ?? [])[0]?.name === `pc/${MODELE}`, r.json)
r = await reglagesMac('/etat?forcer=1')
const cx = (r.json.connexion ?? {}) as Obj
verifier('connexion notée « par Tor » (Internet)', cx.etat === 'ok' && cx.tor === true && cx.internet === true && String(cx.adresse).startsWith(onion), cx)
const tags2 = await mac('GET', '/api/tags')
verifier(`deuxième requête par Tor (${(tags2.ms / 1000).toFixed(1)} s)`, tags2.statut === 200 && ((tags2.json.models as Obj[]) ?? []).length === 1, tags2.json)
r = await mac('POST', '/api/chat', { model: `pc/${MODELE}`, messages: [{ role: 'user', content: 'salut' }], stream: true })
const texte = r.lignes.map((l) => (l.message as Obj | undefined)?.content ?? '').join('')
verifier(`discussion en flux par Tor (${(r.ms / 1000).toFixed(1)} s) : « ${texte} »`, r.statut === 200 && texte === 'Bonjour par Tor' && r.lignes.at(-1)?.done === true, r.texte.slice(0, 300))
const journal = (await reglagesPc('/etat')).json.journal as Obj[]
const parTor = journal.filter((l) => l.ip === 'tor')
verifier('le PC voit ces requêtes venir de « tor », comptées Internet', parTor.length >= 3 && parTor.every((l) => l.internet === true), journal.slice(0, 4))

// ---------- 4. gardes par Tor
console.log('\n4. Gardes par Tor')
const socks = ((globalThis as Obj).__lumenPcTor as { tor: { socks: number } | null }).tor?.socks
verifier('client tor du Mac lancé (port SOCKS local)', !!socks)
async function directTor(methode: string, chemin: string, corps: unknown, jeton?: string): Promise<number> {
  const brut = await connecterSocks(socks!, onion, PORT_PC, 60_000)
  const s = tls.connect({ socket: brut, rejectUnauthorized: false })
  await new Promise<void>((ok, ko) => (s.once('secureConnect', () => ok()), s.once('error', ko)))
  return new Promise((ok, ko) => {
    const d = Buffer.from(JSON.stringify(corps))
    const q = http.request({ method: methode, path: chemin, createConnection: () => s, headers: { Host: `${onion}:${PORT_PC}`, 'Content-Type': 'application/json', 'Content-Length': String(d.length), ...(jeton ? { Authorization: `Bearer ${jeton}` } : {}) } }, (res) => {
      res.resume()
      ok(res.statusCode ?? 0)
    })
    q.on('error', ko)
    q.end(d)
  })
}
const telephone = (await reglagesPc('/jumelage', {})).json
const codeTelephone = new URL(String(telephone.lien)).searchParams.get('c') ?? ''
verifier('jumelage d’un téléphone par Tor refusé (403), même avec un code valable', !!codeTelephone && (await directTor('POST', '/v1/jumeler', { code: codeTelephone, nom: 'intrus', plateforme: 'android' })) === 403)
verifier('jeton faux par Tor refusé (401)', (await directTor('GET', '/v1/etat', {}, 'x'.repeat(43))) === 401)
verifier('aucun appareil de plus sur le PC', ((await reglagesPc('/etat')).json.appareils as Obj[]).length === 1)
// Le lien « Jumeler un ordinateur » marche aussi par Tor (Mac loin de la maison) : code exact, une seule fois
const ordinateur = (await reglagesPc('/jumelage', { ordinateur: true })).json
const codeOrdi = String(ordinateur.code).replace(/-/g, '')
verifier('code faux d’un ordinateur par Tor refusé (401)', (await directTor('POST', '/v1/jumeler', { code: 'A'.repeat(12), nom: 'intrus', plateforme: 'linux' })) === 401)
verifier('jumelage d’un ordinateur par Tor accepté avec son code (200)', (await directTor('POST', '/v1/jumeler', { code: codeOrdi, nom: 'Mac dehors', plateforme: 'mac' })) === 200)
verifier('le PC liste ce nouvel ordinateur', ((await reglagesPc('/etat')).json.appareils as Obj[]).length === 2)
verifier('le même code ne resert pas (usage unique : plus aucun code en attente, 403)', (await directTor('POST', '/v1/jumeler', { code: codeOrdi, nom: 'intrus', plateforme: 'linux' })) === 403)
// Tous les clients Tor partagent l'adresse « tor » : un inconnu qui échoue exprès bloque les essais, pas le Mac jumelé
const jetonMac = (JSON.parse(fs.readFileSync(path.join(ETAT, 'pc-distant', 'pc.json'), 'utf8')) as { jeton: string }).jeton
const rafale: number[] = []
for (let k = 0; k < 10; k++) rafale.push(await directTor('GET', '/v1/etat', {}, 'z'.repeat(43)))
verifier('dix jetons faux par Tor : les essais sont bloqués (429)', rafale.at(-1) === 429 && (await directTor('GET', '/v1/etat', {}, 'y'.repeat(43))) === 429, rafale)
verifier('… mais le Mac jumelé, au jeton valable, passe toujours par Tor (200)', (await directTor('GET', '/v1/etat', {}, jetonMac)) === 200)

// ---------- 5. arrêt
console.log('\n5. Arrêt de Tor')
r = await reglagesPc('/tor', { actif: false })
const apres = (r.json.tor ?? {}) as Obj
verifier('accès par Tor coupé : arrêté, plus d’adresse .onion', apres.demande === false && apres.etat === 'arrete' && apres.onion === null && !(r.json.adresses as Obj[]).some((a) => a.type === 'tor'), apres)
r = await reglagesPc('/tor', { actif: true })
for (let k = 0; k < 240 && ((r.json.tor ?? {}) as Obj).etat !== 'pret'; k++) {
  await pause(500)
  r = await reglagesPc('/etat')
}
verifier('relancé : même adresse .onion (clés gardées)', ((r.json.tor ?? {}) as Obj).onion === onion, r.json.tor)
await reglagesPc('/activer', { actif: false })
await ((globalThis as Obj).__lumenPcTor as { tor: { arreter: () => Promise<void> } | null }).tor?.arreter()

console.log(`\n${reussis} vérifications réussies, ${echecs.length} en échec${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
fs.rmSync(ETAT, { recursive: true, force: true })
process.exit(echecs.length ? 1 : 0)
