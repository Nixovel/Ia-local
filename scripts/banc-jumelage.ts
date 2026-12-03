// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc du jumelage téléphone ↔ ordinateur : le vrai serveur d'accès distant (agent/distant.ts), sur 127.0.0.1
 * seulement (rien d'ouvert sur le réseau), avec un dossier personnel temporaire (ni l'état ni le certificat de
 * l'utilisateur ne sont touchés), devant un faux moteur qui produit des jetons à un rythme connu, ou devant le vrai
 * moteur de Lumen (--lumen MODELE : http://127.0.0.1:5173). Un faux téléphone (HTTPS, certificat épinglé, comme
 * src/lien.ts) se jumelle puis discute ; le banc mesure :
 *   - le premier octet reçu par le téléphone, la fin de la réponse ;
 *   - le retard de chaque jeton entre le moteur et le téléphone, les lignes arrivées groupées ;
 *   - le coût d'une nouvelle connexion chiffrée (message envoyé après une pause) ;
 *   - le préchauffage (--prechauffer : le téléphone demande le chargement du modèle avant d'écrire) ;
 *   - la taille réellement envoyée : corps de plus de 4 Ko compressés (gzip) comme le téléphone, sauf --sans-gzip ;
 *   - --consignes : chaque message porte les consignes et les outils de l'appli (mobile/src/outils.ts, ~2 000 jetons),
 *     comme le téléphone ; le préchauffage aussi, pour que le moteur les ait déjà lues au premier message.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-jumelage.ts [--jetons 200] [--intervalle 10] [--chargement 3000]
 *        [--pause 7000] [--lumen MODELE] [--prechauffer] [--garder]
 * --garder : le serveur reste ouvert (téléphone virtuel : adb reverse tcp:5199 tcp:5199, puis le lien affiché).
 */
import { createHash } from 'node:crypto'
import { gzipSync } from 'node:zlib'
import fs from 'node:fs'
import http from 'node:http'
import net from 'node:net'
import https from 'node:https'
import os from 'node:os'
import path from 'node:path'
import type { TLSSocket } from 'node:tls'

const arg = (k: string, d?: string) => {
  const i = process.argv.indexOf(k)
  return i >= 0 ? process.argv[i + 1] : d
}
const JETONS = Number(arg('--jetons', '200'))
const INTERVALLE = Number(arg('--intervalle', '10'))
const CHARGEMENT = Number(arg('--chargement', '3000'))
const PAUSE = Number(arg('--pause', '7000'))
const LUMEN = arg('--lumen')
const PORT = Number(arg('--port', '5199'))
const PORT_LOCAL = LUMEN ? 5173 : 5198
const PRECHAUFFER = process.argv.includes('--prechauffer')
// --rtt : aller-retour réseau simulé (ms), comme loin de la maison (4G : 60 à 120 ms) : un relais TCP retarde chaque
// paquet de la moitié dans chaque sens
const RTT = Number(arg('--rtt', '0'))
// --debit : débit du réseau (kbit/s, chaque sens) ; 4G moyenne en montée : 5 000 à 10 000
const DEBIT = Number(arg('--debit', '0'))
const PORT_TEL = RTT || DEBIT ? PORT + 10 : PORT
// --scenarios : aussi une photo (300 Ko) et une longue discussion (40 messages, 2 photos gardées dans l'historique)
const SCENARIOS = process.argv.includes('--scenarios')
// --sans-gzip : le téléphone n'envoie pas ses corps compressés (pour comparer)
const GZIP = !process.argv.includes('--sans-gzip')
let gzipPc = false // l'ordinateur accepte les corps compressés (lu dans /v1/etat après le jumelage)
const CONSIGNES = process.argv.includes('--consignes')
const appli = CONSIGNES ? await import('../mobile/src/outils.ts') : null
// même réglage de réflexion que les messages (think: false) : chez Qwen3.8 il s'écrit dans les consignes, et des
// consignes différentes empêchent le moteur de reprendre celles déjà lues
const prefixe = appli ? { messages: [{ role: 'system', content: appli.consignesAssistant('', false, undefined, true) }], tools: appli.outilsDe(false), think: false } : { messages: [], think: false }
// --ecriture-prechauffage S : temps entre le préchauffage (appli ouverte) et le premier message (10 s par défaut)
const ECRITURE_PRECHAUFFAGE = Number(arg('--ecriture-prechauffage', '10')) * 1000

// dossier personnel temporaire : l'état et le certificat du banc ne touchent pas ceux de l'utilisateur
const MAISON = fs.mkdtempSync(path.join(os.tmpdir(), 'lumen-banc-jumelage-'))
process.env.HOME = MAISON
// Windows : os.homedir() lit USERPROFILE, pas HOME ; agent/distant.ts range son état dans LUMEN_ETAT_DIR
process.env.LUMEN_ETAT_DIR = path.join(MAISON, '.lumen')
process.env.LUMEN_DISTANT_HOTE = '127.0.0.1'
fs.mkdirSync(path.join(MAISON, '.lumen', 'distant'), { recursive: true })
fs.writeFileSync(
  path.join(MAISON, '.lumen', 'distant', 'etat.json'),
  JSON.stringify({ actif: true, port: PORT, appareils: [], internet: false, publique: '', regle: false, web: false }),
)
const { accesDistant } = await import('../agent/distant.ts')

// ---------- faux moteur : jetons à intervalle fixe, chargement simulé du modèle

const emissions = new Map<string, number>() // « b#12 » → heure d'émission (ms)
let charge = false
let chargementEnCours: Promise<void> | null = null
const charger = () =>
  (chargementEnCours ??= new Promise<void>((r) =>
    setTimeout(() => {
      charge = true
      r()
    }, CHARGEMENT),
  ))
type Gestion = (req: http.IncomingMessage, res: http.ServerResponse) => void
const routes: [string, Gestion][] = []
const servirRoutes = (req: http.IncomingMessage, res: http.ServerResponse) => {
  for (const [p, f] of routes)
    if (req.url?.startsWith(p)) {
      req.url = req.url.slice(p.length) || '/'
      f(req, res)
      return true
    }
  return false
}

const fauxMoteur = http.createServer(async (req, res) => {
  if (servirRoutes(req, res)) return
  const corps = await new Promise<string>((r) => {
    let t = ''
    req.on('data', (c) => (t += c))
    req.on('end', () => r(t))
  })
  const json = (o: unknown) => {
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify(o))
  }
  if (req.url === '/lumen/api/tags') return json({ models: [{ name: 'lumen/faux', model: 'lumen/faux', size: 1, capabilities: ['completion', 'tools', 'vision'] }] })
  if (req.url === '/lumen/api/ps') return json({ models: charge ? [{ name: 'lumen/faux', size: 1 }] : [] })
  if (req.url === '/lumen/api/reglages') return json({ memoire: 'rapide' })
  if (req.url === '/lumen/api/generate') {
    await charger()
    return json({ done: true, done_reason: 'load' })
  }
  if (req.url === '/lumen/api/chat') {
    // repère des jetons : le début du dernier message (pas tout : un long document gonflerait chaque jeton)
    const id = ((JSON.parse(corps || '{}') as { messages?: { content?: string }[] }).messages?.at(-1)?.content ?? '').slice(0, 12).replace(/[^\p{L}\d ]/gu, '')
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson' })
    await charger()
    let i = 0
    const t0 = Date.now()
    const minuterie = setInterval(() => {
      if (res.destroyed) return clearInterval(minuterie)
      if (i < JETONS) {
        const jeton = `${id}#${i}`
        emissions.set(jeton, Date.now())
        res.write(`${JSON.stringify({ model: 'lumen/faux', message: { role: 'assistant', content: `[${jeton}] ` }, done: false })}\n`)
        i++
        return
      }
      clearInterval(minuterie)
      res.end(`${JSON.stringify({ model: 'lumen/faux', done: true, eval_count: JETONS, eval_duration: (Date.now() - t0) * 1e6 })}\n`)
    }, INTERVALLE)
    return
  }
  res.writeHead(404)
  res.end()
})

// le greffon, monté sur un faux serveur Vite : routes /distant, serveur HTTPS démarré (l'état dit « actif »). Avec
// --lumen, le relais va vers le vrai Lumen (127.0.0.1:5173) et les routes /distant du banc sont sur un port à part.
const serveurRoutes = LUMEN ? http.createServer((req, res) => void (servirRoutes(req, res) || (res.writeHead(404), res.end()))) : fauxMoteur
const portRoutes = LUMEN ? 5197 : PORT_LOCAL
await new Promise<void>((r) => serveurRoutes.listen(portRoutes, '127.0.0.1', r))
const greffon = accesDistant() as unknown as { configureServer: (s: unknown) => void }
greffon.configureServer({
  middlewares: { use: (p: string, f: Gestion) => routes.push([p, f]) },
  httpServer: LUMEN ? null : fauxMoteur,
  config: { server: { port: PORT_LOCAL }, preview: {} },
})

// ---------- jumelage (comme la page Réglages, puis le téléphone)

const reglages = (chemin: string, methode = 'GET', corps?: unknown): Promise<Record<string, unknown>> =>
  new Promise((ok, ko) => {
    const d = corps === undefined ? undefined : Buffer.from(JSON.stringify(corps))
    const r = http.request(
      { host: '127.0.0.1', port: portRoutes, path: `/distant${chemin}`, method: methode, headers: { 'x-lumen-distant': '1', Host: `127.0.0.1:${portRoutes}`, ...(d ? { 'Content-Type': 'application/json' } : {}) } },
      (res) => {
        let t = ''
        res.on('data', (c) => (t += c))
        res.on('end', () => ok(JSON.parse(t || '{}')))
      },
    )
    r.on('error', ko)
    r.end(d)
  })

for (let k = 0; k < 100 && !(await reglages('/etat')).actif; k++) await new Promise((r) => setTimeout(r, 100))
const nouveauLien = async () => {
  const l = new URL(String((await reglages('/jumelage', 'POST', {})).lien))
  l.searchParams.set('a', '127.0.0.1')
  return l
}
if (RTT || DEBIT) {
  const relais = net.createServer((a) => {
    a.setNoDelay(true)
    const b = net.connect(PORT, '127.0.0.1')
    b.setNoDelay(true)
    const retarder = (de: net.Socket, vers: net.Socket) => {
      // chaque paquet part après le précédent (débit) puis voyage RTT/2. Une file dans l'ordre d'arrivée : une minuterie
      // par paquet pourrait en inverser deux quand le processus est occupé (TLS refuserait alors la suite)
      let libre = 0
      const file: { t: number; c?: Buffer }[] = []
      let minuterie: NodeJS.Timeout | null = null
      const pomper = () => {
        minuterie = null
        const maintenant = Date.now()
        while (file.length && file[0].t <= maintenant) {
          const e = file.shift()!
          if (!e.c) vers.end()
          else if (vers.writable) vers.write(e.c)
        }
        if (file.length) minuterie = setTimeout(pomper, file[0].t - maintenant)
      }
      const ajouter = (e: { t: number; c?: Buffer }) => {
        file.push(e)
        minuterie ??= setTimeout(pomper, Math.max(0, file[0].t - Date.now()))
      }
      de.on('data', (c: Buffer) => {
        libre = Math.max(Date.now(), libre) + (DEBIT ? (c.length * 8) / DEBIT : 0)
        ajouter({ t: libre + RTT / 2, c })
      })
      de.on('end', () => ajouter({ t: Math.max(Date.now(), libre) + RTT / 2 }))
      de.on('error', () => vers.destroy())
    }
    retarder(a, b)
    retarder(b, a)
  })
  await new Promise<void>((r) => relais.listen(PORT_TEL, '127.0.0.1', r))
}
const lien = await nouveauLien()
const empreinte = lien.searchParams.get('e')!
const empreinteDe = (der: Buffer) => createHash('sha256').update(der).digest('base64url')
const agent = new https.Agent({ keepAlive: true, rejectUnauthorized: false })
const vues = new WeakSet<object>()
let poignees = 0

type Mesure = { statut: number; corps: string; tEntetes: number; tPremier: number; tPremierMot: number; tDernierMot: number; mots: number; tFin: number; lignes: { t: number; jeton?: string }[]; nouvelle: boolean; tPoignee: number; brut: number; envoye: number }

/** Requête du « téléphone » : HTTPS au certificat épinglé, connexions gardées (comme Android), réponse lue ligne par
 *  ligne comme src/lien.ts */
function telephone(chemin: string, corps: unknown, jeton?: string): Promise<Mesure> {
  return new Promise((ok, ko) => {
    const t0 = performance.now()
    const texte = Buffer.from(JSON.stringify(corps))
    // comme src/lien.ts : corps de plus de 4 Ko compressé si l'ordinateur l'accepte (temps compté dans la mesure)
    const compresse = GZIP && gzipPc && texte.length >= 4096
    const d = compresse ? gzipSync(texte) : texte
    const m: Mesure = { statut: 0, corps: '', tEntetes: 0, tPremier: 0, tPremierMot: 0, tDernierMot: 0, mots: 0, tFin: 0, lignes: [], nouvelle: false, tPoignee: 0, brut: texte.length, envoye: d.length }
    const entetes = { 'Content-Type': 'application/json', 'Content-Length': d.length, ...(compresse ? { 'Content-Encoding': 'gzip' } : {}), ...(jeton ? { Authorization: `Bearer ${jeton}` } : {}) }
    const r = https.request(
      { host: '127.0.0.1', port: PORT_TEL, path: chemin, method: 'POST', agent, headers: entetes },
      (res) => {
        m.statut = res.statusCode ?? 0
        m.tEntetes = performance.now() - t0
        let reste = ''
        res.on('data', (c: Buffer) => {
          if (!m.tPremier) m.tPremier = performance.now() - t0
          const morceau = c.toString('utf8')
          m.corps += morceau
          reste += morceau
          const lignes = reste.split('\n')
          reste = lignes.pop() ?? ''
          const t = Date.now()
          for (const l of lignes) {
            const jet = /\[([^\]]+)\]/.exec(l)?.[1]
            m.lignes.push({ t, ...(jet ? { jeton: jet } : {}) })
            // un vrai mot (pas un signe de vie de l'ordinateur pendant le chargement)
            if (/"content":"[^"]/.test(l)) {
              const maintenant = performance.now() - t0
              if (!m.tPremierMot) m.tPremierMot = maintenant
              m.tDernierMot = maintenant
              m.mots++
            }
          }
        })
        res.on('end', () => {
          m.tFin = performance.now() - t0
          ok(m)
        })
      },
    )
    r.on('socket', (s: TLSSocket) => {
      if (vues.has(s)) return
      vues.add(s)
      m.nouvelle = true
      poignees++
      const debut = performance.now()
      s.once('secureConnect', () => {
        m.tPoignee = performance.now() - debut
        // session reprise : établie plus tôt avec le certificat déjà vérifié
        if (s.isSessionReused()) return
        const der = s.getPeerX509Certificate()?.raw ?? s.getPeerCertificate(true)?.raw
        if (!der || empreinteDe(der) !== empreinte) s.destroy(new Error('Certificat inattendu'))
      })
    })
    r.on('error', ko)
    r.end(d)
  })
}

const reponse = await telephone('/v1/jumeler', { code: lien.searchParams.get('c'), nom: 'Téléphone du banc', plateforme: 'android' })
const jeton = String((JSON.parse(reponse.corps) as { jeton?: string }).jeton ?? '')
if (!jeton) throw new Error(`Jumelage refusé : ${reponse.corps}`)
const lireEtat = () =>
  new Promise<{ charges?: { name: string }[]; gzip?: boolean }>((ok) => {
    const r = https.request({ host: '127.0.0.1', port: PORT_TEL, path: '/v1/etat', method: 'GET', agent, headers: { Authorization: `Bearer ${jeton}` } }, (res) => {
      let t = ''
      res.on('data', (c) => (t += c))
      res.on('end', () => {
        try {
          ok(JSON.parse(t))
        } catch {
          ok({})
        }
      })
    })
    r.on('error', () => ok({}))
    r.end()
  })
gzipPc = (await lireEtat()).gzip === true

if (process.argv.includes('--garder')) {
  console.log(`Serveur du banc ouvert sur 127.0.0.1:${PORT} (Ctrl-C pour arrêter). Lien de jumelage (5 min) :\n${await nouveauLien()}`)
  await new Promise(() => undefined)
}

// ---------- mesures

const modele = LUMEN ?? 'lumen/faux'
// octets imprévisibles (comme un JPEG, qui ne se compresse plus), toujours les mêmes pour une graine
const photo = (graine: number) => {
  const b = Buffer.alloc(300 * 1024)
  let x = (graine * 2654435761) >>> 0 || 1
  for (let i = 0; i < b.length; i++) {
    x ^= x << 13
    x ^= x >>> 17
    x ^= x << 5
    b[i] = x & 255
  }
  return b.toString('base64')
}
const historique = Array.from({ length: 40 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `Message ${i} : ${'du texte de discussion, '.repeat(16)}` }))
const message = (texte: string, o: { images?: string[]; long?: boolean } = {}) => ({
  model: modele,
  stream: true,
  think: false,
  ...(CONSIGNES ? { tools: prefixe.tools } : {}),
  messages: [
    ...prefixe.messages,
    ...(o.long ? historique.map((m, i) => (i === 10 || i === 20 ? { ...m, role: 'user', images: [photo(i)] } : m)) : []),
    // vrai moteur : une vraie question (une lettre seule ferait répondre n'importe quoi)
    { role: 'user', content: LUMEN ? `Question ${texte} : explique en deux phrases ce qu'est un arc-en-ciel.` : texte, ...(o.images ? { images: o.images } : {}) },
  ],
  ...(LUMEN ? { options: { temperature: 0, num_predict: JETONS } } : {}),
})
const ms = (x: number) => `${x.toFixed(0)} ms`
const ko = (o: number) => (o < 10240 ? `${(o / 1024).toFixed(1)} Ko` : `${Math.round(o / 1024)} Ko`)

function bilan(nom: string, m: Mesure) {
  const retards = m.lignes.filter((l) => l.jeton && emissions.has(l.jeton)).map((l) => l.t - emissions.get(l.jeton!)!)
  const tri = [...retards].sort((a, b) => a - b)
  const q = (p: number) => tri[Math.min(tri.length - 1, Math.floor(p * tri.length))] ?? 0
  let groupes = 0
  for (let i = 1; i < m.lignes.length; i++) if (m.lignes[i].t === m.lignes[i - 1].t) groupes++
  console.log(
    `${nom.padEnd(36)} statut ${m.statut} · connexion ${m.nouvelle ? `nouvelle (TLS ${ms(m.tPoignee)})` : 'gardée'} · envoyé ${ko(m.envoye)}${m.envoye !== m.brut ? ` (${ko(m.brut)} avant compression)` : ''} · en-têtes ${ms(m.tEntetes)} · premier mot ${ms(m.tPremierMot)} · fin ${ms(m.tFin)}` +
      (m.mots > 1 ? ` · ${m.mots} morceaux, ${((1000 * (m.mots - 1)) / Math.max(1, m.tDernierMot - m.tPremierMot)).toFixed(1)} par seconde reçus` : '') +
      (retards.length ? `\n${''.padEnd(36)} retard moteur → téléphone : médian ${ms(q(0.5))}, 95 % ${ms(q(0.95))}, max ${ms(tri.at(-1) ?? 0)} · lignes arrivées groupées ${groupes}/${m.lignes.length}` : ''),
  )
}

console.log(`Banc du jumelage${RTT ? ` · aller-retour réseau ${RTT} ms` : ''}${DEBIT ? ` · débit ${DEBIT / 1000} Mbit/s` : ''} · compression ${GZIP && gzipPc ? 'oui' : 'non'} · ${LUMEN ? `moteur de Lumen, ${LUMEN}` : `faux moteur : ${JETONS} jetons toutes les ${INTERVALLE} ms, chargement ${CHARGEMENT} ms`}`)
if (PRECHAUFFER) {
  const debut = performance.now()
  const p = await telephone('/v1/prechauffer', { ...prefixe, model: modele }, jeton)
  // le temps que l'utilisateur écrive sa question, ou que le modèle soit chargé s'il lui faut plus (10 min au plus)
  let pret = false
  for (let k = 0; k < 1200 && !pret; k++) {
    await new Promise((r) => setTimeout(r, 500))
    pret = ((await lireEtat()).charges ?? []).some((c) => c.name === modele)
  }
  const tPret = performance.now() - debut
  await new Promise((r) => setTimeout(r, Math.max(0, ECRITURE_PRECHAUFFAGE - tPret)))
  console.log(`préchauffage demandé : statut ${p.statut} en ${ms(p.tFin)} ; modèle chargé ${pret ? `en ${(tPret / 1000).toFixed(1)} s` : 'pas encore'} ; premier message envoyé ${((performance.now() - debut) / 1000).toFixed(1)} s après (le temps d'écrire)`)
}
bilan('1. premier message' + (PRECHAUFFER ? ' (préchauffé)' : ' (modèle froid)'), await telephone('/lumen/api/chat', message('a'), jeton))
bilan('2. message suivant', await telephone('/lumen/api/chat', message('b'), jeton))
await new Promise((r) => setTimeout(r, PAUSE))
bilan(`3. après ${PAUSE / 1000} s de pause`, await telephone('/lumen/api/chat', message('c'), jeton))
if (SCENARIOS) {
  // comme le téléphone (src/pc.ts) : une photo déjà reçue par l'ordinateur ne part plus que par son empreinte
  const connues = new Set<string>()
  const REFS = !process.argv.includes('--sans-refs')
  const avecRefs = (corps: ReturnType<typeof message>) => {
    const nouvelles: string[] = []
    const messages = corps.messages.map((m) => {
      const images = (m as { images?: string[] }).images
      if (!images) return m
      return {
        ...m,
        images: images.map((b) => {
          const h = createHash('sha256').update(b).digest('hex')
          if (REFS && connues.has(h)) return `ref:${h}`
          nouvelles.push(h)
          return b
        }),
      }
    })
    return { corps: { ...corps, messages }, nouvelles }
  }
  const discuter = async (corps: ReturnType<typeof message>) => {
    const e = avecRefs(corps)
    const m = await telephone('/lumen/api/chat', e.corps, jeton)
    if (m.statut === 200) for (const h of e.nouvelles) connues.add(h)
    return m
  }
  bilan('4. avec une photo (300 Ko)', await discuter(message('d', { images: [photo(1)] })))
  bilan('5. longue discussion, 2 photos', await discuter(message('e', { long: true })))
  bilan('6. message suivant, mêmes photos', await discuter(message('f', { long: true })))
  // un vrai texte en français (la documentation du projet), comme un PDF lu par le téléphone et joint au message
  const docs = ['README.md', 'docs/fonctionnalites.md', 'docs/developpement.md', 'docs/android.md', 'mobile/README.md'].map((f) => fs.readFileSync(new URL(`../${f}`, import.meta.url), 'utf8'))
  const document = docs.join('\n\n').slice(0, 60_000)
  bilan('7. document joint (texte, 60 Ko)', await discuter(message(`Résume ce document :\n\n${document}`)))
  // comme l'appli : la photo part dès qu'elle est jointe (POST /v1/images), on écrit la question pendant ce temps
  // (--ecriture ms, 4 s par défaut), puis le message ne porte que son empreinte
  const ECRITURE = Number(arg('--ecriture', '4000'))
  const nouvellePhoto = photo(99)
  const avance = telephone('/v1/images', { images: [nouvellePhoto] }, jeton).then((m) => {
    if (m.statut === 200) for (const h of (JSON.parse(m.corps) as { refs?: string[] }).refs ?? []) connues.add(h)
    return m
  })
  await new Promise((r) => setTimeout(r, ECRITURE))
  const envoiAvance = await avance // l'appli attend aussi la fin d'un envoi encore en route
  console.log(`${''.padEnd(36)} photo envoyée en avance : statut ${envoiAvance.statut} en ${ms(envoiAvance.tFin)}, pendant les ${ECRITURE / 1000} s d'écriture`)
  bilan('8. photo jointe en avance (300 Ko)', await discuter(message('h', { images: [nouvellePhoto] })))
}
console.log(`connexions chiffrées ouvertes : ${poignees}`)
agent.destroy()
fs.rmSync(MAISON, { recursive: true, force: true })
process.exit(0)
