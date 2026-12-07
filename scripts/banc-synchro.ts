// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc de la synchronisation entre deux Lumen jumelés (agent/synchro.ts, agent/synchro-donnees.ts) : un « PC » et un
 * « Mac », chacun dans son processus (les données sont gardées par module : deux dossiers, deux processus), avec les
 * vrais greffons (accès distant du PC, PC distant et synchronisation du Mac) devant un faux moteur, et chacun son
 * dossier personnel, d'état et de données TEMPORAIRES (ni ~/.lumen ni les données de l'utilisateur ne sont touchés ;
 * le PC n'écoute que sur 127.0.0.1). Le Mac joint le PC par un relais local qu'on peut brider (débit) et couper.
 *
 * Vérifie : jumelage avec la synchronisation demandée par le Mac ; création, modification et suppression dans les deux
 * sens (conversations, projets) ; suppressions passées par la corbeille ; conflits (la plus récente gagne, l'autre à
 * la corbeille, des deux côtés) ; gros fichier joint dans les deux sens avec reprise après une coupure, envoyé une
 * seule fois ; limite de taille ; coupure (les changements attendent et partent au retour) ; refus pour un téléphone
 * et pour un ordinateur sans permission, permission retirée puis rendue ; version reçue écrasée par la page avant
 * qu'elle l'ait vue (gardée à la corbeille) ; redémarrage du Mac sans tout renvoyer. --tor : en plus, un court essai
 * par le VRAI réseau Tor (il faut Internet et le programme tor), relais coupé : le Mac n'a plus que l'adresse .onion.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-synchro.ts [--port 5196] [--tor]
 */
import { spawn, type ChildProcess } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import https from 'node:https'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'

type Obj = Record<string, unknown>
type Gestion = (req: http.IncomingMessage, res: http.ServerResponse) => void

const arg = (k: string, d?: string) => {
  const i = process.argv.indexOf(k)
  return i >= 0 ? process.argv[i + 1] : d
}
const ROLE = arg('--role')
const PORT_PC = Number(arg('--port', '5196'))
const TOR = process.argv.includes('--tor')
const pause = (ms: number) => new Promise((r) => setTimeout(r, ms))

const lireTout = (req: http.IncomingMessage) =>
  new Promise<string>((r) => {
    let t = ''
    req.setEncoding('utf8')
    req.on('data', (c: string) => (t += c))
    req.on('end', () => r(t))
  })

// =====================================================================================================================
// Un côté (PC ou Mac) : un faux serveur de Lumen avec les vrais greffons, ses dossiers à lui
// =====================================================================================================================
if (ROLE) {
  const dossier = arg('--dossier')!
  process.env.HOME = dossier
  process.env.USERPROFILE = dossier
  process.env.LUMEN_ETAT_DIR = path.join(dossier, '.lumen')
  process.env.LUMEN_DONNEES_DIR = path.join(dossier, 'donnees')
  process.env.LUMEN_DISTANT_HOTE = '127.0.0.1'
  process.env.LUMEN_SYNCHRO_RELANCE_MAX_S = '3'
  if (ROLE === 'pc' && !fs.existsSync(path.join(dossier, '.lumen', 'distant', 'etat.json'))) {
    fs.mkdirSync(path.join(dossier, '.lumen', 'distant'), { recursive: true })
    fs.writeFileSync(path.join(dossier, '.lumen', 'distant', 'etat.json'), JSON.stringify({ actif: true, port: PORT_PC, appareils: [], internet: false, publique: '', regle: false, web: false, tor: TOR, eveil: false }))
  }
  const { accesDistant } = await import('../agent/distant.ts')
  const { pcDistant } = await import('../agent/pc-distant.ts')
  const { synchro } = await import('../agent/synchro.ts')
  const { routeDonnees } = await import('../agent/donnees.ts')
  const routes: [string, Gestion][] = []
  const envoyer = (res: http.ServerResponse, statut: number, d: unknown) => {
    res.writeHead(statut, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify(d))
  }
  const serveur = http.createServer(async (req, res) => {
    const u = req.url ?? '/'
    // la page de ce Lumen : sa copie disque (sans le jeton du pont, réservé à la vraie page)
    if (u === '/agent/donnees') return void routeDonnees(req, res, envoyer).catch((e: Error) => envoyer(res, 500, { error: e.message }))
    for (const [p, f] of routes)
      if (u === p || u.startsWith(`${p}/`) || u.startsWith(`${p}?`)) {
        req.url = u.slice(p.length) || '/'
        return f(req, res)
      }
    // faux moteur (côté PC : ce que l'accès distant relaie)
    await lireTout(req)
    if (u === '/lumen/api/tags') return envoyer(res, 200, { models: [{ name: 'lumen/faux', model: 'lumen/faux', size: 1, capabilities: ['completion'] }] })
    if (u === '/lumen/api/ps') return envoyer(res, 200, { models: [] })
    if (u === '/lumen/api/reglages') return envoyer(res, 200, { memoire: 'rapide' })
    return envoyer(res, 404, { error: 'inconnu' })
  })
  await new Promise<void>((r) => serveur.listen(0, '127.0.0.1', r))
  const port = (serveur.address() as net.AddressInfo).port
  const middlewares = { use: (p: string, f: Gestion) => routes.push([p, f]) }
  ;(accesDistant() as unknown as { configureServer: (s: unknown) => void }).configureServer({ middlewares, httpServer: serveur, config: { server: { port }, preview: {} } })
  ;(pcDistant() as unknown as { configureServer: (s: unknown) => void }).configureServer({ middlewares })
  ;(synchro() as unknown as { configureServer: (s: unknown) => void }).configureServer({ middlewares })
  console.log(`PRET ${JSON.stringify({ port })}`)
  process.on('SIGTERM', () => process.exit(0))
  await new Promise(() => undefined)
}

// =====================================================================================================================
// Le banc : lance le PC et le Mac, les relie, vérifie
// =====================================================================================================================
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

const TMP = fs.mkdtempSync(path.join(os.tmpdir(), 'lumen-banc-synchro-'))
const DOSSIER_PC = path.join(TMP, 'pc')
const DOSSIER_MAC = path.join(TMP, 'mac')
const enfants: ChildProcess[] = []

function lancer(role: 'pc' | 'mac', dossier: string): Promise<{ port: number; proc: ChildProcess }> {
  fs.mkdirSync(dossier, { recursive: true })
  const proc = spawn(process.execPath, ['--import', './scripts/ts-ext.mjs', 'scripts/banc-synchro.ts', '--role', role, '--dossier', dossier, '--port', String(PORT_PC), ...(TOR ? ['--tor'] : [])], {
    cwd: path.join(path.dirname(new URL(import.meta.url).pathname), '..'),
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  enfants.push(proc)
  return new Promise((ok, ko) => {
    let tampon = ''
    proc.stdout!.setEncoding('utf8')
    proc.stdout!.on('data', (c: string) => {
      tampon += c
      const m = /PRET (\{.*\})/.exec(tampon)
      if (m) ok({ port: (JSON.parse(m[1]) as { port: number }).port, proc })
    })
    proc.stderr!.setEncoding('utf8')
    proc.stderr!.on('data', (c: string) => {
      if (!/ExperimentalWarning|--trace-warnings|Type Stripping/.test(c)) process.stderr.write(`[${role}] ${c}`)
    })
    proc.on('exit', (code) => ko(new Error(`${role} arrêté (${code})`)))
  })
}

function arreterTout() {
  for (const p of enfants) p.kill('SIGTERM')
}
process.on('exit', arreterTout)

// ---------- relais Mac → PC : coupable, bridable, compte les octets

class Relais {
  serveur: net.Server | null = null
  sockets = new Set<net.Socket>()
  port = 0
  debit = 0 // octets/s, 0 = sans limite
  versPc = 0
  versMac = 0
  async ouvrir() {
    const serveur = net.createServer((a) => {
      const b = net.connect(PORT_PC, '127.0.0.1')
      for (const s of [a, b]) {
        this.sockets.add(s)
        s.on('close', () => this.sockets.delete(s))
        s.on('error', () => (a.destroy(), b.destroy()))
      }
      this.brancher(a, b, 'versPc')
      this.brancher(b, a, 'versMac')
    })
    await new Promise<void>((r) => serveur.listen(this.port, '127.0.0.1', r))
    this.port = (serveur.address() as net.AddressInfo).port
    this.serveur = serveur
  }
  brancher(de: net.Socket, vers: net.Socket, compteur: 'versPc' | 'versMac') {
    let libre = 0
    de.on('data', (c: Buffer) => {
      this[compteur] += c.length
      vers.write(c)
      if (!this.debit) return
      const maintenant = Date.now()
      libre = Math.max(maintenant, libre) + (c.length / this.debit) * 1000
      if (libre - maintenant > 20) {
        de.pause()
        setTimeout(() => de.resume(), libre - maintenant)
      }
    })
    de.on('end', () => vers.end())
  }
  async couper() {
    const s = this.serveur
    this.serveur = null
    for (const x of this.sockets) x.destroy()
    if (s) await new Promise<void>((r) => s.close(() => r()))
  }
  zero() {
    this.versPc = 0
    this.versMac = 0
  }
}

// ---------- appels aux deux Lumen

type Rep = { statut: number; json: Obj; texte: string }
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
          /* pas du JSON */
        }
        ok({ statut: res.statusCode ?? 0, json, texte })
      },
    )
    r.on('error', ko)
    r.end(d)
  })
}

type Cote = { port: number; dossier: string; nom: string }
const donnees = async (c: Cote) => (await appel(c.port, 'GET', '/agent/donnees')).json as { conversations: Obj[]; projects: Obj[] }
const ecrire = (c: Cote, corps: Obj) => appel(c.port, 'POST', '/agent/donnees', corps)
const synchro = (c: Cote, chemin: string, corps?: unknown) => appel(c.port, corps === undefined ? 'GET' : 'POST', `/synchro${chemin}`, corps, { 'x-lumen-distant': '1' })
const reglagesPc = (c: Cote, chemin: string, corps?: unknown) => appel(c.port, corps === undefined ? 'GET' : 'POST', `/distant${chemin}`, corps, { 'x-lumen-distant': '1' })
const pcDistant = (c: Cote, chemin: string, corps?: unknown) => appel(c.port, corps === undefined ? 'GET' : 'POST', `/pc-distant${chemin}`, corps, { 'x-lumen-distant': '1' })

const conv = (id: string, titre: string, messages: string[], o: { attachments?: Obj[] } = {}): Obj => ({
  id,
  title: titre,
  model: 'pc/lumen/faux',
  messages: messages.map((t, i) => ({ id: `${id}-m${i}`, role: i % 2 ? 'assistant' : 'user', content: t, createdAt: 1_700_000_000_000 + i, ...(i === 0 && o.attachments ? { attachments: o.attachments } : {}) })),
  createdAt: 1_700_000_000_000,
  updatedAt: Date.now(),
})
const trouver = (d: { conversations: Obj[] }, id: string) => d.conversations.find((c) => c.id === id)
const sha = (t: string) => createHash('sha256').update(t).digest('hex')

/** Octets imprévisibles (comme un JPEG), en data URL, toujours les mêmes pour une graine. */
function image(octets: number, graine: number) {
  const b = Buffer.alloc(octets)
  let x = (graine * 2654435761) >>> 0 || 1
  for (let i = 0; i < b.length; i++) {
    x ^= x << 13
    x ^= x >>> 17
    x ^= x << 5
    b[i] = x & 255
  }
  return `data:image/jpeg;base64,${b.toString('base64')}`
}

async function attendre(nom: string, condition: () => Promise<unknown>, ms = 20_000): Promise<number> {
  const debut = Date.now()
  let dernier: unknown = null
  while (Date.now() - debut < ms) {
    try {
      dernier = await condition()
      if (dernier) return Date.now() - debut
    } catch (e) {
      dernier = (e as Error).message
    }
    await pause(150)
  }
  throw new Error(`${nom} : pas au bout de ${ms / 1000} s (${JSON.stringify(dernier)?.slice(0, 200)})`)
}

/** Vérifie que `condition` devient vraie, en mesurant le temps. */
async function devient(nom: string, condition: () => Promise<unknown>, ms = 20_000) {
  try {
    const t = await attendre(nom, condition, ms)
    verifier(`${nom} (${(t / 1000).toFixed(1)} s)`, true)
  } catch (e) {
    verifier(nom, false, (e as Error).message)
  }
}

const corbeille = (c: Cote, motif: RegExp) => (fs.existsSync(path.join(c.dossier, 'donnees', 'corbeille')) ? fs.readdirSync(path.join(c.dossier, 'donnees', 'corbeille')).filter((n) => motif.test(n)) : [])
const lireCorbeille = (c: Cote, n: string) => JSON.parse(fs.readFileSync(path.join(c.dossier, 'donnees', 'corbeille', n), 'utf8')) as Obj
const partiel = (c: Cote, h: string) => {
  try {
    return fs.statSync(path.join(c.dossier, 'donnees', 'synchro', 'fichiers', `${h}.partiel`)).size
  } catch {
    return 0
  }
}

/** HTTPS direct vers l'accès distant du PC (pour les refus : téléphone, ordinateur sans permission). */
function direct(methode: string, chemin: string, corps: unknown, jeton?: string): Promise<{ statut: number; json: Obj }> {
  return new Promise((ok, ko) => {
    const d = Buffer.from(JSON.stringify(corps ?? {}))
    const r = https.request(
      { host: '127.0.0.1', port: PORT_PC, method: methode, path: chemin, rejectUnauthorized: false, headers: { 'Content-Type': 'application/json', 'Content-Length': String(d.length), ...(jeton ? { Authorization: `Bearer ${jeton}` } : {}) } },
      async (res) => {
        const t = await lireTout(res)
        let json: Obj = {}
        try {
          json = JSON.parse(t) as Obj
        } catch {
          /* rien */
        }
        ok({ statut: res.statusCode ?? 0, json })
      },
    )
    r.on('error', ko)
    r.end(d)
  })
}

try {
  console.log(`Banc de la synchronisation · dossiers dans ${TMP} · PC sur 127.0.0.1:${PORT_PC}${TOR ? ' · avec Tor' : ''}`)
  const [lpc, lmac] = await Promise.all([lancer('pc', DOSSIER_PC), lancer('mac', DOSSIER_MAC)])
  const PC: Cote = { port: lpc.port, dossier: DOSSIER_PC, nom: 'PC' }
  let MAC: Cote = { port: lmac.port, dossier: DOSSIER_MAC, nom: 'Mac' }
  const relais = new Relais()
  await relais.ouvrir()

  // ---------- 1. jumelage
  console.log('\n1. Jumelage (le Mac demande la synchronisation)')
  await attendre('accès distant du PC ouvert', async () => (await reglagesPc(PC, '/etat')).json.actif === true)
  let onion = ''
  if (TOR) {
    console.log('   (Tor : connexion du PC au réseau Tor, jusqu’à 2 min)')
    await attendre('service .onion du PC', async () => ((await reglagesPc(PC, '/etat')).json.tor as Obj)?.etat === 'pret', 180_000)
    onion = String(((await reglagesPc(PC, '/etat')).json.tor as Obj).onion)
  }
  const code = (await reglagesPc(PC, '/jumelage', { ordinateur: true })).json
  let r = await pcDistant(MAC, '/jumeler', { adresse: `127.0.0.1:${relais.port}`, code: code.code, empreinte: code.empreinte_courte, synchro: true })
  verifier('Mac jumelé au PC', r.statut === 200, r.json)
  const appareils = (await reglagesPc(PC, '/etat')).json.appareils as Obj[]
  const macSurPc = appareils[0]
  verifier('le PC donne la permission « synchro » demandée au jumelage (ordinateur)', appareils.length === 1 && macSurPc.ordinateur === true && macSurPc.synchro === true, appareils)
  verifier('permission « gestion » toujours coupée', macSurPc.gestion === false)
  r = await synchro(MAC, '/etat')
  verifier('synchronisation coupée par défaut sur le Mac', r.json.reglages && (r.json.reglages as Obj).actif === false && (r.json.client as Obj).etat === 'arrete', r.json.client)
  r = await synchro(MAC, '/reglages', { actif: true })
  verifier('synchronisation activée sur le Mac', (r.json.reglages as Obj).actif === true)

  // ---------- 2. création, modification, suppression, dans les deux sens
  console.log('\n2. Création, modification, suppression (deux sens)')
  await ecrire(MAC, { conversations: [conv('conv-a', 'Écrite sur le Mac', ['Bonjour du Mac', 'Réponse'])] })
  await devient('création Mac → PC', async () => trouver(await donnees(PC), 'conv-a')?.title === 'Écrite sur le Mac')
  await ecrire(PC, { conversations: [conv('conv-b', 'Écrite sur le PC', ['Bonjour du PC'])] })
  await devient('création PC → Mac', async () => trouver(await donnees(MAC), 'conv-b')?.title === 'Écrite sur le PC')
  const v = (await synchro(MAC, '/venues')).json as Record<string, Record<string, string>>
  verifier('le Mac sait que conv-b vient du PC (icône de la barre latérale), pas conv-a', !!v.conversations?.['conv-b'] && !v.conversations?.['conv-a'], v)
  const vpc = (await synchro(PC, '/venues')).json as Record<string, Record<string, string>>
  verifier('le PC sait que conv-a vient du Mac', !!vpc.conversations?.['conv-a'], vpc)
  await ecrire(PC, { conversations: [conv('conv-a', 'Écrite sur le Mac', ['Bonjour du Mac', 'Réponse', 'Suite écrite sur le PC'])] })
  await devient('modification PC → Mac', async () => ((trouver(await donnees(MAC), 'conv-a')?.messages as Obj[]) ?? []).length === 3)
  await ecrire(MAC, { conversations: [conv('conv-b', 'Renommée sur le Mac', ['Bonjour du PC', 'Réponse du Mac'])] })
  await devient('modification Mac → PC', async () => trouver(await donnees(PC), 'conv-b')?.title === 'Renommée sur le Mac')
  const doc = 'Consigne. '.repeat(3000) // 30 Ko : un fichier de connaissances passe comme fichier joint
  await ecrire(MAC, { projects: [{ id: 'proj-1', name: 'Projet du Mac', description: 'd', instructions: 'Réponds en français.', files: [{ id: 'f1', kind: 'file', name: 'doc.txt', mime: 'text/plain', size: doc.length, text: doc }], createdAt: 1, updatedAt: Date.now() }] })
  await devient('projet (consignes et document de 30 Ko) Mac → PC', async () => {
    const p = (await donnees(PC)).projects.find((x) => x.id === 'proj-1')
    return p?.instructions === 'Réponds en français.' && ((p.files as Obj[])[0]?.text as string) === doc
  })
  await ecrire(PC, { projects: [{ id: 'proj-2', name: 'Projet du PC', description: '', instructions: 'Sois bref.', files: [], createdAt: 1, updatedAt: Date.now() }] })
  await devient('projet PC → Mac', async () => (await donnees(MAC)).projects.some((x) => x.id === 'proj-2'))
  await ecrire(MAC, { removeConversations: ['conv-a'] })
  await devient('suppression Mac → PC', async () => !trouver(await donnees(PC), 'conv-a'))
  verifier('… la conversation supprimée est dans la corbeille du PC', corbeille(PC, /^conversations-conv-a-\d+\.json$/).length === 1, corbeille(PC, /./))
  await ecrire(PC, { removeConversations: ['conv-b'], removeProjects: ['proj-2'] })
  await devient('suppression PC → Mac (conversation et projet)', async () => {
    const d = await donnees(MAC)
    return !trouver(d, 'conv-b') && !d.projects.some((x) => x.id === 'proj-2')
  })
  verifier('… elles sont dans la corbeille du Mac', corbeille(MAC, /^conversations-conv-b-/).length === 1 && corbeille(MAC, /^projets-proj-2-/).length === 1, corbeille(MAC, /./))

  // ---------- 2 bis. souvenirs (mémoire de l'utilisateur) : une collection de plus, si donnees.ts les garde
  const souvenir = (id: string, texte: string, ref: number) => ({ id, ref, texte, categorie: 'preference', createdAt: 1_700_000_000_000, updatedAt: Date.now(), auteur: 'utilisateur' })
  await ecrire(MAC, { souvenirs: [souvenir('souv-1', 'Préfère les réponses courtes', 1)] })
  const fichierSouvenir = (c: Cote, id: string) => path.join(c.dossier, 'donnees', 'souvenirs', `${id}.json`)
  if (!fs.existsSync(fichierSouvenir(MAC, 'souv-1'))) {
    console.log('  (souvenirs non gardés par cette version d’agent/donnees.ts : branche « mémoire » pas encore fusionnée, section sautée)')
    await pause(4000)
    const dossierPc = path.join(PC.dossier, 'donnees', 'souvenirs')
    verifier('… et rien n’en part : le PC n’a aucun souvenir', !fs.existsSync(dossierPc) || !fs.readdirSync(dossierPc).some((n) => n.endsWith('.json')))
  } else {
    console.log('\n2 bis. Souvenirs (mémoire de l’utilisateur)')
    const souvenirsDe = async (c: Cote) => ((await donnees(c)) as unknown as { souvenirs?: Obj[] }).souvenirs ?? []
    await devient('souvenir Mac → PC', async () => (await souvenirsDe(PC)).some((x) => x.id === 'souv-1' && x.texte === 'Préfère les réponses courtes'))
    await ecrire(PC, { souvenirs: [souvenir('souv-2', 'Habite à Lyon', 2), souvenir('souv-1', 'Préfère les réponses très courtes', 1)] })
    await devient('souvenir créé et souvenir modifié PC → Mac', async () => {
      const l = await souvenirsDe(MAC)
      return l.some((x) => x.id === 'souv-2') && l.some((x) => x.id === 'souv-1' && x.texte === 'Préfère les réponses très courtes')
    })
    await ecrire(MAC, { removeSouvenirs: ['souv-2'] })
    await devient('souvenir oublié sur le Mac → oublié sur le PC (corbeille)', async () => !(await souvenirsDe(PC)).some((x) => x.id === 'souv-2'))
    verifier('… le souvenir oublié est dans la corbeille du PC', corbeille(PC, /^souvenirs-souv-2-/).length === 1, corbeille(PC, /souv/))
  }

  // ---------- 3. conflits
  console.log('\n3. Conflits (relais coupé : les deux côtés modifient la même conversation)')
  await ecrire(MAC, { conversations: [conv('conv-c', 'Version commune', ['Question'])] })
  await devient('conv-c sur les deux', async () => !!trouver(await donnees(PC), 'conv-c'))
  await pause(800)
  await relais.couper()
  await ecrire(MAC, { conversations: [conv('conv-c', 'Version du Mac (plus ancienne)', ['Question', 'Réponse du Mac'])] })
  await pause(1500)
  await ecrire(PC, { conversations: [conv('conv-c', 'Version du PC (plus récente)', ['Question', 'Réponse du PC'])] })
  await pause(800)
  await relais.ouvrir()
  await devient('après la coupure : la version la plus récente (PC) gagne des deux côtés', async () => trouver(await donnees(MAC), 'conv-c')?.title === 'Version du PC (plus récente)' && trouver(await donnees(PC), 'conv-c')?.title === 'Version du PC (plus récente)', 30_000)
  let c = corbeille(MAC, /^conversations-conv-c-.*-conflit\.json$/)
  verifier('… la version du Mac (perdante) est dans la corbeille du Mac', c.length === 1 && lireCorbeille(MAC, c[0]).title === 'Version du Mac (plus ancienne)', c)
  const conflits = (await synchro(MAC, '/etat')).json.conflits as Obj[]
  verifier('… et le conflit est signalé dans l’état de la synchronisation', conflits.some((x) => x.cle === 'conversations/conv-c' && x.gagnant === 'autre'), conflits)
  await pause(800)
  await relais.couper()
  await ecrire(PC, { conversations: [conv('conv-c', 'Version du PC (plus ancienne)', ['Question', 'Encore le PC'])] })
  await pause(1500)
  await ecrire(MAC, { conversations: [conv('conv-c', 'Version du Mac (plus récente)', ['Question', 'Encore le Mac'])] })
  await pause(800)
  await relais.ouvrir()
  await devient('conflit inverse : la version du Mac, plus récente, gagne des deux côtés', async () => trouver(await donnees(PC), 'conv-c')?.title === 'Version du Mac (plus récente)' && trouver(await donnees(MAC), 'conv-c')?.title === 'Version du Mac (plus récente)', 30_000)
  c = corbeille(PC, /^conversations-conv-c-.*-conflit\.json$/)
  verifier('… la version du PC (perdante) est dans la corbeille du PC', c.length === 1 && lireCorbeille(PC, c[0]).title === 'Version du PC (plus ancienne)', c)
  await pause(800)
  await relais.couper()
  await ecrire(MAC, { conversations: [conv('conv-c', 'Modifiée sur le Mac après coup', ['Question', 'Encore le Mac', 'Et encore'])] })
  await pause(1500)
  await ecrire(PC, { removeConversations: ['conv-c'] })
  await pause(800)
  await relais.ouvrir()
  await devient('modification contre suppression plus récente : supprimée des deux côtés, la version du Mac à la corbeille', async () => !trouver(await donnees(MAC), 'conv-c') && !trouver(await donnees(PC), 'conv-c'), 30_000)
  verifier('… rien n’est perdu : la version modifiée du Mac est dans sa corbeille', corbeille(MAC, /^conversations-conv-c-/).some((n) => lireCorbeille(MAC, n).title === 'Modifiée sur le Mac après coup'), corbeille(MAC, /conv-c/))

  // ---------- 4. gros fichiers joints, avec reprise après coupure
  console.log('\n4. Gros fichier joint (12 Mo), relais à 3 Mo/s coupé en route')
  const grosMac = image(9 * 1024 * 1024, 7) // ~12 Mo en base64
  const shaMac = sha(grosMac)
  relais.debit = 3 * 1024 * 1024
  relais.zero()
  await ecrire(MAC, { conversations: [conv('conv-d', 'Photo du Mac', ['Regarde', 'Belle photo'], { attachments: [{ id: 'img1', kind: 'image', name: 'photo.jpg', mime: 'image/jpeg', size: grosMac.length, dataUrl: grosMac }] })] })
  try {
    await attendre('envoi commencé (partiel sur le PC > 3 Mo)', async () => partiel(PC, shaMac) > 3 * 1024 * 1024, 30_000)
    await relais.couper()
    const coupe = partiel(PC, shaMac)
    verifier(`coupure en route : ${(coupe / 1048576).toFixed(1)} Mo gardés sur le PC`, coupe > 3 * 1024 * 1024 && coupe < grosMac.length, coupe)
    await pause(2500)
    await relais.ouvrir()
  } catch (e) {
    verifier('coupure pendant l’envoi', false, (e as Error).message)
  }
  await devient('le fichier joint arrive entier au PC après la reprise', async () => {
    const a = ((trouver(await donnees(PC), 'conv-d')?.messages as Obj[])?.[0]?.attachments as Obj[])?.[0]
    return a?.dataUrl === grosMac
  }, 60_000)
  verifier(`… reprise, pas recommencé : ${(relais.versPc / 1048576).toFixed(1)} Mo passés pour ${(grosMac.length / 1048576).toFixed(1)} Mo`, relais.versPc < grosMac.length * 1.5, relais.versPc)
  relais.zero()
  await ecrire(MAC, { conversations: [conv('conv-d', 'Photo du Mac', ['Regarde', 'Belle photo', 'Merci !'], { attachments: [{ id: 'img1', kind: 'image', name: 'photo.jpg', mime: 'image/jpeg', size: grosMac.length, dataUrl: grosMac }] })] })
  await devient('message ajouté à la conversation à la photo', async () => ((trouver(await donnees(PC), 'conv-d')?.messages as Obj[]) ?? []).length === 3)
  await pause(500)
  verifier(`… la photo n’est pas renvoyée (${Math.round(relais.versPc / 1024)} Ko passés)`, relais.versPc < 1024 * 1024, relais.versPc)

  const grosPc = `data:text/plain;base64,${Buffer.from(image(9 * 1024 * 1024, 11)).toString('base64').slice(0, 12 * 1024 * 1024)}`
  const shaPc = sha(grosPc)
  relais.zero()
  await ecrire(PC, { conversations: [conv('conv-e', 'Fichier du PC', ['Voici le fichier'], { attachments: [{ id: 'f2', kind: 'file', name: 'gros.txt', mime: 'text/plain', size: grosPc.length, dataUrl: grosPc }] })] })
  try {
    await attendre('réception commencée (partiel sur le Mac > 3 Mo)', async () => partiel(MAC, shaPc) > 3 * 1024 * 1024, 30_000)
    await relais.couper()
    const coupe = partiel(MAC, shaPc)
    verifier(`coupure pendant la réception : ${(coupe / 1048576).toFixed(1)} Mo gardés sur le Mac`, coupe > 3 * 1024 * 1024 && coupe < grosPc.length, coupe)
    await pause(2500)
    await relais.ouvrir()
  } catch (e) {
    verifier('coupure pendant la réception', false, (e as Error).message)
  }
  await devient('le fichier du PC arrive entier au Mac après la reprise', async () => {
    const a = ((trouver(await donnees(MAC), 'conv-e')?.messages as Obj[])?.[0]?.attachments as Obj[])?.[0]
    return a?.dataUrl === grosPc
  }, 60_000)
  verifier(`… reprise : ${(relais.versMac / 1048576).toFixed(1)} Mo passés pour ${(grosPc.length / 1048576).toFixed(1)} Mo`, relais.versMac < grosPc.length * 1.5, relais.versMac)
  relais.debit = 0

  // ---------- 5. limite de taille
  console.log('\n5. Limite de taille des fichiers joints (réglée à 1 Mo sur le Mac)')
  await synchro(MAC, '/reglages', { maxFichierMo: 1 })
  const moyen = image(1536 * 1024, 3) // 2 Mo en base64
  await ecrire(MAC, { conversations: [conv('conv-h', 'Trop gros', ['Une image de 2 Mo'], { attachments: [{ id: 'img3', kind: 'image', name: 'grande.jpg', mime: 'image/jpeg', size: moyen.length, dataUrl: moyen }] })] })
  await devient('la conversation passe, le fichier joint trop gros reste sur le Mac (marque à sa place)', async () => {
    const a = ((trouver(await donnees(PC), 'conv-h')?.messages as Obj[])?.[0]?.attachments as Obj[])?.[0]
    return a?.dataUrl === `lumen-fichier:${sha(moyen)}`
  })
  await ecrire(PC, { conversations: [conv('conv-h', 'Trop gros', ['Une image de 2 Mo', 'Réponse écrite sur le PC'], { attachments: [{ id: 'img3', kind: 'image', name: 'grande.jpg', mime: 'image/jpeg', size: moyen.length, dataUrl: `lumen-fichier:${sha(moyen)}` }] })] })
  await devient('modifiée sur le PC : le Mac reçoit la suite ET garde son image entière (recollée)', async () => {
    const x = trouver(await donnees(MAC), 'conv-h')
    return ((x?.messages as Obj[]) ?? []).length === 2 && ((x!.messages as Obj[])[0].attachments as Obj[])[0].dataUrl === moyen
  })
  const etatTrop = (await synchro(MAC, '/etat')).json.client as Obj
  verifier('le Mac signale le fichier resté sur place', Number(etatTrop.trop) >= 1, etatTrop)
  await synchro(MAC, '/reglages', { maxFichierMo: 64 })

  // ---------- 6. coupure : les changements attendent et partent au retour
  console.log('\n6. Coupure du réseau (hors connexion)')
  await relais.couper()
  await ecrire(MAC, { conversations: [conv('conv-f', 'Écrite hors connexion sur le Mac', ['Hors ligne'])] })
  await ecrire(PC, { conversations: [conv('conv-g', 'Écrite hors connexion sur le PC', ['Hors ligne aussi'])] })
  await devient('le Mac se voit hors ligne, un élément en attente d’envoi', async () => {
    const e = (await synchro(MAC, '/etat')).json.client as Obj
    return e.etat === 'hors-ligne' && (e.attente as Obj).envoi === 1
  }, 15_000)
  await pause(3000)
  verifier('rien n’est passé pendant la coupure', !trouver(await donnees(PC), 'conv-f') && !trouver(await donnees(MAC), 'conv-g'))
  await relais.ouvrir()
  await devient('au retour du réseau, tout part tout seul (dans les deux sens)', async () => !!trouver(await donnees(PC), 'conv-f') && !!trouver(await donnees(MAC), 'conv-g'), 30_000)
  await devient('… et l’état redevient « à jour »', async () => ((await synchro(MAC, '/etat')).json.client as Obj).etat === 'a-jour', 15_000)

  // ---------- 7. refus : téléphone, ordinateur sans permission, permission retirée
  console.log('\n7. Refus')
  const lienTel = new URL(String((await reglagesPc(PC, '/jumelage', {})).json.lien))
  const tel = await direct('POST', '/v1/jumeler', { code: lienTel.searchParams.get('c'), nom: 'Téléphone', plateforme: 'android', synchro: true })
  const jetonTel = String(tel.json.jeton ?? '')
  verifier('un téléphone jumelé (en demandant la synchronisation) ne l’obtient pas', tel.statut === 200 && !!jetonTel && (tel.json.permissions as Obj)?.synchro === false, tel.json)
  r = { statut: 0, json: {}, texte: '' }
  const refusTel = await direct('POST', '/v1/synchro/changements', { depuis: 0 }, jetonTel)
  verifier('téléphone : synchronisation refusée (403)', refusTel.statut === 403 && /ordinateurs/.test(String(refusTel.json.error)), refusTel)
  const idTel = ((await reglagesPc(PC, '/etat')).json.appareils as Obj[]).find((a) => a.nom === 'Téléphone')?.id
  r = await reglagesPc(PC, '/permission', { id: idTel, synchro: true })
  verifier('le PC refuse de donner la permission à un téléphone', r.statut === 400, r.json)
  const codeAutre = (await reglagesPc(PC, '/jumelage', { ordinateur: true })).json
  const autre = await direct('POST', '/v1/jumeler', { code: String(codeAutre.code).replace(/-/g, ''), nom: 'Autre ordinateur', plateforme: 'windows' })
  const jetonAutre = String(autre.json.jeton ?? '')
  const refusAutre = await direct('POST', '/v1/synchro/changements', { depuis: 0 }, jetonAutre)
  verifier('ordinateur jumelé sans la demander : refusé (403, permission « synchro »)', refusAutre.statut === 403 && refusAutre.json.permission === 'synchro', refusAutre)
  const refusFichier = await direct('POST', '/v1/synchro/elements', { cles: ['conversations/conv-d'] }, jetonAutre)
  verifier('… aucune route de synchronisation ne lui répond (éléments : 403)', refusFichier.statut === 403)
  const idAutre = ((await reglagesPc(PC, '/etat')).json.appareils as Obj[]).find((a) => a.nom === 'Autre ordinateur')?.id
  await reglagesPc(PC, '/permission', { id: idAutre, synchro: true })
  const okAutre = await direct('POST', '/v1/synchro/changements', { depuis: 0 }, jetonAutre)
  verifier('permission donnée sur le PC : il obtient la liste (200)', okAutre.statut === 200 && Array.isArray(okAutre.json.elements), okAutre.statut)
  verifier('jeton faux : 401', (await direct('POST', '/v1/synchro/changements', {}, 'x'.repeat(43))).statut === 401)
  await reglagesPc(PC, '/revoquer', { id: idAutre })
  await reglagesPc(PC, '/revoquer', { id: idTel })
  // permission du Mac retirée puis rendue
  r = await reglagesPc(PC, '/permission', { id: macSurPc.id, synchro: false })
  verifier('permission retirée au Mac sur le PC', ((r.json.appareils as Obj[]).find((a) => a.id === macSurPc.id) as Obj)?.synchro === false)
  await ecrire(MAC, { conversations: [conv('conv-i', 'Écrite sans permission', ['…'])] })
  await devient('le Mac voit qu’il n’a plus la permission', async () => ((await synchro(MAC, '/etat')).json.client as Obj).etat === 'permission', 30_000)
  await pause(2000)
  verifier('… et rien ne passe', !trouver(await donnees(PC), 'conv-i'))
  await reglagesPc(PC, '/permission', { id: macSurPc.id, synchro: true })
  await synchro(MAC, '/maintenant', {})
  await devient('permission rendue (et « Synchroniser maintenant ») : ça repart', async () => !!trouver(await donnees(PC), 'conv-i'), 30_000)
  const etatPc = ((await reglagesPc(PC, '/etat')).json.appareils as Obj[]).find((a) => a.id === macSurPc.id) as Obj
  verifier('le PC montre l’état de la synchronisation du Mac (dernière, reçus, envoyés)', !!(etatPc.synchroEtat as Obj)?.derniere && Number((etatPc.synchroEtat as Obj).recus) > 0, etatPc.synchroEtat)

  // ---------- 8. la page du Mac : versions reçues, et version reçue écrasée sans avoir été vue
  console.log('\n8. Page du Mac : versions reçues')
  r = await synchro(MAC, '/recus?depuis=0')
  const objets = (r.json.objets as Record<string, Obj[]>) ?? {}
  verifier('la page reçoit les versions venues du PC (conversations et projets), pas les siennes', objets.conversations?.some((x) => x.id === 'conv-g') && !objets.conversations?.some((x) => x.id === 'conv-f'), Object.keys(objets))
  await synchro(MAC, '/vu', { seq: r.json.seq, epoque: r.json.epoque, conflits: [] })
  await appel(MAC.port, 'GET', '/synchro/etat', undefined, { 'x-lumen-distant': '1', 'x-lumen-page': '1' }) // la page est ouverte
  await ecrire(PC, { conversations: [conv('conv-j', 'Version du PC, pas encore vue par la page du Mac', ['A', 'B'])] })
  await devient('reçue sur le Mac', async () => !!trouver(await donnees(MAC), 'conv-j'))
  // la page du Mac (pas encore à jour) écrit sa propre version par-dessus
  await ecrire(MAC, { conversations: [conv('conv-j', 'Version de la page du Mac', ['A', 'C'])] })
  await devient('la version reçue, écrasée par la page sans l’avoir vue, est gardée dans la corbeille du Mac', async () => corbeille(MAC, /^conversations-conv-j-.*-conflit\.json$/).some((n) => lireCorbeille(MAC, n).title === 'Version du PC, pas encore vue par la page du Mac'))
  await devient('… et la version de la page part au PC', async () => trouver(await donnees(PC), 'conv-j')?.title === 'Version de la page du Mac')

  // ---------- 9. redémarrage du Mac : rien n'est renvoyé
  console.log('\n9. Redémarrage du Mac')
  lmac.proc.kill('SIGTERM')
  await pause(800)
  relais.zero()
  const relance = await lancer('mac', DOSSIER_MAC)
  MAC = { ...MAC, port: relance.port }
  await devient('relancé, à jour', async () => ((await synchro(MAC, '/etat')).json.client as Obj).etat === 'a-jour', 30_000)
  verifier(`… sans rien renvoyer (${Math.round((relais.versPc + relais.versMac) / 1024)} Ko passés)`, relais.versPc + relais.versMac < 512 * 1024, relais.versPc + relais.versMac)
  await ecrire(PC, { conversations: [conv('conv-k', 'Après le redémarrage du Mac', ['ok'])] })
  await devient('et la synchronisation continue', async () => !!trouver(await donnees(MAC), 'conv-k'))

  // ---------- 10. Tor
  if (TOR) {
    console.log('\n10. Par le vrai réseau Tor (relais coupé : il ne reste que l’adresse .onion)')
    const adresses = ((await pcDistant(MAC, '/etat?forcer=1')).json.pc as Obj)?.adresses as Obj[]
    verifier('le Mac connaît l’adresse .onion du PC', adresses?.some((a) => String(a.ip).startsWith(onion)), adresses)
    await relais.couper()
    const photo = image(300 * 1024, 21)
    await ecrire(MAC, { conversations: [conv('conv-t', 'Par Tor depuis le Mac', ['Photo par Tor'], { attachments: [{ id: 't1', kind: 'image', name: 't.jpg', mime: 'image/jpeg', size: photo.length, dataUrl: photo }] })] })
    await devient('Mac → PC par Tor (photo de 400 Ko comprise)', async () => (((trouver(await donnees(PC), 'conv-t')?.messages as Obj[])?.[0]?.attachments as Obj[])?.[0]?.dataUrl as string) === photo, 240_000)
    await ecrire(PC, { conversations: [conv('conv-u', 'Par Tor depuis le PC', ['Réponse par Tor'])] })
    await devient('PC → Mac par Tor', async () => !!trouver(await donnees(MAC), 'conv-u'), 180_000)
    const e = (await synchro(MAC, '/etat')).json.client as Obj
    verifier('voie notée « tor »', e.voie === 'tor', e)
    await reglagesPc(PC, '/tor', { actif: false })
  }

  // ---------- état final
  const finMac = (await synchro(MAC, '/etat')).json.client as Obj
  console.log(`\nÉtat final du Mac : ${finMac.etat} · ${finMac.envoyes} envoyés, ${finMac.recus} reçus`)
} catch (e) {
  verifier('banc interrompu', false, (e as Error).stack ?? String(e))
}

console.log(`\n${reussis} vérifications réussies, ${echecs.length} en échec${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
arreterTout()
await pause(500)
if (!process.argv.includes('--garder')) fs.rmSync(TMP, { recursive: true, force: true })
process.exit(echecs.length ? 1 : 0)
