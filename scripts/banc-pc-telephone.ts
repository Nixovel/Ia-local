// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc « le téléphone agit sur l'ordinateur » (agent/distant-pc.ts, routes /v1/pc/…) : le vrai serveur d'accès
 * distant (agent/distant.ts) sur 127.0.0.1 seulement, avec un dossier personnel TEMPORAIRE (ni l'état, ni les
 * fichiers, ni les Téléchargements de l'utilisateur ne sont touchés). Un faux téléphone (HTTPS, certificat épinglé)
 * se jumelle, puis le banc vérifie :
 *   - sans la permission « pc » (par défaut) : outils refusés (403), fichiers acceptés ;
 *   - permission donnée (route /distant/permission, comme la page Réglages) : commande, écrire / lire / modifier un
 *     fichier, dossier de travail, VPN (état), outil interdit refusé ;
 *   - envoi d'un fichier de 8 Mo par morceaux de 3 Mo, avec une reprise (morceau renvoyé), empreinte identique ;
 *     nom piégé (« ../../x.apk ») rangé dans Téléchargements\Lumen ; fichier vide ;
 *   - journal des actions ; permission retirée : refus immédiat.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-pc-telephone.ts
 */
import { createHash, randomBytes } from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import https from 'node:https'
import os from 'node:os'
import path from 'node:path'

const PORT = 5196
const PORT_LOCAL = 5195
const MAISON = fs.mkdtempSync(path.join(os.tmpdir(), 'lumen-banc-pc-'))
process.env.HOME = MAISON
process.env.USERPROFILE = MAISON // Windows : os.homedir() lit USERPROFILE
process.env.LUMEN_ETAT_DIR = path.join(MAISON, '.lumen')
process.env.LUMEN_DISTANT_HOTE = '127.0.0.1'
fs.mkdirSync(path.join(MAISON, '.lumen', 'distant'), { recursive: true })
fs.writeFileSync(
  path.join(MAISON, '.lumen', 'distant', 'etat.json'),
  JSON.stringify({ actif: true, port: PORT, appareils: [], internet: false, publique: '', regle: false, web: false }),
)
if (os.homedir() !== MAISON) throw new Error(`Dossier personnel non isolé : ${os.homedir()}`)
const { accesDistant } = await import('../agent/distant.ts')

let echecs = 0
const verifier = (ok: boolean, quoi: string, detail = '') => {
  if (!ok) echecs++
  console.log(`${ok ? 'ok  ' : 'ÉCHEC'} ${quoi}${detail ? ` — ${detail}` : ''}`)
}

// ---------- le greffon sur un faux serveur Vite

type Gestion = (req: http.IncomingMessage, res: http.ServerResponse) => void
const routes: [string, Gestion][] = []
const serveur = http.createServer((req, res) => {
  for (const [p, f] of routes)
    if (req.url?.startsWith(p)) {
      req.url = req.url.slice(p.length) || '/'
      return f(req, res)
    }
  res.writeHead(404)
  res.end()
})
await new Promise<void>((r) => serveur.listen(PORT_LOCAL, '127.0.0.1', r))
const greffon = accesDistant() as unknown as { configureServer: (s: unknown) => void }
greffon.configureServer({ middlewares: { use: (p: string, f: Gestion) => routes.push([p, f]) }, httpServer: serveur, config: { server: { port: PORT_LOCAL }, preview: {} } })

const reglages = (chemin: string, methode = 'GET', corps?: unknown): Promise<Record<string, unknown>> =>
  new Promise((ok, ko) => {
    const d = corps === undefined ? undefined : Buffer.from(JSON.stringify(corps))
    const r = http.request(
      {
        host: '127.0.0.1',
        port: PORT_LOCAL,
        path: `/distant${chemin}`,
        method: methode,
        headers: { 'x-lumen-distant': '1', Host: `127.0.0.1:${PORT_LOCAL}`, ...(d ? { 'Content-Type': 'application/json', 'Content-Length': d.length } : {}) },
      },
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

// ---------- le faux téléphone

const lien = new URL(String((await reglages('/jumelage', 'POST', {})).lien))
const empreinte = lien.searchParams.get('e')!
const agent = new https.Agent({ keepAlive: true, rejectUnauthorized: false })
let jeton = ''
const vues = new WeakSet<object>()
type Rep ={ statut: number; v: Record<string, unknown> }
const tel = (chemin: string, corps?: unknown): Promise<Rep> =>
  new Promise((ok, ko) => {
    const d = corps === undefined ? undefined : Buffer.from(JSON.stringify(corps))
    const r = https.request(
      {
        host: '127.0.0.1',
        port: PORT,
        path: chemin,
        method: d ? 'POST' : 'GET',
        agent,
        headers: { ...(d ? { 'Content-Type': 'application/json', 'Content-Length': d.length } : {}), ...(jeton ? { Authorization: `Bearer ${jeton}` } : {}) },
      },
      (res) => {
        let t = ''
        res.on('data', (c) => (t += c))
        res.on('end', () => {
          try {
            ok({ statut: res.statusCode ?? 0, v: JSON.parse(t || '{}') })
          } catch {
            ok({ statut: res.statusCode ?? 0, v: { brut: t } })
          }
        })
      },
    )
    r.on('socket', (s) => {
      // connexion gardée (keepAlive) : certificat déjà vérifié à sa première ouverture
      if (vues.has(s)) return
      vues.add(s)
      s.once('secureConnect', () => {
        const der = (s as import('node:tls').TLSSocket).getPeerX509Certificate()?.raw
        if (!der || createHash('sha256').update(der).digest('base64url') !== empreinte) s.destroy(new Error('Certificat inattendu'))
      })
    })
    r.on('error', ko)
    r.end(d)
  })

const j = await tel('/v1/jumeler', { code: lien.searchParams.get('c'), nom: 'Téléphone du banc', plateforme: 'android' })
jeton = String(j.v.jeton ?? '')
const idAppareil = String((j.v.appareil as { id?: string } | undefined)?.id ?? '')
verifier(!!jeton && !!idAppareil, 'jumelage', `statut ${j.statut}`)
verifier((j.v.permissions as { pc?: boolean })?.pc === false, 'jumelage : permission « pc » coupée par défaut')

let e = await tel('/v1/etat')
verifier((e.v.permissions as { pc?: boolean; fichiers?: boolean })?.pc === false && (e.v.permissions as { fichiers?: boolean })?.fichiers === true, '/v1/etat : pc=false, fichiers=true')
verifier(!('systeme' in e.v), '/v1/etat : système du PC non donné sans la permission')

const outil = (nom: string, args: Record<string, unknown> = {}, dossier = '') => tel('/v1/pc/outil', { nom, arguments: args, dossier })
let r = await outil('run_command', { command: 'echo interdit' })
verifier(r.statut === 403, 'sans permission : commande refusée (403)', String(r.v.error ?? '').slice(0, 80))

// ---------- permission donnée sur le PC

const vue = await reglages('/permission', 'POST', { id: idAppareil, pc: true })
verifier((vue.appareils as { id: string; pc?: boolean }[])?.find((a) => a.id === idAppareil)?.pc === true, 'Réglages : permission « pc » donnée')
e = await tel('/v1/etat')
const sys = e.v.systeme as { plateforme?: string; shell?: string; dossier?: string } | undefined
verifier((e.v.permissions as { pc?: boolean })?.pc === true && sys?.dossier === MAISON, '/v1/etat : pc=true, système donné', JSON.stringify(sys))

r = await outil('run_command', { command: 'echo bonjour-lumen' })
verifier(r.statut === 200 && r.v.ok === true && String(r.v.output).includes('bonjour-lumen'), 'commande exécutée sur le PC', String(r.v.output).trim().slice(0, 60))

const site = path.join('~', 'Documents', 'Lumen', 'site-banc')
r = await outil('write_file', { path: path.join(site, 'index.html'), content: '<!doctype html>\n<h1>Salut depuis le téléphone</h1>\n' })
const fichierSite = path.join(MAISON, 'Documents', 'Lumen', 'site-banc', 'index.html')
verifier(r.statut === 200 && r.v.ok === true && fs.existsSync(fichierSite), 'write_file : site créé sur le disque du PC', fichierSite)

r = await outil('set_working_dir', { path: site })
const dossier = String(r.v.dossier ?? '')
verifier(r.v.ok === true && dossier === path.dirname(fichierSite), 'set_working_dir : dossier de travail renvoyé', dossier)

r = await outil('edit_file', { path: 'index.html', old_string: 'Salut', new_string: 'Bonjour' }, dossier)
verifier(r.v.ok === true && fs.readFileSync(fichierSite, 'utf8').includes('Bonjour depuis'), 'edit_file relatif au dossier de travail')

r = await outil('read_file', { path: 'index.html' }, dossier)
verifier(r.v.ok === true && String(r.v.output).includes('Bonjour depuis le téléphone'), 'read_file')

r = await outil('list_dir', { path: '.' }, dossier)
verifier(r.v.ok === true && String(r.v.output).includes('index.html'), 'list_dir')

r = await outil('run_command', { command: process.platform === 'win32' ? 'Get-ChildItem -Name' : 'ls' }, dossier)
verifier(r.v.ok === true && String(r.v.output).includes('index.html'), 'commande lancée dans le dossier de travail')

r = await outil('vpn', { action: 'status' })
verifier(r.statut === 200 && typeof r.v.output === 'string' && String(r.v.output).length > 0, 'VPN (état) sur le PC', String(r.v.output).split('\n')[0].slice(0, 90))

r = await outil('screenshot')
verifier(r.statut === 400, 'outil hors liste (screenshot) refusé')
r = await outil('applescript', { script: 'beep' })
verifier(r.statut === 400, 'outil hors liste (applescript) refusé')

// ---------- fichiers du téléphone

const MORCEAU = 3 * 1024 * 1024
const envoyer = async (nom: string, donnees: Buffer, reprise = false) => {
  const id = randomBytes(9).toString('base64url')
  let debut = 0
  let repris = false
  for (let n = 0; n < 50; n++) {
    const fin = Math.min(donnees.length, debut + MORCEAU)
    const rep = await tel('/v1/pc/fichier', { id, nom, total: donnees.length, debut, donnees: donnees.subarray(debut, fin).toString('base64') })
    if (rep.statut === 409 && typeof rep.v.recu === 'number') {
      repris = true
      debut = rep.v.recu
      continue
    }
    if (rep.statut !== 200) return { chemin: '', repris, erreur: `${rep.statut} ${JSON.stringify(rep.v)}` }
    // reprise simulée : le premier morceau est renvoyé (réponse perdue côté téléphone) : le PC dit où il en est
    if (reprise && !repris && debut === 0) continue
    debut = Number(rep.v.recu)
    if (rep.v.chemin) return { chemin: String(rep.v.chemin), repris }
  }
  return { chemin: '', repris, erreur: 'trop de tours' }
}
const gros = randomBytes(8 * 1024 * 1024 + 12345)
const g = await envoyer('photo vacances.jpg', gros, true)
const recus = path.join(MAISON, 'Downloads', 'Lumen')
verifier(
  !!g.chemin && path.dirname(g.chemin) === recus && createHash('sha256').update(fs.readFileSync(g.chemin)).digest('hex') === createHash('sha256').update(gros).digest('hex'),
  'fichier de 8 Mo reçu entier (empreinte identique)',
  g.chemin || g.erreur,
)
verifier(g.repris, 'reprise après un morceau renvoyé (409 + position)')
const g2 = await envoyer('photo vacances.jpg', Buffer.from('autre'))
verifier(path.basename(g2.chemin) === 'photo vacances (2).jpg', 'même nom : pas d’écrasement', path.basename(g2.chemin))
const piege = await envoyer('../../..\\Windows\\appli.apk', Buffer.from('PK\u0003\u0004apk'))
verifier(!!piege.chemin && path.dirname(piege.chemin) === recus && path.basename(piege.chemin) === 'appli.apk', 'nom piégé rangé dans Téléchargements\\Lumen', piege.chemin)
const vide = await envoyer('vide.txt', Buffer.alloc(0))
verifier(!!vide.chemin && fs.statSync(vide.chemin).size === 0, 'fichier vide')
r = await tel('/v1/pc/fichier', { id: 'abcdefgh123', nom: 'x', total: 9 * 1024 ** 3, debut: 0, donnees: '' })
verifier(r.statut === 400, 'fichier de plus de 8 Go refusé')

// ---------- journal, permission retirée

const journal = path.join(MAISON, '.lumen', 'distant', 'actions.jsonl')
const lignes = fs.existsSync(journal) ? fs.readFileSync(journal, 'utf8').trim().split('\n') : []
verifier(lignes.length >= 10 && lignes.some((l) => l.includes('"run_command"')) && lignes.some((l) => l.includes('"fichier"')), 'journal des actions', `${lignes.length} lignes`)
verifier(!lignes.some((l) => l.includes('Bonjour depuis')), 'journal : contenus de fichiers non recopiés')

await reglages('/permission', 'POST', { id: idAppareil, pc: false })
r = await outil('run_command', { command: 'echo encore' })
verifier(r.statut === 403, 'permission retirée : refus immédiat')

console.log(echecs ? `\n${echecs} ÉCHEC(S)` : '\nTOUT EST BON')
agent.destroy()
serveur.close()
fs.rmSync(MAISON, { recursive: true, force: true })
process.exit(echecs ? 1 : 0)
