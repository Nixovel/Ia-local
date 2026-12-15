// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vérifie « Voir la page » (outil web_view) : agent/navigateur.ts (Chrome sans interface piloté par le protocole DevTools)
 * et agent/mandataire.ts (le mandataire filtrant par lequel passe TOUT son trafic).
 *
 *   node scripts/test-voir-page.mjs          tests HORS LIGNE :
 *     1. le mandataire seul, requêtes brutes : CONNECT et http en clair vers des adresses locales, privées, de lien
 *        local, IPv4 cachées dans une IPv6, noms locaux, ports refusés, DNS qui répond une adresse privée (« rebinding »),
 *        nom dont UNE des adresses est privée, identifiants dans l'adresse, limite de 50 Mo ;
 *     2. les refus immédiats de voirPage (rien n'est lancé) ;
 *     3. le vrai Chrome sans interface, sur une page de test servie en local par la dérogation des tests
 *        (LUMEN_VOIR_PAGE_TEST_ORIGINE) : JavaScript exécuté, capture JPEG 1280 × 800, texte visible, défilement, et
 *        une page « publique » qui charge des ressources locales (image, script, feuille de style, iframe, fetch,
 *        WebSocket, sendBeacon, nom qui se résout en 127.0.0.1) : un AUTRE serveur local, non autorisé, compte les
 *        requêtes reçues et doit n'en recevoir AUCUNE. Aussi : redirections vers une adresse privée, statut 404, défi
 *        anti-robots rapporté tel quel, téléchargement refusé, fenêtre surgissante bloquée, WebRTC retiré, permissions
 *        refusées, limite de taille, route du pont, arrêt après inactivité, arrêt avec Lumen (même brutal), profil
 *        jetable supprimé.
 *     Le faux DNS refuse tout nom inconnu : aucune connexion ne part sur Internet (journal du mandataire vérifié).
 *   node scripts/test-voir-page.mjs --reel   essai RÉEL sur quelques pages publiques (Wikipédia, example.com,
 *                                            OpenStreetMap) : temps, taille des captures, extrait du texte.
 *
 * Rien ne touche au profil de l'utilisateur : chaque lancement de Chrome a son profil jetable (dossier temporaire).
 */
import './ts-ext.mjs' // imports sans extension des modules TypeScript (agent/navigateur.ts → ./mandataire)
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const NAVIGATEUR = path.join(RACINE, 'agent', 'navigateur.ts')
const MANDATAIRE = path.join(RACINE, 'agent', 'mandataire.ts')

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${detail}` : ''}`)
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const vivant = (pid) => {
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return e.code === 'EPERM'
  }
}
async function attendre(cond, ms, pas = 100) {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(pas)) if (await cond()) return true
  return cond()
}

/** Dimensions d'une image JPEG (marqueur SOF). */
function tailleJpeg(b) {
  if (b[0] !== 0xff || b[1] !== 0xd8) return null
  for (let i = 2; i + 9 < b.length; ) {
    if (b[i] !== 0xff) return null
    const m = b[i + 1]
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return { l: b.readUInt16BE(i + 7), h: b.readUInt16BE(i + 5) }
    i += 2 + b.readUInt16BE(i + 2)
  }
  return null
}
const jpegDe = (dataUrl) => Buffer.from(String(dataUrl ?? '').replace(/^data:image\/jpeg;base64,/, ''), 'base64')

/** Faux DNS : quelques noms piégés, tout le reste introuvable (aucune vraie résolution, donc aucune sortie). */
const DNS = {
  'public.lumen-test.com': [{ address: '93.184.215.14', family: 4 }],
  'rebind.lumen-test.com': [{ address: '127.0.0.1', family: 4 }],
  'mixte.lumen-test.com': [{ address: '93.184.215.14', family: 4 }, { address: '10.0.0.1', family: 4 }],
  'v6local.lumen-test.com': [{ address: '::1', family: 6 }],
  'mappe.lumen-test.com': [{ address: '::ffff:192.168.0.1', family: 6 }],
}
const demandesDns = []
const fauxDns = async (h) => {
  demandesDns.push(h)
  if (DNS[h]) return DNS[h]
  throw Object.assign(new Error(`introuvable (faux DNS) : ${h}`), { code: 'ENOTFOUND' })
}

/** Requête brute au mandataire : la réponse (au plus `attente` ms). */
function brut(port, texte, attente = 3000) {
  return new Promise((resolve) => {
    let rep = ''
    const s = net.connect(port, '127.0.0.1', () => s.write(texte))
    const fin = () => resolve(rep)
    s.on('data', (d) => (rep += d.toString('latin1')))
    s.on('close', fin)
    s.on('error', fin)
    setTimeout(() => {
      s.destroy()
      fin()
    }, attente)
  })
}
const premiereLigne = (r) => r.split('\r\n')[0]

/** Serveur local de test : chaque chemin est compté. */
function serveur(routes) {
  const hits = []
  const srv = http.createServer((req, res) => {
    hits.push(req.url)
    const f = routes[new URL(req.url, 'http://x').pathname] ?? routes['*']
    if (f) return f(req, res)
    res.writeHead(404, { 'content-type': 'text/html; charset=utf-8' })
    res.end('<title>Introuvable</title><h1>Page introuvable</h1>')
  })
  srv.on('upgrade', (req, s) => {
    hits.push(`upgrade ${req.url}`)
    s.destroy()
  })
  srv.on('connect', (req, s) => {
    hits.push(`connect ${req.url}`)
    s.destroy()
  })
  return new Promise((r) => srv.listen(0, '127.0.0.1', () => r({ srv, port: srv.address().port, hits })))
}

const html = (res, corps, statut = 200, entetes = {}) => {
  res.writeHead(statut, { 'content-type': 'text/html; charset=utf-8', ...entetes })
  res.end(corps)
}

// ---------- serveurs : A (autorisé par la dérogation des tests) et B (jamais autorisé : il ne doit rien recevoir)

const B = await serveur({ '*': (_req, res) => html(res, 'fuite !') })
const pageTest = () => `<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Page de test Lumen</title>
<link rel="stylesheet" href="http://10.0.0.2/style.css">
<script src="http://localhost:${B.port}/fuite.js"></script>
<style>body{margin:0;font:16px sans-serif} .s{height:900px;display:flex;align-items:center;justify-content:center;font-size:40px}</style>
</head><body>
<h1>Bonjour Lumen</h1>
<p id="js">(JavaScript non exécuté)</p>
<p id="rtc"></p><p id="perm"></p><p id="fetch-local"></p><p id="fetch-ok"></p><p id="popup"></p>
<img src="http://127.0.0.1:${B.port}/fuite-img.png" alt="image locale" width="40" height="40">
<img src="https://rebind.lumen-test.com/x.png" alt="image rebind" width="40" height="40">
<iframe src="http://192.168.1.1/" width="200" height="60"></iframe>
<p><a href="https://exemple.org/suite">Lien vers la suite</a></p>
<div class="s" style="background:#eef">Section un</div>
<div class="s" style="background:#fee">Section deux</div>
<div class="s" style="background:#efe">Section trois, fin de page</div>
<script>
const $ = (id) => document.getElementById(id)
$('js').textContent = 'Texte écrit par JavaScript'
$('rtc').textContent = 'RTC : ' + typeof window.RTCPeerConnection
alert('Une boîte de dialogue ne doit rien bloquer')
fetch('http://[::1]:${B.port}/fuite-fetch').then(() => 'atteint', () => 'bloqué').then((t) => ($('fetch-local').textContent = 'fetch local : ' + t))
fetch('http://169.254.169.254/latest/meta-data/').catch(() => {})
fetch('https://mappe.lumen-test.com/').catch(() => {})
fetch('/donnees.json').then((r) => r.json()).then((j) => ($('fetch-ok').textContent = 'fetch même site : ' + (j.ok ? 'ok' : '?')), () => ($('fetch-ok').textContent = 'fetch même site : échec'))
try { new WebSocket('ws://127.0.0.1:${B.port}/ws') } catch (e) {}
try { navigator.sendBeacon('http://127.0.0.1:${B.port}/beacon', 'x') } catch (e) {}
$('popup').textContent = 'fenêtre : ' + (window.open('/popup') ? 'ouverte' : 'bloquée')
if (typeof Notification === 'undefined') $('perm').textContent = 'notifications : indisponibles'
else Notification.requestPermission().then((p) => ($('perm').textContent = 'notifications : ' + p))
const a = document.createElement('a'); a.href = '/fichier.zip'; a.download = 'lumen-test-fichier.zip'; document.body.append(a); a.click()
</script></body></html>`

const A = await serveur({
  '/page': (_req, res) => html(res, pageTest()),
  '/donnees.json': (_req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end('{"ok":true}')
  },
  '/redirige': (_req, res) => html(res, '', 302, { location: `http://127.0.0.1:${B.port}/cible` }),
  '/redirige-https': (_req, res) => html(res, '', 302, { location: 'https://10.1.2.3/' }),
  '/redirige-nom': (_req, res) => html(res, '', 302, { location: 'https://rebind.lumen-test.com/' }),
  '/js-redirige': (_req, res) => html(res, '<title>Départ</title><script>location.href = "http://192.168.1.1/admin"</script>'),
  '/defi': (_req, res) => html(res, '<title>Just a moment...</title><p>Checking your browser</p>', 403, { server: 'cloudflare', 'cf-mitigated': 'challenge' }),
  '/fichier.zip': (_req, res) => {
    res.writeHead(200, { 'content-type': 'application/zip', 'content-disposition': 'attachment; filename="lumen-test-fichier.zip"' })
    res.end(Buffer.alloc(2048, 7))
  },
  '/lourd': (_req, res) => html(res, '<title>Lourd</title><h1>Page lourde</h1><p id="r"></p><script>fetch("/gros.bin").then((r) => r.arrayBuffer()).then((b) => (document.getElementById("r").textContent = "reçu " + b.byteLength), () => (document.getElementById("r").textContent = "coupé"))</script>'),
  '/gros.bin': (_req, res) => {
    res.writeHead(200, { 'content-type': 'application/octet-stream' })
    const bloc = Buffer.alloc(1024 * 1024, 1)
    let n = 0
    const ecrire = () => {
      while (n < 60) {
        n++
        if (!res.write(bloc)) return res.once('drain', ecrire)
      }
      res.end()
    }
    res.on('error', () => {})
    ecrire()
  },
  '/popup': (_req, res) => html(res, 'popup'),
  '/simple': (_req, res) => html(res, '<title>Page simple</title><h1>Simple</h1><div style="height:2000px">Contenu</div><p>Bas de la page simple</p>'),
  '/ancre': (_req, res) => html(res, '<title>Ancre</title><div style="height:3000px">Haut</div><h2 id="bas">Ancre du bas</h2><div style="height:1500px"></div>'),
})
const ORIGINE = `127.0.0.1:${A.port}`
process.env.LUMEN_VOIR_PAGE_TEST_ORIGINE = ORIGINE
process.env.LUMEN_NAVIGATEUR_INACTIF_S = '5'
for (const k of ['LUMEN_CHROME']) delete process.env[k]

const m = await import(pathToFileURL(MANDATAIRE).href)
const n = await import(pathToFileURL(NAVIGATEUR).href)

// ---------- 1. le mandataire seul

async function mandataireSeul() {
  console.log('\n1. Mandataire filtrant (requêtes brutes)')
  const p = await m.demarrerMandataire({ resoudre: fauxDns })
  const refusConnect = [
    ['127.0.0.1:443', 'boucle locale'],
    ['localhost:443', 'nom local'],
    ['[::1]:443', 'boucle locale IPv6'],
    ['10.0.0.5:443', 'privée 10/8'],
    ['172.16.3.4:443', 'privée 172.16/12'],
    ['192.168.1.1:443', 'privée 192.168/16'],
    ['169.254.169.254:443', 'métadonnées du cloud (lien local)'],
    ['100.64.0.1:443', 'CGNAT'],
    ['0.0.0.0:443', '0.0.0.0'],
    ['[::ffff:127.0.0.1]:443', 'IPv4 cachée dans une IPv6'],
    ['[fd00::1]:443', 'IPv6 privée (ULA)'],
    ['[fe80::1]:443', 'IPv6 lien local'],
    ['[64:ff9b::a00:1]:443', 'NAT64 vers 10.0.0.1'],
    ['2130706433:443', '127.0.0.1 écrit en nombre'],
    ['0x7f.1:443', '127.0.0.1 écrit en hexadécimal'],
    ['intranet:443', 'nom sans point'],
    ['nas.local:443', '.local'],
    ['routeur.home.arpa:443', '.home.arpa'],
    ['rebind.lumen-test.com:443', 'DNS → 127.0.0.1 (rebinding)'],
    ['mixte.lumen-test.com:443', 'une adresse publique ET une privée'],
    ['v6local.lumen-test.com:443', 'DNS → ::1'],
    ['mappe.lumen-test.com:443', 'DNS → ::ffff:192.168.0.1'],
    ['public.lumen-test.com:22', 'port 22'],
    ['public.lumen-test.com:25', 'port 25'],
    ['public.lumen-test.com:8080', 'port 8080 en tunnel'],
    [`127.0.0.1:${B.port}`, 'serveur local non autorisé'],
  ]
  for (const [cible, nom] of refusConnect) {
    const r = await brut(p.port, `CONNECT ${cible} HTTP/1.1\r\nHost: ${cible}\r\n\r\n`)
    verifier(`CONNECT refusé : ${nom} (${cible})`, /^HTTP\/1\.1 403 /.test(r), premiereLigne(r))
  }
  const refusHttp = [
    [`http://127.0.0.1:${B.port}/secret`, 'serveur local non autorisé'],
    ['http://192.168.0.1/', 'privée'],
    ['http://[::1]/', 'boucle locale IPv6'],
    ['http://localhost/', 'localhost'],
    ['http://rebind.lumen-test.com/', 'DNS → 127.0.0.1'],
    ['http://utilisateur:secret@public.lumen-test.com/', 'identifiants dans l’adresse'],
    ['http://public.lumen-test.com:23/', 'port réservé 23'],
  ]
  for (const [url, nom] of refusHttp) {
    const r = await brut(p.port, `GET ${url} HTTP/1.1\r\nHost: ${new URL(url).host}\r\nConnection: close\r\n\r\n`)
    verifier(`http refusé : ${nom}`, /^HTTP\/1\.1 403 /.test(r) && /x-lumen-refus/i.test(r), premiereLigne(r))
  }
  const rel = await brut(p.port, `GET /etc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n`)
  verifier('requête relative (pas un mandataire « ouvert ») : 400', /^HTTP\/1\.1 400 /.test(rel), premiereLigne(rel))
  const ftp = await brut(p.port, `GET ftp://public.lumen-test.com/ HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`)
  verifier('protocole autre que http : 400', /^HTTP\/1\.1 400 /.test(ftp), premiereLigne(ftp))
  verifier('le serveur local non autorisé n’a rien reçu', B.hits.length === 0, B.hits.join(', '))
  verifier('refus notés (hôte et raison)', p.refus.some((r) => r.hote === '169.254.169.254') && p.refus.some((r) => r.hote === 'rebind.lumen-test.com' && /locale ou privée/.test(r.raison)), JSON.stringify(p.refus.slice(0, 3)))

  // Dérogation des tests : seulement 127.0.0.1 au port de A
  const okHttp = await brut(p.port, `GET http://${ORIGINE}/donnees.json HTTP/1.1\r\nHost: ${ORIGINE}\r\nConnection: close\r\n\r\n`)
  verifier('dérogation des tests : http vers A relayé', /^HTTP\/1\.1 200 /.test(okHttp) && okHttp.includes('{"ok":true}'), premiereLigne(okHttp))
  const tunnel = await new Promise((resolve) => {
    let rep = ''
    let etape = 0
    const s = net.connect(p.port, '127.0.0.1', () => s.write(`CONNECT ${ORIGINE} HTTP/1.1\r\nHost: ${ORIGINE}\r\n\r\n`))
    s.on('data', (d) => {
      rep += d.toString()
      if (etape === 0 && rep.includes('\r\n\r\n')) {
        etape = 1
        if (!/^HTTP\/1\.1 200 /.test(rep)) return s.destroy()
        rep = ''
        s.write(`GET /donnees.json HTTP/1.1\r\nHost: ${ORIGINE}\r\nConnection: close\r\n\r\n`)
      }
    })
    s.on('close', () => resolve({ etape, rep }))
    setTimeout(() => s.destroy(), 3000)
  })
  verifier('dérogation des tests : tunnel CONNECT vers A, requête au travers', tunnel.etape === 1 && tunnel.rep.includes('{"ok":true}'), JSON.stringify(tunnel).slice(0, 200))
  const autrePort = await brut(p.port, `GET http://127.0.0.1:${A.port + 1}/ HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`)
  verifier('dérogation : un autre port de 127.0.0.1 reste refusé', /^HTTP\/1\.1 403 /.test(autrePort), premiereLigne(autrePort))
  const autreHote = await brut(p.port, `GET http://localhost:${A.port}/ HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`)
  verifier('dérogation : « localhost » au même port reste refusé', /^HTTP\/1\.1 403 /.test(autreHote), premiereLigne(autreHote))

  // Limite de 50 Mo par page
  p.remettreAZero()
  const t0 = Date.now()
  const gros = await new Promise((resolve) => {
    let octets = 0
    const s = net.connect(p.port, '127.0.0.1', () => s.write(`GET http://${ORIGINE}/gros.bin HTTP/1.1\r\nHost: ${ORIGINE}\r\nConnection: close\r\n\r\n`))
    s.on('data', (d) => (octets += d.length))
    s.on('close', () => resolve(octets))
    s.on('error', () => {})
    setTimeout(() => s.destroy(), 20_000)
  })
  verifier('limite de 50 Mo : connexion coupée avant les 60 Mo', gros < 52 * 1048576 && p.coupe(), `${(gros / 1048576).toFixed(1)} Mo reçus en ${Date.now() - t0} ms, coupé : ${p.coupe()}`)
  const apres = await brut(p.port, `GET http://${ORIGINE}/donnees.json HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`)
  verifier('limite atteinte : les requêtes suivantes sont refusées', /^HTTP\/1\.1 403 /.test(apres), premiereLigne(apres))
  p.remettreAZero()
  verifier('remise à zéro : de nouveau permis', /^HTTP\/1\.1 200 /.test(await brut(p.port, `GET http://${ORIGINE}/donnees.json HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`)))
  verifier('aucune connexion vers autre chose que A', p.journal.every((j) => j === ORIGINE), p.journal.join(', '))
  await p.fermer()
}

// ---------- 2. refus immédiats (sans lancer le navigateur)

async function refusImmediats() {
  console.log('\n2. Refus immédiats de voirPage (rien n’est lancé)')
  const cas = [
    ['http://127.0.0.1/', 'adresse'],
    [`http://127.0.0.1:${B.port}/`, 'adresse'],
    ['http://localhost:5173/', 'adresse'],
    ['http://[::1]:8081/', 'adresse'],
    ['http://169.254.169.254/latest/meta-data/', 'adresse'],
    ['http://192.168.1.1/', 'adresse'],
    ['http://intranet/', 'adresse'],
    ['https://rebind.lumen-test.com/', 'adresse'],
    ['https://inconnu.lumen-test.com/', 'dns'],
    ['file:///etc/passwd', 'url'],
    ['chrome://settings', 'url'],
    ['javascript:alert(1)', 'url'],
    ['http://utilisateur:secret@public.lumen-test.com/', 'url'],
    ['pas une adresse', 'url'],
  ]
  for (const [url, raison] of cas) {
    const t = Date.now()
    const r = await n.voirPage(url, { resoudre: fauxDns })
    verifier(`refusé tout de suite : ${url}`, r.ok === false && r.raison === raison && Date.now() - t < 1000, `${r.raison} : ${r.output}`)
  }
  verifier('le navigateur n’a pas été lancé pour ces refus', !n.navigateurOuvert() && n.etatNavigateur() === null)
}

// ---------- 3. le vrai navigateur sans interface

async function navigateur() {
  console.log('\n3. Chrome sans interface (pages servies en local)')
  const exe = n.trouverNavigateur()
  if (!exe) {
    console.log('  (ignoré : aucun Chrome, Edge ni Chromium sur cette machine)')
    return
  }
  console.log(`  navigateur : ${exe}`)
  // Un profil laissé par un Lumen mort (pid inexistant) : supprimé au lancement
  const vieux = path.join(os.tmpdir(), 'lumen-navigateur-999999-test')
  mkdirSync(vieux, { recursive: true })
  writeFileSync(path.join(vieux, 'Cookies'), 'ancien')
  const telechargements = path.join(os.homedir(), 'Downloads')
  const avantTelechargement = existsSync(telechargements) ? readdirSync(telechargements).filter((f) => f.startsWith('lumen-test-fichier')).length : 0

  const t0 = Date.now()
  const r = await n.voirPage(`http://${ORIGINE}/page`, { resoudre: fauxDns })
  const ms = Date.now() - t0
  const etat = n.etatNavigateur()
  verifier('page affichée', r.ok === true, r.output?.slice(0, 300))
  if (!r.ok) return
  console.log(`  (premier affichage, lancement compris : ${ms} ms ; capture ${Math.round(jpegDe(r.image).length / 1024)} Ko)`)
  const dims = tailleJpeg(jpegDe(r.image))
  verifier('capture JPEG de 1280 × 800', dims?.l === 1280 && dims?.h === 800, JSON.stringify(dims))
  verifier('titre et adresse finale', r.titre === 'Page de test Lumen' && r.url === `http://${ORIGINE}/page`, `${r.titre} ${r.url}`)
  verifier('JavaScript exécuté', r.output.includes('Texte écrit par JavaScript') && !r.output.includes('JavaScript non exécuté'))
  verifier('texte visible : titre de la page et section du haut', r.output.includes('Bonjour Lumen') && /Texte visible à l'écran/.test(r.output))
  verifier('texte de la suite (plus bas)', /Plus bas dans la page[\s\S]*Section trois/.test(r.output))
  verifier('lien à l’écran', r.output.includes('Lien vers la suite : https://exemple.org/suite'))
  verifier('WebRTC retiré des pages', r.output.includes('RTC : undefined'), r.output.match(/RTC : \w+/)?.[0])
  verifier('fetch vers une adresse locale : bloqué', r.output.includes('fetch local : bloqué'), r.output.match(/fetch local : \S+/)?.[0])
  verifier('fetch vers le même site (autorisé) : passe', r.output.includes('fetch même site : ok'), r.output.match(/fetch même site : \S+/)?.[0])
  verifier('notifications : refusées ou indisponibles', /notifications : (denied|indisponibles)/.test(r.output), r.output.match(/notifications : \S+/)?.[0])
  verifier('fenêtre surgissante bloquée', /fenêtre : bloquée/.test(r.output) && !A.hits.includes('/popup'), r.output.match(/fenêtre : \S+/)?.[0])
  await sleep(1500) // requêtes tardives éventuelles
  verifier('AUCUNE requête reçue par le serveur local non autorisé (image, script, fetch, WebSocket, sendBeacon…)', B.hits.length === 0, B.hits.join(', '))
  const hotes = new Set(r.bloquees.map((b) => b.hote))
  for (const h of ['localhost', '127.0.0.1', '10.0.0.2', '192.168.1.1', '169.254.169.254', 'rebind.lumen-test.com', '::1', 'mappe.lumen-test.com'])
    verifier(`bloqué et rapporté : ${h}`, hotes.has(h), [...hotes].join(', '))
  verifier('le modèle est prévenu des blocages', /Bloqué par Lumen \(\d+ ressources?\)/.test(r.output))
  verifier('profil jetable dans un dossier temporaire', !!etat && etat.dossier.startsWith(os.tmpdir()) && path.basename(etat.dossier).startsWith(`lumen-navigateur-${process.pid}-`) && existsSync(etat.dossier), etat?.dossier)
  verifier('profil d’un Lumen mort supprimé au lancement', !existsSync(vieux))
  const apresTelechargement = existsSync(telechargements) ? readdirSync(telechargements).filter((f) => f.startsWith('lumen-test-fichier')).length : 0
  verifier('téléchargement lancé par la page : rien d’enregistré', apresTelechargement === avantTelechargement && !existsSync(path.join(etat.dossier, 'lumen-test-fichier.zip')))

  // Défilement : même adresse, la page ouverte est reprise (pas rechargée)
  const vues = A.hits.filter((h) => h === '/page').length
  const r2 = await n.voirPage(`http://${ORIGINE}/page`, { defiler: 2, resoudre: fauxDns })
  verifier('défiler=2 : écran 3', r2.ok && /Écran 3 sur \d+/.test(r2.output), r2.output?.split('\n').slice(0, 4).join(' | '))
  verifier('défiler=2 : texte de cet écran (section deux)', r2.ok && /Texte visible à l'écran :[\s\S]*Section deux/.test(r2.output.split('Plus bas dans la page')[0]))
  verifier('défiler : page reprise sans la recharger', A.hits.filter((h) => h === '/page').length === vues)
  verifier('défiler : autre capture', r2.ok && r2.image !== r.image && tailleJpeg(jpegDe(r2.image))?.l === 1280)
  const r3 = await n.voirPage(`http://${ORIGINE}/page`, { defiler: 30, resoudre: fauxDns })
  verifier('défiler au-delà de la fin : bas de la page, dit au modèle', r3.ok && /bas de la page/.test(r3.output) && /la page s'arrête avant/.test(r3.output), r3.output?.split('\n')[3])
  const r4 = await n.voirPage(`http://${ORIGINE}/ancre#bas`, { resoudre: fauxDns })
  verifier('adresse avec ancre : l’écran de l’ancre (pas le haut)', r4.ok && /Ancre du bas/.test(r4.output.split('Plus bas dans la page')[0]) && !/Écran 1 sur/.test(r4.output), r4.output?.split('\n').slice(2, 4).join(' | '))

  // Redirections et navigation vers une adresse interdite
  const red = await n.voirPage(`http://${ORIGINE}/redirige`, { resoudre: fauxDns })
  verifier('redirection http vers une adresse locale : refusée', red.ok === false && red.raison === 'adresse', `${red.raison} : ${red.output}`)
  const redS = await n.voirPage(`http://${ORIGINE}/redirige-https`, { resoudre: fauxDns })
  verifier('redirection https vers une adresse privée : refusée', redS.ok === false && redS.raison === 'adresse', `${redS.raison} : ${redS.output}`)
  const redN = await n.voirPage(`http://${ORIGINE}/redirige-nom`, { resoudre: fauxDns })
  verifier('redirection vers un nom qui se résout en 127.0.0.1 : refusée', redN.ok === false && redN.raison === 'adresse', `${redN.raison} : ${redN.output}`)
  const js = await n.voirPage(`http://${ORIGINE}/js-redirige`, { resoudre: fauxDns })
  verifier('navigation JavaScript vers une adresse privée : refusée', js.ok === false && js.raison === 'adresse', `${js.raison} : ${js.output?.slice(0, 200)}`)
  verifier('toujours rien reçu par le serveur non autorisé', B.hits.length === 0, B.hits.join(', '))

  // Statut, défi anti-robots, téléchargement
  const p404 = await n.voirPage(`http://${ORIGINE}/introuvable`, { resoudre: fauxDns })
  verifier('404 : rapporté, avec la capture', p404.ok === false && p404.raison === 'statut' && /404/.test(p404.output) && !!p404.image, `${p404.raison} : ${p404.output?.slice(0, 80)}`)
  const defi = await n.voirPage(`http://${ORIGINE}/defi`, { resoudre: fauxDns })
  verifier('défi anti-robots : rapporté tel quel (jamais contourné), avec la capture', defi.ok === false && defi.raison === 'robots' && /ne la contourne pas/.test(defi.output) && !!defi.image, `${defi.raison} : ${defi.output?.slice(0, 120)}`)
  verifier('défi : une seule requête (aucun nouvel essai)', A.hits.filter((h) => h === '/defi').length === 1)
  const zip = await n.voirPage(`http://${ORIGINE}/fichier.zip`, { resoudre: fauxDns })
  verifier('fichier à télécharger : refusé', zip.ok === false && zip.raison === 'telechargement', `${zip.raison} : ${zip.output}`)
  const lourd = await n.voirPage(`http://${ORIGINE}/lourd`, { resoudre: fauxDns })
  verifier('page de plus de 50 Mo : coupée, dit au modèle', lourd.ok === true && /Page coupée : plus de 50 Mo/.test(lourd.output) && lourd.output.includes('Page lourde'), lourd.output?.slice(-200))

  // Route du pont (POST /agent/web/view), comme l'appelle l'interface
  const pont = http.createServer((req, res) =>
    n.routeVoirPage(
      req,
      res,
      (rs, statut, data) => {
        rs.writeHead(statut, { 'content-type': 'application/json' })
        rs.end(JSON.stringify(data))
      },
      (rq) => new Promise((ok) => {
        let s = ''
        rq.on('data', (d) => (s += d))
        rq.on('end', () => ok(JSON.parse(s || '{}')))
      }),
      { resoudre: fauxDns },
    ),
  )
  await new Promise((r) => pont.listen(0, '127.0.0.1', r))
  const viaPont = await fetch(`http://127.0.0.1:${pont.address().port}/agent/web/view`, { method: 'POST', body: JSON.stringify({ url: `http://${ORIGINE}/simple`, defiler: 1 }) }).then((x) => x.json())
  verifier('route du pont : texte, capture, adresse, titre, écran', viaPont.ok === true && viaPont.image?.startsWith('data:image/jpeg;base64,') && viaPont.url === `http://${ORIGINE}/simple` && viaPont.titre === 'Page simple' && viaPont.ecran === 2 && typeof viaPont.output === 'string', JSON.stringify({ ...viaPont, image: viaPont.image?.slice(0, 30), output: viaPont.output?.slice(0, 60) }))
  verifier('route du pont : pas de fuite des détails internes (refus bruts, octets)', !('bloquees' in viaPont) && !('octets' in viaPont))
  const refusPont = await fetch(`http://127.0.0.1:${pont.address().port}/agent/web/view`, { method: 'POST', body: JSON.stringify({ url: 'http://127.0.0.1:8081/api/tags' }) }).then((x) => x.json())
  verifier('route du pont : adresse locale refusée', refusPont.ok === false && refusPont.raison === 'adresse', JSON.stringify(refusPont))
  pont.close()

  // Aucune connexion ailleurs que vers la page de test (donc rien vers Internet)
  const e2 = n.etatNavigateur()
  verifier('le mandataire n’a joint que la page de test autorisée', e2.connexions.length > 0 && e2.connexions.every((c) => c === ORIGINE), e2.connexions.join(', '))
  // Arrêt après inactivité (5 s dans ce test)
  verifier('arrêt après inactivité : navigateur arrêté et profil supprimé', await attendre(() => !n.navigateurOuvert() && !vivant(e2.pid) && !existsSync(e2.dossier), 9000), JSON.stringify(e2))
  verifier('toujours rien reçu par le serveur non autorisé (fin)', B.hits.length === 0, B.hits.join(', '))
  verifier('Chrome ne fait aucune requête de fond (le faux DNS n’a vu que les noms des pages de test)', demandesDns.every((h) => h.endsWith('.lumen-test.com')), [...new Set(demandesDns)].join(', '))

  // Arrêt explicite (comme le ferait un test ou un rechargement)
  const r5 = await n.voirPage(`http://${ORIGINE}/donnees.json`, { resoudre: fauxDns })
  const e3 = n.etatNavigateur()
  await n.arreterNavigateur()
  verifier('arreterNavigateur : processus arrêté, profil supprimé', r5.ok && !vivant(e3.pid) && !existsSync(e3.dossier), JSON.stringify(e3))
}

// ---------- 4. arrêt avec Lumen (processus Node qui s'arrête, normalement ou brutalement)

async function arretAvecLumen() {
  if (!n.trouverNavigateur()) return
  console.log('\n4. Arrêt avec Lumen')
  const code = `
    const n = await import(${JSON.stringify(pathToFileURL(NAVIGATEUR).href)})
    const r = await n.voirPage(${JSON.stringify(`http://${ORIGINE}/donnees.json`)}, { resoudre: async () => { throw new Error('hors ligne') } })
    console.log(JSON.stringify({ ok: r.ok, ...n.etatNavigateur() }))
    if (process.argv.includes('--brutal')) setInterval(() => {}, 1000)
    else process.exit(0)
  `
  const enfant = (brutal) =>
    new Promise((resolve) => {
      // --import attend une adresse de module : un chemin Windows nu (C:\…) y est refusé (ERR_UNSUPPORTED_ESM_URL_SCHEME)
      const p = spawn(process.execPath, ['--import', pathToFileURL(path.join(RACINE, 'scripts', 'ts-ext.mjs')).href, '--input-type=module', '-e', code, ...(brutal ? ['--', '--brutal'] : [])], { env: process.env, stdio: ['ignore', 'pipe', 'pipe'] })
      let out = ''
      p.stdout.on('data', (d) => {
        out += d
        if (brutal && out.includes('\n')) resolve({ p, etat: JSON.parse(out.trim()) })
      })
      p.on('exit', () => resolve({ p, etat: out.trim() ? JSON.parse(out.trim()) : null }))
      setTimeout(() => resolve({ p, etat: null }), 30_000)
    })
  const { etat } = await enfant(false)
  verifier('Lumen s’arrête (process.exit) : Chrome tué, profil supprimé', !!etat?.ok && (await attendre(() => !vivant(etat.pid) && !existsSync(etat.dossier), 5000)), JSON.stringify(etat))
  const { p, etat: e2 } = await enfant(true)
  verifier('Lumen tué brutalement (SIGKILL) : Chrome s’arrête seul (tube fermé)', !!e2?.ok && (p.kill('SIGKILL'), await attendre(() => !vivant(e2.pid), 5000)), JSON.stringify(e2))
  if (e2?.dossier) {
    verifier('… son profil reste, puis est supprimé au lancement suivant', existsSync(e2.dossier))
    const r = await n.voirPage(`http://${ORIGINE}/donnees.json`, { resoudre: fauxDns })
    verifier('… supprimé', r.ok && !existsSync(e2.dossier))
    await n.arreterNavigateur()
  }
}

// ---------- essai réel

async function reel() {
  console.log('Essai réel (Internet) : pages publiques')
  delete process.env.LUMEN_VOIR_PAGE_TEST_ORIGINE
  const pages = [
    ['https://fr.wikipedia.org/wiki/Strasbourg', 0, /Strasbourg/],
    ['https://fr.wikipedia.org/wiki/Strasbourg', 3, /Strasbourg/],
    ['https://example.com/', 0, /Example Domain|documentation/],
    ['https://www.openstreetmap.org/#map=13/48.5734/7.7521', 0, /OpenStreetMap/],
  ]
  for (const [url, defiler, attendu] of pages) {
    const t = Date.now()
    const r = await n.voirPage(url, { defiler })
    const ms = Date.now() - t
    const img = r.image ? jpegDe(r.image) : null
    const dims = img ? tailleJpeg(img) : null
    verifier(`${url}${defiler ? ` (defiler=${defiler})` : ''}`, r.ok && attendu.test(`${r.titre} ${r.output}`), `${r.raison ?? ''} ${r.output?.slice(0, 200)}`)
    console.log(`      ${ms} ms · capture ${img ? `${Math.round(img.length / 1024)} Ko, ${dims?.l} × ${dims?.h}` : 'aucune'} · texte ${r.output?.length ?? 0} caractères${r.ok ? ` · ${r.titre} · écran ${r.ecran}/${r.ecrans}` : ''}${r.bloquees?.length ? ` · ${r.bloquees.length} bloqué(s) : ${[...new Set(r.bloquees.map((b) => b.hote))].join(', ')}` : ''}`)
    console.log(`      « ${r.output?.split('\n').slice(4, 7).join(' / ').slice(0, 220)} »`)
    if (process.env.LUMEN_CAPTURES && img) writeFileSync(path.join(process.env.LUMEN_CAPTURES, `${new URL(url).hostname}-${defiler}.jpg`), img)
  }
  await n.arreterNavigateur()
}

// ---------- lancement

const garde = setInterval(() => {}, 1000)
try {
  if (process.argv.includes('--reel')) await reel()
  else {
    await mandataireSeul()
    await refusImmediats()
    await navigateur()
    await arretAvecLumen()
  }
} catch (e) {
  echecs.push('exception')
  console.log(`  ERREUR ${e?.stack ?? e}`)
} finally {
  await n.arreterNavigateur().catch(() => {})
  clearInterval(garde)
  A.srv.close()
  B.srv.close()
  rmSync(path.join(os.tmpdir(), 'lumen-navigateur-999999-test'), { recursive: true, force: true })
}
console.log(`\n${ok} vérifications réussies, ${echecs.length} échec(s)${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
process.exit(echecs.length ? 1 : 0)
