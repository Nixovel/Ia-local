// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vérifie le navigateur que l'IA pilote (outils browser_*) : agent/navigation.ts, sur le navigateur sans interface
 * d'agent/navigateur.ts et le mandataire filtrant d'agent/mandataire.ts.
 *
 *   node scripts/test-navigation.mjs     tests HORS LIGNE :
 *     1. les règles seules : texte et champs personnels refusés, actions qui demandent l'accord de l'utilisateur ;
 *     2. refus immédiats (adresse locale ou privée, protocole, conversation inconnue, pas d'onglet) ;
 *     3. un onglet sur une page de test servie en local (dérogation des tests, LUMEN_VOIR_PAGE_TEST_ORIGINE) : liste
 *        numérotée, capture, clic par numéro et par texte, retour, recherche tapée puis Entrée, liste déroulante,
 *        défilement, touches, bannière par-dessus un bouton, window.open et target=_blank dans le même onglet, lien
 *        local refusé, envoi de fichier refusé, téléchargement refusé ; mot de passe, e-mail, identifiant, numéro de
 *        carte jamais tapés ; envoi de formulaire, achat, connexion, conditions : rien n'est fait sans le jeton
 *        d'accord, jeton faux ou remplacé refusé ; CAPTCHA jamais touché ; l'utilisateur prend la main (l'IA attend) ;
 *        routes du pont (écran JPEG, entrées, fermeture) ; cookies séparés d'une conversation à l'autre ; 4 onglets au
 *        plus ; fermeture après inactivité, puis arrêt du navigateur.
 *     Un AUTRE serveur local, jamais autorisé, compte les requêtes reçues et ne doit en recevoir AUCUNE. Le faux DNS
 *     refuse tout nom inconnu : rien ne part sur Internet.
 */
import './ts-ext.mjs' // imports sans extension des modules TypeScript
import http from 'node:http'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${String(detail).slice(0, 600)}` : ''}`)
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
async function attendre(cond, ms, pas = 100) {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(pas)) if (await cond()) return true
  return cond()
}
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

const fauxDns = async (h) => {
  if (h === 'rebind.lumen-test.com') return [{ address: '127.0.0.1', family: 4 }]
  throw Object.assign(new Error(`introuvable (faux DNS) : ${h}`), { code: 'ENOTFOUND' })
}

function serveur(routes) {
  const hits = []
  const srv = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://x')
    hits.push(`${req.method} ${u.pathname}`)
    const f = routes[u.pathname] ?? routes['*']
    if (f) return f(req, res, u)
    res.writeHead(404, { 'content-type': 'text/html; charset=utf-8' })
    res.end('<title>Introuvable</title><h1>Page introuvable</h1>')
  })
  srv.on('upgrade', (req, s) => (hits.push(`upgrade ${req.url}`), s.destroy()))
  srv.on('connect', (req, s) => (hits.push(`connect ${req.url}`), s.destroy()))
  return new Promise((r) => srv.listen(0, '127.0.0.1', () => r({ srv, port: srv.address().port, hits })))
}
const html = (res, corps, statut = 200, entetes = {}) => {
  res.writeHead(statut, { 'content-type': 'text/html; charset=utf-8', ...entetes })
  res.end(corps)
}
const corpsDe = (req) =>
  new Promise((r) => {
    let s = ''
    req.on('data', (d) => (s += d))
    req.on('end', () => r(s))
  })
const echap = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c])

// ---------- serveurs : A (autorisé par la dérogation des tests) et B (jamais autorisé : il ne doit rien recevoir)

const B = await serveur({ '*': (_req, res) => html(res, 'fuite !') })

const accueil = (bandeau) => `<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Accueil de test</title>
<style>body{margin:0;padding:8px 16px;font:13px/1.25 sans-serif} form,div.l{margin:4px 0} input,textarea,select,button{font:13px sans-serif;margin:0 4px}
.carte{display:inline-block;padding:4px 8px;background:#eef;cursor:pointer}</style>
<script src="http://127.0.0.1:${B.port}/fuite.js"></script>
</head><body>
<h1 style="margin:4px 0">Accueil de test</h1>
<p id="etat" style="margin:2px 0">État : rien</p>
<div class="l"><a href="/article">Lire l'article</a> · <a href="/nouvel-onglet" target="_blank">Nouvel onglet</a> · <a href="http://127.0.0.1:${B.port}/secret">Lien local</a> · <a href="/fichier.zip" download>Télécharger le fichier</a></div>
<form action="/recherche" method="get" role="search"><input type="search" name="q" placeholder="Rechercher sur le site"><button>Rechercher</button></form>
<form action="/contact" method="post"><label>Votre message <textarea name="message" rows="1" cols="30"></textarea></label><button>Envoyer le message</button></form>
<form action="/connexion" method="post"><label>Identifiant <input name="username"></label><label>Mot de passe <input type="password" name="mdp"></label><button>Se connecter</button></form>
<div class="l"><label>Courriel <input type="email" name="courriel"></label> <label>Pièce jointe <input type="file" name="piece"></label></div>
<div class="l"><button type="button" onclick="document.getElementById('etat').textContent='État : acheté'">Acheter maintenant</button>
<label><input type="checkbox" name="cgu"> J'accepte les conditions générales</label>
<select name="couleur" aria-label="Couleur" onchange="document.getElementById('etat').textContent='État : couleur '+this.value"><option>Rouge</option><option>Option deux</option></select>
<button type="button" onclick="window.open('/fenetre')">Ouvrir une fenêtre</button>
<span class="carte" onclick="document.getElementById('etat').textContent='État : carte cliquée'">Carte cliquable</span></div>
<div style="height:2400px;background:linear-gradient(#fff,#ddd)"></div>
<p>Bas de l'accueil</p>
${bandeau ? `<button style="position:absolute;left:40px;top:740px" onclick="document.getElementById('etat').textContent='État : bouton sous la bannière'">Bouton sous la bannière</button>
<div id="bandeau" style="position:fixed;left:0;right:0;bottom:0;height:90px;background:#333;color:#fff;z-index:10;padding:10px">Nous utilisons des cookies.
<button onclick="document.getElementById('bandeau').remove()">Refuser les cookies non nécessaires</button></div>` : ''}
</body></html>`

const A = await serveur({
  '/accueil': (_req, res, u) => html(res, accueil(u.searchParams.has('bandeau'))),
  '/article': (_req, res) => html(res, '<title>Article de test</title><h1>Article de test</h1><p>Un texte à lire.</p>'),
  '/recherche': (_req, res, u) => html(res, `<title>Résultats</title><h1>Résultats pour « ${echap(u.searchParams.get('q'))} »</h1><a href="/article">Premier résultat</a>`),
  '/contact': async (req, res) => html(res, `<title>Message reçu</title><h1>Message reçu</h1><p>${echap(decodeURIComponent((await corpsDe(req)).replace(/\+/g, ' ')))}</p>`),
  '/connexion': async (req, res) => (await corpsDe(req), html(res, '<title>Connecté</title><h1>Connecté</h1>')),
  '/fenetre': (_req, res) => html(res, '<title>Fenêtre</title><h1>Fenêtre ouverte dans le même onglet</h1>'),
  '/nouvel-onglet': (_req, res) => html(res, '<title>Nouvel onglet</title><h1>Nouvel onglet ouvert ici</h1>'),
  '/fichier.zip': (_req, res) => {
    res.writeHead(200, { 'content-type': 'application/zip', 'content-disposition': 'attachment; filename="lumen-test.zip"' })
    res.end(Buffer.alloc(2048, 7))
  },
  '/captcha': (_req, res) => html(res, '<title>Vérification de sécurité</title><h1>Vérifiez que vous êtes humain</h1><label><input type="checkbox"> Je ne suis pas un robot</label>'),
  '/cookie-pose': (_req, res) => html(res, '<title>Cookie posé</title><h1>Cookie posé</h1>', 200, { 'set-cookie': 'lumen=1; Path=/' }),
  '/cookie-lit': (_req, res) => html(res, '<title>Cookies</title><h1 id="c"></h1><script>document.getElementById("c").textContent = "Cookies : " + (document.cookie || "aucun")</script>'),
})
const ORIGINE = `127.0.0.1:${A.port}`
const BASE = `http://${ORIGINE}`
process.env.LUMEN_VOIR_PAGE_TEST_ORIGINE = ORIGINE
process.env.LUMEN_NAVIGATEUR_INACTIF_S = '5'
process.env.LUMEN_NAVIGATEUR_ONGLET_INACTIF_S = '600'

const nv = await import(pathToFileURL(path.join(RACINE, 'agent', 'navigation.ts')).href)
const nr = await import(pathToFileURL(path.join(RACINE, 'agent', 'navigateur.ts')).href)
const act = (conv, outil, args = {}, accord) => nv.actionNavigateur(conv, outil, args, { resoudre: fauxDns, ...(accord ? { accord } : {}) })
/** Numéro d'un élément dans la liste de la page (pas dans la ligne d'action). */
const numeroDans = (out, motif) => {
  const m = new RegExp(`\\[(\\d+)\\] [^\\n]*${motif}`).exec(out.slice(Math.max(0, out.indexOf('Éléments à l'))))
  return m ? Number(m[1]) : 0
}
const hitsA = (chemin) => A.hits.filter((h) => h.endsWith(` ${chemin}`)).length

// ---------- 1. les règles seules

function regles() {
  console.log('\n1. Règles (sans navigateur)')
  verifier('texte : numéro de carte', /carte/.test(nv.texteInterdit('ma carte 4111 1111 1111 1111') ?? ''))
  verifier('texte : e-mail', /e-mail/.test(nv.texteInterdit('jean.dupont@exemple.fr') ?? ''))
  verifier('texte : téléphone', /téléphone/.test(nv.texteInterdit('06 12 34 56 78') ?? ''))
  verifier('texte : IBAN', /IBAN/.test(nv.texteInterdit('FR76 3000 6000 0112 3456 7890 189') ?? ''))
  verifier('texte : clé d’API', /clé/.test(nv.texteInterdit('sk-abcdefghijklmnopqrstuvwx') ?? ''))
  verifier('texte ordinaire permis', nv.texteInterdit('météo à Mulhouse demain') === null && nv.texteInterdit('chat noir 2026') === null)
  const champ = (p) => ({ type: 'text', auto: '', genre: 'champ', nom: '', id: '', place: '', etiquette: '', texte: '', sensible: false, ...p })
  verifier('champ : mot de passe', !!nv.champInterdit(champ({ type: 'password' })))
  verifier('champ : autocomplete cc-number', !!nv.champInterdit(champ({ auto: 'cc-number' })))
  verifier('champ : étiquette « Prénom »', !!nv.champInterdit(champ({ etiquette: 'Prénom' })))
  verifier('champ : recherche permise', nv.champInterdit(champ({ genre: 'champ de recherche', nom: 'q', place: 'Rechercher' })) === null)
  verifier('champ : « Ville de départ » permis', nv.champInterdit(champ({ etiquette: 'Ville de départ' })) === null)
  const el = (p) => ({ n: 1, genre: 'bouton', texte: '', tag: 'button', type: '', role: '', champ: false, inactif: false, href: '', nom: '', id: '', auto: '', place: '', etiquette: '', sensible: false, form: null, soumet: false, x: 0, y: 0, l: 10, h: 10, ...p })
  const post = { methode: 'post', action: '', motDePasse: false, sensible: false, recherche: false }
  verifier('accord : « Acheter maintenant » → achat', nv.accordClic(el({ texte: 'Acheter maintenant' }), false) === 'achat')
  verifier('accord : « Passer la commande » → achat', nv.accordClic(el({ texte: 'Passer la commande' }), false) === 'achat')
  verifier('accord : « Se connecter » (envoi) → connexion', nv.accordClic(el({ texte: 'Se connecter', soumet: true, form: { ...post, motDePasse: true } }), true) === 'connexion')
  verifier('accord : « Publier » → publication', nv.accordClic(el({ texte: 'Publier' }), false) === 'publication')
  verifier('accord : bouton d’un formulaire POST → formulaire', nv.accordClic(el({ texte: 'OK', soumet: true, form: post }), false) === 'formulaire')
  verifier('accord : case « J’accepte les conditions générales » → conditions', nv.accordClic(el({ genre: 'case à cocher', texte: 'J’accepte les conditions générales' }), false) === 'conditions')
  verifier('pas d’accord : lien ordinaire', nv.accordClic(el({ genre: 'lien', tag: 'a', texte: 'Lire la suite', href: 'https://exemple.org/a' }), false) === null)
  verifier('pas d’accord : « Rechercher » d’un formulaire de recherche', nv.accordClic(el({ texte: 'Rechercher', soumet: true, form: { ...post, methode: 'get', recherche: true } }), false) === null)
  verifier('pas d’accord : « Suivant », « Fermer », « Refuser les cookies »', ['Suivant', 'Fermer', 'Refuser les cookies non nécessaires'].every((t) => nv.accordClic(el({ texte: t }), false) === null))
  verifier('Entrée dans une recherche : sans accord', nv.accordEntree(el({ genre: 'champ de recherche', champ: true, tag: 'input' }), false) === null)
  verifier('Entrée dans un formulaire POST : formulaire', nv.accordEntree(el({ genre: 'champ', champ: true, tag: 'input', form: post }), false) === 'formulaire')
  verifier('Entrée dans une zone de texte hors formulaire : publication', nv.accordEntree(el({ genre: 'zone de texte', champ: true, tag: 'textarea' }), false) === 'publication')
}

// ---------- 2. refus immédiats

async function refusImmediats() {
  console.log('\n2. Refus immédiats')
  for (const [url, nom] of [
    [`http://127.0.0.1:${B.port}/`, 'serveur local non autorisé'],
    ['http://localhost:4173/', 'localhost'],
    ['http://192.168.1.1/', 'adresse privée'],
    ['http://169.254.169.254/latest/meta-data/', 'métadonnées du cloud'],
    ['https://rebind.lumen-test.com/', 'nom qui se résout en 127.0.0.1'],
    ['file:///C:/Windows/win.ini', 'fichier local'],
    ['javascript:alert(1)', 'javascript:'],
  ]) {
    const r = await act('essai-refus', 'browser_open', { url })
    verifier(`browser_open refusé : ${nom}`, r.ok === false && /refusée|http\(s\)|invalide/i.test(r.output), r.output)
  }
  verifier('aucun onglet ouvert pour ces refus', nv.etatOnglets().length === 0)
  verifier('conversation au nom invalide refusée', (await act('a b/../c', 'browser_open', { url: `${BASE}/accueil` })).ok === false)
  const sans = await act('jamais-ouverte', 'browser_click', { element: 1 })
  verifier('clic sans onglet : « commence par browser_open »', sans.ok === false && /browser_open/.test(sans.output), sans.output)
  verifier('outil inconnu refusé', (await act('x', 'browser_hack', {})).ok === false)
  verifier('le serveur local non autorisé n’a rien reçu', B.hits.length === 0, B.hits.join(', '))
}

// ---------- 3. un vrai onglet

async function onglet() {
  console.log('\n3. Onglet sur une page de test')
  const C = 'conv-test-1'
  let r = await act(C, 'browser_open', { url: `${BASE}/accueil?bandeau=1` })
  verifier('ouverture : ok', r.ok === true, r.output)
  const taille = tailleJpeg(jpegDe(r.image))
  verifier('capture JPEG 1280 × 800', taille?.l === 1280 && taille?.h === 800, JSON.stringify(taille))
  verifier('titre et adresse rendus', r.titre === 'Accueil de test' && r.url?.startsWith(`${BASE}/accueil`), `${r.titre} ${r.url}`)
  verifier('liste numérotée des éléments', /\[1\] /.test(r.output) && /lien « Lire l'article »/.test(r.output) && /champ de recherche/.test(r.output), r.output)
  verifier('texte visible donné', /Accueil de test/.test(r.output) && /Écran 1 sur \d+/.test(r.output), r.output)
  verifier('bouton caché par la bannière : pas dans la liste', !/Bouton sous la bannière/.test(r.output.split('Éléments')[1] ?? ''))
  verifier('ressource locale bloquée et signalée', /Bloqué par Lumen/.test(r.output), r.output.slice(-400))
  const etat = nv.etatOnglets()
  verifier('un onglet, avec son propre mandataire', etat.length === 1 && etat[0].port !== nr.etatNavigateur()?.port, JSON.stringify(etat))

  // Bannière par-dessus un bouton
  r = await act(C, 'browser_click', { text: 'Bouton sous la bannière' })
  verifier('clic sur un bouton couvert : expliqué, pas fait', r.ok === false && /caché par autre chose/.test(r.output) && /cookies/.test(r.output), r.output.split('\n')[0])
  r = await act(C, 'browser_click', { element: numeroDans(r.output, 'Refuser les cookies') })
  verifier('bannière fermée (refus des cookies)', r.ok && !/Nous utilisons des cookies/.test(r.output), r.output.split('\n')[0])
  r = await act(C, 'browser_click', { text: 'Bouton sous la bannière' })
  verifier('le bouton découvert se clique', r.ok && /État : bouton sous la bannière/.test(r.output), r.output.slice(0, 300))

  // Élément cliquable sans rôle
  r = await act(C, 'browser_click', { element: numeroDans(r.output, 'Carte cliquable') })
  verifier('élément cliquable sans rôle : listé et cliqué', r.ok && /État : carte cliquée/.test(r.output), r.output.slice(0, 300))

  // Clic sur un lien par numéro, puis retour
  r = await act(C, 'browser_click', { element: numeroDans(r.output, "Lire l'article") })
  verifier('clic sur un lien par numéro : nouvelle page', r.ok && r.titre === 'Article de test' && /nouvelle page/.test(r.output), r.output.slice(0, 200))
  r = await act(C, 'browser_back')
  verifier('retour à la page précédente', r.ok && r.titre === 'Accueil de test', r.output.slice(0, 200))

  // Recherche tapée puis Entrée (formulaire GET : sans accord)
  r = await act(C, 'browser_type', { text: 'chat noir', enter: true })
  verifier('recherche tapée + Entrée : résultats', r.ok && /Résultats pour « chat noir »/.test(r.output) && /q=chat\+noir/.test(r.url ?? ''), r.output.slice(0, 300))
  r = await act(C, 'browser_back')
  r = await act(C, 'browser_type', { text: 'chat gris', enter: 'True' })
  verifier('« enter » écrit "True" (petits modèles) : Entrée pressée', r.ok && /Résultats pour « chat gris »/.test(r.output), r.output.slice(0, 300))
  r = await act(C, 'browser_back')

  // Données personnelles jamais tapées
  const av = hitsA('/connexion')
  const vue = (await act(C, 'browser_read')).output
  r = await act(C, 'browser_type', { element: numeroDans(vue, 'Mot de passe'), text: 'secret123' })
  verifier('mot de passe : refusé', r.ok === false && /mot de passe/.test(r.output) && /Prendre la main/.test(r.output), r.output)
  r = await act(C, 'browser_type', { element: numeroDans(vue, 'Identifiant'), text: 'jdupont' })
  verifier('identifiant : refusé', r.ok === false && /personnelle/.test(r.output), r.output)
  r = await act(C, 'browser_type', { element: numeroDans(vue, 'Courriel'), text: 'bonjour' })
  verifier('champ e-mail : refusé', r.ok === false && /e-mail/.test(r.output), r.output)
  r = await act(C, 'browser_type', { element: numeroDans(vue, 'champ de recherche'), text: '4111 1111 1111 1111' })
  verifier('numéro de carte dans une recherche : refusé', r.ok === false && /carte/.test(r.output), r.output)
  r = await act(C, 'browser_type', { element: numeroDans(vue, 'champ de recherche'), text: 'écrire à jean@exemple.fr' })
  verifier('adresse e-mail dans une recherche : refusée', r.ok === false && /e-mail/.test(r.output), r.output)
  verifier('aucune connexion envoyée', hitsA('/connexion') === av)
  verifier('valeur des champs sensibles jamais rendue', !/secret123|jdupont/.test((await act(C, 'browser_read')).output))

  // Envoi de fichier refusé
  r = await act(C, 'browser_click', { element: numeroDans(vue, 'Pièce jointe') })
  verifier('envoi de fichier : refusé', r.ok === false && /fichier/.test(r.output), r.output)

  // Lien vers une adresse locale refusé
  r = await act(C, 'browser_click', { text: 'Lien local' })
  verifier('lien vers une adresse locale : refusé', r.ok === false && /refusé/i.test(r.output), r.output.split('\n')[0])

  // Formulaire POST : texte tapé, envoi seulement avec l'accord
  r = await act(C, 'browser_type', { element: numeroDans(vue, 'Votre message'), text: 'Bonjour, ceci est un test' })
  verifier('texte tapé dans le message', r.ok && /= « Bonjour, ceci est un test »/.test(r.output), r.output.slice(0, 400))
  const avant = hitsA('/contact')
  r = await act(C, 'browser_click', { text: 'Envoyer le message' })
  verifier('envoi du message : accord demandé, rien envoyé', r.ok === false && !!r.accord?.jeton && hitsA('/contact') === avant, JSON.stringify(r.accord))
  verifier('accord : capture jointe', tailleJpeg(jpegDe(r.image))?.l === 1280)
  const jeton1 = r.accord?.jeton
  r = await act(C, 'browser_click', { text: 'Envoyer le message' }, 'faux-jeton')
  verifier('jeton faux : nouvelle demande, rien envoyé', !!r.accord && r.accord.jeton !== jeton1 && hitsA('/contact') === avant)
  r = await act(C, 'browser_click', { text: 'Envoyer le message' }, jeton1)
  verifier('ancien jeton (remplacé) : refusé', !!r.accord && hitsA('/contact') === avant)
  r = await act(C, 'browser_click', { text: 'Envoyer le message' }, r.accord?.jeton)
  verifier('avec le jeton d’accord : envoyé', r.ok && r.titre === 'Message reçu' && hitsA('/contact') === avant + 1 && /ceci est un test/.test(r.output), r.output.slice(0, 300))
  r = await act(C, 'browser_back')

  // Entrée dans un formulaire POST : accord avant de taper
  r = await act(C, 'browser_type', { element: numeroDans(r.output, 'Votre message'), text: 'Deuxième message', enter: true })
  verifier('Entrée dans un formulaire POST : accord demandé', !!r.accord && hitsA('/contact') === avant + 1, r.output)

  // Achat, connexion, conditions
  r = await act(C, 'browser_click', { text: 'Acheter maintenant' })
  verifier('achat : accord demandé, pas fait', r.accord?.categorie === 'achat' && !/État : acheté/.test((await act(C, 'browser_read')).output), JSON.stringify(r.accord))
  r = await act(C, 'browser_click', { text: 'Se connecter' })
  verifier('connexion : accord demandé', r.accord?.categorie === 'connexion' && hitsA('/connexion') === av, JSON.stringify(r.accord))
  r = await act(C, 'browser_click', { text: "J'accepte les conditions générales" })
  verifier('conditions : accord demandé', r.accord?.categorie === 'conditions', JSON.stringify(r.accord))

  // Liste déroulante, touche, défilement
  r = await act(C, 'browser_read')
  r = await act(C, 'browser_type', { element: numeroDans(r.output, 'liste « Couleur »'), text: 'option deux' })
  verifier('liste déroulante : choix fait', r.ok && /Choisi « Option deux »/.test(r.output) && /État : couleur Option deux/.test(r.output), r.output.slice(0, 300))
  r = await act(C, 'browser_key', { key: 'Tab' })
  verifier('touche Tab', r.ok && /Touche Tab/.test(r.output))
  r = await act(C, 'browser_key', { key: 'F13' })
  verifier('touche inconnue : refusée avec la liste', r.ok === false && /Enter/.test(r.output))
  r = await act(C, 'browser_scroll', { direction: 'down', screens: 1 })
  verifier('défilement vers le bas : écran 2', r.ok && /Défilé de 1 écran/.test(r.output) && /Écran 2 sur/.test(r.output), r.output.slice(0, 300))
  r = await act(C, 'browser_scroll', { direction: 'up', screens: 5 })
  verifier('défilement vers le haut : écran 1', r.ok && /Écran 1 sur/.test(r.output), r.output.slice(0, 300))

  // window.open et target=_blank : dans le même onglet
  r = await act(C, 'browser_click', { text: 'Ouvrir une fenêtre' })
  verifier('window.open : ouvert dans le même onglet', r.ok && r.titre === 'Fenêtre', `${r.titre} ${r.output.slice(0, 200)}`)
  await act(C, 'browser_back')
  r = await act(C, 'browser_click', { text: 'Nouvel onglet' })
  verifier('lien target=_blank : ouvert dans le même onglet', r.ok && r.titre === 'Nouvel onglet', `${r.titre} ${r.output.slice(0, 200)}`)
  await act(C, 'browser_back')

  // Téléchargement refusé
  r = await act(C, 'browser_click', { text: 'Télécharger le fichier' })
  verifier('téléchargement : refusé et signalé', /téléchargement refusé/.test(r.output), r.output.slice(-500))

  // CAPTCHA
  r = await act(C, 'browser_open', { url: `${BASE}/captcha` })
  verifier('page CAPTCHA : signalée, l’IA n’y touche pas', r.ok === false && /anti-robots/.test(r.output), r.output.slice(0, 300))
  r = await act(C, 'browser_click', { text: 'Je ne suis pas un robot' })
  verifier('clic sur le CAPTCHA : refusé', r.ok === false && /anti-robots/.test(r.output))
  r = await act(C, 'browser_type', { text: 'abc' })
  verifier('saisie sur la page CAPTCHA : refusée', r.ok === false && /anti-robots/.test(r.output))

  // L'utilisateur prend la main
  await act(C, 'browser_open', { url: `${BASE}/accueil` })
  verifier('prise de main par l’utilisateur', (await nv.entreeUtilisateur(C, { type: 'main', libre: true })).libre === true)
  r = await act(C, 'browser_click', { text: "Lire l'article" })
  verifier('pendant ce temps, l’IA n’agit pas', r.ok === false && /pris la main/.test(r.output), r.output)
  verifier('relire l’écran reste possible', (await act(C, 'browser_read')).ok === true)
  verifier('l’utilisateur peut taper lui-même', (await nv.entreeUtilisateur(C, { type: 'texte', text: 'x' })).ok === true)
  verifier('clic de l’utilisateur transmis', (await nv.entreeUtilisateur(C, { type: 'clic', x: 0.5, y: 0.9 })).ok === true)
  verifier('l’utilisateur rend la main', (await nv.entreeUtilisateur(C, { type: 'main', libre: false })).libre === false)
  verifier('molette refusée sans la main', (await nv.entreeUtilisateur(C, { type: 'molette', x: 0.5, y: 0.5, dy: 1 })).ok === false)
  const aller = await nv.entreeUtilisateur(C, { type: 'aller', url: `${BASE}/article` }, { resoudre: fauxDns })
  verifier('barre d’adresse de l’utilisateur', aller.ok === true && (await act(C, 'browser_read')).titre === 'Article de test', JSON.stringify(aller))
  verifier('barre d’adresse : adresse locale refusée', (await nv.entreeUtilisateur(C, { type: 'aller', url: `http://127.0.0.1:${B.port}/` }, { resoudre: fauxDns })).ok === false)

  // Cookies séparés d'une conversation à l'autre
  await act(C, 'browser_open', { url: `${BASE}/cookie-pose` })
  r = await act(C, 'browser_open', { url: `${BASE}/cookie-lit` })
  verifier('cookie gardé dans l’onglet de la conversation', /Cookies : lumen=1/.test(r.output), r.output.slice(0, 300))
  r = await act('conv-test-2', 'browser_open', { url: `${BASE}/cookie-lit` })
  verifier('autre conversation : cookies séparés', /Cookies : aucun/.test(r.output), r.output.slice(0, 300))

  // Routes du pont
  const send = (res, status, data) => {
    res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' })
    res.end(JSON.stringify(data))
  }
  const readBody = (req) => corpsDe(req).then((s) => (s ? JSON.parse(s) : {}))
  const pont = await new Promise((rs) => {
    const s = http.createServer((req, res) => void nv.routeNavigateur(req, res, send, readBody, { resoudre: fauxDns }))
    s.listen(0, '127.0.0.1', () => rs(s))
  })
  const P = `http://127.0.0.1:${pont.address().port}`
  const post = (chemin, corps) => fetch(`${P}${chemin}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(corps) }).then((x) => x.json())
  const viaPont = await post('/agent/web/navigateur', { conv: C, outil: 'browser_read', args: {} })
  verifier('pont : action', viaPont.ok === true && /Cookies/.test(viaPont.output), viaPont.output)
  const ecran = await fetch(`${P}/agent/web/navigateur/ecran?conv=${C}`)
  const img = Buffer.from(await ecran.arrayBuffer())
  verifier(
    'pont : écran JPEG 1280 × 800 avec adresse et état',
    ecran.status === 200 && tailleJpeg(img)?.l === 1280 && decodeURIComponent(ecran.headers.get('x-lumen-url') ?? '').startsWith(BASE) && ecran.headers.get('x-lumen-etat') === 'pret',
    `${ecran.status} ${JSON.stringify(tailleJpeg(img))} ${ecran.headers.get('x-lumen-url')} ${ecran.headers.get('x-lumen-etat')}`,
  )
  verifier('pont : écran sans onglet → 204', (await fetch(`${P}/agent/web/navigateur/ecran?conv=inconnue`)).status === 204)
  verifier('pont : prise de main', (await post('/agent/web/navigateur/entree', { conv: C, type: 'main', libre: true })).libre === true)
  await sleep(200) // image gardée 150 ms
  verifier('pont : état « libre » dans l’écran', (await fetch(`${P}/agent/web/navigateur/ecran?conv=${C}`)).headers.get('x-lumen-etat') === 'libre')
  await post('/agent/web/navigateur/entree', { conv: C, type: 'main', libre: false })
  verifier('pont : fermeture', (await post('/agent/web/navigateur/fermer', { conv: C })).ok === true && !nv.etatOnglets().some((o) => o.conv === C))
  r = await act(C, 'browser_click', { element: 1 })
  verifier('onglet fermé : expliqué au modèle', r.ok === false && /fermé par l'utilisateur/.test(r.output), r.output)
  pont.close()

  // 4 onglets au plus
  for (const k of [3, 4, 5, 6]) await act(`conv-test-${k}`, 'browser_open', { url: `${BASE}/article` })
  verifier('4 onglets au plus', nv.etatOnglets().length === 4, JSON.stringify(nv.etatOnglets().map((o) => o.conv)))
  r = await act('conv-test-2', 'browser_read')
  verifier('le plus ancien fermé, et expliqué', r.ok === false && /trop d’onglets/.test(r.output), r.output)

  // Aucune connexion ailleurs que la page de test
  const connexions = nv.etatOnglets().flatMap((o) => o.connexions)
  verifier('onglets : aucune connexion ailleurs que la page de test', connexions.length > 0 && connexions.every((c) => c === ORIGINE), connexions.join(', '))
  verifier('le serveur local non autorisé n’a rien reçu', B.hits.length === 0, B.hits.join(', '))
}

// ---------- 4. inactivité

async function inactivite() {
  console.log('\n4. Fermeture après inactivité')
  await nv.fermerTousLesOnglets()
  process.env.LUMEN_NAVIGATEUR_ONGLET_INACTIF_S = '5'
  const r = await act('conv-inactive', 'browser_open', { url: `${BASE}/article` })
  verifier('onglet ouvert', r.ok && nv.etatOnglets().length === 1)
  verifier('onglet fermé après 5 s sans action', await attendre(() => nv.etatOnglets().length === 0, 9000))
  verifier('puis le navigateur s’arrête (5 s sans usage)', await attendre(() => !nr.navigateurOuvert(), 9000))
  const f = await act('conv-inactive', 'browser_read')
  verifier('le modèle apprend que l’onglet a été fermé', f.ok === false && /5 s sans action/.test(f.output), f.output)
}

const t0 = Date.now()
try {
  regles()
  await refusImmediats()
  await onglet()
  await inactivite()
} catch (e) {
  echecs.push(`exception : ${e.stack}`)
  console.log(`  ÉCHEC  exception : ${e.stack}`)
} finally {
  await nv.fermerTousLesOnglets().catch(() => {})
  await nr.arreterNavigateur().catch(() => {})
  A.srv.close()
  B.srv.close()
}
console.log(`\n${ok} vérifications réussies, ${echecs.length} échec(s) — ${((Date.now() - t0) / 1000).toFixed(1)} s`)
if (echecs.length) console.log(`Échecs :\n- ${echecs.join('\n- ')}`)
process.exit(echecs.length ? 1 : 0)
