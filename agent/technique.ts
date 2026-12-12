// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Fiche technique d'une page ou d'un script (web_fetch, vue « technique ») : comment un site est fait, à partir de ce que
 * le serveur envoie à n'importe quel navigateur. Le texte nettoyé de web_fetch perd tout cela (en-têtes, scripts, cadres,
 * appels). Lecture seule, sans exécuter de JavaScript : agent/web.ts télécharge (mêmes refus d'adresses, aucun
 * contournement d'une protection anti-robots), ce fichier ne fait que lire.
 *
 * Ce qui est sûr (vu dans la réponse) et ce qui n'est qu'un indice (technologie reconnue à sa trace) sont séparés : les
 * petits modèles présentent sinon une supposition comme un fait. Les cookies sont donnés par leur nom, jamais leur valeur.
 */

export type Source = { url: string; statut: number; entetes: Record<string, string>; type: string; corps: string; octets: number; tronquee: boolean }

const MAX_LIGNES = 18
const LONGUEUR_ADRESSE = 140

const couper = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s)
const ko = (n: number) => (n < 1024 ? `${n} o` : `${Math.round(n / 1024).toLocaleString('fr-FR')} Ko`)

function attribut(balise: string, nom: string): string {
  const m = new RegExp(`\\s${nom}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s"'>]+))`, 'i').exec(balise)
  return (m?.[1] ?? m?.[2] ?? m?.[3] ?? '').replace(/&amp;/g, '&').trim()
}

function absolue(adresse: string, base: string): URL | null {
  try {
    const u = new URL(adresse, base)
    return u.protocol === 'http:' || u.protocol === 'https:' ? u : null
  } catch {
    return null
  }
}

const liste = (titre: string, lignes: string[], max = MAX_LIGNES): string =>
  lignes.length ? `${titre} (${lignes.length}) :\n${lignes.slice(0, max).map((l) => `- ${l}`).join('\n')}${lignes.length > max ? `\n- … ${lignes.length - max} de plus` : ''}` : ''

// ---------- scripts : appels au serveur et stockage

/** `position` : où l'appel est écrit dans le script (premier endroit, s'il revient). */
export type Appel = { adresse: string; moyen: string; methode: string; position: number }

/** Les appels écrits en toutes lettres dans un script ; `calcules` : ceux dont l'adresse est une variable (non devinée). */
export function appelsDuScript(js: string): { appels: Appel[]; calcules: number } {
  const vus = new Map<string, Appel>()
  let calcules = 0
  const noter = (adresse: string, moyen: string, methode: string, position: number) => {
    const a = adresse.trim()
    if (!a || a.length > 300 || /^(data|blob|javascript):/i.test(a)) return
    const cle = `${methode} ${a}`
    if (!vus.has(cle)) vus.set(cle, { adresse: a, moyen, methode, position })
  }
  // L'adresse est le premier argument, en toutes lettres (« '/api/x?j=' + jeton » : le début seulement, suivi de …)
  const re = /(?:\b(fetch|sendBeacon|axios(?:\.(?:get|post|put|patch|delete))?)|(?:\$|jQuery)\.(get|post|getJSON|getScript)|\bnew\s+(WebSocket|EventSource))\s*\(\s*(?:(["'`])([^"'`\n]{1,300})\4\s*(\+)?|([A-Za-z_$][\w$.[\]]*))/g
  for (const m of js.matchAll(re)) {
    const moyen = m[1] ?? (m[2] ? `$.${m[2]}` : m[3])
    if (m[7]) {
      calcules++
      continue
    }
    // Options de CET appel seulement : on s'arrête à l'appel suivant
    const suite = js.slice(m.index + m[0].length, m.index + m[0].length + 260).split(/\bfetch\s*\(|\$\.ajax|sendBeacon/)[0]
    const dite = /\bmethod\s*:\s*["'](\w+)["']/i.exec(suite)?.[1]
    const methode = dite?.toUpperCase() ?? (/post|sendBeacon/i.test(moyen) ? 'POST' : /put|patch|delete/i.test(moyen) ? moyen.replace(/^.*\./, '').toUpperCase() : m[3] ? '' : 'GET')
    noter(m[5].replace(/\$\{[^}]*\}/g, '…') + (m[6] ? '…' : ''), moyen, methode, m.index)
  }
  for (const m of js.matchAll(/(?:\$|jQuery)\.ajax\s*\(\s*\{([\s\S]{0,400})/g)) {
    const adresse = /\burl\s*:\s*(["'`])([^"'`\n]{1,300})\1\s*(\+)?/.exec(m[1])
    if (!adresse) {
      calcules++
      continue
    }
    const methode = /\b(?:method|type)\s*:\s*["'](\w+)["']/i.exec(m[1])?.[1]?.toUpperCase() ?? 'GET'
    noter(adresse[2] + (adresse[3] ? '…' : ''), '$.ajax', methode, m.index)
  }
  for (const m of js.matchAll(/\.open\s*\(\s*["'](GET|POST|PUT|PATCH|DELETE)["']\s*,\s*(["'`])([^"'`\n]{1,300})\2\s*(\+)?/gi)) noter(m[3] + (m[4] ? '…' : ''), 'XMLHttpRequest', m[1].toUpperCase(), m.index)
  return { appels: [...vus.values()], calcules }
}

const ligneAppel = (a: Appel) => `${a.methode ? `${a.methode} ` : ''}${couper(a.adresse, LONGUEUR_ADRESSE)} (${a.moyen})`

function stockageDuScript(js: string): string[] {
  const vus = new Set<string>()
  for (const m of js.matchAll(/\b(localStorage|sessionStorage)\.(?:get|set|remove)Item\(\s*["'`]([^"'`\n]{1,60})["'`]/g)) vus.add(`${m[1]} : ${m[2]}`)
  return [...vus]
}

/** Domaines cités dans un texte (hors normes XML, qui ne sont pas des appels), du plus cité au moins cité. */
function domaines(texte: string, sauf: string): string[] {
  const n = new Map<string, number>()
  for (const m of texte.matchAll(/https?:\\?\/\\?\/([a-z0-9-]+(?:\.[a-z0-9-]+)+)/gi)) {
    const h = m[1].toLowerCase()
    if (h !== sauf && h !== 'www.w3.org' && h !== 'schema.org') n.set(h, (n.get(h) ?? 0) + 1)
  }
  return [...n].sort((a, b) => b[1] - a[1]).map(([h, k]) => (k > 1 ? `${h} × ${k}` : h))
}

// ---------- indices de technologies

/** [nom, où chercher, trace] : seulement des traces peu ambiguës. */
const INDICES: [string, 'corps' | 'entetes', RegExp][] = [
  ['PHP', 'entetes', /PHPSESSID|x-powered-by: ?php/i],
  ['PHP', 'corps', /["'(][^"'()\s]{0,120}\.php(?:[?"'#)]|$)/i],
  ['ASP.NET', 'entetes', /asp\.net/i],
  ['Express (Node)', 'entetes', /x-powered-by: ?express/i],
  ['Cloudflare', 'entetes', /^(?:cf-ray:|server: cloudflare)/im],
  ['Vercel', 'entetes', /^x-vercel-/im],
  ['Netlify', 'entetes', /^(?:x-nf-|server: netlify)/im],
  ['nginx', 'entetes', /^server: nginx/im],
  ['Apache', 'entetes', /^server: apache/im],
  ['LiteSpeed', 'entetes', /^server: litespeed/im],
  ['WordPress', 'corps', /\/wp-(?:content|includes)\//i],
  ['Shopify', 'corps', /cdn\.shopify\.com/i],
  ['Next.js', 'corps', /\/_next\/static\/|id="__NEXT_DATA__"/],
  ['Nuxt', 'corps', /\/_nuxt\/|window\.__NUXT__/],
  ['Angular', 'corps', /\bng-version="/],
  ['SvelteKit', 'corps', /\/_app\/immutable\//],
  ['jQuery', 'corps', /jquery[\w.-]*\.js/i],
  ['Bootstrap', 'corps', /bootstrap[\w.-]*\.(?:css|js)/i],
  ['Tailwind CSS', 'corps', /tailwind[\w.-]*\.(?:css|js)|cdn\.tailwindcss\.com/i],
  ["Google Analytics / Tag Manager (mesure d'audience, pas de la publicité)", 'corps', /googletagmanager\.com|google-analytics\.com/i],
  ['Matomo', 'corps', /matomo\.(?:js|php)/i],
  ['jsDelivr (CDN)', 'corps', /cdn\.jsdelivr\.net/i],
]
/** Régies publicitaires : dites même absentes, sinon un modèle déduit « AdSense » de la présence de Google Analytics. */
const REGIES: [string, RegExp][] = [
  ['Google AdSense', /adsbygoogle|googlesyndication\.com/i],
  ['Adcash', /adcash/i],
  ['Clickadu', /clickadu/i],
  ['OnClickA', /onclicka/i],
  ['Monetag', /monetag/i],
  ['Taboola', /taboola\.com/i],
  ['Outbrain', /outbrain\.com/i],
]

const SECURITE = ['content-security-policy', 'strict-transport-security', 'x-frame-options', 'x-content-type-options', 'referrer-policy', 'permissions-policy']
const UTILES = ['server', 'x-powered-by', 'via', 'cache-control', 'cf-cache-status', 'x-cache', 'content-language']

/** Nom et protections de chaque cookie posé (agent/web.ts réunit les en-têtes répétés avec des virgules). */
function cookies(brut: string): string[] {
  return brut
    .split(/,\s*(?=[^;,=\s]+=)/)
    .map((c) => {
      const [tete, ...options] = c.split(';').map((x) => x.trim())
      const nom = tete.split('=')[0]
      const gardes = options.filter((o) => /^(secure|httponly|samesite=)/i.test(o))
      return nom ? `${couper(nom, 60)}${gardes.length ? ` (${gardes.join(', ')})` : ' (sans Secure, HttpOnly ni SameSite)'}` : ''
    })
    .filter(Boolean)
}

/**
 * Les adresses internes rangées par forme : /catalogue/one-piece/ et /catalogue/bleach/ → /catalogue/*. Un morceau
 * devient * quand il prend plus de 4 valeurs différentes à la même place (15 pour le premier morceau : les rubriques du
 * site se lisent mieux une par une).
 */
export function formesDesAdresses(chemins: string[]): string[] {
  const decoupes = [...new Set(chemins)].map((c) => c.split('/').filter(Boolean))
  const valeurs = new Map<string, Set<string>>()
  for (const d of decoupes)
    for (let i = 0; i < d.length; i++) {
      const cle = `${d.length}:${i}:${i ? d[0] : ''}`
      valeurs.set(cle, (valeurs.get(cle) ?? new Set()).add(d[i]))
    }
  const formes = new Map<string, { n: number; exemple: string }>()
  for (const d of decoupes) {
    const forme = `/${d.map((x, i) => ((valeurs.get(`${d.length}:${i}:${i ? d[0] : ''}`)?.size ?? 0) > (i ? 4 : 15) ? '*' : x)).join('/')}`
    const f = formes.get(forme)
    if (f) f.n++
    else formes.set(forme, { n: 1, exemple: `/${d.join('/')}` })
  }
  return [...formes].sort((a, b) => b[1].n - a[1].n).map(([f, { n, exemple }]) => (f.includes('*') ? `${f} × ${n} (ex. ${couper(exemple, 90)})` : f))
}

// ---------- les deux fiches

/** « POST /api/compte.php (fetch), ligne 60, start=2100 » pour chaque appel du script, et ceux dont l'adresse est calculée. */
function appelsSitues(corps: string): { lignes: string[]; calcules: number } {
  const { appels, calcules } = appelsDuScript(corps)
  // Script minifié (tout sur une ligne) : le numéro de ligne ne dirait rien
  const lisible = corps.length / corps.split('\n').length <= 400
  // Où l'appel est écrit : sa ligne, et le start de la vue « source » (un peu avant, au début d'une ligne) pour y aller
  // droit. Sans lui, le modèle relisait tout le script, passage par passage, pour retrouver un seul appel.
  const marge = corps.length - corps.trimStart().length // la vue « source » commence au premier caractère utile
  const lignes = appels.map((a) => {
    const avant = Math.max(0, a.position - 600)
    const debut = avant ? corps.indexOf('\n', avant) + 1 : 0
    const start = Math.max(0, (debut > 0 && debut <= a.position ? debut : avant) - marge)
    return `${ligneAppel(a)}${lisible ? `, ligne ${corps.slice(0, a.position).split('\n').length}` : ''}, start=${start}`
  })
  return { lignes, calcules }
}

const estScript = (s: Pick<Source, 'type' | 'url'>) => /(?:java|ecma|type)script/i.test(s.type) || /\.m?js$/i.test(new URL(s.url).pathname)

/** En tête du premier passage de la vue « source » d'un script : ses appels, pour ouvrir le bon endroit sans tout lire. */
export function enteteSource(s: Pick<Source, 'type' | 'url' | 'corps'>): string | null {
  if (!estScript(s)) return null
  const { lignes, calcules } = appelsSitues(s.corps)
  if (!lignes.length) return "(Aucun appel au serveur écrit en toutes lettres dans ce script.)"
  return `${liste("Appels au serveur dans TOUT ce script, déjà relevés (inutile de le lire en entier : ouvre un appel avec son start)", lignes, 30)}${calcules ? `\n- et ${calcules} dont l'adresse est une variable` : ''}`
}

function ficheScript(s: Source): string {
  const { lignes: appels, calcules } = appelsSitues(s.corps)
  const hote = new URL(s.url).hostname
  const bannieres = [...s.corps.slice(0, 20_000).matchAll(/\/\*!?([\s\S]{10,600}?)\*\//g)].slice(0, 2).map((m) => couper(m[1].replace(/[\s*=]+/g, ' ').trim(), 300))
  const lignes = s.corps.split('\n').length
  const lisible = s.corps.length / lignes <= 400
  const source = /\/\/[#@]\s*sourceMappingURL=(\S{1,200})/.exec(s.corps)?.[1]
  return [
    `Vérifié : ${s.type || 'type non annoncé'}, ${ko(s.octets)}, ${lignes} lignes${lisible ? '' : ' (minifié)'}${s.tronquee ? ', coupé à 5 Mo' : ''}${source && !source.startsWith('data:') ? `, carte source annoncée : ${source}` : ''}.`,
    bannieres.length ? `Commentaires de tête :\n${bannieres.map((b) => `- ${b}`).join('\n')}` : '',
    liste('Appels au serveur écrits en toutes lettres', appels, 30) || 'Aucun appel au serveur écrit en toutes lettres.',
    calcules ? `${calcules} autre(s) appel(s) dont l'adresse est une variable : non devinée ici.` : '',
    liste('Stockage dans le navigateur', stockageDuScript(s.corps)),
    liste('Autres domaines cités', domaines(s.corps, hote)),
    appels.length ? "Pour lire le code autour d'un appel : même adresse, vue=source et le start indiqué (inutile de relire tout le script)." : 'Pour lire le code : même adresse, vue=source.',
  ].filter(Boolean).join('\n\n')
}

function fichePage(s: Source): string {
  const u = new URL(s.url)
  const integres: string[] = []
  const scripts: { url: URL; interne: boolean }[] = []
  // Les scripts d'abord, retirés ensuite : leur code contient des balises qui ne sont pas dans la page
  const sansCommentaires = s.corps.replace(/<!--[\s\S]*?-->/g, '')
  const page = sansCommentaires.replace(/<script\b([^>]*)>([\s\S]*?)<\/script\s*>/gi, (_tout, attrs: string, code: string) => {
    const src = attribut(` ${attrs}`, 'src')
    const cible = src ? absolue(src, s.url) : null
    if (cible) scripts.push({ url: cible, interne: cible.hostname === u.hostname })
    else if (!/application\/(?:ld\+)?json/i.test(attribut(` ${attrs}`, 'type')) && code.trim()) integres.push(code)
    return ''
  })
  const balises = (nom: string) => page.match(new RegExp(`<${nom}\\b[^>]*>`, 'gi')) ?? []
  const uniques = (x: string[]) => [...new Set(x)]
  const court = (x: URL) => couper(x.hostname === u.hostname ? x.pathname + x.search : x.href, LONGUEUR_ADRESSE)

  const entetesTexte = Object.entries(s.entetes).map(([k, v]) => `${k}: ${v}`).join('\n')
  const presentes = SECURITE.filter((e) => s.entetes[e])
  const absentes = SECURITE.filter((e) => !s.entetes[e])
  const meta = (nom: string) => attribut(balises('meta').find((b) => attribut(b, 'name').toLowerCase() === nom) ?? '', 'content')
  const lien = (rel: string) => attribut(balises('link').find((b) => attribut(b, 'rel').toLowerCase() === rel) ?? '', 'href')
  const styles = balises('link').filter((b) => /\bstylesheet\b/i.test(attribut(b, 'rel'))).map((b) => absolue(attribut(b, 'href'), s.url)).filter((x): x is URL => !!x)
  const cadres = balises('iframe').map((b) => absolue(attribut(b, 'src') || attribut(b, 'data-src'), s.url)).filter((x): x is URL => !!x && x.href !== s.url)
  const formulaires = balises('form').map((b) => `${(attribut(b, 'method') || 'GET').toUpperCase()} ${couper(attribut(b, 'action') || '(la page elle-même)', LONGUEUR_ADRESSE)}`)
  const chemins = balises('a').map((b) => absolue(attribut(b, 'href'), s.url)).filter((x): x is URL => !!x && x.hostname === u.hostname).map((x) => x.pathname)
  const code = integres.join('\n;\n')
  const { appels, calcules } = appelsDuScript(code)
  const indices = uniques(INDICES.filter(([, ou, re]) => re.test(ou === 'entetes' ? entetesTexte : sansCommentaires)).map(([nom]) => nom))
  const generateur = meta('generator')
  const details = [lien('canonical') && `adresse canonique ${lien('canonical')}`, lien('manifest') && `manifeste ${lien('manifest')} (appli installable)`, meta('robots') && `robots « ${meta('robots')} »`, generateur && `générateur « ${couper(generateur, 80)} »`].filter(Boolean)

  return [
    'VÉRIFIÉ (vu dans la réponse du serveur)',
    `Réponse : ${s.statut}, ${s.type}, ${ko(s.octets)}${s.tronquee ? ' (coupée à 5 Mo)' : ''}${details.length ? ` ; ${details.join(' ; ')}` : ''}.`,
    liste('En-têtes utiles', UTILES.filter((e) => s.entetes[e]).map((e) => `${e}: ${couper(s.entetes[e], 120)}`)),
    s.entetes['set-cookie'] ? liste('Cookies posés', cookies(s.entetes['set-cookie'])) : 'Aucun cookie posé par cette réponse.',
    `Sécurité : présents ${presentes.join(', ') || 'aucun'} ; absents ${absentes.join(', ') || 'aucun'}.`,
    liste('Scripts du site', uniques(scripts.filter((x) => x.interne).map((x) => court(x.url)))),
    liste("Scripts d'autres sites", uniques(scripts.filter((x) => !x.interne).map((x) => court(x.url)))),
    integres.length ? `Scripts intégrés à la page : ${integres.length} (${ko(code.length)}).` : '',
    liste('Appels au serveur dans les scripts intégrés', appels.map(ligneAppel)),
    calcules ? `${calcules} appel(s) des scripts intégrés ont une adresse calculée : non devinée ici.` : '',
    liste('Feuilles de style', uniques(styles.map(court)), 10),
    liste('Cadres (iframe)', uniques(cadres.map(court)), 10),
    liste('Formulaires', uniques(formulaires), 10),
    liste('Adresses internes, par forme', formesDesAdresses(chemins)),
    liste('Autres domaines cités', domaines(sansCommentaires, u.hostname)),
    `INDICES (technologies reconnues à une trace, à confirmer) : ${indices.join(', ') || 'aucune trace connue'}.`,
    (() => {
      const vues = REGIES.filter(([, re]) => re.test(sansCommentaires)).map(([nom]) => nom)
      return `Régies publicitaires citées dans la page : ${vues.join(', ') || 'aucune connue'}${vues.includes('Google AdSense') ? '' : ' (pas de Google AdSense)'}.`
    })(),
    "Cette page seulement, sans exécuter son JavaScript. Pour la suite : la même vue sur ses scripts (les appels au serveur y sont), sur une page de chaque forme d'adresse, et /robots.txt.",
  ].filter(Boolean).join('\n\n')
}

/** Plan du site (sitemap.xml) : souvent trop long pour être lu en entier, alors compté et rangé par forme d'adresse. */
function fichePlan(s: Source): string {
  const adresses = [...s.corps.matchAll(/<loc>\s*(?:<!\[CDATA\[)?\s*([^<\]\s]+)/gi)].map((m) => m[1].replace(/&amp;/g, '&'))
  const index = /<sitemapindex\b/i.test(s.corps)
  const chemins = adresses.map((a) => absolue(a, s.url)).filter((x): x is URL => !!x).map((x) => x.pathname)
  const dates = [...s.corps.matchAll(/<lastmod>\s*(\d{4}-\d{2}-\d{2})/gi)].map((m) => m[1]).sort()
  return [
    `Vérifié : ${index ? 'index de plans de site' : 'plan du site'}, ${ko(s.octets)}${s.tronquee ? ' (coupé à 5 Mo : le compte est un minimum)' : ''}, ${adresses.length} adresses au total (comptées, pas estimées)${dates.length ? `, dates du ${dates[0]} au ${dates[dates.length - 1]}` : ''}.`,
    index ? liste('Plans cités', adresses, 30) : liste('Adresses par forme', formesDesAdresses(chemins), 30),
  ].filter(Boolean).join('\n\n')
}

/** La fiche d'une page HTML, d'un plan de site ou d'un script ; les autres textes (robots.txt, JSON, CSS) se lisent tels quels. */
export function ficheTechnique(s: Source): string | null {
  if (/html/i.test(s.type) || /^\s*<(?:!doctype html|html)/i.test(s.corps.slice(0, 500))) return fichePage(s)
  if (/<(?:urlset|sitemapindex)\b/i.test(s.corps.slice(0, 2000))) return fichePlan(s)
  if (estScript(s)) return ficheScript(s)
  return null
}
