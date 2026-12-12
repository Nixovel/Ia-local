// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vérifie agent/web.ts (recherche web et lecture de pages sans compte).
 *
 *   node scripts/test-web.mjs          tests HORS LIGNE : chaque source reçoit de fausses réponses (fetch remplacé), la
 *                                      lecture de pages un faux DNS et un faux transport ; un petit serveur sur 127.0.0.1
 *                                      vérifie le vrai transport (adresse épinglée, décompression, limite de 5 Mo). Le
 *                                      fetch global est piégé : aucune requête ne part sur Internet.
 *   node scripts/test-web.mjs --banc   le banc RÉEL de 20 questions types (actualité, prix, horaires, sport, technique,
 *                                      local) : pour chaque chaîne, le nombre de questions qui ont au moins un résultat
 *                                      pertinent dans les 5 premiers. Poli : une recherche à la fois, 1,5 s entre deux,
 *                                      cadences des services respectées ; ≈ 20 recherches Mwmbl sur les 1 000 du mois.
 *     --sources=wikipedia-fr,…         seulement ces sources (par exemple pour remesurer Wikimedia sans rappeler Mwmbl)
 *     --pas=5000                       attente entre deux questions, en ms (1500)
 *     --questions=11-15                seulement ces questions (numéros de 1 à 20, intervalles ou liste : 1,4,11-15)
 *
 * Rien ne touche à ~/.lumen : l'état (compteurs, clés) vit dans un dossier temporaire.
 */
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync, mkdirSync } from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import zlib from 'node:zlib'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-web-'))
let dossiers = 0
/** Un dossier d'état neuf (compteurs à zéro) pour chaque scénario. */
const nouvelEtat = () => {
  const d = path.join(TMP, `etat${++dossiers}`)
  mkdirSync(d, { recursive: true })
  process.env.LUMEN_ETAT_DIR = d
  return d
}
nouvelEtat()
for (const k of ['LUMEN_BRAVE_CLE', 'LUMEN_MARGINALIA_CLE', 'LUMEN_MWMBL_CLE']) delete process.env[k]

await import('./ts-ext.mjs') // imports sans extension (agent/web.ts → ./technique)
const w = await import('../agent/web.ts')

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const plier = (s) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase()
const MOIS = new Date().toISOString().slice(0, 7)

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

// ---------- garde-fou : aucune vraie requête pendant les tests hors ligne

const vraiFetch = globalThis.fetch
let fuites = 0
globalThis.fetch = async (url) => {
  fuites++
  throw new Error(`Requête réelle interdite pendant les tests hors ligne : ${url}`)
}

/** Toutes les requêtes des faux services, pour vérifier les hôtes, les en-têtes et la cadence. */
const journal = []

/** Faux fetch : chaque route (nom d'hôte ou expression sur l'URL) rend un objet JSON, un texte ou une Response. */
function fauxFetch(routes) {
  return async (url, init = {}) => {
    const u = new URL(url)
    const entetes = Object.fromEntries(Object.entries(init.headers ?? {}).map(([k, v]) => [k.toLowerCase(), v]))
    journal.push({ url: u.href, hote: u.hostname, entetes, t: Date.now() })
    for (const [motif, rep] of routes) {
      if (typeof motif === 'string' ? u.hostname === motif : motif.test(u.href)) {
        const r = typeof rep === 'function' ? await rep(u, init) : rep
        if (r instanceof Response) return r
        return new Response(typeof r === 'string' ? r : JSON.stringify(r), { status: 200, headers: { 'content-type': typeof r === 'string' ? 'application/atom+xml' : 'application/json' } })
      }
    }
    return new Response('introuvable', { status: 404 })
  }
}

const REPONSES = {
  mwmbl: {
    query: 'bitcoin', number_of_results: 2, monthly_usage: null, monthly_limit: null,
    results: [
      { url: 'https://exemple.fr/bitcoin', title: 'Cours du <b>bitcoin</b>', content: 'Le cours du bitcoin &amp; son historique', title_highlights: [], content_highlights: [], engine: 'mwmbl', score: 2 },
      { url: 'https://autre.exemple.org/btc', title: 'BTC en direct', content: 'Prix du bitcoin en euros', title_highlights: [], content_highlights: [], engine: 'mwmbl', score: 1 },
    ],
  },
  wikiFr: { query: { search: [{ title: 'Bitcoin', snippet: 'Le <span class="searchmatch">bitcoin</span> est une cryptomonnaie' }, { title: 'Histoire du bitcoin', snippet: 'Chronologie du <span class="searchmatch">bitcoin</span>' }] } },
  wikiEn: { query: { search: [{ title: 'Bitcoin', snippet: '<span class="searchmatch">Bitcoin</span> is the first decentralized cryptocurrency' }] } },
  wikidata: { search: [{ id: 'Q131723', label: 'bitcoin', description: 'cryptomonnaie décentralisée' }] },
  geocodage: { results: [{ name: 'Strasbourg', latitude: 48.58, longitude: 7.75, country: 'France', admin1: 'Grand Est' }] },
  meteo: {
    current: { time: '2026-11-26T20:15', temperature_2m: 1.4, apparent_temperature: -2.1, relative_humidity_2m: 70, precipitation: 0, weather_code: 3, wind_speed_10m: 5.8 },
    daily: { time: ['2026-11-26', '2026-11-27'], weather_code: [71, 3], temperature_2m_max: [2.5, 4], temperature_2m_min: [-0.5, 0], precipitation_sum: [0, 0.2], precipitation_probability_max: [70, 20], wind_speed_10m_max: [10, 12] },
  },
  nominatim: [
    { osm_type: 'relation', osm_id: 7515426, name: 'Musée du Louvre', display_name: 'Musée du Louvre, Rue de Rohan, Paris, France', category: 'tourism', type: 'museum', extratags: { opening_hours: 'Mo,Th,Sa-Su 09:00-18:00; We,Fr 09:00-21:00', website: 'https://www.louvre.fr' } },
  ],
  openalex: {
    results: [
      { id: 'https://openalex.org/W1', doi: 'https://doi.org/10.1000/sommeil', display_name: 'Sleep and <i>memory</i> consolidation', publication_year: 2020, cited_by_count: 12, abstract_inverted_index: { Sleep: [0], helps: [1], memory: [2] }, authorships: [{ author: { display_name: 'A. Dupont' } }] },
    ],
  },
  arxiv: '<?xml version="1.0"?><feed><entry><id>http://arxiv.org/abs/1706.03762v7</id><published>2017-06-12T17:57:34Z</published><title>Attention Is All\n You Need</title><summary>The dominant sequence transduction models are based on attention.</summary></entry></feed>',
  hackernews: { hits: [{ title: 'Node.js 24 released', url: 'https://nodejs.org/en/blog/release/v24.0.0', objectID: '123', points: 300, num_comments: 120, created_at: '2025-05-06T10:00:00Z' }, { title: 'Ask HN: Node.js versions?', url: null, objectID: '456', points: 5, num_comments: 2, created_at: '2025-01-01T00:00:00Z', story_text: 'Which <i>version</i>?' }] },
  stackexchange: { items: [{ item_type: 'question', question_id: 9320766, title: 'TypeError: &#39;NoneType&#39; object is not subscriptable', excerpt: 'I ran into the <span class="highlight">error</span>', score: 93, is_answered: true, tags: ['python'], creation_date: 1329000000 }, { item_type: 'answer', question_id: 9320766, answer_id: 9320883, title: 'TypeError: NoneType object is not subscriptable', excerpt: 'list.sort() returns None', score: 120, is_answered: true, tags: ['python'], creation_date: 1329000100 }], quota_remaining: 299, quota_max: 300 },
  github: { items: [{ full_name: 'nodejs/node', html_url: 'https://github.com/nodejs/node', description: 'Node.js JavaScript runtime', stargazers_count: 110000, pushed_at: '2026-11-26T10:00:00Z', language: 'JavaScript' }] },
  brave: { web: { results: [{ title: 'Bitcoin <strong>price</strong>', url: 'https://www.coingecko.com/en/coins/bitcoin', description: 'Live <strong>bitcoin</strong> price', age: '1 hour ago' }] } },
  marginalia: { query: 'bitcoin', license: 'CC-BY-NC-SA 4.0', results: [{ url: 'https://petit.exemple.org/', title: 'Petit site', description: 'Un petit site indépendant sur le bitcoin' }] },
}

const ROUTES = [
  ['api.mwmbl.org', REPONSES.mwmbl],
  ['fr.wikipedia.org', REPONSES.wikiFr],
  ['en.wikipedia.org', REPONSES.wikiEn],
  ['www.wikidata.org', REPONSES.wikidata],
  ['geocoding-api.open-meteo.com', REPONSES.geocodage],
  ['api.open-meteo.com', REPONSES.meteo],
  ['nominatim.openstreetmap.org', REPONSES.nominatim],
  ['api.openalex.org', REPONSES.openalex],
  ['export.arxiv.org', REPONSES.arxiv],
  ['hn.algolia.com', REPONSES.hackernews],
  ['api.stackexchange.com', REPONSES.stackexchange],
  ['api.github.com', () => new Response(JSON.stringify(REPONSES.github), { headers: { 'content-type': 'application/json', 'x-ratelimit-remaining': '9', 'x-ratelimit-reset': String(Math.floor(Date.now() / 1000) + 60) } })],
  ['api.search.brave.com', REPONSES.brave],
  ['api2.marginalia-search.com', REPONSES.marginalia],
]
const faux = fauxFetch(ROUTES)
/** Requêtes faites depuis la marque (marque = journal.length avant l'appel). */
const depuis = (marque) => journal.slice(marque)

async function principal() {
  console.log('\n1. La question : mots-clés, langue, intention, lieu')
  {
    verifier('« qu’est-ce que » retiré', JSON.stringify(w.motsCles("Qu'est-ce que la photosynthèse ?")) === '["photosynthèse"]', JSON.stringify(w.motsCles("Qu'est-ce que la photosynthèse ?")))
    const m = w.motsCles('Peux-tu me dire la météo à Lyon demain ?')
    verifier('« peux-tu me dire » retiré, sujet gardé', m.join(' ') === 'météo Lyon demain', m.join(' '))
    verifier('chiffres gardés (« Ligue 1 »)', w.motsCles('Classement de la Ligue 1').join(' ') === 'Classement Ligue 1')
    verifier('langue : français', w.langueDe('Quel temps fait-il à Paris ?') === 'fr')
    verifier('langue : anglais', w.langueDe('What is the weather in London?') === 'en')
    const cas = [
      ['Météo à Strasbourg demain', 'meteo'],
      ["Horaires d'ouverture du musée du Louvre", 'lieu'],
      ['Pharmacie près de la gare de Mulhouse', 'lieu'],
      ["Python TypeError: 'NoneType' object is not subscriptable", 'code'],
      ['Quelle est la dernière version de Node.js ?', 'technique'],
      ['Études scientifiques sur le sommeil et la mémoire', 'science'],
      ['Prix du bitcoin aujourd’hui', 'prix'],
      ['Vainqueur du Tour de France 2025', 'sport'],
    ]
    for (const [q, i] of cas) verifier(`intention « ${i} » : ${q}`, w.intentionsDe(q).includes(i), w.intentionsDe(q).join(','))
    verifier('pas d’intention spécialisée pour une question encyclopédique', !w.intentionsDe('Qui a écrit Les Misérables ?').some((i) => ['meteo', 'lieu', 'code', 'technique', 'science'].includes(i)))
    verifier('lieu : Strasbourg', w.lieuDe('Météo à Strasbourg demain') === 'Strasbourg', w.lieuDe('Météo à Strasbourg demain'))
    verifier('lieu composé : Aix-en-Provence', w.lieuDe('Quel temps fera-t-il à Aix-en-Provence ce week-end ?') === 'Aix-en-Provence', w.lieuDe('Quel temps fera-t-il à Aix-en-Provence ce week-end ?'))
    verifier('lieu en minuscules : lyon', w.lieuDe('meteo lyon demain') === 'lyon', w.lieuDe('meteo lyon demain'))
  }

  console.log('\n2. Chaîne par défaut')
  {
    const sans = w.chaineParDefaut(['meteo'], 'fr', {})
    verifier('météo : Open-Meteo en tête', sans[0] === 'open-meteo', sans.join(','))
    verifier('puis Mwmbl, Wikipédia fr, Wikipédia en, Wikidata', sans.slice(1).join(',') === 'mwmbl,wikipedia-fr,wikipedia-en,wikidata', sans.join(','))
    verifier('sans clé : ni Brave ni Marginalia', !sans.includes('brave') && !sans.includes('marginalia'))
    verifier('anglais : Wikipédia en d’abord', w.chaineParDefaut([], 'en', {}).join(',') === 'mwmbl,wikipedia-en,wikipedia-fr,wikidata')
    const avec = w.chaineParDefaut(['code', 'technique'], 'fr', { brave: 'cle-brave-1234', marginalia: 'cle-marg-1234' })
    verifier('code : Stack Overflow, Hacker News, GitHub, puis Brave avant Mwmbl, Marginalia après', avec.join(',') === 'stackexchange,hackernews,github,brave,mwmbl,marginalia,wikipedia-fr,wikipedia-en,wikidata', avec.join(','))
    verifier('lieu : Nominatim', w.chaineParDefaut(['lieu'], 'fr', {})[0] === 'nominatim')
    verifier('sciences : OpenAlex et arXiv', w.chaineParDefaut(['science'], 'fr', {}).slice(0, 2).join(',') === 'openalex,arxiv')
  }

  console.log('\n3. Chaque source, avec de fausses réponses')
  const une = async (s, q, extra = {}) => {
    const t = journal.length
    const r = await w.rechercher(q, { sources: [s], fetch: faux, cles: {}, ...extra })
    return { r, res: r.parSource[s] ?? [], req: depuis(t) }
  }
  const UA_OK = (req) => req.length > 0 && req.every((x) => x.entetes['user-agent'] === 'Lumen/1.0 (assistant local)' && !/@|mail/i.test(JSON.stringify(x.entetes)))
  {
    const { res, req } = await une('mwmbl', 'Prix du bitcoin')
    verifier('Mwmbl : 2 résultats, titre sans balises', res.length === 2 && res[0].titre === 'Cours du bitcoin', JSON.stringify(res[0]))
    verifier('Mwmbl : entités décodées', res[0].extrait === 'Le cours du bitcoin & son historique')
    verifier('Mwmbl : /api/v2/search/?q=…, sans clé ni en-tête X-API-Key', req.length === 1 && req[0].url.startsWith('https://api.mwmbl.org/api/v2/search/?q=') && !('x-api-key' in req[0].entetes), req[0]?.url)
    verifier('User-Agent « Lumen/1.0 (assistant local) », sans e-mail', UA_OK(req))
  }
  {
    const { res, req } = await une('wikipedia-fr', 'Prix du bitcoin')
    verifier('Wikipédia fr : titre, adresse, extrait sans balises', res[0]?.titre === 'Bitcoin' && res[0].url === 'https://fr.wikipedia.org/wiki/Bitcoin' && res[0].extrait === 'Le bitcoin est une cryptomonnaie', JSON.stringify(res[0]))
    verifier('Wikipédia fr : list=search', /list=search/.test(req[0]?.url ?? '') && /srsearch=Prix\+bitcoin/.test(req[0]?.url ?? ''), req[0]?.url)
  }
  {
    const { res } = await une('wikipedia-en', 'bitcoin')
    verifier('Wikipédia en', res[0]?.url === 'https://en.wikipedia.org/wiki/Bitcoin' && res[0].source === 'wikipedia-en')
  }
  {
    const { res, req } = await une('wikidata', 'bitcoin')
    verifier('Wikidata : libellé, description, adresse de l’élément', res[0]?.url === 'https://www.wikidata.org/wiki/Q131723' && res[0].extrait === 'cryptomonnaie décentralisée' && /wbsearchentities/.test(req[0]?.url))
  }
  {
    const { res, req } = await une('open-meteo', 'Météo à Strasbourg demain')
    verifier('Open-Meteo : géocodage puis prévisions', req.length === 2 && req[0].hote === 'geocoding-api.open-meteo.com' && /name=Strasbourg/.test(req[0].url) && req[1].hote === 'api.open-meteo.com', req.map((x) => x.url).join(' '))
    verifier('Open-Meteo : « Météo à Strasbourg, Grand Est, France », °C et ciel', res[0]?.titre.startsWith('Météo à Strasbourg, Grand Est, France') && /1\.4 °C/.test(res[0].extrait) && /couvert/.test(res[0].extrait) && /neige faible/.test(res[0].extrait), res[0]?.extrait)
    const sansLieu = await une('open-meteo', 'Quel temps fera-t-il demain ?', { ville: 'Mulhouse' })
    verifier('Open-Meteo : sans lieu, la ville de l’utilisateur', /name=Mulhouse/.test(sansLieu.req[0]?.url ?? ''), sansLieu.req[0]?.url)
  }
  {
    const { res, req } = await une('nominatim', "Horaires d'ouverture du musée du Louvre")
    verifier('Nominatim : q=« musée Louvre », jsonv2, extratags', /q=mus%C3%A9e\+Louvre/.test(req[0]?.url ?? '') && /format=jsonv2/.test(req[0].url) && /extratags=1/.test(req[0].url), req[0]?.url)
    verifier('Nominatim : horaires d’OpenStreetMap dans l’extrait', /Horaires \(OpenStreetMap, à vérifier\) : Mo,Th,Sa-Su 09:00-18:00/.test(res[0]?.extrait ?? ''), res[0]?.extrait)
    verifier('Nominatim : adresse de l’élément OSM', res[0]?.url === 'https://www.openstreetmap.org/relation/7515426')
    verifier('Nominatim : User-Agent générique, sans e-mail', UA_OK(req))
  }
  {
    const { res, req } = await une('openalex', 'Études scientifiques sur le sommeil et la mémoire')
    verifier('OpenAlex : titre, DOI, résumé reconstruit', res[0]?.titre === 'Sleep and memory consolidation' && res[0].url === 'https://doi.org/10.1000/sommeil' && /Sleep helps memory/.test(res[0].extrait), JSON.stringify(res[0]))
    verifier('OpenAlex : requête passée par le glossaire (« studies … »)', /search=studies\+/.test(req[0]?.url ?? ''), req[0]?.url)
  }
  {
    const { res } = await une('arxiv', 'transformer attention paper')
    verifier('arXiv : entrée Atom lue (titre sur deux lignes, https)', res[0]?.titre === 'Attention Is All You Need' && res[0].url === 'https://arxiv.org/abs/1706.03762v7' && res[0].date === '2017-06-12', JSON.stringify(res[0]))
  }
  {
    const { res } = await une('hackernews', 'Quelle est la dernière version de Node.js ?')
    verifier('Hacker News : lien de l’article, points et discussion', res[0]?.url === 'https://nodejs.org/en/blog/release/v24.0.0' && /300 points/.test(res[0].extrait) && /item\?id=123/.test(res[0].extrait))
    verifier('Hacker News : sans lien, la discussion elle-même', res[1]?.url === 'https://news.ycombinator.com/item?id=456')
  }
  {
    const { res, req } = await une('stackexchange', "Python TypeError: 'NoneType' object is not subscriptable")
    verifier('Stack Overflow : search/excerpts, site=stackoverflow', /\/2\.3\/search\/excerpts\?/.test(req[0]?.url ?? '') && /site=stackoverflow/.test(req[0].url))
    verifier('Stack Overflow : question et réponse, entités décodées', res[0]?.titre === "TypeError: 'NoneType' object is not subscriptable" && res[0].url === 'https://stackoverflow.com/questions/9320766' && res[1]?.url === 'https://stackoverflow.com/a/9320883', JSON.stringify(res.map((x) => x.url)))
    const comment = await une('stackexchange', 'Comment annuler le dernier commit git sans perdre les modifications ?')
    verifier('Stack Overflow : question traduite (« undo last commit git without losing changes »)', /q=undo\+last\+commit\+git\+without\+losing\+changes/.test(comment.req[0]?.url ?? ''), comment.req[0]?.url)
  }
  {
    const { res, req } = await une('github', 'Quelle est la dernière version de Node.js ?')
    verifier('GitHub : dépôt, étoiles, en-têtes de l’API', res[0]?.titre === 'nodejs/node' && /110\s000 étoiles/.test(res[0].extrait) && req[0]?.entetes.accept === 'application/vnd.github+json', JSON.stringify(res[0]))
  }

  console.log('\n4. Fournisseurs à clé : prêts, désactivés sans clé')
  {
    const t = journal.length
    const r = await w.rechercher('Prix du bitcoin', { sources: ['brave', 'marginalia'], fetch: faux, cles: {} })
    verifier('sans clé : aucune requête vers Brave ni Marginalia', depuis(t).length === 0)
    verifier('sans clé : une note le dit', r.notes.some((n) => /Brave Search : pas de clé/.test(n)) && r.notes.some((n) => /Marginalia : pas de clé/.test(n)), r.notes.join(' | '))
    const d = journal.length
    await w.rechercher('Prix du bitcoin', { fetch: faux, cles: {} })
    verifier('chaîne par défaut sans clé : ni Brave ni Marginalia', !depuis(d).some((x) => /brave|marginalia/.test(x.hote)))
    const a = journal.length
    const r2 = await w.rechercher('Prix du bitcoin', { sources: ['brave', 'marginalia'], fetch: faux, cles: { brave: 'cle-brave-1234', marginalia: 'cle-marg-1234' } })
    const req = depuis(a)
    verifier('Brave : X-Subscription-Token', req.find((x) => x.hote === 'api.search.brave.com')?.entetes['x-subscription-token'] === 'cle-brave-1234')
    verifier('Marginalia : en-tête API-Key (jamais dans l’adresse)', req.find((x) => x.hote === 'api2.marginalia-search.com')?.entetes['api-key'] === 'cle-marg-1234' && !req.some((x) => x.url.includes('cle-marg')))
    verifier('Brave et Marginalia : résultats lus', r2.parSource.brave?.[0]?.titre === 'Bitcoin price' && r2.parSource.marginalia?.[0]?.url === 'https://petit.exemple.org/')
    nouvelEtat()
    const m = journal.length
    const fauxCle = fauxFetch([['api.mwmbl.org', { ...REPONSES.mwmbl, monthly_usage: 1234, monthly_limit: 2000 }]])
    await w.rechercher('bitcoin', { sources: ['mwmbl'], fetch: fauxCle, cles: { mwmbl: 'cle-mwmbl-1234' } })
    verifier('Mwmbl avec clé : en-tête X-API-Key', depuis(m)[0]?.entetes['x-api-key'] === 'cle-mwmbl-1234' && !depuis(m)[0].url.includes('cle-mwmbl'))
    const reg = await w.reglagesWeb()
    verifier('Mwmbl avec clé : le compteur suit monthly_usage', JSON.parse(readFileSync(path.join(process.env.LUMEN_ETAT_DIR, 'web.json'), 'utf8')).compteurs[`mwmbl:${MOIS}`] === 1234)
    verifier('sans clé enregistrée : limite de 1 000', reg.mwmbl.limite === 1000 && reg.cles.mwmbl === false)
  }

  console.log('\n5. Mwmbl : 1 requête par seconde, 1 000 par mois, message clair')
  {
    const dir = nouvelEtat()
    const t = journal.length
    await w.rechercher('bitcoin un', { sources: ['mwmbl'], fetch: faux, cles: {} })
    await w.rechercher('bitcoin deux', { sources: ['mwmbl'], fetch: faux, cles: {} })
    await w.rechercher('bitcoin trois', { sources: ['mwmbl'], fetch: faux, cles: {} })
    const ts = depuis(t).filter((x) => x.hote === 'api.mwmbl.org').map((x) => x.t)
    verifier('trois recherches espacées d’au moins une seconde', ts.length === 3 && ts[1] - ts[0] >= 950 && ts[2] - ts[1] >= 950, ts.map((x) => x - ts[0]).join(', '))
    const etat = JSON.parse(readFileSync(path.join(dir, 'web.json'), 'utf8'))
    verifier('compteur local du mois : 3', etat.compteurs[`mwmbl:${MOIS}`] === 3, JSON.stringify(etat))
    verifier('web.json lisible par l’utilisateur seul (0600)', process.platform === 'win32' || (statSync(path.join(dir, 'web.json')).mode & 0o777) === 0o600)

    const plein = nouvelEtat()
    writeFileSync(path.join(plein, 'web.json'), JSON.stringify({ compteurs: { [`mwmbl:${MOIS}`]: 1000, 'mwmbl:2020-01': 999 } }))
    const a = journal.length
    const r = await w.rechercher('bitcoin', { sources: ['mwmbl', 'wikipedia-fr'], fetch: faux, cles: {} })
    verifier('limite atteinte : plus aucune requête vers Mwmbl', !depuis(a).some((x) => x.hote === 'api.mwmbl.org'))
    const note = r.notes.find((n) => n.startsWith('Mwmbl'))
    verifier('limite atteinte : message clair (1 000, remise à zéro le 1er, clé possible)', !!note && /1\s000/.test(note) && /remise à zéro le 1er/.test(note) && /Réglages → Recherche Internet/.test(note), note)
    verifier('limite atteinte : les autres sources répondent quand même', (r.parSource['wikipedia-fr'] ?? []).length > 0 && r.output.includes('Remarques'))

    const presque = nouvelEtat()
    writeFileSync(path.join(presque, 'web.json'), JSON.stringify({ compteurs: { [`mwmbl:${MOIS}`]: 905, 'mwmbl:2020-01': 5, 'stackexchange:2020-01-01': 7 } }))
    const r2 = await w.rechercher('bitcoin', { sources: ['mwmbl'], fetch: faux, cles: {} })
    verifier('près de la limite : « 906 recherches sur 1 000 »', r2.notes.some((n) => /906 recherches sur 1\s000/.test(n)), r2.notes.join(' | '))
    const vieux = JSON.parse(readFileSync(path.join(presque, 'web.json'), 'utf8')).compteurs
    verifier('les compteurs des mois et jours passés sont oubliés', vieux['mwmbl:2020-01'] === undefined && vieux['stackexchange:2020-01-01'] === undefined && vieux[`mwmbl:${MOIS}`] === 906, JSON.stringify(vieux))

    const quota = nouvelEtat()
    const faux429 = fauxFetch([['api.mwmbl.org', () => new Response('Monthly quota exceeded: 1000 requests', { status: 429 })]])
    const r3 = await w.rechercher('bitcoin', { sources: ['mwmbl'], fetch: faux429, cles: {} })
    const apres = JSON.parse(readFileSync(path.join(quota, 'web.json'), 'utf8')).compteurs[`mwmbl:${MOIS}`]
    verifier('429 « Monthly quota exceeded » : compteur mis à la limite, message clair', apres === 1000 && r3.notes.some((n) => /limite gratuite sans clé de 1\s000/.test(n)), `${apres} ${r3.notes.join(' | ')}`)
  }

  console.log('\n6. Fusion, filtrage, mise en forme, délais')
  {
    nouvelEtat()
    const R = (url, titre, source = 'mwmbl', extrait = '') => ({ url, titre, extrait, source })
    const f = w.fusionner(
      [
        [R('https://a.fr/1', 'bitcoin un'), R('https://a.fr/2', 'bitcoin deux'), R('https://a.fr/3', 'bitcoin trois')],
        [R('https://www.a.fr/1/#x', 'bitcoin doublon', 'wikipedia-fr'), R('https://b.fr/1', 'Bitcoin', 'wikipedia-fr')],
        [R('https://c.fr/1', 'Sans rapport', 'wikidata'), R('https://c.fr/2', 'cryptomonnaie bitcoin', 'wikidata')],
      ],
      4,
      ['bitcoin'],
      [2, 1, 1],
    )
    verifier('à tour de rôle avec poids (2, 1, 1), sans doublon d’adresse', f.map((x) => x.url).join(' ') === 'https://a.fr/1 https://a.fr/2 https://b.fr/1 https://c.fr/2', f.map((x) => x.url).join(' '))
    verifier('ce qui ne partage aucun mot est écarté', !f.some((x) => x.titre === 'Sans rapport'))
    verifier('racines : « élections » trouve « élection »', w.fusionner([[R('https://x.fr', 'Élection présidentielle')]], 5, ['élections']).length === 1)
    const r = await w.rechercher('Prix du bitcoin', { fetch: faux, cles: {} })
    verifier('chaîne complète : Mwmbl puis Wikipédia, 5 au plus', r.resultats.length === 5 && r.resultats[0].source === 'mwmbl' && r.resultats.some((x) => x.source === 'wikipedia-fr'), r.resultats.map((x) => x.source).join(','))
    verifier('texte pour le modèle : numéros, sources, avertissement honnête', /\[1\] Cours du bitcoin \(Mwmbl\)/.test(r.output) && /Wikipédia \(fr\)/.test(r.output) && /sans inventer/.test(r.output))
    verifier('question vide : refusée', (await w.rechercher('   ', { fetch: faux })).ok === false)
    const lent = fauxFetch([['api.mwmbl.org', (_u, init) => new Promise((_, rej) => init.signal.addEventListener('abort', () => rej(init.signal.reason)))], ['fr.wikipedia.org', REPONSES.wikiFr]])
    nouvelEtat()
    await sleep(1100) // cadences de Mwmbl et de Wikimedia retombées
    const t = Date.now()
    const r2 = await w.rechercher('bitcoin', { sources: ['mwmbl', 'wikipedia-fr'], fetch: lent, cles: {}, delaiMs: 400 })
    verifier('source trop lente : coupée au délai, les autres gardées', Date.now() - t < 1500 && r2.notes.some((n) => /Mwmbl : pas de réponse à temps/.test(n)) && r2.resultats.length > 0, `${Date.now() - t} ms ${r2.notes.join(' | ')}`)
    const refus = fauxFetch([['fr.wikipedia.org', () => new Response('trop', { status: 403 })]])
    const r3 = await w.rechercher('bitcoin', { sources: ['wikipedia-fr'], fetch: refus, cles: {} })
    verifier('403 : rapporté, sans insister', r3.notes.some((n) => /refuse la requête \(403\)/.test(n)))
  }

  console.log('\n7. Quotas et pauses : Stack Exchange, GitHub, Wikimedia')
  {
    nouvelEtat()
    const fini = fauxFetch([['api.stackexchange.com', { ...REPONSES.stackexchange, quota_remaining: 0 }]])
    await w.rechercher('python error un', { sources: ['stackexchange'], fetch: fini, cles: {} })
    const t = journal.length
    const r = await w.rechercher('python error deux', { sources: ['stackexchange'], fetch: fini, cles: {} })
    verifier('Stack Exchange : quota du jour épuisé, plus de requête, message clair', depuis(t).length === 0 && r.notes.some((n) => /300 requêtes par jour/.test(n)), r.notes.join(' | '))
    nouvelEtat()
    const attente = fauxFetch([['api.stackexchange.com', { ...REPONSES.stackexchange, backoff: 1 }]])
    await w.rechercher('python error trois', { sources: ['stackexchange'], fetch: attente, cles: {} })
    const b = journal.length
    const r2 = await w.rechercher('python error quatre', { sources: ['stackexchange'], fetch: attente, cles: {} })
    verifier('Stack Exchange : « backoff » respecté', depuis(b).length === 0 && r2.notes.some((n) => /pause/.test(n)), r2.notes.join(' | '))
    await sleep(1100)
    const g = fauxFetch([['api.github.com', () => new Response(JSON.stringify(REPONSES.github), { headers: { 'content-type': 'application/json', 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': String(Math.ceil(Date.now() / 1000) + 2) } })]])
    await w.rechercher('node runtime un', { sources: ['github'], fetch: g, cles: {} })
    const c = journal.length
    const r3 = await w.rechercher('node runtime deux', { sources: ['github'], fetch: g, cles: {} })
    verifier('GitHub : limite sans jeton respectée jusqu’à la remise', depuis(c).length === 0 && r3.notes.some((n) => /GitHub : limite/.test(n)), r3.notes.join(' | '))

    const trois = { query: { search: [{ title: 'Un', snippet: 'bitcoin un' }, { title: 'Deux', snippet: 'bitcoin deux' }, { title: 'Trois', snippet: 'bitcoin trois' }] } }
    const w3 = fauxFetch([['fr.wikipedia.org', trois], ['en.wikipedia.org', REPONSES.wikiEn]])
    const e = journal.length
    await w.rechercher('bitcoin seconde langue', { sources: ['wikipedia-fr', 'wikipedia-en'], fetch: w3, cles: {} })
    verifier('Wikipédia : 3 résultats en français, pas de requête en anglais', depuis(e).length === 1 && depuis(e)[0].hote === 'fr.wikipedia.org', depuis(e).map((x) => x.hote).join(','))
    const w429 = fauxFetch([['fr.wikipedia.org', () => new Response('trop', { status: 429, headers: { 'retry-after': '1' } })], ['en.wikipedia.org', REPONSES.wikiEn], ['www.wikidata.org', REPONSES.wikidata]])
    const r4 = await w.rechercher('bitcoin 429', { sources: ['wikipedia-fr'], fetch: w429, cles: {} })
    verifier('Wikimedia 429 (Retry-After: 1) : message clair', r4.notes.some((n) => /Wikimedia \(Wikipédia et Wikidata\) demande de ralentir \(429\) : source mise de côté 1 s/.test(n)), r4.notes.join(' | '))
    const f = journal.length
    await w.rechercher('bitcoin apres 429', { sources: ['wikipedia-en', 'wikidata'], fetch: w429, cles: {} })
    verifier('Wikimedia 429 : Wikipédia en et Wikidata mis de côté aussi', depuis(f).length === 0)
    await sleep(1100)
    const g2 = journal.length
    await w.rechercher('bitcoin reprise', { sources: ['wikidata'], fetch: w429, cles: {} })
    verifier('Wikimedia : reprise après le délai demandé', depuis(g2).length === 1)
  }

  console.log('\n8. Aucune requête vers DuckDuckGo, seulement les hôtes prévus')
  {
    verifier(`${journal.length} requêtes simulées, toutes vers les hôtes prévus`, journal.every((x) => w.HOTES.has(x.hote)), [...new Set(journal.map((x) => x.hote))].join(', '))
    verifier('aucune vers DuckDuckGo', !journal.some((x) => /duckduckgo|ddg\./i.test(x.hote)))
    verifier('aucune adresse DuckDuckGo dans agent/web.ts', !/https?:\/\/[^\s'"`]*duckduckgo/i.test(readFileSync(path.join(RACINE, 'agent', 'web.ts'), 'utf8')))
    verifier('hôtes prévus : aucun DuckDuckGo', ![...w.HOTES].some((h) => /duckduckgo/i.test(h)))
  }

  await lecture()
}

// ---------- lecture d'une page

/** Faux transport : chaque appel est noté ; repondre(u, ip) rend {statut, entetes, corps}. */
function fauxTransport(repondre) {
  const appels = []
  const transport = async (u, ip, signal) => {
    appels.push({ url: u.href, ip: ip.address })
    const r = await repondre(u, ip, signal)
    let lu = false
    return {
      statut: r.statut ?? 200,
      texteStatut: r.texteStatut ?? '',
      entetes: r.entetes ?? { 'content-type': 'text/html; charset=utf-8' },
      lire: async (max) => {
        lu = true
        const corps = Buffer.isBuffer(r.corps) ? r.corps : Buffer.from(r.corps ?? '', 'utf8')
        return { corps: corps.subarray(0, max), tronquee: corps.length > max }
      },
      abandonner: () => {},
      get lu() {
        return lu
      },
    }
  }
  return { transport, appels }
}

const DNS = {
  'public.exemple.fr': [{ address: '93.184.215.14', family: 4 }],
  'autre.exemple.fr': [{ address: '2606:2800:21f:cb07:6820:80da:af6b:8b2c', family: 6 }],
  'interne.exemple.fr': [{ address: '10.0.0.7', family: 4 }],
  'mixte.exemple.fr': [{ address: '93.184.215.14', family: 4 }, { address: '127.0.0.1', family: 4 }],
  'v6prive.exemple.fr': [{ address: '::ffff:192.168.0.1', family: 6 }],
  'nat64.exemple.fr': [{ address: '64:ff9b::7f00:1', family: 6 }],
  'ula.exemple.fr': [{ address: 'fd00::1234', family: 6 }],
  'metadonnees.exemple.fr': [{ address: '169.254.169.254', family: 4 }],
}
const appelsDns = []
const fauxDns = async (h) => {
  appelsDns.push(h)
  if (!(h in DNS)) throw Object.assign(new Error(`getaddrinfo ENOTFOUND ${h}`), { code: 'ENOTFOUND' })
  return DNS[h]
}

const PAGE = `<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Titre de secours</title>
<meta property="og:title" content="L&#39;article &amp; son titre"><meta name="description" content="Résumé de la page">
<base href="https://exemple.fr/dossier/"><script>var secret = "NE PAS LIRE"</script><style>.x{color:red}</style></head>
<body><header class="site-header"><nav><a href="/">Accueil</a> <a href="/blog">Blog</a></nav></header>
<div class="cookie-banner">Nous utilisons des cookies NE PAS LIRE</div>
<main><article class="post"><h1>Le vrai titre</h1>
<p>Premier paragraphe, assez long pour compter, avec des virgules, des détails, et une <a href="page-liee.html" title="a > b">référence interne</a> utile au lecteur.</p>
<p>Deuxième paragraphe : l&eacute;t&eacute; &laquo;&nbsp;chaud&nbsp;&raquo;, encore du texte pour que le score soit net, vraiment, sans aucun doute.
<p>Troisième paragraphe sans balise de fin, comme dans beaucoup de pages anciennes, avec assez de mots pour compter.
<ul><li>Point un, important<li>Point deux</ul>
<pre>  code   indenté
    ligne 2</pre>
<table><tr><th>Ville<th>Habitants<tr><td>Mulhouse<td>105 000</table>
<p hidden>Paragraphe masqué NE PAS LIRE</p>
</article></main>
<aside class="sidebar"><a href="https://autre.fr/pub">Publicité NE PAS LIRE</a></aside>
<footer>Pied de page NE PAS LIRE <a href="mailto:x@y.z">écrire</a> <a href="javascript:void(0)">js</a> <a href="#haut">haut</a> <a href="https://exemple.fr/dossier/page-liee.html#section">doublon</a></footer>
<svg><text>NE PAS LIRE</text></svg><noscript>NE PAS LIRE</noscript><!-- commentaire NE PAS LIRE -->
</body></html>`

async function lecture() {
  console.log('\n9. Lecture d’une page : adresses locales et privées refusées, sans aucune connexion')
  const refusees = [
    'http://127.0.0.1/', 'http://127.1/', 'http://2130706433/', 'http://0x7f000001/', 'http://017700000001/', 'http://0.0.0.0/',
    'http://[::1]/', 'http://[::]/', 'http://[::ffff:127.0.0.1]/', 'http://[::ffff:a00:1]/', 'http://[64:ff9b::a9fe:a9fe]/',
    'http://[2002:c0a8:0101::1]/', 'http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]/', 'http://[fd12:3456::1]/', 'http://[fe80::1]/',
    'http://[ff02::1]/', 'http://[2001:db8::1]/', 'http://[::127.0.0.1]/', 'http://10.0.0.1/', 'http://172.16.5.4/', 'http://172.31.255.255/',
    'http://192.168.1.1/', 'http://169.254.169.254/latest/meta-data/', 'http://100.64.0.1/', 'http://198.18.0.1/', 'http://192.0.2.1/',
    'http://203.0.113.9/', 'http://224.0.0.1/', 'http://255.255.255.255/', 'http://localhost/', 'http://localhost./', 'http://LOCALHOST:3000/',
    'http://app.localhost/', 'http://nas/', 'http://imprimante.local/', 'http://routeur.lan/', 'http://intranet.corp/', 'http://service.internal/',
    'http://box.home.arpa/', 'http://1.0.0.127.in-addr.arpa/', 'http://exemple.onion/', 'file:///etc/passwd', 'ftp://exemple.fr/',
    'gopher://exemple.fr/', 'javascript:alert(1)', 'data:text/html,<b>x</b>', 'http://utilisateur:secret@exemple.fr/',
    'http://exemple.fr:22/', 'http://exemple.fr:25/', 'pas une url', '',
  ]
  {
    const { transport, appels } = fauxTransport(() => ({ corps: 'ne doit jamais être lu' }))
    const d = appelsDns.length
    const mauvaises = []
    for (const a of refusees) {
      const r = await w.lirePage(a, { transport, resoudre: fauxDns })
      if (r.ok || !['adresse', 'url'].includes(r.raison)) mauvaises.push(`${a} → ${r.ok ? 'lue' : r.raison}`)
    }
    verifier(`${refusees.length} adresses refusées (locales, privées, réservées, IPv4 cachées dans IPv6, noms locaux, protocoles, identifiants, ports réservés)`, mauvaises.length === 0, mauvaises.join(' ; '))
    verifier('aucune connexion ni résolution DNS pour elles', appels.length === 0 && appelsDns.length === d, `${appels.length} connexions, ${appelsDns.length - d} résolutions`)
    for (const ip of ['8.8.8.8', '1.1.1.1', '93.184.215.14', '2606:4700::1111', '2001:4860:4860::8888', '2a00:1450:4007:80e::200e', '2002:5db8:d70e::1']) verifier(`adresse publique acceptée : ${ip}`, !w.adresseInterdite(ip))
  }

  console.log('\n10. Résolution DNS : toutes les adresses doivent être publiques, connexion à l’adresse vérifiée')
  {
    const { transport, appels } = fauxTransport(() => ({ entetes: { 'content-type': 'text/plain' }, corps: 'Bonjour' }))
    for (const h of ['interne', 'mixte', 'v6prive', 'nat64', 'ula', 'metadonnees']) {
      const r = await w.lirePage(`https://${h}.exemple.fr/`, { transport, resoudre: fauxDns })
      verifier(`${h}.exemple.fr (${DNS[`${h}.exemple.fr`].map((x) => x.address).join(', ')}) : refusé`, !r.ok && r.raison === 'adresse', r.output)
    }
    verifier('aucune connexion vers ces noms', appels.length === 0)
    const inconnu = await w.lirePage('https://inconnu.exemple.fr/', { transport, resoudre: fauxDns })
    verifier('nom introuvable : message clair', !inconnu.ok && inconnu.raison === 'dns' && /introuvable/.test(inconnu.output))
    const r = await w.lirePage('https://public.exemple.fr/', { transport, resoudre: fauxDns })
    verifier('nom public : lu, connexion à l’adresse vérifiée', r.ok && r.texte === 'Bonjour' && appels[0]?.ip === '93.184.215.14', JSON.stringify(appels))
    let n = 0
    const rebind = async (h) => {
      n++
      return n === 1 ? [{ address: '93.184.215.14', family: 4 }] : [{ address: '127.0.0.1', family: 4 }]
    }
    const avant = appels.length
    await w.lirePage('https://rebind.exemple.fr/', { transport, resoudre: rebind })
    verifier('« DNS rebinding » : une seule résolution, la connexion part vers l’adresse vérifiée', n === 1 && appels[avant]?.ip === '93.184.215.14', `${n} résolutions, ${appels[avant]?.ip}`)
    const v6 = await w.lirePage('https://autre.exemple.fr/', { transport, resoudre: fauxDns })
    verifier('IPv6 publique acceptée', v6.ok)
  }

  console.log('\n11. Redirections : chacune revérifiée')
  {
    const cas = [
      ['http://127.0.0.1/admin', 'adresse'],
      ['http://interne.exemple.fr/', 'adresse'],
      ['https://[::1]:8443/', 'adresse'],
      ['http://169.254.169.254/latest/meta-data/', 'adresse'],
      ['http://localhost:5173/agent/token', 'adresse'],
      ['file:///etc/passwd', 'url'],
    ]
    for (const [cible, raison] of cas) {
      const { transport, appels } = fauxTransport((u) => (u.hostname === 'public.exemple.fr' ? { statut: 302, entetes: { location: cible } } : { corps: 'atteint' }))
      const r = await w.lirePage('https://public.exemple.fr/r', { transport, resoudre: fauxDns })
      verifier(`redirection vers ${cible} : refusée`, !r.ok && r.raison === raison && appels.length === 1, `${r.ok ? 'lue' : r.raison} ; ${appels.length} connexions`)
    }
    const { transport, appels } = fauxTransport((u) => (u.pathname === '/r' ? { statut: 301, entetes: { location: '/page2' } } : { entetes: { 'content-type': 'text/plain' }, corps: `page ${u.pathname}` }))
    const r = await w.lirePage('https://public.exemple.fr/r', { transport, resoudre: fauxDns })
    verifier('redirection relative suivie, adresse finale donnée', r.ok && r.url === 'https://public.exemple.fr/page2' && r.demandee === 'https://public.exemple.fr/r' && appels.length === 2)
    const boucle = fauxTransport((u) => ({ statut: 302, entetes: { location: `/r${Number(u.pathname.slice(2) || 0) + 1}` } }))
    const r2 = await w.lirePage('https://public.exemple.fr/r0', { transport: boucle.transport, resoudre: fauxDns })
    verifier('plus de 5 redirections : refusé', !r2.ok && r2.raison === 'redirections' && boucle.appels.length === 6, `${r2.raison} ${boucle.appels.length}`)
    const meta = fauxTransport(() => ({ corps: '<html><head><meta http-equiv="refresh" content="0; url=http://127.0.0.1/"></head><body></body></html>' }))
    const r3 = await w.lirePage('https://public.exemple.fr/', { transport: meta.transport, resoudre: fauxDns })
    verifier('<meta refresh> vers une adresse locale : refusé', !r3.ok && r3.raison === 'adresse' && meta.appels.length === 1)
  }

  console.log('\n12. Limites : 5 Mo, 15 s, HTML ou texte')
  {
    verifier('limites par défaut : 5 Mo, 15 s, 5 redirections', w.LIMITES.octets === 5 * 1024 * 1024 && w.LIMITES.delaiMs === 15_000 && w.LIMITES.redirections === 5)
    let lu = false
    const gros = async () => ({ statut: 200, texteStatut: 'OK', entetes: { 'content-type': 'text/html', 'content-length': String(6 * 1024 * 1024) }, lire: async () => ((lu = true), { corps: Buffer.alloc(0), tronquee: false }), abandonner: () => {} })
    const r = await w.lirePage('https://public.exemple.fr/', { transport: gros, resoudre: fauxDns })
    verifier('Content-Length de 6 Mo : refusé sans lire le corps', !r.ok && r.raison === 'taille' && !lu, r.output)
    const long = fauxTransport(() => ({ entetes: { 'content-type': 'text/plain' }, corps: Buffer.alloc(6 * 1024 * 1024, 'a') }))
    const r2 = await w.lirePage('https://public.exemple.fr/', { transport: long.transport, resoudre: fauxDns })
    verifier('flux de 6 Mo sans longueur annoncée : coupé à 5 Mo', r2.ok && r2.tronquee && r2.octets === 5 * 1024 * 1024 && /coupée à 5 Mo/.test(r2.output))
    for (const type of ['application/pdf', 'image/png', 'application/octet-stream', 'video/mp4', 'application/zip']) {
      const t = fauxTransport(() => ({ entetes: { 'content-type': type }, corps: 'x' }))
      const x = await w.lirePage('https://public.exemple.fr/f', { transport: t.transport, resoudre: fauxDns })
      verifier(`${type} : refusé`, !x.ok && x.raison === 'type')
    }
    const bin = fauxTransport(() => ({ entetes: {}, corps: Buffer.from([0x50, 0x4b, 0x03, 0x04, 0, 0, 0, 1]) }))
    const r3 = await w.lirePage('https://public.exemple.fr/f', { transport: bin.transport, resoudre: fauxDns })
    verifier('sans type annoncé, contenu binaire : refusé', !r3.ok && r3.raison === 'type')
    const json = fauxTransport(() => ({ entetes: { 'content-type': 'application/json' }, corps: '{"a":1}' }))
    verifier('JSON lu comme du texte', (await w.lirePage('https://public.exemple.fr/a.json', { transport: json.transport, resoudre: fauxDns })).texte === '{"a":1}')
    const muet = async () => new Promise(() => {})
    const t = Date.now()
    const r4 = await w.lirePage('https://public.exemple.fr/', { transport: muet, resoudre: fauxDns, delaiMs: 300 })
    verifier('page muette : abandon au délai, message clair', !r4.ok && r4.raison === 'delai' && Date.now() - t < 1500, `${r4.raison} ${Date.now() - t} ms`)
    const ctl = new AbortController()
    setTimeout(() => ctl.abort(), 100)
    const r5 = await w.lirePage('https://public.exemple.fr/', { transport: muet, resoudre: fauxDns, signal: ctl.signal })
    verifier('lecture annulée par l’interface', !r5.ok && r5.output === 'Lecture annulée.')
    const e404 = fauxTransport(() => ({ statut: 404, texteStatut: 'Not Found', corps: '' }))
    const r6 = await w.lirePage('https://public.exemple.fr/x', { transport: e404.transport, resoudre: fauxDns })
    verifier('404 : « La page a répondu 404 Not Found. »', !r6.ok && r6.raison === 'statut' && r6.output === 'La page a répondu 404 Not Found.')
  }

  console.log('\n13. Protections anti-robots : rapportées, jamais contournées')
  {
    const cf = fauxTransport(() => ({ statut: 403, entetes: { 'content-type': 'text/html', server: 'cloudflare' }, corps: '<title>Just a moment...</title>' }))
    const r = await w.lirePage('https://public.exemple.fr/', { transport: cf.transport, resoudre: fauxDns })
    verifier('403 de Cloudflare : refus clair, une seule tentative', !r.ok && r.raison === 'robots' && /ne contourne pas/.test(r.output) && cf.appels.length === 1)
    const defi = fauxTransport(() => ({ statut: 200, entetes: { 'content-type': 'text/html', 'cf-mitigated': 'challenge' }, corps: '' }))
    verifier('en-tête cf-mitigated: challenge : refus clair', (await w.lirePage('https://public.exemple.fr/', { transport: defi.transport, resoudre: fauxDns })).raison === 'robots')
    const titre = fauxTransport(() => ({ corps: '<html><head><title>Just a moment...</title></head><body>Checking your browser</body></html>' }))
    verifier('page « Just a moment... » : refus clair', (await w.lirePage('https://public.exemple.fr/', { transport: titre.transport, resoudre: fauxDns })).raison === 'robots')
  }

  console.log('\n14. Extraction : titre, texte principal, liens')
  {
    const x = w.extraire(PAGE, 'https://exemple.fr/dossier/article.html')
    verifier('titre (og:title, entités décodées)', x.titre === "L'article & son titre", x.titre)
    verifier('description et langue', x.description === 'Résumé de la page' && x.langue === 'fr')
    verifier('texte principal : les paragraphes de l’article', x.texte.includes('Premier paragraphe, assez long') && x.texte.includes('Troisième paragraphe sans balise de fin'), x.texte)
    verifier('entités et espaces insécables', x.texte.includes('lété « chaud »'), x.texte.slice(0, 400))
    verifier('titre de section, liste, tableau', x.texte.includes('# Le vrai titre') && x.texte.includes('- Point un, important') && x.texte.includes('- Point deux') && x.texte.includes('Ville | Habitants') && x.texte.includes('Mulhouse | 105 000'), x.texte)
    verifier('<pre> garde ses espaces', x.texte.includes('  code   indenté\n    ligne 2'), JSON.stringify(x.texte.slice(x.texte.indexOf('code') - 4, x.texte.indexOf('code') + 30)))
    verifier('ni menus, ni bandeau, ni barre latérale, ni pied de page, ni script, ni masqué', !x.texte.includes('NE PAS LIRE') && !x.texte.includes('Accueil') && !x.texte.includes('secret'), x.texte)
    verifier('attribut avec « > » : pas de fuite dans le texte', !x.texte.includes('a > b') && x.texte.includes('référence interne utile'))
    const urls = x.liens.map((l) => l.url)
    verifier('liens absolus (base href), ceux de l’article d’abord', urls[0] === 'https://exemple.fr/dossier/page-liee.html' && x.liens[0].texte === 'référence interne', JSON.stringify(x.liens.slice(0, 2)))
    verifier('liens du reste de la page aussi', urls.includes('https://exemple.fr/') && urls.includes('https://exemple.fr/blog') && urls.includes('https://autre.fr/pub'), urls.join(' '))
    verifier('ni mailto, ni javascript, ni ancre, ni doublon', !urls.some((u) => /^(mailto|javascript)/.test(u) || u.includes('#')) && urls.filter((u) => u === 'https://exemple.fr/dossier/page-liee.html').length === 1)
    const page = await w.lirePage('https://public.exemple.fr/article', { transport: fauxTransport(() => ({ corps: PAGE })).transport, resoudre: fauxDns })
    verifier('lirePage : texte pour le modèle (titre, adresse, texte, liens)', page.ok && page.output.startsWith("L'article & son titre\nhttps://public.exemple.fr/article\n\n") && /Liens de ce passage \(\d+\) :\n- référence interne : https:\/\/exemple\.fr\/dossier\/page-liee\.html/.test(page.output), page.output?.slice(0, 300))

    const refs = Array.from({ length: 60 }, (_, i) => `<li id="cite_note-${i}">Insee, « Populations légales », ${2000 + i}, p. ${i}, consulté le 1er janvier, en ligne, archivé.</li>`).join('')
    const wiki = `<html><body><div id="content"><h1>Mulhouse</h1><div class="mw-parser-output"><div class="bandeau-portail">Portail de l'Alsace</div>
<p>Mulhouse est une commune française<sup class="reference"><a href="#cite_note-1">[1]</a></sup> située dans la collectivité européenne d'Alsace<span class="mw-editsection">[modifier]</span>, au sud de la plaine.</p>
<p>Avec 108 000 habitants, c'est la deuxième ville d'Alsace, après Strasbourg, et la première du Haut-Rhin, devant Colmar.</p>
<p>La ville est connue pour ses musées techniques, dont la Cité de l'automobile et la Cité du train, les plus grands d'Europe.</p>
<h2>Notes et références</h2><div class="reflist"><ol class="references">${refs}</ol></div></div></div></body></html>`
    const json = JSON.stringify({ parts: Array.from({ length: 400 }, (_, i) => ({ template: { wt: `[[Fichier:carte${i}.png|600px]] a > b` } })) }).replace(/"/g, '&quot;')
    const wiki2 = wiki.replace('<p>Avec', `<figure typeof="mw:Transclusion" data-mw="${json}"><span>Carte</span></figure><p>Avec`)
    const wx2 = w.extraire(wiki2, 'https://fr.wikipedia.org/wiki/Mulhouse')
    verifier(`attribut de ${Math.round(json.length / 1024)} Ko avec des « > » : pas de fuite dans le texte`, !wx2.texte.includes('Fichier:') && !wx2.texte.includes('template') && wx2.texte.includes('deuxième ville d'), wx2.texte.slice(0, 200))
    const wx = w.extraire(wiki, 'https://fr.wikipedia.org/wiki/Mulhouse')
    verifier('page de type Wikipédia : l’article, pas la liste des références', wx.texte.startsWith('# Mulhouse') || (wx.texte.includes('Mulhouse est une commune française') && wx.texte.includes('Cité du train')), wx.texte.slice(0, 200))
    verifier('ni références, ni appels de note, ni bandeau, ni lien « modifier »', !wx.texte.includes('Populations légales') && !wx.texte.includes('[1]') && !wx.texte.includes('Portail de l') && !wx.texte.includes('[modifier]'), wx.texte.slice(0, 300))

    const cp1252 = Buffer.concat([Buffer.from('<html><body><p>Un caf'), Buffer.from([0xe9]), Buffer.from(' cr'), Buffer.from([0xe8]), Buffer.from('me, servi au comptoir, avec un croissant et le journal du matin.</p></body></html>')])
    const r1 = await w.lirePage('https://public.exemple.fr/', { transport: fauxTransport(() => ({ entetes: { 'content-type': 'text/html; charset=windows-1252' }, corps: cp1252 })).transport, resoudre: fauxDns })
    verifier('encodage annoncé (windows-1252)', r1.ok && r1.texte.includes('Un café crème'), r1.texte)
    const meta = Buffer.concat([Buffer.from('<html><head><meta charset="iso-8859-1"></head><body><p>Un caf'), Buffer.from([0xe9]), Buffer.from(' noir, servi au comptoir, avec un croissant et le journal.</p></body></html>')])
    const r2 = await w.lirePage('https://public.exemple.fr/', { transport: fauxTransport(() => ({ entetes: { 'content-type': 'text/html' }, corps: meta })).transport, resoudre: fauxDns })
    verifier('encodage lu dans <meta charset>', r2.ok && r2.texte.includes('Un café noir'), r2.texte)
    const vide = await w.lirePage('https://public.exemple.fr/', { transport: fauxTransport(() => ({ corps: '<html><head><title>Appli</title><meta name="description" content="Une appli web"></head><body><div id="root"></div><script>app()</script></body></html>' })).transport, resoudre: fauxDns })
    verifier('page construite par JavaScript : description, et on le dit', vide.ok && vide.output.includes('Une appli web') && vide.output.includes("que Lumen n'exécute pas"))

    let profond = ''
    for (let i = 0; i < 5000; i++) profond += '<div><span>'
    profond += '<p>Texte tout au fond, bien caché, mais lisible quand même par un lecteur patient.</p>'
    const t = Date.now()
    const y = w.extraire(profond, 'https://exemple.fr/')
    const dureeProfond = Date.now() - t
    verifier('HTML cassé (5 000 niveaux jamais fermés) : pas de plantage', y.texte.includes('Texte tout au fond'), y.texte.slice(0, 100))
    const enorme = `<html><body><nav>${'<a href="/x">menu</a>'.repeat(2000)}</nav><article>${'<p>Un paragraphe de contenu, avec des virgules, pour remplir la page de texte utile.</p>'.repeat(30000)}</article></body></html>`
    const t2 = Date.now()
    const z = w.extraire(enorme, 'https://exemple.fr/')
    verifier(`page de ${(enorme.length / 1048576).toFixed(1)} Mo extraite en ${((Date.now() - t2) / 1000).toFixed(1)} s (moins de 5 s)`, Date.now() - t2 < 5000 && z.texte.length > 1_000_000 && !z.texte.includes('menu'))
    verifier(`HTML profond analysé en ${dureeProfond} ms (moins de 2 s)`, dureeProfond < 2000)
    const mal = w.extraire('<p>a < b et 3 > 2, <b>gras</i> fin & suite &amp; fin; &copy 2026 <unknown attr=1>x</unknown></p>', 'https://e.fr/')
    verifier('texte avec < et > nus, balises mal fermées, entités sans point-virgule', mal.texte.includes('a < b et 3 > 2') && mal.texte.includes('& suite & fin;') && mal.texte.includes('&copy 2026'), mal.texte)
  }

  console.log('\n15. Le vrai transport : adresse épinglée, décompression, limite après décompression')
  {
    const recu = []
    const serveur = http.createServer((req, res) => {
      recu.push({ url: req.url, host: req.headers.host, ae: req.headers['accept-encoding'], ua: req.headers['user-agent'] })
      if (req.url === '/gzip') {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'content-encoding': 'gzip' })
        return res.end(zlib.gzipSync('<html><body><article><p>Bonjour depuis un serveur compressé, avec assez de mots pour être du contenu.</p></article></body></html>'))
      }
      if (req.url === '/br') {
        res.writeHead(200, { 'content-type': 'text/plain', 'content-encoding': 'br' })
        return res.end(zlib.brotliCompressSync('texte brotli'))
      }
      if (req.url === '/bombe') {
        res.writeHead(200, { 'content-type': 'text/plain', 'content-encoding': 'gzip' })
        return res.end(zlib.gzipSync(Buffer.alloc(20 * 1024 * 1024, 'a')))
      }
      if (req.url === '/muet') return // jamais de réponse
      res.writeHead(200, { 'content-type': 'text/plain' })
      res.end('ouvert')
    })
    await new Promise((r) => serveur.listen(0, '127.0.0.1', r))
    const port = serveur.address().port
    try {
      const ip = { address: '127.0.0.1', family: 4 }
      const r = await w.transportEpingle(new URL(`http://site-inexistant.exemple.fr:${port}/gzip`), ip, AbortSignal.timeout(5000))
      const { corps } = await r.lire(w.LIMITES.octets)
      verifier('connexion à l’adresse épinglée, sans résoudre le nom (introuvable dans le DNS)', r.statut === 200 && recu[0]?.host === `site-inexistant.exemple.fr:${port}`, JSON.stringify(recu[0]))
      verifier('gzip décompressé', corps.toString().includes('Bonjour depuis un serveur compressé'))
      verifier('en-têtes envoyés : User-Agent générique, Accept-Encoding', recu[0]?.ua === 'Lumen/1.0 (assistant local)' && /gzip/.test(recu[0]?.ae ?? ''))
      const b = await w.transportEpingle(new URL(`http://x.exemple.fr:${port}/br`), ip, AbortSignal.timeout(5000))
      verifier('brotli décompressé', (await b.lire(1000)).corps.toString() === 'texte brotli')
      const bombe = await w.transportEpingle(new URL(`http://x.exemple.fr:${port}/bombe`), ip, AbortSignal.timeout(10000))
      const lu = await bombe.lire(w.LIMITES.octets)
      verifier('« bombe » gzip (20 Mo une fois décompressée) : coupée à 5 Mo', lu.tronquee && lu.corps.length === w.LIMITES.octets, `${lu.corps.length}`)
      const t = Date.now()
      const muet = await w.transportEpingle(new URL(`http://x.exemple.fr:${port}/muet`), ip, AbortSignal.timeout(300)).then(() => 'répondu', (e) => e.name)
      verifier('serveur muet : coupé au délai', muet !== 'répondu' && Date.now() - t < 2000, muet)
      const avant = recu.length
      for (const a of [`http://127.0.0.1:${port}/`, `http://localhost:${port}/`, `http://[::ffff:127.0.0.1]:${port}/`, `http://2130706433:${port}/`]) {
        const x = await w.lirePage(a)
        verifier(`vrai chemin (vrai DNS, vrai transport) : ${a} refusé`, !x.ok && x.raison === 'adresse', x.output)
      }
      verifier('et le serveur local n’a reçu aucune requête', recu.length === avant)
    } finally {
      serveur.close()
    }
  }

  console.log('\n16. Routes du pont (routeWeb)')
  {
    const dir = nouvelEtat()
    const send = (res, status, data) => {
      res.statusCode = status
      res.setHeader('Content-Type', 'application/json; charset=utf-8')
      res.end(JSON.stringify(data))
    }
    const readBody = (req) =>
      new Promise((resolve, reject) => {
        const c = []
        req.on('data', (d) => c.push(d))
        req.on('end', () => {
          try {
            resolve(JSON.parse(Buffer.concat(c).toString('utf8') || '{}'))
          } catch (e) {
            reject(e)
          }
        })
      })
    const serveur = http.createServer((req, res) => void w.routeWeb(req, res, send, readBody))
    await new Promise((r) => serveur.listen(0, '127.0.0.1', r))
    const base = `http://127.0.0.1:${serveur.address().port}`
    const appel = (chemin, corps) =>
      vraiFetch(base + chemin, corps === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corps) }).then(async (r) => ({ statut: r.status, corps: await r.json(), texte: '' }))
    try {
      const f = await appel('/agent/web/fetch', { url: 'http://192.168.1.1/' })
      verifier('POST /agent/web/fetch : adresse privée refusée', f.statut === 200 && f.corps.ok === false && f.corps.raison === 'adresse')
      const s = await appel('/agent/web/search', { query: '' })
      verifier('POST /agent/web/search : question vide refusée', s.statut === 200 && s.corps.ok === false && /query/.test(s.corps.output))
      const g = await appel('/agent/web/reglages')
      verifier('GET /agent/web/reglages : aucune clé, Mwmbl 0 sur 1 000', g.corps.cles.brave === false && g.corps.cles.marginalia === false && g.corps.mwmbl.limite === 1000 && g.corps.mwmbl.utilisees === 0, JSON.stringify(g.corps))
      const p = await appel('/agent/web/reglages', { cles: { brave: 'cle-brave-de-test-123', mwmbl: 'cle-mwmbl-de-test-456' } })
      verifier('POST /agent/web/reglages : clés enregistrées, jamais renvoyées', p.corps.cles.brave === true && p.corps.mwmbl.limite === 2000 && !JSON.stringify(p.corps).includes('cle-brave-de-test'), JSON.stringify(p.corps))
      const fichier = path.join(dir, 'web.json')
      verifier('clés gardées dans web.json (0600)', readFileSync(fichier, 'utf8').includes('cle-brave-de-test-123') && (process.platform === 'win32' || (statSync(fichier).mode & 0o777) === 0o600))
      const mauvaise = await appel('/agent/web/reglages', { cles: { brave: 'a b\nX-Injecte: 1' } })
      verifier('clé avec espace ou saut de ligne : 400', mauvaise.statut === 400)
      const retrait = await appel('/agent/web/reglages', { cles: { brave: null } })
      verifier('clé retirée avec null', retrait.corps.cles.brave === false && retrait.corps.cles.mwmbl === true)
      const inconnue = await appel('/agent/web/rien')
      verifier('route inconnue : 404', inconnue.statut === 404)
    } finally {
      serveur.close()
    }
  }

  await passages()
}

// ---------- ce que lit le modèle : texte utile, blocs de code, passages, liens

/** Page de documentation longue : sections, paragraphes, blocs de code (dont un plus long que la limite d'un passage). */
function docLongue({ sections = 12, grosCode = 0 } = {}) {
  const para = (s, k) => `<p>Section ${s}, paragraphe ${k} : la commande se règle avec ses paramètres, et chaque paramètre a un rôle précis, une valeur par défaut et des exemples d’usage dans le reste de la page.</p>`
  let corps = ''
  for (let s = 1; s <= sections; s++) {
    corps += `<h2>Partie ${s}</h2>${para(s, 1)}${para(s, 2)}`
    corps += `<div class="highlight-python3"><div class="highlight"><pre>def partie_${s}():\n\n\n    return ${s}  # deux lignes vides gardées</pre></div></div>`
    corps += `<h3>Détail ${s}</h3>${para(s, 3)}<p>Voir <a class="reference internal" href="api.html#partie${s}"><code class="xref"><span class="pre">Partie${s}</span></code></a> pour la suite.</p>`
    if (s === 4 && grosCode) corps += `<pre class="language-js">${Array.from({ length: grosCode }, (_, i) => `const ligne${i} = ${i} // commentaire assez long pour remplir`).join('\n')}</pre>`
  }
  return `<html><head><title>Doc</title></head><body><header><nav><a href="/">Accueil</a> <a href="/api">API</a></nav></header>
<div class="sidebar"><a href="/autre">Autre page du menu</a></div><main><article><h1>Doc</h1>${corps}</article></main>
<footer><a href="/mentions">Mentions légales</a></footer></body></html>`
}

/** Toute la page, passage après passage (comme le modèle avec start) : sorties et passages. */
function parcourir(p) {
  const sorties = []
  let start = 0
  for (let k = 0; k < 60; k++) {
    const r = w.pageEnTexte(p, start)
    sorties.push({ start, ...r, x: w.passage(p.texte, start) })
    if (r.suite === null || r.suite <= start) break
    start = r.suite
  }
  return sorties
}
const pageDe = (html, url = 'https://doc.exemple.fr/guide.html') => {
  const x = w.extraire(html, url)
  return { url, demandee: url, titre: x.titre, description: x.description, langue: x.langue, texte: x.texte, liens: x.liens, type: 'text/html', octets: html.length, tronquee: false }
}
const fencesEquilibrees = (s) => (s.match(/^`{3,}/gm) ?? []).length % 2 === 0

async function passages() {
  console.log('\n17. Texte utile : renvois Sphinx, blocs de code entre ```, étiquettes de langage, zones des liens')
  {
    const sphinx = w.extraire('<main><p>Une commande a toujours au moins un paramètre, ctx, qui est le <a class="reference internal" href="api.html#ctx"><code class="xref py"><span class="pre">Context</span></code></a> de l’appel, et se déclare avec <a class="reference internal" href="api.html#cmd"><code><span class="pre">Bot.command()</span></code></a> comme décorateur.</p><div class="table-wrapper"><table><tbody><tr><td><p>Classe</p></td><td><p>Convertisseur</p></td></tr>' +
        ['Member', 'User', 'Role'].map((c) => `<tr><td><p><a class="reference internal" href="a.html#${c}"><code>${c}</code></a></p></td><td><p><a class="reference internal" href="b.html#${c}"><code>${c}Converter</code></a></p></td></tr>`).join('') +
        '</tbody></table></div></main>', 'https://d.exemple.fr/')
    verifier('renvois de Sphinx (<a class="reference internal">) gardés dans le texte', sphinx.texte.includes('qui est le Context de l’appel') && sphinx.texte.includes('avec Bot.command() comme'), sphinx.texte)
    verifier('tableau fait de renvois (Sphinx, <td><p>) : gardé, une ligne par rangée', sphinx.texte.includes('Classe | Convertisseur\nMember | MemberConverter\nUser | UserConverter\nRole | RoleConverter'), JSON.stringify(sphinx.texte))
    const code = w.extraire('<article><p>Un exemple de code assez long pour être le contenu principal, avec des virgules, des mots, et encore des mots.</p><div class="highlight-python3 notranslate"><div class="highlight"><pre>def f():\n\n\n    return 1</pre></div></div><div class="code-example"><div class="example-header"><span>js</span></div><pre class="brush: js notranslate">const a = 1;</pre></div><pre>md = """\n```\nbloc\n```\n"""</pre></article>', 'https://d.exemple.fr/')
    verifier('bloc de code entre ``` avec son langage (Sphinx), lignes vides gardées', code.texte.includes('```python3\ndef f():\n\n\n    return 1\n```'), JSON.stringify(code.texte))
    verifier('étiquette « js » affichée avant le bloc (MDN) : sur la ligne ``` seulement', code.texte.includes('```js\nconst a = 1;\n```') && !/(^|\n)js\n/.test(code.texte), JSON.stringify(code.texte))
    verifier('code qui contient ``` : clôture plus longue', code.texte.includes('````\nmd = """\n```\nbloc\n```\n"""\n````'), JSON.stringify(code.texte))
    const x = w.extraire(PAGE, 'https://exemple.fr/dossier/article.html')
    const zone = (u) => x.liens.find((l) => l.url === u)?.zone
    verifier('zones des liens : texte principal, menus (nav, barre latérale, pied de page)', zone('https://exemple.fr/dossier/page-liee.html') === 'contenu' && zone('https://exemple.fr/') === 'menu' && zone('https://autre.fr/pub') === 'menu', JSON.stringify(x.liens))
    verifier('ordre des liens : texte principal, puis reste de la page, puis menus', x.liens.findIndex((l) => l.zone === 'menu') > x.liens.findIndex((l) => l.zone === 'contenu') && !x.liens.some((l, i) => i > 0 && l.zone === 'contenu' && x.liens[i - 1].zone !== 'contenu'))
  }

  console.log('\n18. Passages pour le modèle (start), sections suivantes, liens du passage, interface complète')
  {
    const p = pageDe(docLongue({ sections: 20 }))
    const tout = parcourir(p)
    const premier = tout[0]
    verifier(`page longue (${p.texte.length} car.) : lue en ${tout.length} passages`, p.texte.length > 9000 && tout.length >= 2, String(p.texte.length))
    verifier('premier passage : ≈ 6 000 caractères de texte au plus', premier.x.fin - premier.x.debut <= w.LIMITES.sortie, `${premier.x.fin - premier.x.debut}`)
    verifier('fin du passage : start de la suite, avec la même adresse', new RegExp(`Suite : web_fetch avec la même adresse et start=${premier.suite}\\.`).test(premier.output), premier.output.slice(-400))
    const sections = /Sections suivantes : (.+)\]$/.exec(premier.output)?.[1] ?? ''
    const m = /« Partie (\d+) » \(start=(\d+)\)/.exec(sections)
    verifier('sections suivantes avec leur start (titres « ## » d’abord)', !!m && p.texte.slice(Number(m[2])).startsWith(`## Partie ${m[1]}`) && !sections.includes('Détail'), sections.slice(0, 300))
    const couvert = tout.map((s) => p.texte.slice(s.x.debut, s.x.fin)).join('\n\n')
    verifier('tous les passages ensemble : tout le texte, sans trou ni doublon', couvert.replace(/\s+/g, '') === p.texte.replace(/\s+/g, ''))
    verifier('aucun passage ne coupe un bloc de code (``` équilibrés)', tout.every((s) => fencesEquilibrees(s.output)))
    verifier('aucun passage ne finit sur un titre seul', tout.every((s) => s.suite === null || !/\n#{1,6} [^\n]+$/.test(p.texte.slice(s.x.debut, s.x.fin))))
    const suite = tout[1]
    verifier('passage suivant : « Suite de la page, à partir du caractère … »', suite.output.includes(`[Suite de la page, à partir du caractère ${suite.x.debut} sur ${p.texte.length}.]`))
    verifier('dernier passage : « Fin de la page », sans start', tout.at(-1).suite === null && tout.at(-1).output.endsWith('[Fin de la page.]'))
    verifier('start au-delà du texte : dit clairement', w.pageEnTexte(p, p.texte.length + 50).output.includes('Rien après le caractère'))
    verifier('ni menus, ni pied de page dans le texte', !/Accueil|Mentions légales|Autre page du menu/.test(p.texte))

    const liensPremier = premier.output.split('Liens de ce passage')[1] ?? ''
    verifier('liens du passage : ceux du texte lu (renvois Sphinx), pas les menus', /Partie1 : https:\/\/doc\.exemple\.fr\/api\.html/.test(liensPremier) && !/Accueil|Mentions|Autre page/.test(premier.output), liensPremier.slice(0, 300))
    verifier('liens du passage : pas ceux des passages suivants', !liensPremier.includes(`Partie${m?.[1] ?? 99} :`) || Number(m?.[2]) < premier.x.fin, liensPremier)
    verifier('interface : texte entier et tous les liens (menus compris)', premier.complet.includes(p.texte.slice(-200)) && premier.complet.includes('Mentions légales') && premier.complet.includes(`Liens (${p.liens.length} sur ${p.liens.length})`))

    // Bloc de code plus long qu'un passage : gardé entier jusqu'à 12 000 caractères
    const q = pageDe(docLongue({ sections: 8, grosCode: 120 }))
    const gros = q.texte.indexOf('```js')
    const tq = parcourir(q)
    const avecGros = tq.find((s) => s.x.debut <= gros && s.x.fin > gros)
    verifier(`bloc de code de ${q.texte.indexOf('```', gros + 5) - gros} car. (plus long qu’un passage) : gardé entier`, !!avecGros && p.texte !== q.texte && /```js\n[\s\S]*ligne119[^\n]*\n```/.test(avecGros.output) && fencesEquilibrees(avecGros.output))
    // Plus de 12 000 caractères : coupé à une fin de ligne, clôturé, et rouvert au passage suivant
    const r = pageDe(docLongue({ sections: 6, grosCode: 400 }))
    const tr = parcourir(r)
    const coupe = tr.find((s) => s.x.fermer)
    const reprise = coupe && tr[tr.indexOf(coupe) + 1]
    verifier('bloc de code énorme : coupé à une fin de ligne et clôturé (```)', !!coupe && coupe.output.includes('```js') && fencesEquilibrees(coupe.output) && /commentaire assez long pour remplir\n```/.test(coupe.output), coupe?.output.slice(-300))
    verifier('… et rouvert au passage suivant (```js)', !!reprise && reprise.output.includes('[Suite de la page') && /\]\n\n```js\nconst ligne\d+/.test(reprise.output) && fencesEquilibrees(reprise.output), reprise?.output.slice(0, 300))
    verifier('… sans rien perdre', tr.map((s) => r.texte.slice(s.x.debut, s.x.fin)).join('\n').replace(/\s+/g, '') === r.texte.replace(/\s+/g, ''))

    // Fichier texte d'un seul bloc (pas de ligne vide) : coupé à une fin de ligne
    const lignes = Array.from({ length: 600 }, (_, i) => `ligne ${i} du fichier texte, sans ligne vide entre elles`).join('\n')
    const t = { url: 'https://t.exemple.fr/a.txt', demandee: 'https://t.exemple.fr/a.txt', titre: '', description: '', langue: '', texte: lignes, liens: [], type: 'text/plain', octets: lignes.length, tronquee: false }
    const tt = parcourir(t)
    verifier(`fichier texte d’un seul bloc (${lignes.length} car.) : passages coupés aux fins de ligne`, tt.length > 3 && tt.every((s) => s.suite === null || /sans ligne vide entre elles$/.test(t.texte.slice(s.x.debut, s.x.fin))) && tt.map((s) => t.texte.slice(s.x.debut, s.x.fin)).join('\n') === lignes)
    // Il reste à peine plus qu'un passage : tout d'un coup
    const court = pageDe(docLongue({ sections: 10 }))
    verifier(`page de ${court.texte.length} car. (moins de 8 000) : un seul passage, sans renvoi`, court.texte.length > w.LIMITES.sortie && court.texte.length <= w.LIMITES.sortie * 4 / 3 && parcourir(court).length === 1 && !w.pageEnTexte(court, 0).output.includes('start='), String(court.texte.length))

    // Sans start (appli du téléphone, agent/distant.ts) : un seul passage de 12 000 caractères, sans renvoi vers web_fetch
    const d = w.pageEnTexte(pageDe(docLongue({ sections: 30 })))
    verifier('sans start : 12 000 caractères d’un bloc, sans renvoi vers web_fetch', !d.output.includes('web_fetch') && d.output.includes('(Texte coupé ici :') && fencesEquilibrees(d.output) && d.output.length > 10_000, d.output.slice(-200))

    // Liens donnés au modèle
    const longue = 'https://l.exemple.fr/?' + 'x'.repeat(400)
    const html = `<main><article><p>Lisez <a href="https://a.exemple.fr/guide">le guide complet</a>, le <a href="${longue}">rapport détaillé</a> et <a href="https://b.exemple.fr/"><img src="logo.png"></a> la page https://c.exemple.fr/doc indiquée par <a href="https://c.exemple.fr/doc">https://c.exemple.fr/doc</a>, avec des mots, des virgules, encore des mots pour faire un vrai paragraphe de contenu.</p><p>Un autre paragraphe, assez long lui aussi, pour que ce bloc soit bien le texte principal de la page, avec des virgules.</p><p>Encore un, pour la forme, avec quelques mots de plus, et une <a href="https://d.exemple.fr/map">Map</a> mentionnée.</p></article></main><nav><a href="https://e.exemple.fr/">le guide complet du menu</a></nav>`
    const lp = pageDe(html, 'https://z.exemple.fr/')
    const o = w.pageEnTexte(lp, 0).output
    verifier('lien du texte : « texte : adresse »', o.includes('- le guide complet : https://a.exemple.fr/guide'))
    verifier('adresse de plus de 300 caractères : pas pour le modèle (l’interface la garde)', !o.includes(longue) && w.pageEnTexte(lp, 0).complet.includes(longue))
    verifier('lien sans texte (image) : pas pour le modèle', !o.includes('https://b.exemple.fr/'))
    verifier('texte = adresse : écrite une fois', o.includes('\n- https://c.exemple.fr/doc') && !o.includes('https://c.exemple.fr/doc : https://c.exemple.fr/doc'))
    verifier('lien de menu : pas pour le modèle', !o.includes('https://e.exemple.fr/'))
    const mots = pageDe(`<main><article><p>Utilisez flatMap() pour aplatir le résultat, avec des virgules, des mots, et encore des mots pour faire un paragraphe.</p>${'<p>Le reste du texte, assez long, avec des virgules, pour que ce soit le contenu principal de la page.</p>'.repeat(6)}<p>Voir <a href="https://m.exemple.fr/flat">flatMap()</a> ici.</p></article><aside><a href="https://m.exemple.fr/map">Map</a></aside></main>`, 'https://m.exemple.fr/')
    verifier('texte du lien cherché en mots entiers (« Map » n’est pas dans « flatMap() »)', !w.pageEnTexte({ ...mots, liens: [...mots.liens, { url: 'https://m.exemple.fr/map2', texte: 'Map', zone: 'contenu' }] }, 0).output.includes('map2'))
    // Page presque sans texte (accueil, liste) : les autres liens aussi, les menus seulement si le texte est quasi vide
    const accueil = pageDe(`<main><h1>Accueil</h1><p>Bienvenue sur le site d’information de la ville : les dernières nouvelles, les rendez-vous de la semaine, les travaux en cours, les horaires des services et des équipements, et les démarches en ligne.</p><p>Retrouvez ci-dessous les articles récents, classés du plus récent au plus ancien, avec leur date et leur rubrique.</p></main><div class="liste">${Array.from({ length: 30 }, (_, i) => `<div class="carte"><a href="https://s.exemple.fr/article-${i}">Article numéro ${i}</a></div>`).join('')}</div><nav><a href="https://s.exemple.fr/menu">Menu du site</a></nav>`, 'https://s.exemple.fr/')
    const oa = w.pageEnTexte(accueil, 0).output
    verifier(`page presque sans texte (${accueil.texte.length} car.) : 20 liens de la page, pas le menu`, accueil.texte.length >= 200 && accueil.texte.length < 500 && (oa.match(/\n- /g) ?? []).length === 20 && oa.includes('Article numéro 0') && !oa.includes('Menu du site'), oa.slice(-400))
    const vide = pageDe(`<main><h1>Accueil</h1></main><div class="liste">${Array.from({ length: 3 }, (_, i) => `<div class="carte"><a href="https://s.exemple.fr/article-${i}">Article numéro ${i}</a></div>`).join('')}</div><nav><a href="https://s.exemple.fr/menu">Menu du site</a></nav>`, 'https://s.exemple.fr/')
    verifier(`page quasi vide (${vide.texte.length} car.) : les liens du menu aussi`, w.pageEnTexte(vide, 0).output.includes('Menu du site'))
  }

  console.log('\n19. lirePage avec start, et complet pour l’interface')
  {
    const html = docLongue({ sections: 14 })
    const t = fauxTransport(() => ({ corps: html }))
    const a = await w.lirePage('https://public.exemple.fr/doc', { transport: t.transport, resoudre: fauxDns, start: 0 })
    verifier('lirePage(start=0) : premier passage, suite donnée, complet pour l’interface', a.ok && typeof a.suite === 'number' && a.output.includes(`start=${a.suite}`) && a.complet.length > a.output.length, a.output?.slice(-200))
    const b = await w.lirePage('https://public.exemple.fr/doc', { transport: t.transport, resoudre: fauxDns, start: a.suite })
    verifier('lirePage(start=suite) : le passage suivant', b.ok && b.output.includes(`[Suite de la page, à partir du caractère ${a.suite}`) && !b.output.includes('## Partie 1\n'), b.output?.slice(0, 300))
    const c = await w.lirePage('https://public.exemple.fr/doc', { transport: fauxTransport(() => ({ corps: docLongue({ sections: 30 }) })).transport, resoudre: fauxDns })
    verifier('lirePage sans start : un bloc de 12 000 caractères, comme avant', c.ok && !c.output.includes('web_fetch') && c.suite !== null)
  }

  console.log('\n20. Vues « technique » et « source », fichiers JavaScript, pages de liste')
  {
    const lire = (corps, options = {}, entetes = { 'content-type': 'text/html; charset=utf-8' }, adresse = 'https://public.exemple.fr/') =>
      w.lirePage(adresse, { transport: fauxTransport(() => ({ corps, entetes })).transport, resoudre: fauxDns, start: 0, ...options })
    const site = `<!doctype html><html><head><title>Site</title><link rel="stylesheet" href="/css/tailwind.css"><link rel="manifest" href="/manifest.json">
<!-- <script src="/vieux.js"></script> --><script src="/js/jquery.min.js"></script><script defer src='/js/appli.js?v=2'></script><script async src="https://stats.exemple.com/t.js"></script>
<script>fetch('/api/compte.php', { method: 'POST' }); fetch(adresse); var x = '<iframe src="/faux-cadre"></iframe>'</script></head>
<body>${Array.from({ length: 8 }, (_, i) => `<a href="/oeuvre/titre-${i}/saison1">Titre ${i}</a>`).join('')}<a href="/aide">Aide</a><form method="post" action="/recherche"></form><iframe src="/pub/cadre.html"></iframe></body></html>`
    const f = await lire(site, { vue: 'technique' }, { 'content-type': 'text/html', server: 'cloudflare', 'set-cookie': 'PHPSESSID=valeursecrete; Path=/; Secure; HttpOnly; SameSite=Lax, theme=sombre; Expires=Wed, 09 Jun 2027 10:18:14 GMT', 'x-frame-options': 'DENY' })
    verifier('fiche : scripts du site et des autres, sans les commentés', f.ok && f.output.includes('/js/appli.js?v=2') && f.output.includes('https://stats.exemple.com/t.js') && !f.output.includes('vieux.js'), f.output)
    verifier('fiche : cookies par leur nom et leurs protections, JAMAIS leur valeur', f.output.includes('PHPSESSID (Secure, HttpOnly, SameSite=Lax)') && f.output.includes('theme (sans Secure') && f.output.includes('Cookies posés (2)') && !f.output.includes('valeursecrete') && !f.output.includes('sombre'), f.output)
    verifier('fiche : appel en toutes lettres avec sa méthode, adresse calculée non devinée', f.output.includes('POST /api/compte.php (fetch)') && f.output.includes('1 appel(s) des scripts intégrés ont une adresse calculée'), f.output)
    verifier('fiche : cadre de la page, pas celui écrit dans un script', f.output.includes('/pub/cadre.html') && !f.output.includes('faux-cadre'))
    verifier('fiche : adresses rangées par forme, rubriques une par une', f.output.includes('/oeuvre/*/saison1 × 8') && f.output.includes('- /aide'), f.output)
    verifier('fiche : en-têtes de sécurité présents et absents', /présents x-frame-options ; absents content-security-policy/.test(f.output))
    verifier('fiche : régies citées, et AdSense dit absent', f.output.includes('Régies publicitaires citées dans la page : aucune connue (pas de Google AdSense)') && (await lire('<html><body><div data-adcash-zone="1"></div><script>adsbygoogle</script></body></html>', { vue: 'technique' })).output.includes('Google AdSense, Adcash.'), f.output.slice(-600))
    verifier('fiche : indices à part des faits', /INDICES[^\n]*PHP, Cloudflare, jQuery, Tailwind CSS/.test(f.output) && f.output.indexOf('VÉRIFIÉ') < f.output.indexOf('INDICES'), f.output.slice(-400))

    const js = "/* Outils du site */\n$.ajax({ url: '/recherche.php', method: 'POST' });\nfetch('/api/lien.php?j=' + jeton);\nfetch(`/api/page/${n}`);\n$.get(url);\nnavigator.sendBeacon('/stats', x);\nlocalStorage.setItem('favoris', 1)"
    const enJs = { 'content-type': 'application/javascript' }
    const fj = await lire(js, { vue: 'technique' }, enJs, 'https://public.exemple.fr/a.js')
    verifier('fiche d’un script : appels, méthodes, début des adresses composées', ['POST /recherche.php ($.ajax)', 'GET /api/lien.php?j=… (fetch)', 'GET /api/page/… (fetch)', 'POST /stats (sendBeacon)', 'localStorage : favoris', '1 autre(s) appel(s)'].every((x) => fj.output.includes(x)), fj.output)
    const grand = `\n\n${'// remplissage du script, sans intérêt\n'.repeat(400)}function lien() {\n  fetch('/api/lien.php')\n}\n${'// suite\n'.repeat(900)}`
    const fg = await lire(grand, { vue: 'technique' }, enJs, 'https://public.exemple.fr/g.js')
    const ici = /GET \/api\/lien\.php \(fetch\), ligne (\d+), start=(\d+)/.exec(fg.output)
    const sg = await lire(grand, { vue: 'source', start: Number(ici?.[2]) }, enJs, 'https://public.exemple.fr/g.js')
    verifier('fiche d’un script : ligne de chaque appel, et le start qui ouvre le code juste à cet endroit', Number(ici?.[1]) === 404 && sg.output.includes("function lien() {\n  fetch('/api/lien.php')"), `${ici?.[0]} / ${sg.output?.slice(0, 200)}`)
    const tj = await lire(js, {}, enJs, 'https://public.exemple.fr/a.js')
    verifier('fichier JavaScript lu comme du texte (avant : refusé)', tj.ok && tj.output.includes("fetch('/api/lien.php"), tj.output)
    const src = await lire(site + '\n<!-- fin -->'.repeat(900), { vue: 'source' })
    verifier('vue source : le code tel quel, et la suite garde la vue', src.ok && src.output.includes('<script defer') && /vue=source et start=\d+/.test(src.output), src.output?.slice(-200))
    const debutSource = await lire(grand, { vue: 'source' }, enJs, 'https://public.exemple.fr/g.js')
    verifier('vue source d’un script : ses appels d’abord, au premier passage seulement', debutSource.output.includes('déjà relevés') && debutSource.output.includes('GET /api/lien.php (fetch), ligne 404') && !sg.output.includes('déjà relevés') && !src.output.includes('déjà relevés'), debutSource.output.slice(0, 500))
    const robots = await lire('User-agent: *\nDisallow: /aide', { vue: 'technique' }, { 'content-type': 'text/plain' }, 'https://public.exemple.fr/robots.txt')
    verifier('ni page ni script : le contenu lui-même', robots.ok && robots.output.includes('Disallow: /aide'))
    const plan = `<?xml version="1.0"?><urlset>${Array.from({ length: 3000 }, (_, i) => `<url><loc>https://public.exemple.fr/oeuvre/titre-${i}/${i % 2 ? 'vf' : 'vostfr'}/</loc><lastmod>2026-12-1${i % 2}T11:00:00+00:00</lastmod></url>`).join('')}</urlset>`
    const enXml = { 'content-type': 'text/xml' }
    const fp = await lire(plan, { vue: 'technique' }, enXml, 'https://public.exemple.fr/sitemap.xml')
    verifier('plan du site : toutes les adresses comptées et rangées par forme', fp.output.includes('3000 adresses au total') && fp.output.includes('/oeuvre/*/vf × 1500') && fp.output.includes('du 2026-12-10 au 2026-12-11'), fp.output)
    const lp = await lire(plan, { vue: 'source' }, enXml, 'https://public.exemple.fr/sitemap.xml')
    verifier(`texte de ${plan.length} caractères : la coupure à 200 000 est dite`, lp.output.includes('Page trop longue') && lp.output.includes('Ne compte rien'), lp.output.slice(-400))
    for (const vue of ['technique', 'source']) {
      const d = await lire('<html><head><title>Just a moment...</title></head><body>Vérification</body></html>', { vue })
      verifier(`vue ${vue} : une vérification anti-robots reste refusée`, !d.ok && d.raison === 'robots', d.output)
      const l = await w.lirePage('http://192.168.1.1/', { vue, resoudre: fauxDns, transport: fauxTransport(() => ({ corps: 'non' })).transport })
      verifier(`vue ${vue} : adresse locale toujours refusée`, !l.ok && l.raison === 'adresse')
    }

    const accueil = `<html><body><main><div class="une"><p>Un seul résumé, assez long pour être pris pour l'article de la page, avec des virgules, et encore des mots.</p></div>${Array.from({ length: 40 }, (_, i) => `<div class="carte"><a href="/a/${i}">Le titre numéro ${i}, une actualité du jour à lire en entier</a></div>`).join('')}</main></body></html>`
    const p = await lire(accueil)
    verifier('page de liste : les liens dès le premier passage, annoncés comme tels', p.ok && p.output.includes('## Liens de la page (40)') && p.output.includes('- Le titre numéro 0, une actualité du jour à lire en entier : https://public.exemple.fr/a/0'), p.output?.slice(0, 600))
    const article = await lire(docLongue({ sections: 6 }))
    verifier('article : pas de liste ajoutée', article.ok && !article.texte.includes('## Liens de la page'))
  }
}

// ---------- banc réel de 20 questions

const BANC = [
  ['actualité', "Qui a gagné l'élection présidentielle américaine de 2024 ?", (t) => /trump/.test(t) || (/presidenti/.test(t) && /2024/.test(t) && /(americ|etats-unis|united states)/.test(t))],
  ['actualité', 'Quelles sont les dernières nouvelles de la mission Artemis II ?', (t) => /artemis (ii|2)\b/.test(t)],
  ['actualité', 'Résultats des élections législatives 2024 en France', (t) => /legislative/.test(t) && /2024/.test(t)],
  ['actualité', 'Qui est le Premier ministre du Royaume-Uni ?', (t) => /(premier ministre du royaume-uni|prime minister of the united kingdom|starmer|downing street)/.test(t)],
  ['prix', "Prix du bitcoin aujourd'hui", (t) => /(bitcoin|btc)/.test(t) && /(prix|price|cours|coinmarketcap|coingecko|btc.?usd|btc.?eur|\$|€)/.test(t)],
  ['prix', 'Combien coûte un iPhone 17 ?', (t) => /iphone 17/.test(t)],
  ['prix', 'Prix du litre de gazole en France', (t) => /(gazole|diesel|carburant|essence|fuel)/.test(t) && /(prix|price|tarif|cout)/.test(t)],
  ['horaires', "Horaires d'ouverture du musée du Louvre", (t) => /louvre/.test(t) && /(horaires|opening|hours|ouvert|\d{1,2}:\d{2}|\d{1,2}h)/.test(t)],
  ['horaires', 'Horaires de la mairie de Mulhouse', (t) => /mulhouse/.test(t) && /(mairie|hotel de ville|town hall)/.test(t) && /(horaires|opening|\d{1,2}:\d{2}|mulhouse\.fr)/.test(t)],
  ['horaires', 'À quelle heure ferme la tour Eiffel ?', (t) => /eiffel/.test(t) && /(horaires|opening|hours|ferme|\d{1,2}:\d{2}|\d{1,2}h|toureiffel\.paris)/.test(t)],
  ['sport', 'Qui a gagné la Coupe du monde de football 2022 ?', (t) => /(coupe du monde de football 2022|2022 fifa world cup|world cup 2022|coupe du monde 2022)/.test(t) || (/argentin/.test(t) && /2022/.test(t))],
  ['sport', 'Classement de la Ligue 1 cette saison', (t) => /(ligue 1|championnat de france de football)/.test(t) && /(2025.?2026|2025.26|2026)/.test(t)],
  ['sport', 'Vainqueur du Tour de France 2025', (t) => /tour de france/.test(t) && /2025/.test(t)],
  ['technique', 'Comment annuler le dernier commit git sans perdre les modifications ?', (t) => /git/.test(t) && /commit/.test(t) && /(undo|reset|revert|annuler|uncommit|soft)/.test(t)],
  ['technique', "Python TypeError: 'NoneType' object is not subscriptable", (t) => /nonetype/.test(t) && /subscriptable/.test(t)],
  ['technique', 'Différence entre let et const en JavaScript', (t) => /(javascript|\bjs\b|ecmascript|es6)/.test(t) && /\blet\b/.test(t) && /\bconst\b/.test(t)],
  ['technique', 'Quelle est la dernière version de Node.js ?', (t) => /node\.?js|nodejs/.test(t) && /(version|release|v\d{2}|lts|download)/.test(t)],
  ['local', 'Pharmacie près de la gare de Mulhouse', (t) => /pharmac/.test(t) && /mulhouse/.test(t)],
  ['local', 'Adresse de la préfecture du Haut-Rhin', (t) => /prefecture/.test(t) && /(haut-rhin|colmar)/.test(t)],
  ['local', 'Météo à Strasbourg demain', (t) => /strasbourg/.test(t) && /(meteo|weather|°c|open-meteo|prevision)/.test(t)],
]

const CHAINES = [
  ['Mwmbl seul', (r) => [r.parSource.mwmbl ?? []]],
  ['Wikipédia fr seul (ancien repli)', (r) => [r.parSource['wikipedia-fr'] ?? []]],
  ['Wikipédia fr + en + Wikidata', (r) => [r.parSource['wikipedia-fr'] ?? [], r.parSource['wikipedia-en'] ?? [], r.parSource.wikidata ?? []]],
  ['Sources spécialisées (intention)', (r) => ['open-meteo', 'nominatim', 'stackexchange', 'hackernews', 'github', 'openalex', 'arxiv'].map((s) => r.parSource[s] ?? [])],
  ['Chaîne par défaut complète', null],
]

async function banc() {
  globalThis.fetch = vraiFetch // le piège des tests hors ligne ne vaut pas pour le banc réel
  nouvelEtat()
  const option = (nom) => process.argv.find((a) => a.startsWith(`--${nom}=`))?.slice(nom.length + 3)
  const sources = option('sources')?.split(',').filter(Boolean)
  const pas = Number(option('pas')) || 1500
  const choisies = new Set(
    (option('questions') ?? '1-20').split(',').flatMap((x) => {
      const [a, b = a] = x.split('-').map(Number)
      return Array.from({ length: Math.max(0, b - a + 1) }, (_, k) => a + k)
    }),
  )
  console.log(
    sources
      ? `Banc réel : 20 questions, sources ${sources.join(', ')} seulement, ${pas} ms entre deux questions.`
      : 'Banc réel : 20 questions, chaîne par défaut sans clé (Mwmbl, Wikipédia, Wikidata, sources spécialisées).',
  )
  console.log('Brave et Marginalia ne sont pas mesurés : pas de clé.\n')
  const scores = CHAINES.map(() => 0)
  const parCategorie = {}
  const debut = Date.now()
  for (const [i, [categorie, question, pertinent]] of BANC.entries()) {
    if (!choisies.has(i + 1)) continue
    const t = Date.now()
    const r = await w.rechercher(question, { max: 5, ville: 'Mulhouse', ...(sources ? { sources } : {}) })
    const mots = w.motsCles(question)
    const marques = CHAINES.map(([, groupes], k) => {
      const top = groupes ? w.fusionner(groupes(r), 5, mots) : r.resultats
      const bon = top.some((x) => pertinent(plier(`${x.titre} ${x.url} ${x.extrait}`)))
      if (bon) scores[k]++
      return bon
    })
    parCategorie[categorie] ??= { n: 0, defaut: 0 }
    parCategorie[categorie].n++
    if (marques[marques.length - 1]) parCategorie[categorie].defaut++
    console.log(`${String(i + 1).padStart(2)}. [${categorie}] ${question}  (${Date.now() - t} ms ; intentions : ${r.intentions.join(', ') || '—'})`)
    console.log(`    ${CHAINES.map(([nom], k) => `${marques[k] ? '✓' : '·'} ${nom}`).join('   ')}`)
    for (const x of r.resultats.slice(0, 5)) console.log(`      - ${w.NOMS[x.source]} : ${x.titre.slice(0, 90)} — ${x.url.slice(0, 90)}`)
    for (const n of r.notes) console.log(`      ! ${n}`)
    await sleep(pas)
  }
  const n = BANC.filter((_, i) => choisies.has(i + 1)).length
  console.log(`\nRésultat (au moins un résultat pertinent dans les 5 premiers, sur ${n} questions ; ${Math.round((Date.now() - debut) / 1000)} s) :`)
  for (const [k, [nom]] of CHAINES.entries()) console.log(`  ${String(scores[k]).padStart(2)}/${n}  ${nom}`)
  console.log('\nChaîne par défaut, par catégorie :')
  for (const [c, v] of Object.entries(parCategorie)) console.log(`  ${c} : ${v.defaut}/${v.n}`)
  const etat = (() => {
    try {
      return JSON.parse(readFileSync(path.join(process.env.LUMEN_ETAT_DIR, 'web.json'), 'utf8'))
    } catch {
      return {} // aucune source à quota interrogée
    }
  })()
  console.log(`\nRecherches Mwmbl comptées pendant le banc : ${etat.compteurs?.[`mwmbl:${MOIS}`] ?? 0}`)
}

// ---------- lancement

if (process.argv.includes('--banc')) {
  try {
    await banc()
  } finally {
    rmSync(TMP, { recursive: true, force: true })
  }
  process.exit(0)
}

// Les délais d'AbortSignal.timeout ne retiennent pas Node : sans ceci, une fausse source muette laisserait le script
// s'arrêter avant que le délai ne tombe (dans Lumen, le serveur Vite retient le processus)
const garde = setInterval(() => {}, 1000)
try {
  await principal()
} catch (e) {
  echecs.push('exception')
  console.log(`  ERREUR ${e?.stack ?? e}`)
} finally {
  globalThis.fetch = vraiFetch
  clearInterval(garde)
  rmSync(TMP, { recursive: true, force: true })
}
verifier('aucune requête réelle pendant les tests hors ligne', fuites === 0, `${fuites} tentative(s)`)
console.log(`\n${ok} vérifications réussies, ${echecs.length} échec(s)${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
process.exit(echecs.length ? 1 : 0)
