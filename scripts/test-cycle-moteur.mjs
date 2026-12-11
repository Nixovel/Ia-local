// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Cycle de vie du moteur (agent/moteurs.ts, agent/strata.ts), SANS modèle réel ni puce graphique : un faux moteur
 * (moteur/tests/faux_moteur.py : le vrai serveur, un générateur qui récite, qui ne lit que l'en-tête du GGUF) joue le
 * moteur de Lumen sur des ports libres, piloté par un serveur Vite de test. Vérifie :
 *  1. veille : arrêté après son keep_alive (2 s), l'arrêt et sa raison écrits dans lumen.log, l'état « inactivite » pour
 *     l'interface (GET /lumen/api/etat), puis relancé tout seul au message suivant (« sort de veille » pendant ce temps) ;
 *  2. mort inattendue : processus tué (SIGKILL), détecté (journal avec le signal, état « mort »), relancé à la requête
 *     suivante ; tué pendant une réponse : erreur claire, puis relancé ;
 *  3. « Charger » épingle le modèle : gardé malgré le keep_alive court des messages suivants, jusqu'à « Décharger »
 *     (raison au journal) ; un chargement sans épingle (accès distant) garde son keep_alive ;
 *  4. entrées périmées : un préréglage Strata dont le dossier n'existe plus n'est plus proposé, et ni lui ni un modèle dont
 *     le fichier a disparu n'arrêtent le moteur en marche ;
 *  5. Lumen s'arrête : le moteur qu'il a lancé aussi, noté dans le journal.
 * Rien ne touche aux vrais ports 8080 / 8081, à ~/.lumen, aux préréglages de Strata ni aux dossiers de modèles : tout vit
 * dans un dossier temporaire (HOME, LUMEN_ETAT_DIR, XDG_*).
 *
 *   node scripts/test-cycle-moteur.mjs
 *   LUMEN_TEST_PY=…/moteur/.venv/bin/python LUMEN_MODELE=…/un-modele.gguf node scripts/test-cycle-moteur.mjs
 *
 * LUMEN_TEST_PY : le Python d'un environnement du moteur (par défaut moteur/.venv de cette copie). LUMEN_MODELE : le GGUF
 * dont le faux moteur lit l'en-tête (jetons, gabarit), jamais les poids.
 */
import { spawn, execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const PY = process.env.LUMEN_TEST_PY || path.join(RACINE, 'moteur', '.venv', 'bin', 'python')
const FAUX = path.join(RACINE, 'moteur', 'tests', 'faux_moteur.py')
const MODELE = (process.env.LUMEN_MODELE || '~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf').replace(/^~/, os.homedir())

if (!existsSync(PY) || !existsSync(MODELE)) {
  console.log(`Ignoré : il faut ${PY} et ${MODELE} (LUMEN_TEST_PY, LUMEN_MODELE : le faux moteur lit l'en-tête du GGUF).`)
  process.exit(0)
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const portLibre = () =>
  new Promise((resolve) => {
    const s = net.createServer().listen(0, '127.0.0.1', () => {
      const { port } = s.address()
      s.close(() => resolve(port))
    })
  })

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

const enLigne = async (port) => {
  try {
    return (await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(800) })).ok
  } catch {
    return false
  }
}
async function attendre(cond, ms, pas = 150) {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(pas)) if (await cond()) return true
  return cond()
}

const getJson = async (url) => {
  const r = await fetch(url, { signal: AbortSignal.timeout(10_000) })
  return { status: r.status, body: await r.json() }
}
const postJson = async (url, body) => {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  return { status: r.status, body: await r.json() }
}

/** Discussion en flux (NDJSON comme Ollama) : texte, erreur, durée. */
async function discuter(base, model, body = {}) {
  const t0 = Date.now()
  const r = await fetch(`${base}${model.startsWith('strata/') ? '/strata' : '/lumen'}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages: [{ role: 'user', content: 'Salut' }], stream: true, think: false, ...body }),
  })
  if (!r.ok) return { status: r.status, error: (await r.json()).error, ms: Date.now() - t0 }
  let content = ''
  let error = ''
  for (const ligne of (await r.text()).split('\n').filter(Boolean)) {
    const c = JSON.parse(ligne)
    content += c.message?.content ?? ''
    if (c.error) error = c.error
  }
  return { status: r.status, content, error, ms: Date.now() - t0 }
}

// ---------- dossier temporaire et serveur Vite de test

const tmp = mkdtempSync(path.join(os.tmpdir(), 'lumen-test-cycle-'))
const procs = []
const nettoyer = () => {
  for (const p of procs) if (p.exitCode === null) p.kill('SIGKILL')
  try {
    execFileSync('pkill', ['-f', `faux_moteur.py.*${tmp}`])
  } catch {
    /* plus rien */
  }
}
process.on('exit', nettoyer)

async function lancerVite(env) {
  const port = await portLibre()
  const vite = spawn(process.execPath, [path.join(RACINE, 'node_modules', 'vite', 'bin', 'vite.js'), '--port', String(port), '--strictPort'], {
    cwd: RACINE,
    env: {
      ...process.env,
      // Dossier personnel, cache de Vite, Hugging Face (port 9 : refusé), Ollama : tout à part du vrai Lumen
      HOME: path.join(tmp, 'home'),
      LUMEN_VITE_CACHE: path.join(tmp, 'vite-cache'),
      LUMEN_MODELE: MODELE,
      OLLAMA_MODELS: '',
      LUMEN_IMPORT_OLLAMA: '0',
      LUMEN_HF_URL: 'http://127.0.0.1:9',
      HF_TOKEN: '',
      NO_PROXY: '127.0.0.1,localhost',
      no_proxy: '127.0.0.1,localhost',
      ...env,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  let journal = ''
  vite.stdout.on('data', (d) => (journal += d))
  vite.stderr.on('data', (d) => (journal += d))
  procs.push(vite)
  const base = `http://127.0.0.1:${port}`
  const pret = await attendre(async () => {
    try {
      return (await fetch(`${base}/lumen/api/version`, { signal: AbortSignal.timeout(1000) })).ok
    } catch {
      return false
    }
  }, 30_000, 300)
  if (!pret) throw new Error(`Vite ne démarre pas :\n${journal}`)
  return { base, vite, journal: () => journal }
}

try {
  const [pM, pS] = [await portLibre(), await portLibre()]
  const etat = path.join(tmp, 'etat')
  const pids = path.join(tmp, 'pids')
  mkdirSync(pids, { recursive: true })
  // Faux listeur : un modèle géant (sans taille : celle du fichier, plus grosse que le budget, comme Flash-Next : il tourne
  // seul sur l'adresse principale) et un modèle dont le fichier a disparu (entrée périmée)
  const ID = 'lumen-cycle-geant'
  const PERIME = 'lumen-cycle-perime'
  const absent = path.join(tmp, 'disparu', 'Disparu-Q2_0.gguf')
  const liste = path.join(tmp, 'liste.json')
  writeFileSync(
    liste,
    JSON.stringify({
      modeles: [
        { nom: ID, chemin: MODELE, fichiers: [MODELE], pris_en_charge: true, raison: null },
        { nom: PERIME, chemin: absent, fichiers: [absent], pris_en_charge: true, raison: null, taille: 2e9 },
      ],
    }),
  )
  // Préréglage Strata périmé : son dossier n'existe plus (comme « Flash-Next Lumen » vers ~/modeles-geants/flash-next-q2_0)
  const config = path.join(tmp, 'config', 'strata', 'launch-presets')
  const launch = path.join(tmp, 'state', 'strata', 'launch')
  mkdirSync(config, { recursive: true })
  mkdirSync(launch, { recursive: true })
  const dossierDisparu = path.join(tmp, 'modeles-geants', 'flash-next-q2_0')
  writeFileSync(path.join(config, 'perime.json'), JSON.stringify({ name: 'Flash-Next Lumen', port: pS, model_path: dossierDisparu }))
  writeFileSync(path.join(launch, 'perime.json'), JSON.stringify({ model_name: 'strata-perime', port: pS, args: ['--native', path.join(dossierDisparu, 'x-00001-of-00002.gguf')] }))
  const L = `lumen/${ID}`
  const env = {
    LUMEN_ETAT_DIR: etat,
    XDG_CONFIG_HOME: path.join(tmp, 'config'),
    XDG_STATE_HOME: path.join(tmp, 'state'),
    STRATA_URL: `http://127.0.0.1:${pS}`,
    // Comme le vrai Strata devant un dossier disparu : il échoue (ne doit jamais être lancé)
    STRATA_CMD: `echo "strata: This folder does not exist" >> '${path.join(tmp, 'strata-lance')}'; exit 1`,
    STRATA_STOP_CMD: 'true',
    LUMEN_MOTEUR_URL: `http://127.0.0.1:${pM}`,
    // {port} : la commande reçoit le port de Lumen ; {modele} : le fichier du modèle (dont le faux lit l'en-tête), comme
    // le vrai moteur ; --pause : 0,15 s entre deux jetons (une réponse dure ~2 s)
    LUMEN_MOTEUR_CMD: `exec ${PY} ${FAUX} --port {port} --nom {nom} --modele {modele} --delai 1 --pause 0.15 --fichier-pid '${pids}/'{nom}'.pid'`,
    LUMEN_MOTEUR_LISTER_CMD: `cat '${liste}'`,
    LUMEN_PLACEMENT_CMD: '',
    LUMEN_BUDGET_MEMOIRE: '24G',
  }
  console.log(`Faux moteur de Lumen : ${pM}, faux Strata : ${pS}, dossier : ${tmp}`)
  const { base, vite } = await lancerVite(env)
  console.log(`Vite de test : ${base}`)
  const journal = () => (existsSync(path.join(etat, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat, 'moteur', 'lumen.log'), 'utf8') : '')
  const lignes = (motif) => journal().split('\n').filter((l) => l.startsWith('=== ') && motif.test(l))
  const demarrages = () => lignes(/Lumen démarre/).length
  const etatMoteur = async () => (await getJson(`${base}/lumen/api/etat`)).body
  const pidDe = (nom) => Number(readFileSync(path.join(pids, `${nom}.pid`), 'utf8').trim())
  const bonjour = (r) => r.status === 200 && r.content === `Bonjour de ${ID} !` && !r.error

  console.log('\n1. Veille après keep_alive, puis relance automatique au message suivant')
  {
    const r = await discuter(base, L, { keep_alive: '2s' })
    verifier('premier message : démarré, réponse', bonjour(r) && demarrages() === 1, JSON.stringify(r))
    verifier('arrêté après ~2 s sans message', await attendre(async () => !(await enLigne(pM)), 6000))
    const l = lignes(/Lumen arrête Le moteur de Lumen \(lumen-cycle-geant, port \d+\) : inactivité \(2 s sans requête/)
    verifier('lumen.log : arrêt et sa raison (inactivité)', l.length === 1, journal().slice(-600))
    const e = await etatMoteur()
    verifier('état : veille (inactivite) pour l’interface', e.arrets?.[0]?.name === L && e.arrets[0].raison === 'inactivite' && !e.demarrages?.length, JSON.stringify(e))
    // Message suivant : relancé tout seul ; pendant le démarrage, l'état dit « après inactivité »
    const p = discuter(base, L, { keep_alive: '30m' })
    const vuDemarrage = await attendre(async () => (await etatMoteur()).demarrages?.some((d) => d.name === L && d.apres === 'inactivite'), 3000, 100)
    const r2 = await p
    verifier('pendant la relance : « démarre, après une veille »', vuDemarrage)
    verifier('message suivant : relancé tout seul, réponse', bonjour(r2) && demarrages() === 2, JSON.stringify(r2))
    const e2 = await etatMoteur()
    verifier('relancé : plus en veille', !e2.arrets?.some((a) => a.name === L), JSON.stringify(e2))
    // Rien d'enregistré : le réglage de mémoire par défaut (« auto » sous macOS, « rapide » ailleurs) suit le processus
    // relancé (LUMEN_MEMOIRE dans son environnement : la commande n'a pas de {memoire})
    const defaut = process.platform === 'darwin' ? 'auto' : 'rapide'
    const reglage = (await getJson(`${base}/lumen/api/reglages`)).body.memoire
    const annonce = (await getJson(`http://127.0.0.1:${pM}/props`)).body.lumen_memoire
    verifier(`relancé avec le réglage de mémoire par défaut (${defaut})`, reglage === defaut && annonce === defaut, JSON.stringify({ reglage, annonce }))
  }

  console.log('\n2. Mort inattendue : détectée, notée (signal), relancée à la requête suivante')
  {
    const pid = pidDe(ID)
    process.kill(pid, 'SIGKILL')
    const vu = await attendre(async () => (await etatMoteur()).arrets?.some((a) => a.name === L && a.raison === 'mort'), 4000)
    const e = await etatMoteur()
    const a = e.arrets?.find((x) => x.name === L)
    verifier('état : mort, signal SIGKILL', vu && a?.signal === 'SIGKILL', JSON.stringify(e))
    verifier('lumen.log : « s’est arrêté de lui-même : mort inattendue (signal SIGKILL) »', lignes(/s'est arrêté de lui-même : mort inattendue \(signal SIGKILL\)/).length === 1, journal().slice(-600))
    verifier('ps : plus chargé', (await getJson(`${base}/lumen/api/ps`)).body.models.length === 0)
    const r = await discuter(base, L, { keep_alive: '30m' })
    verifier('requête suivante : relancé, réponse', bonjour(r) && demarrages() === 3, JSON.stringify(r))
    // Tué pendant une réponse (0,15 s par jeton) : erreur qui le dit, puis relancé au message suivant
    const p = discuter(base, L, { keep_alive: '30m' })
    await sleep(700)
    process.kill(pidDe(ID), 'SIGKILL')
    const coupe = await p
    verifier('tué pendant la réponse : erreur claire (« s’est arrêté pendant la réponse »)', /s'est arrêté pendant la réponse/.test(coupe.error ?? ''), JSON.stringify(coupe))
    const r2 = await discuter(base, L, { keep_alive: '30m' })
    verifier('message suivant : relancé, réponse entière', bonjour(r2) && demarrages() === 4, JSON.stringify(r2))
  }

  console.log('\n3. « Charger » épingle le modèle ; « Décharger » le libère ; un chargement sans épingle garde son keep_alive')
  {
    await postJson(`${base}/lumen/api/generate`, { model: L, keep_alive: 0 })
    const c = await postJson(`${base}/lumen/api/generate`, { model: L, keep_alive: -1, epingle: true })
    verifier('chargé (épinglé)', c.status === 200 && c.body.done_reason === 'load' && c.body.epingle === true && (await enLigne(pM)), JSON.stringify(c))
    // Les messages suivants envoient un keep_alive court (l'interface envoie « 30m ») : sans effet sur un modèle épinglé
    const r = await discuter(base, L, { keep_alive: '1s' })
    verifier('message avec keep_alive 1 s : réponse', bonjour(r), JSON.stringify(r))
    await sleep(2500)
    verifier('épinglé : toujours chargé 2,5 s après', await enLigne(pM))
    const ps = (await getJson(`${base}/lumen/api/ps`)).body.models?.[0]
    verifier('ps : épinglé, sans échéance', ps?.lumen_epingle === true && ps.expires_at.startsWith('2999'), JSON.stringify(ps))
    const decharges = () => lignes(/Lumen arrête .* : déchargé à la demande/).length
    const avant = decharges()
    const d = await postJson(`${base}/lumen/api/generate`, { model: L, keep_alive: 0 })
    verifier('« Décharger » : arrêté', d.body.done_reason === 'unload' && !(await enLigne(pM)), JSON.stringify(d))
    verifier('lumen.log : « déchargé à la demande »', decharges() === avant + 1, journal().slice(-600))
    const e = await etatMoteur()
    verifier('état : « decharge » (l’interface dit « Aucun modèle en mémoire », pas « en veille »)', e.arrets?.[0]?.raison === 'decharge', JSON.stringify(e))
    const r2 = await discuter(base, L, { keep_alive: '1s' })
    verifier('après « Décharger » : plus épinglé (arrêté après le keep_alive de 1 s)', bonjour(r2) && (await attendre(async () => !(await enLigne(pM)), 5000)))
    // Chargement de l'accès distant (téléphone) : pas d'épingle, il garde son keep_alive
    const c2 = await postJson(`${base}/lumen/api/generate`, { model: L, keep_alive: '1s' })
    verifier('chargement sans épingle : arrêté après son keep_alive', c2.status === 200 && (await attendre(async () => !(await enLigne(pM)), 5000)), JSON.stringify(c2))
  }

  console.log('\n4. Entrées périmées : ni proposées, ni capables d’arrêter le moteur en marche')
  {
    const s = (await getJson(`${base}/strata/api/tags`)).body
    verifier('préréglage Strata au dossier disparu : plus proposé', Array.isArray(s.models) && s.models.length === 0, JSON.stringify(s))
    const r = await discuter(base, L, { keep_alive: '30m' })
    verifier('moteur en marche', bonjour(r) && (await enLigne(pM)))
    const avant = demarrages()
    const st = await discuter(base, 'strata/strata-perime')
    verifier('message au préréglage périmé : refusé (404)', st.status === 404, JSON.stringify(st))
    const pe = await discuter(base, `lumen/${PERIME}`)
    verifier('modèle au fichier disparu : 503 qui le dit', pe.status === 503 && pe.error.includes('ne trouve plus le fichier') && pe.error.includes('Disparu-Q2_0.gguf'), JSON.stringify(pe))
    verifier('le moteur en marche n’a pas été arrêté', await enLigne(pM))
    verifier('Strata jamais lancé', !existsSync(path.join(tmp, 'strata-lance')))
    verifier('aucun arrêt « place faite » au journal', lignes(/faire de la place/).length === 0, journal().slice(-600))
    const r2 = await discuter(base, L, { keep_alive: '30m' })
    verifier('toujours le même processus (pas de redémarrage)', bonjour(r2) && demarrages() === avant, `${demarrages() - avant} démarrage(s) de plus`)
  }

  console.log('\n5. Lumen s’arrête : le moteur qu’il a lancé aussi, noté dans le journal')
  {
    verifier('en marche', await enLigne(pM))
    vite.kill('SIGTERM')
    verifier('arrêté avec Lumen', await attendre(async () => vite.exitCode !== null && !(await enLigne(pM)), 10_000))
    verifier('lumen.log : « Lumen s’arrête (SIGTERM) »', lignes(/Lumen arrête .* : Lumen s'arrête \(SIGTERM\)/).length === 1, journal().slice(-600))
  }
} catch (e) {
  echecs.push(String(e))
  console.log(`  ERREUR ${e?.stack ?? e}`)
} finally {
  nettoyer()
  await sleep(300)
  rmSync(tmp, { recursive: true, force: true })
}

console.log(`\n${ok} vérifications réussies, ${echecs.length} échec(s)${echecs.length ? ` : ${echecs.join(' ; ')}` : ''}`)
process.exit(echecs.length ? 1 : 0)
