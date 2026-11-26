// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vérifie le démarrage et l'arrêt automatiques des moteurs locaux (agent/moteurs.ts, agent/strata.ts) SANS modèle réel
 * ni puce graphique : deux faux moteurs (moteur/tests/faux_moteur.py : le vrai serveur, un générateur qui récite) jouent
 * Strata et le moteur de Lumen sur des ports libres, et un serveur Vite de test les pilote. La liste des modèles de notre
 * moteur vient d'un faux listeur (LUMEN_MOTEUR_LISTER_CMD : un fichier JSON comme celui de « lumen_moteur --lister »).
 * Rien ne touche aux vrais ports 8080 / 8081, ni à ~/.lumen, ni aux préréglages de Strata, ni aux dossiers de modèles :
 * tout vit dans un dossier temporaire.
 *
 *   node scripts/test-moteurs.mjs
 */
import { spawn, execFileSync } from 'node:child_process'
import { existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const PY = path.join(RACINE, 'moteur', '.venv', 'bin', 'python')
const FAUX = path.join(RACINE, 'moteur', 'tests', 'faux_moteur.py')
const MODELE = (process.env.LUMEN_MODELE || '~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf').replace(/^~/, os.homedir())
const ID_LUMEN = 'lumen-qwen3.8-flash-next-gsq-rco-abliterated-q2_0'
const ID_STRATA = 'qwen3.8-flash-next-q2_0'
const LUMEN = `lumen/${ID_LUMEN}`
const STRATA = `strata/${ID_STRATA}`

if (!existsSync(PY) || !existsSync(MODELE)) {
  console.log(`Ignoré : il faut ${PY} et ${MODELE} (le faux moteur lit l'en-tête du GGUF pour ses jetons).`)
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
async function attendre(cond, ms, pas = 200) {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(pas)) if (await cond()) return true
  return cond()
}

// ---------- serveur Vite de test

const procs = []
async function lancerVite(env) {
  const port = await portLibre()
  const vite = spawn(process.execPath, [path.join(RACINE, 'node_modules', 'vite', 'bin', 'vite.js'), '--port', String(port), '--strictPort'], {
    cwd: RACINE,
    env: { ...process.env, ...env },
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

const getJson = async (url) => {
  const r = await fetch(url, { signal: AbortSignal.timeout(10_000) })
  return { status: r.status, body: await r.json() }
}
const postJson = async (url, body, signal) => {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })
  return { status: r.status, body: await r.json() }
}

/** Discussion en flux (NDJSON comme Ollama) : texte, réflexion, erreur, durée. */
async function discuter(base, model, opts = {}) {
  const t0 = Date.now()
  const r = await fetch(`${base}${model.startsWith('strata/') ? '/strata' : '/lumen'}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages: [{ role: 'user', content: 'Salut' }], stream: true, ...opts.body }),
    signal: opts.signal,
  })
  if (!r.ok) return { status: r.status, error: (await r.json()).error, ms: Date.now() - t0 }
  let content = ''
  let thinking = ''
  let error = ''
  let done = null
  for (const ligne of (await r.text()).split('\n').filter(Boolean)) {
    const c = JSON.parse(ligne)
    content += c.message?.content ?? ''
    thinking += c.message?.thinking ?? ''
    if (c.error) error = c.error
    if (c.done) done = c
  }
  return { status: r.status, content, thinking, error, done, ms: Date.now() - t0 }
}

const tmp = mkdtempSync(path.join(os.tmpdir(), 'lumen-test-moteurs-'))
const nettoyer = () => {
  for (const p of procs) if (p.exitCode === null) p.kill('SIGKILL')
  try {
    execFileSync('pkill', ['-f', `faux_moteur.py.*${tmp}`])
  } catch {
    /* plus rien */
  }
}
process.on('exit', nettoyer)

try {
  const [pS, pL] = [await portLibre(), await portLibre()]
  const etat = path.join(tmp, 'etat')
  const config = path.join(tmp, 'config', 'strata', 'launch-presets')
  const launch = path.join(tmp, 'state', 'strata', 'launch')
  mkdirSync(config, { recursive: true })
  mkdirSync(launch, { recursive: true })
  // Faux préréglage Strata (comme ~/.config/strata/launch-presets) et son état (comme ~/.local/state/strata/launch)
  writeFileSync(path.join(config, 'flash-next-lumen.json'), JSON.stringify({ name: 'Flash-Next Lumen', port: pS, model: 'Q2_0' }))
  writeFileSync(path.join(config, 'autre-port.json'), JSON.stringify({ name: 'Autre', port: 9999 }))
  writeFileSync(path.join(launch, 'flash-next-lumen.json'), JSON.stringify({ model_name: ID_STRATA, port: pS, args: ['--native', MODELE] }))
  writeFileSync(path.join(launch, 'autre-port.json'), JSON.stringify({ model_name: 'ne-doit-pas-apparaitre', port: 9999 }))
  const pidStrata = path.join(tmp, 'strata.pid')
  // Faux listeur : ce qu'imprimerait « lumen_moteur --lister » (sans taille : Lumen la lit alors sur le disque), et un
  // compteur de ses lancements (la liste est gardée 30 s)
  const liste = path.join(tmp, 'liste.json')
  const appels = path.join(tmp, 'appels-listeur')
  writeFileSync(liste, JSON.stringify({ modeles: [{ nom: ID_LUMEN, chemin: MODELE, fichiers: [MODELE], pris_en_charge: true, raison: null }] }))
  const env = {
    LUMEN_ETAT_DIR: etat,
    XDG_CONFIG_HOME: path.join(tmp, 'config'),
    XDG_STATE_HOME: path.join(tmp, 'state'),
    STRATA_URL: `http://127.0.0.1:${pS}`,
    // Strata : un lanceur qui rend la main une fois le serveur prêt, et une commande d'arrêt (comme strata launch --no-tui / --stop)
    STRATA_CMD: `${PY} ${FAUX} --port ${pS} --nom ${ID_STRATA} --delai 2 --detache --fichier-pid ${pidStrata}`,
    STRATA_STOP_CMD: `kill $(cat ${pidStrata}) 2>/dev/null; true`,
    // Notre moteur : un processus qui reste au premier plan, arrêté par Lumen lui-même
    LUMEN_MOTEUR_URL: `http://127.0.0.1:${pL}`,
    LUMEN_MOTEUR_CMD: `exec ${PY} ${FAUX} --port ${pL} --nom ${ID_LUMEN} --delai 2 --pause 0.03 --fichier-pid ${path.join(tmp, 'lumen.pid')}`,
    LUMEN_MOTEUR_LISTER_CMD: `echo x >> '${appels}'; cat '${liste}'`,
    // Déjà trouvé par le listeur : pas de doublon
    LUMEN_MOTEUR_MODELE: MODELE,
  }
  console.log(`Faux Strata : ${pS}, faux moteur de Lumen : ${pL}, dossier : ${tmp}`)
  const { base, vite } = await lancerVite(env)
  console.log(`Vite de test : ${base}`)
  const journalLumen = () => (existsSync(path.join(etat, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat, 'moteur', 'lumen.log'), 'utf8') : '')
  const demarrages = () => journalLumen().split('\n').filter((l) => l.startsWith('=== ')).length

  console.log('\n1. Moteurs arrêtés : modèles visibles')
  {
    const l = await getJson(`${base}/lumen/api/tags`)
    const s = await getJson(`${base}/strata/api/tags`)
    verifier('lumen : modèle du listeur listé moteur arrêté (sans doublon avec LUMEN_MOTEUR_MODELE)', l.body.models?.map((m) => m.name).join() === LUMEN, JSON.stringify(l.body))
    verifier('strata : modèle du préréglage listé (pas celui d’un autre port)', s.body.models?.map((m) => m.name).join() === STRATA, JSON.stringify(s.body))
    verifier('taille lue sur le fichier', l.body.models?.[0]?.size > 1e9)
    verifier('ps vide', (await getJson(`${base}/lumen/api/ps`)).body.models.length === 0 && (await getJson(`${base}/strata/api/ps`)).body.models.length === 0)
    const show = await postJson(`${base}/lumen/api/show`, { model: LUMEN })
    verifier('show sans cache : 503 (Lumen réessaiera)', show.status === 503, JSON.stringify(show))
    verifier('ports libres', !(await enLigne(pS)) && !(await enLigne(pL)))
  }

  console.log('\n2. Démarrage automatique (moteur de Lumen) au premier message')
  {
    const r = await discuter(base, LUMEN, { body: { think: true, keep_alive: '30m' } })
    verifier('réponse reçue', r.status === 200 && r.content === `Bonjour de ${ID_LUMEN} !`, JSON.stringify(r))
    verifier('réflexion séparée', r.thinking === 'Je réfléchis.')
    verifier('la requête a attendu le chargement (≥ 2 s)', r.ms >= 2000, `${r.ms} ms`)
    verifier('load_duration rapporté', r.done?.load_duration > 1.5e9, String(r.done?.load_duration))
    const ps = await getJson(`${base}/lumen/api/ps`)
    const exp = Date.parse(ps.body.models?.[0]?.expires_at) - Date.now()
    verifier('ps : chargé, arrêt programmé dans ~30 min', ps.body.models?.[0]?.name === LUMEN && exp > 29 * 60e3 && exp <= 30 * 60e3, JSON.stringify(ps.body))
    const cache = JSON.parse(readFileSync(path.join(etat, 'moteurs.json'), 'utf8'))
    verifier('cache moteurs.json rempli (gabarit)', cache.modeles?.[LUMEN]?.template?.includes('reasoning_effort'))
    const show = await postJson(`${base}/lumen/api/show`, { model: LUMEN })
    verifier('show : gabarit et capacités', show.status === 200 && show.body.capabilities.includes('thinking') && show.body.model_info['lumen.context_length'] === 32768)
    const r2 = await discuter(base, LUMEN, { body: { think: false, keep_alive: '30m' } })
    verifier('2e message : pas de redémarrage', r2.content === `Bonjour de ${ID_LUMEN} !` && r2.thinking === '' && demarrages() === 1, `${demarrages()} démarrages`)
    const n = readFileSync(appels, 'utf8').split('\n').filter(Boolean).length
    verifier('listeur lancé une seule fois (liste gardée 30 s)', n === 1, `${n} lancements`)
  }

  console.log('\n3. Bascule : démarrer Strata arrête le moteur de Lumen')
  {
    const r = await postJson(`${base}/strata/api/chat`, { model: STRATA, messages: [{ role: 'user', content: 'Salut' }], stream: false, think: false, keep_alive: '30m' })
    verifier('Strata a répondu (lanceur détaché)', r.status === 200 && r.body.message?.content === `Bonjour de ${ID_STRATA} !`, JSON.stringify(r))
    verifier('moteur de Lumen arrêté, Strata en marche', !(await enLigne(pL)) && (await enLigne(pS)))
    const l = await getJson(`${base}/lumen/api/tags`)
    verifier('modèle Lumen toujours listé (capacités du cache)', l.body.models?.[0]?.name === LUMEN && l.body.models[0].capabilities.includes('thinking'))
    const show = await postJson(`${base}/lumen/api/show`, { model: LUMEN })
    verifier('show moteur arrêté : depuis le cache', show.status === 200 && show.body.template.includes('reasoning_effort'))
    const ps = await getJson(`${base}/strata/api/ps`)
    verifier('ps Strata : mémoire mesurée', ps.body.models?.[0]?.size > 0, JSON.stringify(ps.body))
  }

  console.log('\n4. Retour au moteur de Lumen : Strata arrêté par sa commande d’arrêt')
  {
    const r = await discuter(base, LUMEN, { body: { keep_alive: '2s' } })
    verifier('réponse', r.content === `Bonjour de ${ID_LUMEN} !`, JSON.stringify(r))
    verifier('Strata arrêté', !(await enLigne(pS)) && (await attendre(() => !existsSync(pidStrata), 2000)))
  }

  console.log('\n5. Arrêt après inactivité (keep_alive 2 s)')
  {
    await sleep(1000)
    verifier('encore en marche après 1 s', await enLigne(pL))
    verifier('arrêté après ~2 s', await attendre(async () => !(await enLigne(pL)), 4000))
    verifier('ps vide, modèle toujours listé', (await getJson(`${base}/lumen/api/ps`)).body.models.length === 0 && (await getJson(`${base}/lumen/api/tags`)).body.models.length === 1)
  }

  console.log('\n6. Chargement avec keep_alive -1, puis « Décharger »')
  {
    const r = await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: -1 })
    verifier('chargé', r.status === 200 && r.body.done_reason === 'load' && (await enLigne(pL)), JSON.stringify(r))
    await sleep(2500)
    verifier('keep_alive -1 : toujours en marche', await enLigne(pL))
    const ps = await getJson(`${base}/lumen/api/ps`)
    verifier('ps : pas d’échéance', ps.body.models?.[0]?.expires_at.startsWith('2999'), JSON.stringify(ps.body))
    const u = await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: 0 })
    verifier('« Décharger » arrête le moteur', u.status === 200 && u.body.done_reason === 'unload' && !(await enLigne(pL)), JSON.stringify(u))
  }

  console.log('\n7. Requêtes simultanées, moteur arrêté : un seul démarrage')
  {
    const avant = demarrages()
    const rs = await Promise.all([1, 2, 3].map(() => discuter(base, LUMEN, { body: { keep_alive: '30m' } })))
    verifier('trois réponses', rs.every((r) => r.content === `Bonjour de ${ID_LUMEN} !`), JSON.stringify(rs))
    verifier('un seul démarrage', demarrages() === avant + 1, `${demarrages() - avant}`)
    await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: 0 })
  }

  console.log('\n8. Requête abandonnée pendant le démarrage')
  {
    const ctl = new AbortController()
    const p = discuter(base, LUMEN, { body: { keep_alive: '2s' }, signal: ctl.signal }).catch((e) => e)
    await sleep(500)
    ctl.abort()
    await p
    verifier('le démarrage continue', await attendre(() => enLigne(pL), 6000))
    verifier('puis arrêt après le keep_alive de la requête abandonnée', await attendre(async () => !(await enLigne(pL)), 5000))
  }

  console.log('\n9. Moteur lancé hors de Lumen : jamais arrêté pour inactivité')
  {
    const ext = spawn(PY, [FAUX, '--port', String(pL), '--nom', ID_LUMEN, '--modele', MODELE], { stdio: 'ignore' })
    procs.push(ext)
    await attendre(() => enLigne(pL), 10_000)
    const avant = demarrages()
    const r = await discuter(base, LUMEN, { body: { keep_alive: '1s' } })
    verifier('réponse sans démarrage', r.content === `Bonjour de ${ID_LUMEN} !` && demarrages() === avant)
    const ps = await getJson(`${base}/lumen/api/ps`)
    verifier('ps : pas d’échéance', ps.body.models?.[0]?.expires_at.startsWith('2999'), JSON.stringify(ps.body))
    await sleep(2500)
    verifier('toujours en marche après keep_alive', await enLigne(pL))
    await postJson(`${base}/lumen/api/generate`, { model: LUMEN, keep_alive: 0 })
    verifier('« Décharger » l’arrête quand même', await attendre(async () => ext.exitCode !== null && !(await enLigne(pL)), 5000))
  }

  console.log('\n10. Routes refusées')
  {
    const d = await fetch(`${base}/lumen/api/delete`, { method: 'DELETE', body: JSON.stringify({ model: LUMEN }) })
    verifier('suppression refusée (400)', d.status === 400)
    const g = await postJson(`${base}/strata/api/generate`, { model: STRATA, prompt: 'x' })
    verifier('generate avec prompt refusé (400)', g.status === 400)
    const i = await discuter(base, 'lumen/inconnu')
    verifier('modèle inconnu : 404, rien de démarré', i.status === 404 && !(await enLigne(pL)), JSON.stringify(i))
  }

  console.log('\n11. Arrêt de Lumen : il arrête le moteur qu’il a lancé')
  {
    await discuter(base, LUMEN, { body: { keep_alive: -1 } })
    verifier('en marche', await enLigne(pL))
    vite.kill('SIGTERM')
    verifier('arrêté avec Lumen', await attendre(async () => vite.exitCode !== null && !(await enLigne(pL)), 10_000))
  }

  console.log('\n12. Échecs de démarrage')
  {
    const { base: b2, vite: v2 } = await lancerVite({ ...env, LUMEN_MOTEUR_CMD: 'echo "modèle illisible"; exit 3', STRATA_CMD: 'sleep 37.25', LUMEN_DEMARRAGE_S: '3' })
    const e = await discuter(b2, LUMEN)
    verifier('commande en échec : 502 avec la fin du journal', e.status === 502 && e.error.includes('code 3') && e.error.includes('modèle illisible'), JSON.stringify(e))
    const t = await discuter(b2, STRATA)
    verifier('trop long : 504 après 3 s', t.status === 504 && t.ms >= 3000 && t.ms < 30_000, JSON.stringify(t))
    const reste = () => {
      try {
        return execFileSync('pgrep', ['-f', 'sleep 37.25']).toString().trim()
      } catch {
        return ''
      }
    }
    verifier('le lanceur bloqué est arrêté après le délai', await attendre(() => !reste(), 3000))
    v2.kill('SIGTERM')
  }

  console.log('\n13. Plusieurs modèles pour notre moteur : chacun le démarre avec son fichier')
  // Hors du bloc : la section 14 relance Lumen avec les mêmes réglages
  const [pS2, pL2] = [await portLibre(), await portLibre()]
  const etat2 = path.join(tmp, 'etat2')
  const dossier = path.join(tmp, 'modeles')
  mkdirSync(dossier, { recursive: true })
  const fA = path.join(dossier, 'Faux-A-00001-of-00002.gguf')
  const fB = path.join(dossier, "faux b l'autre.gguf") // espace et apostrophe : {modele} doit être bien cité pour le shell
  for (const f of [fA, fB]) writeFileSync(f, 'GGUF')
  const liste2 = path.join(tmp, 'liste2.json')
  const panne = path.join(tmp, 'listeur-en-panne')
  const pid2 = path.join(tmp, 'lumen2.pid')
  const [A, B] = ['lumen/lumen-faux-a', 'lumen/lumen-faux-b']
  const ecrireListe2 = (modeles) => writeFileSync(liste2, JSON.stringify({ modeles }))
  const fiche = (nom, chemin, taille, modifie, extra = {}) => ({
    nom, chemin, fichiers: [chemin], taille, modifie, architecture: 'qwen35moe', titre: nom, contexte: 262144, pris_en_charge: true, raison: null, ...extra,
  })
  const ficheA = fiche('lumen-faux-a', fA, 1111111111, '2026-11-25T20:47:00Z', { fichiers: [fA, fA.replace('-00001-of-', '-00002-of-')] })
  const ficheB = fiche('lumen-faux-b', fB, 2222222222, '2026-11-24T08:00:00Z')
  const ficheNon = fiche('lumen-pas-pour-nous', path.join(dossier, 'llama.gguf'), 5, '2026-11-24T08:00:00Z', {
    architecture: 'llama', pris_en_charge: false, raison: 'architecture « llama » non prise en charge',
  })
  ecrireListe2([ficheA, ficheB, ficheNon])
  const env2 = {
    LUMEN_ETAT_DIR: etat2,
    XDG_CONFIG_HOME: path.join(tmp, 'sans-strata'),
    XDG_STATE_HOME: path.join(tmp, 'sans-strata'),
    STRATA_URL: `http://127.0.0.1:${pS2}`,
    STRATA_CMD: 'exit 1',
    LUMEN_MOTEUR_URL: `http://127.0.0.1:${pL2}`,
    // Liste valable 1 s ; « en panne » tant que le fichier témoin existe
    LUMEN_MOTEUR_LISTER_CMD: `[ -e '${panne}' ] && { echo "listeur en panne" >&2; exit 4; }; cat '${liste2}'`,
    LUMEN_CATALOGUE_S: '1',
    // Absent de la liste : ajouté (compatibilité avec l'ancien réglage)
    LUMEN_MOTEUR_MODELE: MODELE,
    // Le modèle choisi : {modele} et {nom} dans la commande, LUMEN_MODELE_CHOISI et LUMEN_NOM_CHOISI dans l'environnement
    LUMEN_MOTEUR_CMD: `echo "choisi=$LUMEN_MODELE_CHOISI nom=$LUMEN_NOM_CHOISI modele=" {modele}; exec ${PY} ${FAUX} --port ${pL2} --nom {nom} --delai 1 --fichier-pid '${pid2}'`,
  }
  const noms = (r) => (r.body.models ?? []).map((m) => m.name).sort().join()
  /** Ids annoncés par le moteur qui écoute sur ce port ('' s'il n'y en a pas). */
  const annonceSur = async (port) => {
    try {
      return (await getJson(`http://127.0.0.1:${port}/v1/models`)).body.data.map((x) => x.id).join()
    } catch {
      return ''
    }
  }
  /** Nombre de faux moteurs vivants sur ce port. */
  const fauxSur = (port) => {
    try {
      return execFileSync('pgrep', ['-f', `faux_moteur.py --port ${port} `]).toString().trim().split('\n').filter(Boolean).length
    } catch {
      return 0
    }
  }
  const vivant = (pid) => {
    try {
      process.kill(pid, 0)
      return true
    } catch {
      return false
    }
  }
  {
    const { base: b3, vite: v3 } = await lancerVite(env2)
    const journal2 = () => (existsSync(path.join(etat2, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat2, 'moteur', 'lumen.log'), 'utf8') : '')
    const demarrages2 = () => journal2().split('\n').filter((l) => l.startsWith('=== ')).length
    const annonce = () => annonceSur(pL2)

    const t = await getJson(`${b3}/lumen/api/tags`)
    verifier('tags : les deux modèles du listeur et LUMEN_MOTEUR_MODELE, pas celui non pris en charge', noms(t) === [A, B, LUMEN].sort().join(), JSON.stringify(t.body))
    const mA = t.body.models?.find((m) => m.name === A)
    verifier('tags : taille et date données par le listeur', mA?.size === 1111111111 && mA?.modified_at === '2026-11-25T20:47:00Z', JSON.stringify(mA))

    const a = await discuter(b3, A, { body: { keep_alive: '30m' } })
    verifier('discussion sur A : le moteur démarre avec A et répond', a.status === 200 && a.content === 'Bonjour de lumen-faux-a !' && (await annonce()) === 'lumen-faux-a', JSON.stringify(a))
    verifier('A lancé avec son fichier ({modele}, {nom}, LUMEN_MODELE_CHOISI, LUMEN_NOM_CHOISI)', journal2().includes(`choisi=${fA} nom=lumen-faux-a modele= ${fA}`), journal2())
    const pidA = Number(readFileSync(pid2, 'utf8'))

    const b = await discuter(b3, B, { body: { keep_alive: '30m' } })
    verifier('discussion sur B : réponse de B', b.status === 200 && b.content === 'Bonjour de lumen-faux-b !', JSON.stringify(b))
    verifier('même port : le moteur annonce maintenant B', (await annonce()) === 'lumen-faux-b')
    verifier('A arrêté : un seul faux moteur vivant', !vivant(pidA) && fauxSur(pL2) === 1, `A vivant : ${vivant(pidA)}, faux moteurs : ${fauxSur(pL2)}`)
    verifier('B lancé avec son fichier (espace et apostrophe bien cités)', journal2().includes(`choisi=${fB} nom=lumen-faux-b modele= ${fB}`), journal2())
    verifier('deux démarrages en tout', demarrages2() === 2, `${demarrages2()}`)
    const ps = await getJson(`${b3}/lumen/api/ps`)
    verifier('ps : seul B est chargé', noms(ps) === B, JSON.stringify(ps.body))

    const c = await discuter(b3, LUMEN, { body: { keep_alive: '30m' } })
    verifier(
      'LUMEN_MOTEUR_MODELE : démarré avec ce fichier, à la place de B',
      c.content === `Bonjour de ${ID_LUMEN} !` && journal2().includes(`choisi=${MODELE} nom=${ID_LUMEN}`) && fauxSur(pL2) === 1,
      JSON.stringify(c),
    )

    // Listeur en panne : la dernière liste reste ; réparé, sa nouvelle liste est prise une fois l'ancienne périmée (1 s)
    writeFileSync(panne, '')
    await sleep(1300)
    verifier('listeur en panne : dernière liste gardée', noms(await getJson(`${b3}/lumen/api/tags`)) === [A, B, LUMEN].sort().join())
    rmSync(panne)
    ecrireListe2([ficheB, ficheNon])
    await sleep(1300)
    verifier('fichier A retiré : liste rafraîchie', noms(await getJson(`${b3}/lumen/api/tags`)) === [B, LUMEN].sort().join())
    const i = await discuter(b3, A)
    verifier('A retiré : 404, le moteur en marche n’est pas arrêté', i.status === 404 && (await annonce()) === ID_LUMEN, JSON.stringify(i))

    v3.kill('SIGTERM')
    verifier('arrêt de Lumen : moteur arrêté', await attendre(async () => v3.exitCode !== null && !(await enLigne(pL2)), 10_000))
  }

  console.log('\n14. Lumen relancé, listeur en panne : dernière liste gardée sur disque')
  {
    writeFileSync(panne, '')
    const { base: b4, vite: v4 } = await lancerVite(env2)
    const t = await getJson(`${b4}/lumen/api/tags`)
    verifier('liste reprise de moteurs.json', noms(t) === [B, LUMEN].sort().join(), JSON.stringify(t.body))
    v4.kill('SIGTERM')
    await attendre(() => v4.exitCode !== null, 5000)
  }

  console.log('\n15. Réglage de mémoire du moteur de Lumen (rapide / econome)')
  {
    const pL3 = await portLibre()
    const etat3 = path.join(tmp, 'etat3')
    const pid3 = path.join(tmp, 'lumen3.pid')
    rmSync(panne, { force: true })
    ecrireListe2([ficheA, ficheB, ficheNon])
    const env3 = {
      ...env2,
      LUMEN_ETAT_DIR: etat3,
      LUMEN_MOTEUR_URL: `http://127.0.0.1:${pL3}`,
      // Le mode : {memoire} dans la commande (annoncé par le faux moteur dans /props) et LUMEN_MEMOIRE dans l'environnement
      LUMEN_MOTEUR_CMD: `echo "memoire_env=$LUMEN_MEMOIRE"; exec ${PY} ${FAUX} --port ${pL3} --nom {nom} --memoire {memoire} --delai 1 --fichier-pid '${pid3}'`,
    }
    const cache3 = () => {
      try {
        return JSON.parse(readFileSync(path.join(etat3, 'moteurs.json'), 'utf8'))
      } catch {
        return {}
      }
    }
    const journal3 = () => (existsSync(path.join(etat3, 'moteur', 'lumen.log')) ? readFileSync(path.join(etat3, 'moteur', 'lumen.log'), 'utf8') : '')
    const modeAnnonce = async () => {
      try {
        return (await getJson(`http://127.0.0.1:${pL3}/props`)).body.lumen_memoire ?? null
      } catch {
        return null
      }
    }
    const lirePid = () => Number(readFileSync(pid3, 'utf8'))

    let { base: b5, vite: v5 } = await lancerVite(env3)
    const reglages = (corps) => (corps === undefined ? getJson(`${b5}/lumen/api/reglages`) : postJson(`${b5}/lumen/api/reglages`, corps))
    const g = await reglages()
    verifier('GET par défaut : rapide', g.status === 200 && g.body.memoire === 'rapide', JSON.stringify(g))
    const inv = await reglages({ memoire: 'turbo' })
    const illisible = await fetch(`${b5}/lumen/api/reglages`, { method: 'POST', body: 'pas du JSON' })
    verifier(
      'POST invalide : 400 avec un message, rien d’enregistré',
      inv.status === 400 && inv.body.error.includes('turbo') && inv.body.error.includes('econome') && illisible.status === 400 && cache3().memoire === undefined,
      JSON.stringify(inv),
    )
    const r1 = await reglages({ memoire: 'econome' })
    verifier('POST econome, moteur arrêté : enregistré, pas de redémarrage', r1.status === 200 && r1.body.memoire === 'econome' && r1.body.redemarrage === false && cache3().memoire === 'econome', JSON.stringify(r1))
    const t = await getJson(`${b5}/lumen/api/tags`)
    verifier('tags : chaque modèle lumen porte le réglage (estimation de l’interface)', t.body.models?.length === 3 && t.body.models.every((m) => m.memoire === 'econome'), JSON.stringify(t.body))
    verifier(
      'moteurs.json : la liste écrite ensuite garde le réglage (rien d’écrasé)',
      await attendre(() => cache3().memoire === 'econome' && cache3().listes?.lumen?.length === 2, 3000),
      JSON.stringify(cache3()),
    )

    v5.kill('SIGTERM')
    await attendre(() => v5.exitCode !== null, 5000)
    ;({ base: b5, vite: v5 } = await lancerVite(env3))
    verifier('relu après relance de Lumen', (await reglages()).body.memoire === 'econome')

    const a = await discuter(b5, A, { body: { keep_alive: '30m' } })
    verifier(
      'démarrage suivant : le moteur reçoit econome ({memoire} et LUMEN_MEMOIRE)',
      a.content === 'Bonjour de lumen-faux-a !' && (await modeAnnonce()) === 'econome' && journal3().includes("--memoire 'econome'") && journal3().includes('memoire_env=econome'),
      `${JSON.stringify(a)}\n${journal3()}`,
    )

    const avant = lirePid()
    const t0 = Date.now()
    const r2 = await reglages({ memoire: 'rapide' })
    verifier(
      'POST rapide pendant qu’il tourne (lancé par Lumen) : redémarré, réponse une fois prêt',
      r2.status === 200 && r2.body.memoire === 'rapide' && r2.body.redemarrage === true && Date.now() - t0 >= 1000 && (await modeAnnonce()) === 'rapide',
      JSON.stringify(r2),
    )
    verifier(
      'nouveau processus avec le même modèle, l’ancien arrêté, un seul faux moteur',
      lirePid() !== avant && !vivant(avant) && fauxSur(pL3) === 1 && (await annonceSur(pL3)) === 'lumen-faux-a' && journal3().includes('memoire_env=rapide'),
      `${avant} → ${lirePid()}, ${fauxSur(pL3)} faux moteur(s)`,
    )
    const ps = await getJson(`${b5}/lumen/api/ps`)
    const exp = Date.parse(ps.body.models?.[0]?.expires_at) - Date.now()
    verifier('après le redémarrage : arrêt pour inactivité toujours programmé (~30 min)', exp > 29 * 60e3 && exp <= 30 * 60e3, JSON.stringify(ps.body))
    const apres = lirePid()
    const r3 = await reglages({ memoire: 'rapide' })
    verifier('même mode : pas de redémarrage', r3.status === 200 && r3.body.redemarrage === false && lirePid() === apres && vivant(apres), JSON.stringify(r3))

    // Lancé hors de Lumen : jamais tué pour un changement de réglage
    await postJson(`${b5}/lumen/api/generate`, { model: A, keep_alive: 0 })
    const ext = spawn(PY, [FAUX, '--port', String(pL3), '--nom', 'lumen-faux-a', '--memoire', 'rapide', '--modele', MODELE], { stdio: 'ignore' })
    procs.push(ext)
    await attendre(() => enLigne(pL3), 10_000)
    const r4 = await reglages({ memoire: 'econome' })
    await sleep(500)
    verifier(
      'lancé hors de Lumen : pas redémarré, une note l’explique',
      r4.status === 200 && r4.body.memoire === 'econome' && r4.body.redemarrage === false && r4.body.note?.includes('hors de Lumen') && ext.exitCode === null && (await modeAnnonce()) === 'rapide',
      JSON.stringify(r4),
    )
    ext.kill('SIGTERM')
    await attendre(() => ext.exitCode !== null, 5000)
    v5.kill('SIGTERM')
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
