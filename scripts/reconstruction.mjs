// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Lumen à jour après un simple « git pull », sans rien faire d'autre.
 *
 * Lumen installé (install.ps1, install.sh) sert l'interface DÉJÀ CONSTRUITE (dist/) avec `vite preview`. Après un
 * « git pull », dist/ restait l'ancienne version tant que personne ne relançait la construction, et node_modules
 * pouvait ne plus correspondre à package-lock.json. Ce module compare des empreintes au démarrage et refait ce qui
 * manque AVANT de servir :
 *
 *   1. Dépendances : empreinte (SHA-256) de package-lock.json comparée à celle de la dernière installation
 *      (node_modules/.lumen-dependances.json ; à défaut, au verrou caché que npm écrit, node_modules/.package-lock.json).
 *      Différente : `npm ci` dans un dossier à part (.lumen-installation/), puis échange avec node_modules. Si npm ci
 *      échoue (hors ligne…), node_modules n'a pas bougé.
 *   2. Interface : empreinte des sources (src/, public/, agent/, stubs/, index.html, vite.config.ts, package.json,
 *      tsconfig.json, .env*) et des dépendances installées, comparée à la marque de dist/ (dist/.lumen-build.json, écrite
 *      par CHAQUE `vite build` : plugin de agent/reconstruction.ts). Différente : `vite build` dans .lumen-dist-nouveau/,
 *      puis échange avec dist/. Si la construction échoue, l'ancien dist/ est servi, avec un avertissement.
 *      Sans `tsc -b` : la vérification des types ne change rien à dist/ (tsconfig : noEmit) ; une erreur de type
 *      bloquerait la mise à jour pour rien sur le PC, et elle se voit sur le Mac (npm run typecheck).
 *   3. Moteur : empreinte de moteur/requirements-<système>.txt comparée à celle du dernier contrôle
 *      (moteur/.venv/.lumen-exigences.json). Différente : outils/controle_installation.py --exigences ; paquets pas aux
 *      versions figées : `pip install --only-binary=:all: -r …` (ce que fait « lumen update »), puis nouveau contrôle.
 *      Rien si le moteur n'est pas installé sur cette machine.
 *   4. Bibliothèques ggml livrées (moteur/ggml/build-<système>-<arch>/) : rien à faire après un pull (le moteur les
 *      charge sur place), mais un pull interrompu (DLL verrouillée par un moteur en marche, sous Windows) laisserait
 *      des fichiers d'une autre version : leurs SHA-256 sont revérifiés quand SHA256SUMS change, avec un avertissement.
 *
 * Pendant le travail, une page « Lumen se met à jour » répond sur le port de Lumen : l'application de bureau
 * (Lumen.exe attend 30 s, Lumen.app une minute) et les lanceurs ouvrent la fenêtre tout de suite, et la page se
 * recharge toute seule quand Lumen est prêt. Journal détaillé : <dossier de Lumen>/build.log (sinon ./build.log).
 *
 * Deux portes d'entrée :
 *   - vite.config.ts (plugin de agent/reconstruction.ts), au démarrage de `vite preview` : marche avec les lanceurs
 *     DÉJÀ installés (lumen.ps1, Lumen.exe, Lumen.app, ~/.lumen/bin/lumen), qui appellent `vite preview` directement.
 *     Si node_modules a été remplacé, ce processus (qui a chargé l'ancien Vite) relance `vite preview` à l'identique et
 *     se contente de le suivre. Sous Windows, les bibliothèques natives qu'il a chargées depuis node_modules (rolldown)
 *     sont verrouillées : elles sont d'abord déplacées dans .lumen-corbeille/ (Windows permet de renommer une DLL en
 *     service, pas de la supprimer), sinon node_modules ne pourrait pas être échangé.
 *   - `node scripts/reconstruction.mjs [--port 4173]`, appelé par les lanceurs récents AVANT `vite preview` : aucun
 *     Vite n'est encore chargé, et une nouvelle dépendance importée par vite.config.ts est installée à temps.
 *   Seulement en mode aperçu : `vite` (développement) et `vite build` ne refont rien.
 *
 * Réglages : LUMEN_RECONSTRUCTION=0 ne fait rien ; LUMEN_RECONSTRUCTION=forcer réessaie tout de suite ce qui a échoué
 * (sinon un nouvel essai attend 30 min, pour ne pas faire patienter chaque lancement). LUMEN_NPM_CLI : npm-cli.js à
 * utiliser (tests). Sans shell : node (process.execPath), npm-cli.js et python.exe sont lancés directement, sous
 * Windows comme sur Mac et Linux.
 *
 *   node scripts/reconstruction.mjs [--port 4173] [--host 127.0.0.1]   prépare (page d'attente sur ce port)
 *   node scripts/reconstruction.mjs --verifier                         dit ce qui serait fait (code 2 : du travail)
 *   node scripts/reconstruction.mjs --sans-attente                     prépare, sans page d'attente
 */
import { execFileSync, spawn } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const VERSION = 1
export const MARQUE = '.lumen-build.json'
const TAMPON_DEPENDANCES = path.join('node_modules', '.lumen-dependances.json')
const TAMPON_GGML = path.join('node_modules', '.lumen-ggml.json')
const ECHECS = path.join('node_modules', '.lumen-echecs.json')
const TAMPON_EXIGENCES = '.lumen-exigences.json' // dans moteur/.venv : refait avec l'environnement
const CORBEILLE = '.lumen-corbeille'
const INSTALLATION = '.lumen-installation'
const DIST_NOUVEAU = '.lumen-dist-nouveau'
const VERROU = '.lumen-reconstruction.verrou'
const NOUVEL_ESSAI_MS = 30 * 60_000

// Ce qui entre dans dist/ : les sources de l'interface, la configuration de Vite et ses plugins (agent/ : voice-assets
// y ajoute des fichiers), les modules de remplacement (stubs/). Pas moteur/, mobile/ ni scripts/.
const SOURCES_FICHIERS = ['index.html', 'vite.config.ts', 'package.json', 'tsconfig.json']
const SOURCES_DOSSIERS = ['src', 'public', 'agent', 'stubs']
const IGNORES = new Set(['Thumbs.db', 'desktop.ini'])

const sha256 = (x) => createHash('sha256').update(x).digest('hex')
const attendre = (ms) => new Promise((r) => setTimeout(r, ms))
const maintenant = () => new Date().toISOString()

function lireJson(fichier) {
  try {
    return JSON.parse(fs.readFileSync(fichier, 'utf8'))
  } catch {
    return null
  }
}

function ecrireJson(fichier, valeur) {
  fs.mkdirSync(path.dirname(fichier), { recursive: true })
  const tmp = `${fichier}.${process.pid}.tmp`
  fs.writeFileSync(tmp, JSON.stringify(valeur, null, 1) + '\n')
  fs.renameSync(tmp, fichier)
}

/** `fichier` est-il dans `dossier` ? (sans tenir compte de la casse sous Windows) */
function estDans(fichier, dossier) {
  const rel = path.relative(dossier, fichier)
  return !!rel && !rel.startsWith('..') && !path.isAbsolute(rel)
}

function processusVivant(pid) {
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return e?.code === 'EPERM'
  }
}

// ─── Empreintes ──────────────────────────────────────────────────────────────────────────────────────────────────

function fichiersSources(racine) {
  const liste = []
  const parcourir = (rel) => {
    let entrees
    try {
      entrees = fs.readdirSync(path.join(racine, rel), { withFileTypes: true })
    } catch {
      return
    }
    for (const e of entrees) {
      // .DS_Store, ._*, fichiers d'éditeurs… : jamais dans dist/, et ils changeraient l'empreinte pour rien
      if (e.name.startsWith('.') || IGNORES.has(e.name)) continue
      const r = `${rel}/${e.name}`
      let dossier = e.isDirectory()
      let fichier = e.isFile()
      if (e.isSymbolicLink()) {
        try {
          const s = fs.statSync(path.join(racine, r))
          dossier = s.isDirectory()
          fichier = s.isFile()
        } catch {
          continue
        }
      }
      if (dossier) parcourir(r)
      else if (fichier) liste.push(r)
    }
  }
  for (const d of SOURCES_DOSSIERS) parcourir(d)
  for (const f of SOURCES_FICHIERS) if (fs.existsSync(path.join(racine, f))) liste.push(f)
  try {
    for (const n of fs.readdirSync(racine)) if (/^\.env(\.|$)/.test(n)) liste.push(n)
  } catch {
    /* racine illisible : empreinte vide */
  }
  return liste.sort()
}

/** Empreinte des sources de l'interface (contenu, pas les dates : un « touch » ne reconstruit rien). */
export function empreinteSources(racine) {
  const h = createHash('sha256').update(`lumen-sources ${VERSION}\n`)
  for (const rel of fichiersSources(racine)) {
    let contenu
    try {
      contenu = fs.readFileSync(path.join(racine, rel))
    } catch {
      continue
    }
    h.update(`${rel}\0${contenu.length}\0`)
    h.update(contenu)
  }
  return h.digest('hex')
}

function plateformeCorrespond(liste, valeur) {
  if (!Array.isArray(liste) || !liste.length) return true
  if (liste.includes(`!${valeur}`)) return false
  const positifs = liste.filter((x) => !String(x).startsWith('!'))
  return !positifs.length || positifs.includes(valeur)
}

/**
 * node_modules correspond-il à package-lock.json ? D'après le verrou caché que npm écrit à chaque installation
 * (node_modules/.package-lock.json) : mêmes paquets, mêmes versions. Sert quand node_modules n'a pas encore notre
 * tampon (installations faites avant ce module, ou par « npm ci » d'install.ps1 / install.sh).
 */
export function verrouCacheConcorde(racine) {
  const lock = lireJson(path.join(racine, 'package-lock.json'))?.packages
  const cache = lireJson(path.join(racine, 'node_modules', '.package-lock.json'))?.packages
  if (!lock || !cache) return false
  for (const [cle, p] of Object.entries(cache)) {
    if (!cle) continue
    const l = lock[cle]
    if (!l || l.version !== p.version || !!l.link !== !!p.link) return false
    if (l.integrity && p.integrity && l.integrity !== p.integrity) return false
  }
  for (const [cle, l] of Object.entries(lock)) {
    if (!cle || cache[cle] || l.inBundle || !cle.includes('node_modules/')) continue
    // Paquets facultatifs d'un autre système (binaires de rolldown pour Linux sur un PC…) : jamais installés ici
    if (l.optional || l.devOptional) {
      if (!l.os && !l.cpu) continue
      if (!plateformeCorrespond(l.os, process.platform) || !plateformeCorrespond(l.cpu, process.arch) || l.libc) continue
    }
    return false
  }
  return true
}

/** Dépendances installées à jour ? `installee` : empreinte du package-lock.json avec lequel node_modules a été installé. */
export function etatDependances(racine, { ecrire = false } = {}) {
  const fichierLock = path.join(racine, 'package-lock.json')
  if (!fs.existsSync(fichierLock)) return { aJour: true, attendue: null, installee: null, raison: null }
  const attendue = sha256(fs.readFileSync(fichierLock))
  if (!fs.existsSync(path.join(racine, 'node_modules', 'vite', 'package.json'))) {
    return { aJour: false, attendue, installee: null, raison: 'node_modules absent ou incomplet' }
  }
  const tampon = lireJson(path.join(racine, TAMPON_DEPENDANCES))
  if (tampon?.empreinte === attendue) return { aJour: true, attendue, installee: attendue, raison: null }
  if (verrouCacheConcorde(racine)) {
    if (ecrire) {
      try {
        ecrireJson(path.join(racine, TAMPON_DEPENDANCES), { empreinte: attendue, date: maintenant(), par: 'verrou de npm' })
      } catch {
        /* lecture seule : on revérifiera */
      }
    }
    return { aJour: true, attendue, installee: attendue, raison: null }
  }
  return {
    aJour: false,
    attendue,
    installee: tampon?.empreinte ?? null,
    raison: tampon ? 'package-lock.json a changé depuis la dernière installation' : 'node_modules ne correspond pas à package-lock.json',
  }
}

/** Empreinte de ce que contiendrait dist/ : sources + dépendances réellement installées. */
export function empreinteConstruction(racine, dependances = etatDependances(racine)) {
  const cle = dependances.aJour ? (dependances.attendue ?? 'sans-verrou') : (dependances.installee ?? 'inconnues')
  return sha256(`lumen-construction ${VERSION}\n${empreinteSources(racine)}\n${cle}\n`)
}

function commitGit(racine) {
  try {
    return execFileSync('git', ['rev-parse', 'HEAD'], { cwd: racine, timeout: 5000, stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true })
      .toString()
      .trim() || null
  } catch {
    return null // pas de git (archive du dépôt) : l'empreinte suffit
  }
}

/** Marque dist/ (ou le dossier de sortie) : ce qui a été construit, depuis quelles sources. */
export function marquerConstruction(racine, sortie, empreinte, par = 'vite build') {
  if (!fs.existsSync(path.join(sortie, 'index.html'))) return false
  try {
    ecrireJson(path.join(sortie, MARQUE), {
      version: VERSION,
      empreinte,
      commit: commitGit(racine),
      construit: maintenant(),
      par,
      node: process.version,
      systeme: `${process.platform}-${process.arch}`,
    })
    return true
  } catch {
    return false
  }
}

// ─── Moteur ──────────────────────────────────────────────────────────────────────────────────────────────────────

function cheminsMoteur(racine) {
  const moteur = path.join(racine, 'moteur')
  const win = process.platform === 'win32'
  const systeme = win ? 'windows' : process.platform === 'darwin' ? 'mac' : 'linux'
  return {
    moteur,
    python: win ? path.join(moteur, '.venv', 'Scripts', 'python.exe') : path.join(moteur, '.venv', 'bin', 'python'),
    exigences: path.join(moteur, `requirements-${systeme}.txt`),
    controle: path.join(moteur, 'outils', 'controle_installation.py'),
    tampon: path.join(moteur, '.venv', TAMPON_EXIGENCES),
  }
}

/** Paquets Python du moteur à revérifier ? (seulement si le moteur est installé sur cette machine) */
export function etatMoteur(racine) {
  const c = cheminsMoteur(racine)
  if (![c.python, c.exigences, c.controle].every((f) => fs.existsSync(f))) return { ...c, installe: false, aVerifier: false, empreinte: null }
  const empreinte = sha256(fs.readFileSync(c.exigences))
  return { ...c, installe: true, aVerifier: lireJson(c.tampon)?.empreinte !== empreinte, empreinte }
}

/** Bibliothèques ggml livrées pour ce système : fichiers conformes à leur SHA256SUMS ? */
export function etatGgml(racine, { ecrire = false } = {}) {
  const systeme = process.platform === 'win32' ? 'windows' : process.platform === 'darwin' ? 'darwin' : 'linux'
  const base = path.join(racine, 'moteur', 'ggml')
  let dossiers = []
  try {
    dossiers = fs.readdirSync(base).filter((n) => new RegExp(`^build-${systeme}-(x64|arm64)$`).test(n))
  } catch {
    return { problemes: [] }
  }
  const fichierTampon = path.join(racine, TAMPON_GGML)
  const tampon = lireJson(fichierTampon) ?? {}
  const verifies = {}
  const problemes = []
  for (const d of dossiers) {
    let texte
    try {
      texte = fs.readFileSync(path.join(base, d, 'SHA256SUMS'), 'utf8')
    } catch {
      continue
    }
    const h = sha256(texte)
    if (tampon[d] === h) {
      verifies[d] = h
      continue
    }
    const faux = []
    for (const ligne of texte.split(/\r?\n/)) {
      const m = /^([0-9a-f]{64})\s+\*?(.+)$/i.exec(ligne.trim())
      if (!m) continue
      let reel = null
      try {
        reel = sha256(fs.readFileSync(path.join(base, d, m[2].trim())))
      } catch {
        /* absent */
      }
      if (reel !== m[1].toLowerCase()) faux.push(m[2].trim())
    }
    if (faux.length) problemes.push({ dossier: d, fichiers: faux })
    else verifies[d] = h
  }
  if (ecrire && JSON.stringify(verifies) !== JSON.stringify(tampon) && fs.existsSync(path.join(racine, 'node_modules'))) {
    try {
      ecrireJson(fichierTampon, verifies)
    } catch {
      /* on revérifiera */
    }
  }
  return { problemes }
}

// ─── Diagnostic ──────────────────────────────────────────────────────────────────────────────────────────────────

/** Ce qui est à jour et ce qui est à refaire (rien n'est modifié, sauf des tampons si `ecrire`). */
export function diagnostiquer(racine, { ecrire = false } = {}) {
  racine = path.resolve(racine)
  const dependances = etatDependances(racine, { ecrire })
  const empreinte = empreinteConstruction(racine, dependances)
  const dist = path.join(racine, 'dist')
  const presente = fs.existsSync(path.join(dist, 'index.html'))
  const marque = presente ? lireJson(path.join(dist, MARQUE)) : null
  const aConstruire = !presente || marque?.empreinte !== empreinte
  const raison = !presente
    ? 'dist/ absent'
    : !marque
      ? 'dist/ construit sans marque (avant cette vérification)'
      : aConstruire
        ? 'sources changées depuis la dernière construction'
        : null
  const moteur = etatMoteur(racine)
  const ggml = etatGgml(racine, { ecrire })
  return {
    racine,
    dependances,
    interface: { aConstruire, empreinte, raison, marque },
    moteur,
    ggml,
    travail: !dependances.aJour || aConstruire || moteur.aVerifier,
  }
}

// ─── Échecs récents (pas d'attente à chaque lancement pour un essai voué à échouer) ─────────────────────────────

function echecRecent(racine, etape, empreinte) {
  const e = lireJson(path.join(racine, ECHECS))?.[etape]
  if (!e || e.empreinte !== empreinte) return null
  const depuis = Date.now() - Date.parse(e.date)
  return depuis >= 0 && depuis < NOUVEL_ESSAI_MS ? Math.max(1, Math.round(depuis / 60_000)) : null
}

function noterEchec(racine, etape, empreinte) {
  const f = path.join(racine, ECHECS)
  try {
    if (!fs.existsSync(path.join(racine, 'node_modules'))) return
    ecrireJson(f, { ...(lireJson(f) ?? {}), [etape]: { empreinte, date: maintenant() } })
  } catch {
    /* sans mémoire des échecs : un nouvel essai au prochain lancement */
  }
}

function effacerEchec(racine, etape) {
  const f = path.join(racine, ECHECS)
  const e = lireJson(f)
  if (!e?.[etape]) return
  delete e[etape]
  try {
    ecrireJson(f, e)
  } catch {
    /* sans effet */
  }
}

// ─── Fichiers : corbeille, renommages patients (Windows) ────────────────────────────────────────────────────────

/** Déplace `chemin` dans .lumen-corbeille/ (même disque : un simple renommage) ; rend son nouveau chemin, ou null. */
function ranger(racine, chemin) {
  const corbeille = path.join(racine, CORBEILLE)
  const dest = path.join(corbeille, `${Date.now()}-${randomBytes(3).toString('hex')}-${path.basename(chemin)}`)
  for (let i = 0; i < 2; i++) {
    try {
      fs.mkdirSync(corbeille, { recursive: true })
      fs.renameSync(chemin, dest)
      return dest
    } catch {
      /* corbeille retirée entre-temps par un autre lancement : un second essai */
    }
  }
  return null
}

/** Renommage avec quelques essais : sous Windows, un antivirus ou l'indexation tiennent parfois un fichier un instant. */
async function renommer(de, vers, essais = 12) {
  for (let i = 0; ; i++) {
    try {
      fs.mkdirSync(path.dirname(vers), { recursive: true })
      fs.renameSync(de, vers)
      return true
    } catch (e) {
      const passager = ['EPERM', 'EACCES', 'EBUSY', 'ENOTEMPTY', 'EEXIST'].includes(e?.code) || (e?.code === 'ENOENT' && fs.existsSync(de))
      if (i >= essais - 1 || !passager) return false
      await attendre(250)
    }
  }
}

async function rangerAvecEssais(racine, chemin) {
  const dest = path.join(racine, CORBEILLE, `${Date.now()}-${randomBytes(3).toString('hex')}-${path.basename(chemin)}`)
  return (await renommer(chemin, dest)) ? dest : null
}

/** Vide la corbeille sans attendre (ce qui est encore en service, une DLL chargée, reste pour la fois suivante). */
function viderCorbeille(racine) {
  const corbeille = path.join(racine, CORBEILLE)
  let noms
  try {
    noms = fs.readdirSync(corbeille)
  } catch {
    return Promise.resolve()
  }
  return Promise.all(
    noms.map((n) => fs.promises.rm(path.join(corbeille, n), { recursive: true, force: true, maxRetries: 2 }).catch(() => {})),
  ).then(() => fs.promises.rmdir(corbeille).catch(() => {}))
}

/** Restes d'une mise à jour interrompue (arrêt brutal) : rangés, sauf si une autre mise à jour est en cours. */
function rangerRestes(racine) {
  const v = lireJson(path.join(racine, VERROU))
  if (v?.pid && v.pid !== process.pid && processusVivant(v.pid)) return false
  for (const nom of [INSTALLATION, DIST_NOUVEAU]) if (fs.existsSync(path.join(racine, nom))) ranger(racine, path.join(racine, nom))
  return true
}

/**
 * Bibliothèques natives chargées par CE processus depuis `dossier` (le binaire de rolldown, chargé par Vite) : sous
 * Windows, elles empêchent de renommer node_modules tant qu'elles sont là.
 */
export function bibliothequesChargees(dossier) {
  try {
    const rapport = process.report
    const avant = rapport.excludeNetwork
    try {
      rapport.excludeNetwork = true // pas de résolution DNS des sockets ouverts : le rapport reste instantané
    } catch {
      /* Node sans cette option */
    }
    const objets = rapport.getReport().sharedObjects ?? []
    try {
      rapport.excludeNetwork = avant
    } catch {
      /* idem */
    }
    return objets
      .filter((p) => typeof p === 'string')
      .map((p) => p.replace(/^\\\\\?\\/, ''))
      .filter((p) => estDans(p, dossier))
  } catch {
    return []
  }
}

/** Déplace ces fichiers dans la corbeille (Windows permet de renommer une DLL en service) ; null si l'un résiste. */
export function deplacerBibliotheques(racine, fichiers) {
  const deplaces = []
  if (!fichiers.length) return deplaces
  const dossier = path.join(racine, CORBEILLE, `${Date.now()}-${randomBytes(3).toString('hex')}-natifs`)
  try {
    fs.mkdirSync(dossier, { recursive: true })
    fichiers.forEach((f, i) => {
      const dest = path.join(dossier, `${i}-${path.basename(f)}`)
      fs.renameSync(f, dest)
      deplaces.push({ de: f, vers: dest })
    })
    return deplaces
  } catch {
    remettreBibliotheques(deplaces)
    return null
  }
}

export function remettreBibliotheques(deplaces) {
  for (const { de, vers } of [...deplaces].reverse()) {
    try {
      fs.mkdirSync(path.dirname(de), { recursive: true })
      fs.renameSync(vers, de)
    } catch {
      /* au mieux */
    }
  }
}

/**
 * Liens de node_modules (paquets « file: ») après le déplacement depuis .lumen-installation/ : sous Windows, npm en
 * fait des jonctions à chemin ABSOLU, qui visaient le dossier d'installation ; elles sont refaites vers la racine. Les
 * liens relatifs (Mac, Linux) restent justes tels quels.
 */
export function reparerLiens(nodeModules, avant, apres) {
  const corriges = []
  const formes = [avant]
  try {
    const reel = fs.realpathSync(avant)
    if (reel !== avant) formes.push(reel)
  } catch {
    /* dossier déjà parti : la forme donnée suffit */
  }
  const corriger = (lien) => {
    let cible
    try {
      cible = fs.readlinkSync(lien)
    } catch {
      return
    }
    const nette = cible.replace(/^\\\\\?\\|^\\\?\?\\/, '')
    const base = path.isAbsolute(nette) ? formes.find((f) => estDans(nette, f)) : null
    if (!base) return
    const nouvelle = path.join(apres, path.relative(base, nette))
    try {
      try {
        fs.unlinkSync(lien)
      } catch {
        fs.rmdirSync(lien) // jonction Windows : retirée sans toucher à sa cible
      }
      fs.symlinkSync(nouvelle, lien, process.platform === 'win32' ? 'junction' : 'dir')
      corriges.push(lien)
    } catch {
      /* au mieux : le contrôle de la construction dira s'il manque quelque chose */
    }
  }
  const visiter = (dossier, profondeur) => {
    let entrees
    try {
      entrees = fs.readdirSync(dossier, { withFileTypes: true })
    } catch {
      return
    }
    for (const e of entrees) {
      if (e.name === '.bin' || e.name === '.cache' || e.name === '.vite') continue
      const p = path.join(dossier, e.name)
      if (e.isSymbolicLink()) corriger(p)
      else if (e.isDirectory() && e.name.startsWith('@')) visiter(p, profondeur)
      else if (e.isDirectory() && profondeur < 4) visiter(path.join(p, 'node_modules'), profondeur + 1)
    }
  }
  visiter(nodeModules, 0)
  return corriges
}

// ─── Programmes lancés (sans shell) ─────────────────────────────────────────────────────────────────────────────

function envEnfant(env, ajouts = {}) {
  const e = { ...env, NO_COLOR: '1', FORCE_COLOR: '0', ...ajouts }
  // vite preview a mis NODE_ENV=production : npm ci n'installerait pas les devDependencies (Vite lui-même)
  delete e.NODE_ENV
  return e
}

function commandeNpm(env) {
  if (env.LUMEN_NPM_CLI) return { cmd: process.execPath, prefixe: [env.LUMEN_NPM_CLI], shell: false }
  let dossierNode = path.dirname(process.execPath)
  try {
    dossierNode = path.dirname(fs.realpathSync(process.execPath))
  } catch {
    /* tel quel */
  }
  const candidats = [
    path.join(dossierNode, 'node_modules', 'npm', 'bin', 'npm-cli.js'), // Windows (Node portable de Lumen, ou MSI)
    path.join(dossierNode, '..', 'lib', 'node_modules', 'npm', 'bin', 'npm-cli.js'), // Mac, Linux
  ]
  if (env.npm_execpath && /npm-cli\.c?js$/.test(env.npm_execpath)) candidats.push(env.npm_execpath)
  for (const c of candidats) if (fs.existsSync(c)) return { cmd: process.execPath, prefixe: [c], shell: false }
  // Dernier recours : npm du PATH (npm.cmd demande un shell depuis Node 20.12 ; arguments fixes, sans rien d'extérieur)
  return process.platform === 'win32' ? { cmd: 'npm.cmd', prefixe: [], shell: true } : { cmd: 'npm', prefixe: [], shell: false }
}

/** Lance un programme, sortie dans le journal ; { code, sortie } (sortie : seulement avec `capturer`). */
function executer(cmd, args, { cwd, journal, env = process.env, delaiMs = 20 * 60_000, signaux, capturer = false, shell = false } = {}) {
  return new Promise((resolve) => {
    let fd = null
    if (journal) {
      try {
        fd = fs.openSync(journal, 'a')
        fs.writeSync(fd, `\n── ${maintenant()} · ${[cmd, ...args].join(' ')} (dans ${cwd})\n`)
      } catch {
        fd = null
      }
    }
    let sortie = ''
    let fini = false
    let minuterie = null
    const terminer = (code) => {
      if (fini) return
      fini = true
      clearTimeout(minuterie)
      if (signaux) signaux.enfant = null
      if (fd !== null) {
        try {
          fs.writeSync(fd, `── code de sortie : ${code}\n`)
          fs.closeSync(fd)
        } catch {
          /* journal fermé */
        }
      }
      resolve({ code, sortie: sortie.trim() })
    }
    let enfant
    try {
      enfant = spawn(cmd, args, {
        cwd,
        env,
        shell,
        windowsHide: true, // pas de fenêtre de console sous Windows (Lumen.exe n'en a pas)
        stdio: ['ignore', capturer ? 'pipe' : (fd ?? 'ignore'), capturer ? 'pipe' : (fd ?? 'ignore')],
      })
    } catch (e) {
      if (fd !== null) {
        try {
          fs.writeSync(fd, `── impossible de lancer : ${e?.message ?? e}\n`)
        } catch {
          /* idem */
        }
      }
      terminer(-1)
      return
    }
    if (capturer) {
      const recevoir = (d) => {
        sortie += d
        if (fd !== null) {
          try {
            fs.writeSync(fd, d)
          } catch {
            /* idem */
          }
        }
      }
      enfant.stdout?.on('data', recevoir)
      enfant.stderr?.on('data', recevoir)
    }
    if (signaux) signaux.enfant = enfant
    minuterie = setTimeout(() => {
      if (fd !== null) {
        try {
          fs.writeSync(fd, `── délai dépassé (${Math.round(delaiMs / 60_000)} min) : arrêt\n`)
        } catch {
          /* idem */
        }
      }
      try {
        enfant.kill()
      } catch {
        /* déjà fini */
      }
    }, delaiMs)
    enfant.on('error', (e) => {
      if (fd !== null) {
        try {
          fs.writeSync(fd, `── erreur : ${e?.message ?? e}\n`)
        } catch {
          /* idem */
        }
      }
      terminer(-1)
    })
    enfant.on('close', (code) => terminer(code ?? -1))
  })
}

// ─── Page d'attente ─────────────────────────────────────────────────────────────────────────────────────────────

const echapper = (t) => String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c])

function pageAttente(etape) {
  return `<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lumen se met à jour…</title><noscript><meta http-equiv="refresh" content="3"></noscript>
<style>html,body{height:100%;margin:0}body{display:flex;align-items:center;justify-content:center;background:#100f0e;color:#ede8e3;font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.c{text-align:center;max-width:32rem;padding:2rem}.l{width:56px;height:56px;margin:0 auto 1.3rem;border-radius:15px;background:linear-gradient(135deg,#FFCC80,#FF7340);animation:p 1.6s ease-in-out infinite}
@keyframes p{50%{opacity:.55;transform:scale(.93)}}h1{font-size:1.3rem;font-weight:600;margin:0 0 .5rem}p{margin:.25rem 0;color:#a29c95}#etape{color:#ede8e3}</style></head>
<body><div class="c"><div class="l"></div><h1>Lumen se met à jour</h1><p id="etape">${echapper(etape)}</p>
<p>Une nouvelle version vient d’arriver : elle est préparée une seule fois, puis Lumen s’ouvre tout seul.</p></div>
<script>(function(){function suivre(){fetch('/',{cache:'no-store'}).then(function(r){if(!r.headers.get('X-Lumen-Attente')){location.reload();return}
var e=r.headers.get('X-Lumen-Etape');if(e)document.getElementById('etape').textContent=decodeURIComponent(e);setTimeout(suivre,1500)})
.catch(function(){setTimeout(suivre,1500)})}setTimeout(suivre,1500)})()</script></body></html>`
}

/** Page « Lumen se met à jour » sur le port de Lumen ; null si impossible, { occupe: true } si un autre Lumen y est. */
async function ouvrirAttente(port, hote) {
  let etape = 'Préparation de la nouvelle version…'
  const serveur = http.createServer((req, res) => {
    const chemin = (req.url ?? '/').split('?')[0]
    const entetes = { 'Cache-Control': 'no-store', Connection: 'close', 'X-Lumen-Attente': '1', 'X-Lumen-Etape': encodeURIComponent(etape) }
    if (chemin !== '/' && chemin !== '/index.html') {
      res.writeHead(503, { ...entetes, 'Retry-After': '5', 'Content-Type': 'text/plain; charset=utf-8' })
      res.end('Lumen se met à jour : réessayez dans un instant.\n')
      return
    }
    res.writeHead(200, { ...entetes, 'Content-Type': 'text/html; charset=utf-8' })
    res.end(req.method === 'HEAD' ? undefined : pageAttente(etape))
  })
  serveur.keepAliveTimeout = 500
  const ouvert = await new Promise((resolve) => {
    serveur.once('error', (e) => resolve(e?.code ?? 'erreur'))
    serveur.listen(port, hote || '127.0.0.1', () => resolve(true))
  })
  if (ouvert === 'EADDRINUSE') return { occupe: true }
  if (ouvert !== true) return null
  return {
    port,
    etape(t) {
      etape = t
    },
    fermer: () =>
      new Promise((r) => {
        serveur.close(() => r())
        serveur.closeAllConnections?.()
      }),
  }
}

// ─── Verrou (deux lancements en même temps ne reconstruisent pas le même dossier) ───────────────────────────────

async function prendreVerrou(racine, dire, attenteMaxMs = 45 * 60_000) {
  const f = path.join(racine, VERROU)
  const debut = Date.now()
  let attendu = false
  for (;;) {
    try {
      const fd = fs.openSync(f, 'wx')
      fs.writeSync(fd, JSON.stringify({ pid: process.pid, debut: maintenant() }))
      fs.closeSync(fd)
      return {
        attendu,
        liberer() {
          try {
            if (lireJson(f)?.pid === process.pid) fs.unlinkSync(f)
          } catch {
            /* déjà retiré */
          }
        },
      }
    } catch (e) {
      if (e?.code !== 'EEXIST') return { attendu, liberer() {} } // dossier en lecture seule : sans verrou
    }
    const v = lireJson(f)
    let age = 0
    try {
      age = Date.now() - fs.statSync(f).mtimeMs
    } catch {
      continue
    }
    if (!v?.pid || v.pid === process.pid || !processusVivant(v.pid) || age > 60 * 60_000) {
      try {
        fs.unlinkSync(f) // reste d'un lancement arrêté net
      } catch {
        /* un autre l'a pris entre-temps */
      }
      continue
    }
    if (Date.now() - debut > attenteMaxMs) return null
    if (!attendu) dire('Une autre mise à jour de Lumen est en cours dans ce dossier : attente de sa fin…')
    attendu = true
    await attendre(1000)
  }
}

function surveillerSignaux() {
  const etat = { annule: false, enfant: null, liberer() {} }
  const noms = ['SIGINT', 'SIGTERM', 'SIGHUP', ...(process.platform === 'win32' ? ['SIGBREAK'] : [])]
  const sur = () => {
    etat.annule = true
    try {
      etat.enfant?.kill()
    } catch {
      /* déjà fini */
    }
  }
  for (const n of noms) process.on(n, sur)
  etat.liberer = () => {
    for (const n of noms) process.off(n, sur)
  }
  return etat
}

// ─── Étapes ─────────────────────────────────────────────────────────────────────────────────────────────────────

/** npm ci dans .lumen-installation/, puis échange avec node_modules ; node_modules intact si quoi que ce soit échoue. */
async function installerDependances(racine, ctx) {
  const staging = path.join(racine, INSTALLATION)
  if (fs.existsSync(staging)) ranger(racine, staging)
  try {
    fs.mkdirSync(staging, { recursive: true })
    for (const f of ['package.json', 'package-lock.json', '.npmrc']) {
      if (fs.existsSync(path.join(racine, f))) fs.copyFileSync(path.join(racine, f), path.join(staging, f))
    }
    if (fs.existsSync(path.join(racine, 'stubs'))) fs.cpSync(path.join(racine, 'stubs'), path.join(staging, 'stubs'), { recursive: true })
  } catch (e) {
    ctx.journaliser(`Préparation de ${INSTALLATION} impossible : ${e?.message ?? e}`)
    ranger(racine, staging)
    return false
  }
  const npm = commandeNpm(ctx.env)
  const r = await executer(npm.cmd, [...npm.prefixe, 'ci', '--include=dev', '--no-audit', '--no-fund', '--loglevel=error'], {
    cwd: staging,
    journal: ctx.journal,
    env: envEnfant(ctx.env),
    delaiMs: 30 * 60_000,
    signaux: ctx.signaux,
    shell: npm.shell,
  })
  const nouveau = path.join(staging, 'node_modules')
  if (r.code !== 0 || ctx.signaux.annule || !fs.existsSync(path.join(nouveau, 'vite', 'package.json'))) {
    ranger(racine, staging)
    return false
  }
  // Échange. Sous Windows, ce processus (Vite) tient ses bibliothèques natives : elles partent d'abord dans la corbeille.
  const nm = path.join(racine, 'node_modules')
  const natifs = process.platform === 'win32' ? (ctx.bibliotheques ?? bibliothequesChargees(nm)) : (ctx.bibliotheques ?? [])
  const deplaces = deplacerBibliotheques(racine, natifs)
  if (!deplaces) {
    ctx.journaliser('node_modules est utilisé (bibliothèque native impossible à déplacer) : échange abandonné.')
    ranger(racine, staging)
    return false
  }
  let ancien = null
  if (fs.existsSync(nm)) {
    ancien = await rangerAvecEssais(racine, nm)
    if (!ancien) {
      remettreBibliotheques(deplaces)
      ctx.journaliser('node_modules est utilisé par un autre programme : échange abandonné (ancien node_modules gardé).')
      ranger(racine, staging)
      return false
    }
  }
  if (!(await renommer(nouveau, nm))) {
    if (ancien) await renommer(ancien, nm)
    remettreBibliotheques(deplaces)
    ctx.journaliser('Mise en place du nouveau node_modules impossible : ancien node_modules remis.')
    ranger(racine, staging)
    return false
  }
  const liens = reparerLiens(nm, staging, racine)
  if (liens.length) ctx.journaliser(`Liens refaits vers ${racine} : ${liens.map((l) => path.relative(racine, l)).join(', ')}`)
  try {
    ecrireJson(path.join(racine, TAMPON_DEPENDANCES), { empreinte: ctx.attendue, date: maintenant(), par: 'npm ci' })
  } catch {
    /* le verrou de npm servira de repère */
  }
  ranger(racine, staging)
  return true
}

/** vite build dans .lumen-dist-nouveau/, puis échange avec dist/ ; dist/ intact si quoi que ce soit échoue. */
async function construireInterface(racine, empreinte, ctx) {
  const vite = path.join(racine, 'node_modules', 'vite', 'bin', 'vite.js')
  if (!fs.existsSync(vite)) {
    ctx.journaliser(`${vite} introuvable : construction impossible.`)
    return false
  }
  const nouveau = path.join(racine, DIST_NOUVEAU)
  if (fs.existsSync(nouveau)) ranger(racine, nouveau)
  const r = await executer(process.execPath, [vite, 'build', '--outDir', DIST_NOUVEAU, '--emptyOutDir'], {
    cwd: racine,
    journal: ctx.journal,
    env: envEnfant(ctx.env),
    delaiMs: 20 * 60_000,
    signaux: ctx.signaux,
  })
  if (r.code !== 0 || ctx.signaux.annule || !fs.existsSync(path.join(nouveau, 'index.html'))) {
    if (fs.existsSync(nouveau)) ranger(racine, nouveau)
    return false
  }
  marquerConstruction(racine, nouveau, empreinte, 'reconstruction au lancement')
  const dist = path.join(racine, 'dist')
  let ancien = null
  if (fs.existsSync(dist)) {
    ancien = await rangerAvecEssais(racine, dist)
    if (!ancien) {
      ctx.journaliser('dist/ est utilisé par un autre programme : ancienne version gardée.')
      ranger(racine, nouveau)
      return false
    }
  }
  if (!(await renommer(nouveau, dist))) {
    if (ancien) await renommer(ancien, dist)
    ctx.journaliser('Mise en place du nouveau dist/ impossible : ancienne version remise.')
    ranger(racine, nouveau)
    return false
  }
  return true
}

/** Contrôle des paquets du moteur, puis pip install s'ils ne sont pas aux versions figées. */
async function mettreAJourMoteur(m, ctx) {
  const env = { ...ctx.env, PYTHONUTF8: '1' }
  const controler = () =>
    executer(m.python, [m.controle, '--exigences', m.exigences], { cwd: m.moteur, journal: ctx.journal, env, capturer: true, delaiMs: 120_000, signaux: ctx.signaux })
  let r = await controler()
  const noter = () => {
    try {
      ecrireJson(m.tampon, { empreinte: m.empreinte, date: maintenant() })
    } catch {
      /* on recontrôlera */
    }
  }
  if (r.code === 0) {
    noter()
    return { ok: true, installe: false }
  }
  if (r.code !== 1 || ctx.signaux.annule) return { ok: false, message: r.sortie || 'contrôle des paquets du moteur impossible' }
  ctx.dire(`Paquets du moteur à mettre à jour (${r.sortie.split('\n').pop()}) : pip install…`)
  ctx.attente?.etape('Mise à jour des paquets Python du moteur…')
  await executer(m.python, ['-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--only-binary=:all:', '-r', m.exigences], {
    cwd: m.moteur,
    journal: ctx.journal,
    env,
    delaiMs: 20 * 60_000,
    signaux: ctx.signaux,
  })
  if (ctx.signaux.annule) return { ok: false, message: 'interrompu' }
  r = await controler()
  if (r.code === 0) {
    noter()
    return { ok: true, installe: true }
  }
  return { ok: false, message: r.sortie || 'paquets du moteur toujours pas aux bonnes versions' }
}

// ─── Préparation ────────────────────────────────────────────────────────────────────────────────────────────────

/** Dossier de Lumen installé ($LumenHome, ~/.lumen) : celui qui contient app/ et le lanceur ; null pour un dépôt. */
export function dossierLumen(racine, env = process.env) {
  if (env.LUMEN_HOME) return env.LUMEN_HOME
  const parent = path.dirname(racine)
  if (path.basename(racine).toLowerCase() !== 'app') return null
  return ['lumen.ps1', 'lumen.cmd', 'Lumen.ini', path.join('bin', 'lumen')].some((f) => fs.existsSync(path.join(parent, f))) ? parent : null
}

/**
 * Remet Lumen à jour avant de le servir (voir l'en-tête). Ne lève jamais : au pire, l'ancienne version est servie.
 * Options : racine, port et hote (page d'attente), journal, dansVite (appelé par vite preview : remplacement des
 * bibliothèques natives sous Windows, et `relancer` si node_modules a changé), env, log, avertir.
 * Rend { fait, echecs, avertissements, relancer, annule, journal, nettoyage }.
 */
export async function preparer(o = {}) {
  const racine = path.resolve(o.racine ?? process.cwd())
  const env = o.env ?? process.env
  const dire = o.log ?? ((m) => console.log(`[Lumen] ${m}`))
  const avertir = o.avertir ?? ((m) => console.warn(`[Lumen] ATTENTION : ${m}`))
  const resultat = { fait: [], echecs: [], avertissements: [], relancer: false, annule: false, journal: null, nettoyage: Promise.resolve() }
  if (env.LUMEN_RECONSTRUCTION === '0') return resultat
  const forcer = env.LUMEN_RECONSTRUCTION === 'forcer'
  const relance = env.LUMEN_RECONSTRUCTION_RELANCE === '1'
  const prevenir = (m) => {
    resultat.avertissements.push(m)
    avertir(m)
  }

  let diag
  try {
    if (rangerRestes(racine) && o.nettoyer !== false) resultat.nettoyage = viderCorbeille(racine)
    diag = diagnostiquer(racine, { ecrire: true })
  } catch (e) {
    prevenir(`vérification de la version impossible (${e?.message ?? e}) : Lumen est servi tel quel.`)
    return resultat
  }
  for (const p of diag.ggml.problemes) {
    prevenir(
      `bibliothèques de calcul moteur/ggml/${p.dossier} différentes de leur SHA256SUMS (${p.fichiers.slice(0, 3).join(', ')}` +
        `${p.fichiers.length > 3 ? '…' : ''}) : « git pull » interrompu ? Fermez Lumen (le moteur tient ces fichiers), puis relancez « git pull » ou « lumen update ».`,
    )
  }
  if (!diag.travail) return resultat

  const home = dossierLumen(racine, env)
  const journal = o.journal ?? path.join(home ?? racine, 'build.log')
  resultat.journal = journal
  // Quelque chose à faire vraiment ? (un essai raté il y a moins de 30 min n'est pas refait : juste l'avertissement)
  const essayable = (etape, empreinte) => forcer || !echecRecent(racine, etape, empreinte)
  const actif =
    (!diag.dependances.aJour && !relance && essayable('dependances', diag.dependances.attendue)) ||
    (diag.interface.aConstruire && essayable('construction', diag.interface.empreinte)) ||
    (diag.moteur.aVerifier && essayable('moteur', diag.moteur.empreinte))
  const attente = o.port && actif ? await ouvrirAttente(o.port, o.hote) : null
  if (attente?.occupe) {
    // Un autre Lumen sert déjà ce port (Vite ne pourra pas s'y installer) : rien n'est changé sous ses pieds
    dire(`Le port ${o.port} est déjà pris (un autre Lumen tourne ?) : pas de mise à jour maintenant.`)
    return resultat
  }
  const verrou = await prendreVerrou(racine, dire)
  const signaux = surveillerSignaux()
  try {
    if (!verrou) {
      prevenir('une autre mise à jour de Lumen ne finit pas : Lumen est servi tel quel.')
      return resultat
    }
    if (verrou.attendu) diag = diagnostiquer(racine, { ecrire: true }) // l'autre lancement a peut-être tout fait
    if (!diag.travail) return resultat
    // Journal refait à chaque essai ; gardé quand rien n'est essayé (il dit pourquoi le dernier essai a échoué)
    if (actif) {
      try {
        fs.mkdirSync(path.dirname(journal), { recursive: true })
        const raisons = [diag.dependances.raison, diag.interface.raison, diag.moteur.aVerifier ? 'exigences du moteur à revérifier' : null].filter(Boolean)
        fs.writeFileSync(journal, `Lumen : mise à jour au lancement, le ${new Date().toLocaleString('fr-FR')} (${racine})\nRaisons : ${raisons.join(' ; ')}\n`)
      } catch {
        /* sans journal */
      }
    }
    const ctx = {
      env,
      journal,
      signaux,
      attente,
      dire,
      bibliotheques: o.bibliotheques,
      journaliser: (m) => {
        try {
          fs.appendFileSync(journal, `── ${m}\n`)
        } catch {
          /* idem */
        }
      },
    }
    const debut = Date.now()
    if (actif) dire(`Nouvelle version détectée : Lumen se prépare avant de s'ouvrir (journal : ${journal}).`)

    // 1. Dépendances
    if (!diag.dependances.aJour) {
      const attendue = diag.dependances.attendue
      const depuis = forcer ? null : echecRecent(racine, 'dependances', attendue)
      if (relance) {
        prevenir(`les dépendances ne correspondent toujours pas à package-lock.json (${diag.dependances.raison}) : « lumen update » les réinstallera.`)
      } else if (depuis) {
        prevenir(`l'installation des nouvelles dépendances a échoué il y a ${depuis} min : nouvel essai dans moins de 30 min, ou tout de suite avec « lumen update ».`)
      } else {
        dire(`Dépendances à mettre à jour (${diag.dependances.raison}) : npm ci…`)
        attente?.etape('Installation des nouvelles dépendances (npm ci)…')
        if (await installerDependances(racine, { ...ctx, attendue })) {
          resultat.fait.push('dependances')
          resultat.relancer = !!o.dansVite
          effacerEchec(racine, 'dependances')
          dire('Dépendances installées.')
        } else if (!signaux.annule) {
          resultat.echecs.push('dependances')
          noterEchec(racine, 'dependances', attendue)
          prevenir(`npm ci a échoué (réseau ?) : les anciennes dépendances sont gardées. Détails : ${journal}`)
        }
      }
      if (!signaux.annule) diag = diagnostiquer(racine, { ecrire: true }) // l'empreinte de l'interface suit les dépendances
    }

    // 2. Interface
    if (!signaux.annule && diag.interface.aConstruire) {
      const empreinte = diag.interface.empreinte
      const depuis = forcer ? null : echecRecent(racine, 'construction', empreinte)
      if (depuis) {
        prevenir(
          `la construction de cette version a échoué il y a ${depuis} min : l'ancienne interface est servie (détails : ${journal}). ` +
            'Nouvel essai dans moins de 30 min, ou tout de suite avec « lumen update ».',
        )
      } else {
        dire(`Interface à reconstruire (${diag.interface.raison}) : vite build…`)
        attente?.etape('Construction de la nouvelle interface (une minute environ)…')
        const t = Date.now()
        if (await construireInterface(racine, empreinte, ctx)) {
          resultat.fait.push('interface')
          effacerEchec(racine, 'construction')
          dire(`Interface reconstruite en ${Math.round((Date.now() - t) / 1000)} s.`)
        } else if (!signaux.annule) {
          resultat.echecs.push('interface')
          noterEchec(racine, 'construction', empreinte)
          const ancienne = fs.existsSync(path.join(racine, 'dist', 'index.html'))
          prevenir(
            `la nouvelle version de l'interface n'a pas pu être construite : ${ancienne ? "l'ancienne version est servie" : 'aucune interface à servir'}. ` +
              `Détails : ${journal}. Nouvel essai au prochain lancement (après 30 min), ou tout de suite avec « lumen update ».`,
          )
          attente?.etape(ancienne ? 'La mise à jour a échoué : l’ancienne version de Lumen s’ouvre (détails : build.log).' : 'La mise à jour a échoué (détails : build.log).')
          if (attente) await attendre(o.pauseEchecMs ?? 4000) // le temps de lire la page
        }
      }
    }

    // 3. Paquets Python du moteur
    if (!signaux.annule && diag.moteur.aVerifier) {
      const depuis = forcer ? null : echecRecent(racine, 'moteur', diag.moteur.empreinte)
      if (depuis) {
        prevenir(`la mise à jour des paquets du moteur a échoué il y a ${depuis} min : « lumen update » la refera.`)
      } else {
        attente?.etape('Vérification des paquets du moteur…')
        const m = await mettreAJourMoteur(diag.moteur, ctx)
        if (m.ok) {
          effacerEchec(racine, 'moteur')
          if (m.installe) {
            resultat.fait.push('moteur')
            dire('Paquets Python du moteur mis à jour.')
          }
        } else if (!signaux.annule) {
          resultat.echecs.push('moteur')
          noterEchec(racine, 'moteur', diag.moteur.empreinte)
          prevenir(`paquets Python du moteur pas à jour (${m.message}) : « lumen update » les réinstallera. Détails : ${journal}`)
        }
      }
    }
    if (resultat.fait.length && !resultat.echecs.length) dire(`Lumen est à jour (${Math.round((Date.now() - debut) / 1000)} s).`)
    return resultat
  } finally {
    signaux.liberer()
    resultat.annule = signaux.annule
    verrou?.liberer()
    await attente?.fermer()
    // Ancien node_modules, ancien dist/ : supprimés pendant que Lumen tourne (sans l'attendre)
    if (o.nettoyer !== false && !signaux.annule) resultat.nettoyage = Promise.all([resultat.nettoyage, viderCorbeille(racine)])
  }
}

/**
 * Après le remplacement de node_modules par `vite preview` lui-même : ce processus a chargé l'ancien Vite. Il relance
 * la même commande (le nouveau Vite, qui sert Lumen) et ne fait plus que la suivre : même sortie, même code de sortie,
 * Ctrl-C et arrêts transmis (sous Windows, la console les envoie déjà aux deux, et « taskkill /T » arrête tout l'arbre).
 */
export function relancerServeur(env = process.env) {
  const enfant = spawn(process.execPath, [...process.execArgv, ...process.argv.slice(1)], {
    stdio: 'inherit',
    env: { ...env, LUMEN_RECONSTRUCTION_RELANCE: '1' },
    windowsHide: true,
  })
  const noms = ['SIGINT', 'SIGTERM', 'SIGHUP', ...(process.platform === 'win32' ? ['SIGBREAK'] : [])]
  for (const n of noms) {
    process.on(n, () => {
      if (process.platform === 'win32') return
      try {
        enfant.kill(n)
      } catch {
        /* déjà fini */
      }
    })
  }
  enfant.on('error', (e) => {
    console.error(`[Lumen] Relance du serveur impossible : ${e?.message ?? e}`)
    process.exit(1)
  })
  enfant.on('exit', (code, signal) => process.exit(code ?? (signal ? 128 + (os.constants.signals[signal] ?? 1) : 1)))
  return new Promise(() => {})
}

// ─── Ligne de commande ──────────────────────────────────────────────────────────────────────────────────────────

function estLanceDirectement() {
  if (!process.argv[1]) return false
  try {
    const ici = fs.realpathSync(fileURLToPath(import.meta.url))
    const lance = fs.realpathSync(path.resolve(process.argv[1]))
    return process.platform === 'win32' ? ici.toLowerCase() === lance.toLowerCase() : ici === lance
  } catch {
    return false
  }
}

async function main(argv) {
  const valeur = (nom) => {
    const i = argv.indexOf(nom)
    return i >= 0 ? argv[i + 1] : undefined
  }
  if (argv.includes('--aide') || argv.includes('--help')) {
    console.log('node scripts/reconstruction.mjs [--port 4173] [--host 127.0.0.1] [--sans-attente] [--verifier] [--racine <dossier>]')
    return 0
  }
  const racine = path.resolve(valeur('--racine') ?? path.join(path.dirname(fileURLToPath(import.meta.url)), '..'))
  if (argv.includes('--verifier')) {
    const d = diagnostiquer(racine)
    const lignes = [
      `Dépendances : ${d.dependances.aJour ? 'à jour' : `à installer (${d.dependances.raison})`}`,
      `Interface   : ${d.interface.aConstruire ? `à reconstruire (${d.interface.raison})` : `à jour${d.interface.marque?.commit ? ` (commit ${d.interface.marque.commit.slice(0, 7)})` : ''}`}`,
      `Moteur      : ${!d.moteur.installe ? 'non installé ici' : d.moteur.aVerifier ? 'paquets à revérifier' : 'paquets vérifiés'}`,
      ...d.ggml.problemes.map((p) => `ggml        : ${p.dossier} différent de SHA256SUMS (${p.fichiers.join(', ')})`),
    ]
    console.log(lignes.join('\n'))
    return d.travail ? 2 : 0
  }
  const port = argv.includes('--sans-attente') ? undefined : Number(valeur('--port') ?? 4173)
  const r = await preparer({ racine, port: Number.isFinite(port) && port > 0 ? port : undefined, hote: valeur('--host'), nettoyer: false })
  if (r.annule) return 130
  return r.echecs.length ? 1 : 0
}

if (estLanceDirectement()) {
  main(process.argv.slice(2)).then(
    (code) => process.exit(code),
    (e) => {
      console.error(`[Lumen] ${e?.stack ?? e}`)
      process.exit(1)
    },
  )
}
