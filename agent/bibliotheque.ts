// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * La bibliothèque des modèles du moteur de Lumen (moteur/docs/multiplateforme.md, § 9, lots B1 et B2) :
 *  - ~/.lumen/modeles : les modèles téléchargés depuis Hugging Face (agent/telechargement.ts) et ceux repris d'Ollama,
 *    lus par le moteur en plus des dossiers de LUMEN_MODELES_DIRS (agent/moteurs.ts) ;
 *  - lireEntrees : la liste du listeur (« python -m lumen_moteur --lister »). Ses champs identifiant, vision et fiche
 *    sont pris tels quels ; s'ils manquent (listeur plus ancien), ils sont lus dans la fiche lumen.json du modèle, les
 *    fichiers de vision (mmproj) sont retirés de la liste et « modele.gguf » prend le nom de son dossier ;
 *  - reprise des modèles d'Ollama (« python -m lumen_moteur.preparation --importer-ollama ») : au démarrage de Lumen,
 *    puis toutes les heures, jamais plus d'une fois par heure (date gardée dans ~/.lumen/bibliotheque.json). Liens
 *    physiques vers les blobs d'Ollama : aucun octet copié, et relancer ne réécrit rien ;
 *  - supprimer : le dossier d'un modèle téléchargé ; pour un modèle repris d'Ollama, seulement nos liens et sa fiche,
 *    JAMAIS les blobs d'Ollama (et la reprise suivante ne le ramène pas) ;
 *  - le verrou de la calibration (~/.lumen/moteur/calibration.verrou, pris par moteur/lumen_moteur/preparation.py) :
 *    tenu ou non, qui le tient, et l'arrêt de cette calibration (agent/moteurs.ts s'en sert avant chaque démarrage).
 * Tout reste sur cet ordinateur.
 *
 * Réglages (variables d'environnement ; scripts/test-moteurs.mjs s'en sert) :
 *   LUMEN_IMPORT_OLLAMA=0       pas de reprise automatique des modèles d'Ollama
 *   LUMEN_IMPORT_OLLAMA_S       intervalle minimal entre deux reprises automatiques, en secondes (3600)
 *   OLLAMA_MODELS               dossier des modèles d'Ollama (~/.ollama/models), comme pour Ollama lui-même
 *   LUMEN_PREPARATION_CMD, LUMEN_TELECHARGEMENT_CMD   commande (shell) à la place de « python -m lumen_moteur.preparation »
 *                               ou « … .telechargement » ; Lumen ajoute les arguments à la fin, entre guillemets
 *   LUMEN_ETAT_DIR              dossier de bibliotheque.json (~/.lumen)
 */
import { execFile } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

type Obj = Record<string, unknown>

/** Une commande à lancer : programme, arguments, dossier et variables d'environnement en plus. */
export type Commande = { cmd: string; args: string[]; cwd?: string; env?: Record<string, string> }

// ---------- chemins et petits outils (partagés avec agent/moteurs.ts et agent/telechargement.ts)

export const HOME = os.homedir()
export const estWin = process.platform === 'win32'
export const developper = (p: string) => (p === '~' || p.startsWith('~/') ? path.join(HOME, p.slice(1)) : p)
/** Chemin affiché dans les messages, avec « ~ » pour le dossier personnel. */
export const enClair = (p: string) => (p === HOME || p.startsWith(HOME + path.sep) ? `~${p.slice(HOME.length)}` : p)
export const shell = (s: string): Commande => (estWin ? { cmd: 'cmd.exe', args: ['/d', '/s', '/c', s] } : { cmd: '/bin/sh', args: ['-c', s] })
/** Entre guillemets pour le shell qui lance une commande de réglage. */
export const citer = (s: string) => (estWin ? `"${s.replace(/"/g, '""')}"` : `'${s.replace(/'/g, `'\\''`)}'`)

export const ETAT_DIR = developper(process.env.LUMEN_ETAT_DIR || path.join(HOME, '.lumen'))
/** ~/.lumen/modeles : le même dossier que BIBLIOTHEQUE et DOSSIER_MODELES du moteur (preparation.py, telechargement.py). */
export const BIBLIOTHEQUE = path.join(HOME, '.lumen', 'modeles')
export const MOTEUR_DIR = fileURLToPath(new URL('../moteur', import.meta.url))
/** L'environnement Python du moteur : moteur/.venv/bin/python (macOS, Linux), moteur\.venv\Scripts\python.exe (Windows). */
export const MOTEUR_PY = estWin ? path.join(MOTEUR_DIR, '.venv', 'Scripts', 'python.exe') : path.join(MOTEUR_DIR, '.venv', 'bin', 'python')
export const lumenInstalle = () => existsSync(MOTEUR_PY)

/**
 * Place libre (octets) sur le disque où vont vraiment les modèles : ~/.lumen/modeles, sinon ~/.lumen, sinon le dossier
 * personnel, jonction ou lien résolu d'abord (~/.lumen/modeles → D:\Lumen\modeles : la place de D:, pas celle du disque
 * du dossier personnel) ; null si aucun n'est lisible. Comme placeLibre de scripts/conseil-modele.mjs (lumen doctor).
 */
export async function placeLibre(): Promise<number | null> {
  for (const p of [BIBLIOTHEQUE, path.dirname(BIBLIOTHEQUE), HOME]) {
    try {
      const st = await fs.statfs(await fs.realpath(p))
      return Number(st.bavail) * Number(st.bsize)
    } catch {
      /* absent ou illisible : le suivant */
    }
  }
  return null
}

/**
 * Variables de tout processus Python que lance Lumen (moteur, listeur, placement, préparation, calibration,
 * téléchargement) : entrées-sorties en UTF-8. Sous Windows, Python écrirait sinon dans la page de code du système
 * (cp1252) et les accents arriveraient abîmés ; sous Mac et Linux, il écrit déjà en UTF-8.
 */
export const PYTHON_UTF8 = { PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' } as const
/** L'environnement d'une commande lancée par Lumen : le sien, PYTHON_UTF8, puis les variables propres à la commande. */
export const envLancement = (env?: Record<string, string>): NodeJS.ProcessEnv => ({ ...process.env, ...PYTHON_UTF8, ...env })
const ETAT = path.join(ETAT_DIR, 'bibliotheque.json')
/** Comme JOURNAUX de preparation.py (~/.lumen/moteur, d'après le dossier personnel, pas LUMEN_ETAT_DIR). */
export const VERROU_CALIBRATION = path.join(HOME, '.lumen', 'moteur', 'calibration.verrou')

const IMPORT_MS = (Number(process.env.LUMEN_IMPORT_OLLAMA_S) || 3600) * 1000
/** Au-delà, ce module est rechargé dans un Lumen qui tournait déjà (configuration de Vite) : ce n'est pas un démarrage. */
const FRAIS_S = 60
const IMPORT_DELAI_MS = 10 * 60_000

const str = (v: unknown) => (typeof v === 'string' ? v : '')
const nombre = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : null)

/** Envoie `signal` à tout le groupe du processus `pid` (lancé comme chef de groupe), sinon à lui seul. */
export const tuerGroupe = (pid: number, signal: NodeJS.Signals) => {
  try {
    process.kill(estWin ? pid : -pid, signal)
  } catch {
    try {
      process.kill(pid, signal)
    } catch {
      /* déjà terminé */
    }
  }
}

export const vivant = (pid: number) => {
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'EPERM'
  }
}

export type Sortie = { code: number | null; out: string; err: string; delai: boolean }

/** Lance `c` et rend son code, sa sortie standard et la fin de sa sortie d'erreur ; tué après `ms`. */
export const executer = (c: Commande, ms: number) =>
  new Promise<Sortie>((resolve) =>
    execFile(
      c.cmd,
      c.args,
      { cwd: c.cwd, env: envLancement(c.env), timeout: ms, killSignal: 'SIGKILL', maxBuffer: 32 * 2 ** 20, windowsHide: true },
      (err, out, errs) => {
        const code = err ? (typeof err.code === 'number' ? err.code : null) : 0
        resolve({ code, out: String(out ?? ''), err: String(errs ?? '').trim().slice(-600), delai: !!err?.killed })
      },
    ),
  )

/** Commande d'un module du moteur (« python -m lumen_moteur.<module> » + args) ; null s'il n'est pas installé. */
export function commandeModule(module: 'preparation' | 'telechargement', args: string[], variable = `LUMEN_${module.toUpperCase()}_CMD`): Commande | null {
  const remplacement = process.env[variable]
  if (remplacement) return shell([remplacement, ...args.map(citer)].join(' '))
  if (!lumenInstalle() || !existsSync(path.join(MOTEUR_DIR, 'lumen_moteur', `${module}.py`))) return null
  return { cmd: MOTEUR_PY, args: ['-m', `lumen_moteur.${module}`, ...args], cwd: MOTEUR_DIR }
}

const lireJson = async (p: string): Promise<Obj | null> => {
  try {
    const v = JSON.parse(await fs.readFile(p, 'utf8')) as unknown
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : null
  } catch {
    return null
  }
}

async function ecrireJson(p: string, v: unknown) {
  await fs.mkdir(path.dirname(p), { recursive: true })
  const tmp = `${p}.${process.pid}.tmp`
  await fs.writeFile(tmp, JSON.stringify(v, null, 1))
  await fs.rename(tmp, p)
}

// ---------- les entrées du listeur

export type Origine = 'telecharge' | 'ollama' | 'dossier'

/** Un modèle trouvé par le listeur, complété par sa fiche lumen.json (pris en charge par le moteur ou non). */
export type Entree = {
  /** Nom annoncé par le moteur (« lumen-… ») ; dans Lumen : « lumen/<nom> ». */
  nom: string
  /** Nom d'origine (Ollama) ou source demandée au téléchargement, d'après la fiche. */
  identifiant: string | null
  /** Fichier GGUF (morceau 1 s'il y en a plusieurs). */
  chemin: string
  /** Dossier de sa fiche (celui du modèle, sauf pour un modèle d'Ollama gardé en référence). */
  dossier: string
  fichiers: string[]
  taille: number
  modifie: string | null
  architecture: string | null
  titre: string | null
  contexte: number | null
  pris_en_charge: boolean
  raison: string | null
  /** Fichier de vision (mmproj), chemin complet. */
  vision: string | null
  /** Fiche lumen.json, chemin complet. */
  fiche: string | null
  /** telecharge : depuis Hugging Face ou rangé à la main dans ~/.lumen/modeles ; ollama : repris d'Ollama ; dossier : ailleurs. */
  origine: Origine
  /** État de la calibration du profil d'experts d'après la fiche (planifiee, lancee, finie…). */
  calibration: string | null
  /** Modèle d'embeddings (nomic-embed-text, champ « embeddings » du listeur) : jamais proposé à la discussion. */
  embeddings: boolean
  /** SHA-256 du fichier du modèle d'après la fiche (celui de son blob pour un modèle repris d'Ollama), ou null. */
  sha256: string | null
  /** Réglages par défaut de la fiche (« params » : temperature, top_p, num_ctx, stop…) et sa consigne système. */
  params: Obj | null
  system: string | null
  /**
   * Autres noms du même fichier (fiche, « alias ») : un modèle d'Ollama créé à partir d'un autre (« mon-ia » sur le
   * fichier de WhiteRabbitNeo), avec ses propres réglages et sa propre consigne. Chacun devient un modèle de Lumen.
   */
  alias: Alias[]
}

/** Un autre nom du même fichier, d'après la fiche. */
export type Alias = { identifiant: string; params: Obj | null; system: string | null }

const objet = (v: unknown): Obj | null => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : null)

/** Ce que la fiche dit en plus du listeur : empreinte du fichier `fichier`, réglages, consigne, autres noms. */
function detailsFiche(fiche: Obj | null, fichier: string): Pick<Entree, 'sha256' | 'params' | 'system' | 'alias'> {
  const sha = str(objet(fiche?.sha256)?.[fichier]) || str(fiche?.sha256)
  const alias = (Array.isArray(fiche?.alias) ? fiche.alias : [])
    .map(objet)
    .filter((a): a is Obj => !!a && !!str(a.identifiant))
    .map((a) => ({ identifiant: str(a.identifiant), params: objet(a.params), system: str(a.system) || null }))
  return { sha256: /^[0-9a-f]{64}$/.test(sha) ? sha : null, params: objet(fiche?.params), system: str(fiche?.system) || null, alias }
}

const estVision = (nom: string) => nom.toLowerCase().includes('mmproj')
/** Nom d'un modèle sans « .gguf » ni « -0000k-of-0000N » (comme base_modele de preparation.py). */
const baseModele = (nom: string) => nom.replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/, '')
/** Nom que l'ancien listeur donne à un fichier sans nom propre (« modele.gguf » d'un modèle repris d'Ollama, blob). */
const nomGenerique = (nom: string) => /^lumen-(modele|model|sha256-[0-9a-f]{64})$/.test(nom)

/** p est dans ~/.lumen/modeles (pas le dossier lui-même), liens symboliques résolus. */
export async function dansBibliotheque(p: string): Promise<boolean> {
  const [racine, cible] = await Promise.all([fs.realpath(BIBLIOTHEQUE).catch(() => BIBLIOTHEQUE), fs.realpath(p).catch(() => path.resolve(p))])
  const rel = path.relative(racine, cible)
  return !!rel && !rel.startsWith('..') && !path.isAbsolute(rel)
}

/** La fiche du modèle `chemin` : lumen.json de son dossier, ou « <nom>.lumen.json » (comme chemin_fiche de preparation.py). */
async function trouverFiche(chemin: string): Promise<string | null> {
  const dossier = path.dirname(chemin)
  const nom = path.basename(chemin)
  for (const p of [path.join(dossier, 'lumen.json'), path.join(dossier, `${baseModele(nom)}.lumen.json`)]) {
    if ((await lireJson(p))?.fichier === nom) return p
  }
  return null
}

function origineDe(fiche: Obj | null, biblio: boolean): Origine {
  const type = str((fiche?.source as Obj | undefined)?.type)
  if (type === 'ollama') return 'ollama'
  if (type === 'huggingface') return 'telecharge'
  return biblio ? 'telecharge' : 'dossier'
}

async function entreeDe(x: Obj, visions: Map<string, string>): Promise<Entree | null> {
  const nomLu = str(x.nom)
  const lu = str(x.chemin)
  if (!nomLu || !lu) return null
  const chemin = path.resolve(developper(lu))
  if (estVision(path.basename(chemin))) return null
  const ou = str(x.fiche) ? path.resolve(developper(str(x.fiche))) : await trouverFiche(chemin)
  const lue = ou ? await lireJson(ou) : null
  const fiche = lue && lue.fichier === path.basename(chemin) ? lue : null
  const dossier = path.dirname(chemin)
  const nom = nomGenerique(nomLu) ? str(fiche?.nom) || `lumen-${path.basename(dossier).toLowerCase()}` : nomLu
  let vision: string | null
  if ('vision' in x) vision = str(x.vision) ? path.resolve(developper(str(x.vision))) : null
  else vision = str(fiche?.vision) ? path.join(dossier, str(fiche?.vision)) : (visions.get(dossier) ?? null)
  const taille = Number(x.taille)
  return {
    nom,
    identifiant: str(x.identifiant) || str(fiche?.identifiant) || null,
    chemin,
    dossier: ou ? path.dirname(ou) : dossier,
    fichiers: Array.isArray(x.fichiers) ? x.fichiers.map((f) => path.resolve(developper(String(f)))) : [chemin],
    taille: taille > 0 ? taille : 0,
    modifie: str(x.modifie) || null,
    architecture: str(x.architecture) || str(fiche?.architecture) || null,
    titre: str(x.titre) || str(fiche?.titre) || null,
    contexte: nombre(x.contexte) ?? nombre(fiche?.contexte),
    pris_en_charge: x.pris_en_charge === true,
    raison: str(x.raison) || null,
    vision,
    fiche: fiche ? ou : null,
    origine: origineDe(fiche, await dansBibliotheque(chemin)),
    calibration: str((fiche?.calibration as Obj | undefined)?.etat) || null,
    embeddings: x.embeddings === true,
    ...detailsFiche(fiche, path.basename(chemin)),
  }
}

/**
 * Repli pour un listeur plus ancien : modèles d'Ollama rangés dans ~/.lumen/modeles sans lien physique (autre volume),
 * dont la fiche pointe vers le blob (« reference »). Le listeur actuel les donne lui-même (chemin = le blob) : ils sont
 * alors déjà dans la liste.
 */
async function references(deja: Entree[]): Promise<Entree[]> {
  const sortie: Entree[] = []
  for (const n of await fs.readdir(BIBLIOTHEQUE).catch((): string[] => [])) {
    const ou = path.join(BIBLIOTHEQUE, n, 'lumen.json')
    const f = await lireJson(ou)
    const ref = (f?.reference ?? null) as Obj | null
    const fichier = str(f?.fichier)
    const chemin = ref && fichier ? str(ref[fichier]) : ''
    if (!f || !chemin || deja.some((e) => e.fiche === ou || e.chemin === path.resolve(chemin)) || !existsSync(chemin)) continue
    sortie.push({
      nom: str(f.nom) || `lumen-${n.toLowerCase()}`,
      identifiant: str(f.identifiant) || null,
      chemin,
      dossier: path.dirname(ou),
      fichiers: [chemin],
      taille: nombre(f.taille) ?? 0,
      modifie: str(f.date) || null,
      architecture: str(f.architecture) || null,
      titre: str(f.titre) || null,
      contexte: nombre(f.contexte),
      pris_en_charge: f.pris_en_charge === true,
      raison: str(f.raison) || null,
      vision: ref && str(f.vision) ? str(ref[str(f.vision)]) || null : null,
      fiche: ou,
      origine: 'ollama',
      calibration: str((f.calibration as Obj | undefined)?.etat) || null,
      embeddings: str(f.architecture) === 'nomic-bert',
      ...detailsFiche(f, fichier),
    })
  }
  return sortie
}

/** Lit le JSON du listeur ({"modeles": […]}) : toutes les entrées, prises en charge ou non (erreur si illisible). */
export async function lireEntrees(sortie: string): Promise<Entree[]> {
  let j: { modeles?: unknown } | null
  try {
    j = JSON.parse(sortie) as { modeles?: unknown } | null
  } catch {
    throw new Error(`sortie illisible : ${sortie.trim().slice(0, 200) || '(vide)'}`)
  }
  if (!Array.isArray(j?.modeles)) throw new Error('réponse sans liste « modeles »')
  const brutes = (j.modeles as unknown[]).filter((x): x is Obj => !!x && typeof x === 'object')
  // Ancien listeur : il listait aussi les mmproj ; celui d'un dossier sert de vision au modèle de ce dossier
  const visions = new Map<string, string>()
  for (const x of brutes) {
    const c = str(x.chemin)
    if (c && estVision(path.basename(c))) visions.set(path.dirname(path.resolve(developper(c))), path.resolve(developper(c)))
  }
  const entrees: Entree[] = []
  for (const x of brutes) {
    const e = await entreeDe(x, visions)
    if (e) entrees.push(e)
  }
  return [...entrees, ...(await references(entrees))]
}

// ---------- état gardé : ~/.lumen/bibliotheque.json (dernière reprise d'Ollama, modèles retirés)

type EtatFichier = { version?: number; import_ollama?: EtatImport; retires?: string[] }

const lireEtat = async (): Promise<EtatFichier> => ((await lireJson(ETAT)) ?? {}) as EtatFichier

let ecriture: Promise<unknown> = Promise.resolve()
/** Modifie bibliotheque.json (une écriture à la fois, fichier temporaire puis renommage). */
function modifierEtat(maj: (e: EtatFichier) => void): Promise<void> {
  const tache = ecriture.then(async () => {
    const e = await lireEtat()
    maj(e)
    await ecrireJson(ETAT, { ...e, version: 1 })
  })
  ecriture = tache.catch(() => {})
  return tache.catch(() => {})
}

// ---------- reprise des modèles d'Ollama

export type EtatImport = {
  etat: 'jamais' | 'en_cours' | 'fait' | 'erreur' | 'desactive' | 'sans_ollama' | 'attente'
  date: string | null
  /**
   * Modèles d'Ollama (noms) dans la bibliothèque après la reprise, et ceux qui y sont entrés à l'instant ; un modèle
   * retiré par l'utilisateur n'y compte pas : la reprise le range de nouveau, puis ses liens sont aussitôt retirés.
   */
  vus: number
  nouveaux: number
  /** Modèles d'Ollama laissés de côté parce que l'utilisateur les a retirés de Lumen (bibliotheque.json, « retires »). */
  retires?: number
  erreur?: string
}

type GlobalB = {
  imports?: { minuteur: ReturnType<typeof setInterval> | null; enCours: Promise<EtatImport> | null; etat: EtatImport; arme: boolean; apres: () => void }
}
const G = ((globalThis as Obj).__lumenBibliotheque ??= {}) as GlobalB

/** Dossier des modèles d'Ollama : OLLAMA_MODELS, sinon ~/.ollama/models (comme dossier_ollama de preparation.py). */
export const dossierOllama = () => (process.env.OLLAMA_MODELS ? path.resolve(developper(process.env.OLLAMA_MODELS)) : path.join(HOME, '.ollama', 'models'))

/** Identifiants retirés par l'utilisateur : la reprise suivante les range de nouveau, on retire alors nos liens. */
async function purgerRetires(): Promise<boolean> {
  const retires = new Set((await lireEtat()).retires ?? [])
  if (!retires.size) return false
  let change = false
  for (const n of await fs.readdir(BIBLIOTHEQUE).catch((): string[] => [])) {
    const dossier = path.join(BIBLIOTHEQUE, n)
    const f = await lireJson(path.join(dossier, 'lumen.json'))
    if (str((f?.source as Obj | undefined)?.type) !== 'ollama' || !retires.has(str(f?.identifiant))) continue
    if ((await supprimerLiens(dossier)).length) change = true
  }
  return change
}

async function importer(): Promise<EtatImport> {
  const i = G.imports!
  const date = new Date().toISOString()
  const racine = dossierOllama()
  if (!['manifests', 'manifests-v2'].some((d) => existsSync(path.join(racine, d)))) {
    return (i.etat = { etat: 'sans_ollama', date, vus: 0, nouveaux: 0 })
  }
  const c = commandeModule('preparation', ['--importer-ollama', '--destination', BIBLIOTHEQUE, '--ollama', racine])
  if (!c) return (i.etat = { etat: 'erreur', date, vus: 0, nouveaux: 0, erreur: "le moteur de Lumen n'est pas installé" })
  i.etat = { ...i.etat, etat: 'en_cours' }
  const r = await executer(c, IMPORT_DELAI_MS)
  let rapports: Obj[] = []
  let erreur = ''
  try {
    const j = JSON.parse(r.out) as { importes?: unknown; erreur?: unknown }
    if (Array.isArray(j.importes)) rapports = j.importes as Obj[]
    else erreur = str(j.erreur) || 'réponse sans liste « importes »'
  } catch {
    erreur = r.delai ? `pas de réponse en ${IMPORT_DELAI_MS / 60_000} min` : r.err || r.out.trim().slice(0, 300) || `code ${r.code}`
  }
  const purges = await purgerRetires()
  // Ce qui reste vraiment dans la bibliothèque, purge faite : un nom repris dont la fiche est toujours là (un modèle
  // retiré par l'utilisateur vient d'être rangé de nouveau, puis ses liens retirés : il ne compte ni parmi les modèles
  // repris, ni parmi les nouveaux)
  const retires = new Set((await lireEtat()).retires ?? [])
  const repris = rapports.filter((x) => !['ignore', 'impossible'].includes(String(x.etat)))
  const restent = repris.filter((x) => (str(x.dossier) ? existsSync(path.join(str(x.dossier), 'lumen.json')) : !retires.has(str(x.nom))))
  const nouveaux = restent.filter((x) => x.etat === 'importe' || x.etat === 'reference').length
  const nRetires = repris.filter((x) => !restent.includes(x) && retires.has(str(x.nom))).length
  const etat: EtatImport = erreur
    ? { etat: 'erreur', date, vus: 0, nouveaux: 0, erreur }
    : { etat: 'fait', date, vus: restent.length, nouveaux, retires: nRetires }
  if (erreur) console.warn(`[Lumen] Reprise des modèles d'Ollama impossible : ${erreur}`)
  await modifierEtat((e) => void (e.import_ollama = etat))
  i.etat = etat
  if (nouveaux || purges) i.apres()
  return etat
}

/** Reprend les modèles d'Ollama maintenant (`force`), ou seulement si la dernière reprise date de plus d'une heure. */
export async function reprendreOllama(force = false): Promise<EtatImport> {
  const i = (G.imports ??= { minuteur: null, enCours: null, etat: { etat: 'jamais', date: null, vus: 0, nouveaux: 0 }, arme: false, apres: () => {} })
  if (i.enCours) return i.enCours
  if (!force) {
    const e = await lireEtat()
    const derniere = e.import_ollama
    // Notée par une version qui comptait aussi les modèles retirés (pas de champ « retires ») : refaite tout de suite
    const aRecompter = derniere?.etat === 'fait' && derniere.retires === undefined && !!e.retires?.length
    if (derniere?.date && Date.now() - Date.parse(derniere.date) < IMPORT_MS && !aRecompter) {
      if (i.etat.etat === 'jamais') i.etat = derniere
      return i.etat
    }
  }
  const p = importer().finally(() => {
    if (i.enCours === p) i.enCours = null
  })
  i.enCours = p
  return p
}

/** État de la dernière reprise (pour l'interface). */
export const etatReprise = (): EtatImport => G.imports?.etat ?? { etat: 'jamais', date: null, vus: 0, nouveaux: 0 }

/**
 * À appeler au démarrage du serveur : reprise des modèles d'Ollama tout de suite, puis toutes les heures.
 * `apres` est appelé quand de nouveaux modèles ont été rangés (ou nos liens retirés) : la liste est à relire.
 * Ce module rechargé dans un Lumen qui tournait déjà (Vite relit sa configuration après une modification d'agent/) ne
 * lance rien : la reprise automatique commence au prochain vrai démarrage de Lumen.
 */
export function demarrerReprises(apres: () => void): void {
  const i = (G.imports ??= { minuteur: null, enCours: null, etat: { etat: 'jamais', date: null, vus: 0, nouveaux: 0 }, arme: false, apres })
  i.apres = apres
  if (process.env.LUMEN_IMPORT_OLLAMA === '0') {
    i.etat = { etat: 'desactive', date: null, vus: 0, nouveaux: 0 }
    return
  }
  if (!i.arme && process.uptime() > FRAIS_S) {
    i.etat = { etat: 'attente', date: null, vus: 0, nouveaux: 0 }
    return
  }
  i.arme = true
  if (i.minuteur) clearInterval(i.minuteur)
  const tick = () => void reprendreOllama().catch(() => {})
  setTimeout(tick, 500).unref?.()
  i.minuteur = setInterval(tick, Math.min(IMPORT_MS, 10 * 60_000))
  i.minuteur.unref?.()
}

// ---------- suppression

export class ErreurBibliotheque extends Error {
  statut: number
  constructor(statut: number, message: string) {
    super(message)
    this.statut = statut
  }
}

/** Efface une entrée du dossier (lien, fichier ou lien symbolique), sans jamais suivre un lien. */
async function effacer(p: string): Promise<boolean> {
  try {
    const s = await fs.lstat(p)
    if (s.isDirectory()) return false
    await fs.unlink(p)
    return true
  } catch {
    return false
  }
}

/**
 * Modèle repris d'Ollama : retire nos liens physiques (modele.gguf, mmproj.gguf) et sa fiche, puis le dossier s'il est
 * vide. Un lien physique effacé ne touche pas au blob d'Ollama (son nom reste, ses octets aussi) ; rien d'autre n'est
 * effacé, et jamais dans le dossier d'Ollama.
 */
async function supprimerLiens(dossier: string): Promise<string[]> {
  const ollama = path.resolve(dossierOllama())
  const effaces: string[] = []
  if (!(await dansBibliotheque(dossier))) return effaces
  const noms = await fs.readdir(dossier).catch((): string[] => [])
  for (const n of noms) {
    if (!['modele.gguf', 'mmproj.gguf', 'lumen.json'].includes(n) && !(n.startsWith('.lumen.json.') && n.endsWith('.tmp'))) continue
    const p = path.join(dossier, n)
    if (path.resolve(p).startsWith(ollama + path.sep)) continue
    if (await effacer(p)) effaces.push(p)
  }
  await fs.rmdir(dossier).catch(() => {})
  return effaces
}

/**
 * Modèle téléchargé (ou rangé à la main) dans ~/.lumen/modeles : son dossier entier s'il ne contient que lui (morceaux,
 * vision, fiche, restes de téléchargement), sinon ses seuls fichiers.
 */
async function supprimerTelecharge(e: Entree): Promise<string[]> {
  const dossier = path.dirname(e.chemin)
  const siens = new Set([...e.fichiers, e.chemin, ...(e.fiche ? [e.fiche] : [])].map((p) => path.resolve(p)))
  const noms = await fs.readdir(dossier).catch((): string[] => [])
  const autres = noms.filter((n) => {
    const p = path.join(dossier, n)
    return !siens.has(p) && !n.endsWith('.part') && !estVision(n) && !(n.startsWith('.') && n.endsWith('.tmp'))
  })
  if (!autres.length && (await dansBibliotheque(dossier))) {
    await fs.rm(dossier, { recursive: true, force: true })
    return [dossier]
  }
  const effaces: string[] = []
  for (const p of siens) if (await effacer(p)) effaces.push(p)
  for (const p of e.fichiers) if (await effacer(`${p}.part`)) effaces.push(`${p}.part`)
  return effaces
}

/**
 * Supprime un modèle de la bibliothèque. Repris d'Ollama : nos liens seulement, et il n'est plus repris ensuite
 * (`retirer` : l'utilisateur l'a supprimé de Lumen ; false quand Ollama vient de le supprimer lui-même). Ailleurs que
 * dans ~/.lumen/modeles (LUMEN_MODELES_DIRS) : refusé, ces dossiers se gèrent à la main.
 */
export async function supprimer(e: Entree, retirer = true): Promise<string[]> {
  if (!(await dansBibliotheque(e.dossier)) || (e.origine !== 'ollama' && !(await dansBibliotheque(e.chemin)))) {
    throw new ErreurBibliotheque(
      400,
      `« ${e.nom} » est rangé dans ${enClair(path.dirname(e.chemin))}, pas dans la bibliothèque de Lumen (${enClair(BIBLIOTHEQUE)}) : supprimez son fichier là-bas si vous n'en voulez plus.`,
    )
  }
  if (e.origine !== 'ollama') return supprimerTelecharge(e)
  const fiche = e.fiche ? await lireJson(e.fiche) : null
  const noms = [e.identifiant, str(fiche?.identifiant), ...((Array.isArray(fiche?.alias) ? fiche.alias : []) as Obj[]).map((a) => str(a?.identifiant))].filter(
    (n): n is string => !!n,
  )
  const effaces = await supprimerLiens(e.dossier)
  if (retirer && noms.length) await modifierEtat((s) => void (s.retires = [...new Set([...(s.retires ?? []), ...noms])]))
  return effaces
}

/** Ollama a de nouveau ce modèle (téléchargé par l'utilisateur) : il peut être repris. */
export const remettre = (identifiant: string) =>
  modifierEtat((s) => void (s.retires = (s.retires ?? []).filter((n) => n !== identifiant)))

// ---------- calibration du profil d'experts : le verrou de preparation.py

/** Essaie de prendre le verrou sans attendre (fcntl.flock, msvcrt sous Windows), puis le rend : imprime 1 s'il est tenu. */
const TEST_VERROU = [
  'import sys',
  'f = open(sys.argv[1], "a+b")',
  'try:',
  '    import fcntl',
  '    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)',
  '    fcntl.flock(f.fileno(), fcntl.LOCK_UN)',
  'except ImportError:',
  '    import msvcrt',
  '    f.seek(0)',
  '    try:',
  '        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)',
  '    except OSError:',
  '        print(1); sys.exit()',
  '    f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)',
  'except OSError:',
  '    print(1); sys.exit()',
  'print(0)',
].join('\n')

/** Une calibration tient le verrou ~/.lumen/moteur/calibration.verrou (elle occupe la puce graphique). */
export async function verrouTenu(): Promise<boolean> {
  if (!existsSync(VERROU_CALIBRATION) || !lumenInstalle()) return false
  const r = await executer({ cmd: MOTEUR_PY, args: ['-I', '-S', '-c', TEST_VERROU, VERROU_CALIBRATION] }, 10_000)
  return r.out.trim() === '1'
}

/** Ligne de commande d'un processus ('' s'il n'existe pas ou sous Windows). */
async function commandeDe(pid: number): Promise<string> {
  if (estWin) return ''
  return (await executer({ cmd: 'ps', args: ['-o', 'command=', '-p', String(pid)] }, 3000)).out.trim()
}

/** Un processus de calibration (preparation.py --executer-calibration, ou outils/profil.py --calibrer). */
const estCalibration = (commande: string) => /--executer-calibration|profil\.py/.test(commande)

/**
 * Processus de calibration en cours : `connus` (lancés par Lumen), ceux que notent les fiches, et ceux qui ont le
 * verrou ouvert (lsof). Chacun est vérifié par sa ligne de commande : un numéro de processus noté dans une vieille fiche
 * peut avoir été repris par un autre programme.
 */
export async function processusCalibration(entrees: Entree[], connus: number[] = []): Promise<number[]> {
  const candidats = new Set(connus.filter((p) => p > 1))
  for (const e of entrees) {
    const cal = ((e.fiche ? await lireJson(e.fiche) : null)?.calibration ?? null) as Obj | null
    const pid = Number(cal?.pid)
    if (cal && ['lancee', 'en_cours'].includes(str(cal.etat)) && pid > 1) candidats.add(pid)
  }
  if (!estWin && existsSync(VERROU_CALIBRATION)) {
    for (const p of (await executer({ cmd: 'lsof', args: ['-t', VERROU_CALIBRATION] }, 3000)).out.split(/\s+/)) if (Number(p) > 1) candidats.add(Number(p))
  }
  const sortie: number[] = []
  for (const pid of candidats) if (pid !== process.pid && vivant(pid) && estCalibration(await commandeDe(pid))) sortie.push(pid)
  return sortie
}

/**
 * Arrête les calibrations en cours : `signal` à tout leur groupe (preparation.py --executer-calibration est chef de
 * son groupe, outils/profil.py en fait partie). Rend les processus visés.
 */
export async function arreterCalibration(entrees: Entree[], connus: number[] = [], signal: NodeJS.Signals = 'SIGTERM'): Promise<number[]> {
  const pids = await processusCalibration(entrees, connus)
  for (const pid of pids) {
    console.warn(`[Lumen] Calibration du profil d'experts interrompue (processus ${pid}, ${signal}) : un moteur doit démarrer. Elle reprendra quand la puce graphique sera libre.`)
    tuerGroupe(pid, signal)
  }
  return pids
}

/** Une calibration est à faire (planifiée, reportée, ou interrompue) pour l'un des modèles pris en charge. */
export async function calibrationEnAttente(entrees: Entree[]): Promise<Entree | null> {
  for (const e of entrees) {
    if (!e.pris_en_charge || !e.fiche) continue
    const etat = str(((await lireJson(e.fiche))?.calibration as Obj | undefined)?.etat)
    if (['planifiee', 'reportee', 'lancee', 'en_cours'].includes(etat)) return e
  }
  return null
}
