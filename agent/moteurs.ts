// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Moteurs locaux compatibles OpenAI que Lumen démarre et arrête tout seul :
 *  - Strata (https://github.com/Niko1221/Strata), http://127.0.0.1:8080, modèles nommés « strata/<id> » ;
 *  - le moteur de Lumen (dossier moteur/), modèles nommés « lumen/<id> » : un processus par modèle (lot B4 de
 *    moteur/docs/multiplateforme.md). Un modèle géant (experts lus sur le SSD, comme Qwen3.8-Flash-Next) tourne seul, sur
 *    http://127.0.0.1:8081 comme avant ; les autres chacun sur un port libre, plusieurs à la fois.
 * agent/strata.ts traduit pour eux l'API d'Ollama et s'appuie sur ce module pour :
 *  - savoir quels modèles chacun sert, même arrêté : les préréglages de Strata ; pour le nôtre, tous les GGUF qu'il sait
 *    lire dans sa bibliothèque ~/.lumen/modeles (téléchargés et repris d'Ollama, agent/bibliotheque.ts) et dans
 *    LUMEN_MODELES_DIRS (« python -m lumen_moteur --lister », qui ne lit que leurs en-têtes ; liste gardée 30 s). Ceux
 *    qu'il ne sait pas encore lire sont gardés à part (« bientôt avec ton moteur ») : jamais proposés à la discussion ;
 *  - démarrer le processus du modèle qu'une discussion ou un chargement vise, attendre qu'il réponde (3 min au plus) et
 *    donner son adresse à la requête ; avec « --contexte auto » (LUMEN_CONTEXTE) : le moteur choisit le contexte que
 *    permet la mémoire (Flash-Next sur un Mac de 32 Go : 49 152 jetons en econome et en auto, 114 688 en rapide, moins
 *    si la mémoire libre au démarrage est faible ; 32 768 au moins), et l'annonce (/v1/models) ; Lumen le reprend dans
 *    /api/show, /api/tags et /api/ps (ctx, jamais le contexte d'entraînement du listeur, gardé à part dans
 *    model_info) ;
 *  - tenir la mémoire :
 *      · un modèle géant tourne seul : Strata, ou l'un des nôtres plus gros que tout le budget, ou dont le plan de
 *        placement lit les experts sur le SSD. Le démarrer arrête tous les autres processus, et inversement ;
 *      · les autres cohabitent tant que leur somme tient dans le budget (un modèle de discussion et un modèle
 *        d'embeddings, par exemple). Sinon le moins récemment utilisé est déchargé : d'abord un qui ne génère pas,
 *        sinon après sa génération en cours (2 min d'attente au plus) ;
 *      · taille d'un modèle : son plan de placement (« python -m lumen_moteur.placement FICHIER --memoire MODE --json »,
 *        octets_ram, gardé 10 min), sinon une estimation d'après son fichier (poids + 10 % + 512 Mio) ; une fois chargé,
 *        la mémoire mesurée si elle est plus grande ;
 *      · budget (comme budget_ram de lumen_moteur/placement.py) : en mode rapide, 65 % de la RAM sous macOS et 85 %
 *        ailleurs ; en mode econome, 12 Gio au plus et la moitié de la RAM. Un modèle plus gros que le budget tourne seul ;
 *  - une génération à la fois par modèle (tour) : les demandes suivantes attendent la fin de la précédente ;
 *  - arrêter chaque processus qu'il a lancé après l'inactivité de son modèle (keep_alive de la dernière requête à ce
 *    modèle : 30 min par défaut, -1 = jamais), quand on décharge ce modèle (keep_alive 0), et quand Lumen s'arrête. Un
 *    modèle chargé par l'utilisateur (« Charger », {"epingle": true}) est épinglé : gardé quel que soit le keep_alive des
 *    requêtes suivantes, jusqu'à « Décharger », la place faite à un autre modèle choisi ensuite, ou l'arrêt de Lumen ;
 *  - écrire chaque arrêt et sa raison dans le journal du moteur (~/.lumen/moteur/<moteur>.log, « === date : Lumen arrête
 *    … : inactivité … ») : inactivité, déchargé, place faite à un autre modèle, changement de mode mémoire, échec de
 *    démarrage, modèle supprimé, Lumen s'arrête ; et la mort inattendue d'un processus (code, signal), oublié aussitôt :
 *    la requête suivante à son modèle le relance. GET <chemin>/api/etat (etatMoteur) dit à l'interface ce qui démarre et
 *    le dernier arrêt de chaque modèle (« en veille », « arrêté de lui-même ») ;
 *  - ne rien arrêter pour un modèle qu'on ne peut pas démarrer (fichier disparu, préréglage Strata dont le dossier n'existe
 *    plus) : vérifié avant de faire de la place, et un préréglage Strata périmé n'est plus proposé ;
 *  - décrire ce qui tourne (charges, pour /lumen/api/ps) : mémoire mesurée (RAM et carte graphique), échéance,
 *    contexte, port, requêtes en attente, et le plan de placement si le moteur le donne (/props, « lumen_plan ») ;
 *  - garder dans ~/.lumen/moteurs.json les capacités et le gabarit de chaque modèle, lus quand il tourne, et la dernière
 *    liste de nos modèles (reprise si le listeur échoue) ;
 *  - régler la mémoire de notre moteur : « rapide » (≈ 17 Go pour Flash-Next), « econome » (cache d'experts réduit,
 *    ≈ 11 à 14 Go) ou « auto » (econome au départ ; l'arène des experts grandit jusqu'à la taille du mode rapide quand
 *    la mémoire du Mac est vraiment libre, et la rend dès que la pression monte, voir lumen_moteur/pression.py ; sur PC,
 *    sans relevé de la mémoire, il vaut econome). Par défaut : « auto » sous macOS, « rapide » ailleurs (lireMemoire).
 *    Pour budgéter et planifier, « auto » compte comme « econome » (modeGaranti). Réglage gardé dans moteurs.json (clé
 *    « memoire »), donné à chaque processus à son démarrage (--memoire, et LUMEN_MEMOIRE dans son environnement ;
 *    « econome » à la place d'« auto » pour un moteur qui ne le connaît pas, modeLance). GET /lumen/api/reglages le lit,
 *    POST l'enregistre (agent/strata.ts) ; chaque processus qui tourne change À CHAUD (POST /lumen/memoire du moteur :
 *    le cache d'experts change de taille en 1 à 2 s, sans recharger le modèle ni relire les conversations ; une réponse
 *    en cours finit d'abord). En secours seulement (vieux moteur sans cette route, ou échec) : redémarré avec le même
 *    modèle s'il a été lancé par Lumen ;
 *  - calibrer le profil d'experts d'un nouveau modèle quand la puce graphique est libre : aucun moteur (ni Strata, ni
 *    l'un des nôtres) depuis 2 minutes et un modèle dont la fiche dit « calibration planifiée » → « python -m lumen_moteur.preparation --tout … --calibrer-maintenant » (elle tourne à part, sous le
 *    verrou ~/.lumen/moteur/calibration.verrou). Jamais de démarrage de moteur tant que ce verrou est tenu : un message
 *    de l'utilisateur ou « Charger » arrêtent la calibration (elle reprendra plus tard) ; un préchauffage attend qu'elle
 *    finisse.
 * Windows : l'environnement du moteur est moteur\.venv\Scripts\python.exe (agent/bibliotheque.ts) ; un processus
 * s'arrête par « taskkill /PID … /T /F », tout son arbre (le python.exe d'un venv n'est qu'un lanceur), jamais par SIGINT
 * ni SIGTERM ; une commande de réglage passe par cmd.exe, entre guillemets, telle quelle ; netstat remplace lsof.
 * Linux : le même code que macOS (ss si lsof manque).
 * Tout reste sur cet ordinateur.
 *
 * Réglages (variables d'environnement ; les tests s'en servent pour lancer de faux moteurs : scripts/test-moteurs.mjs) :
 *   STRATA_URL, STRATA_CMD, STRATA_STOP_CMD     adresse de Strata, commandes de démarrage et d'arrêt (shell)
 *   LUMEN_MOTEUR_URL     adresse de notre moteur (http://127.0.0.1:8081) : celle des modèles géants, et d'un moteur
 *                        lancé hors de Lumen (repris tel quel, jamais arrêté pour inactivité)
 *   LUMEN_MOTEUR_CMD, LUMEN_MOTEUR_STOP_CMD   commandes de démarrage et d'arrêt (shell) de notre moteur. Dans
 *                        LUMEN_MOTEUR_CMD, {modele}, {nom}, {memoire} et {port} deviennent le fichier et le nom du modèle
 *                        choisi, le mode de mémoire (déjà entre guillemets ; « econome » au lieu d'« auto » si
 *                        moteur/lumen_moteur ne connaît pas « auto ») et le port, aussi donnés au processus dans
 *                        LUMEN_MODELE_CHOISI, LUMEN_NOM_CHOISI, LUMEN_MEMOIRE et LUMEN_PORT_CHOISI (avec {modele}, un
 *                        fichier disparu n'est pas démarré, comme sans cette commande). Sans {port}, la
 *                        commande fixe elle-même son port : un seul processus à la fois, sur LUMEN_MOTEUR_URL (comme avant
 *                        le lot B4). LUMEN_MOTEUR_STOP_CMD arrête le processus de LUMEN_MOTEUR_URL, et ceux des autres
 *                        ports s'il contient {port}
 *   LUMEN_MOTEUR_PORTS   plage des ports des processus de notre moteur (« 18100-18199 ») ; sans elle, un port libre
 *                        choisi par le système
 *   LUMEN_BUDGET_MEMOIRE mémoire que peuvent occuper ensemble les processus de notre moteur, en octets ou « 24G »,
 *                        « 20 Gio »… (à la place du budget du mode)
 *   LUMEN_PLACEMENT_CMD  commande (shell) à la place de « python -m lumen_moteur.placement » (Lumen ajoute « FICHIER
 *                        --memoire MODE --json », et --sans-ggml sous macOS) ; vide : pas de plan, l'estimation seule
 *   LUMEN_CONTEXTE       contexte de notre moteur : « auto » (défaut : ce que permet la mémoire, voir
 *                        moteur/lumen_moteur/contexte.py) ou un nombre de jetons ; donné au démarrage (--contexte)
 *   LUMEN_MODELES_DIRS   dossiers où notre moteur cherche ses modèles en plus de ~/.lumen/modeles, séparés par « : »
 *                        (~/modeles-geants:~/modeles-ia)
 *   LUMEN_MOTEUR_LISTER_CMD   commande (shell) à la place du listeur ; elle imprime le même JSON
 *   LUMEN_CATALOGUE_S    durée de validité de la liste trouvée, en secondes (30)
 *   LUMEN_MOTEUR_MODELE  un GGUF de plus pour notre moteur, ajouté s'il n'est pas déjà dans la liste
 *   LUMEN_ETAT_DIR       dossier du cache et des journaux (~/.lumen)
 *   LUMEN_DEMARRAGE_S    attente maximale d'un démarrage, en secondes (180)
 *   LUMEN_CALIBRATION_ATTENTE_S   puce graphique libre depuis combien de secondes avant de calibrer (120)
 *   LUMEN_CALIBRATION_CMD   commande (shell) à la place de « python -m lumen_moteur.preparation » pour la calibration
 *                        (Lumen ajoute « --tout DOSSIER… --calibrer-maintenant »)
 *   XDG_CONFIG_HOME, XDG_STATE_HOME   où chercher les préréglages de Strata (comme Strata lui-même)
 */
import { spawn, spawnSync, execFile } from 'node:child_process'
import { appendFileSync, closeSync, existsSync, mkdirSync, openSync, promises as fs, readFileSync, writeSync } from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import {
  arreterCalibration,
  BIBLIOTHEQUE,
  calibrationEnAttente,
  citer,
  commandeModule,
  developper,
  enClair,
  envLancement,
  ETAT_DIR,
  estWin,
  executer,
  HOME,
  lireEntrees,
  lumenInstalle,
  MOTEUR_DIR,
  MOTEUR_PY,
  shell,
  tuerGroupe,
  verrouTenu,
  vivant,
  type Commande,
  type Entree,
} from './bibliotheque'
import { sleep } from './proc'

type Obj = Record<string, unknown>

/**
 * Un modèle servi par un moteur, avec ce qu'en lit Lumen : capacités, gabarit, fichier ; pour le nôtre, en plus, ce que
 * disent le listeur et la fiche du modèle (voir Connu).
 */
export type ModeleMoteur = {
  id: string
  /**
   * Contexte (jetons) avec lequel le moteur sert ce modèle : celui qu'il annonce (/v1/models, context_length), choisi
   * d'après la mémoire (moteur/lumen_moteur/contexte.py, « --contexte auto ») ; arrêté, celui de son dernier passage
   * (moteurs.json), sinon 32 768. Jamais le contexte d'entraînement : l'interface s'en sert pour borner sa mémoire de
   * conversation (src/chat.ts, « lumen-memoire-reelle »).
   */
  ctx: number
  /** Contexte d'entraînement (en-tête GGUF, listeur) : model_info.<arch>.context_length de /api/show, comme Ollama. */
  ctxEntrainement?: number
  vision: boolean
  tools: boolean
  thinking: boolean
  template: string
  size: number
  modified: string
} & Pick<Connu, 'architecture' | 'embeddings' | 'identifiant' | 'sha256' | 'params' | 'system' | 'alias'>

/**
 * Modèle qu'un moteur sait servir, même arrêté. `preset` : préréglage Strata qui le lance. Le reste vient du listeur de
 * notre moteur et de la fiche lumen.json du modèle (agent/bibliotheque.ts) :
 *  - `taille` (octets, tous morceaux), `modifie`, `architecture`, `contexte` (contexte d'entraînement), `embeddings` ;
 *  - `vision` : un fichier de vision (mmproj) ET un encodeur d'images écrit pour son architecture (architecturesImages :
 *    qwen35 et qwen4exp, dont Qwen3.8-Flash-Next et son mmproj-Qwen3.8-Flash-Next-BF16.gguf) ;
 *  - `identifiant` : son nom d'origine (dans Ollama, ou la source téléchargée) ; l'interface s'en sert pour qu'une
 *    ancienne conversation retrouve son modèle ;
 *  - `sha256` : l'empreinte de son fichier (l'interface y reconnaît un modèle du catalogue déjà là, sous un autre nom) ;
 *  - `params` et `system` : ses réglages par défaut et sa consigne (ceux d'Ollama pour un modèle repris) ;
 *  - `alias` : pour un autre nom du même fichier (« mon-ia » sur celui de WhiteRabbitNeo), l'id du modèle qu'il double.
 *    Il n'a pas de processus à lui : celui de ce modèle le sert, avec ses propres réglages et sa propre consigne.
 */
export type Connu = {
  id: string
  fichier?: string
  preset?: string
  taille?: number
  modifie?: string
  vision?: boolean
  architecture?: string
  contexte?: number
  embeddings?: boolean
  identifiant?: string
  sha256?: string
  params?: Obj
  system?: string
  alias?: string
}

/**
 * Réglage de mémoire de notre moteur : « rapide » (cache d'experts complet), « econome » (cache réduit) ou « auto »
 * (econome au départ, l'arène des experts grandit jusqu'à la taille du mode rapide dans la mémoire vraiment libre du Mac
 * et la rend dès que d'autres applications en ont besoin : lumen_moteur/pression.py ; sur PC, il vaut econome).
 */
export type ModeMemoire = 'rapide' | 'econome' | 'auto'
export const estModeMemoire = (v: unknown): v is ModeMemoire => v === 'rapide' || v === 'econome' || v === 'auto'
/**
 * Mode qui sert à budgéter et à planifier (budgetMemoire, plan de placement) : « auto » ne grandit que dans de la mémoire
 * libre et la rend sous la pression, il ne garantit donc que l'empreinte d'« econome » (et lumen_moteur.placement ne
 * connaît pas « auto »).
 */
export const modeGaranti = (mode: ModeMemoire): 'rapide' | 'econome' => (mode === 'rapide' ? 'rapide' : 'econome')

/** Ce que la commande d'arrêt d'un moteur sait du processus visé. */
type Cible = { preset?: string; port: number; principal: boolean }

export type Moteur = {
  cle: 'strata' | 'lumen'
  /** Nom dans les messages : « Strata », « Le moteur de Lumen ». */
  nom: string
  /** Début du nom des modèles dans Lumen (« strata/ ») et chemin du traducteur (« /strata »). */
  prefixe: string
  chemin: string
  /** Adresse principale : celle de Strata ; pour le nôtre, celle des modèles géants et d'un moteur lancé hors de Lumen. */
  url: string
  famille: string
  /** Réponse aux demandes qui ne se font pas depuis Lumen (Strata : téléchargement, suppression ; les deux : copie, création). */
  geres: string
  /**
   * Commande qui le démarre avec ce modèle, ce réglage de mémoire et sur ce port (le nôtre ; Strata garde le sien) ;
   * null s'il n'est pas installé (ou le fichier du modèle introuvable).
   */
  demarrage: (k: Connu, memoire: ModeMemoire, port: number) => Commande | null
  /** Commande qui arrête ce processus ; null : Lumen arrête lui-même le processus. */
  arret: (c: Cible) => Commande | null
  connus: () => Promise<Connu[]>
  /** Message quand il ne peut pas être démarré avec ce modèle. */
  absent: (k: Connu) => string
}

export class ErreurMoteur extends Error {
  statut: number
  /** Le processus n'a pas pu écouter sur son port, pris entre-temps par un autre programme : un autre port suffira. */
  portPris = false
  constructor(statut: number, message: string) {
    super(message)
    this.statut = statut
  }
}

// ---------- réglages

const MIO = 2 ** 20
const GIO = 2 ** 30
const sansSlash = (u: string) => u.replace(/\/+$/, '')
const portDe = (url: string) => {
  const u = new URL(url)
  return u.port || (u.protocol === 'https:' ? '443' : '80')
}
const local = (url: string) => ['127.0.0.1', 'localhost', '[::1]'].includes(new URL(url).hostname)
/** Hôte d'une adresse, sans les crochets d'IPv6 (pour y écouter). */
const hoteDe = (url: string) => new URL(url).hostname.replace(/^\[(.*)\]$/, '$1')
/** La même adresse sur un autre port. */
const surPort = (url: string, port: number) => {
  const u = new URL(url)
  u.port = String(port)
  return sansSlash(u.origin)
}
const gio = (octets: number) => `${(octets / GIO).toFixed(1)} Gio`

/** « 24G », « 20 Gio », « 12.5GB », « 8000000000 » → octets (G, Go, GB : 10⁹ ; Gi, Gio, GiB : 2³⁰) ; 0 si illisible. */
function lireOctets(v: string | undefined): number {
  const x = /^\s*(\d+(?:[.,]\d+)?)\s*([kmgt]?)(i?)[ob]?\s*$/i.exec(v ?? '')
  if (!x) return 0
  return Math.round(Number(x[1].replace(',', '.')) * (x[3] ? 1024 : 1000) ** ' kmgt'.indexOf(x[2].toLowerCase() || ' '))
}

const CACHE = path.join(ETAT_DIR, 'moteurs.json')
const JOURNAUX = path.join(ETAT_DIR, 'moteur')
const DEMARRAGE_MS = (Number(process.env.LUMEN_DEMARRAGE_S) || 180) * 1000
const GARDE_MS = 30 * 60_000
/** Attente maximale de la fin d'une génération avant d'arrêter son processus pour faire de la place. */
const LIBERATION_MS = 2 * 60_000
const BUDGET = lireOctets(process.env.LUMEN_BUDGET_MEMOIRE)
/** Plage des ports de nos processus (LUMEN_MOTEUR_PORTS) ; null : un port libre choisi par le système. */
const PLAGE = (() => {
  const x = /^\s*(\d+)\s*-\s*(\d+)\s*$/.exec(process.env.LUMEN_MOTEUR_PORTS ?? '')
  const [debut, fin] = x ? [Math.max(1, Number(x[1])), Math.min(65535, Number(x[2]))] : [0, -1]
  return debut <= fin ? ([debut, fin] as const) : null
})()

/**
 * Mémoire que peuvent occuper ensemble les processus de notre moteur (comme budget_ram de lumen_moteur/placement.py) ;
 * « auto » : celle d'« econome » (modeGaranti).
 */
function budgetMemoire(mode: ModeMemoire): number {
  if (BUDGET > 0) return BUDGET
  const ram = os.totalmem()
  return modeGaranti(mode) === 'econome' ? Math.min(12 * GIO, ram / 2) : ram * (process.platform === 'darwin' ? 0.65 : 0.85)
}

/** Mémoire supposée d'un modèle sans plan de placement : ses poids, 10 % (cache KV, tampons ; 256 Mio au moins) et 512 Mio (Python). */
const estimation = (taille: number) => taille + Math.max(256 * MIO, taille / 10) + 512 * MIO

// Strata : préréglages de « strata launch », lus comme Strata les range (XDG)
const STRATA_URL = sansSlash(process.env.STRATA_URL ?? 'http://127.0.0.1:8080')
const STRATA_BIN = path.join(HOME, '.local', 'bin', 'strata')
const STRATA_PRESET = 'Flash-Next Lumen'

/** Préréglages périmés déjà signalés (un avertissement par préréglage). */
const presetsPerimes = new Set<string>()

async function presetsStrata(): Promise<Connu[]> {
  const config = path.join(process.env.XDG_CONFIG_HOME || path.join(HOME, '.config'), 'strata', 'launch-presets')
  const etat = path.join(process.env.XDG_STATE_HOME || path.join(HOME, '.local', 'state'), 'strata', 'launch')
  const port = portDe(STRATA_URL)
  const sortie: Connu[] = []
  for (const n of (await fs.readdir(config).catch((): string[] => [])).filter((n) => n.endsWith('.json'))) {
    try {
      const p = JSON.parse(await fs.readFile(path.join(config, n), 'utf8')) as Obj
      if (p.port != null && String(p.port) !== port) continue // autre adresse : un autre serveur que celui de Lumen
      // Le nom du modèle n'est connu qu'après un premier lancement du préréglage (état écrit par Strata)
      const s = JSON.parse(await fs.readFile(path.join(etat, n), 'utf8')) as Obj
      const id = String(s.model_name ?? '')
      if (!id || sortie.some((k) => k.id === id)) continue
      const args = Array.isArray(s.args) ? s.args.map(String) : []
      const i = args.indexOf('--native')
      const fichier = i >= 0 ? args[i + 1] : args.find((a) => a.endsWith('.gguf'))
      const nom = String(p.name ?? STRATA_PRESET)
      // Préréglage périmé : son dossier ou son modèle n'existe plus (supprimé, déplacé, disque débranché). Plus proposé :
      // choisi quand même, il faisait arrêter le moteur en marche pour un démarrage voué à l'échec (« This folder does
      // not exist », ~/.lumen/moteur/strata.log, 2026-12-08)
      const dossier = typeof p.model_path === 'string' && p.model_path ? developper(p.model_path) : ''
      const manque = [dossier, fichier].find((f) => !!f && !existsSync(f))
      if (manque) {
        if (!presetsPerimes.has(nom)) console.warn(`[Lumen] Préréglage Strata « ${nom} » ignoré : ${enClair(manque)} est introuvable.`)
        presetsPerimes.add(nom)
        continue
      }
      sortie.push({ id, fichier, preset: nom })
    } catch {
      /* préréglage jamais lancé ou illisible : ignoré */
    }
  }
  return sortie
}

// Notre moteur : moteur/.venv/bin/python -m lumen_moteur --modele <gguf> --nom <id> --port <port>
const LUMEN_URL = sansSlash(process.env.LUMEN_MOTEUR_URL ?? 'http://127.0.0.1:8081')
/** Dossiers où il cherche ses modèles : « : » entre deux (« ; » sous Windows, comme PATH) ; absolus, car le listeur tourne dans moteur/. */
const MODELES_DIRS = (process.env.LUMEN_MODELES_DIRS || ['~/modeles-geants', '~/modeles-ia'].join(path.delimiter))
  .split(path.delimiter)
  .map((d) => d.trim())
  .filter(Boolean)
  .map((d) => path.resolve(developper(d)))
/** Sa bibliothèque (~/.lumen/modeles) d'abord, puis LUMEN_MODELES_DIRS ; seulement ceux qui existent. */
const dossiersLumen = () => [...new Set([BIBLIOTHEQUE, ...MODELES_DIRS])].filter((d) => existsSync(d))
const MODELE_EN_PLUS = process.env.LUMEN_MOTEUR_MODELE ? path.resolve(developper(process.env.LUMEN_MOTEUR_MODELE)) : null
const CATALOGUE_MS = (Number(process.env.LUMEN_CATALOGUE_S) || 30) * 1000
/** Le listeur ne lit que des en-têtes (≈ 1 s) : au-delà, quelque chose cloche. */
const LISTEUR_MS = 30_000
/** Nom annoncé par le moteur (lumen_moteur/__main__.py) : « lumen- » + nom du fichier sans « -0000N-of-0000M.gguf », en minuscules. */
const nomLumen = (f: string) => `lumen-${path.basename(f).replace(/\.gguf$/, '').replace(/-\d{5}-of-\d{5}$/, '').toLowerCase()}`
/** Nom d'un modèle d'après son identifiant (nom_lumen de lumen_moteur/catalogue.py) : « mon-ia:latest » → « lumen-mon-ia-latest ». */
const nomDeIdentifiant = (identifiant: string) => `lumen-${identifiant.toLowerCase().replace(/[^a-z0-9._-]/g, '-')}`
/**
 * Architectures dont le moteur lit les images : les clés de MODULES dans lumen_moteur/vision/__init__.py (qwen35 :
 * Qwen3.8 27B et 9B ; qwen4exp : Qwen3.8-Flash-Next, même projecteur, sur Mac comme sur PC ; gemma4 et inkling2_loop
 * aux lots V2 et V3). Pour les autres, le fichier mmproj ne sert pas encore. Lues à chaque liste : ajouter une
 * architecture à MODULES suffit pour que /api/tags et /api/show l'annoncent (capacité « vision », bouton d'image).
 */
function architecturesImages(): Set<string> | null {
  try {
    const texte = readFileSync(path.join(MOTEUR_DIR, 'lumen_moteur', 'vision', '__init__.py'), 'utf8')
    const bloc = texte.match(/^MODULES\s*=\s*\{([^}]*)\}/m)?.[1]
    return bloc === undefined ? null : new Set([...bloc.matchAll(/["']([\w.-]+)["']\s*:/g)].map((x) => x[1]))
  } catch {
    return null // moteur sans vision/ : on s'en tient au fichier de vision
  }
}
/** Le moteur connaît --memoire (sinon argparse refuserait de démarrer) ; LUMEN_MEMOIRE lui est donné dans tous les cas. */
const moteurConnaitMemoire = () => {
  try {
    return readFileSync(path.join(MOTEUR_DIR, 'lumen_moteur', '__main__.py'), 'utf8').includes('--memoire')
  } catch {
    return false
  }
}
/**
 * Le moteur connaît le réglage « auto » : « auto » dans les choix de --memoire de lumen_moteur/__main__.py
 * (choices=("rapide", "econome", "auto")). Un moteur d'avant décembre 2026 refuserait de démarrer (argparse, ou
 * LUMEN_MEMOIRE invalide) et répondrait 400 à POST /lumen/memoire {"memoire": "auto"}.
 */
const moteurConnaitAuto = () => {
  try {
    const choix = /["']--memoire["'][^)]*?choices\s*=\s*[([]([^)\]]*)[)\]]/.exec(readFileSync(path.join(MOTEUR_DIR, 'lumen_moteur', '__main__.py'), 'utf8'))?.[1]
    return !!choix && /["']auto["']/.test(choix)
  } catch {
    return false
  }
}
/**
 * Mode donné à un processus qu'on démarre (--memoire, LUMEN_MEMOIRE, {memoire} de LUMEN_MOTEUR_CMD) : le réglage, sauf
 * « auto » pour un moteur qui ne le connaît pas, qui reçoit « econome » (ce que vaut « auto » au départ). Une commande
 * personnalisée peut lancer un autre moteur : on ne lui donne « auto » que si celui de Lumen le connaît.
 */
const modeLance = (mode: ModeMemoire): ModeMemoire => (mode === 'auto' && !moteurConnaitAuto() ? 'econome' : mode)
/**
 * Contexte demandé au moteur à son démarrage : « auto » (ce que permet la mémoire, voir moteur/lumen_moteur/contexte.py ;
 * jamais moins de 32 768), ou LUMEN_CONTEXTE (un nombre de jetons, ou « auto »). Un moteur qui ne connaît pas
 * « --contexte auto » (version d'avant décembre 2026) n'en reçoit pas : il garde son défaut (32 768).
 */
function argsContexte(): string[] {
  const voulu = (process.env.LUMEN_CONTEXTE ?? '').trim().toLowerCase() || 'auto'
  if (voulu !== 'auto' && !(Number(voulu) > 0)) return []
  try {
    const texte = readFileSync(path.join(MOTEUR_DIR, 'lumen_moteur', '__main__.py'), 'utf8')
    return texte.includes('contexte_auto') ? ['--contexte', voulu === 'auto' ? 'auto' : String(Math.floor(Number(voulu)))] : []
  } catch {
    return []
  }
}
/**
 * Notre moteur sur un port libre par modèle, plusieurs à la fois ; pas si LUMEN_MOTEUR_CMD fixe lui-même son port (sans
 * « {port} »), ni si son adresse est sur une autre machine : alors un seul processus, sur LUMEN_MOTEUR_URL.
 */
const portsDynamiques = () => local(LUMEN_URL) && (!process.env.LUMEN_MOTEUR_CMD || process.env.LUMEN_MOTEUR_CMD.includes('{port}'))
/** Un seul processus pour ce moteur (Strata, ou le nôtre sur un seul port) : démarrer un modèle arrête celui d'avant. */
const unSeul = (m: Moteur) => m.cle !== 'lumen' || !portsDynamiques()

export const MOTEURS: Moteur[] = [
  {
    cle: 'strata',
    nom: 'Strata',
    prefixe: 'strata/',
    chemin: '/strata',
    url: STRATA_URL,
    famille: 'Strata',
    geres: 'Les modèles Strata se gèrent avec Strata lui-même (« strata launch »), pas depuis Lumen.',
    demarrage: (k) =>
      process.env.STRATA_CMD
        ? shell(process.env.STRATA_CMD)
        : existsSync(STRATA_BIN)
          ? { cmd: STRATA_BIN, args: ['launch', '--preset', k.preset ?? STRATA_PRESET, '--no-tui'] }
          : null,
    arret: (c) =>
      process.env.STRATA_STOP_CMD
        ? shell(process.env.STRATA_STOP_CMD)
        : existsSync(STRATA_BIN)
          ? { cmd: STRATA_BIN, args: ['launch', '--stop', ...(c.preset ? ['--preset', c.preset] : [])] }
          : null,
    connus: presetsStrata,
    absent: (k) =>
      k.fichier && !existsSync(k.fichier)
        ? `Le préréglage Strata « ${k.preset ?? STRATA_PRESET} » vise un modèle introuvable (${enClair(k.fichier)}) : déplacé ou supprimé ? Relancez ce préréglage dans Strata, ou choisissez un autre modèle.`
        : `Strata n'est pas installé (${STRATA_BIN} introuvable).`,
  },
  {
    cle: 'lumen',
    nom: 'Le moteur de Lumen',
    prefixe: 'lumen/',
    chemin: '/lumen',
    url: LUMEN_URL,
    famille: 'Lumen',
    geres: `Le moteur de Lumen télécharge ses modèles dans ${enClair(BIBLIOTHEQUE)} (page Modèles, « Ton moteur ») et y reprend ceux d'Ollama ; il lit aussi les fichiers GGUF de ${MODELES_DIRS.map(enClair).join(' et ')} (réglage LUMEN_MODELES_DIRS), qui se rangent à la main. Copier ou créer un modèle ne se fait pas depuis Lumen.`,
    demarrage: (k, reglage, port) => {
      // « auto » seulement si notre moteur le connaît, sinon « econome » (modeLance)
      const memoire = modeLance(reglage)
      const choisi = { LUMEN_MODELE_CHOISI: k.fichier ?? '', LUMEN_NOM_CHOISI: k.id, LUMEN_MEMOIRE: memoire, LUMEN_PORT_CHOISI: String(port) }
      const cmd = process.env.LUMEN_MOTEUR_CMD
      // Fonctions de remplacement : un « $ » dans le chemin ne doit rien déclencher
      if (cmd) {
        // Une commande qui reçoit le fichier ({modele}) en a besoin : disparu, rien à démarrer (comme sans commande)
        if (cmd.includes('{modele}') && (!k.fichier || !existsSync(k.fichier))) return null
        const c = cmd
          .replace(/\{modele\}/g, () => citer(k.fichier ?? ''))
          .replace(/\{nom\}/g, () => citer(k.id))
          .replace(/\{memoire\}/g, () => citer(memoire))
          .replace(/\{port\}/g, () => String(port))
        return { ...shell(c), env: choisi }
      }
      if (!lumenInstalle() || !k.fichier || !existsSync(k.fichier)) return null
      // --nom : celui du listeur, pour que le moteur annonce exactement le nom que Lumen attend
      return {
        cmd: MOTEUR_PY,
        args: [
          ...['-m', 'lumen_moteur', '--modele', k.fichier, '--nom', k.id, '--hote', hoteDe(LUMEN_URL), '--port', String(port)],
          ...(moteurConnaitMemoire() ? ['--memoire', memoire] : []),
          ...argsContexte(),
        ],
        cwd: MOTEUR_DIR,
        env: choisi,
      }
    },
    arret: (c) => {
      const cmd = process.env.LUMEN_MOTEUR_STOP_CMD
      return cmd && (c.principal || cmd.includes('{port}')) ? shell(cmd.replace(/\{port\}/g, () => String(c.port))) : null
    },
    connus: () => connusLumen(),
    // Le fichier disparu d'abord : c'est la cause la plus précise (entrée périmée du listeur ou de sa liste gardée)
    absent: (k) =>
      lumenInstalle() || process.env.LUMEN_MOTEUR_CMD || !k.fichier || !existsSync(k.fichier)
        ? `Le moteur de Lumen ne trouve plus le fichier de « ${k.id} » (${k.fichier ? enClair(k.fichier) : 'aucun fichier'}) : déplacé ou supprimé ?`
        : `Le moteur de Lumen n'est pas installé : ${enClair(MOTEUR_PY)} introuvable (voir moteur/README.md).`,
  },
]

// ---------- état (sur globalThis : il survit aux rechargements de la configuration de Vite)

/** Un processus moteur : celui de Strata, ou l'un de ceux de notre moteur (un modèle chacun). */
type Instance = {
  /** Clé dans G.instances : « lumen:8081 », « lumen:18100 », « strata:8080 ». */
  cle: string
  moteur: Moteur['cle']
  url: string
  port: number
  /** Sur l'adresse principale du moteur (STRATA_URL, LUMEN_MOTEUR_URL), où un moteur lancé ailleurs peut aussi écouter. */
  principal: boolean
  /** Processus lancé par Lumen (chef de son groupe), tant qu'il tourne. */
  pid: number | null
  /** Lumen l'a démarré lui-même : il peut l'arrêter après inactivité. */
  lance: boolean
  /** En cours de démarrage (dans la file des démarrages) : pas encore prêt, mais pas mort non plus. */
  demarrage: boolean
  /** En cours d'arrêt : ne sert plus personne. */
  arret: boolean
  preset?: string
  /** Modèle servi : celui de son démarrage, ou celui qu'il annonce s'il a été lancé hors de Lumen. */
  modele?: string
  /** Réglage de mémoire avec lequel Lumen l'a démarré. */
  memoire?: ModeMemoire
  /** Mémoire prévue (plan de placement, sinon estimation), en octets ; la mesure compte si elle est plus grande. */
  prevu: number
  /** Modèle géant, qui tourne seul ; null : pas encore su (lancé hors de Lumen). */
  gros: boolean | null
  echeance: number | null
  minuteur: ReturnType<typeof setTimeout> | null
  /** Création (Date.now()) : début du démarrage pour l'interface. */
  depuis?: number
  /** Ce démarrage suit cet arrêt du même modèle (une veille, une mort inattendue) : l'interface le dit. */
  apres?: RaisonArret
  /** Fin du processus lancé par Lumen, si elle n'a pas été demandée : code et signal pour le journal. */
  sortie?: { code: number | null; signal: NodeJS.Signals | null }
}

/** Usage d'un modèle, chargé ou non (clé : préfixe + id). */
type Usage = {
  /** Requêtes en cours (chargement, attente de son tour, génération) : ni arrêt pour inactivité, ni place faite à ses dépens d'abord. */
  enCours: number
  /** keep_alive de sa dernière requête, en millisecondes ; < 0 : jamais d'arrêt. */
  garde: number
  /** Dernière fois qu'on s'en est servi : le moins récemment utilisé laisse sa place le premier. */
  dernier: number
  /** File de ses générations : une à la fois. */
  file: Promise<void>
  /** Requêtes qui attendent leur tour. */
  attente: number
  /**
   * Chargé par l'utilisateur (« Charger ») : jamais arrêté pour inactivité, quel que soit `garde`, jusqu'à « Décharger »,
   * la place faite à un autre modèle ou l'arrêt de Lumen. Absent d'un usage créé par une version précédente : faux.
   */
  epingle?: boolean
}

/** État d'un moteur dans la version précédente de ce module (un seul processus par moteur) : repris au rechargement. */
type EtatAncien = {
  pid?: number | null
  lance?: boolean
  preset?: string
  modele?: string
  memoire?: ModeMemoire
  garde?: number
  minuteur?: ReturnType<typeof setTimeout> | null
}

/** Liste des modèles d'un moteur trouvée par son listeur, et quand ; `entrees` : tout ce qu'il a vu, pris en charge ou non. */
type Catalogue = { at: number; liste: Connu[] | null; entrees?: Entree[] | null; enCours: Promise<Connu[]> | null; erreur: string }

/** Calibration automatique : depuis quand la puce graphique est libre, ce que Lumen a lancé, quand réessayer. */
type Calibration = {
  libreDepuis: number
  pid: number | null
  modele: string | null
  prochaine: number
  recul: number
  /** Requêtes urgentes (un message, « Charger ») qui attendent la fin d'une calibration. */
  urgences: number
  verification: boolean
  minuteur: ReturnType<typeof setInterval> | null
}

type Global = {
  etats: Map<string, EtatAncien>
  file: Promise<unknown>
  ecriture: Promise<unknown>
  cache: Record<string, Omit<ModeleMoteur, 'id'>> | null
  sortie: boolean
  /** Ajoutés après coup : absents d'un état laissé par une version précédente de ce module. */
  catalogues?: Map<string, Catalogue>
  listes?: Record<string, unknown>
  memoire?: ModeMemoire
  calibration?: Calibration
  /** Lot B4 : les processus moteur (clé « moteur:port ») et l'usage de chaque modèle (clé « préfixe + id »). */
  instances?: Map<string, Instance>
  usages?: Map<string, Usage>
  /** Arrêt de nos processus quand Lumen s'arrête : branché une seule fois, il appelle le code le plus récent. */
  sortieB4?: boolean
  arretFinal?: (code?: number) => void
  /** Dernier arrêt de chaque modèle (clé « préfixe + id ») qui n'a pas redémarré depuis : GET <chemin>/api/etat. */
  arrets?: Map<string, DernierArret>
}

const G = ((globalThis as Obj).__lumenMoteurs ??= {
  etats: new Map(),
  file: Promise.resolve(),
  ecriture: Promise.resolve(),
  cache: null,
  sortie: false,
}) as Global
const catalogues = (G.catalogues ??= new Map<string, Catalogue>())
const instances = (G.instances ??= new Map<string, Instance>())
const usages = (G.usages ??= new Map<string, Usage>())

const clePrincipale = (m: Moteur) => `${m.cle}:${portDe(m.url)}`
const moteurDe = (i: Instance) => MOTEURS.find((m) => m.cle === i.moteur) ?? MOTEURS[0]
const instancesDe = (m: Moteur) => [...instances.values()].filter((i) => i.moteur === m.cle)

function usage(m: Moteur, id: string): Usage {
  let u = usages.get(m.prefixe + id)
  if (!u) usages.set(m.prefixe + id, (u = { enCours: 0, garde: GARDE_MS, dernier: 0, file: Promise.resolve(), attente: 0 }))
  return u
}
const usageDe = (i: Instance) => (i.modele ? usage(moteurDe(i), i.modele) : null)
/** Requêtes en cours pour le modèle de ce processus (chargement, attente de son tour, génération). */
const occupation = (i: Instance) => usageDe(i)?.enCours ?? 0

function nouvelle(m: Moteur, port: number, principal: boolean, reste: Partial<Instance> = {}): Instance {
  return {
    cle: `${m.cle}:${port}`,
    moteur: m.cle,
    url: principal ? m.url : surPort(m.url, port),
    port,
    principal,
    pid: null,
    lance: false,
    demarrage: false,
    arret: false,
    prevu: 0,
    gros: null,
    echeance: null,
    minuteur: null,
    depuis: Date.now(),
    ...reste,
  }
}

// ---------- arrêts : leur raison dans le journal du moteur, et pour l'interface

/**
 * Pourquoi un processus moteur s'est arrêté : inactivité (keep_alive écoulé : sa « veille »), « Décharger », place faite
 * à un autre modèle, changement de mode mémoire, échec de démarrage, mort inattendue, modèle supprimé, Lumen s'arrête.
 */
export type RaisonArret = 'inactivite' | 'decharge' | 'place' | 'memoire' | 'echec' | 'mort' | 'suppression' | 'sortie'
export type Arret = { raison: RaisonArret; texte: string }
/** Dernier arrêt d'un modèle, tant qu'il n'a pas redémarré (GET <chemin>/api/etat). */
export type DernierArret = { modele: string; raison: RaisonArret; texte: string; quand: string; code?: number | null; signal?: string | null }

const arrets = (G.arrets ??= new Map<string, DernierArret>())
const DECHARGE: Arret = { raison: 'decharge', texte: 'déchargé à la demande (« Décharger »)' }

/** « 30 min », « 1 h 30 min », « 2 s ». */
function enDuree(ms: number): string {
  if (ms >= 3_600_000) {
    const h = Math.floor(ms / 3_600_000)
    const min = Math.round((ms % 3_600_000) / 60_000)
    return min ? `${h} h ${min} min` : `${h} h`
  }
  return ms >= 60_000 ? `${Math.round(ms / 60_000)} min` : `${Math.max(0, Math.round(ms / 1000))} s`
}

/**
 * Ajoute « === date : texte » au journal du moteur (~/.lumen/moteur/<moteur>.log), où son processus écrit aussi, comme
 * la ligne de son démarrage. Synchrone : sert aussi pendant la sortie de Lumen. Un journal impossible n'empêche rien.
 */
function journaliser(m: Moteur, texte: string) {
  try {
    mkdirSync(JOURNAUX, { recursive: true })
    appendFileSync(path.join(JOURNAUX, `${m.cle}.log`), `=== ${now()} : ${texte}\n`)
  } catch {
    /* disque plein, droits : tant pis pour le journal */
  }
}

const nomInstance = (m: Moteur, i: Instance) => `${m.nom} (${i.modele ?? 'modèle inconnu'}, port ${i.port})`

/** Lumen arrête ce processus : la raison au journal et pour l'interface. « Décharger » et la place faite à un autre désépinglent son modèle. */
function noterArret(m: Moteur, i: Instance, a: Arret) {
  journaliser(m, `Lumen arrête ${nomInstance(m, i)} : ${a.texte}`)
  if (!i.modele) return
  arrets.set(m.prefixe + i.modele, { modele: i.modele, raison: a.raison, texte: a.texte, quand: now() })
  if (a.raison === 'decharge' || a.raison === 'place' || a.raison === 'suppression') usage(m, i.modele).epingle = false
}

/**
 * Ce processus s'est arrêté sans que Lumen le demande (plantage, manque de mémoire, tué de l'extérieur) : au journal,
 * avec son code et son signal si Lumen l'a lancé, et pour l'interface ; puis oublié, pour que la requête suivante à son
 * modèle le relance. Son épinglage reste.
 */
function noterMort(m: Moteur, i: Instance) {
  if (instances.get(i.cle) !== i || i.arret) return
  const code = i.sortie?.code ?? null
  const signal = i.sortie?.signal ?? null
  const cause = signal ? `signal ${signal}` : code !== null ? `code ${code}` : i.lance ? 'code inconnu' : 'lancé hors de Lumen, code inconnu'
  const texte = `mort inattendue (${cause})`
  journaliser(m, `${nomInstance(m, i)} s'est arrêté de lui-même : ${texte}. Lumen le relancera à la prochaine requête.`)
  console.warn(`[Lumen] ${nomInstance(m, i)} s'est arrêté de lui-même (${cause}) : il sera relancé à la prochaine requête.`)
  if (i.modele) arrets.set(m.prefixe + i.modele, { modele: i.modele, raison: 'mort', texte, quand: now(), code, signal })
  oublier(i)
  memoires.delete(i.cle)
  calibration().libreDepuis = Date.now()
}

/** Ce que fait le moteur, pour l'interface (GET <chemin>/api/etat) : démarrages en cours, dernier arrêt de chaque modèle. */
export function etatMoteur(m: Moteur): { demarrages: { modele: string; depuis: string; apres?: RaisonArret }[]; arrets: DernierArret[] } {
  const demarrages = instancesDe(m).flatMap((i) =>
    i.demarrage && i.modele ? [{ modele: i.modele, depuis: new Date(i.depuis ?? Date.now()).toISOString(), ...(i.apres ? { apres: i.apres } : {}) }] : [],
  )
  const liste = [...arrets].filter(([cle]) => cle.startsWith(m.prefixe)).map(([, a]) => a)
  return { demarrages, arrets: liste.sort((a, b) => b.quand.localeCompare(a.quand)) }
}

/** Démarrages et arrêts, un à la fois pour tous les moteurs (la place se fait avant chaque démarrage). */
function exclusif<T>(fn: () => Promise<T>): Promise<T> {
  const p = G.file.then(fn, fn)
  G.file = p.catch(() => {})
  return p
}

// ---------- les modèles de notre moteur : ceux que son listeur trouve dans ~/.lumen/modeles et LUMEN_MODELES_DIRS

/**
 * Sous Windows, une commande de réglage (shell : « cmd.exe /d /s /c … ») part entre guillemets, telle quelle, comme Node
 * le fait pour shell: true ; sinon ses guillemets (citer) seraient échappés à la façon du C (\"), que cmd.exe ignore.
 */
function pourLancer(c: Commande): { cmd: string; args: string[]; verbatim: boolean } {
  const viaCmd = estWin && /(^|[\\/])cmd(\.exe)?$/i.test(c.cmd) && c.args.length === 4 && /^\/c$/i.test(c.args[2])
  return viaCmd ? { cmd: c.cmd, args: [...c.args.slice(0, 3), `"${c.args[3]}"`], verbatim: true } : { cmd: c.cmd, args: c.args, verbatim: false }
}

/** Commande qui liste nos modèles ; null : rien à lister (moteur pas installé ou trop ancien pour lister, aucun dossier). */
function commandeListeur(): Commande | null {
  if (process.env.LUMEN_MOTEUR_LISTER_CMD) return shell(process.env.LUMEN_MOTEUR_LISTER_CMD)
  const dossiers = dossiersLumen()
  // Sans lumen_moteur/catalogue.py, le moteur ne sait pas lister : inutile de lancer Python (et MLX) pour une erreur
  if (!dossiers.length || !lumenInstalle() || !existsSync(path.join(MOTEUR_DIR, 'lumen_moteur', 'catalogue.py'))) return null
  return { cmd: MOTEUR_PY, args: ['-m', 'lumen_moteur', '--lister', ...dossiers], cwd: MOTEUR_DIR }
}

/** Sortie standard d'une commande ; une erreur avec la fin de ce qu'elle a écrit si elle échoue ou dépasse `ms`. */
const sortieDe = (c: Commande, ms: number) =>
  new Promise<string>((resolve, reject) => {
    const x = pourLancer(c)
    const options = { cwd: c.cwd, env: envLancement(c.env), timeout: ms, killSignal: 'SIGKILL' as const }
    execFile(x.cmd, x.args, { ...options, maxBuffer: 32 * 2 ** 20, windowsHide: true, windowsVerbatimArguments: x.verbatim }, (err, out, errs) => {
      if (!err) return resolve(String(out))
      reject(new Error(err.killed ? `pas de réponse en ${ms / 1000} s` : (String(errs).trim() || err.message).slice(-300)))
    })
  })

/** Lance une commande et attend qu'elle finisse (`ms` au plus), sans rien en lire. */
const attendreCommande = (c: Commande, ms: number) =>
  new Promise<void>((resolve) => {
    const x = pourLancer(c)
    execFile(
      x.cmd,
      x.args,
      { cwd: c.cwd, env: envLancement(c.env), timeout: ms, killSignal: 'SIGKILL', windowsHide: true, windowsVerbatimArguments: x.verbatim },
      () => resolve(),
    )
  })

/**
 * Lit le JSON du listeur (agent/bibliotheque.ts) : seuls les modèles pris en charge deviennent des modèles de Lumen,
 * un seul par nom ; tous restent dans `entrees` (les autres seront proposés plus tard : « bientôt »).
 */
async function lireListe(sortie: string): Promise<{ liste: Connu[]; entrees: Entree[] }> {
  const entrees = await lireEntrees(sortie)
  const images = architecturesImages()
  const liste: Connu[] = []
  for (const x of entrees) {
    if (!x.pris_en_charge) continue
    // Deux fichiers du même nom dans deux dossiers : le moteur les annoncerait pareil, on garde le premier
    if (liste.some((k) => k.id === x.nom)) continue
    const vision = !!x.vision && (!images || !x.architecture || images.has(x.architecture))
    const k: Connu = {
      id: x.nom,
      fichier: x.chemin,
      ...(x.taille > 0 ? { taille: x.taille } : {}),
      ...(x.modifie ? { modifie: x.modifie } : {}),
      ...(vision ? { vision: true } : {}),
      ...(x.architecture ? { architecture: x.architecture } : {}),
      ...(x.contexte ? { contexte: x.contexte } : {}),
      ...(x.embeddings ? { embeddings: true } : {}),
      ...(x.identifiant ? { identifiant: x.identifiant } : {}),
      ...(x.sha256 ? { sha256: x.sha256 } : {}),
      ...(x.params ? { params: x.params } : {}),
      ...(x.system ? { system: x.system } : {}),
    }
    liste.push(k)
    // Ses autres noms (fiche : « alias ») : chacun un modèle, sur le même fichier et le même processus
    for (const a of x.alias ?? []) {
      const id = nomDeIdentifiant(a.identifiant)
      if (liste.some((y) => y.id === id)) continue
      const { params: _p, system: _s, ...commun } = k
      liste.push({ ...commun, id, identifiant: a.identifiant, ...(a.params ? { params: a.params } : {}), ...(a.system ? { system: a.system } : {}), alias: k.id })
    }
  }
  return { liste, entrees }
}

async function rafraichir(c: Catalogue): Promise<Connu[]> {
  const cmd = commandeListeur()
  let liste: Connu[]
  try {
    const lu = cmd ? await lireListe(await sortieDe(cmd, LISTEUR_MS)) : { liste: [], entrees: [] }
    liste = lu.liste
    c.entrees = lu.entrees
    // Attendue (quelques ms) : sans cela, un Lumen arrêté juste après gardait l'ancienne liste sur disque, avec des
    // modèles retirés depuis (course vue dans scripts/test-moteurs.mjs, cas 14)
    if (cmd) await Promise.all([memoriserListe('lumen', liste), memoriserListe('lumen-entrees', lu.entrees)])
    c.erreur = ''
  } catch (e) {
    const msg = (e as Error).message
    if (msg !== c.erreur) console.warn(`[Lumen] Le moteur de Lumen n'a pas pu lister ses modèles (${msg}) : dernière liste connue gardée.`)
    c.erreur = msg
    // Dernière liste connue : celle d'avant, sinon celle gardée sur disque (Lumen vient de démarrer)
    liste = c.liste ?? (await listeSurDisque('lumen')) ?? []
    c.entrees ??= (await entreesSurDisque()) ?? []
  }
  c.liste = liste
  c.at = Date.now()
  return liste
}

/** Modèles trouvés par le listeur, gardés CATALOGUE_MS : l'interface redemande la liste toutes les 30 s. */
async function catalogueLumen(): Promise<Connu[]> {
  let c = catalogues.get('lumen')
  if (!c) catalogues.set('lumen', (c = { at: 0, liste: null, entrees: null, enCours: null, erreur: '' }))
  if (c.liste && Date.now() - c.at < CATALOGUE_MS) return c.liste
  const cat = c
  cat.enCours ??= rafraichir(cat).finally(() => (cat.enCours = null))
  // Une liste plus ancienne existe : on ne la fait pas attendre plus de 3 s (l'interface abandonne au bout de 5)
  return cat.liste ? Promise.race([cat.enCours, sleep(3000).then(() => cat.liste ?? [])]) : cat.enCours
}

/** Modèles de notre moteur : ceux du listeur, plus LUMEN_MOTEUR_MODELE s'il n'y est pas déjà. */
async function connusLumen(): Promise<Connu[]> {
  const liste = await catalogueLumen()
  const f = MODELE_EN_PLUS
  if (!f || !existsSync(f) || !(process.env.LUMEN_MOTEUR_CMD || lumenInstalle())) return liste
  const id = nomLumen(f)
  return liste.some((k) => k.id === id || k.fichier === f) ? liste : [...liste, { id, fichier: f }]
}

/** Fichier annexe (couche MTP rangée à côté du modèle) : ni un modèle à proposer, ni un « bientôt ». */
const annexe = (e: Entree) => /-mtp$/i.test(e.architecture ?? '') || /fichier annexe/i.test(e.raison ?? '')

/**
 * Tout ce que le listeur a vu (prêt ou non) et, à part, les modèles que le moteur ne sait pas encore lire (« bientôt
 * avec ton moteur » : repris d'Ollama, d'une architecture pas encore écrite), sans les fichiers annexes.
 */
export async function bibliothequeLumen(): Promise<{ entrees: Entree[]; bientot: Entree[] }> {
  await catalogueLumen()
  const entrees = catalogues.get('lumen')?.entrees ?? []
  const vus = new Set<string>()
  const bientot = entrees.filter((e) => {
    if (e.pris_en_charge || annexe(e) || vus.has(e.chemin)) return false
    vus.add(e.chemin)
    return true
  })
  return { entrees, bientot }
}

/** La liste est à relire tout de suite (modèle téléchargé, supprimé, repris d'Ollama). */
export function invaliderListe() {
  const c = catalogues.get('lumen')
  if (c) c.at = 0
  fichiers.clear()
  plans.clear()
}

// ---------- mémoire d'un modèle : plan de placement, sinon estimation

const PLACEMENT_MS = 30_000
const PLAN_GARDE_MS = 10 * 60_000
const plans = new Map<string, { at: number; plan: Promise<Obj | null> }>()

/**
 * « python -m lumen_moteur.placement FICHIER --memoire MODE --json » (sous macOS sans ggml : MLX y calcule, et la puce
 * graphique reste à l'écart). Le planificateur ne connaît que « rapide » et « econome » (modeGaranti).
 */
function commandePlacement(fichier: string, mode: 'rapide' | 'econome'): Commande | null {
  const args = [fichier, '--memoire', mode, '--json', ...(process.platform === 'darwin' ? ['--sans-ggml'] : [])]
  const remplacement = process.env.LUMEN_PLACEMENT_CMD
  if (remplacement !== undefined) return remplacement.trim() ? shell([remplacement, ...args.map(citer)].join(' ')) : null
  if (!lumenInstalle() || !existsSync(path.join(MOTEUR_DIR, 'lumen_moteur', 'placement.py'))) return null
  return { cmd: MOTEUR_PY, args: ['-m', 'lumen_moteur.placement', ...args], cwd: MOTEUR_DIR }
}

/**
 * Plan de placement de ce modèle dans ce mode (Plan.vers_dict de lumen_moteur/placement.py), gardé 10 min ; null s'il
 * n'y en a pas. « auto » : celui d'« econome », la plus petite empreinte garantie (modeGaranti).
 */
function planDe(k: Connu, reglage: ModeMemoire): Promise<Obj | null> {
  if (!k.fichier) return Promise.resolve(null)
  const mode = modeGaranti(reglage)
  const cle = `${k.fichier}|${mode}`
  const deja = plans.get(cle)
  if (deja && Date.now() - deja.at < PLAN_GARDE_MS) return deja.plan
  const fichier = k.fichier
  const plan = (async (): Promise<Obj | null> => {
    const c = commandePlacement(fichier, mode)
    if (!c) return null
    try {
      const p = (JSON.parse(await sortieDe(c, PLACEMENT_MS)) as Obj | null)?.[mode] as Obj | undefined
      return p && typeof p === 'object' && typeof p.repartition === 'string' && !p.erreur ? p : null
    } catch (e) {
      console.warn(`[Lumen] Pas de plan de placement pour « ${k.id} » (${(e as Error).message.slice(0, 200)}) : taille estimée d'après son fichier.`)
      return null
    }
  })()
  plans.set(cle, { at: Date.now(), plan })
  return plan
}

/** Ce qu'un modèle demande : sa mémoire (octets), et s'il doit tourner seul. */
type Besoin = { octets: number; gros: boolean }

async function besoinDe(m: Moteur, k: Connu, memoire: ModeMemoire, avecPlan = true): Promise<Besoin> {
  const taille = k.taille || (await fileInfo(k.fichier ?? '')).size
  // Strata ne sert que des modèles géants ; notre moteur sur un seul port : un modèle à la fois
  if (unSeul(m)) return { octets: estimation(taille), gros: true }
  // Plus gros que toute la mémoire permise : ses experts seront lus sur le SSD (Flash-Next : 63 Go sur 32)
  if (taille > budgetMemoire('rapide')) return { octets: Math.min(estimation(taille), budgetMemoire(memoire)), gros: true }
  const plan = avecPlan ? await planDe(k, memoire) : null
  const ram = Number(plan?.octets_ram)
  return { octets: ram > 0 ? ram : estimation(taille), gros: plan?.repartition === 'ssd' }
}

// ---------- ce que sert un moteur

const now = () => new Date().toISOString()

const getJson = async <T>(url: string, ms = 3000): Promise<T> => {
  const r = await fetch(url, { signal: AbortSignal.timeout(ms) })
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
  return (await r.json()) as T
}

const charge = (m: Obj) => ((m.status as Obj | undefined)?.value ?? 'loaded') === 'loaded'

type Sonde = { etat: 'arrete' } | { etat: 'occupe' } | { etat: 'chargement' } | { etat: 'pret'; ids: string[] }

/** arrete : personne n'écoute ; occupe : pas de réponse à temps ; chargement : répond, mais aucun modèle prêt. */
async function sonder(url: string, ms = 3000): Promise<Sonde> {
  try {
    const r = await fetch(`${url}/v1/models`, { signal: AbortSignal.timeout(ms) })
    if (!r.ok) return { etat: 'chargement' }
    const ids = (((await r.json()) as { data?: Obj[] }).data ?? []).filter(charge).map((x) => String(x.id))
    return ids.length ? { etat: 'pret', ids } : { etat: 'chargement' }
  } catch (e) {
    return (e as Error).name === 'TimeoutError' ? { etat: 'occupe' } : { etat: 'arrete' }
  }
}

type Vue = { i: Instance; s: Sonde }

function oublier(i: Instance) {
  annuler(i)
  if (instances.get(i.cle) === i) instances.delete(i.cle)
}

/**
 * Les processus de ce moteur qui tournent (ou démarrent), sondés : ceux que Lumen a lancés, et celui qui écoute sur
 * l'adresse principale s'il a été lancé ailleurs (repris ici, jamais arrêté pour inactivité). Ceux qui se sont arrêtés
 * d'eux-mêmes sont oubliés.
 */
async function vivantes(m: Moteur, ms = 3000): Promise<Vue[]> {
  const vues = await Promise.all(
    instancesDe(m).map(async (i): Promise<Vue> => ({ i, s: i.demarrage || i.arret ? { etat: 'chargement' } : await sonder(i.url, ms) })),
  )
  const sortie: Vue[] = []
  for (const v of vues) {
    if (v.s.etat === 'arrete' && !(v.i.pid && vivant(v.i.pid))) {
      // Arrêté de lui-même (Lumen ne l'arrêtait pas : sinon il serait « en arrêt », pas sondé) : noté, puis oublié
      noterMort(m, v.i)
      oublier(v.i)
      continue
    }
    // Lancé hors de Lumen : son modèle est celui qu'il annonce (relancé avec un autre : sa taille est à revoir)
    if (v.s.etat === 'pret' && !v.i.lance && v.i.modele !== v.s.ids[0]) Object.assign(v.i, { modele: v.s.ids[0], gros: null, prevu: 0 })
    sortie.push(v)
  }
  const cle = clePrincipale(m)
  if (!instances.has(cle)) {
    const s = await sonder(m.url, ms)
    if (s.etat !== 'arrete' && !instances.has(cle)) {
      const i = nouvelle(m, Number(portDe(m.url)), true, { modele: s.etat === 'pret' ? s.ids[0] : undefined })
      instances.set(cle, i)
      sortie.push({ i, s })
    }
  }
  return sortie
}

/**
 * Ce processus sert déjà `id` : prêt avec lui, ou trop occupé pour répondre (il génère) alors qu'on sait qu'il le sert.
 * Occupé, lancé hors de Lumen et jamais vu prêt : avec un seul processus (Strata, notre moteur sur un seul port), on ne
 * peut pas savoir, la requête attendra son tour chez lui.
 */
const sertId = (m: Moteur, v: Vue, id: string) =>
  !v.i.demarrage &&
  !v.i.arret &&
  (v.s.etat === 'pret' ? v.s.ids.includes(id) : v.s.etat === 'occupe' && (v.i.modele ?? (unSeul(m) ? id : undefined)) === id)

const servant = async (m: Moteur, id: string): Promise<Instance | null> => (await vivantes(m)).find((v) => sertId(m, v, id))?.i ?? null

/** Adresse du processus qui sert `id` en ce moment, sans rien démarrer (« Répondre directement » : agent/strata.ts). */
export async function adresseServant(m: Moteur, id: string): Promise<string | null> {
  return (await servant(m, id))?.url ?? null
}

const fichiers = new Map<string, { size: number; modified: string }>()

/** Taille sur disque du modèle : tous les morceaux « …-0000N-of-0000M.gguf » de son fichier principal. */
async function fileInfo(file: string): Promise<{ size: number; modified: string }> {
  const known = fichiers.get(file)
  if (known) return known
  const info = { size: 0, modified: now() }
  try {
    const dir = path.dirname(file)
    const base = path.basename(file)
    const shard = base.match(/^(.*)-\d{5}-of-(\d{5})\.gguf$/i)
    const names = shard ? (await fs.readdir(dir)).filter((n) => n.startsWith(`${shard[1]}-`) && n.endsWith(`-of-${shard[2]}.gguf`)) : [base]
    for (const n of names) info.size += (await fs.stat(path.join(dir, n))).size
    info.modified = (await fs.stat(file)).mtime.toISOString()
  } catch {
    /* fichier inconnu : taille 0 */
  }
  if (file) fichiers.set(file, info)
  return info
}

/** Taille et date d'un modèle connu : celles du listeur, sinon lues sur le disque. */
async function tailleDe(k: Connu): Promise<{ size: number; modified: string }> {
  if (!k.taille) return fileInfo(k.fichier ?? '')
  return { size: k.taille, modified: k.modifie ?? (await fileInfo(k.fichier ?? '')).modified }
}

/**
 * Gabarit de DeepSeek V4 (balisage « DSML ») qui décrit les outils au modèle. Strata 0.2.13 traduit ses appels d'outils dans
 * les deux sens, mais annonce supports_tools: false : il n'y cherche que les balises <tool_call> des autres modèles.
 */
export const outilsDsml = (gabarit: string) => gabarit.includes('DSML') && /\btools\b/.test(gabarit)

/**
 * Modèles servis par ce processus (null s'il ne répond pas), capacités et gabarit lus dans /props ; gardés en cache.
 * /props muet (moteur occupé ou qui démarre) : `props` vaut null et rien de ce qu'il dit n'est connu. Avant, il comptait
 * pour vide : gabarit « », sans réflexion ni vision, écrits dans moteurs.json par-dessus ce qui y était, et le pont
 * (agent/strata.ts, gabaritServi) relisait /props à chaque requête. Maintenant, ce qui est gardé reste (seul le contexte,
 * lu dans /v1/models, est à jour), rien n'est écrit, et la lecture suivante redemande /props.
 */
async function lire(m: Moteur, i: Instance): Promise<{ modeles: ModeleMoteur[]; props: Obj | null } | null> {
  try {
    const [list, props] = await Promise.all([getJson<{ data?: Obj[] }>(`${i.url}/v1/models`), getJson<Obj>(`${i.url}/props`).catch((): null => null)])
    if (!props) {
      const modeles = await Promise.all(
        (list.data ?? []).filter(charge).map(async (x): Promise<ModeleMoteur> => {
          const id = String(x.id)
          const ctx = Number(x.context_length ?? x.max_model_len) || 32768
          const garde = await enCache(m, id).catch(() => undefined)
          if (garde) return { ...garde, ctx }
          // Jamais lu : les capacités supposées de modeles(), sans rien en garder
          const vision = ((x.architecture as Obj | undefined)?.input_modalities as string[] | undefined)?.includes('image') === true
          return { id, ctx, vision, tools: true, thinking: true, template: '', size: 0, modified: now() }
        }),
      )
      return { modeles, props: null }
    }
    const template = String(props.chat_template ?? '')
    const caps = (props.chat_template_caps ?? {}) as Obj
    const vision = (props.modalities as Obj | undefined)?.vision === true
    const file = await fileInfo(String(props.model_path ?? ''))
    const modeles = (list.data ?? []).filter(charge).map((x) => ({
      id: String(x.id),
      ctx: Number(x.context_length ?? x.max_model_len) || 32768,
      vision: vision || ((x.architecture as Obj | undefined)?.input_modalities as string[] | undefined)?.includes('image') === true,
      tools: caps.supports_tools !== false || outilsDsml(template),
      thinking: template.includes('<think>'),
      template,
      size: file.size,
      modified: file.modified,
    }))
    void memoriser(m, modeles)
    return { modeles, props }
  } catch {
    return null
  }
}

/** Modèles servis par les processus du moteur qui tournent (null s'il n'y en a aucun), avec capacités et gabarit. */
export async function modelesActifs(m: Moteur): Promise<ModeleMoteur[] | null> {
  const prets = (await vivantes(m)).filter((v) => !v.i.demarrage && !v.i.arret && (v.s.etat === 'pret' || v.s.etat === 'chargement'))
  const lus = await Promise.all(prets.map((v) => lire(m, v.i)))
  if (!lus.some(Boolean)) return null
  const vus = new Set<string>()
  return lus.flatMap((l) => l?.modeles ?? []).filter((x) => !vus.has(x.id) && !!vus.add(x.id))
}

/** Un modèle chargé, pour /api/ps. */
export type Charge = {
  modele: ModeleMoteur
  port: number
  /** Mémoire occupée en tout (mesurée, sinon prévue), en octets : RAM, plus ce qu'il a sur une carte graphique à part. */
  size: number
  /**
   * Sur la carte graphique : mesurée par notre moteur (/props, lumen_carte_octets ; 0 sur le processeur seul) ; sinon
   * d'après le plan du moteur s'il le donne, sinon tout (mémoire unifiée du Mac).
   */
  size_vram: number
  expires_at: string
  /** Requêtes qui attendent leur tour. */
  attente: number
  /** Plan de placement annoncé par le moteur (/props, « lumen_plan »). */
  plan: Obj | null
  /** Chargé par l'utilisateur (« Charger ») : gardé jusqu'à « Décharger » ou l'arrêt de Lumen. */
  epingle: boolean
}

/** Les modèles chargés, un élément par modèle : mémoire, échéance, port, file d'attente, plan. */
export async function charges(m: Moteur): Promise<Charge[]> {
  const vues = (await vivantes(m)).filter((v) => !v.i.demarrage && !v.i.arret)
  const parVue = await Promise.all(
    vues.map(async ({ i, s }): Promise<Charge[]> => {
      const lu = s.etat === 'occupe' ? null : await lire(m, i)
      let modeles = lu?.modeles ?? []
      // Trop occupé pour répondre (il génère) : ce qu'on sait de son modèle
      if (!modeles.length && s.etat === 'occupe' && i.modele) {
        const vu = await enCache(m, i.modele)
        if (vu) modeles = [vu]
      }
      if (!modeles.length) return []
      const p = lu?.props?.lumen_plan
      const plan = p && typeof p === 'object' && !Array.isArray(p) ? (p as Obj) : null
      const { ram, carte } = await mesureDe(i, lu?.props ?? undefined)
      // Comme /api/ps d'Ollama : size en tout (RAM, plus la carte graphique à part), size_vram sur la carte. Mesurées
      // par le moteur s'il les donne (0 sur le processeur seul) ; sinon le plan de placement, sinon tout sur la puce
      // (mémoire unifiée du Mac)
      const size = ram > 0 ? ram + (carte ?? 0) : Math.max(i.prevu, carte ?? 0)
      const size_vram = carte !== null ? Math.min(carte, size) : plan ? Math.min(size, Math.max(0, Number(plan.octets_carte) || 0)) : size
      return modeles.map((x) => ({
        modele: x,
        port: i.port,
        size,
        size_vram,
        expires_at: echeance(m, x.id),
        attente: usage(m, x.id).attente,
        plan,
        epingle: !!usage(m, x.id).epingle,
      }))
    }),
  )
  return parVue.flat()
}

// ---------- ~/.lumen/moteurs.json : capacités des modèles et dernière liste de chaque listeur

const lireFichier = async (): Promise<Obj> => {
  try {
    return (JSON.parse(await fs.readFile(CACHE, 'utf8')) as Obj | null) ?? {}
  } catch {
    return {}
  }
}

async function lireCache(): Promise<NonNullable<Global['cache']>> {
  G.cache ??= ((await lireFichier()).modeles ?? {}) as NonNullable<Global['cache']>
  return G.cache
}

async function lireListes(): Promise<Record<string, unknown>> {
  G.listes ??= ((await lireFichier()).listes ?? {}) as Record<string, unknown>
  return G.listes
}

/** Dernière liste trouvée par le listeur, gardée sur disque : reprise s'il échoue juste après le démarrage de Lumen. */
async function listeSurDisque(cle: string): Promise<Connu[] | undefined> {
  const l = (await lireListes())[cle]
  return Array.isArray(l) ? (l as Connu[]).filter((k) => typeof k?.id === 'string' && k.id) : undefined
}

async function entreesSurDisque(): Promise<Entree[] | undefined> {
  const l = (await lireListes())['lumen-entrees']
  return Array.isArray(l) ? (l as Entree[]).filter((e) => typeof e?.nom === 'string' && typeof e?.chemin === 'string') : undefined
}

/**
 * Mode par défaut, quand aucun réglage n'est enregistré : « auto » sous macOS (econome tant que le Mac manque de
 * mémoire, aussi rapide que « rapide » quand elle est libre, jamais d'échange sur le disque provoqué par Lumen) ;
 * « rapide » ailleurs : sur PC (Windows, Linux : ggml), le moteur ne relève pas la mémoire et « auto » y vaudrait
 * « econome », un recul par rapport au défaut d'avant.
 */
const MEMOIRE_PAR_DEFAUT = (): ModeMemoire => (process.platform === 'darwin' ? 'auto' : 'rapide')

/** Réglage de mémoire de notre moteur : celui enregistré (gardé tel quel), sinon le défaut du système (MEMOIRE_PAR_DEFAUT). */
async function lireMemoire(): Promise<ModeMemoire> {
  if (!G.memoire) {
    const v = (await lireFichier()).memoire
    G.memoire ??= estModeMemoire(v) ? v : MEMOIRE_PAR_DEFAUT()
  }
  return G.memoire
}

/**
 * Applique `maj` puis, si elle a changé quelque chose, réécrit le fichier (en entier, sans perdre les clés qu'on ne
 * connaît pas ; fichier temporaire puis renommage : jamais à moitié écrit) ; une écriture à la fois.
 */
function sauver(maj: () => Promise<boolean>): Promise<void> {
  const tache = G.ecriture.then(async () => {
    if (!(await maj())) return
    const [avant, modeles, listes, memoire] = await Promise.all([lireFichier(), lireCache(), lireListes(), lireMemoire()])
    await fs.mkdir(ETAT_DIR, { recursive: true })
    await fs.writeFile(`${CACHE}.tmp`, JSON.stringify({ ...avant, version: 1, modeles, listes, memoire }, null, 1))
    await fs.rename(`${CACHE}.tmp`, CACHE)
  })
  G.ecriture = tache.catch(() => {})
  return tache.catch(() => {})
}

/** Capacités et gabarit gardés : la liste et /api/show en ont besoin moteur arrêté. */
function memoriser(m: Moteur, modeles: ModeleMoteur[]): Promise<void> {
  return sauver(async () => {
    const cache = await lireCache()
    let change = false
    for (const { id, ...reste } of modeles) {
      if (JSON.stringify(cache[m.prefixe + id]) === JSON.stringify(reste)) continue
      cache[m.prefixe + id] = reste
      change = true
    }
    return change
  })
}

function memoriserListe(cle: string, liste: unknown[]): Promise<void> {
  return sauver(async () => {
    const listes = await lireListes()
    if (JSON.stringify(listes[cle]) === JSON.stringify(liste)) return false
    listes[cle] = liste
    return true
  })
}

/** Capacités d'un modèle d'après le cache, moteur arrêté (undefined s'il n'a jamais tourné). */
export async function enCache(m: Moteur, id: string): Promise<ModeleMoteur | undefined> {
  const c = (await lireCache())[m.prefixe + id]
  return c ? { id, ...c } : undefined
}

/**
 * Tous les modèles du moteur : ceux qu'il sert s'il tourne, puis ceux qu'il sait servir (même arrêté), alias compris,
 * avec ce qu'en disent le listeur et la fiche (Connu). Capacités : celles lues quand le modèle (ou celui qu'il double)
 * a tourné ; sinon supposées : outils et réflexion, la vision d'après Connu.vision ; un modèle d'embeddings n'a
 * aucune de celles de la discussion.
 */
export async function modeles(m: Moteur): Promise<{ tous: ModeleMoteur[]; actifs: ModeleMoteur[] }> {
  const [actifs, connus] = await Promise.all([modelesActifs(m).then((x) => x ?? []), m.connus()])
  const enrichis: ModeleMoteur[] = []
  for (const k of connus) {
    if (enrichis.some((x) => x.id === k.id)) continue
    const cle = k.alias ?? k.id
    const [file, vu] = await Promise.all([tailleDe(k), enCache(m, cle)])
    const actif = actifs.find((x) => x.id === cle)
    const lu = actif ?? vu
    const base = lu ?? { id: k.id, ctx: 32768, vision: k.vision === true, tools: true, thinking: true, template: '', size: 0, modified: now() }
    // Vision : ce que dit le moteur qui tourne ; sinon le cache OU la liste. Un fichier de vision ajouté après le dernier
    // passage du modèle (cache « sans vision ») doit faire apparaître le bouton d'image tout de suite.
    const vision = actif ? actif.vision : base.vision || k.vision === true
    enrichis.push({
      ...base,
      vision,
      ...(file.size || !lu ? file : {}),
      id: k.id,
      // Celui du moteur (qui tourne, sinon son dernier passage) ; le contexte d'entraînement reste à part
      ctx: base.ctx,
      ...(k.contexte ? { ctxEntrainement: k.contexte } : {}),
      ...(k.embeddings ? { vision: false, tools: false, thinking: false, embeddings: true } : {}),
      ...(k.architecture ? { architecture: k.architecture } : {}),
      ...(k.identifiant ? { identifiant: k.identifiant } : {}),
      ...(k.sha256 ? { sha256: k.sha256 } : {}),
      ...(k.params ? { params: k.params } : {}),
      ...(k.system ? { system: k.system } : {}),
      ...(k.alias ? { alias: k.alias } : {}),
    })
  }
  // Ceux qui tournent d'abord (ils répondent tout de suite), puis les autres ; un moteur lancé hors de Lumen avec un
  // modèle qu'il n'a pas dans sa liste reste visible
  const tourne = (x: ModeleMoteur) => actifs.some((a) => a.id === (x.alias ?? x.id))
  const tous = [...enrichis.filter(tourne), ...actifs.filter((a) => !enrichis.some((x) => x.id === a.id)), ...enrichis.filter((x) => !tourne(x))]
  return { tous, actifs }
}

/**
 * Le modèle dont le processus sert `id` : lui-même, ou, pour un alias, le modèle dont il partage le fichier ; avec ce
 * qu'on sait de `id` (ses réglages et sa consigne), null s'il n'est pas dans la liste.
 */
export async function resoudre(m: Moteur, id: string): Promise<{ id: string; connu: Connu | null }> {
  const k = (await m.connus()).find((x) => x.id === id) ?? null
  return { id: k?.alias ?? id, connu: k }
}

// ---------- mémoire occupée et processus qui écoutent

const run = (cmd: string, args: string[]) =>
  new Promise<string>((resolve) => execFile(cmd, args, { timeout: 2000, windowsHide: true }, (err, out) => resolve(err ? '' : String(out))))

/** Processus qui écoutent sur le port de cette adresse locale : lsof (macOS, Linux), ss (Linux sans lsof), netstat (Windows). */
async function ecouteurs(url: string): Promise<number[]> {
  if (!local(url)) return []
  const port = portDe(url)
  let pids: number[]
  if (estWin) {
    // « TCP    127.0.0.1:8081    0.0.0.0:0    LISTENING    1234 » : une adresse distante nulle, quelle que soit la langue
    pids = (await run('netstat', ['-ano', '-p', 'TCP']))
      .split(/\r?\n/)
      .map((l) => l.trim().split(/\s+/))
      .filter((c) => c.length >= 5 && /^TCP/i.test(c[0]) && c[1].endsWith(`:${port}`) && /^(0\.0\.0\.0|\[::\]):0$/.test(c[2]))
      .map((c) => Number(c[c.length - 1]))
  } else {
    pids = (await run('lsof', ['-t', `-iTCP:${port}`, '-sTCP:LISTEN'])).split(/\s+/).filter(Boolean).map(Number)
    if (!pids.length && process.platform === 'linux') pids = [...(await run('ss', ['-Hltnp', `sport = :${port}`])).matchAll(/pid=(\d+)/g)].map((x) => Number(x[1]))
  }
  return [...new Set(pids)].filter((pid) => pid > 1 && pid !== process.pid)
}

/** Mémoire d'un processus moteur : en RAM (0 si on ne sait pas la lire), et sur une carte graphique à part (null : il ne le dit pas). */
type Mesure = { ram: number; carte: number | null }

const memoires = new Map<string, { at: number; mesure: Promise<Mesure> }>()

/** Mémoire réellement occupée par un processus moteur (lui, celui qui écoute sur son port, et leurs enfants), en octets. */
function mesureDe(i: Instance, props?: Obj): Promise<Mesure> {
  const deja = memoires.get(i.cle)
  if (deja && Date.now() - deja.at < 2000) return deja.mesure
  const mesure = (async (): Promise<Mesure> => {
    let carte: number | null = null
    // Notre moteur annonce lui-même sa mémoire (/props) : lumen_empreinte_octets en RAM (macOS : comme le « Mémoire »
    // du Moniteur d'activité, la RSS de ps sous-compte la mémoire de la puce graphique de MLX, mesuré : 16,9 Go de
    // RSS pour 20 Go d'empreinte avec CYBER-FROST ; Windows : l'ensemble de travail, que ps ne donne pas), et
    // lumen_carte_octets sur la carte graphique (0 sur le processeur seul ; absent ou null avec MLX)
    if (i.moteur === 'lumen') {
      const p = props ?? (await getJson<Obj>(`${i.url}/props`, 1500).catch((): Obj => ({})))
      const c = p.lumen_carte_octets
      if (typeof c === 'number' && Number.isFinite(c) && c >= 0) carte = c
      const empreinte = Number(p.lumen_empreinte_octets)
      if (empreinte > 0) return { ram: empreinte, carte }
    }
    if (estWin) return { ram: 0, carte }
    const tree = new Set(await ecouteurs(i.url))
    if (i.pid && vivant(i.pid)) tree.add(i.pid)
    if (!tree.size) return { ram: 0, carte }
    const rows = (await run('ps', ['-A', '-o', 'pid=,ppid=,rss=']))
      .trim()
      .split('\n')
      .map((l) => l.trim().split(/\s+/).map(Number))
    for (let grew = true; grew; ) {
      grew = false
      for (const [pid, ppid] of rows) if (tree.has(ppid) && !tree.has(pid)) (tree.add(pid), (grew = true))
    }
    return { ram: rows.reduce((n, [pid, , rss]) => (tree.has(pid) ? n + rss * 1024 : n), 0), carte }
  })()
  memoires.set(i.cle, { at: Date.now(), mesure })
  return mesure
}

/** Mémoire réellement occupée en RAM par un processus moteur, en octets ; 0 si on ne sait pas la lire (le budget ne compte que la RAM). */
const memoireDe = async (i: Instance, props?: Obj): Promise<number> => (await mesureDe(i, props)).ram

// ---------- démarrage et arrêt

/** Windows : tout l'arbre du processus, d'un coup (pas de SIGTERM là-bas ; le python.exe d'un venv n'est qu'un lanceur). */
const tuerArbre = (pid: number) => attendreCommande({ cmd: 'taskkill', args: ['/PID', String(pid), '/T', '/F'] }, 15_000)

async function tuerEcouteurs(url: string, signal: NodeJS.Signals) {
  for (const pid of await ecouteurs(url)) {
    if (estWin) {
      await tuerArbre(pid)
      continue
    }
    try {
      process.kill(pid, signal)
    } catch {
      /* déjà terminé */
    }
  }
}

/** Plus personne n'écoute sur cette adresse. */
async function attendreArret(url: string, ms: number): Promise<boolean> {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(300)) if ((await sonder(url, 1000)).etat === 'arrete') return true
  return false
}

/** Le processus lancé par Lumen est terminé (plus sûr que l'adresse : un autre moteur peut déjà y écouter). */
async function attendreFin(pid: number, ms: number): Promise<boolean> {
  for (const fin = Date.now() + ms; Date.now() < fin; await sleep(200)) if (!vivant(pid)) return true
  return !vivant(pid)
}

/** Arrête le processus que Lumen a lancé, sans toucher à ce qui écoute peut-être sur son port. */
async function tuerLance(pid: number) {
  if (estWin) {
    await tuerArbre(pid)
    await attendreFin(pid, 10_000)
    return
  }
  tuerGroupe(pid, 'SIGTERM')
  if (!(await attendreFin(pid, 20_000))) {
    tuerGroupe(pid, 'SIGKILL')
    await attendreFin(pid, 5_000)
  }
}

const finJournal = async (journal: string) =>
  (await fs.readFile(journal, 'utf8').catch(() => ''))
    .split('\n')
    .filter((l) => l.trim())
    .slice(-6)
    .join('\n')
    .slice(-800)

/** Le moteur n'a pas pu écouter sur son port (Python, sous macOS, Linux ou Windows). */
const PORT_PRIS = /address already in use|eaddrinuse|errno 48|errno 98|10048/i

/** Démarre un processus de `m` qui sert `k` sur `port`, et attend qu'il réponde. */
async function lancer(m: Moteur, k: Connu, besoin: Besoin, memoire: ModeMemoire, port: number, principal: boolean): Promise<Instance> {
  const c = m.demarrage(k, memoire, port)
  if (!c) throw new ErreurMoteur(503, m.absent(k))
  // Après une veille ou une mort inattendue : l'interface dit « le moteur redémarre »
  const apres = arrets.get(m.prefixe + k.id)?.raison
  const i = nouvelle(m, port, principal, { lance: true, demarrage: true, preset: k.preset, modele: k.id, memoire, prevu: besoin.octets, gros: besoin.gros, apres })
  instances.set(i.cle, i)
  /** Échec du démarrage : au journal et pour l'interface (sauf s'il a déjà été noté par arreter). */
  const echec = (texte: string) => {
    journaliser(m, `${nomInstance(m, i)} n'a pas pu démarrer : ${texte}`)
    arrets.set(m.prefixe + k.id, { modele: k.id, raison: 'echec', texte, quand: now() })
  }
  try {
    await fs.mkdir(JOURNAUX, { recursive: true })
    const journal = path.join(JOURNAUX, `${m.cle}.log`)
    const taille = await fs.stat(journal).then((s) => s.size, () => 0)
    const fd = openSync(journal, taille > 5 * 2 ** 20 ? 'w' : 'a')
    writeSync(fd, `\n=== ${now()} : Lumen démarre ${m.nom} (${k.id}, port ${port}) : ${[c.cmd, ...c.args].join(' ')}\n`)
    let sortie: string | null = null
    const x = pourLancer(c)
    // Détaché (son propre groupe de processus) : il ne reçoit pas le Ctrl-C du terminal de Lumen, qui l'arrête lui-même
    const enfant = spawn(x.cmd, x.args, {
      cwd: c.cwd,
      env: envLancement(c.env),
      detached: true,
      stdio: ['ignore', fd, fd],
      windowsHide: true,
      windowsVerbatimArguments: x.verbatim,
    })
    closeSync(fd)
    enfant.unref()
    const pid = enfant.pid ?? null
    i.pid = pid
    enfant.on('error', (err) => (sortie = err.message))
    enfant.on('exit', (code, signal) => {
      if (i.pid === pid) i.pid = null
      // Code 0 : un lanceur qui rend la main une fois le serveur parti (strata launch --no-tui) ; on attend qu'il réponde
      if (code !== 0) sortie = signal ? `arrêté par ${signal}` : `code ${code}`
      // Prêt, et Lumen ne l'arrêtait pas : mort inattendue, notée (code, signal) et oubliée, relancé à la requête suivante.
      // Un lanceur qui rend la main laisse son serveur derrière lui : mort seulement si plus rien ne répond
      if (i.demarrage || i.arret) return
      i.sortie = { code, signal }
      void sonder(i.url, 1500).then((s) => {
        if (s.etat === 'arrete') noterMort(m, i)
        else if (instances.get(i.cle) === i) i.sortie = undefined
      })
    })
    const limite = Date.now() + DEMARRAGE_MS
    for (;;) {
      const s = await sonder(i.url, 2000)
      if (s.etat === 'pret') {
        if (!s.ids.includes(k.id)) {
          // Sur son propre port, un autre moteur a pris la place entre-temps : on ne tue que le nôtre, et un autre port
          // suffira ; sur l'adresse principale, il ne sert pas le modèle demandé : inutile de lui laisser la mémoire
          const texte = `il a démarré avec « ${s.ids.join(', ')} » au lieu de « ${k.id} »`
          if (principal) await arreter(i, { raison: 'echec', texte }).catch(() => {})
          else if (i.pid) {
            journaliser(m, `Lumen arrête ${nomInstance(m, i)} : un autre programme répond sur le port ${port}, nouvel essai sur un autre port`)
            await tuerLance(i.pid)
          }
          const e = new ErreurMoteur(502, `${m.nom} a démarré avec « ${s.ids.join(', ')} » au lieu de « ${k.id} ».`)
          e.portPris = !principal
          throw e
        }
        i.demarrage = false
        arrets.delete(m.prefixe + k.id) // il tourne de nouveau : plus en veille ni arrêté
        await lire(m, i) // capacités et gabarit gardés pour quand il sera arrêté
        return i
      }
      if (sortie) {
        const fin = await finJournal(journal)
        const e = new ErreurMoteur(502, `${m.nom} n'a pas pu démarrer (${sortie}). Journal : ${journal}\n${fin}`)
        e.portPris = !principal && PORT_PRIS.test(fin)
        echec(e.portPris ? `port ${port} déjà pris (${sortie}), nouvel essai sur un autre port` : sortie)
        throw e
      }
      if (Date.now() > limite) {
        await arreter(i, { raison: 'echec', texte: `pas de réponse en ${Math.round(DEMARRAGE_MS / 1000)} s` }).catch(() => {})
        throw new ErreurMoteur(504, `${m.nom} n'a pas répondu en ${Math.round(DEMARRAGE_MS / 1000)} s. Journal : ${journal}`)
      }
      await sleep(500)
    }
  } catch (e) {
    // Erreur imprévue (journal impossible à ouvrir, lancement refusé) : notée elle aussi ; les autres l'ont été plus haut
    if (!(e instanceof ErreurMoteur)) echec((e as Error).message)
    i.demarrage = false
    oublier(i)
    throw e
  }
}

/** Un port pour un nouveau processus : libre, ni celui d'un autre de nos processus (même en démarrage), ni une adresse principale. */
async function choisirPort(hote: string, evites: Set<number>): Promise<number> {
  const pris = new Set([...evites, ...[...instances.values()].map((i) => i.port), ...MOTEURS.map((m) => Number(portDe(m.url)))])
  const essayer = (port: number) =>
    new Promise<number>((resolve) => {
      const s = net.createServer()
      s.once('error', () => resolve(0))
      try {
        s.listen(port, hote, () => {
          const a = s.address()
          s.close(() => resolve(a && typeof a === 'object' ? a.port : 0))
        })
      } catch {
        resolve(0) // port invalide
      }
    })
  if (PLAGE) {
    for (let p = PLAGE[0]; p <= PLAGE[1]; p++) if (!pris.has(p) && (await essayer(p))) return p
    throw new ErreurMoteur(503, `Aucun port libre entre ${PLAGE[0]} et ${PLAGE[1]} (LUMEN_MOTEUR_PORTS) pour un processus de plus du moteur de Lumen.`)
  }
  for (let n = 0; n < 20; n++) {
    const p = await essayer(0)
    if (p && !pris.has(p)) return p
  }
  throw new ErreurMoteur(503, "Aucun port libre pour un processus de plus du moteur de Lumen.")
}

/**
 * Démarre le processus qui servira `k` : sur l'adresse principale pour Strata, un modèle géant, ou notre moteur sur un
 * seul port ; sinon sur un port libre (un autre si celui-ci a été pris entre-temps, trois essais en tout).
 */
async function demarrer(m: Moteur, k: Connu, besoin: Besoin, memoire: ModeMemoire): Promise<Instance> {
  if (unSeul(m) || besoin.gros) return lancer(m, k, besoin, memoire, Number(portDe(m.url)), true)
  const evites = new Set<number>()
  for (let essai = 1; ; essai++) {
    const port = await choisirPort(hoteDe(m.url), evites)
    try {
      return await lancer(m, k, besoin, memoire, port, false)
    } catch (e) {
      if (!(e instanceof ErreurMoteur && e.portPris) || essai >= 3) throw e
      evites.add(port)
    }
  }
}

/**
 * Arrête un processus, qu'il ait été lancé par Lumen ou non : sa commande d'arrêt, sinon son processus. `a` : pourquoi,
 * écrit dans le journal du moteur et gardé pour l'interface (noterArret).
 */
async function arreter(i: Instance, a: Arret): Promise<void> {
  const m = moteurDe(i)
  annuler(i)
  i.arret = true
  noterArret(m, i, a)
  try {
    const pid = i.pid
    const c = m.arret(i)
    if (c) await attendreCommande(c, 60_000)
    // Ce que Lumen a lancé et qui tourne encore (le moteur, ou un lanceur qui attend son serveur) : tout son groupe
    if (pid) await tuerLance(pid)
    else if (!c) await tuerEcouteurs(i.url, 'SIGTERM') // lancé hors de Lumen : le processus qui écoute sur son port
    // Sans processus à nous (ou avec une commande d'arrêt, comme Strata) : on attend que l'adresse se libère, sinon on force
    if ((!pid || c) && !(await attendreArret(i.url, 20_000))) {
      await tuerEcouteurs(i.url, 'SIGTERM')
      if (!(await attendreArret(i.url, 10_000))) {
        await tuerEcouteurs(i.url, 'SIGKILL')
        await attendreArret(i.url, 5_000)
      }
    }
  } finally {
    Object.assign(i, { pid: null, lance: false, arret: false })
    oublier(i)
    memoires.delete(i.cle)
    // La puce graphique est libre à partir de maintenant (calibration automatique : 2 minutes après)
    calibration().libreDepuis = Date.now()
  }
}

/** Arrête un processus après la génération en cours de son modèle (LIBERATION_MS au plus). */
async function liberer(i: Instance, d: Demande, a: Arret): Promise<void> {
  for (const fin = Date.now() + LIBERATION_MS; occupation(i) > 0 && Date.now() < fin; await sleep(200)) {
    if (d.signal?.aborted) throw new ErreurMoteur(499, 'Requête abandonnée en attendant la place pour son modèle.')
  }
  await arreter(i, a)
}

/** Un processus de modèle géant ? Lancé hors de Lumen : d'après la taille de son modèle (sans plan de placement). */
async function estGros(m: Moteur, i: Instance): Promise<boolean> {
  if (i.gros !== null) return i.gros
  const k = i.modele ? (await m.connus()).find((x) => x.id === i.modele) : undefined
  const b = k ? await besoinDe(m, k, await lireMemoire(), false) : { octets: 0, gros: unSeul(m) }
  i.prevu ||= b.octets
  return (i.gros = b.gros)
}

/**
 * Fait de la place pour un modèle de `m` : les processus de l'autre moteur s'arrêtent (Strata ne sert que des géants) ;
 * un modèle géant tourne seul ; un petit arrête les géants, puis, tant que la somme ne tient pas dans le budget, le
 * processus le moins récemment utilisé (d'abord un qui ne génère pas et n'est pas épinglé ; sinon un qui ne génère pas ;
 * sinon après sa génération en cours). `pour` : le modèle qui demande la place (journal).
 */
async function faireDeLaPlace(m: Moteur, besoin: Besoin, memoire: ModeMemoire, d: Demande, pour: string): Promise<void> {
  const place = (texte = ''): Arret => ({ raison: 'place', texte: `déchargé pour faire de la place à « ${pour} »${texte}` })
  for (const autre of MOTEURS) {
    if (autre === m) continue
    for (const v of await vivantes(autre)) if (!v.i.arret) await liberer(v.i, d, place(` (${m.nom})`))
  }
  let restants: Instance[] = []
  for (const { i } of await vivantes(m)) {
    if (i.demarrage || i.arret) continue
    if (besoin.gros || (await estGros(m, i))) await liberer(i, d, place(besoin.gros ? ', un modèle géant qui tourne seul' : ` : « ${i.modele} » est un modèle géant qui tourne seul`))
    else restants.push(i)
  }
  if (!restants.length) return
  const budget = budgetMemoire(memoire)
  const poids = new Map<Instance, number>()
  for (const i of restants) poids.set(i, Math.max(i.prevu, await memoireDe(i)))
  const somme = () => restants.reduce((n, i) => n + (poids.get(i) ?? 0), 0)
  while (restants.length && somme() + besoin.octets > budget) {
    const parAge = [...restants].sort((a, b) => (usageDe(a)?.dernier ?? 0) - (usageDe(b)?.dernier ?? 0))
    const libre = (i: Instance) => occupation(i) === 0
    const victime = parAge.find((i) => libre(i) && !usageDe(i)?.epingle) ?? parAge.find(libre) ?? parAge[0]
    const detail = `budget ${gio(budget)} : ${gio(somme())} chargés, ${gio(besoin.octets)} demandés`
    console.log(`[Lumen] « ${victime.modele ?? victime.url} » déchargé pour faire de la place (${detail}).`)
    await liberer(victime, d, place(` (${detail})`))
    restants = restants.filter((i) => i !== victime)
  }
}

/** Ce qui a demandé le démarrage : `urgent` (un message de l'utilisateur, « Charger ») ou non (préchauffage). */
export type Demande = { urgent?: boolean; signal?: AbortSignal }

/**
 * Fait servir le modèle `id` par le moteur et rend l'adresse du processus qui le sert : déjà chargé, tel quel ; sinon,
 * après avoir fait de la place (voir faireDeLaPlace) et jamais pendant une calibration (voir attendreCalibration),
 * démarré, et la promesse se résout une fois qu'il répond.
 */
export async function assurer(m: Moteur, id: string, d: Demande = {}): Promise<string> {
  // Déjà prêt, ou trop occupé pour répondre vite (il génère) : la requête attendra son tour
  const deja = await servant(m, id)
  if (deja) return deja.url
  // Hors de la file des démarrages : une requête urgente qui attend ici fait arrêter la calibration, même si un
  // préchauffage attend déjà dans la file
  await attendreCalibration(d)
  return exclusif(async () => {
    let s = await sonder(m.url)
    if (s.etat === 'chargement') {
      // Il démarre sur l'adresse principale (lancé ailleurs) : on attend qu'il soit prêt
      for (const fin = Date.now() + DEMARRAGE_MS; s.etat === 'chargement' && Date.now() < fin; ) {
        await sleep(500)
        s = await sonder(m.url)
      }
      if (s.etat === 'chargement') throw new ErreurMoteur(504, `${m.nom} charge encore son modèle : réessayez dans un instant.`)
    }
    const encore = await servant(m, id)
    if (encore) return encore.url
    const k = (await m.connus()).find((x) => x.id === id)
    if (!k) throw new ErreurMoteur(404, `Modèle « ${id} » introuvable dans ${m.nom}`)
    const memoire = await lireMemoire()
    // Impossible à démarrer (fichier disparu, préréglage périmé, moteur pas installé) : on le dit AVANT de faire de la
    // place. Sinon le moteur en marche était arrêté pour rien (à chaque frappe, avec le préchauffage), puis le démarrage
    // échouait : « le moteur se coupe tout seul »
    if (!m.demarrage(k, memoire, Number(portDe(m.url)))) {
      invaliderListe() // la liste du listeur (ou celle gardée sur disque) est périmée : relue à la prochaine demande
      throw new ErreurMoteur(503, m.absent(k))
    }
    const besoin = await besoinDe(m, k, memoire)
    await faireDeLaPlace(m, besoin, memoire, d, id)
    await attendreCalibration(d)
    return (await demarrer(m, k, besoin, memoire)).url
  })
}

/**
 * Une génération à la fois par modèle : la promesse se résout quand c'est le tour de cette requête, avec la fonction
 * qui passe le tour à la suivante (à appeler à la fin, quoi qu'il arrive). Requête abandonnée pendant l'attente :
 * ErreurMoteur 499, et son tour passe de lui-même quand il arrive.
 */
export function tour(m: Moteur, id: string, signal?: AbortSignal): Promise<() => void> {
  const u = usage(m, id)
  let passer: () => void = () => {}
  const fini = new Promise<void>((r) => (passer = r))
  const avant = u.file
  u.file = avant.then(() => fini)
  u.attente++
  return new Promise((resolve, reject) => {
    const abandon = () => reject(new ErreurMoteur(499, 'Requête abandonnée en attendant son tour.'))
    if (signal?.aborted) abandon()
    else signal?.addEventListener('abort', abandon, { once: true })
    void avant.then(() => {
      u.attente--
      signal?.removeEventListener('abort', abandon)
      if (signal?.aborted) passer() // personne ne l'attend plus : au suivant
      else resolve(passer)
    })
  })
}

// ---------- réglage de mémoire de notre moteur

/** Le réglage enregistré (par défaut « auto » sous macOS, « rapide » ailleurs : MEMOIRE_PAR_DEFAUT). */
export const reglageMemoire = () => lireMemoire()

/** Mode annoncé par ce processus (/props, « lumen_memoire »), s'il le dit. */
async function modeAnnonce(i: Instance): Promise<ModeMemoire | undefined> {
  const v = (await getJson<Obj>(`${i.url}/props`, 2000).catch((): Obj => ({}))).lumen_memoire
  return estModeMemoire(v) ? v : undefined
}

export type ChangementMemoire = { memoire: ModeMemoire; redemarrage: boolean; applique?: boolean; duree_s?: number; note?: string }

/** Attente maximale du réglage à chaud : le moteur finit d'abord la réponse en cours (elle peut durer). */
const A_CHAUD_MS = 10 * 60_000

/**
 * Réglage de mémoire à chaud (notre moteur seulement : POST /lumen/memoire) : le corps de sa réponse si le processus
 * l'a appliqué ({"memoire", "applique": true, "duree_s", …}), sinon null (route absente, échec, délai dépassé).
 * « auto » à un moteur qui ne le connaît pas (400 : le nôtre d'avant décembre 2026, ou un moteur lancé hors de Lumen
 * depuis une autre copie) : « econome » à la place, ce que vaut « auto » au départ (corps.memoire le dit).
 */
async function memoireAChaud(m: Moteur, i: Instance, mode: ModeMemoire): Promise<Obj | null> {
  if (m.cle !== 'lumen') return null
  for (const essai of mode === 'auto' ? (['auto', 'econome'] as const) : [mode]) {
    try {
      const r = await fetch(`${i.url}/lumen/memoire`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ memoire: essai }),
        signal: AbortSignal.timeout(A_CHAUD_MS),
      })
      if (r.status === 400 && essai === 'auto') continue // mode inconnu de ce moteur
      if (!r.ok) return null
      const corps = (await r.json()) as Obj
      return corps.applique === true && corps.memoire === essai ? corps : null
    } catch {
      return null
    }
  }
  return null
}

/** Le réglage pour un processus : à chaud ; en secours, redémarré avec le même modèle s'il a été lancé par Lumen. */
async function changerMemoireDe(m: Moteur, { i, s }: Vue, mode: ModeMemoire): Promise<ChangementMemoire> {
  // À chaud : le moteur change la taille de son cache d'experts sans recharger le modèle ni perdre les conversations
  const chaud = await memoireAChaud(m, i, mode)
  if (chaud) {
    if (i.lance) i.memoire = mode
    const duree = typeof chaud.duree_s === 'number' ? chaud.duree_s : undefined
    // « auto » refusé par ce moteur (trop ancien) : il tourne en « econome », on le dit
    const note = chaud.memoire === mode ? undefined : `${m.nom} ne connaît pas encore le mode « ${mode} » : il passe en « ${String(chaud.memoire)} » (mettez le moteur à jour pour en profiter).`
    return { memoire: mode, redemarrage: false, applique: true, ...(duree === undefined ? {} : { duree_s: duree }), ...(note ? { note } : {}) }
  }
  const annonce = await modeAnnonce(i)
  if (!i.lance) {
    const note =
      annonce === mode
        ? `${m.nom} tourne déjà en mode « ${mode} » (lancé hors de Lumen).`
        : `${m.nom} tourne, lancé hors de Lumen (mode ${annonce ? `« ${annonce} »` : 'inconnu'}) : Lumen ne l'arrête pas. Le mode « ${mode} » servira quand Lumen le démarrera.`
    return { memoire: mode, redemarrage: false, note }
  }
  // Démarré avant que Lumen retienne le mode : celui qu'il annonce, sinon celui du moteur par défaut. Comparés tels que
  // le moteur les reçoit (modeLance) : « auto » et « econome », c'est tout un pour un moteur qui ne connaît pas « auto »,
  // pas de redémarrage pour rien
  if (modeLance(i.memoire ?? annonce ?? 'rapide') === modeLance(mode)) return { memoire: mode, redemarrage: false }
  const id = i.modele ?? (s.etat === 'pret' ? s.ids[0] : undefined)
  const k = id ? (await m.connus()).find((x) => x.id === id) : undefined
  if (!k) {
    return { memoire: mode, redemarrage: false, note: `${m.nom} sert un modèle que Lumen ne trouve plus : il n'est pas redémarré. Le mode « ${mode} » servira à son prochain démarrage.` }
  }
  const besoin = { octets: i.prevu, gros: i.gros ?? true }
  await arreter(i, { raison: 'memoire', texte: `redémarrage pour passer en mode mémoire « ${mode} »` })
  await attendreCalibration({})
  planifier(await demarrer(m, k, besoin, mode)) // arrêt pour inactivité, comme après sa dernière requête
  return { memoire: mode, redemarrage: true }
}

/**
 * Enregistre le réglage de mémoire. Aucun processus : il servira au prochain démarrage. Chaque processus qui tourne
 * (lancé par Lumen ou non) change à chaud, sans redémarrage (« applique »: true s'ils l'ont tous fait). En secours, si
 * le moteur ne sait pas le faire : lancé par Lumen avec un autre mode, redémarré avec le même modèle, la promesse se
 * résout une fois prêt (ErreurMoteur si le redémarrage échoue ; le réglage reste enregistré) ; lancé hors de Lumen,
 * laissé tel quel, avec une note.
 */
export async function changerMemoire(m: Moteur, mode: ModeMemoire): Promise<ChangementMemoire> {
  await sauver(async () => {
    G.memoire = mode
    return true
  })
  return exclusif(async () => {
    const r: ChangementMemoire[] = []
    // Un processus qui ne répond plus du tout n'est ni réglé ni redémarré : il sera arrêté avec son modèle
    for (const v of await vivantes(m)) if (!v.i.demarrage && !v.i.arret && v.s.etat !== 'arrete') r.push(await changerMemoireDe(m, v, mode))
    if (r.length <= 1) return r[0] ?? { memoire: mode, redemarrage: false }
    const durees = r.flatMap((x) => (x.duree_s === undefined ? [] : [x.duree_s]))
    const notes = r.flatMap((x) => (x.note ? [x.note] : []))
    return {
      memoire: mode,
      redemarrage: r.some((x) => x.redemarrage),
      ...(r.every((x) => x.applique) ? { applique: true } : {}),
      ...(durees.length ? { duree_s: Math.max(...durees) } : {}),
      ...(notes.length ? { note: notes.join('\n') } : {}),
    }
  })
}

/**
 * « Décharger » (keep_alive 0) : arrête le processus qui sert ce modèle (tous ceux du moteur sans `id`), même si Lumen
 * ne l'a pas lancé. Un seul processus pour ce moteur (Strata, notre moteur sur un seul port) : arrêté, comme avant. Le
 * modèle n'est plus épinglé. `a` : la raison pour le journal (« Décharger » par défaut ; un modèle supprimé, par exemple).
 */
export function decharger(m: Moteur, id?: string, a: Arret = DECHARGE): Promise<void> {
  if (id) usage(m, id).epingle = false
  return exclusif(async () => {
    for (const v of await vivantes(m)) {
      if (v.i.demarrage || v.i.arret) continue
      if (unSeul(m) || !id || v.i.modele === id || (v.s.etat === 'pret' && v.s.ids.includes(id))) await arreter(v.i, a)
    }
  })
}

/** Raison d'un déchargement pour un modèle supprimé (DELETE /lumen/api/delete). */
export const SUPPRESSION: Arret = { raison: 'suppression', texte: 'modèle supprimé de la bibliothèque' }

/** Le moteur sert-il ce modèle en ce moment (prêt avec lui, ou démarré par Lumen avec lui) ? */
export async function sertMaintenant(m: Moteur, id: string): Promise<boolean> {
  return (await vivantes(m, 1500)).some((v) => (v.s.etat === 'pret' ? v.s.ids.includes(id) : v.i.modele === id))
}

// ---------- inactivité

/** keep_alive à la façon d'Ollama : nombre de secondes, durée (« 30m », « 1h30m », « 10s »), négatif = jamais. */
export function dureeGarde(v: unknown): number {
  if (v === undefined || v === null || v === '') return GARDE_MS
  const s = String(v).trim()
  if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s) < 0 ? -1 : Number(s) * 1000
  if (s.startsWith('-')) return -1
  const unites: Record<string, number> = { ms: 1, s: 1000, m: 60_000, h: 3_600_000 }
  let ms = 0
  let lu = false
  for (const [, n, u] of s.matchAll(/(\d+(?:\.\d+)?)(ms|h|m|s)/g)) {
    ms += Number(n) * unites[u]
    lu = true
  }
  return lu ? ms : GARDE_MS
}

function annuler(i: Instance) {
  if (i.minuteur) clearTimeout(i.minuteur)
  i.minuteur = null
  i.echeance = null
}

/** Arrêt de ce processus à `echeance`, si son modèle n'a pas servi d'ici là (et n'a pas été épinglé entre-temps). */
function armer(i: Instance, echeance: number) {
  i.echeance = echeance
  i.minuteur = setTimeout(() => {
    void exclusif(async () => {
      const u = usageDe(i)
      if (instances.get(i.cle) !== i || !i.lance || occupation(i) > 0 || i.echeance !== echeance || u?.epingle) return
      const garde = u && u.garde >= 0 ? `${enDuree(u.garde)} sans requête` : 'sans requête'
      await arreter(i, { raison: 'inactivite', texte: `inactivité (${garde}, keep_alive) : il redémarrera au prochain message` })
    }).catch(() => {})
  }, Math.max(0, echeance - Date.now()))
  i.minuteur.unref?.()
}

/**
 * Programme l'arrêt d'un processus lancé par Lumen, keep_alive après la fin de la dernière requête à son modèle ; jamais
 * pour un modèle épinglé (« Charger »).
 */
function planifier(i: Instance) {
  annuler(i)
  const u = usageDe(i)
  if (!i.lance || i.demarrage || !u || u.enCours > 0 || u.garde < 0 || u.epingle) return
  armer(i, Date.now() + u.garde)
}

/**
 * « Charger » dans Lumen ({"epingle": true} sur /api/generate) : ce modèle reste chargé quel que soit le keep_alive des
 * requêtes suivantes (l'interface envoie « 30m » avec chaque message), jusqu'à « Décharger », la place faite à un autre
 * modèle choisi ensuite, ou l'arrêt de Lumen. Une mort inattendue ne le désépingle pas : relancé, il reste épinglé.
 */
export function epingler(m: Moteur, id: string) {
  usage(m, id).epingle = true
  for (const i of instancesDe(m)) if (i.modele === id) annuler(i)
}

/** Une requête à ce modèle commence : pas d'arrêt pour inactivité tant qu'elle n'est pas finie. */
export function debut(m: Moteur, id: string) {
  const u = usage(m, id)
  u.enCours++
  u.dernier = Date.now()
  for (const i of instancesDe(m)) if (i.modele === id) annuler(i)
  calibration().libreDepuis = Date.now()
}

/** Une requête à ce modèle est finie : arrêt programmé selon son keep_alive (seulement si Lumen a lancé son processus). */
export function fin(m: Moteur, id: string, keepAlive: unknown) {
  const u = usage(m, id)
  u.enCours = Math.max(0, u.enCours - 1)
  u.garde = dureeGarde(keepAlive)
  u.dernier = Date.now()
  calibration().libreDepuis = Date.now()
  for (const i of instancesDe(m)) if (i.modele === id) planifier(i)
}

/** Échéance affichée dans /api/ps : l'arrêt programmé de son processus, sinon jamais (épinglé, ou lancé hors de Lumen). */
export function echeance(m: Moteur, id: string): string {
  const i = instancesDe(m).find((x) => x.modele === id)
  const u = usage(m, id)
  if (i?.lance && u.garde >= 0 && !u.epingle) {
    if (i.echeance) return new Date(i.echeance).toISOString()
    if (u.enCours > 0) return new Date(Date.now() + u.garde).toISOString()
  }
  return '2999-01-01T00:00:00Z'
}

// ---------- calibration du profil d'experts, quand la puce graphique est libre

const CALIBRATION_ATTENTE_MS = (Number(process.env.LUMEN_CALIBRATION_ATTENTE_S) || 120) * 1000
const CALIBRATION_PAS_MS = Math.max(250, Math.min(30_000, CALIBRATION_ATTENTE_MS / 4))
/** Attente maximale d'un démarrage non urgent (préchauffage) pendant une calibration (elle dure quelques minutes). */
const CALIBRATION_MAX_MS = 15 * 60_000
/** Après la demande d'arrêt d'une calibration : SIGKILL si elle tient encore le verrou, puis abandon. */
const ARRET_CALIBRATION_MS = 15_000
/** Aucune calibration lancée (reportée par preparation.py, échec) : prochain essai de plus en plus tard, 1 h au plus. */
const RECUL_MAX_MS = 60 * 60_000

function calibration(): Calibration {
  return (G.calibration ??= {
    libreDepuis: Date.now(),
    pid: null,
    modele: null,
    prochaine: 0,
    recul: CALIBRATION_ATTENTE_MS,
    urgences: 0,
    verification: false,
    minuteur: null,
  })
}

const entreesConnues = () => catalogues.get('lumen')?.entrees ?? []

/**
 * Jamais de démarrage de moteur pendant une calibration (elle occupe la puce graphique). Urgent (un message de
 * l'utilisateur, « Charger ») : on demande son arrêt (SIGTERM, puis SIGKILL au bout de 15 s) ; sinon (préchauffage) on
 * attend qu'elle finisse, sauf si une requête urgente arrive entre-temps. Rend la main une fois le verrou libre.
 */
async function attendreCalibration(d: Demande): Promise<void> {
  if (!(await verrouTenu())) return
  const c = calibration()
  if (d.urgent) c.urgences++
  try {
    const debutAttente = Date.now()
    let demande: number | null = null
    let force = false
    for (;;) {
      if (d.urgent || c.urgences > 0) {
        if (demande === null) {
          demande = Date.now()
          await arreterCalibration(entreesConnues(), c.pid ? [c.pid] : [], 'SIGTERM')
        } else if (!force && Date.now() - demande > ARRET_CALIBRATION_MS) {
          force = true
          await arreterCalibration(entreesConnues(), c.pid ? [c.pid] : [], 'SIGKILL')
        }
      }
      await sleep(300)
      if (!(await verrouTenu())) {
        c.pid = null
        c.modele = null
        return
      }
      if (d.signal?.aborted) throw new ErreurMoteur(499, 'Requête abandonnée pendant la calibration du profil d’experts.')
      if (demande !== null && Date.now() - demande > 2 * ARRET_CALIBRATION_MS) {
        throw new ErreurMoteur(503, `Une calibration du profil d'experts occupe la puce graphique et ne s'arrête pas (verrou ${enClair(path.join(HOME, '.lumen', 'moteur', 'calibration.verrou'))}) : réessayez dans un instant.`)
      }
      if (!d.urgent && Date.now() - debutAttente > CALIBRATION_MAX_MS) {
        throw new ErreurMoteur(503, "Une calibration du profil d'experts occupe encore la puce graphique : le moteur démarrera dès qu'elle sera finie.")
      }
    }
  } finally {
    if (d.urgent) c.urgences--
  }
}

/** Ce qui occupe la puce graphique en ce moment (un processus moteur ou une requête), ou null. */
async function moteurEnMarche(): Promise<string | null> {
  for (const m of MOTEURS) {
    if ([...usages].some(([cle, u]) => u.enCours > 0 && cle.startsWith(m.prefixe))) return m.nom
    if ((await vivantes(m, 1500)).length) return m.nom
  }
  return null
}

/** Lance « preparation --tout DOSSIER… --calibrer-maintenant » : une calibration au plus (celle d'un modèle en attente). */
async function lancerCalibration(attente: Entree): Promise<void> {
  const c = calibration()
  const args = ['--tout', ...dossiersLumen(), '--calibrer-maintenant']
  const cmd = commandeModule('preparation', args, process.env.LUMEN_CALIBRATION_CMD ? 'LUMEN_CALIBRATION_CMD' : 'LUMEN_PREPARATION_CMD')
  if (!cmd) return
  const r = await executer(cmd, 5 * 60_000)
  let lancee: Obj | undefined
  try {
    lancee = (((JSON.parse(r.out) as { modeles?: Obj[] }).modeles ?? []) as Obj[]).find((f) => (f?.calibration as Obj | undefined)?.etat === 'lancee')
  } catch {
    /* sortie illisible : rien de lancé */
  }
  if (lancee) {
    const pid = Number((lancee.calibration as Obj).pid)
    Object.assign(c, { pid: pid > 1 ? pid : null, modele: String(lancee.nom ?? attente.nom), recul: CALIBRATION_ATTENTE_MS, prochaine: Date.now() + CALIBRATION_ATTENTE_MS })
    console.log(`[Lumen] Calibration du profil d'experts de « ${c.modele} » lancée (processus ${c.pid ?? '?'}) : la puce graphique est libre.`)
  } else {
    c.recul = Math.min(RECUL_MAX_MS, c.recul * 2)
    c.prochaine = Date.now() + c.recul
  }
}

/** Un tour de la surveillance : calibre si un modèle l'attend et que rien n'occupe la puce graphique depuis 2 minutes. */
async function verifierCalibration(): Promise<void> {
  const c = calibration()
  if (c.verification) return
  c.verification = true
  try {
    const attente = await calibrationEnAttente(entreesConnues())
    if (!attente) return
    if (await moteurEnMarche()) {
      c.libreDepuis = Date.now()
      return
    }
    if (Date.now() - c.libreDepuis < CALIBRATION_ATTENTE_MS || Date.now() < c.prochaine || c.urgences > 0) return
    if (await verrouTenu()) return // une calibration tourne déjà (lancée par Lumen ou par un téléchargement)
    await exclusif(async () => {
      // Les démarrages passent tous par cette file : rien n'a démarré entre-temps, sinon on attend le prochain tour
      if ((await moteurEnMarche()) || (await verrouTenu()) || c.urgences > 0) return
      await lancerCalibration(attente)
    })
  } finally {
    c.verification = false
  }
}

/** À appeler une fois le serveur prêt : surveille la puce graphique pour la calibration automatique. */
export function surveillerCalibration() {
  const c = calibration()
  if (c.minuteur) clearInterval(c.minuteur) // configuration de Vite rechargée : le nouveau code prend la suite
  c.minuteur = setInterval(() => void verifierCalibration().catch(() => {}), CALIBRATION_PAS_MS)
  c.minuteur.unref?.()
}

/** Pour la page Modèles : une calibration tient-elle la puce graphique, et pour quel modèle (si Lumen l'a lancée). */
export async function etatCalibration(): Promise<{ etat: 'libre' | 'en_cours'; modele: string | null }> {
  const c = calibration()
  return (await verrouTenu()) ? { etat: 'en_cours', modele: c.modele } : { etat: 'libre', modele: null }
}

// ---------- reprise après un rechargement de la configuration de Vite

// Version précédente de ce module (un seul processus par moteur, dans G.etats) : ce qu'elle a lancé est repris ici, et
// son arrêt final, encore branché, n'y touche plus (G.etats vidé)
for (const [cle, e] of G.etats) {
  const m = MOTEURS.find((x) => x.cle === cle)
  if (e.minuteur) clearTimeout(e.minuteur)
  if (!m || !e.lance || !(e.pid || e.modele)) continue
  const port = Number(portDe(m.url))
  if (!instances.has(`${m.cle}:${port}`)) {
    instances.set(`${m.cle}:${port}`, nouvelle(m, port, true, { pid: e.pid ?? null, lance: true, preset: e.preset, modele: e.modele, memoire: e.memoire, gros: true }))
  }
  if (e.modele && typeof e.garde === 'number') usage(m, e.modele).garde = e.garde
}
G.etats.clear()
// Minuteurs d'inactivité d'une version précédente : repris par le code le plus récent, à la même échéance
for (const i of instances.values()) {
  if (i.minuteur) clearTimeout(i.minuteur)
  i.minuteur = null
  if (i.lance && i.echeance) armer(i, i.echeance)
  else if (i.lance) planifier(i)
}

// ---------- arrêt de Lumen

/** Signal d'après le code de sortie de Lumen : nos poignées SIGINT et SIGHUP, et celle de Vite pour SIGTERM (128 + n°). */
const SIGNAUX_SORTIE: Record<number, string> = { 129: 'SIGHUP', 130: 'SIGINT', 143: 'SIGTERM' }

/**
 * Arrête, sans attendre, les processus que Lumen a lancés : sinon ils garderaient leur mémoire après lui. Chacun est noté
 * dans le journal de son moteur (« Lumen s'arrête », avec le signal reçu si on le connaît).
 */
function arretFinal(code?: number) {
  const signal = code === undefined ? undefined : SIGNAUX_SORTIE[code]
  const texte = `Lumen s'arrête${signal ? ` (${signal})` : code ? ` (code ${code})` : ''}`
  for (const i of instances.values()) {
    if (!i.lance) continue
    i.lance = false
    i.arret = true
    journaliser(moteurDe(i), `Lumen arrête ${nomInstance(moteurDe(i), i)} : ${texte}`)
    const c = moteurDe(i).arret(i)
    try {
      if (c) {
        const x = pourLancer(c)
        spawnSync(x.cmd, x.args, { env: envLancement(c.env), timeout: 15_000, stdio: 'ignore', windowsHide: true, windowsVerbatimArguments: x.verbatim })
      } else if (i.pid) {
        if (estWin) spawnSync('taskkill', ['/PID', String(i.pid), '/T', '/F'], { timeout: 15_000, stdio: 'ignore', windowsHide: true })
        else tuerGroupe(i.pid, 'SIGTERM')
      }
    } catch {
      /* au mieux */
    }
  }
}

/** À appeler une fois le serveur prêt : Ctrl-C, fermeture du terminal ou arrêt de Vite arrêtent aussi nos moteurs. */
export function surveillerSortie() {
  G.arretFinal = arretFinal // configuration de Vite rechargée : le code le plus récent
  if (G.sortieB4) return
  G.sortieB4 = true
  process.on('exit', (code) => G.arretFinal?.(code))
  // Une version précédente a déjà branché Ctrl-C et la fermeture du terminal : elle appelle process.exit, donc « exit »
  if (G.sortie) return
  G.sortie = true
  for (const [signal, code] of [['SIGINT', 130], ['SIGHUP', 129]] as const) process.once(signal, () => process.exit(code))
}
