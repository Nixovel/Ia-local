#!/usr/bin/env node
// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Le modèle à proposer sur cette machine, pour les installateurs (install.sh, install.ps1) et le diagnostic
// (scripts/doctor.mjs). Lit le catalogue partagé avec l'interface (src/lib/catalogue-moteur.json, le même que
// src/lib/hardware.ts) et les architectures que le moteur accepte sur ce système (moteur/lumen_moteur/catalogue.py :
// ARCHITECTURES_F sur un Mac à puce Apple, ARCHITECTURES_GGML sous Windows et Linux). Ne télécharge rien et n'écrit rien.
//
//   node scripts/conseil-modele.mjs [--systeme mac|linux|windows] [--memoire GO] [--libre GO] [--format texte|tsv|json]
//
// Le conseil : le dernier modèle de « echelle » (du plus léger au plus capable) qui reste « Fluide » sur la machine,
// avec la règle de l'interface (budget() et fitOf() de src/lib/hardware.ts : sur Mac, 65 % de la mémoire unifiée moins
// 1 Go ; sur PC, où le moteur calcule sur le processeur pour l'instant, 40 % de la RAM et 6,5 Go au plus), dont
// l'architecture est acceptée sur ce système et qui tient sur le disque (avec MARGE_GO de marge). Jamais un modèle géant.
// Sans modèle fluide : le plus léger qui tourne quand même (« possible »). Puis une courte liste d'autres choix : le
// meilleur modèle fluide pour chaque usage, une version non censurée, et les modèles géants sur un Mac à puce Apple
// d'au moins 24 Go (seulement à la main).
// Chaque modèle porte les arguments de « python -m lumen_moteur.telechargement » : source figée (…/resolve/<révision>/…),
// --sans-vision s'il n'a pas de fichier de vision, --sha256 NOM=EMPREINTE pour chaque fichier (catalogue de Lumen).
//
// Formats : texte (pour lire), json (install.ps1), tsv (install.sh). En tsv, une ligne « #info » ou « #avertissement »
// par message, puis une ligne par modèle proposé, champs séparés par une tabulation :
//   numéro, rôle (conseil | autre), titre, taille, octets restant à télécharger, reste (texte), nom (lumen-…), usage,
//   description, géant (0/1), place sur le disque (0/1), place nécessaire (texte), dossier, mode de mémoire du moteur
//   (rapide, econome, ou « - » pour un modèle dense), arguments du téléchargement (séparés par des espaces), SHA-256 du
//   premier fichier. Un champ n'est jamais vide (« - » à la place).
// Variables : LUMEN_CATALOGUE_MOTEUR (autre catalogue JSON), LUMEN_CALCUL (comme le moteur : sur Mac, une valeur hors
// « mlx… » applique la règle du PC).
import { existsSync, readFileSync, realpathSync, statSync, statfsSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
export const CATALOGUE = path.join(ROOT, 'src', 'lib', 'catalogue-moteur.json')
const REGLES = path.join(ROOT, 'moteur', 'lumen_moteur', 'catalogue.py')
/** Où le moteur range ses modèles (lumen_moteur/telechargement.py, DOSSIER_MODELES), sur tous les systèmes. */
export const BIBLIOTHEQUE = path.join(os.homedir(), '.lumen', 'modeles')
/** Place laissée libre en plus du modèle, en Go (comme l'accueil de Lumen, Onboarding.tsx). */
export const MARGE_GO = 5
const HF = 'https://huggingface.co'

const USAGES = [
  ['general', 'Généraliste'],
  ['code', 'Code'],
  ['office', 'Bureautique'],
  ['reasoning', 'Raisonnement'],
  ['vision', 'Vision'],
]

/** « 6,6 Go », « 740 Mo » (comme taille_lisible de lumen_moteur/preparation.py). */
export const taille = (octets) => (octets >= 1e9 ? `${(octets / 1e9).toFixed(1).replace('.', ',')} Go` : `${Math.round(octets / 1e6)} Mo`)
const go = (n) => `${Math.ceil(n)} Go`

// ---------- noms, comme le moteur (catalogue.py, preparation.py) et l'interface (hardware.ts)

const nomFichier = (chemin) => chemin.split('/').pop()
/** Nom du fichier sans « .gguf » ni « -0000k-of-0000N » (preparation.base_modele, identifiantMoteur de hardware.ts). */
const baseModele = (nom) => nom.replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/, '')
/** preparation.nom_propre : le nom du dossier du modèle dans la bibliothèque. */
const nomPropre = (texte) => texte.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^[-.]+|[-.]+$/g, '') || 'modele'
/** catalogue.nom_lumen : le nom qu'annonce le moteur (sans « lumen/ » devant). */
const nomLumen = (identifiant) => `lumen-${identifiant.toLowerCase().replace(/[^a-z0-9._-]/g, '-')}`

// ---------- le catalogue et les règles du moteur

/** Les architectures d'un tuple Python de catalogue.py (« NOM = ("a", "b", …) », sur une ou plusieurs lignes). */
function tuplePython(texte, nom) {
  const m = texte.match(new RegExp(`^${nom}\\s*=\\s*\\(([^)]*)\\)`, 'm'))
  if (!m) throw new Error(`${nom} introuvable dans ${REGLES}`)
  return [...m[1].matchAll(/"([^"]+)"/g)].map((x) => x[1])
}

/**
 * Les architectures que le moteur accepte sur ce système, lues dans moteur/lumen_moteur/catalogue.py (comme sa fonction
 * regle()) : sur un Mac à puce Apple, ARCHITECTURES_F (justes ET au moins 0,9 fois Ollama sur la puce) et CALCUL_INTERNE
 * (qwen4exp : les géants) ; sous Windows et Linux, ARCHITECTURES_GGML (justes sur ggml-cpu). Les embeddings ne sont
 * jamais proposés en discussion.
 */
export function architecturesAcceptees(systeme, env = process.env) {
  const texte = readFileSync(REGLES, 'utf8')
  const calcul = String(env.LUMEN_CALCUL ?? '').trim().toLowerCase()
  if (systeme === 'mac') {
    const internes = tuplePython(texte, 'CALCUL_INTERNE')
    return new Set([...internes, ...(calcul && !calcul.startsWith('mlx') ? tuplePython(texte, 'ARCHITECTURES_GGML') : tuplePython(texte, 'ARCHITECTURES_F'))])
  }
  return new Set(tuplePython(texte, 'ARCHITECTURES_GGML'))
}

/** Octets déjà sur le disque pour ce fichier : fini ou commencé (.part), comme _deja_present du module. */
function dejaLa(dossier, nom, attendu) {
  for (const p of [path.join(dossier, nom), path.join(dossier, `${nom}.part`)]) {
    try {
      return Math.min(statSync(p).size, attendu)
    } catch {
      /* pas là */
    }
  }
  return 0
}

/** Le catalogue, avec ce que les installateurs en tirent : nom, taille, dossier, octets déjà là, arguments. */
export function lireCatalogue(fichier = process.env.LUMEN_CATALOGUE_MOTEUR || CATALOGUE) {
  const c = JSON.parse(readFileSync(fichier, 'utf8'))
  const modeles = c.modeles.map((m) => {
    const fichiers = [...m.fichiers, ...(m.mmproj ? [m.mmproj] : [])]
    const octets = fichiers.reduce((n, f) => n + f.octets, 0)
    const identifiant = baseModele(nomFichier(m.fichiers[0].chemin))
    const dossier = path.join(BIBLIOTHEQUE, nomPropre(identifiant))
    const deja = fichiers.reduce((n, f) => n + dejaLa(dossier, nomFichier(f.chemin), f.octets), 0)
    return {
      ...m,
      identifiant,
      nom: nomLumen(identifiant),
      octets,
      // Arrondi au dixième comme sizeGB de hardware.ts : c'est cette taille que juge fitOf
      sizeGB: Math.round((octets / 1e9) * 10) / 10,
      dossier,
      deja,
      arguments: [
        `${HF}/${m.depot}/resolve/${m.revision}/${m.fichiers[0].chemin}`,
        ...(m.mmproj ? [] : ['--sans-vision']),
        ...fichiers.flatMap((f) => ['--sha256', `${nomFichier(f.chemin)}=${f.sha256}`]),
      ],
    }
  })
  const parTitre = new Map(modeles.map((m) => [m.titre, m]))
  const echelle = (c.echelle ?? []).map((t) => {
    if (!parTitre.has(t)) throw new Error(`« ${t} » (echelle) n'est pas dans ${fichier}`)
    return parTitre.get(t)
  })
  return { modeles, echelle, geants: c.geants ?? { memoireMinGo: 24, memoireRapideGo: 32 } }
}

// ---------- la règle « Fluide » de l'interface (src/lib/hardware.ts : budget, needOf, fitOf, fitMoteur)

const besoin = (sizeGB) => sizeGB * 1.1 + 0.3
/** Mac à puce Apple : mémoire unifiée ; PC : le moteur calcule sur le processeur (cartes graphiques : lots P2 et P3). */
export const budget = (systeme, ramGB) =>
  systeme === 'mac' ? { fluide: ramGB * 0.65 - 1, max: ramGB * 0.8 - 1 } : { fluide: Math.min(ramGB * 0.4, 6.5), max: ramGB * 0.6 }

export function ajustement(m, systeme, ramGB, geants) {
  if (m.geant) {
    if (systeme !== 'mac') return 'lourd'
    return ramGB >= geants.memoireRapideGo ? 'fluide' : ramGB >= geants.memoireMinGo ? 'possible' : 'lourd'
  }
  const b = budget(systeme, ramGB)
  const n = besoin(m.sizeGB)
  return n <= b.fluide ? 'fluide' : n <= b.max ? 'possible' : 'lourd'
}

// ---------- le conseil

const NOM_SYSTEME = { mac: 'Mac', linux: 'PC (Linux)', windows: 'PC' }
const systemeIci = () => (process.platform === 'darwin' ? 'mac' : process.platform === 'win32' ? 'windows' : 'linux')
/**
 * Place libre sur le disque où va vraiment `dossier` : { octets, dossier } (le dossier réel), ou null si illisible.
 * Le plus proche dossier existant, jonction ou lien symbolique résolu d'abord : ~/.lumen/modeles peut pointer vers un
 * autre disque (D:\Lumen\modeles), c'est sa place qui compte, pas celle du disque du dossier personnel.
 */
export function placeLibre(dossier) {
  let p = dossier
  while (!existsSync(p) && path.dirname(p) !== p) p = path.dirname(p)
  try {
    const reel = realpathSync.native(p)
    const s = statfsSync(reel)
    return { octets: Number(s.bavail) * Number(s.bsize), dossier: reel }
  } catch {
    return null
  }
}

const libreIci = (dossier) => {
  const l = placeLibre(dossier)
  return l ? l.octets / 1e9 : null
}

/**
 * Le modèle conseillé et la courte liste. `memoireGo` : mémoire de la machine (Go) ; `libreGo` : place libre sur le
 * disque de ~/.lumen/modeles (Go ; mesurée si absente, null si inconnue : pas de contrôle de place).
 * Rend { systeme, memoireGo, libreGo, conseil, conseilMemoire, liste, messages, disque } ; conseil : un élément de liste
 * (ou null) ; messages : paires [niveau, texte] ; disque : ceux de ces textes qui parlent de la place sur le disque.
 */
export function conseiller({ systeme = systemeIci(), memoireGo = os.totalmem() / 2 ** 30, libreGo, catalogue = lireCatalogue(), env = process.env } = {}) {
  if (!['mac', 'linux', 'windows'].includes(systeme)) throw new Error(`système inconnu : ${systeme} (mac, linux ou windows)`)
  const libre = libreGo === undefined ? libreIci(BIBLIOTHEQUE) : libreGo
  const acceptees = architecturesAcceptees(systeme, env)
  const fit = (m) => ajustement(m, systeme, memoireGo, catalogue.geants)
  const placeNecessaire = (m) => (m.octets - m.deja) / 1e9 + MARGE_GO
  const tient = (m) => libre == null || placeNecessaire(m) <= libre
  const proposable = (m) => acceptees.has(m.architecture) && m.category !== 'embeddings'
  const messages = []
  const disque = []
  const surLeDisque = (texte) => {
    messages.push(['avertissement', texte])
    disque.push(texte)
  }

  // 1. Le conseil : le plus capable de l'échelle qui reste fluide (puis qui tient sur le disque)
  let echelle = catalogue.echelle.filter((m) => !m.geant && proposable(m))
  if (!echelle.length) {
    // Aucun modèle de l'échelle n'est accepté ici : les généralistes standard acceptés, du plus léger au plus gros
    echelle = catalogue.modeles
      .filter((m) => !m.geant && proposable(m) && (m.variant ?? 'standard') === 'standard' && (m.category === 'general' || m.alsoFor?.includes('general')))
      .sort((a, b) => a.octets - b.octets)
  }
  const fluides = echelle.filter((m) => fit(m) === 'fluide')
  const conseilMemoire = fluides.at(-1) ?? echelle.find((m) => fit(m) === 'possible') ?? null
  const conseil = conseilMemoire && tient(conseilMemoire) ? conseilMemoire : ([...fluides].reverse().find(tient) ?? null)
  if (conseilMemoire && fit(conseilMemoire) === 'possible')
    messages.push(['avertissement', `Mémoire juste : même le plus léger des modèles (${conseilMemoire.titre}) tournera lentement sur cette machine.`])
  if (conseilMemoire && conseil !== conseilMemoire) {
    surLeDisque(
      `Avec plus de place sur le disque, ${conseilMemoire.titre} (${taille(conseilMemoire.octets)}) serait conseillé : il faut ${go(placeNecessaire(conseilMemoire))} libres, le disque en a ${Math.floor(libre)}.`,
    )
  }
  if (!conseilMemoire) messages.push(['avertissement', `Aucun modèle du catalogue ne tient dans ${Math.round(memoireGo)} Go de mémoire sur ce système.`])
  else if (!conseil) surLeDisque(`Pas assez de place sur le disque pour un modèle : libérez de l'espace (${go(placeNecessaire(echelle[0]))} au moins), puis tapez « lumen modele ».`)

  // 2. La courte liste : le conseil ; le modèle suivant de l'échelle s'il tourne encore (plus capable, plus lent) ; pour
  //    chaque usage, le plus gros modèle fluide de cette catégorie ; une version non censurée (celle du conseil si elle
  //    est fluide) ; les géants (Mac à puce Apple). Tout le catalogue reste dans Lumen, page Modèles.
  const liste = []
  const pris = new Set()
  const ajouter = (m, usage, role = 'autre') => {
    if (!m || pris.has(m.titre)) return
    pris.add(m.titre)
    liste.push({ m, usage, role })
  }
  if (conseil) ajouter(conseil, 'Conseillé', 'conseil')
  const suivant = conseil ? echelle[echelle.indexOf(conseil) + 1] : undefined
  if (suivant && fit(suivant) === 'possible') ajouter(suivant, 'Plus capable, plus lent')
  const meilleur = (filtre) =>
    catalogue.modeles
      .filter((m) => !m.geant && proposable(m) && !pris.has(m.titre) && fit(m) === 'fluide' && filtre(m))
      .sort((a, b) => b.octets - a.octets)[0]
  const standard = (m) => (m.variant ?? 'standard') === 'standard'
  const generaliste = (m) => m.category === 'general' || m.alsoFor?.includes('general')
  // Généraliste : un modèle d'une autre famille que l'échelle (le conseil la représente déjà)
  for (const [usage, label] of USAGES)
    ajouter(meilleur((m) => standard(m) && (usage === 'general' ? generaliste(m) && !echelle.includes(m) : m.category === usage)), label)
  ajouter(
    (conseil && meilleur((m) => !standard(m) && m.titre.startsWith(`${conseil.titre} `))) ?? meilleur((m) => !standard(m) && generaliste(m)),
    'Non censuré',
  )
  for (const m of catalogue.modeles.filter((x) => x.geant && proposable(x) && fit(x) !== 'lourd')) ajouter(m, 'Géant')

  const elements = liste.map(({ m, usage, role }, i) => ({
    numero: i + 1,
    role,
    titre: m.titre,
    desc: m.desc,
    usage,
    geant: !!m.geant,
    nom: m.nom,
    octets: m.octets,
    taille: taille(m.octets),
    reste: m.octets - m.deja,
    resteTexte: taille(m.octets - m.deja),
    place: tient(m),
    placeNecessaire: go(placeNecessaire(m)),
    dossier: m.dossier,
    // Mode de mémoire du moteur pour un géant : « econome » en dessous de memoireRapideGo
    memoire: m.geant ? (memoireGo >= catalogue.geants.memoireRapideGo ? 'rapide' : 'econome') : '',
    fit: fit(m),
    // Empreinte du premier fichier : un modèle déjà là sous un autre nom (repris d'Ollama) est reconnu par elle
    sha256: m.fichiers[0].sha256,
    arguments: m.arguments,
  }))
  return {
    systeme,
    machine: NOM_SYSTEME[systeme],
    memoireGo,
    libreGo: libre,
    conseil: elements.find((e) => e.role === 'conseil') ?? null,
    conseilMemoire: conseilMemoire?.titre ?? null,
    liste: elements,
    messages,
    disque,
  }
}

// ---------- ligne de commande

function options(argv) {
  const o = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    const valeur = () => {
      if (i + 1 >= argv.length) throw new Error(`${a} : valeur manquante`)
      return argv[++i]
    }
    if (a === '--systeme') o.systeme = valeur()
    else if (a === '--memoire') o.memoireGo = Number(valeur().replace(',', '.'))
    else if (a === '--libre') o.libreGo = Number(valeur().replace(',', '.'))
    else if (a === '--format') o.format = valeur()
    else if (a === '-h' || a === '--help') o.aide = true
    else throw new Error(`option inconnue : ${a}`)
  }
  for (const k of ['memoireGo', 'libreGo']) if (o[k] !== undefined && !(o[k] >= 0)) throw new Error(`--${k === 'memoireGo' ? 'memoire' : 'libre'} : nombre attendu`)
  return o
}

function main() {
  let o
  try {
    o = options(process.argv.slice(2))
  } catch (e) {
    console.error(`conseil-modele : ${e.message}`)
    return 2
  }
  if (o.aide) {
    console.log('node scripts/conseil-modele.mjs [--systeme mac|linux|windows] [--memoire GO] [--libre GO] [--format texte|tsv|json]')
    return 0
  }
  let r
  try {
    r = conseiller({ systeme: o.systeme, memoireGo: o.memoireGo, libreGo: o.libreGo })
  } catch (e) {
    console.error(`conseil-modele : ${e.message}`)
    return 1
  }
  const format = o.format ?? 'texte'
  if (format === 'json') {
    process.stdout.write(`${JSON.stringify(r, null, 1)}\n`)
  } else if (format === 'tsv') {
    // Jamais de champ vide (« - ») : le « read » de bash fusionne deux tabulations de suite
    const propre = (s) => String(s).replace(/[\t\n\r]+/g, ' ').trim() || '-'
    for (const [niveau, texte] of r.messages) console.log(`#${niveau}\t${propre(texte)}`)
    for (const e of r.liste)
      console.log(
        [e.numero, e.role, e.titre, e.taille, e.reste, e.resteTexte, e.nom, e.usage, e.desc, e.geant ? 1 : 0, e.place ? 1 : 0, e.placeNecessaire, e.dossier, e.memoire, e.arguments.join(' '), e.sha256]
          .map(propre)
          .join('\t'),
      )
  } else {
    console.log(`${r.machine}, ${Math.round(r.memoireGo)} Go de mémoire${r.libreGo == null ? '' : `, ${Math.floor(r.libreGo)} Go libres`}`)
    console.log(r.conseil ? `Conseillé : ${r.conseil.titre} (${r.conseil.taille})` : 'Aucun modèle conseillé')
    for (const [, texte] of r.messages) console.log(`  ! ${texte}`)
    for (const e of r.liste) console.log(`  ${String(e.numero).padStart(2)}. ${e.titre} · ${e.taille} · ${e.usage}${e.place ? '' : ` (il faut ${e.placeNecessaire} libres)`}`)
  }
  return 0
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) process.exitCode = main()
