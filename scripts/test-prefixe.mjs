// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le début du prompt d'une requête à l'autre, SANS modèle ni puce graphique.
 *
 *   node scripts/test-prefixe.mjs [--detail] [--memoire rapide]
 *   LUMEN_TEST_PY=…/moteur/.venv/bin/python LUMEN_MODELE=…/modele.gguf node scripts/test-prefixe.mjs
 *
 * Le moteur ne relit que ce qui diffère de la requête précédente, mais il ne peut reprendre qu'aux instantanés pris
 * pendant la lecture d'un prompt (frontières de message : fin des consignes, début du dernier message) : un seul jeton
 * changé au début et il relit tout, à ≈ 50 jetons/s (30 à 75 s pour une conversation d'agent).
 *
 * Les requêtes sont construites ici par le code même de Lumen (src/lib/requete.ts, historique.ts, reflexion.ts,
 * brouillon.ts, memoire.ts, agent.ts ; mêmes appels que src/chat.ts), traduites par le pont (agent/strata.ts, toOpenAI),
 * puis rendues et coupées en jetons par le vrai serveur du moteur (gabarit et tokeniseur de l'en-tête du GGUF, jamais
 * les poids : scripts/rendu-prefixe.py) ; la reprise du cache est celle du vrai générateur (mêmes instantanés et socles,
 * « econome » : 2 instantanés, comme le moteur sur un Mac de 32 Go ; --memoire rapide : 4).
 *
 * Scénarios : conversation en mode Agent avec plusieurs appels d'outils (dossier de travail changé en route, fichier
 * écrit et vérifié), notes de réflexion, relance cachée après une annonce sans action, vérification du code avec
 * correction, nouveau message, message écrit pendant le travail, Recherche Internet activée toute seule, souvenir
 * retenu, demande d'image, réflexion qui alterne (aucune, moyenne…), nouvelle conversation (socle), images (pièce
 * jointe, capture d'écran), passage de relais à un autre modèle, mémoire pleine (historique allégé, puis « continuer » :
 * fin seule), « Calculer » proposé en cours de conversation, think: true reçu tel quel par le pont.
 * Chaque requête (préchauffage compris) doit reprendre TOUT le rendu de la précédente (jusqu'au début de sa réponse,
 * ou jusqu'au message vide du préchauffage), sauf ce qui est légitimement nouveau (outils d'un mode qui s'active) ;
 * --detail montre, pour chacune : jetons, jetons repris par le moteur, préfixe commun et la première différence. Le
 * bilan sépare ce que seul le moteur peut éviter (instantanés).
 *
 * LUMEN_TEST_PY : le Python d'un environnement du moteur (par défaut moteur/.venv de cette copie). LUMEN_MODELE : le GGUF
 * dont on lit l'en-tête (par défaut Flash-Next IQ3_XXS de ~/modeles-geants). LUMEN_PREFIXE_CORPS=fichier.jsonl : chaque
 * requête rendue y est écrite ({id, corps} : ce que le moteur reçoit), pour la rejouer sur le vrai moteur
 * (moteur/outils/mesure_opti.py rejouer).
 */
import './ts-ext.mjs'
import { execFileSync, spawn } from 'node:child_process'
import { appendFileSync, existsSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import readline from 'node:readline'
import { fileURLToPath, pathToFileURL } from 'node:url'

// lib/toolbox.ts lit sa boîte (IndexedDB) au chargement : ici, une base qui ne répond jamais (boîte vide)
globalThis.indexedDB ??= { open: () => ({}) }

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const PY = process.env.LUMEN_TEST_PY || path.join(RACINE, 'moteur', '.venv', 'bin', 'python')
const MODELE = (process.env.LUMEN_MODELE || '~/modeles-geants/flash-next-iq3_xxs/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf').replace(/^~/, os.homedir())
if (!existsSync(PY) || !existsSync(MODELE)) {
  console.log(`Ignoré : il faut ${PY} et ${MODELE} (LUMEN_TEST_PY, LUMEN_MODELE : on lit l'en-tête du GGUF, jamais les poids).`)
  process.exit(0)
}
const DETAIL = process.argv.includes('--detail')
const CORPS = process.env.LUMEN_PREFIXE_CORPS
if (CORPS) writeFileSync(CORPS, '')
const MEMOIRE = process.argv.includes('--memoire') ? process.argv[process.argv.indexOf('--memoire') + 1] : 'econome'

const lib = (f) => import(pathToFileURL(path.join(RACINE, 'src', 'lib', f)).href)
const rq = await lib('requete.ts')
const h = await lib('historique.ts')
const ag = await lib('agent.ts')
const mem = await lib('memoire.ts')
const tb = await lib('toolbox.ts')
const rf = await lib('reflexion.ts')
const br = await lib('brouillon.ts')
const vf = await lib('verification.ts')
const st = await lib('strengths.ts')
const it = await lib('intent.ts')
const md = await lib('models.ts')
const { toOpenAI, aNiveauxDeReflexion } = await import(pathToFileURL(path.join(RACINE, 'agent', 'strata.ts')).href)

/**
 * Lumen d'avant la compaction, pour comparer (séances longues) : src/lib tel qu'au commit LUMEN_AVANT (par défaut
 * 892ead9, préfixe stable et paliers simplement allégés), extrait par git dans un dossier temporaire. Absent : la
 * comparaison est sautée.
 */
const AVANT = process.env.LUMEN_AVANT || '892ead9'
let avantLib = null
const dossierAvant = mkdtempSync(path.join(os.tmpdir(), 'lumen-avant-'))
try {
  const archive = execFileSync('git', ['-C', RACINE, 'archive', AVANT, 'src/lib', 'src/store.ts'], { maxBuffer: 64 << 20 })
  execFileSync('tar', ['-x', '-C', dossierAvant], { input: archive })
  symlinkSync(path.join(RACINE, 'node_modules'), path.join(dossierAvant, 'node_modules'))
  const libAvant = (f) => import(pathToFileURL(path.join(dossierAvant, 'src', 'lib', f)).href)
  avantLib = { rq: await libAvant('requete.ts'), h: await libAvant('historique.ts') }
} catch (e) {
  console.log(`(comparaison avec le code d'avant sautée : ${AVANT} illisible, ${e.message.split('\n')[0]})`)
}
process.on('exit', () => rmSync(dossierAvant, { recursive: true, force: true }))

// ---------- rendu par le moteur (scripts/rendu-prefixe.py)
const py = spawn(PY, [path.join(RACINE, 'scripts', 'rendu-prefixe.py'), '--jsonl', '--modele', MODELE, '--memoire', MEMOIRE], {
  stdio: ['pipe', 'pipe', 'inherit'],
})
const attente = []
readline.createInterface({ input: py.stdout }).on('line', (l) => attente.shift()?.(JSON.parse(l)))
const moteur = (c) =>
  new Promise((resolve, reject) => {
    attente.push((r) => (r.erreur ? reject(new Error(r.erreur)) : resolve(r)))
    py.stdin.write(`${JSON.stringify(c)}\n`)
  })

/** Le gabarit a des niveaux de réflexion (Qwen3.8) : le pont fait alors de think: true « medium » (agent/strata.ts). */
const NIVEAUX = aNiveauxDeReflexion((await moteur({ op: 'gabarit' })).gabarit)

// ---------- vérifications
let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) ok++
  else echecs.push(`${nom}${detail ? ` — ${detail}` : ''}`)
  console.log(`${cond ? '✓' : '✗'} ${nom}${!cond && detail ? `\n    ${detail}` : ''}`)
}
const titre = (t) => console.log(`\n— ${t}`)
const court = (t) => JSON.stringify(t ?? '').slice(0, 160)

// ---------- Lumen simulé : mêmes appels que src/chat.ts
const MODELE_ID = 'lumen/lumen-qwen3.8-flash-next-gsq-rco-abliterated-iq3_xxs'
const AUTRE_MODELE = 'lumen/lumen-qwen4-35b-a3b-abliterated-q6_k_xl'
const PONT = { token: 't', home: '/Users/test', platform: 'darwin', arch: 'arm64', shell: '/bin/zsh' }
let horloge = Date.parse('2026-12-11T14:05:00')
const maintenant = () => (horloge += 47_000)
let n = 0
const uid = () => `m${++n}`

const lumen = {
  modes: { agent: false, web: false, lab: false },
  souvenirs: [],
  voix: false,
  /** Rendus de toutes les requêtes, dans l'ordre (le moteur en garde le cache) */
  journal: [],
  /** Relectures que seul le moteur peut éviter (voir le rapport) */
  limites: [],
}
for (const [texte, cat] of [
  ["L'utilisateur s'appelle Arthur.", 'identite'],
  ['Il code surtout en Python et en TypeScript.', 'preferences'],
  ['Son Mac a 32 Go de mémoire.', 'materiel'],
])
  lumen.souvenirs.push(mem.creerSouvenir(texte, cat, lumen.souvenirs, { auteur: 'utilisateur', ctx: { maintenant: horloge, nouvelId: uid } }))

/** Ce que src/lib/ollama.ts (tuned) envoie pour `think` à un gabarit à niveaux (Qwen3.8) : « medium » plutôt que true. */
const thinkEnvoye = (think) => (think === true ? 'medium' : think)

/** Niveau de réflexion d'un message à l'envoi (chat.ts, niveauAEnvoyer : réglage « auto »). */
const niveauEnvoi = (texte, pj) => rf.niveauSelonMode('auto', rf.niveauReflexion(texte, pj).niveau)

class Conversation {
  constructor(nom, o = {}) {
    this.nom = nom
    this.modele = o.modele ?? MODELE_ID
    this.c = { id: uid(), title: nom, model: this.modele, messages: [], createdAt: maintenant(), ...(o.overflow ? { overflow: o.overflow } : {}) }
    this.numCtx = o.numCtx ?? 32768
    // avant : Lumen d'avant la compaction (son src/lib, voir AVANT : paliers simplement allégés, préchauffage avec tout
    // l'historique), pour comparer
    this.avant = !!o.avant
    this.rq = o.avant ? avantLib.rq : rq
    this.h = o.avant ? avantLib.h : h
    this.derniere = null // dernière requête de la conversation (réponse ou étape)
    this.historique = null // historique de la dernière requête (tours de correction du code)
    this.figee = null // mémoire figée pour le tour (generate)
  }
  get msgs() {
    return this.c.messages
  }
  /** Modes de la requête (calc : avec Agent ou Web, ou une conversation où un calcul a été demandé) */
  modes(m = lumen.modes) {
    return { ...m, calc: m.agent || m.web || !!this.c.calcul }
  }
  /** promptSetup de chat.ts */
  setup(modes, figee) {
    const entrees = {
      modes,
      pont: modes.agent || modes.lab ? PONT : null,
      reflexion: true,
      vision: true,
      consignesUtilisateur: '',
      calculIsole: true,
      ville: 'Mulhouse',
      boite: { meta: tb.META_TOOLS, perso: [], consigne: tb.toolboxSystemPrompt({ agent: modes.agent, web: modes.web }) },
      memoire: { texte: mem.blocMemoire(figee ?? mem.souvenirsPour(lumen.souvenirs, this.c), { outils: true }).texte, outils: true },
      voix: lumen.voix,
    }
    const cwd = modes.agent ? this.c.cwd || PONT.home : undefined
    return this.rq.preparerPrompt(entrees, { projet: '', cwd })
  }
  /** Corps reçu par le moteur : requête de Lumen (ollama.chat), traduite par le pont */
  corps(messages, tools, think) {
    const req = {
      model: this.modele,
      messages,
      options: { temperature: 0.6, top_p: 0.95, top_k: 20, repeat_penalty: 1, num_ctx: this.numCtx, draft_num_predict: 4 },
      think: thinkEnvoye(think),
      keep_alive: -1,
      ...(tools.length ? { tools } : {}),
    }
    return toOpenAI(this.modele, req, null, true, req.think === true && NIVEAUX)
  }
  async rendre(nom, corps, attendu, o = {}) {
    if (o.sansAttendu) attendu = undefined
    const r = await moteur({ op: 'rendre', id: `${this.nom}/${nom}`, corps })
    if (CORPS) appendFileSync(CORPS, `${JSON.stringify({ id: `${this.nom}/${nom}`, corps })}\n`)
    const entree = { conv: this.nom, nom, ...r, attendu, legitime: o.legitime, reference: o.reference }
    lumen.journal.push(entree)
    if (o.reference) {
      const c = await moteur({ op: 'comparer', a: o.reference, b: `${this.nom}/${nom}` })
      entree.commun = c.commun
      entree.apercu = c.apercu
    }
    const besoin = attendu ?? 0
    const ligne = `${this.nom}/${nom} : ${r.jetons} jetons, ${r.repris} repris (attendu ≥ ${besoin}), commun ${entree.commun}`
    if (DETAIL) console.log(`    ${ligne}\n      avant : ${court(entree.apercu?.avant)}\n      ancien : ${court(entree.apercu?.ancien)}\n      nouveau : ${court(entree.apercu?.nouveau)}`)
    if (attendu !== undefined && !o.sansVerifier)
      verifier(
        `${this.nom} — ${nom} : reprend tout le début de la requête précédente`,
        r.repris >= attendu,
        `${ligne} ; diffère à : ${court(entree.apercu?.ancien)} → ${court(entree.apercu?.nouveau)}`,
      )
    return entree
  }
  /** Préchauffage pendant la saisie (chat.ts, prewarm) : les modes que l'envoi activera, puis un message vide */
  async prechauffer(texte, o = {}) {
    const lab = lumen.modes.lab || it.wantsLab(texte)
    const agent = lumen.modes.agent || (it.wantsHostAction(texte, false) && !it.wantsLab(texte))
    const web = lumen.modes.web || it.wantsWeb(texte)
    const modes = { agent, web, lab, calc: agent || web || !!this.c.calcul || it.wantsCalc(texte) }
    const { system, tools, context } = this.setup(modes)
    // Le même historique que la requête (rq.historiquePrevu, comme chat.ts) ; avant : l'historique entier, jamais allégé
    const budget = this.numCtx * (1 - rq.ANSWER_RESERVE)
    const base = this.avant
      ? this.h.buildMessages(this.msgs, system, true, this.c.summary, 0, context, true)
      : rq.historiquePrevu({
          messages: this.msgs, system, vision: true, summary: this.c.summary, context, pensees: true, tools, budget,
          coupee: this.c.overflow === 'trim' && rq.dejaCoupee(this.msgs),
        })
    const messages = [...base, { role: 'user', content: '' }]
    const think = rf.thinkPour(niveauEnvoi(texte))
    // Le préchauffage doit lui aussi reprendre la requête d'avant (sinon il relit tout pendant la saisie, et la réponse
    // attend s'il n'a pas fini) ; sauf changement légitime (mode activé par ce message : autres outils)
    const attendu = o.legitime ? undefined : (o.attenduPrechauffage ?? this.derniere?.frontieres.at(-1))
    const p = await this.rendre(`préchauffage « ${texte.slice(0, 24)} »`, this.corps(messages, tools, think), attendu, {
      reference: this.derniere ? this.derniere.id : undefined,
      sansVerifier: o.sansVerifierPrechauffage,
    })
    this.prechauffage = p
    return p
  }
  /** Envoi d'un message (chat.ts, send : modes activés tout seuls, Calculer, niveau de réflexion), puis la requête */
  async envoyer(texte, o = {}) {
    if (o.prechauffer !== false) await this.prechauffer(texte, o)
    const action = it.wantsHostAction(texte, false) && !it.wantsLab(texte) && !lumen.modes.agent
    if (action) lumen.modes.agent = true
    if (it.wantsWeb(texte)) lumen.modes.web = true
    if (it.wantsLab(texte)) lumen.modes.lab = true
    if (it.wantsCalc(texte)) this.c.calcul = true
    const reflexion = niveauEnvoi(texte, { images: (o.pieces ?? []).filter((a) => a.kind === 'image').length })
    // Dossier de travail au moment de l'envoi (chat.ts, dossierActuel ; « » = dossier personnel)
    this.msgs.push({
      id: uid(), role: 'user', content: texte, createdAt: maintenant(), ...(o.pieces ? { attachments: o.pieces } : {}),
      ...(reflexion !== 'aucune' ? { reflexion } : {}), dossier: this.c.cwd || '',
    })
    this.figee = mem.souvenirsPour(lumen.souvenirs, this.c)
    return this.requete(o.nom ?? `message « ${texte.slice(0, 24)} »`, { ...o, apresPrechauffage: o.prechauffer !== false })
  }
  /** Une requête (chat.ts, runGeneration) : consignes, historique allégé s'il le faut, réflexion selon l'étape */
  async requete(nom, o = {}) {
    const msgs = this.msgs
    const lastUser = msgs.findLast((m) => m.role === 'user' && !m.relance)
    const task = lastUser?.midTurn ? (msgs.findLast((m) => m.role === 'user' && !m.midTurn && !m.relance) ?? lastUser) : lastUser
    const prev = msgs.at(-1)
    const isStep = prev?.role === 'assistant' || !!prev?.relance
    const modes = this.modes()
    const { system, tools, context } = this.setup(modes, this.figee)
    // Passage de relais (chat.ts) : seulement pour la réponse au message de l'utilisateur ; sa note va dans ce message
    const prevModel = msgs.findLast((m) => m.role === 'assistant' && m.model)?.model
    const relais = !isStep && !!prevModel && prevModel !== this.modele ? { id: lastUser.id, de: prevModel, resume: false } : undefined
    this.relais = relais?.de
    const budget = this.numCtx * (1 - rq.ANSWER_RESERVE)
    // fit de chat.ts : allégé s'il le faut ; « continuer » : la fin seule, et elle le reste une fois coupée
    const entrees = { messages: msgs, system, vision: true, summary: this.c.summary, context, pensees: true, tools, budget, relais }
    let historique
    if (this.c.overflow === 'trim' && this.rq.dejaCoupee(msgs)) historique = this.rq.finSeule(entrees)
    else {
      historique = this.rq.historiqueAllege(entrees)
      if (this.rq.estimateRequest(historique, tools) > budget && this.c.overflow === 'trim') {
        historique = this.rq.finSeule(entrees)
        this.coupe = true // repère « trim » posé sur la réponse qui suit
      }
    }
    const code = vf.demandeDeCode(task?.content ?? '', {})
    const premier = rf.niveauSelonMode('auto', rf.plusHaut(niveauEnvoi(task?.content ?? ''), code ? 'moyenne' : 'aucune'))
    const niveau = rf.niveauEtape('auto', premier, isStep ? h.pasDuTour(msgs) : { etape: 0 }).niveau
    this.historique = historique
    this.outils = tools
    this.niveau = niveau
    const attendu = o.attendu ?? (o.apresPrechauffage ? this.prechauffage.frontieres.at(-2) : this.derniere?.frontieres.at(-1))
    const reference = o.apresPrechauffage ? this.prechauffage.id : this.derniere?.id
    const r = await this.rendre(nom, this.corps(historique, tools, rf.thinkPour(niveau)), attendu, { reference, ...o })
    this.derniere = r
    return r
  }
  /** Le modèle a répondu par des appels d'outils (étape de l'agent) : ils tournent, puis l'étape suivante part */
  async etape(appels, o = {}) {
    const coupe = this.coupe
    this.coupe = false
    const prev = this.msgs.at(-1)
    const isStep = prev?.role === 'assistant' || !!prev?.relance
    const notes = br.notesPourReponse(o.pensee ?? 'Je fais la chose suivante avec un outil.', !isStep)
    this.msgs.push({
      id: uid(), role: 'assistant', content: o.texte ?? '', model: this.modele, createdAt: maintenant(), ...(isStep ? { agentStep: true } : {}),
      ...(this.relais ? { context: { from: this.relais, mode: 'full', count: 0 } } : coupe ? { context: { mode: 'trim', count: 0 } } : {}),
      toolCalls: appels.map((a) => ({ id: uid().padStart(9, 'x'), name: a.name, args: a.args, status: a.status ?? 'done', output: a.output, ...(a.image ? { image: a.image } : {}) })),
      ...(notes ? { notesReflexion: notes } : {}),
    })
    for (const a of appels) {
      if (a.name === 'set_working_dir') this.c.cwd = a.cwd
      if (a.name === 'remember') {
        const sv = mem.creerSouvenir(a.args.text, 'preferences', lumen.souvenirs, { auteur: 'ia', ctx: { conversationId: this.c.id, messageId: this.msgs.at(-1).id, maintenant: horloge, nouvelId: uid } })
        lumen.souvenirs.push(sv)
      }
    }
    if (o.ecritPendant) {
      // Message écrit pendant le travail (chat.ts, deliverQueued) : remis avant l'étape suivante
      const reflexion = niveauEnvoi(o.ecritPendant)
      this.msgs.push({ id: uid(), role: 'user', content: o.ecritPendant, createdAt: maintenant(), midTurn: true, ...(reflexion !== 'aucune' ? { reflexion } : {}), dossier: this.c.cwd || '' })
    }
    return this.requete(o.nom ?? `étape ${appels.map((a) => a.name).join(', ')}`, o)
  }
  /**
   * Réponse finale (sans appel d'outil). `correction` : la vérification du code trouve une erreur, le modèle renvoie ce
   * bloc corrigé (chat.ts, verifierReponse). Une annonce sans action en mode Agent est relancée (generate).
   */
  async reponse(texte, o = {}) {
    const prev = this.msgs.at(-1)
    const isStep = prev?.role === 'assistant' || !!prev?.relance
    const notes = br.notesPourReponse(o.pensee ?? '', !isStep)
    let contenu = texte
    let correction
    if (o.correction) {
      const blocs = vf.blocsAVerifier(contenu)
      const rapport = {
        ms: 3,
        fichiers: blocs.map((b, i) => ({ nom: b.nom, langage: b.langage, verifie: true, diagnostics: i === 0 ? [{ ligne: 3, message: '« nom » n’est pas défini', gravite: 'erreur', code: 'nom-non-defini' }] : [] })),
      }
      const messages = [...this.historique, { role: 'assistant', content: contenu, ...(notes ? { thinking: notes } : {}) }, { role: 'user', content: vf.noteCorrection(rapport, blocs) }]
      correction = await this.rendre('correction du code', this.corps(messages, this.outils, false), this.derniere.frontieres.at(-1), { reference: this.derniere.id })
      contenu = vf.appliquerCorrections(contenu, blocs.slice(0, 1), o.correction).contenu
    }
    this.msgs.push({
      id: uid(), role: 'assistant', content: contenu, model: this.modele, createdAt: maintenant(), ...(isStep ? { agentStep: true } : {}),
      ...(this.relais ? { context: { from: this.relais, mode: 'full', count: 0 } } : {}),
      ...(notes ? { notesReflexion: notes } : {}),
    })
    if ((lumen.modes.agent || lumen.modes.lab) && br.annonceSansAction(contenu)) {
      this.msgs.push({ id: uid(), role: 'user', content: br.noteRelance(contenu), createdAt: maintenant(), relance: true })
      return this.requete('relance cachée (annonce sans action)')
    }
    return correction
  }
}

// Réflexion longue (≈ 3 000 jetons) : ses notes sont condensées (lib/brouillon.ts)
const longuePensee = Array.from({ length: 160 }, (_, i) =>
  i % 9 === 0 ? `Je vais d'abord créer le fichier hello.py, puis le tester (étape ${i}).` : `Hmm, je vérifie encore le point ${i} : la sortie doit être exacte et sans accent manquant.`,
).join('\n')
const SORTIE_LONGUE = Array.from({ length: 90 }, (_, i) => `ligne ${i} : résultat de la commande, avec un peu de texte pour remplir la sortie.`).join('\n')

console.log(`Rendu par le moteur (gabarit et jetons de ${path.basename(MODELE)}), cache « ${MEMOIRE} ».`)

// ======================================================================================================================
titre('Conversation en mode Agent : dossier de travail, fichier écrit, relance, vérification du code')
const A = new Conversation('A')
await A.envoyer('Travaille dans ~/projet et crée un script hello.py qui affiche Bonjour, puis lance-le.')
verifier('A — le mode Agent s’est activé tout seul (« travaille dans »)', lumen.modes.agent)
await A.etape([{ name: 'set_working_dir', args: { path: '~/projet' }, output: 'Dossier de travail : /Users/test/projet', cwd: '/Users/test/projet' }], {
  pensee: longuePensee,
  nom: 'étape set_working_dir (dossier changé)',
})
await A.etape(
  [{
    name: 'write_file',
    args: { path: 'hello.py', content: 'def saluer():\n    print("Bonjour")\n\n\nsaluer()\n' },
    output: 'Fichier écrit : /Users/test/projet/hello.py (48 octets)\n\nVérification de Lumen (analyse statique) : aucune erreur trouvée.',
  }],
  { pensee: 'Le dossier est prêt. J’écris hello.py.' },
)
await A.reponse("Le fichier est écrit. Je vais maintenant le lancer pour vérifier qu'il affiche Bonjour.")
await A.etape([{ name: 'run_command', args: { command: 'python3 hello.py' }, output: 'Bonjour\n(code de sortie 0)' }], {
  pensee: 'Je lance le script.',
  ecritPendant: "Au fait, t'en es où ?",
  nom: 'étape run_command + message écrit pendant le travail',
})
await A.reponse('Le script est écrit et testé : il affiche « Bonjour ».', { pensee: 'Tout est fait, je résume.' })

// ======================================================================================================================
titre('Nouvelle conversation, mêmes modes : les consignes et les outils sont repris (socle)')
const socleA = A.derniere.frontieres[1]
const B = new Conversation('B')
await B.envoyer('Liste les fichiers de mon dossier personnel.', { prechauffer: false, attendu: socleA, nom: 'premier message (sans préchauffage)' })
await B.reponse('Voici tes fichiers : Documents, Images, projet.')

titre('Retour à la première conversation, code vérifié puis corrigé')
// Le moteur (« econome » : 2 instantanés) a servi B entre-temps : A ne reprend que son socle, relu pendant la saisie
await A.envoyer('Ajoute une fonction saluer(nom) et montre-moi le code complet du fichier.', { attenduPrechauffage: socleA })
const corrige = await A.reponse(
  "Voici le fichier :\n\n```python\n# hello.py\ndef saluer(nom):\n    print(f\"Bonjour {prenom}\")\n\n\nsaluer('Arthur')\n```\n\nLance-le avec `python3 hello.py`.",
  { pensee: 'Il veut une fonction avec un paramètre nom. Je réécris le fichier entier.', correction: "```python\n# hello.py\ndef saluer(nom):\n    print(f\"Bonjour {nom}\")\n\n\nsaluer('Arthur')\n```" },
)
const avantCorrection = lumen.journal.at(-2)
// Le début de la réponse corrigée est le dernier point commun. Jusqu'au 11/12/2026, la requête de correction prenait deux
// instantanés (après la réponse fautive, avant la sienne) : en « econome » (2), celui du début de la réponse était évincé
// et le moteur repartait du socle (1 873 jetons relus au lieu de 87). Le moteur ne garde plus que la dernière frontière
const pCorr = await A.prechauffer('Merci, parfait.', { attenduPrechauffage: avantCorrection.frontieres.at(-1) })
if (pCorr.repris < avantCorrection.frontieres.at(-1))
  lumen.limites.push(`après une correction du code, le message suivant relit ${pCorr.jetons - pCorr.repris} jetons au lieu de ${pCorr.jetons - avantCorrection.frontieres.at(-1)} (« ${MEMOIRE} »)`)
await A.envoyer('Merci, parfait.', { prechauffer: false, attendu: pCorr.frontieres.at(-2), reference: pCorr.id, nom: 'message après la correction' })

titre('Recherche Internet activée toute seule, puis un souvenir retenu')
const avantWeb = A.derniere
const pWeb = await A.prechauffer('Cherche sur internet la dernière version de Python.', { legitime: 'outils' })
await A.envoyer('Cherche sur internet la dernière version de Python.', { prechauffer: false, attendu: pWeb.frontieres.at(-2), reference: pWeb.id, nom: 'message Web (après le préchauffage)' })
verifier('A — la Recherche Internet s’est activée toute seule', lumen.modes.web)
const outilsCommuns = await moteur({ op: 'comparer', a: avantWeb.id, b: pWeb.id })
console.log(`    préfixe commun avant / après l'activation du Web : ${outilsCommuns.commun} jetons sur ${avantWeb.jetons}`)
await A.etape([{ name: 'web_search', args: { query: 'dernière version de Python' }, output: SORTIE_LONGUE.slice(0, 1800) }], { pensee: 'Je cherche.' })
await A.reponse('La dernière version stable est Python 3.15.', { pensee: 'Le premier résultat le dit.' })
await A.envoyer('Retiens que je préfère les réponses courtes.')
await A.etape([{ name: 'remember', args: { text: "L'utilisateur préfère les réponses courtes." }, output: 'Retenu [4].' }], { pensee: 'Je le retiens.' })
await A.reponse('C’est noté.')
await A.envoyer('Bien. Et quelle heure est-il à Tokyo ?', { nom: 'message après un souvenir retenu' })
await A.reponse('Il est environ 23 h à Tokyo.')

titre('Demande d’image, puis retour à la conversation')
await A.envoyer('Dessine-moi un logo de chat minimaliste.', { nom: 'demande d’image' })
await A.reponse('Voici le logo :\n\n```svg\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="20"/></svg>\n```')
await A.envoyer('Super, merci !', { nom: 'message après l’image' })
await A.reponse('Avec plaisir !')

// ======================================================================================================================
titre('Nouvelle conversation après un souvenir retenu : seuls les souvenirs diffèrent')
const E = new Conversation('E')
const e1 = await E.envoyer('Liste les fichiers de mon dossier personnel.', { prechauffer: false, nom: 'premier message (souvenirs changés)' })
// Mêmes modes que la dernière requête de A ; A ne compte pas le souvenir qu'elle a écrit elle-même (lib/memoire.ts)
const refE = lumen.journal.filter((r) => r.conv === 'A').at(-1)
const bloc = await moteur({ op: 'position', id: refE.id, texte: "Ce que tu sais de l'utilisateur" })
const ea = await moteur({ op: 'comparer', a: refE.id, b: e1.id })
verifier(
  'E — tout ce qui précède les souvenirs (outils, consignes, consigne de la mémoire) est identique à A',
  ea.commun >= bloc.position,
  `préfixe commun ${ea.commun} jetons, souvenirs à ${bloc.position} (${court(ea.apercu.nouveau)})`,
)
verifier(
  'E — socle intermédiaire (lumen_socle) : la nouvelle conversation reprend tout ce qui précède les souvenirs',
  e1.repris >= bloc.position - 2 && e1.socle > 0,
  `${e1.repris} jetons repris sur ${bloc.position} identiques (socle demandé : ${e1.socle})`,
)
if (e1.repris < bloc.position - 2)
  lumen.limites.push(`nouvelle conversation après un souvenir : ${e1.repris} jetons repris sur ${bloc.position} identiques (pas d'instantané avant les souvenirs)`)

// ======================================================================================================================
titre('Images : capture jointe par l’utilisateur, capture d’écran prise par l’agent')
// Deux images différentes (un pixel rouge, un pixel bleu) : le moteur les distingue par leur empreinte
const ROUGE = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=='
const BLEU = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPj/HwADBwIAMCbHYQAAAABJRU5ErkJggg=='
const F = new Conversation('F')
await F.envoyer('Que montre cette capture ? Ouvre ensuite le dossier dont il est question.', {
  pieces: [{ id: uid(), kind: 'image', name: 'capture.png', mime: 'image/png', size: 70, dataUrl: ROUGE, width: 1, height: 1 }],
})
await F.etape([{ name: 'screenshot', args: {}, output: 'Capture de l’écran (1 × 1).', image: BLEU }], { pensee: 'Je regarde l’écran.' })
await F.reponse('La capture montre un pixel rouge ; l’écran, un pixel bleu.')
await F.envoyer('Merci.', { nom: 'message après les images' })

// ======================================================================================================================
titre('Passage de relais à un autre modèle')
const D = new Conversation('D')
await D.envoyer('Ouvre le Finder sur mes Documents.')
await D.etape([{ name: 'open', args: { target: '~/Documents' }, output: 'Ouvert.' }])
await D.reponse('Le Finder est ouvert sur tes Documents.')
D.modele = AUTRE_MODELE
await moteur({ op: 'reinit' }) // un autre modèle : un autre processus, sans cache
D.derniere = null
await D.envoyer('Maintenant ouvre aussi le dossier Téléchargements.', { prechauffer: false, nom: 'premier message au nouveau modèle' })
await D.etape([{ name: 'open', args: { target: '~/Downloads' }, output: 'Ouvert.' }], { nom: 'étape suivante du nouveau modèle' })
await D.reponse('C’est ouvert aussi.')
await D.envoyer('Merci.', { nom: 'message suivant au nouveau modèle' })

// ======================================================================================================================
titre('Mémoire pleine, « continuer » : seule la fin de la conversation est envoyée')
const C = new Conversation('C', { numCtx: 24576, overflow: 'trim' })
await C.envoyer('Analyse les journaux du serveur un par un et résume les erreurs.', { prechauffer: false })
const rupturesAvant = echecs.length
let reprisFaibles = 0
for (let k = 0; k < 40; k++) {
  const r = await C.etape([{ name: 'run_command', args: { command: `cat journal-${k}.log` }, output: SORTIE_LONGUE.slice(0, 2400) }], {
    pensee: `Je lis le journal ${k}.`,
    nom: `étape ${k + 1} (journal ${k})`,
    sansVerifier: true,
  })
  if (r.repris < r.attendu) reprisFaibles++
}
const etapesC = lumen.journal.filter((r) => r.conv === 'C' && r.nom.startsWith('étape'))
const relusC = etapesC.reduce((s, r) => s + (r.jetons - r.repris), 0)
console.log(`    ${etapesC.length} étapes, ${reprisFaibles} qui relisent plus que leur nouveauté, ${relusC} jetons lus en tout`)
verifier(
  'C — allègement et fin seule par gros blocs : au plus 1 étape sur 4 relit plus que sa nouveauté',
  reprisFaibles <= Math.ceil(etapesC.length / 4),
  `${reprisFaibles} sur ${etapesC.length}`,
)
lumen.limites.push(`mémoire pleine : ${reprisFaibles} étapes sur ${etapesC.length} relisent depuis les consignes (allègement ou coupe qui avance d'un bloc)`)
void rupturesAvant

// ======================================================================================================================
titre('Conversation sans mode : « Calculer » proposé dès qu’un calcul est demandé')
lumen.modes = { agent: false, web: false, lab: false }
const G = new Conversation('G')
await G.envoyer('Bonjour !')
await G.reponse('Bonjour ! Que puis-je faire pour toi ?')
// Nouvel outil (run_python) et repères dans les messages : le préchauffage relit la conversation pendant la saisie
await G.envoyer('Combien font 15 % de 2 340 ?', { legitime: 'outils', nom: 'message avec un calcul (après le préchauffage)' })
verifier('G — l’outil Calculer est proposé à la conversation', !!G.c.calcul)
await G.etape([{ name: 'run_python', args: { code: 'print(2340 * 0.15)' }, output: '351.0' }], { pensee: 'Je calcule.' })
await G.reponse('15 % de 2 340, c’est 351.')
await G.envoyer('Merci.', { nom: 'message suivant (Calculer gardé)' })

// ======================================================================================================================
titre('Longues séances en mode Agent : compaction des vieux résultats d’outils, avant / après')
/**
 * Un bot Discord à réparer (Flash-Next, 32 K de mémoire, « continuer » quand elle est pleine) : fichiers lus,
 * dépendances installées, tests qui échouent puis passent, fichiers réécrits, recherches et pages web, linter. Les
 * vieux résultats d'outils gonflent le contexte. Joué sur un moteur neuf deux fois : comme avant cette version
 * (paliers simplement allégés, préchauffage avec l'historique entier), puis avec la compaction. Même chose pour les
 * journaux de la séance C (24 K, petites sorties).
 */
const lignes = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n')
const module = (nom, v, n = 420) =>
  lignes(n, (i) => (i % 30 === 0 ? `# --- ${nom}, partie ${i / 30} (version ${v}) ---` : `    etat_${i} = traiter(message, ${i} + ${v})`))
const etapesBot = () => {
  const e = [
    { name: 'set_working_dir', args: { path: '~/bot' }, output: 'Dossier de travail : /Users/test/bot', cwd: '/Users/test/bot' },
    { name: 'list_dir', args: { path: '.' }, output: `/Users/test/bot\n${lignes(40, (i) => `fichier_${i}.py  (${3 + i}.2 Ko)`)}` },
    { name: 'read_file', args: { path: 'bot.py' }, output: module('bot.py', 1) },
    { name: 'read_file', args: { path: 'requirements.txt' }, output: 'discord.py>=2.4\naiohttp\npytest' },
    { name: 'run_command', args: { command: 'pip install -r requirements.txt' }, output: `${lignes(140, (i) => `Collecting paquet-${i}==1.${i % 9}.0 (from -r requirements.txt)`)}\nSuccessfully installed discord.py-2.4.0 aiohttp-3.9.5\n[code de sortie : 0]` },
  ]
  for (let k = 0; k < 4; k++) {
    const m = `commandes_${k}.py`
    e.push(
      { name: 'read_file', args: { path: m }, output: module(m, 1, 260) },
      { name: 'run_command', args: { command: 'python -m pytest -q' }, status: 'error', output: `${lignes(60, (i) => `tests/test_${k}.py:${i}: AssertionError: attendu ${i}, obtenu ${i + 1}`)}\n${2 + k} failed, 40 passed\n[code de sortie : 1]` },
      { name: 'write_file', args: { path: m, content: module(m, 2, 260) }, output: `Remplacé : /Users/test/bot/${m} (9800 octets)\n\nVérification de Lumen (analyse statique) : aucune erreur trouvée.` },
      { name: 'web_search', args: { query: `discord.py 2.4 ${['intents', 'slash commands', 'cogs', 'tasks loop'][k]}` }, output: lignes(25, (i) => `${i + 1}. Documentation discord.py — résultat ${i} : https://discordpy.readthedocs.io/fr/latest/page_${k}_${i}.html`) },
      { name: 'web_fetch', args: { url: `https://discordpy.readthedocs.io/fr/latest/page_${k}_0.html` }, output: lignes(160, (i) => `Paragraphe ${i} de la documentation (${k}) : explication détaillée de l'API et exemples.`) },
      { name: 'write_file', args: { path: m, content: module(m, 3, 260) }, output: `Remplacé : /Users/test/bot/${m} (9900 octets)\n\nVérification de Lumen (analyse statique) : aucune erreur trouvée.` },
      { name: 'run_command', args: { command: 'python -m pytest -q' }, output: `${lignes(40, (i) => `tests/test_${i}.py ....`)}\n42 passed in 3.1s\n[code de sortie : 0]` },
      { name: 'run_command', args: { command: 'ruff check .' }, output: `${lignes(90, (i) => `${m}:${i}:5: E501 Line too long (${100 + i} > 88)`)}\nFound 90 errors.\n[code de sortie : 0]` },
      { name: 'run_command', args: { command: 'git diff --stat' }, output: `${lignes(30, (i) => ` fichier_${i}.py | ${i + 2} +-`)}\n 30 files changed\n[code de sortie : 0]` },
    )
  }
  // Erreur jamais corrigée
  e.push({ name: 'run_command', args: { command: 'python bot.py --verifier-jeton' }, status: 'error', output: `${lignes(30, (i) => `  File "bot.py", line ${i + 10}, in verifier`)}\ndiscord.errors.LoginFailure: Improper token has been passed.\n[code de sortie : 1]` })
  return e
}
const PENSEE_ETAPE = (k, nom) =>
  `Étape ${k} : je regarde le résultat de ${nom}. Je décide de continuer avec l'action suivante, en gardant le plan : installer, tester, corriger, documenter. ` +
  'Je note ce qui reste à faire et je passe à la suite sans tout relire.'

/** Mesures des étapes d'une séance : celles qui relisent plus que leur nouveauté, jetons lus, taille du contexte. */
function mesurer(conv) {
  const etapes = lumen.journal.filter((r) => r.conv === conv && r.attendu !== undefined && r.nom.startsWith('étape'))
  const rs = etapes
  return {
    requetes: rs.length,
    relues: rs.filter((r) => r.repris < r.attendu).length,
    lus: rs.reduce((t, r) => t + (r.jetons - r.repris), 0),
    enTrop: rs.reduce((t, r) => t + Math.max(0, r.attendu - r.repris), 0),
    fin: etapes.at(-1)?.jetons ?? 0,
    moyen: Math.round(etapes.reduce((t, r) => t + r.jetons, 0) / Math.max(1, etapes.length)),
    max: Math.max(...etapes.map((r) => r.jetons)),
    contextes: etapes.map((r) => r.jetons),
  }
}

async function seanceBot(nom, avant) {
  await moteur({ op: 'reinit' })
  lumen.modes = { agent: true, web: true, lab: false }
  const L = new Conversation(nom, { numCtx: 32768, overflow: 'trim', avant })
  await L.envoyer('Dans ~/bot, répare mon bot Discord : installe les dépendances, lance les tests, corrige ce qui casse, et vérifie la doc de discord.py 2.4.', { prechauffer: false })
  for (const [k, a] of etapesBot().entries())
    await L.etape([a], { pensee: PENSEE_ETAPE(k + 1, a.name), nom: `étape ${k + 1} (${a.name})`, sansVerifier: true })
  await L.reponse("Les tests passent ; il reste le jeton du bot à corriger (LoginFailure) : donne-m'en un valide.")
  // Nouveau message de l'utilisateur, conversation aux paliers : le préchauffage doit lire le même historique que l'envoi
  const texte = 'Voici le nouveau jeton, mets-le dans le fichier .env et relance le bot.'
  const p = await L.prechauffer(texte, { sansVerifierPrechauffage: true })
  await L.envoyer(texte, { prechauffer: false, attendu: p.frontieres.at(-2), reference: p.id, nom: 'message après la séance (après le préchauffage)', sansVerifier: true })
  return { L, prechauffage: p, message: L.derniere, ...mesurer(nom) }
}

async function seanceJournaux(nom, avant) {
  await moteur({ op: 'reinit' })
  lumen.modes = { agent: true, web: false, lab: false }
  const J = new Conversation(nom, { numCtx: 24576, overflow: 'trim', avant })
  await J.envoyer('Analyse les journaux du serveur un par un et résume les erreurs.', { prechauffer: false })
  for (let k = 0; k < 40; k++)
    await J.etape([{ name: 'run_command', args: { command: `cat journal-${k}.log` }, output: SORTIE_LONGUE.slice(0, 2400) }], { pensee: `Je lis le journal ${k}.`, nom: `étape ${k + 1} (journal ${k})`, sansVerifier: true })
  return mesurer(nom)
}

if (avantLib) {
  const botAvant = await seanceBot('Bot-avant', true)
  const botApres = await seanceBot('Bot-après', false)
  const jAvant = await seanceJournaux('Journaux-avant', true)
  const jApres = await seanceJournaux('Journaux-après', false)
  lumen.modes = { agent: false, web: false, lab: false }

  /**
   * Temps estimé (Flash-Next) : relecture à 55 jetons/s ; écriture ralentie par le contexte, ≈ 5,5 µs par jeton de contexte
   * et par jeton écrit (15,6 jetons/s vers 5 000 jetons de contexte, 9 vers 13 500), pour ≈ 300 jetons écrits par étape
   * (réflexion « rapide » et appel d'outil).
   */
  const LECTURE = 55
  const RALENTI = 5.5e-6
  const ECRITS = 300
  const secondes = (m) => m.lus / LECTURE + m.contextes.reduce((t, c) => t + ECRITS * RALENTI * c, 0)
  const ligneTableau = (nom, a, b) =>
    console.log(
      `    ${nom.padEnd(10)} étapes relues ${String(a.relues).padStart(2)} → ${String(b.relues).padStart(2)} sur ${b.requetes} · jetons lus ${String(a.lus).padStart(6)} → ${String(b.lus).padStart(6)}` +
        ` (au-delà de la nouveauté ${a.enTrop} → ${b.enTrop}) · contexte des étapes : moyen ${a.moyen} → ${b.moyen}, max ${a.max} → ${b.max}, fin ${a.fin} → ${b.fin}` +
        ` · ≈ ${Math.round(secondes(a) - secondes(b))} s gagnées (dont relecture ${Math.round((a.lus - b.lus) / LECTURE)} s)`,
    )
  console.log('  Avant → après la compaction (étapes de l’agent) :')
  ligneTableau('bot (32 K)', botAvant, botApres)
  ligneTableau('journaux', jAvant, jApres)
  for (const [nom, b] of [['avant', botAvant], ['après', botApres]])
    console.log(
      `    bot, message suivant (${nom}) : préchauffage de ${b.prechauffage.jetons} jetons (${b.prechauffage.jetons - b.prechauffage.repris} lus${b.prechauffage.jetons > 32768 ? ', plus que la mémoire de 32 768 : refusé par le moteur' : ''}),` +
        ` puis envoi de ${b.message.jetons} jetons (${b.message.jetons - b.message.repris} lus)`,
    )
  for (const [nom, a, b] of [['bot', botAvant, botApres], ['journaux', jAvant, jApres]]) {
    verifier(`${nom} — compaction : pas plus d'étapes relues qu'avant`, b.relues <= a.relues, `${a.relues} → ${b.relues}`)
    verifier(`${nom} — compaction : moins de jetons lus au total`, b.lus < a.lus, `${a.lus} → ${b.lus}`)
    verifier(`${nom} — compaction : contexte plus court en moyenne`, b.moyen < a.moyen, `moyen ${a.moyen} → ${b.moyen}`)
  }
  verifier(
    'bot — conversation aux paliers : le préchauffage lit le même historique que l’envoi (rien n’est relu deux fois)',
    botApres.prechauffage.repris >= botApres.prechauffage.attendu,
    `${botApres.prechauffage.repris} repris sur ${botApres.prechauffage.attendu}`,
  )
  {
    // Dernière requête de la séance compactée
    const hist = botApres.L.historique
    const outils = hist.filter((m) => m.role === 'tool').map((m) => m.content)
    verifier('bot — compaction : les messages de l’utilisateur partent entiers', hist.some((m) => m.role === 'user' && m.content.includes('répare mon bot Discord : installe les dépendances')))
    verifier('bot — compaction : un vieux fichier lu devient une ligne', outils.includes('[fichier lu : bot.py, 420 lignes ; relis-le si besoin]'))
    verifier(
      'bot — compaction : une vieille sortie de commande devient une ligne, avec son bilan',
      outils.some((c) => /^\[sortie de `pip install -r requirements\.txt` : réussi, 142 lignes omises ; fin : « Successfully installed discord\.py-2\.4\.0 aiohttp-3\.9\.5 »\]$/.test(c)),
    )
    verifier('bot — compaction : une erreur corrigée plus loin devient une ligne', outils.some((c) => c.startsWith('[sortie de `python -m pytest -q` : échec (code 1), corrigé plus loin')))
    verifier('bot — compaction : une écriture refaite plus loin n’est plus renvoyée', hist.flatMap((m) => m.tool_calls ?? []).some((a) => String(a.function.arguments.content).startsWith('[ancienne version de commandes_0.py')))
  }
}

// ======================================================================================================================
titre('Réflexion : le choix du moteur pour `think` ne change pas le début du prompt')
{
  const { system, tools } = A.setup(A.modes(), A.figee)
  const base = [{ role: 'system', content: system }, { role: 'user', content: 'Bonjour' }]
  // Comme le pont (agent/strata.ts, chat) : il sait si le gabarit du modèle a des niveaux
  const req = (think) => toOpenAI(MODELE_ID, { model: MODELE_ID, messages: base, think, tools }, null, true, think === true && NIVEAUX)
  const sans = await moteur({ op: 'rendre', id: 'think/false', corps: req(false) })
  const medium = await moteur({ op: 'rendre', id: 'think/medium', corps: req('medium') })
  const brut = await moteur({ op: 'rendre', id: 'think/true', corps: req(true) })
  verifier(
    'le pont ne force jamais preserve_thinking (à false, le gabarit réécrirait les anciennes réponses sans leurs notes)',
    [false, true, 'medium'].every((t) => req(t).chat_template_kwargs.preserve_thinking === undefined),
  )
  const cm = await moteur({ op: 'comparer', a: 'think/false', b: 'think/medium' })
  const cb = await moteur({ op: 'comparer', a: 'think/false', b: 'think/true' })
  verifier('sans réflexion / « medium » : même début jusqu’au dernier message', cm.commun >= sans.frontieres.at(-1))
  verifier(
    'think: true reçu tel quel par le pont (page qui ne connaît pas encore le gabarit, autre client) : même début aussi',
    cb.commun >= sans.frontieres.at(-1),
    `préfixe commun ${cb.commun} jetons sur ${sans.frontieres.at(-1)} (${brut.jetons - medium.jetons} jetons de plus en tête : ${court(cb.apercu.nouveau)})`,
  )
}

// ======================================================================================================================
titre('Bilan')
const tableau = lumen.journal.filter((r) => r.attendu !== undefined)
const relus = tableau.reduce((s, r) => s + (r.jetons - r.repris), 0)
const inutiles = tableau.reduce((s, r) => s + Math.max(0, r.attendu - r.repris), 0)
console.log(`  ${tableau.length} requêtes : ${relus} jetons lus, dont ${inutiles} au-delà de leur nouveauté (≈ ${Math.round(inutiles / 55)} s à 55 jetons/s)`)
for (const r of tableau.filter((r) => r.repris < r.attendu))
  console.log(`    ${r.conv}/${r.nom} : ${r.jetons} jetons, ${r.repris} repris au lieu de ${r.attendu}`)
if (lumen.limites.length) console.log(`  Ce que seul le moteur peut éviter :\n${lumen.limites.map((l) => `    - ${l}`).join('\n')}`)

py.stdin.end()
console.log(`\n${ok} vérifications réussies, ${echecs.length} échec(s).`)
if (echecs.length) {
  for (const e of echecs) console.log(`  ✗ ${e}`)
  process.exitCode = 1
}
