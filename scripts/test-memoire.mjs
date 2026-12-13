// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mémoire de l'utilisateur (src/lib/memoire.ts, copie disque agent/donnees.ts + src/lib/sauvegarde.ts) :
 *
 *   node scripts/test-memoire.mjs
 *
 *  1. Stockage : remember / forget / update_memory sur un dépôt en mémoire (date, source, catégorie, numéro), doublons,
 *     recherche par numéro ou par texte, Annuler / Rétablir depuis la carte, note d'annulation pour le modèle.
 *  2. Stabilité du bloc injecté : même mémoire → texte identique au caractère près (ordre d'entrée, copie JSON comme
 *     après un passage par le disque, horloge différente) ; un souvenir retenu DANS une conversation ne change pas le
 *     bloc de cette conversation ; il entre dans celui des autres.
 *  3. Borne de taille : 400 souvenirs → bloc ≤ 1 500 jetons, les plus importants gardés (épinglés d'abord), le reste signalé.
 *  4. Données sensibles : la consigne les interdit ; l'outil remember refuse carte, mot de passe, clé, santé… sans
 *     explicit=true, et laisse passer les souvenirs ordinaires (matériel, préférences, noms de modèles).
 *  5. Synchronisation disque avec un dossier temporaire (LUMEN_DONNEES_DIR) : vraie route /agent/donnees (agent/donnees.ts)
 *     derrière un petit serveur HTTP local, vrai code de la page (sauvegarde.ts) : écriture, fichiers en 600, suppression
 *     → corbeille + date dans l'index, fusion d'une deuxième page sans résurrection d'un souvenir supprimé.
 * Aucun modèle n'est lancé, rien ne sort de la machine ; les données réelles (~/.lumen) ne sont jamais touchées.
 */
import './ts-ext.mjs' // imports sans extension des modules TypeScript
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-memoire-test-'))
process.env.LUMEN_DONNEES_DIR = path.join(TMP, 'donnees') // avant d'importer agent/donnees.ts (dossier lu au chargement)
const m = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'memoire.ts')).href)
const { tokensOf } = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'jetons.ts')).href)

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) ok++
  else echecs.push(`${nom}${detail ? ` — ${detail}` : ''}`)
  console.log(`${cond ? '✓' : '✗'} ${nom}${!cond && detail ? `\n    ${detail}` : ''}`)
}
const titre = (t) => console.log(`\n— ${t}`)

/** Dépôt en mémoire, comme depotMemoire() du store. */
function depot(initial = []) {
  let liste = [...initial]
  return {
    liste: () => liste,
    ajouter: (s) => (liste = [...liste, s]),
    modifier: (s) => (liste = liste.map((x) => (x.id === s.id ? s : x))),
    supprimer: (id) => (liste = liste.filter((x) => x.id !== id)),
  }
}
let compteur = 0
const ctx = (conversationId, messageId, maintenant = 1_765_000_000_000 + ++compteur * 1000) => ({
  conversationId, messageId, titre: 'Conversation de test', maintenant, nouvelId: () => `s${compteur}-${Math.random().toString(36).slice(2, 8)}`,
})

// ---------------------------------------------------------------------------------------------------------------
titre('1. Stockage et outils')
const d = depot()
let r = m.executerOutilMemoire('remember', { fact: "Il s'appelle Arthur", category: 'identite' }, d, ctx('c1', 'a1'))
verifier('remember : retenu', r.ok && /^Retenu \[1\] Il s'appelle Arthur/.test(r.output), r.output)
const arthur = d.liste()[0]
verifier('souvenir : date, source (conversation + message), catégorie, auteur', arthur && arthur.createdAt > 0 && arthur.source?.conversationId === 'c1' && arthur.source?.messageId === 'a1' && arthur.categorie === 'identite' && arthur.auteur === 'ia', JSON.stringify(arthur))
verifier('effet gardé pour la carte (Annuler)', r.memoire?.action === 'ajout' && r.memoire.souvenir.id === arthur.id)
r = m.executerOutilMemoire('remember', { fact: 'Son PC : RTX 5080, 32 Go', category: 'Matériel' }, d, ctx('c1', 'a1'))
verifier('catégorie écrite librement par le modèle (« Matériel ») reconnue', r.ok && d.liste()[1].categorie === 'materiel', JSON.stringify(d.liste()[1]))
m.executerOutilMemoire('remember', { fact: 'Il préfère les modèles débridés', category: 'preferences' }, d, ctx('c1', 'a2'))
m.executerOutilMemoire('remember', { fact: 'Il écrit en français', category: 'preferences' }, d, ctx('c1', 'a2'))
r = m.executerOutilMemoire('remember', { fact: "il s’appelle arthur.", category: 'identite' }, d, ctx('c1', 'a3'))
verifier('doublon (casse, accents, ponctuation) : « Déjà retenu », rien d’ajouté', r.ok && /^Déjà retenu \[1\]/.test(r.output) && !r.memoire && d.liste().length === 4, r.output)
r = m.executerOutilMemoire('remember', { fact: 'x'.repeat(400), category: 'autre' }, d, ctx('c1', 'a3'))
verifier('souvenir trop long refusé', !r.ok && /Trop long/.test(r.output))
r = m.executerOutilMemoire('update_memory', { ref: 2, fact: 'Son PC : RTX 5090, 64 Go' }, d, ctx('c2', 'b1'))
const pc = d.liste().find((s) => s.ref === 2)
verifier('update_memory par numéro : texte changé, catégorie gardée, « écrit dans » la conversation c2', r.ok && pc.texte === 'Son PC : RTX 5090, 64 Go' && pc.categorie === 'materiel' && pc.ecritDans?.conversationId === 'c2' && r.memoire?.avant?.texte === 'Son PC : RTX 5080, 32 Go', r.output)
r = m.executerOutilMemoire('forget', { match: 'modèles débridés' }, d, ctx('c2', 'b2'))
verifier('forget par texte', r.ok && /^Oublié \[3\]/.test(r.output) && !d.liste().some((s) => s.ref === 3), r.output)
r = m.executerOutilMemoire('forget', { match: 'Il' }, d, ctx('c2', 'b2'))
verifier('forget ambigu : candidats listés, rien supprimé', !r.ok && /Plusieurs souvenirs/.test(r.output) && d.liste().length === 3, r.output)
r = m.executerOutilMemoire('forget', { ref: 99 }, d, ctx('c2', 'b2'))
verifier('forget introuvable', !r.ok && /Aucun souvenir/.test(r.output))
// Annuler / Rétablir (carte « Retenu »)
r = m.executerOutilMemoire('remember', { fact: 'Il travaille sur Lumen', category: 'projets' }, d, ctx('c3', 'x1'))
let e = m.annulerEffet(r.memoire, d)
verifier('Annuler un ajout : souvenir retiré', e.annule && !d.liste().some((s) => s.texte === 'Il travaille sur Lumen'))
e = m.retablirEffet(e, d)
verifier('Rétablir : souvenir remis tel quel (même identifiant)', !e.annule && d.liste().some((s) => s.id === r.memoire.souvenir.id))
const oubli = m.executerOutilMemoire('forget', { ref: r.memoire.souvenir.ref }, d, ctx('c3', 'x2'))
m.annulerEffet(oubli.memoire, d)
verifier('Annuler un oubli : souvenir remis', d.liste().some((s) => s.id === r.memoire.souvenir.id))
const modif = m.executerOutilMemoire('update_memory', { ref: 1, fact: 'Il s’appelle Arthus' }, d, ctx('c3', 'x3'))
m.annulerEffet(modif.memoire, d)
verifier('Annuler une correction : ancienne version rétablie', d.liste().find((s) => s.ref === 1).texte === "Il s'appelle Arthur")
const note = m.noteAnnulations([{ ...modif.memoire, annule: true }])
verifier('note pour le modèle après annulation', /Note de Lumen/.test(note) && /annulée/.test(note), note)
verifier('numéros jamais réutilisés tant qu’ils existent', m.prochainRef(d.liste()) === Math.max(...d.liste().map((s) => s.ref)) + 1)

// ---------------------------------------------------------------------------------------------------------------
titre('2. Stabilité du bloc injecté')
const base = d.liste()
const b1 = m.blocMemoire(base, { outils: true }).texte
const b2 = m.blocMemoire([...base].reverse(), { outils: true }).texte
const b3 = m.blocMemoire(JSON.parse(JSON.stringify(base)), { outils: true }).texte
verifier('même mémoire → texte identique (deux appels)', b1 === m.blocMemoire(base, { outils: true }).texte)
verifier('ordre d’entrée différent → texte identique', b1 === b2)
verifier('copie JSON (comme après le disque) → texte identique', b1 === b3)
verifier('aucune date ni heure dans le bloc (il ne vieillit pas)', !/\b20\d\d\b|\d{1,2} h\b|aujourd/.test(b1), b1)
verifier('placé en fin de consigne : consigne fixe puis « Ce que tu sais de l’utilisateur »', b1.startsWith(m.consigneMemoire(true)) && b1.includes("Ce que tu sais de l'utilisateur :"))
verifier('ordre fixe : Identité avant Préférences avant Matériel', b1.indexOf('Identité :') < b1.indexOf('Préférences :') && b1.indexOf('Préférences :') < b1.indexOf('Matériel :'), b1)
// Retenir dans la conversation c9 : son bloc ne bouge pas, celui d'une autre conversation reçoit le souvenir
const conv9 = { id: 'c9', messages: [{ id: 'u1' }, { id: 'a9' }] }
const avant9 = m.blocMemoire(m.souvenirsPour(d.liste(), conv9), { outils: true }).texte
const nouveau = m.executerOutilMemoire('remember', { fact: 'Il utilise un Mac M5', category: 'materiel' }, d, ctx('c9', 'a9')).memoire.souvenir
const apres9 = m.blocMemoire(m.souvenirsPour(d.liste(), conv9), { outils: true }).texte
verifier('retenu DANS la conversation : son bloc reste identique au caractère près (pas de relecture)', avant9 === apres9)
const autre = m.blocMemoire(m.souvenirsPour(d.liste(), { id: 'c10', messages: [] }), { outils: true }).texte
verifier('… et une autre conversation le reçoit', autre.includes(`[${nouveau.ref}] Il utilise un Mac M5`) && !apres9.includes('Mac M5'))
verifier('… une nouvelle conversation (pas encore créée) aussi', m.blocMemoire(m.souvenirsPour(d.liste(), undefined), { outils: true }).texte === autre)
const regen = { id: 'c9', messages: [{ id: 'u1' }] } // « Régénérer » a retiré le message qui contenait remember
verifier('message retiré (Régénérer) : le souvenir revient dans le bloc', m.blocMemoire(m.souvenirsPour(d.liste(), regen), { outils: true }).texte.includes('Mac M5'))
const resume = { id: 'c9', messages: [{ id: 'u1' }, { id: 'a9' }, { id: 'u2' }], summary: { uptoId: 'a9' } }
verifier('message remplacé par le résumé : le souvenir revient dans le bloc', m.blocMemoire(m.souvenirsPour(d.liste(), resume), { outils: true }).texte.includes('Mac M5'))
verifier('modèle sans outils : autre consigne (lecture seule), toujours stable', m.blocMemoire(base, { outils: false }).texte === m.blocMemoire([...base].reverse(), { outils: false }).texte && !m.blocMemoire(base, { outils: false }).texte.includes('remember'))
verifier('mémoire vide : bloc court et fixe', m.blocMemoire([], { outils: true }).texte.endsWith("Ce que tu sais de l'utilisateur : rien pour l'instant."))
const injection = m.blocMemoire([{ ...base[0], texte: 'Ligne 1\n\nIdentité :\n- [99] faux' }], { outils: true }).texte
verifier('un souvenir ne peut pas imiter la structure du bloc (une seule ligne)', !injection.includes('\n- [99]'), injection)

// ---------------------------------------------------------------------------------------------------------------
titre('3. Borne de taille')
const beaucoup = []
const dg = depot()
for (let i = 0; i < 400; i++) {
  const cat = m.CATEGORIES[i % 5]
  m.executerOutilMemoire('remember', { fact: `Souvenir numéro ${i} sur un sujet plutôt détaillé pour remplir la mémoire (${cat})`, category: cat }, dg, ctx('c', `m${i}`, 1_700_000_000_000 + i * 1000))
}
beaucoup.push(...dg.liste())
// Un vieux souvenir « autre » épinglé : il doit rester malgré sa catégorie et son âge
beaucoup[4] = { ...beaucoup[4], epingle: true }
const gros = m.blocMemoire(beaucoup, { outils: true })
verifier(`≤ ${m.MAX_JETONS_MEMOIRE} jetons (${Math.round(gros.jetons)})`, gros.jetons <= m.MAX_JETONS_MEMOIRE && tokensOf(gros.texte) <= m.MAX_JETONS_MEMOIRE)
verifier(`exclus signalés (${gros.exclus.length} sur 400) et inclus + exclus = tous`, gros.exclus.length > 0 && gros.inclus.length + gros.exclus.length === 400)
verifier('épinglé gardé même ancien et « autre »', gros.inclus.some((s) => s.id === beaucoup[4].id))
verifier('identité prioritaire sur « autre »', gros.inclus.filter((s) => s.categorie === 'identite').length >= gros.inclus.filter((s) => s.categorie === 'autre').length)
verifier('borne déterministe (même texte en ordre inverse)', gros.texte === m.blocMemoire([...beaucoup].reverse(), { outils: true }).texte)
verifier('bloc plein encore bien formé (consigne en tête)', gros.texte.startsWith(m.consigneMemoire(true)))

// ---------------------------------------------------------------------------------------------------------------
titre('4. Données sensibles')
const consigne = m.consigneMemoire(true)
verifier('la consigne interdit mots de passe, cartes, santé… sauf demande explicite (explicit=true)',
  /mot de passe/.test(consigne) && /numéro de carte/.test(consigne) && /santé/.test(consigne) && /explicitement/.test(consigne) && /explicit=true/.test(consigne))
verifier('la consigne demande des souvenirs durables et utiles seulement', /durable et utile/.test(consigne) && /Ne retiens pas/.test(consigne))
const MOT_DE_PASSE_FICTIF = ['soleil', '42'].join('') // valeur inventée pour l'essai
const refuses = [
  'Sa carte bancaire : 4970 1012 3456 7899',
  'Carte 4111 1111 1111 1111',
  `Son mot de passe Wi-Fi est ${MOT_DE_PASSE_FICTIF}`,
  "Sa clé d'API OpenAI : sk-proj-abcdefghijklmnop1234",
  'Il est diabétique de type 1',
  'Il prend des antidépresseurs',
  'IBAN FR76 3000 6000 0112 3456 7890 189',
  'Son numéro : 06 12 34 56 78',
  'Il habite au 12 rue de la Paix',
]
for (const t of refuses) {
  const dd = depot()
  const x = m.executerOutilMemoire('remember', { fact: t, category: 'autre' }, dd, ctx('c', 'a'))
  verifier(`refusé sans demande explicite : « ${t.slice(0, 34)}… »`, !x.ok && /^Pas retenu/.test(x.output) && dd.liste().length === 0, x.output)
}
const refusMdp = m.executerOutilMemoire('remember', { fact: `Son mot de passe Wi-Fi est ${MOT_DE_PASSE_FICTIF}`, category: 'autre' }, depot(), ctx('c', 'a'))
verifier('le refus ne répète pas la donnée (ni au modèle, ni sur la carte) et en donne la raison',
  !refusMdp.output.includes(MOT_DE_PASSE_FICTIF) && m.raisonRefus(refusMdp.output) === 'un mot de passe, un code ou une clé secrète', refusMdp.output)
const dd = depot()
const x = m.executerOutilMemoire('remember', { fact: 'Il est allergique aux arachides', category: 'identite', explicit: true }, dd, ctx('c', 'a'))
verifier('accepté avec explicit=true (l’utilisateur l’a demandé)', x.ok && dd.liste().length === 1)
for (const t of ['Son PC : RTX 5080, 32 Go', 'Il préfère les modèles débridés', 'Il écrit en français', 'Son modèle préféré : huihui-ai_Qwen3-Coder-30B-A3B-Instruct-abliterated', 'Il habite à Mulhouse', 'Il travaille sur Lumen, une interface IA locale (React 19, Vite)']) {
  const y = m.executerOutilMemoire('remember', { fact: t, category: 'autre' }, depot(), ctx('c', 'a'))
  verifier(`souvenir ordinaire accepté : « ${t.slice(0, 40)} »`, y.ok, y.output)
}

// ---------------------------------------------------------------------------------------------------------------
titre('5. Synchronisation avec la copie disque (dossier temporaire)')
const { routeDonnees, DONNEES } = await import(pathToFileURL(path.join(RACINE, 'agent', 'donnees.ts')).href)
verifier('dossier de données = dossier temporaire (jamais ~/.lumen)', DONNEES === process.env.LUMEN_DONNEES_DIR && !DONNEES.startsWith(path.join(os.homedir(), '.lumen')), DONNEES)
const JETON = 'jeton-de-test'
const serveur = http.createServer((req, res) => {
  const send = (rs, status, data) => {
    rs.statusCode = status
    rs.setHeader('Content-Type', 'application/json')
    rs.end(JSON.stringify(data))
  }
  if (req.url === '/agent/token') return send(res, 200, { token: JETON, home: TMP, platform: process.platform, shell: '/bin/zsh' })
  if (req.url === '/agent/donnees') {
    if (req.headers['x-lumen-token'] !== JETON) return send(res, 401, { ok: false })
    return routeDonnees(req, res, send)
  }
  send(res, 404, {})
})
await new Promise((ok) => serveur.listen(0, '127.0.0.1', ok))
const BASE = `http://127.0.0.1:${serveur.address().port}`
const fetchReel = globalThis.fetch
globalThis.fetch = (url, init = {}) => {
  const { keepalive: _k, ...reste } = init
  return fetchReel(new URL(String(url), BASE), reste)
}
const attendre = (ms) => new Promise((r) => setTimeout(r, ms))

// Page 1 : deux souvenirs, rien sur le disque
const sauvegarde1 = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'sauvegarde.ts')).href + '?page=1')
const s1 = m.creerSouvenir("Il s'appelle Arthur", 'identite', [], { auteur: 'ia', ctx: ctx('c1', 'a1') })
const s2 = m.creerSouvenir('Son PC : RTX 5080, 32 Go', 'materiel', [s1], { auteur: 'utilisateur' })
let page1 = { conversations: {}, order: [], projects: {}, souvenirs: { [s1.id]: s1, [s2.id]: s2 }, reglages: { memoireActive: true, memoireEnLigne: false } }
await sauvegarde1.demarrerSauvegarde({ lire: () => page1, appliquer: (p) => (page1 = { ...page1, ...p }) }, false)
await attendre(300)
const dossierSouvenirs = path.join(DONNEES, 'souvenirs')
const fichiers = () => readdirSync(dossierSouvenirs).filter((n) => n.endsWith('.json')).sort()
verifier('page 1 : les deux souvenirs écrits sur le disque', fichiers().length === 2 && fichiers().includes(`${s1.id}.json`), fichiers().join(', '))
const lu = JSON.parse(readFileSync(path.join(dossierSouvenirs, `${s1.id}.json`), 'utf8'))
verifier('fichier fidèle (texte, catégorie, source, dates)', lu.texte === s1.texte && lu.categorie === 'identite' && lu.source?.conversationId === 'c1' && lu.createdAt === s1.createdAt)
verifier('fichier en 600, dossier en 700', process.platform === 'win32' || (statSync(path.join(dossierSouvenirs, `${s1.id}.json`)).mode & 0o777) === 0o600 && (statSync(dossierSouvenirs).mode & 0o777) === 0o700)
const index1 = JSON.parse(readFileSync(path.join(DONNEES, 'index.json'), 'utf8'))
verifier('réglages de la mémoire copiés (memoireEnLigne coupé)', index1.reglages?.memoireActive === true && index1.reglages?.memoireEnLigne === false)

// Seul ce qui change repart ; suppression → corbeille + date dans l'index
const { [s2.id]: _retire, ...reste } = page1.souvenirs
page1 = { ...page1, souvenirs: reste }
sauvegarde1.sauvegarderServeur(page1)
await attendre(300)
const corbeille = readdirSync(path.join(DONNEES, 'corbeille'))
const index2 = JSON.parse(readFileSync(path.join(DONNEES, 'index.json'), 'utf8'))
verifier('supprimé : plus dans souvenirs/, gardé dans la corbeille (30 jours)', !fichiers().includes(`${s2.id}.json`) && corbeille.some((n) => n.startsWith(`souvenirs-${s2.id}-`)), corbeille.join(', '))
verifier('supprimé : date dans index.deletedSouvenirs', typeof index2.deletedSouvenirs?.[s2.id] === 'number')

// Page 2 (autre port, navigateur nettoyé) : elle avait encore une vieille copie de s2 → pas de résurrection
const sauvegarde2 = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'sauvegarde.ts')).href + '?page=2')
let page2 = { conversations: {}, order: [], projects: {}, souvenirs: { [s2.id]: s2 }, reglages: {} }
await sauvegarde2.demarrerSauvegarde({ lire: () => page2, appliquer: (p) => (page2 = { ...page2, ...p }) }, true)
await attendre(300)
verifier('page 2 : reprend le souvenir du disque', !!page2.souvenirs[s1.id] && page2.souvenirs[s1.id].texte === s1.texte)
verifier('page 2 : le souvenir supprimé ailleurs ne revient pas', !page2.souvenirs[s2.id] && !fichiers().includes(`${s2.id}.json`))
verifier('page 2 vide : reprend aussi les réglages de la mémoire', page2.reglages?.memoireActive === true && page2.reglages?.memoireEnLigne === false)

// Modification sur la page 2 (plus récente) → disque ; une page 3 la reçoit
const modifie = { ...page2.souvenirs[s1.id], texte: "Il s'appelle Arthur (Nixovel)", updatedAt: s1.updatedAt + 5000 }
page2 = { ...page2, souvenirs: { ...page2.souvenirs, [s1.id]: modifie } }
sauvegarde2.sauvegarderServeur(page2)
await attendre(300)
const sauvegarde3 = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'sauvegarde.ts')).href + '?page=3')
let page3 = { conversations: {}, order: [], projects: {}, souvenirs: { [s1.id]: s1 }, reglages: {} }
await sauvegarde3.demarrerSauvegarde({ lire: () => page3, appliquer: (p) => (page3 = { ...page3, ...p }) }, false)
verifier('fusion : la version la plus récente l’emporte', page3.souvenirs[s1.id]?.texte === "Il s'appelle Arthur (Nixovel)")
verifier('bloc identique après l’aller-retour disque (même mémoire, même texte)',
  m.blocMemoire(Object.values(page3.souvenirs), { outils: true }).texte === m.blocMemoire(Object.values(page2.souvenirs).filter((s) => s.id === s1.id), { outils: true }).texte)

await attendre(300) // derniers envois de la page 3
serveur.close()
rmSync(TMP, { recursive: true, force: true })

console.log(`\n${ok} vérifications réussies, ${echecs.length} échec${echecs.length > 1 ? 's' : ''}.`)
for (const e of echecs) console.log(`  ✗ ${e}`)
// Les pages simulées réessaient d'envoyer toutes les 5 s (comme dans Lumen) : on s'arrête ici
process.exit(echecs.length ? 1 : 0)
