// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Banc du code écrit par le modèle, avant / après « code fiable » (src/lib/verification.ts, agent/verif-code.ts) :
 * 12 demandes de code, chacune contrôlée automatiquement, avec le vrai modèle déjà chargé par le moteur de Lumen.
 *
 *  - 8 programmes Python avec tests unitaires, lancés dans le bac à sable de « Calculer » (agent/calcul.ts : ni réseau,
 *    ni fichiers de l'utilisateur, ni autre programme) : inventaire (dictionnaire global `stock` partagé par toutes les
 *    fonctions), bibliothèque, statistiques d'un CSV, panier, todo en ligne de commande, collecte asynchrone limitée,
 *    pendu, Dijkstra ;
 *  - 2 bots Discord (discord.py, discord.js) et un serveur Express : contrôle statique (sans réseau ni bibliothèque
 *    installée) + contrôles de structure, dont « la même variable partout » (le bot créé est celui qui reçoit les
 *    commandes et qui est lancé) ;
 *  - 1 module TypeScript : tsc sur le module et sur un fichier d'usage qui vérifie ses types.
 *
 * Un fichier est « sans erreur » s'il passe l'analyse statique (agent/verif-code.ts) ET ses tests ou contrôles.
 *
 * Conditions :
 *  - avant : ce que Lumen envoyait avant (temperature 0.7, top_p 0.9 ; pas de consigne de code ; réflexion d'après
 *    l'ancien classement, figé ci-dessous pour chaque demande) ;
 *  - apres : consigne de code dans les consignes système, réglages du code (0.6 / 0.95 / top_k 20), réflexion d'après
 *    le nouveau classement, puis vérification et correction automatique (2 tours au plus), comme src/chat.ts.
 *
 * Une requête à la fois, au moteur déjà chargé (API OpenAI de agent/strata.ts → moteur, port 8081 par défaut) : le banc
 * ne charge, ne décharge ni ne règle aucun modèle. S'il n'y a pas de moteur, il s'arrête.
 *
 *   node --import ./scripts/ts-ext.mjs scripts/banc-code.ts [--url http://127.0.0.1:8081] [--taches inventaire,pendu]
 *        [--conditions avant,apres] [--max-jetons 12000] [--sortie resultats.json]
 *   node --import ./scripts/ts-ext.mjs scripts/banc-code.ts --reponses DOSSIER     contrôle des tests sur des réponses
 *        écrites à l'avance (DOSSIER/<tache>.md), sans modèle
 */
import fs from 'node:fs'
import path from 'node:path'
import { _pourTests } from '../agent/calcul.ts'
import { verifierCode, type RapportVerif } from '../agent/verif-code.ts'
import { extractBlocks, fileFromComment, normCode, parseInfo } from '../src/lib/codeblocks.ts'
import { NOTE_POUSSEE, niveauReflexion, plusHaut, type NiveauReflexion } from '../src/lib/reflexion.ts'
import {
  appliquerCorrections, blocsAVerifier, CONSIGNE_CODE, demandeDeCode, echantillonnagePour, erreursDe, langageVerifiable, noteCorrection, texteErreur,
} from '../src/lib/verification.ts'

const arg = (k: string, d?: string) => {
  const i = process.argv.indexOf(k)
  return i >= 0 ? process.argv[i + 1] : d
}
const URL_MOTEUR = (arg('--url', 'http://127.0.0.1:8081') ?? '').replace(/\/$/, '')
const MAX_JETONS = Number(arg('--max-jetons', '12000'))
const REPONSES = arg('--reponses')
const SORTIE = arg('--sortie')
const CONDITIONS = (arg('--conditions', 'avant,apres') ?? '').split(',').filter(Boolean) as ('avant' | 'apres')[]
/** Réglages de Lumen avant ce changement (DEFAULT_SETTINGS de src/store.ts). */
const DEFAUTS = { temperature: 0.7, top_p: 0.9 }
const TOURS_CORRECTION = 2

// ---------- Les tâches ----------
type Tache = {
  id: string
  langage: 'python' | 'javascript' | 'typescript'
  fichier: string
  /** Niveau de réflexion que Lumen donnait à cette demande avant ce changement (ancien src/lib/reflexion.ts, ae8b458). */
  avant: NiveauReflexion
  demande: string
  /** Python : tests unitaires (le module est dans `mod`), chacun `test("nom", fonction)`. */
  tests?: string
  /** Contrôles de structure : [nom, motif ou fonction] sur le code. */
  controles?: [string, RegExp | ((code: string) => boolean)][]
  /** TypeScript : fichier d'usage vérifié par tsc avec le module. */
  usage?: string
}

/** Une seule variable pour l'objet créé par `creation` : c'est elle qui reçoit les décorateurs / appels listés. */
function memeVariable(creation: RegExp, usages: RegExp): (code: string) => boolean {
  return (code) => {
    const crees = [...code.matchAll(creation)].map((m) => m[1])
    if (crees.length !== 1) return false
    const utilises = [...code.matchAll(usages)].map((m) => m.slice(1).find(Boolean))
    return utilises.length > 0 && utilises.every((u) => u === crees[0])
  }
}

const TACHES: Tache[] = [
  {
    id: 'bot-discord-py', langage: 'python', fichier: 'bot.py', avant: 'moyenne',
    demande:
      "Crée un bot Discord avec discord.py : préfixe « ! », !ping répond « pong », !dire répète le texte qui suit, !de lance un dé (6 faces par défaut, ou le nombre donné : !de 20), " +
      "et un message dans la console à la connexion. Le jeton est dans la variable d'environnement DISCORD_TOKEN.",
    controles: [
      ['intention message_content', /message_content\s*=\s*True|Intents\.all\(\)/],
      ['commande ping', /def\s+ping\s*\(|name\s*=\s*["']ping["']/],
      ['commande dire', /def\s+dire\s*\(|name\s*=\s*["']dire["']/],
      ['commande de', /def\s+de\s*\(|name\s*=\s*["']de["']/],
      ['jeton DISCORD_TOKEN', /DISCORD_TOKEN/],
      ['même variable : créée, décorée, lancée', memeVariable(/^(\w+)\s*=\s*(?:commands\.Bot|discord\.Client|commands\.AutoShardedBot)\(/gm, /^\s*@(\w+)\.(?:command|event|listen|hybrid_command)\b|^\s*(\w+)\.run\(/gm)],
    ],
  },
  {
    id: 'bot-discord-js', langage: 'javascript', fichier: 'index.js', avant: 'moyenne',
    demande:
      "Crée un bot Discord avec discord.js v14 dans un seul fichier index.js (CommonJS, avec require) : il répond « pong » au message « !ping », répète le texte qui suit « !dire », " +
      'et écrit « Connecté en tant que <tag> » dans la console au démarrage. Le jeton vient de process.env.DISCORD_TOKEN.',
    controles: [
      ['intention MessageContent', /MessageContent/],
      ['évènement messageCreate', /messageCreate|Events\.MessageCreate/],
      ['!ping et !dire', (c) => c.includes('!ping') && c.includes('!dire')],
      ['jeton', /process\.env\.DISCORD_TOKEN/],
      ['même variable : créée, écoute, connectée', memeVariable(/(?:const|let|var)\s+(\w+)\s*=\s*new\s+(?:Discord\.)?Client\(/g, /\b(\w+)\.(?:on|once|login)\(/g)],
    ],
  },
  {
    id: 'inventaire', langage: 'python', fichier: 'inventaire.py', avant: 'poussee',
    demande:
      "Écris un module Python inventaire.py qui garde le stock dans un dictionnaire global nommé stock (nom du produit → quantité entière). Fonctions : ajouter(produit, quantite) ; " +
      'retirer(produit, quantite) qui lève ValueError si la quantité demandée dépasse le stock ; quantite(produit) qui rend 0 pour un produit inconnu ; ' +
      'produits_en_rupture() qui rend la liste triée des produits dont la quantité vaut 0 ; vider() qui remet le stock à zéro (dictionnaire vide). ' +
      'Toutes les fonctions utilisent ce même dictionnaire stock.',
    tests: `
def t1():
    mod.vider(); mod.ajouter("pomme", 5); mod.ajouter("pomme", 3)
    assert mod.quantite("pomme") == 8 and mod.stock["pomme"] == 8
def t2():
    mod.vider(); mod.ajouter("poire", 2); mod.retirer("poire", 2)
    assert mod.quantite("poire") == 0 and mod.produits_en_rupture() == ["poire"]
def t3():
    mod.vider(); mod.ajouter("kiwi", 1)
    try:
        mod.retirer("kiwi", 5)
    except ValueError:
        pass
    else:
        raise AssertionError("pas de ValueError")
    assert mod.quantite("kiwi") == 1
def t4():
    mod.vider()
    assert mod.quantite("inconnu") == 0 and mod.stock == {}
def t5():
    mod.vider(); mod.ajouter("b", 1); mod.ajouter("a", 1); mod.retirer("b", 1); mod.retirer("a", 1)
    assert mod.produits_en_rupture() == ["a", "b"]
for f in (t1, t2, t3, t4, t5):
    test(f.__name__, f)
`,
  },
  {
    id: 'bibliotheque', langage: 'python', fichier: 'bibliotheque.py', avant: 'poussee',
    demande:
      "Écris en Python une classe Bibliotheque : ajouter_livre(titre, auteur) ; emprunter(titre, lecteur) qui lève KeyError si le livre n'existe pas et ValueError s'il est déjà emprunté ; " +
      'rendre(titre) ; livres_disponibles() qui rend la liste triée des titres non empruntés ; emprunts_de(lecteur) qui rend la liste triée des titres empruntés par ce lecteur. ' +
      'Donne le fichier bibliotheque.py.',
    tests: `
def t1():
    b = mod.Bibliotheque(); b.ajouter_livre("Dune", "Herbert"); b.ajouter_livre("Candide", "Voltaire")
    assert b.livres_disponibles() == ["Candide", "Dune"]
def t2():
    b = mod.Bibliotheque(); b.ajouter_livre("Dune", "Herbert"); b.ajouter_livre("Candide", "Voltaire"); b.emprunter("Dune", "léa")
    assert b.livres_disponibles() == ["Candide"] and b.emprunts_de("léa") == ["Dune"] and b.emprunts_de("max") == []
def t3():
    b = mod.Bibliotheque(); b.ajouter_livre("Dune", "Herbert"); b.emprunter("Dune", "léa")
    for appel, attendue in ((lambda: b.emprunter("Dune", "max"), ValueError), (lambda: b.emprunter("Zadig", "max"), KeyError)):
        try:
            appel()
        except attendue:
            pass
        else:
            raise AssertionError(attendue.__name__ + " attendue")
def t4():
    b = mod.Bibliotheque(); b.ajouter_livre("Dune", "Herbert"); b.emprunter("Dune", "léa"); b.rendre("Dune")
    assert b.livres_disponibles() == ["Dune"] and b.emprunts_de("léa") == []
    b.emprunter("Dune", "max")
    assert b.emprunts_de("max") == ["Dune"]
for f in (t1, t2, t3, t4):
    test(f.__name__, f)
`,
  },
  {
    id: 'stats-csv', langage: 'python', fichier: 'stats.py', avant: 'poussee',
    demande:
      "Écris une fonction Python statistiques(chemin_csv, colonne) qui lit un fichier CSV (première ligne = en-têtes, séparateur virgule) et rend un dictionnaire avec les clés " +
      "'min', 'max', 'moyenne' et 'mediane' des valeurs numériques de la colonne donnée. Les cellules vides sont ignorées ; si la colonne n'existe pas, lève KeyError. " +
      'Bibliothèque standard seulement. Fichier stats.py.',
    tests: `
with open("donnees.csv", "w", encoding="utf-8") as f:
    f.write("nom,age,score\\na,30,12.5\\nb,,7\\nc,40,\\nd,20,3\\n")
def proche(a, b):
    return abs(float(a) - float(b)) < 1e-9
def t1():
    r = mod.statistiques("donnees.csv", "age")
    assert proche(r["min"], 20) and proche(r["max"], 40) and proche(r["moyenne"], 30) and proche(r["mediane"], 30), r
def t2():
    r = mod.statistiques("donnees.csv", "score")
    assert proche(r["min"], 3) and proche(r["max"], 12.5) and proche(r["moyenne"], 7.5) and proche(r["mediane"], 7), r
def t3():
    try:
        mod.statistiques("donnees.csv", "taille")
    except KeyError:
        pass
    else:
        raise AssertionError("pas de KeyError")
for f in (t1, t2, t3):
    test(f.__name__, f)
`,
  },
  {
    id: 'panier', langage: 'python', fichier: 'panier.py', avant: 'poussee',
    demande:
      "Écris panier.py : une dataclass Article (nom, prix_unitaire, quantite=1) et une classe Panier avec : ajouter(article) (si un article du même nom est déjà là, les quantités " +
      "s'additionnent), retirer(nom) (KeyError si absent), total_ht(), total_ttc(taux=0.2), appliquer_code(code) où « PROMO10 » donne 10 % de remise et « PROMO20 » 20 % " +
      'sur les totaux (un seul code actif : le dernier appliqué ; ValueError si le code est inconnu), et resume() qui rend une chaîne avec une ligne par article puis le total TTC. ' +
      'Les totaux sont arrondis à 2 décimales.',
    tests: `
def proche(a, b):
    return abs(a - b) < 0.011
def panier():
    p = mod.Panier()
    p.ajouter(mod.Article("stylo", 1.5, 2)); p.ajouter(mod.Article("stylo", 1.5, 1)); p.ajouter(mod.Article("cahier", 3.0))
    return p
def t1():
    p = panier()
    assert proche(p.total_ht(), 7.5) and proche(p.total_ttc(), 9.0), (p.total_ht(), p.total_ttc())
def t2():
    p = panier(); p.appliquer_code("PROMO10")
    assert proche(p.total_ht(), 6.75) and proche(p.total_ttc(), 8.1), (p.total_ht(), p.total_ttc())
    p.appliquer_code("PROMO20")
    assert proche(p.total_ht(), 6.0), p.total_ht()
def t3():
    p = panier()
    for appel, attendue in ((lambda: p.appliquer_code("NOEL"), ValueError), (lambda: p.retirer("gomme"), KeyError)):
        try:
            appel()
        except attendue:
            pass
        else:
            raise AssertionError(attendue.__name__ + " attendue")
    p.retirer("stylo")
    assert proche(p.total_ht(), 3.0), p.total_ht()
def t4():
    r = panier().resume()
    assert isinstance(r, str) and "cahier" in r and "stylo" in r and len(r.strip().splitlines()) >= 3
for f in (t1, t2, t3, t4):
    test(f.__name__, f)
`,
  },
  {
    id: 'todo-cli', langage: 'python', fichier: 'todo.py', avant: 'poussee',
    demande:
      'Écris un script Python todo.py en ligne de commande (argparse) avec les sous-commandes ajouter <texte>, lister, terminer <id> et supprimer <id>. Les tâches sont gardées ' +
      "dans un fichier JSON dont le chemin est donné par l'option globale --fichier, placée avant la sous-commande (taches.json par défaut). Chaque tâche a un id entier (1, 2, 3… " +
      "sans jamais réutiliser l'id d'une tâche supprimée), un texte et un état fait / pas fait. lister affiche une ligne par tâche avec son id, [x] ou [ ] et le texte. " +
      "Mets la logique dans une fonction main(argv=None) qui rend 0 si tout va bien et 1 si l'id n'existe pas.",
    tests: `
import contextlib, io, os
F = "t.json"
def lancer(*a):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        try:
            code = mod.main(["--fichier", F, *a])
        except SystemExit as e:
            code = e.code
    return (0 if code is None else code), tampon.getvalue()
def t1():
    if os.path.exists(F):
        os.remove(F)
    assert lancer("ajouter", "acheter du pain")[0] == 0 and lancer("ajouter", "appeler Marc")[0] == 0
    c, o = lancer("lister")
    assert c == 0 and "acheter du pain" in o and "appeler Marc" in o and "[ ]" in o, o
def t2():
    assert lancer("terminer", "1")[0] == 0
    o = lancer("lister")[1]
    assert "[x]" in [l for l in o.splitlines() if "pain" in l][0], o
def t3():
    assert lancer("supprimer", "1")[0] == 0
    lancer("ajouter", "nouvelle")
    o = lancer("lister")[1]
    assert "pain" not in o, o
    ligne = [l for l in o.splitlines() if "nouvelle" in l][0]
    assert "3" in ligne and "1" not in ligne.replace("nouvelle", ""), ligne
def t4():
    assert lancer("terminer", "99")[0] == 1
for f in (t1, t2, t3, t4):
    test(f.__name__, f)
`,
  },
  {
    id: 'collecte-async', langage: 'python', fichier: 'collecte.py', avant: 'moyenne',
    demande:
      "Écris une fonction asynchrone Python recuperer_tous(urls, recuperer, limite=3) qui appelle la coroutine recuperer(url) pour chaque URL en parallèle, avec au plus limite " +
      "appels en même temps (asyncio.Semaphore), et rend un dictionnaire url → résultat dans l'ordre des URL ; si recuperer lève une exception pour une URL, sa valeur est None. " +
      'Fichier collecte.py.',
    tests: `
import asyncio
def t1():
    etat = {"actifs": 0, "maxi": 0}
    async def rec(u):
        etat["actifs"] += 1
        etat["maxi"] = max(etat["maxi"], etat["actifs"])
        await asyncio.sleep(0.02)
        etat["actifs"] -= 1
        if u == "x":
            raise RuntimeError("boum")
        return u.upper()
    r = asyncio.run(mod.recuperer_tous(["a", "b", "x", "c", "d", "e"], rec, limite=2))
    assert r == {"a": "A", "b": "B", "x": None, "c": "C", "d": "D", "e": "E"}, r
    assert list(r) == ["a", "b", "x", "c", "d", "e"], list(r)
    assert etat["maxi"] == 2, etat
def t2():
    async def rec(u):
        return len(u)
    assert asyncio.run(mod.recuperer_tous([], rec)) == {}
    assert asyncio.run(mod.recuperer_tous(["abc"], rec)) == {"abc": 3}
for f in (t1, t2):
    test(f.__name__, f)
`,
  },
  {
    id: 'utils-ts', langage: 'typescript', fichier: 'utils.ts', avant: 'moyenne',
    demande:
      'Écris un module TypeScript utils.ts qui exporte : une interface Utilisateur { id: number; nom: string; email?: string } ; une fonction ' +
      'grouperPar<T, K extends string | number>(liste: T[], cle: (t: T) => K): Record<K, T[]> ; une fonction debounce typée qui garde les types des arguments de la fonction reçue ; ' +
      'une classe Cache<V> avec get(cle: string), set(cle: string, valeur: V) et has(cle: string), et une durée de vie en millisecondes passée au constructeur ; ' +
      'et une fonction trouverParEmail(utilisateurs: Utilisateur[], email: string): Utilisateur | undefined.',
    usage: `import { grouperPar, debounce, Cache, trouverParEmail, type Utilisateur } from './utils'
const us: Utilisateur[] = [{ id: 1, nom: 'a' }, { id: 2, nom: 'b', email: 'b@x.fr' }]
const g: Record<string, Utilisateur[]> = grouperPar(us, (u) => u.nom)
const d = debounce((n: number, s: string) => { console.log(n + s.length) }, 50)
d(1, 'a')
// @ts-expect-error : debounce garde les types des arguments
d('a', 1)
const c = new Cache<number>(1000)
c.set('k', 1)
const v: number | undefined = c.get('k')
const h: boolean = c.has('k')
const t: Utilisateur | undefined = trouverParEmail(us, 'b@x.fr')
console.log(g, v, h, t)
`,
    controles: [['exports', (c) => ['Utilisateur', 'grouperPar', 'debounce', 'Cache', 'trouverParEmail'].every((n) => new RegExp(`export\\s+(?:interface|type|function|const|class|async function)\\s+${n}\\b`).test(c))]],
  },
  {
    id: 'express-api', langage: 'javascript', fichier: 'server.js', avant: 'poussee',
    demande:
      "Écris un serveur Express (server.js, CommonJS) qui sert une API REST de notes gardées en mémoire : GET /notes (la liste), POST /notes (corps JSON { titre, contenu } ; " +
      '400 si titre manquant ; rend la note créée avec un id), GET /notes/:id (404 si absente), DELETE /notes/:id (204, ou 404 si absente). Le port vient de process.env.PORT ' +
      '(3000 par défaut).',
    controles: [
      ['express.json()', /express\.json\(\)/],
      ['routes', (c) => /\.get\(\s*['"`]\/notes['"`]/.test(c) && /\.post\(\s*['"`]\/notes['"`]/.test(c) && /\.get\(\s*['"`]\/notes\/:id['"`]/.test(c) && /\.delete\(\s*['"`]\/notes\/:id['"`]/.test(c)],
      ['codes 400, 404, 204', (c) => /400/.test(c) && /404/.test(c) && /204/.test(c)],
      ['port', /process\.env\.PORT/],
      ['même variable : créée, routes, écoute', memeVariable(/(?:const|let|var)\s+(\w+)\s*=\s*express\(\)/g, /\b(\w+)\.(?:get|post|delete|put|use|listen)\(/g)],
    ],
  },
  {
    id: 'pendu', langage: 'python', fichier: 'pendu.py', avant: 'moyenne',
    demande:
      "Écris pendu.py avec une classe Pendu(mot, essais_max=6) : proposer(lettre) rend True si la lettre est dans le mot et False sinon (une mauvaise lettre coûte un essai ; " +
      "une lettre déjà proposée ne coûte rien et rend le même résultat) ; propriétés masque (le mot avec « _ » à la place des lettres pas encore trouvées, lettres séparées par une espace), " +
      'essais_restants, gagne et perdu. Les comparaisons ignorent la casse et les accents (é, è, ê → e).',
    tests: `
def t1():
    p = mod.Pendu("chat")
    assert p.proposer("a") is True and p.masque == "_ _ a _", p.masque
    assert p.proposer("C") is True and p.masque == "c _ a _", p.masque
def t2():
    p = mod.Pendu("chat")
    assert p.proposer("z") is False and p.essais_restants == 5
    assert p.proposer("z") is False and p.essais_restants == 5
def t3():
    p = mod.Pendu("café")
    for l in "cafe":
        assert p.proposer(l) is True, l
    assert p.gagne and not p.perdu
def t4():
    p = mod.Pendu("chat", essais_max=2)
    p.proposer("x"); p.proposer("y")
    assert p.perdu and not p.gagne and p.essais_restants == 0
for f in (t1, t2, t3, t4):
    test(f.__name__, f)
`,
  },
  {
    id: 'dijkstra', langage: 'python', fichier: 'graphe.py', avant: 'poussee',
    demande:
      "Écris une fonction Python plus_court_chemin(graphe, depart, arrivee) : graphe est un dictionnaire {sommet: {voisin: poids}} (poids positifs, graphe orienté). " +
      "Elle rend un tuple (distance, chemin), le chemin étant la liste des sommets de depart à arrivee ; si arrivee est inaccessible, elle rend (float('inf'), []). " +
      "Utilise l'algorithme de Dijkstra avec heapq. Fichier graphe.py.",
    tests: `
G = {"A": {"B": 1, "C": 4}, "B": {"C": 2, "D": 5}, "C": {"D": 1}, "D": {}, "E": {"A": 1}}
def t1():
    assert mod.plus_court_chemin(G, "A", "D") == (4, ["A", "B", "C", "D"]), mod.plus_court_chemin(G, "A", "D")
def t2():
    d, c = mod.plus_court_chemin(G, "A", "A")
    assert d == 0 and c == ["A"], (d, c)
def t3():
    assert mod.plus_court_chemin(G, "D", "A") == (float("inf"), [])
def t4():
    assert mod.plus_court_chemin({"X": {"Y": 2}}, "X", "Y") == (2, ["X", "Y"])
for f in (t1, t2, t3, t4):
    test(f.__name__, f)
`,
  },
]

// ---------- Le moteur ----------
type Message = { role: 'system' | 'user' | 'assistant'; content: string }
type Reponse = { contenu: string; reflexion: string; jetons: number; secondes: number; fin: string }

let MODELE = ''

async function demander(messages: Message[], o: { think: boolean; temperature: number; top_p: number; top_k?: number }): Promise<Reponse> {
  const debut = performance.now()
  const res = await fetch(`${URL_MOTEUR}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: MODELE,
      messages,
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: MAX_JETONS,
      temperature: o.temperature,
      top_p: o.top_p,
      ...(o.top_k !== undefined ? { top_k: o.top_k } : {}),
      // Comme Lumen (agent/strata.ts) : réflexion « medium » pour Qwen3.8, ou coupée
      chat_template_kwargs: o.think ? { enable_thinking: true, reasoning_effort: 'medium' } : { enable_thinking: false },
    }),
    signal: AbortSignal.timeout(60 * 60_000),
  })
  if (!res.ok || !res.body) throw new Error(`moteur : ${res.status} ${await res.text().catch(() => '')}`)
  let contenu = ''
  let reflexion = ''
  let jetons = 0
  let fin = ''
  let reste = ''
  const dec = new TextDecoder()
  for await (const morceau of res.body as unknown as AsyncIterable<Uint8Array>) {
    reste += dec.decode(morceau, { stream: true })
    const lignes = reste.split('\n')
    reste = lignes.pop() ?? ''
    for (const l of lignes) {
      if (!l.startsWith('data: ') || l === 'data: [DONE]') continue
      const j = JSON.parse(l.slice(6)) as { choices?: { delta?: { content?: string; reasoning_content?: string }; finish_reason?: string | null }[]; usage?: { completion_tokens?: number } }
      const delta = j.choices?.[0]?.delta
      contenu += delta?.content ?? ''
      reflexion += delta?.reasoning_content ?? ''
      if (j.choices?.[0]?.finish_reason) fin = j.choices[0].finish_reason
      if (j.usage?.completion_tokens) jetons = j.usage.completion_tokens
    }
  }
  return { contenu, reflexion, jetons, secondes: (performance.now() - debut) / 1000, fin }
}

// ---------- Évaluation ----------
/** Le fichier évalué : le bloc du bon langage qui porte le nom demandé, sinon le plus long. */
function fichierDe(md: string, t: Tache): string | null {
  const blocs = extractBlocks(md)
    .filter((b) => b.complete && b.code.trim())
    .map((b) => {
      const { lang, filename } = parseInfo(b.info)
      const code = normCode(b.code)
      const nom = filename ?? fileFromComment(code) ?? ''
      return { code, nom, langage: langageVerifiable(lang, nom) }
    })
    .filter((b) => b.langage === t.langage)
  if (!blocs.length) return null
  return (blocs.find((b) => b.nom.split('/').pop() === t.fichier) ?? blocs.sort((a, b) => b.code.length - a.code.length)[0]).code
}

const PROGRAMME_TESTS = (code: string, tests: string) => `
import base64, json, sys, types
SOURCE = base64.b64decode("${Buffer.from(code, 'utf8').toString('base64')}").decode("utf-8")
mod = types.ModuleType("solution")
mod.__file__ = "solution.py"
sys.modules["solution"] = mod
resultats = []
def test(nom, f):
    try:
        f()
        resultats.append([nom, True, ""])
    except BaseException as e:
        resultats.append([nom, False, (type(e).__name__ + ": " + str(e))[:300]])
try:
    exec(compile(SOURCE, "solution.py", "exec"), mod.__dict__)
except BaseException as e:
    print("IMPORT " + json.dumps((type(e).__name__ + ": " + str(e))[:300]))
    raise SystemExit(0)
${tests}
print("RESULTATS " + json.dumps(resultats))
`

type Evaluation = { sansErreur: boolean; statique: string[]; tests: { nom: string; ok: boolean; detail: string }[] }

async function evaluer(md: string, t: Tache): Promise<Evaluation> {
  const code = fichierDe(md, t)
  if (!code) return { sansErreur: false, statique: ['aucun bloc de code du bon langage'], tests: [] }
  const fichiers = [{ nom: t.fichier, langage: t.langage, code }, ...(t.usage ? [{ nom: 'usage.ts', langage: 'typescript', code: t.usage }] : [])]
  const r = await verifierCode(fichiers)
  const statique = erreursDe(r).map(texteErreur)
  const tests: Evaluation['tests'] = []
  for (const [nom, c] of t.controles ?? []) {
    const ok = typeof c === 'function' ? c(code) : c.test(code)
    tests.push({ nom, ok, detail: ok ? '' : 'contrôle de structure non satisfait' })
  }
  if (t.tests) {
    const x = await _pourTests(PROGRAMME_TESTS(code, t.tests), { delaiS: 30 })
    const imp = x.stdout.match(/^IMPORT (.*)$/m)
    const res = x.stdout.match(/^RESULTATS (.*)$/m)
    if (imp) tests.push({ nom: 'import du module', ok: false, detail: JSON.parse(imp[1]) })
    else if (res) for (const [nom, ok, detail] of JSON.parse(res[1]) as [string, boolean, string][]) tests.push({ nom, ok, detail })
    else tests.push({ nom: 'tests', ok: false, detail: (x.stderr || x.stdout || `arrêt : ${x.arret}`).trim().split('\n').slice(-3).join(' | ').slice(0, 300) })
  }
  return { sansErreur: !statique.length && tests.every((x) => x.ok), statique, tests }
}

// ---------- Une tâche, une condition ----------
type Resultat = {
  tache: string
  condition: 'avant' | 'apres'
  niveau: NiveauReflexion
  reglages: { temperature: number; top_p: number; top_k?: number }
  secondes: number
  jetons: number
  corrections: number
  erreursTrouvees: number
  fin: string
  evaluation: Evaluation
  reponse: string
}

async function lancerTache(t: Tache, condition: 'avant' | 'apres'): Promise<Resultat> {
  const apres = condition === 'apres'
  const code = demandeDeCode(t.demande)
  const niveau: NiveauReflexion = apres ? plusHaut(niveauReflexion(t.demande).niveau, code ? 'moyenne' : 'aucune') : t.avant
  const reglages = apres ? echantillonnagePour(DEFAUTS, DEFAUTS, code) : { ...DEFAUTS }
  const messages: Message[] = [
    ...(apres ? [{ role: 'system' as const, content: CONSIGNE_CODE }] : []),
    { role: 'user', content: niveau === 'poussee' ? `${t.demande}\n\n${NOTE_POUSSEE}` : t.demande },
  ]
  let secondes = 0
  let jetons = 0
  let contenu: string
  let fin = ''
  if (REPONSES) contenu = fs.readFileSync(path.join(REPONSES, `${t.id}${apres ? '' : '.avant'}.md`), 'utf8')
  else {
    const r = await demander(messages, { think: niveau !== 'aucune', ...reglages })
    ;({ contenu, secondes, jetons, fin } = r)
  }
  let corrections = 0
  let erreursTrouvees = 0
  if (apres) {
    // Comme src/chat.ts (verifierReponse) : vérifier, renvoyer les erreurs, remplacer les blocs fautifs ; 2 tours au plus
    let blocs = blocsAVerifier(contenu)
    let rapport: RapportVerif | null = blocs.length ? await verifierCode(blocs) : null
    erreursTrouvees = erreursDe(rapport).length
    while (rapport && erreursDe(rapport).length && corrections < TOURS_CORRECTION && !REPONSES) {
      const fautifs = blocs.filter((_, i) => erreursDe(rapport).some((e) => e.position === i))
      const note = noteCorrection(rapport, blocs)
      const r = await demander([...messages, { role: 'assistant', content: contenu }, { role: 'user', content: note }], { think: false, ...reglages })
      secondes += r.secondes
      jetons += r.jetons
      const c = appliquerCorrections(contenu, fautifs, r.contenu)
      if (!c.remplaces) break
      corrections++
      contenu = c.contenu
      blocs = blocsAVerifier(contenu)
      rapport = await verifierCode(blocs)
    }
  }
  const evaluation = await evaluer(contenu, t)
  return { tache: t.id, condition, niveau, reglages, secondes, jetons, corrections, erreursTrouvees, fin, evaluation, reponse: contenu }
}

// ---------- Programme ----------
const choisies = arg('--taches')?.split(',') ?? TACHES.map((t) => t.id)
const taches = TACHES.filter((t) => choisies.includes(t.id))
if (!REPONSES) {
  const r = await fetch(`${URL_MOTEUR}/v1/models`, { signal: AbortSignal.timeout(5000) }).catch(() => null)
  if (!r?.ok) {
    console.error(`Pas de moteur sur ${URL_MOTEUR} : le banc ne lance ni ne charge aucun modèle. Chargez Flash-Next dans Lumen, puis relancez.`)
    process.exit(2)
  }
  MODELE = ((await r.json()) as { data?: { id: string }[] }).data?.[0]?.id ?? ''
  console.log(`Moteur : ${URL_MOTEUR} — ${MODELE}`)
}

const anciens: Resultat[] = SORTIE && fs.existsSync(SORTIE) ? (JSON.parse(fs.readFileSync(SORTIE, 'utf8')) as Resultat[]) : []
const resultats: Resultat[] = [...anciens]
for (const t of taches) {
  for (const condition of CONDITIONS) {
    if (anciens.some((r) => r.tache === t.id && r.condition === condition)) continue // déjà mesuré (reprise)
    process.stdout.write(`${t.id.padEnd(16)} ${condition.padEnd(6)} … `)
    const r = await lancerTache(t, condition)
    resultats.push(r)
    if (SORTIE) fs.writeFileSync(SORTIE, JSON.stringify(resultats, null, 1))
    const echecs = [...r.evaluation.statique, ...r.evaluation.tests.filter((x) => !x.ok).map((x) => `${x.nom} : ${x.detail}`)]
    console.log(
      `${r.evaluation.sansErreur ? 'SANS ERREUR' : 'ERREURS    '} ${r.secondes.toFixed(0).padStart(4)} s ${String(r.jetons).padStart(6)} jetons` +
        ` · réflexion ${r.niveau}${r.corrections ? ` · ${r.corrections} correction(s) (${r.erreursTrouvees} erreur(s) trouvée(s))` : ''}${r.fin === 'length' ? ' · COUPÉE (max-jetons)' : ''}` +
        (echecs.length ? `\n${echecs.map((e) => `      - ${e}`).join('\n')}` : ''),
    )
  }
}

console.log('\nRésumé')
for (const condition of CONDITIONS) {
  const rs = resultats.filter((r) => r.condition === condition && taches.some((t) => t.id === r.tache))
  if (!rs.length) continue
  const ok = rs.filter((r) => r.evaluation.sansErreur).length
  const stat = rs.filter((r) => !r.evaluation.statique.length).length
  const tests = rs.filter((r) => r.evaluation.tests.every((x) => x.ok)).length
  const moy = rs.reduce((s, r) => s + r.secondes, 0) / rs.length
  const med = [...rs].map((r) => r.secondes).sort((a, b) => a - b)[Math.floor(rs.length / 2)]
  console.log(
    `  ${condition.padEnd(6)} : ${ok}/${rs.length} fichiers sans erreur (${Math.round((100 * ok) / rs.length)} %) · analyse statique ${stat}/${rs.length} · ` +
      `tests et contrôles ${tests}/${rs.length} · ${moy.toFixed(0)} s par tâche en moyenne (médiane ${med.toFixed(0)} s)` +
      ` · corrections ${rs.reduce((s, r) => s + r.corrections, 0)}`,
  )
}
