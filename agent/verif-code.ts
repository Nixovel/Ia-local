// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vérification du code écrit par le modèle, AVANT de le rendre à l'utilisateur : analyse STATIQUE seulement, le code
 * n'est jamais exécuté. Appelée par le pont (POST /agent/verifier) pour les blocs de code d'une réponse (src/chat.ts
 * renvoie les erreurs au modèle, deux tours au plus) et pour les fichiers écrits par l'agent (write_file).
 *
 *  - Python : compile() (syntaxe, « await » hors d'une fonction async, « return » hors d'une fonction…), puis une analyse
 *    des portées maison sur l'AST (pyflakes et ruff ne sont pas fournis avec Lumen) : noms non définis (le « bot » écrit
 *    au lieu de « client »), imports manquants (« os » utilisé sans « import os »), nom utilisé avant sa définition au
 *    niveau du module, mauvais nombre d'arguments pour une fonction ou une classe du fichier, fonction définie deux fois
 *    (deux @bot.command « ping », deux routes « index »), trous laissés dans le fichier (« # ... reste du code »).
 *    Cette analyse tourne dans le bac à sable de « Calculer » (agent/calcul.ts : ni réseau, ni fichiers, ni autre
 *    programme) : le code du modèle n'y est qu'une chaîne lue par ast.parse.
 *  - JavaScript et TypeScript : le compilateur TypeScript du projet (node_modules/typescript, tsc natif), allowJs et
 *    checkJs, messages en français. Les modules absents (discord.js, express… non installés ici) ne comptent pas. En JS,
 *    seules les erreurs sûres sont gardées (syntaxe, nom introuvable, redéclaration, const réaffectée, import local
 *    absent) : pas les erreurs de types, trop souvent fausses sans annotations (élément du DOM, objet construit peu à peu).
 *    Sans TypeScript : « node --check » (syntaxe seule) pour le JavaScript.
 *  - JSON : JSON.parse (commentaires permis pour tsconfig.json, jsconfig.json, .vscode/*.json).
 *  - Shell : « bash -n » (ou « zsh -n ») : lecture seule de la syntaxe.
 *
 * Testé par scripts/test-verification.mjs.
 */
import { spawn } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { executerAnalyse } from './calcul'

export type Gravite = 'erreur' | 'avertissement'
export type DiagnosticCode = { ligne: number; colonne?: number; message: string; gravite: Gravite; code?: string; aide?: string }
export type LangageVerifie = 'python' | 'javascript' | 'typescript' | 'json' | 'bash' | 'zsh'
/** `complet` (vrai par défaut) : un fichier entier ; faux : un extrait, dont seule la syntaxe est vérifiée. */
export type FichierAVerifier = { nom: string; langage: string; code: string; complet?: boolean }
export type ResultatFichier = {
  nom: string
  langage: string
  /** Faux si aucun outil n'a pu le lire (langage non pris en charge, Python ou TypeScript absents). */
  verifie: boolean
  outil?: string
  raison?: string
  diagnostics: DiagnosticCode[]
  /** Python : noms définis au niveau du module (aide le modèle à reprendre le bon nom). */
  nomsModule?: string[]
}
export type RapportVerif = { fichiers: ResultatFichier[]; ms: number }

const MAX_FICHIERS = 12
const MAX_CODE = 300_000
const MAX_DIAGS = 40

/** Langage vérifiable d'après l'étiquette du bloc (```py) ou l'extension du fichier. */
export function langageVerifie(langage: string, nom = ''): LangageVerifie | null {
  const l = langage.trim().toLowerCase()
  const ext = nom.toLowerCase().match(/\.([a-z0-9]+)$/)?.[1] ?? ''
  if (['python', 'py', 'python3', 'py3'].includes(l) || ext === 'py' || ext === 'pyw') return 'python'
  if (['typescript', 'ts', 'tsx', 'mts', 'cts'].includes(l) || ['ts', 'tsx', 'mts', 'cts'].includes(ext)) return 'typescript'
  if (['javascript', 'js', 'jsx', 'mjs', 'cjs', 'node', 'nodejs'].includes(l) || ['js', 'jsx', 'mjs', 'cjs'].includes(ext)) return 'javascript'
  if (['json', 'jsonc'].includes(l) || ext === 'json') return 'json'
  if (l === 'zsh' || ext === 'zsh') return 'zsh'
  if (['bash', 'sh', 'shell'].includes(l) || ext === 'sh' || ext === 'bash') return 'bash'
  return null
}

// ---------- Python : l'analyseur (programme de Lumen, exécuté dans le bac à sable de « Calculer ») ----------
const ANALYSEUR_PY = String.raw`
import ast, builtins, difflib, json, re, sys, warnings

warnings.simplefilter("ignore")
sys.setrecursionlimit(4000)

BUILTINS = set(dir(builtins)) | {
    "__file__", "__name__", "__doc__", "__builtins__", "__spec__", "__loader__", "__package__", "__path__",
    "__annotations__", "__dict__", "__cached__", "__debug__", "__class__", "__annotate__", "__qualname__", "__module__",
    "exit", "quit", "copyright", "credits", "license", "help", "WindowsError",
}
COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
TRY = tuple(t for t in (getattr(ast, "Try", None), getattr(ast, "TryStar", None)) if t)
MATCH = getattr(ast, "Match", None)
TYPE_ALIAS = getattr(ast, "TypeAlias", None)
STDLIB = set(getattr(sys, "stdlib_module_names", ())) or {
    "os", "sys", "re", "json", "math", "time", "datetime", "random", "asyncio", "pathlib", "subprocess", "typing",
    "collections", "itertools", "functools", "logging", "argparse", "shutil", "string", "statistics", "sqlite3",
    "csv", "threading", "socket", "hashlib", "uuid", "dataclasses", "enum", "io", "tempfile", "unittest", "copy",
}

TRADUCTIONS = [
    (r"^invalid syntax\. Perhaps you forgot a comma\?$", "syntaxe invalide (virgule oubliée ?)"),
    (r"^invalid syntax\. Maybe you meant '==' or ':=' instead of '='\?$", "syntaxe invalide (« == » ou « := » au lieu de « = » ?)"),
    (r"^invalid syntax$", "syntaxe invalide"),
    (r"^expected ':'$", "« : » attendu"),
    (r"^expected an indented block(.*)$", "bloc indenté attendu\\1"),
    (r"^unexpected indent$", "indentation inattendue"),
    (r"^unindent does not match any outer indentation level$", "désindentation qui ne correspond à aucun niveau"),
    (r"^inconsistent use of tabs and spaces in indentation$", "tabulations et espaces mélangés dans l'indentation"),
    (r"^'(.+)' was never closed$", "« \\1 » ouvert mais jamais refermé"),
    (r"^unmatched '(.+)'$", "« \\1 » fermant sans ouvrant"),
    (r"^closing parenthesis '(.+)' does not match opening parenthesis '(.+)'(.*)$", "« \\1 » ne correspond pas à « \\2 »\\3"),
    (r"^unterminated string literal(.*)$", "chaîne non terminée\\1"),
    (r"^unterminated triple-quoted string literal(.*)$", "chaîne triple non terminée\\1"),
    (r"^'await' outside async function$", "« await » hors d'une fonction async (ajoute « async » à la fonction)"),
    (r"^'await' outside function$", "« await » hors d'une fonction"),
    (r"^'return' outside function$", "« return » hors d'une fonction"),
    (r"^'yield' outside function$", "« yield » hors d'une fonction"),
    (r"^'break' outside loop$", "« break » hors d'une boucle"),
    (r"^'continue' not properly in loop$", "« continue » hors d'une boucle"),
    (r"^'async with' outside async function$", "« async with » hors d'une fonction async"),
    (r"^'async for' outside async function$", "« async for » hors d'une fonction async"),
    (r"^asynchronous comprehension outside of an asynchronous function$", "compréhension async hors d'une fonction async"),
    (r"^cannot assign to (.+)$", "affectation impossible à \\1"),
    (r"^positional argument follows keyword argument$", "argument positionnel après un argument nommé"),
    (r"^non-default argument follows default argument$", "paramètre sans valeur par défaut après un paramètre qui en a une"),
    (r"^parameter without a default follows parameter with a default$", "paramètre sans valeur par défaut après un paramètre qui en a une"),
    (r"^f-string: (.*)$", "f-string : \\1"),
]


def traduire(msg):
    for motif, fr in TRADUCTIONS:
        if re.match(motif, msg):
            return re.sub(motif, fr, msg)
    return msg


# Trou laissé dans un fichier : commentaire qui COMMENCE par « … » ou par une formule de remplissage (« # reste du code
# inchangé », « // ... existing code ... », « # ton code ici ») ; pas un commentaire qui en contient seulement un mot
PLACEHOLDER = re.compile(
    r"^\s*(?:#|//|/\*|<!--)\s*[\[(]?\s*(?:\.\.\.|…)"
    r"|^\s*(?:#|//|/\*|<!--)\s*[\[(]?\s*(?:(?:le |la |the )?(?:reste|suite|rest) (?:du|de|of)(?: the)? (?:code|fichier|file|script|programme)"
    r"|(?:le )?(?:code|reste) (?:inchang|identique|unchanged)|(?:même code|meme code|code identique|same (?:code )?as) "
    r"|code (?:pr[ée]c[ée]dent|existant)|existing code|(?:ton|votre|your) code (?:ici|here)|(?:à|a) (?:compl[ée]ter|impl[ée]menter)"
    r"|implement (?:this|here|me)\b|(?:ins[eè]re|ajoute|insert|add) (?:ici |here )?(?:ton |ta |votre |your |the )?(?:code|logique|logic))",
    re.I,
)


class Portee:
    def __init__(self, genre, parent, tous, ordonne=False):
        self.genre, self.parent, self.tous, self.ordonne = genre, parent, tous, ordonne
        self.lies = set()
        self.globaux = set()
        self.etoile = False


def lier_dans(res, nom, ligne):
    if nom not in res or ligne < res[nom]:
        res[nom] = ligne


def liaisons(noeuds):
    """Noms liés directement dans une portée (sans entrer dans les portées imbriquées), déclarations global, import *."""
    res, glob, etoile = {}, set(), False
    pile = list(noeuds)
    while pile:
        n = pile.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            lier_dans(res, n.name, n.lineno)
            continue
        if isinstance(n, ast.Lambda):
            continue
        if isinstance(n, COMPS):
            for sub in ast.walk(n):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    lier_dans(res, sub.target.id, sub.lineno)
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            lier_dans(res, n.id, n.lineno)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if a.name == "*":
                    etoile = True
                else:
                    lier_dans(res, a.asname or a.name.split(".")[0], n.lineno)
        elif isinstance(n, ast.Global):
            glob.update(n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            lier_dans(res, n.name, n.lineno)
        elif MATCH and isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            lier_dans(res, n.name, n.lineno)
        elif MATCH and isinstance(n, ast.MatchMapping) and n.rest:
            lier_dans(res, n.rest, n.lineno)
        pile.extend(ast.iter_child_nodes(n))
    return res, glob, etoile


def params_de(args):
    noms = [x.arg for x in args.posonlyargs + args.args + args.kwonlyargs]
    if args.vararg:
        noms.append(args.vararg.arg)
    if args.kwarg:
        noms.append(args.kwarg.arg)
    return noms


def noms_type_params(n):
    return [t.name for t in getattr(n, "type_params", None) or []]


def deco_nom(d):
    if isinstance(d, ast.Call):
        d = d.func
    if isinstance(d, ast.Name):
        return d.id
    if isinstance(d, ast.Attribute):
        return d.attr
    return ""


class Analyse:
    def __init__(self, arbre, source):
        self.arbre, self.source = arbre, source
        self.diags = []
        self.differes = []
        self.annotations = []
        self.vus = set()
        self.tous_noms = set()
        for n in ast.walk(arbre):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                self.tous_noms.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.tous_noms.add(n.name)
            elif isinstance(n, ast.arg):
                self.tous_noms.add(n.arg)
            elif isinstance(n, ast.alias) and n.name != "*":
                self.tous_noms.add(n.asname or n.name.split(".")[0])
        # exec(), globals()[…] = … : noms créés à l'exécution, on ne juge pas les noms absents
        self.dynamique = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "exec" for n in ast.walk(arbre)
        ) or any(
            isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id in ("globals", "vars", "locals")
            for n in ast.walk(arbre)
        )

    def diag(self, noeud, message, code, aide=None, gravite="erreur"):
        ligne = getattr(noeud, "lineno", 1) or 1
        cle = (ligne, code, message)
        if cle in self.vus:
            return
        self.vus.add(cle)
        d = {"ligne": ligne, "colonne": (getattr(noeud, "col_offset", 0) or 0) + 1, "message": message, "gravite": gravite, "code": code}
        if aide:
            d["aide"] = aide
        self.diags.append(d)

    # ---------- module
    def lancer(self):
        tous, _, etoile = liaisons(self.arbre.body)
        for n in ast.walk(self.arbre):
            if isinstance(n, ast.Global):
                for nom in n.names:
                    lier_dans(tous, nom, n.lineno)
        m = Portee("module", None, tous, ordonne=True)
        m.etoile = etoile or self.dynamique
        self.mod = m
        self.signatures = self.signatures_module()
        self.doublons(self.arbre.body, "module")
        for s in self.arbre.body:
            self.instr(s, m, frozenset())
        while self.differes:
            noeud, parent = self.differes.pop(0)
            self.fonction(noeud, parent)
        for expr, p in self.annotations:
            self.expr(expr, p, frozenset(), differe=True)

    def signatures_module(self):
        """Fonctions et classes du module appelables sans ambiguïté : un seul nom lié, pas de décorateur."""
        compte = {}
        defs = {}
        # liaisons au niveau du module, en comptant chaque liaison
        pile = list(self.arbre.body)
        while pile:
            n = pile.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                compte[n.name] = compte.get(n.name, 0) + 1
                defs[n.name] = n
                continue
            if isinstance(n, (ast.Lambda,) + COMPS):
                continue
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                compte[n.id] = compte.get(n.id, 0) + 1
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    nom = a.asname or a.name.split(".")[0]
                    compte[nom] = compte.get(nom, 0) + 1
            pile.extend(ast.iter_child_nodes(n))
        for n in ast.walk(self.arbre):
            if isinstance(n, ast.Global):
                for nom in n.names:
                    compte[nom] = compte.get(nom, 0) + 1
        sigs = {}
        for nom, d in defs.items():
            if compte.get(nom) != 1 or d.decorator_list:
                continue
            if isinstance(d, ast.ClassDef):
                if d.keywords or any(not (isinstance(b, ast.Name) and b.id == "object") for b in d.bases):
                    continue
                corps = {x.name: x for x in d.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))}
                init = corps.get("__init__")
                if not init or "__new__" in corps or init.decorator_list or not (init.args.posonlyargs + init.args.args):
                    continue
                sigs[nom] = (init.args, 1, "classe")
            else:
                sigs[nom] = (d.args, 0, "fonction")
        return sigs

    def doublons(self, corps, ou):
        """Deux définitions du même nom au même niveau : la seconde remplace la première (commande, route, évènement…)."""
        vus = {}
        for s in corps:
            if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            decos = [deco_nom(d) for d in s.decorator_list]
            if any(d in ("overload", "setter", "getter", "deleter", "property", "register", "singledispatch", "singledispatchmethod") for d in decos):
                continue
            if s.name in vus:
                genre = "classe" if isinstance(s, ast.ClassDef) else ("méthode" if ou == "classe" else "fonction")
                self.diag(s, f"{genre} « {s.name} » définie deux fois (lignes {vus[s.name]} et {s.lineno}) : la seconde remplace la première", "double-definition",
                          "fusionne-les ou renomme l'une des deux")
            else:
                vus[s.name] = s.lineno

    # ---------- résolution
    def trouver(self, nom, p, doux, differe=False):
        """None si le nom est connu ; ("avant", ligne) s'il n'est lié que plus loin ; "absent" sinon. Rend aussi la portée."""
        premier, immediat = True, not differe
        while p is not None:
            if p.genre == "classe" and not premier:
                p = p.parent
                continue
            if p.etoile:
                return None, p
            if p.genre == "fonction" and nom in p.globaux:
                p, premier, immediat = self.mod, False, False
                continue
            if p.genre == "classe":
                if nom in (p.lies if immediat else p.tous):
                    return None, p
            elif p.genre == "module":
                if nom in p.lies or nom in doux or (not immediat and nom in p.tous):
                    return None, p
                if nom in BUILTINS:
                    return None, None
                if nom in p.tous:
                    return ("avant", p.tous[nom]), p
                return "absent", None
            elif nom in p.tous:
                return None, p
            if p.genre == "fonction":
                immediat = False
            p, premier = p.parent, False
        return (None, None) if nom in BUILTINS else ("absent", None)

    def nom(self, nom, noeud, p, doux, differe=False):
        r, ou = self.trouver(nom, p, doux, differe)
        if r == "absent":
            if nom in BUILTINS or self.dynamique:
                return None
            proches = difflib.get_close_matches(nom, sorted((self.tous_noms | BUILTINS) - {nom}), n=1, cutoff=0.75)
            aide = None
            if proches:
                aide = f"veux-tu dire « {proches[0]} » ?"
            elif nom in STDLIB:
                aide = f"« import {nom} » manquant ?"
            self.diag(noeud, f"« {nom} » n'est pas défini", "nom-non-defini", aide)
        elif isinstance(r, tuple):
            self.diag(noeud, f"« {nom} » est utilisé avant d'être défini (ligne {r[1]})", "avant-definition",
                      "déplace la définition plus haut, ou l'utilisation plus bas")
        return ou

    def lier(self, p, nom):
        if p.ordonne:
            p.lies.add(nom)

    # ---------- instructions
    def instr(self, s, p, doux):
        T = type(s)
        if T in (ast.FunctionDef, ast.AsyncFunctionDef):
            for d in s.decorator_list:
                self.expr(d, p, doux)
            a = s.args
            for d in a.defaults + [x for x in a.kw_defaults if x is not None]:
                self.expr(d, p, doux)
            # Paramètres de type (def f[T](…)) : visibles dans les annotations
            pa = Portee("fonction", p, {t: s.lineno for t in noms_type_params(s)}) if noms_type_params(s) else p
            for x in a.posonlyargs + a.args + a.kwonlyargs + [v for v in (a.vararg, a.kwarg) if v]:
                if x.annotation is not None:
                    self.annotations.append((x.annotation, pa))
            if s.returns is not None:
                self.annotations.append((s.returns, pa))
            self.differes.append((s, p))
            self.lier(p, s.name)
        elif T is ast.ClassDef:
            for d in s.decorator_list:
                self.expr(d, p, doux)
            pb = Portee("fonction", p, {t: s.lineno for t in noms_type_params(s)}) if noms_type_params(s) else p
            for d in s.bases + [k.value for k in s.keywords]:
                self.expr(d, pb, doux)
            tous, _, etoile = liaisons(s.body)
            for t in noms_type_params(s):
                tous[t] = s.lineno
            c = Portee("classe", p, tous, ordonne=True)
            c.etoile = etoile
            for t in noms_type_params(s):
                c.lies.add(t)
            self.doublons(s.body, "classe")
            for x in s.body:
                self.instr(x, c, frozenset())
            self.lier(p, s.name)
        elif T in (ast.For, ast.AsyncFor):
            self.expr(s.iter, p, doux)
            d2 = doux | frozenset(liaisons([s])[0]) if p.ordonne else doux
            self.cible(s.target, p, d2)
            for x in s.body + s.orelse:
                self.instr(x, p, d2)
        elif T is ast.While:
            d2 = doux | frozenset(liaisons([s])[0]) if p.ordonne else doux
            self.expr(s.test, p, d2)
            for x in s.body + s.orelse:
                self.instr(x, p, d2)
        elif T is ast.If:
            self.expr(s.test, p, doux)
            for x in s.body + s.orelse:
                self.instr(x, p, doux)
        elif T in (ast.With, ast.AsyncWith):
            for it in s.items:
                self.expr(it.context_expr, p, doux)
                if it.optional_vars is not None:
                    self.cible(it.optional_vars, p, doux)
            for x in s.body:
                self.instr(x, p, doux)
        elif TRY and isinstance(s, TRY):
            for x in s.body:
                self.instr(x, p, doux)
            for h in s.handlers:
                if h.type is not None:
                    self.expr(h.type, p, doux)
                if h.name:
                    self.lier(p, h.name)
                for x in h.body:
                    self.instr(x, p, doux)
            for x in s.orelse + s.finalbody:
                self.instr(x, p, doux)
        elif MATCH and T is MATCH:
            self.expr(s.subject, p, doux)
            for c in s.cases:
                self.motif(c.pattern, p, doux)
                if c.guard is not None:
                    self.expr(c.guard, p, doux)
                for x in c.body:
                    self.instr(x, p, doux)
        elif T in (ast.Import, ast.ImportFrom):
            for a in s.names:
                if a.name != "*":
                    self.lier(p, a.asname or a.name.split(".")[0])
        elif T is ast.AugAssign:
            self.expr(s.value, p, doux)
            if isinstance(s.target, ast.Name):
                self.nom(s.target.id, s.target, p, doux)
            self.cible(s.target, p, doux)
        elif T is ast.AnnAssign:
            if s.value is not None:
                self.expr(s.value, p, doux)
            self.annotations.append((s.annotation, p))
            self.cible(s.target, p, doux)
        elif T is ast.Assign:
            self.expr(s.value, p, doux)
            for t in s.targets:
                self.cible(t, p, doux)
        elif TYPE_ALIAS and T is TYPE_ALIAS:
            self.lier(p, s.name.id)
            self.annotations.append((s.value, p))
        elif T in (ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue):
            pass
        elif T is ast.Delete:
            for t in s.targets:
                if isinstance(t, ast.Name):
                    self.nom(t.id, t, p, doux)
                else:
                    self.expr(t, p, doux)
        else:
            for e in ast.iter_child_nodes(s):
                self.expr(e, p, doux)

    def motif(self, m, p, doux):
        for n in ast.walk(m):
            if isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
                self.lier(p, n.name)
            elif isinstance(n, ast.MatchMapping) and n.rest:
                self.lier(p, n.rest)
            elif isinstance(n, ast.expr):
                self.expr(n, p, doux)

    def cible(self, t, p, doux):
        if isinstance(t, ast.Name):
            self.lier(p, t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                self.cible(e, p, doux)
        elif isinstance(t, ast.Starred):
            self.cible(t.value, p, doux)
        else:
            self.expr(t, p, doux)

    # ---------- expressions
    def expr(self, e, p, doux, differe=False):
        if e is None or not isinstance(e, ast.AST):
            return
        T = type(e)
        if T is ast.Name:
            if isinstance(e.ctx, ast.Load):
                self.nom(e.id, e, p, doux, differe)
            else:
                self.lier(p, e.id)
            return
        if T is ast.Constant:
            return
        if T is ast.NamedExpr:
            self.expr(e.value, p, doux, differe)
            q = p
            while q.genre == "comp":
                q = q.parent
            self.lier(q, e.target.id)
            return
        if T is ast.Lambda:
            a = e.args
            for d in a.defaults + [x for x in a.kw_defaults if x is not None]:
                self.expr(d, p, doux, differe)
            self.differes.append((e, p))
            return
        if T in COMPS:
            self.comprehension(e, p, doux, differe)
            return
        if T is ast.Call:
            ou = None
            if isinstance(e.func, ast.Name):
                if isinstance(e.func.ctx, ast.Load):
                    ou = self.nom(e.func.id, e.func, p, doux, differe)
                if ou is self.mod and e.func.id in self.signatures:
                    self.arite(e, e.func.id)
            else:
                self.expr(e.func, p, doux, differe)
            for x in e.args:
                self.expr(x, p, doux, differe)
            for k in e.keywords:
                self.expr(k.value, p, doux, differe)
            return
        for enfant in ast.iter_child_nodes(e):
            self.expr(enfant, p, doux, differe)

    def comprehension(self, e, p, doux, differe):
        gens = e.generators
        self.expr(gens[0].iter, p, doux, differe)
        tous = {}
        for g in gens:
            for n in ast.walk(g.target):
                if isinstance(n, ast.Name):
                    lier_dans(tous, n.id, getattr(n, "lineno", 0))
        c = Portee("comp", p, tous)
        for i, g in enumerate(gens):
            if i:
                self.expr(g.iter, c, doux, differe)
            self.cible(g.target, c, doux)
            for cond in g.ifs:
                self.expr(cond, c, doux, differe)
        if isinstance(e, ast.DictComp):
            self.expr(e.key, c, doux, differe)
            self.expr(e.value, c, doux, differe)
        else:
            self.expr(e.elt, c, doux, differe)

    # ---------- fonctions (examinées après le module : leur corps s'exécute plus tard)
    def fonction(self, n, parent):
        corps = [n.body] if isinstance(n, ast.Lambda) else n.body
        tous, glob, etoile = liaisons(corps)
        for x in params_de(n.args):
            tous.setdefault(x, n.lineno)
        for t in noms_type_params(n):
            tous.setdefault(t, n.lineno)
        f = Portee("fonction", parent, tous)
        f.globaux, f.etoile = glob, etoile
        if isinstance(n, ast.Lambda):
            self.expr(n.body, f, frozenset())
        else:
            for s in corps:
                self.instr(s, f, frozenset())

    # ---------- nombre d'arguments
    def arite(self, appel, nom):
        args, saute, genre = self.signatures[nom]
        if any(isinstance(x, ast.Starred) for x in appel.args) or any(k.arg is None for k in appel.keywords):
            return
        pos = (args.posonlyargs + args.args)[saute:]
        nb_def = len(args.defaults)
        requis = pos[: max(0, len(pos) - nb_def)]
        donnes = len(appel.args)
        nommes = {k.arg for k in appel.keywords}
        quoi = f"« {nom}() »" if genre == "fonction" else f"« {nom}(…) » (son __init__)"
        attendus = ", ".join(x.arg for x in pos) or "aucun"
        if args.vararg is None and donnes > len(pos):
            self.diag(appel, f"{quoi} reçoit {donnes} argument{'s' if donnes > 1 else ''} positionnel{'s' if donnes > 1 else ''}, elle en accepte {len(pos)} ({attendus})", "arguments")
            return
        manquants = [x.arg for x in requis[donnes:] if x.arg not in nommes]
        manquants += [x.arg for x, d in zip(args.kwonlyargs, args.kw_defaults) if d is None and x.arg not in nommes]
        if manquants:
            self.diag(appel, f"{quoi} : argument{'s' if len(manquants) > 1 else ''} manquant{'s' if len(manquants) > 1 else ''} : {', '.join(manquants)}", "arguments")
        if args.kwarg is None:
            seuls_pos = {x.arg for x in args.posonlyargs}
            permis = ({x.arg for x in pos} - seuls_pos) | {x.arg for x in args.kwonlyargs}
            inconnus = sorted(nommes - permis)
            if inconnus:
                self.diag(appel, f"{quoi} n'a pas de paramètre {', '.join('« %s »' % i for i in inconnus)} (paramètres : {attendus})", "arguments")


def placeholders(source, diags):
    for i, l in enumerate(source.splitlines(), 1):
        if PLACEHOLDER.search(l):
            diags.append({"ligne": i, "colonne": 1, "message": f"fichier incomplet : « {l.strip()[:60]} » laisse un trou", "gravite": "erreur",
                          "code": "incomplet", "aide": "écris le code en entier, sans « … »"})


def analyser(nom, source, complet):
    diags = []
    try:
        # Extrait : sa syntaxe seule (ast.parse accepte « await » ou « return » hors d'une fonction, normaux dans un morceau)
        if complet:
            compile(source, nom, "exec", dont_inherit=True)
        arbre = ast.parse(source, nom)
    except SyntaxError as e:
        msg = traduire(str(e.msg))
        diags.append({"ligne": e.lineno or 1, "colonne": e.offset or 1, "message": f"erreur de syntaxe : {msg}", "gravite": "erreur", "code": "syntaxe",
                      **({"extrait": e.text.strip()[:120]} if e.text else {})})
        return diags
    except (ValueError, RecursionError, MemoryError) as e:
        return [{"ligne": 1, "colonne": 1, "message": f"analyse impossible : {type(e).__name__}", "gravite": "avertissement", "code": "analyse"}]
    if not complet:
        return diags
    a = Analyse(arbre, source)
    try:
        a.lancer()
    except RecursionError:
        a.diags.append({"ligne": 1, "colonne": 1, "message": "analyse des noms impossible (code trop imbriqué)", "gravite": "avertissement", "code": "analyse"})
    diags.extend(a.diags)
    placeholders(source, diags)
    noms = sorted(a.mod.tous.items(), key=lambda kv: kv[1]) if hasattr(a, "mod") else []
    contexte = [n for n, _ in noms if not n.startswith("__")][:20]
    diags.sort(key=lambda d: (d["ligne"], d["colonne"]))
    return diags, contexte


def principal(fichiers):
    sortie = []
    for f in fichiers:
        r = analyser(f["nom"], f["code"], f.get("complet", True))
        diags, contexte = r if isinstance(r, tuple) else (r, [])
        sortie.append({"nom": f["nom"], "diagnostics": diags[:40], "noms_module": contexte})
    return sortie
`

/** Python : une seule exécution de l'analyseur pour tous les fichiers. */
async function verifierPython(fichiers: FichierAVerifier[]): Promise<ResultatFichier[]> {
  const entree = Buffer.from(JSON.stringify(fichiers.map((f) => ({ nom: f.nom, code: f.code, complet: f.complet !== false }))), 'utf8').toString('base64')
  const programme = `import base64, json\nFICHIERS = json.loads(base64.b64decode("${entree}").decode("utf-8"))\n${ANALYSEUR_PY}\nprint(json.dumps(principal(FICHIERS), ensure_ascii=False))\n`
  const r = await executerAnalyse(programme, 20)
  const ligne = r.stdout.trim().split('\n').pop() ?? ''
  let lus: { nom: string; diagnostics: DiagnosticCode[]; noms_module?: string[] }[] | null = null
  try {
    lus = r.ok ? JSON.parse(ligne) : null
  } catch {
    lus = null
  }
  if (!lus) {
    const raison = r.python ? `analyse Python impossible (${(r.stderr || r.stdout).trim().split('\n').pop()?.slice(0, 200) ?? 'erreur inconnue'})` : r.stderr
    return fichiers.map((f) => ({ nom: f.nom, langage: 'python', verifie: false, raison, diagnostics: [] }))
  }
  return fichiers.map((f, i) => ({
    nom: f.nom,
    langage: 'python',
    verifie: true,
    outil: `Python ${r.python} (compile + analyse des noms)`,
    diagnostics: (lus![i]?.diagnostics ?? []).slice(0, MAX_DIAGS),
    nomsModule: lus![i]?.noms_module ?? [],
  }))
}

// ---------- JavaScript / TypeScript : le compilateur TypeScript du projet ----------
/** Trous laissés dans un fichier JS/TS (même règle que l'analyseur Python : « // ... », « // reste du code inchangé »). */
const TROU_JS = new RegExp(
  String.raw`^\s*(?://|/\*|\{/\*)\s*[\[(]?\s*(?:\.\.\.|…)` +
    String.raw`|^\s*(?://|/\*|\{/\*)\s*[\[(]?\s*(?:(?:le |la |the )?(?:reste|suite|rest) (?:du|de|of)(?: the)? (?:code|fichier|file|script|programme)` +
    String.raw`|(?:le )?(?:code|reste) (?:inchang|identique|unchanged)|(?:même code|meme code|code identique|same (?:code )?as) ` +
    String.raw`|code (?:pr[ée]c[ée]dent|existant)|existing code|(?:ton|votre|your) code (?:ici|here)|(?:à|a) (?:compl[ée]ter|impl[ée]menter)` +
    String.raw`|implement (?:this|here|me)\b|(?:ins[eè]re|ajoute|insert|add) (?:ici |here )?(?:ton |ta |votre |your |the )?(?:code|logique|logic))`,
  'i',
)

function trousJs(code: string): DiagnosticCode[] {
  const out: DiagnosticCode[] = []
  code.split('\n').forEach((l, i) => {
    if (TROU_JS.test(l))
      out.push({ ligne: i + 1, colonne: 1, gravite: 'erreur', code: 'incomplet', message: `fichier incomplet : « ${l.trim().slice(0, 60)} » laisse un trou`, aide: 'écris le code en entier, sans « … »' })
  })
  return out
}

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const TSC = path.join(RACINE, 'node_modules', 'typescript', 'bin', 'tsc')
const TYPES = path.join(RACINE, 'node_modules', '@types')

/** JavaScript : erreurs sûres seulement (les erreurs de types sans annotations sont trop souvent fausses). */
const GARDER_JS = new Set([2304, 2552, 2448, 2451, 2300, 2588, 2630, 18004, 2662, 2663, 2305, 2614, 2306, 2349, 2351])
/** Modules absents (non installés ici), réglages du compilateur, types de Node ou de tests absents : jamais une faute du code. */
const IGNORER = new Set([2307, 2792, 2882, 7016, 2580, 2582, 2591, 2593, 2688, 2875, 7026, 2503, 2686, 2347, 1259, 1479, 1375, 1378, 1343, 2354, 6133, 6192, 6196, 6198, 5097])

type DiagTs = { fichier: string; ligne: number; colonne: number; code: number; message: string }

function lireTsc(sortie: string): DiagTs[] {
  const out: DiagTs[] = []
  for (const l of sortie.split('\n')) {
    const m = l.match(/^(.+?)\((\d+),(\d+)\): (?:error|erreur) TS(\d+): (.*)$/)
    if (m) out.push({ fichier: m[1], ligne: Number(m[2]), colonne: Number(m[3]), code: Number(m[4]), message: m[5].trim() })
    else if (out.length && /^\s+\S/.test(l)) out[out.length - 1].message += ` ${l.trim()}`
  }
  return out
}

function executer(cmd: string, args: string[], o: { cwd?: string; delaiMs: number; entree?: string }): Promise<{ code: number | null; sortie: string }> {
  return new Promise((resolve) => {
    const env: NodeJS.ProcessEnv = { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: os.tmpdir(), LANG: 'C.UTF-8', NO_COLOR: '1' }
    if (process.platform === 'win32') for (const k of ['SystemRoot', 'SYSTEMROOT', 'windir', 'COMSPEC', 'PATHEXT', 'TEMP', 'TMP']) if (process.env[k]) env[k] = process.env[k]
    const enfant = spawn(cmd, args, { cwd: o.cwd, env, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true })
    let sortie = ''
    const garder = (d: Buffer) => {
      if (sortie.length < 400_000) sortie += d.toString('utf8')
    }
    enfant.stdout.on('data', garder)
    enfant.stderr.on('data', garder)
    const minuteur = setTimeout(() => enfant.kill('SIGKILL'), o.delaiMs)
    enfant.on('error', (e) => {
      clearTimeout(minuteur)
      resolve({ code: -1, sortie: String(e) })
    })
    enfant.on('close', (code) => {
      clearTimeout(minuteur)
      resolve({ code, sortie })
    })
    enfant.stdin.end(o.entree ?? '')
  })
}

/** Nom de fichier sûr dans le dossier temporaire (chemin relatif, sans « .. ») : les imports relatifs entre fichiers marchent. */
function nomSur(nom: string, ext: string, pris: Set<string>): string {
  let rel = nom.replace(/\\/g, '/').split('/').filter((s) => s && s !== '.' && s !== '..').map((s) => s.replace(/[^\w.@-]/g, '_')).join('/')
  if (!rel) rel = 'extrait'
  if (!/\.(?:[cm]?[jt]sx?)$/i.test(rel)) rel += ext
  let final = rel
  for (let i = 2; pris.has(final.toLowerCase()); i++) final = rel.replace(/(\.[^.]+)$/, `-${i}$1`)
  pris.add(final.toLowerCase())
  return final
}

/** JSX dans un bloc sans extension : balise ouvrante puis fermante (« <div> … </div> », « <App /> »). */
const AIR_JSX = /<([A-Za-z][\w.]*)(?:\s[^<>]*)?>[\s\S]*<\/\1>|<[A-Z][\w.]*(?:\s[^<>]*)?\/>/

function extensionJsTs(f: FichierAVerifier, lang: 'javascript' | 'typescript'): string {
  const ext = f.nom.toLowerCase().match(/\.([cm]?[jt]sx?)$/)?.[1]
  if (ext) return `.${ext}`
  const l = f.langage.toLowerCase()
  if (l === 'tsx' || l === 'jsx') return `.${l}`
  const jsx = AIR_JSX.test(f.code)
  return lang === 'typescript' ? (jsx ? '.tsx' : '.ts') : jsx ? '.jsx' : '.js'
}

async function verifierJsTs(fichiers: (FichierAVerifier & { lang: 'javascript' | 'typescript' })[]): Promise<ResultatFichier[]> {
  const sansOutil = (raison: string) => fichiers.map((f) => ({ nom: f.nom, langage: f.lang, verifie: false, raison, diagnostics: [] }))
  if (!existsSync(TSC)) return verifierNodeCheck(fichiers, sansOutil)
  const dossier = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'lumen-verif-'))
  try {
    const pris = new Set<string>()
    const noms = fichiers.map((f) => nomSur(f.nom, extensionJsTs(f, f.lang), pris))
    for (const [i, f] of fichiers.entries()) {
      const p = path.join(dossier, noms[i])
      await fs.mkdir(path.dirname(p), { recursive: true })
      await fs.writeFile(p, f.code, 'utf8')
    }
    const nodeTypes = existsSync(path.join(TYPES, 'node'))
    const config = {
      compilerOptions: {
        allowJs: true, checkJs: true, noEmit: true, strict: false, noImplicitAny: false, skipLibCheck: true,
        target: 'ES2022', module: 'preserve', moduleResolution: 'bundler', lib: ['ES2023', 'DOM', 'DOM.Iterable'],
        jsx: 'react-jsx', esModuleInterop: true, allowImportingTsExtensions: true, resolveJsonModule: true,
        types: nodeTypes ? ['node'] : [], ...(existsSync(TYPES) ? { typeRoots: [TYPES] } : {}),
      },
      files: noms,
    }
    await fs.writeFile(path.join(dossier, 'tsconfig.json'), JSON.stringify(config), 'utf8')
    const r = await executer(process.execPath, [TSC, '-p', 'tsconfig.json', '--pretty', 'false', '--locale', 'fr'], { cwd: dossier, delaiMs: 30_000 })
    const diags = lireTsc(r.sortie)
    if (r.code !== 0 && !diags.length) return sansOutil(`TypeScript n'a pas pu lire le code (${r.sortie.trim().split('\n')[0]?.slice(0, 200) ?? `code ${r.code}`})`)
    return fichiers.map((f, i) => {
      const a = noms[i].replace(/\\/g, '/')
      const js = f.lang === 'javascript'
      const propres = diags
        .filter((d) => d.fichier.replace(/\\/g, '/') === a && !IGNORER.has(d.code))
        .filter((d) => !js || d.code < 2000 || (d.code >= 8000 && d.code < 9000) || GARDER_JS.has(d.code))
        // Extrait (pas un fichier entier) : sa syntaxe seulement
        .filter((d) => f.complet !== false || d.code < 2000)
      return {
        nom: f.nom,
        langage: f.lang,
        verifie: true,
        outil: `TypeScript ${js ? '(JavaScript vérifié : checkJs)' : ''}`.trim(),
        diagnostics: [
          ...propres.map((d) => ({ ligne: d.ligne, colonne: d.colonne, gravite: 'erreur' as const, code: `TS${d.code}`, message: d.message })),
          ...(f.complet !== false ? trousJs(f.code) : []),
        ]
          .sort((x, y) => x.ligne - y.ligne)
          .slice(0, MAX_DIAGS),
      }
    })
  } finally {
    await fs.rm(dossier, { recursive: true, force: true }).catch(() => {})
  }
}

/** Sans TypeScript : syntaxe du JavaScript par « node --check » (lit sans exécuter) ; le TypeScript n'est pas vérifié. */
async function verifierNodeCheck(fichiers: (FichierAVerifier & { lang: 'javascript' | 'typescript' })[], sansOutil: (r: string) => ResultatFichier[]): Promise<ResultatFichier[]> {
  const out: ResultatFichier[] = []
  for (const [i, f] of fichiers.entries()) {
    if (f.lang !== 'javascript') {
      out.push(sansOutil('TypeScript absent (node_modules/typescript)')[i])
      continue
    }
    const dossier = await fs.mkdtemp(path.join(os.tmpdir(), 'lumen-verif-'))
    try {
      const ext = /\.cjs$/i.test(f.nom) ? '.cjs' : /^\s*(?:import|export)\s/m.test(f.code) ? '.mjs' : '.js'
      const p = path.join(dossier, `code${ext}`)
      await fs.writeFile(p, f.code, 'utf8')
      const r = await executer(process.execPath, ['--check', p], { delaiMs: 15_000 })
      const ligne = Number(r.sortie.match(/code\.[cm]?js:(\d+)/)?.[1]) || 1
      const message = r.sortie.split('\n').find((l) => /SyntaxError/.test(l))?.trim() ?? r.sortie.trim().split('\n')[0] ?? ''
      out.push({
        nom: f.nom, langage: 'javascript', verifie: true, outil: 'node --check (syntaxe seule)',
        diagnostics: r.code === 0 ? [] : [{ ligne, gravite: 'erreur', code: 'syntaxe', message }],
      })
    } finally {
      await fs.rm(dossier, { recursive: true, force: true }).catch(() => {})
    }
  }
  return out
}

// ---------- JSON ----------
/** Retire les commentaires (de ligne et de bloc) hors des chaînes, en gardant les retours à la ligne (numéros de ligne justes). */
function sansCommentaires(s: string): string {
  let out = ''
  let chaine = false
  for (let i = 0; i < s.length; i++) {
    const c = s[i]
    if (chaine) {
      out += c
      if (c === '\\') out += s[++i] ?? ''
      else if (c === '"') chaine = false
    } else if (c === '"') {
      chaine = true
      out += c
    } else if (c === '/' && s[i + 1] === '/') {
      while (i < s.length && s[i] !== '\n') i++
      out += '\n'
    } else if (c === '/' && s[i + 1] === '*') {
      i += 2
      while (i < s.length && !(s[i] === '*' && s[i + 1] === '/')) out += s[i++] === '\n' ? '\n' : ''
      i++
    } else out += c
  }
  return out
}

function verifierJson(f: FichierAVerifier): ResultatFichier {
  const avecCommentaires = /(?:^|\/)(?:tsconfig[\w.-]*|jsconfig|\.vscode\/[\w.-]+|devcontainer)\.json$/i.test(f.nom) || f.langage.toLowerCase() === 'jsonc'
  const texte = avecCommentaires ? sansCommentaires(f.code).replace(/,(\s*[}\]])/g, '$1') : f.code
  const base: ResultatFichier = { nom: f.nom, langage: 'json', verifie: true, outil: 'JSON.parse', diagnostics: [] }
  try {
    JSON.parse(texte)
    return base
  } catch {
    const { pos, attendu } = erreurJson(texte)
    const ligne = texte.slice(0, pos).split('\n').length
    const vu = pos >= texte.length ? 'fin du texte' : `« ${texte[pos]} »`
    return { ...base, diagnostics: [{ ligne, gravite: 'erreur', code: 'json', message: `JSON invalide : ${vu} inattendu (attendu : ${attendu})` }] }
  }
}

/** Position de la première erreur d'un JSON (JSON.parse ne la donne pas toujours) : petit analyseur qui s'arrête dessus. */
function erreurJson(t: string): { pos: number; attendu: string } {
  let i = 0
  class Arret {
    attendu: string
    constructor(attendu: string) {
      this.attendu = attendu
    }
  }
  const blancs = () => {
    while (i < t.length && ' \t\r\n'.includes(t[i])) i++
  }
  const valeur = (): void => {
    blancs()
    const c = t[i]
    if (c === '{') {
      i++
      blancs()
      if (t[i] === '}') return void i++
      for (;;) {
        blancs()
        if (t[i] !== '"') throw new Arret('une clé entre guillemets')
        chaine()
        blancs()
        if (t[i] !== ':') throw new Arret('« : »')
        i++
        valeur()
        blancs()
        if (t[i] === ',') i++
        else if (t[i] === '}') return void i++
        else throw new Arret('« , » ou « } »')
      }
    }
    if (c === '[') {
      i++
      blancs()
      if (t[i] === ']') return void i++
      for (;;) {
        valeur()
        blancs()
        if (t[i] === ',') i++
        else if (t[i] === ']') return void i++
        else throw new Arret('« , » ou « ] »')
      }
    }
    if (c === '"') return chaine()
    const m = t.slice(i).match(/^(?:-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)/)
    if (!m) throw new Arret('une valeur')
    i += m[0].length
  }
  const chaine = () => {
    i++
    while (i < t.length && t[i] !== '"') {
      if (t[i] === '\n') throw new Arret('« " » (fin de chaîne)')
      i += t[i] === '\\' ? 2 : 1
    }
    if (i >= t.length) throw new Arret('« " » (fin de chaîne)')
    i++
  }
  try {
    valeur()
    blancs()
    return i < t.length ? { pos: i, attendu: 'la fin du texte' } : { pos: t.length, attendu: 'une valeur' }
  } catch (e) {
    return { pos: i, attendu: e instanceof Arret ? e.attendu : 'une valeur' }
  }
}

// ---------- Shell ----------
async function verifierShell(f: FichierAVerifier, shell: 'bash' | 'zsh'): Promise<ResultatFichier> {
  const exe = shell === 'zsh' ? '/bin/zsh' : existsSync('/bin/bash') ? '/bin/bash' : 'bash'
  if (process.platform === 'win32' || (exe.startsWith('/') && !existsSync(exe))) return { nom: f.nom, langage: shell, verifie: false, raison: `${shell} absent`, diagnostics: [] }
  // Lecture de la syntaxe seulement (-n) : rien n'est exécuté ; le code arrive par l'entrée standard
  const r = await executer(exe, ['-n'], { delaiMs: 10_000, entree: f.code })
  const diagnostics: DiagnosticCode[] = []
  for (const l of r.sortie.split('\n')) {
    const m = l.match(/(?:line |:)(\d+):\s*(.*)$/)
    if (m && m[2].trim()) diagnostics.push({ ligne: Number(m[1]), gravite: 'erreur', code: 'syntaxe', message: `erreur de syntaxe : ${m[2].trim()}` })
  }
  if (r.code !== 0 && !diagnostics.length) diagnostics.push({ ligne: 1, gravite: 'erreur', code: 'syntaxe', message: r.sortie.trim().slice(0, 200) || `${shell} -n a échoué` })
  return { nom: f.nom, langage: shell, verifie: true, outil: `${shell} -n`, diagnostics: diagnostics.slice(0, MAX_DIAGS) }
}

// ---------- Pièges connus des bibliothèques (fichier entier, lecture du texte) ----------
/**
 * Le code sans ses commentaires, remplacés par des espaces (mêmes positions, mêmes lignes) : un « message_content = True »
 * écrit en commentaire ne compte pas. Chaînes '…', "…", `…` (et '''…''' / """…""" en Python) gardées telles quelles.
 */
function masquerCommentaires(code: string, py: boolean): string {
  const o = code.split('')
  let i = 0
  while (i < code.length) {
    const c = code[i]
    const triple = py && (code.startsWith('"""', i) || code.startsWith("'''", i)) ? code.slice(i, i + 3) : ''
    if (triple) {
      const fin = code.indexOf(triple, i + 3)
      i = fin < 0 ? code.length : fin + 3
    } else if (c === '"' || c === "'" || (!py && c === '`')) {
      i++
      while (i < code.length && code[i] !== c && (c === '`' || code[i] !== '\n')) i += code[i] === '\\' ? 2 : 1
      i++
    } else if ((py && c === '#') || (!py && c === '/' && code[i + 1] === '/')) {
      while (i < code.length && code[i] !== '\n') o[i++] = ' '
    } else if (!py && c === '/' && code[i + 1] === '*') {
      while (i < code.length && !(code[i] === '*' && code[i + 1] === '/')) {
        if (code[i] !== '\n') o[i] = ' '
        i++
      }
      if (i < code.length) o[i] = o[i + 1] = ' '
      i += 2
    } else i++
  }
  return o.join('')
}

const ligneA = (code: string, index: number) => code.slice(0, Math.max(0, index)).split('\n').length

/** Les arguments d'un appel, de la parenthèse ouvrante (index) à sa fermante. */
function argumentsDe(code: string, ouvrante: number): string {
  let p = 0
  for (let i = ouvrante; i < code.length; i++) {
    if (code[i] === '(') p++
    else if (code[i] === ')' && --p === 0) return code.slice(ouvrante + 1, i)
  }
  return code.slice(ouvrante + 1)
}

/**
 * Bots Discord : les intentions (« intents »), l'erreur la plus courante et invisible au compilateur. Sans
 * message_content / MessageContent, le texte des messages arrive vide : les commandes « ! » ne répondent jamais ; sans
 * intents du tout, discord.py 2 et discord.js 14 refusent de démarrer.
 */
function piegesDiscord(code: string, lang: LangageVerifie): DiagnosticCode[] {
  const py = lang === 'python'
  const c = masquerCommentaires(code, py)
  const out: DiagnosticCode[] = []
  const portail = 'et active « Message Content Intent » dans le portail développeur Discord (onglet Bot)'
  if (py) {
    if (!/^[ \t]*(?:import[ \t]+discord\b|from[ \t]+discord\b)/m.test(c)) return []
    const creation = /\b(?:commands\.(?:AutoShardedBot|Bot)|discord\.(?:AutoShardedClient|Client|Bot))[ \t]*\(/g
    let premiere = -1
    for (const m of c.matchAll(creation)) {
      if (premiere < 0) premiere = m.index
      if (!/\bintents\s*=/.test(argumentsDe(c, m.index + m[0].length - 1)))
        out.push({
          ligne: ligneA(c, m.index), gravite: 'erreur', code: 'discord-intents',
          message: `discord.py : « ${m[0].replace(/[ \t]*\($/, '')}(…) » sans intents=… : le bot plantera au démarrage (TypeError)`,
          aide: 'crée intents = discord.Intents.default(), ajoute intents.message_content = True, puis passe intents=intents',
        })
    }
    // Commandes à préfixe (« !ping ») : un commands.Bot avec command_prefix et ses @bot.command ; pas les commandes slash
    // (@tree.command d'un app_commands.CommandTree, @bot.tree.command), qui n'ont pas besoin du texte des messages.
    const prefixe = /\bcommand_prefix\b/.test(c) && /^[ \t]*@[ \t]*\w+\.(?:command|group|hybrid_command|hybrid_group)[ \t]*\(/m.test(c)
    const litMessages = prefixe || /\b(?:message|msg)\.content\b/.test(c)
    const permis = /\bIntents\.all\s*\(\s*\)/.test(c) || /\bmessage_content\s*=\s*True\b/.test(c)
    if (litMessages && !permis && premiere >= 0) {
      const defaut = c.search(/\bIntents\.default\s*\(/)
      out.push({
        ligne: ligneA(c, defaut >= 0 ? defaut : premiere), gravite: 'erreur', code: 'discord-intents',
        message: "discord.py : l'intention « message_content » n'est pas activée : le bot ne lira pas le texte des messages, ses commandes « ! » ne répondront jamais",
        aide: `ajoute intents.message_content = True avant de créer le bot, ${portail}`,
      })
    }
    return out
  }
  if (!/\brequire\s*\(\s*['"]discord\.js['"]\s*\)|\bfrom\s+['"]discord\.js['"]/.test(c)) return []
  const client = /\bnew[ \t]+Client[ \t]*\(/.exec(c)
  if (!client) return []
  const args = argumentsDe(c, client.index + client[0].length - 1)
  const ou = (re: RegExp) => {
    const i = args.search(re)
    return ligneA(c, client.index + client[0].length + (i >= 0 ? i : 0))
  }
  if (!/\bintents\b/.test(args)) {
    out.push({
      ligne: ligneA(c, client.index), gravite: 'erreur', code: 'discord-intents',
      message: 'discord.js : « new Client(…) » sans intents : le bot refusera de démarrer (« Valid intents must be provided »)',
      aide: 'passe intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildMessages, GatewayIntentBits.MessageContent]',
    })
    return out
  }
  const ecoute = /\.on(?:ce)?[ \t]*\(\s*(?:['"`]messageCreate['"`]|Events\.MessageCreate\b)/.test(c)
  if (ecoute && !/GuildMessages|GUILD_MESSAGES|DirectMessages|DIRECT_MESSAGES/.test(c))
    out.push({
      ligne: ou(/\bintents\b/), gravite: 'erreur', code: 'discord-intents',
      message: "discord.js : l'intention GuildMessages manque : l'évènement messageCreate n'arrivera jamais",
      aide: 'ajoute GatewayIntentBits.GuildMessages dans intents',
    })
  if (ecoute && /\.content\b/.test(c) && !/MessageContent|MESSAGE_CONTENT/.test(c))
    out.push({
      ligne: ou(/\bintents\b/), gravite: 'erreur', code: 'discord-intents',
      message: "discord.js : l'intention MessageContent manque : message.content sera vide, les commandes « ! » ne répondront jamais",
      aide: `ajoute GatewayIntentBits.MessageContent dans intents, ${portail}`,
    })
  return out
}

/** Pièges des bibliothèques pour un fichier entier, en plus de l'analyse de son langage. */
function pieges(f: FichierAVerifier, lang: LangageVerifie | null): DiagnosticCode[] {
  if (f.complet === false || !lang || !['python', 'javascript', 'typescript'].includes(lang)) return []
  return piegesDiscord(f.code, lang)
}

// ---------- Point d'entrée ----------
/** Vérifie des fichiers (un appel du pont) : chacun avec l'outil de son langage, en parallèle par langage. */
export async function verifierCode(entree: unknown): Promise<RapportVerif> {
  const debut = performance.now()
  const liste = (Array.isArray(entree) ? entree : [])
    .filter((f): f is FichierAVerifier => !!f && typeof f === 'object' && typeof (f as FichierAVerifier).code === 'string')
    .slice(0, MAX_FICHIERS)
    .map((f) => ({ nom: String(f.nom || 'extrait').slice(0, 200), langage: String(f.langage || ''), code: f.code.slice(0, MAX_CODE), complet: f.complet !== false }))
  const resultats: (ResultatFichier | null)[] = liste.map(() => null)
  const py: number[] = []
  const jsts: number[] = []
  const autres: Promise<void>[] = []
  for (const [i, f] of liste.entries()) {
    const lang = langageVerifie(f.langage, f.nom)
    if (lang === 'python') py.push(i)
    else if (lang === 'javascript' || lang === 'typescript') jsts.push(i)
    else if (lang === 'json') resultats[i] = verifierJson(f)
    else if (lang === 'bash' || lang === 'zsh') autres.push(verifierShell(f, lang).then((r) => void (resultats[i] = r)))
    else resultats[i] = { nom: f.nom, langage: f.langage, verifie: false, raison: 'langage non vérifié', diagnostics: [] }
  }
  await Promise.all([
    ...autres,
    py.length ? verifierPython(py.map((i) => liste[i])).then((rs) => rs.forEach((r, k) => (resultats[py[k]] = r))) : null,
    jsts.length
      ? verifierJsTs(jsts.map((i) => ({ ...liste[i], lang: langageVerifie(liste[i].langage, liste[i].nom) as 'javascript' | 'typescript' }))).then((rs) =>
          rs.forEach((r, k) => (resultats[jsts[k]] = r)),
        )
      : null,
  ])
  const fichiers = resultats.map((r, i): ResultatFichier => {
    const res = r ?? { nom: liste[i].nom, langage: liste[i].langage, verifie: false, diagnostics: [] }
    const plus = pieges(liste[i], langageVerifie(liste[i].langage, liste[i].nom))
    return plus.length ? { ...res, diagnostics: [...res.diagnostics, ...plus].sort((x, y) => x.ligne - y.ligne).slice(0, MAX_DIAGS) } : res
  })
  return { fichiers, ms: Math.round(performance.now() - debut) }
}
