// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Vérification du code avant de le rendre (agent/verif-code.ts, src/lib/verification.ts) :
 *  - Python : syntaxe, noms non définis (le « bot » écrit au lieu de « client »), imports manquants, nom utilisé avant
 *    sa définition, nombre d'arguments, double définition, trous « # ... » ; et AUCUNE fausse alerte sur du code juste
 *    (boucles, compréhensions, portées de classe, global, import *, match, paramètres de type, décorateurs…) ;
 *  - JavaScript et TypeScript (tsc du projet) : nom introuvable, syntaxe, types en TS, imports entre fichiers ; pas
 *    d'alerte pour un module non installé (discord.js) ni pour une propriété du DOM en JS ;
 *  - JSON et shell (bash -n) ;
 *  - le code n'est JAMAIS exécuté (un programme qui écrirait un fichier ne l'écrit pas) ;
 *  - côté interface : choix des blocs (fichier entier ou extrait), note de correction, remplacement des blocs fautifs,
 *    réglages d'échantillonnage du code, consigne système courte ; et la boucle complète sur l'exemple du bot Discord,
 *    avec une correction simulée (aucun modèle n'est appelé).
 *
 *   node scripts/test-verification.mjs
 */
import './ts-ext.mjs'
import { existsSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const vc = await import(pathToFileURL(path.join(RACINE, 'agent', 'verif-code.ts')).href)
const v = await import(pathToFileURL(path.join(RACINE, 'src', 'lib', 'verification.ts')).href)

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`.slice(0, 600) : ''}`)
  }
}
const erreurs = (r) => r.diagnostics.filter((d) => d.gravite === 'erreur')
const un = async (nom, langage, code, complet = true) => (await vc.verifierCode([{ nom, langage, code, complet }])).fichiers[0]

// ---------- Python ----------
console.log('Python')
const BOT_FAUX = `import os
import discord
from discord.ext import commands

intents = discord.Intents.default()
intents.message_content = True
client = commands.Bot(command_prefix="!", intents=intents)

@bot.event
async def on_ready():
    print(f"Connecté : {client.user}")

@client.command()
async def ping(ctx):
    await ctx.send("pong")

client.run(os.environ["DISCORD_TOKEN"])
`
const BOT_JUSTE = BOT_FAUX.replace('@bot.event', '@client.event')
{
  const r = await un('bot.py', 'python', BOT_FAUX)
  const e = erreurs(r)
  verifier('« bot » au lieu de « client » : attrapé, ligne 9', r.verifie && e.length === 1 && e[0].ligne === 9 && /« bot »/.test(e[0].message), r)
  verifier('les noms du module sont donnés (client)', r.nomsModule?.includes('client'), r.nomsModule)
  verifier('le même bot avec « client » partout : aucune erreur', erreurs(await un('bot.py', 'python', BOT_JUSTE)).length === 0)
}
{
  const e = erreurs(await un('a.py', 'python', 'def chemin():\n    return os.path.join("a", "b")\n'))
  verifier('import manquant : « os » non défini, « import os » suggéré', e.length === 1 && /import os/.test(e[0].aide ?? ''), e)
}
{
  const e = erreurs(await un('a.py', 'python', 'def f(:\n    pass\n'))
  verifier('erreur de syntaxe, avec sa ligne', e.length === 1 && e[0].code === 'syntaxe' && e[0].ligne === 1, e)
}
{
  const e = erreurs(await un('a.py', 'python', 'import asyncio\ndef f():\n    await asyncio.sleep(1)\n'))
  verifier('« await » hors d\'une fonction async', e.length === 1 && /await/.test(e[0].message) && e[0].ligne === 3, e)
}
{
  const e = erreurs(await un('a.py', 'python', 'x = calcule(3)\ndef calcule(n):\n    return n * 2\n'))
  verifier('nom utilisé avant sa définition au niveau du module', e.length === 1 && e[0].code === 'avant-definition', e)
}
{
  const code = 'def ajouter(a, b, *, arrondi=False):\n    return a + b\nclass Point:\n    def __init__(self, x, y=0):\n        self.x = x\n' +
    'ajouter(1)\najouter(1, 2, 3)\najouter(1, 2, arondi=True)\nPoint()\nPoint(1, 2, 3)\nok = ajouter(1, b=2) + Point(1).x + ajouter(*[1, 2])\n'
  const e = erreurs(await un('a.py', 'python', code))
  verifier('nombre d\'arguments : 5 appels faux, 3 justes', e.length === 5 && e.every((d) => d.code === 'arguments') && !e.some((d) => d.ligne === 11), e)
}
{
  const code = 'from flask import Flask\napp = Flask(__name__)\n@app.route("/")\ndef index():\n    return "a"\n@app.route("/b")\ndef index():\n    return "b"\n' +
    'class C:\n    @property\n    def x(self):\n        return 1\n    @x.setter\n    def x(self, v):\n        pass\n'
  const e = erreurs(await un('a.py', 'python', code))
  verifier('fonction définie deux fois (route « index ») ; propriété et setter acceptés', e.length === 1 && e[0].code === 'double-definition' && e[0].ligne === 7, e)
}
{
  const e = erreurs(await un('a.py', 'python', 'import os\ndef f():\n    # ... reste du code inchangé\n    # calcule le reste de la division, valeurs inchangées\n    pass\n'))
  verifier('trou « # ... reste du code » signalé ; commentaire ordinaire accepté', e.length === 1 && e[0].code === 'incomplet' && e[0].ligne === 3, e)
}
{
  const JUSTE = `import json, sys
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from collections import OrderedDict
try:
    import ujson as fjson
except ImportError:
    fjson = json
from tkinter import *

compteur = 0
def incremente():
    global compteur
    compteur += 1
    return [y for y in range(3) if (z := y)] and z

class Panier:
    TVA = 0.2
    articles: "list[str]"
    def __init__(self, items=None):
        self.items = items or []
    def total(self) -> float:
        return sum(p for _, p in self.items) * (1 + Panier.TVA)
    @staticmethod
    def vide():
        return Panier()

def premier[T](xs: list[T]) -> T:
    return xs[0]

def fabrique():
    n = 0
    def suivant():
        nonlocal n
        n += 1
        return n
    return suivant

precedent = None
for i in range(3):
    if i:
        print(courant, precedent)
    courant = i
total = 0
while total < 10:
    total += pas if total else 1
    pas = 2

match sys.argv:
    case [_, "aide", *reste]:
        print(reste)
    case {"action": act, **autres}:
        print(act, autres)
    case _:
        pass

carre = lambda x, k=2: x ** k
with open(__file__) as f, open(__file__) as g:
    print(f.read() + g.read(), fjson.dumps({}), Tk)
print(f"{incremente()} {premier([1])} {fabrique()()} {carre(3)} {Panier.vide().total()}")
if __name__ == "__main__":
    exit(0)
`
  const r = await un('juste.py', 'python', JUSTE)
  verifier('aucune fausse alerte sur un fichier juste (portées, boucles, match, import *, global…)', r.verifie && erreurs(r).length === 0, erreurs(r))
}
{
  const e = erreurs(await un('extrait.py', 'python', '@bot.command()\nasync def ban(ctx, membre):\n    await membre.ban()\nawait client.close()\n', false))
  verifier('extrait (complet: false) : syntaxe seule, pas d\'alerte sur des noms définis ailleurs', e.length === 0, e)
}
{
  const e = erreurs(await un('portee.py', 'python', 'class A:\n    v = 3\n    d = [v * 2 for _ in range(2)]\n    def m(self):\n        return v\n'))
  verifier('portée de classe : invisible dans une compréhension et une méthode (vraies erreurs)', e.length === 2, e)
}

// ---------- JavaScript / TypeScript ----------
console.log('JavaScript et TypeScript (tsc du projet)')
const BOT_JS = `const { Client, GatewayIntentBits } = require('discord.js');
const client = new Client({ intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildMessages, GatewayIntentBits.MessageContent] });

client.once('ready', () => console.log(\`Connecté : \${client.user.tag}\`));
bot.on('messageCreate', (message) => {
  if (message.content === '!ping') message.reply('pong');
});
client.login(process.env.DISCORD_TOKEN);
`
{
  const r = await un('bot.js', 'javascript', BOT_JS)
  const e = erreurs(r)
  verifier('discord.js : « bot » introuvable, ligne 5 (module discord.js absent : pas d\'alerte)', r.verifie && e.length === 1 && e[0].ligne === 5 && /bot/.test(e[0].message), r)
  verifier('discord.js juste : aucune erreur', erreurs(await un('bot.js', 'javascript', BOT_JS.replace('bot.on', 'client.on'))).length === 0)
}
{
  const e = erreurs(await un('page.js', 'javascript', "import confetti from 'canvas-confetti'\nconst champ = document.getElementById('nom')\nconsole.log(champ.value)\nfunction f(a) { return a }\nf(1, 2)\nconfetti()\n"))
  verifier('JS : pas de fausse alerte (propriété du DOM, argument en trop, module absent)', e.length === 0, e)
}
{
  const e = erreurs(await un('a.js', 'javascript', "import x from 'y'\nconst a = {\n  b: 1,\n  c: 2\n\nconsole.log(a)\n"))
  verifier('JS : erreur de syntaxe', e.length >= 1 && e[0].code.startsWith('TS1'), e)
}
{
  const e = erreurs(await un('a.ts', 'typescript', "import { Client } from 'discord.js'\nconst n: number = 'a'\nexport const c = new Client({ intents: [] })\n"))
  verifier('TS : erreur de type gardée, module absent ignoré', e.length === 1 && e[0].code === 'TS2322', e)
}
{
  const e = erreurs(await un('App.tsx', 'tsx', "import { useState } from 'react'\nexport function App({ titre }: { titre: string }) {\n  const [n, setN] = useState(0)\n  return <button onClick={() => setN(n + 1)}>{titre} {n}</button>\n}\n"))
  verifier('TSX : composant React juste, aucune erreur', e.length === 0, e)
}
{
  const e = erreurs(await un('bot.js', 'javascript', "const { Client } = require('discord.js')\nconst client = new Client({ intents: [] })\n// ... reste du code inchangé\n// garde les valeurs inchangées\nclient.login(process.env.TOKEN)\n"))
  verifier('JS : trou « // ... reste du code » signalé, commentaire ordinaire accepté', e.length === 1 && e[0].code === 'incomplet' && e[0].ligne === 3, e)
}
{
  const r = await vc.verifierCode([
    { nom: 'src/utils.js', langage: 'javascript', code: 'export const double = (n) => n * 2\n' },
    { nom: 'src/index.js', langage: 'javascript', code: "import { double, triple } from './utils.js'\nconsole.log(double(2), triple(3))\n" },
  ])
  const e = erreurs(r.fichiers[1])
  verifier('imports entre fichiers de la même réponse : export absent signalé', erreurs(r.fichiers[0]).length === 0 && e.length === 1 && /triple/.test(e[0].message), r.fichiers)
}

// ---------- JSON, shell ----------
console.log('JSON et shell')
{
  const e = erreurs(await un('config.json', 'json', '{\n  "a": 1,\n  "b": \n}\n'))
  verifier('JSON invalide : ligne de l\'erreur', e.length === 1 && e[0].ligne === 4, e)
  verifier('tsconfig.json avec commentaires et virgule finale : accepté', erreurs(await un('tsconfig.json', 'json', '{\n  // options\n  "compilerOptions": { "strict": true, },\n}\n')).length === 0)
  verifier('JSON juste', erreurs(await un('package.json', 'json', '{"name": "bot", "dependencies": {"discord.js": "^14.0.0"}}')).length === 0)
}
{
  const e = erreurs(await un('install.sh', 'bash', 'if [ -f x ]; then\n  echo ok\n'))
  verifier('bash -n : « fi » manquant', e.length === 1 && e[0].code === 'syntaxe', e)
  verifier('bash -n : script juste', erreurs(await un('install.sh', 'bash', 'set -e\nfor f in *.txt; do\n  echo "$f"\ndone\n')).length === 0)
}

// ---------- Rien n'est exécuté ----------
console.log('Analyse statique seulement')
{
  const preuve = path.join(os.tmpdir(), `lumen-verif-preuve-${process.pid}`)
  rmSync(preuve, { force: true })
  const r = await vc.verifierCode([
    { nom: 'a.py', langage: 'python', code: `open(${JSON.stringify(preuve + '-py')}, 'w').write('x')\nprint(non_defini)\n` },
    { nom: 'a.js', langage: 'javascript', code: `require('fs').writeFileSync(${JSON.stringify(preuve + '-js')}, 'x')\nconsole.log(nonDefini)\n` },
    { nom: 'a.sh', langage: 'bash', code: `touch ${preuve}-sh\n` },
  ])
  verifier('le code n\'est pas exécuté (Python, JS, shell : aucun fichier écrit)', !existsSync(preuve + '-py') && !existsSync(preuve + '-js') && !existsSync(preuve + '-sh'))
  verifier('… mais il est bien lu (noms non définis trouvés)', erreurs(r.fichiers[0]).length === 1 && erreurs(r.fichiers[1]).length === 1, r.fichiers)
  verifier(`rapide (${r.ms} ms pour 3 fichiers)`, r.ms < 15_000)
}

// ---------- Interface : blocs, note, correction ----------
console.log('Interface (src/lib/verification.ts)')
{
  const md = [
    'Voici ton bot complet :', '', '```python', BOT_FAUX.trimEnd(), '```', '',
    'Ajoute ensuite cette commande dans `bot.py` :', '', '```python', '@bot.command()', 'async def ban(ctx, membre):', '    await membre.ban()', '```', '',
    'Installe :', '', '```bash', 'pip install discord.py', 'git clone <url-du-depot>', '```', '',
    '```js', "client.on('ready', () => { ... })", '```', '',
    '```json', '{ "a": 1, ... }', '```',
  ].join('\n')
  const blocs = v.blocsAVerifier(md)
  verifier('fichier entier (imports) vérifié en entier ; extrait Python en syntaxe seule', blocs.length === 2 && blocs[0].complet && !blocs[1].complet, blocs.map((b) => [b.nom, b.complet]))
  verifier('ignorés : extrait JS, JSON avec « ... », shell avec « <url> »', !blocs.some((b) => b.langage === 'javascript' || b.langage === 'json' || b.langage === 'bash'))
  verifier('« Remplace ta fonction par : » (avec imports) : extrait ; « exemple complet » : fichier entier',
    v.blocsAVerifier('Remplace ta fonction par :\n```python\nimport os\nprint(bot)\n```')[0]?.complet === false &&
    v.blocsAVerifier('Voici un exemple complet :\n```python\nimport os\nprint(bot)\n```')[0]?.complet === true)
  verifier('bloc nommé dans l\'étiquette (```python:bot.py) : fichier entier', v.blocsAVerifier('```python:bot.py\nprint(x)\n```')[0]?.complet === true)
  verifier('titre « ### bot.py » : fichier entier ; « ajoute dans bot.py » : extrait', v.blocsAVerifier('### bot.py\n```python\nprint(x)\n```')[0]?.complet === true &&
    v.blocsAVerifier('Ajoute ceci dans bot.py :\n```python\nprint(x)\n```')[0]?.complet === false)

  // Boucle complète, comme src/chat.ts : vérifier, noter, corriger (réponse du modèle simulée), revérifier
  const rapport = await vc.verifierCode(blocs)
  const note = v.noteCorrection(rapport, blocs)
  verifier('note de correction : bloc, ligne, message, la ligne elle-même, noms définis', /bloc Python n°1 :/.test(note) && /ligne 9 : « bot »/.test(note) && /> @bot\.event/.test(note) && /client/.test(note) && /UNIQUEMENT/.test(note), note)
  const nomme = v.blocsAVerifier('### `bot.py`\n\n```python\n' + BOT_FAUX + '```')
  verifier('note de correction d\'un fichier nommé : son nom', /^bot\.py :/m.test(v.noteCorrection(await vc.verifierCode(nomme), nomme)), nomme)
  verifier('la note ne cite que les erreurs (pas l\'extrait juste)', (note.match(/^- ligne/gm) ?? []).length === 1, note)
  const fautifs = blocs.filter((_, i) => v.erreursDe(rapport).some((e) => e.position === i))
  const reponseModele = 'Voici le fichier corrigé :\n\n```python\n' + BOT_JUSTE.trimEnd() + '\n```'
  const c = v.appliquerCorrections(md, fautifs, reponseModele)
  verifier('correction appliquée : un bloc remplacé, explications et autres blocs gardés', c.remplaces === 1 && c.contenu.includes('@client.event') && c.contenu.includes('Ajoute ensuite cette commande') && c.contenu.includes('pip install discord.py') && !c.contenu.includes('@bot.event\nasync def on_ready'), c)
  const apres = await vc.verifierCode(v.blocsAVerifier(c.contenu))
  verifier('après correction : plus d\'erreur', v.erreursDe(apres).length === 0, v.erreursDe(apres))
  const etat = v.etatFinal(apres, 1, 1)
  verifier('état affiché : « ok », 1 correction, outils nommés', etat.etat === 'ok' && etat.corrections === 1 && etat.outils?.length >= 1, etat)
  verifier('correction inutilisable (pas de bloc) : réponse gardée telle quelle', v.appliquerCorrections(md, fautifs, 'Désolé.').remplaces === 0)
}
{
  const md = '1. Le fichier :\n\n   ```python\n   import os\n   print(oss.name)\n   ```\n\nFin.'
  const blocs = v.blocsAVerifier(md)
  const c = v.appliquerCorrections(md, blocs, '```python\nimport os\nprint(os.name)\n```')
  verifier('bloc indenté (dans une liste) : indentation gardée', c.contenu === '1. Le fichier :\n\n   ```python\n   import os\n   print(os.name)\n   ```\n\nFin.', c.contenu)
}
{
  const md = '```python:a.py\nimport os\nprint(x)\n```\n\n```python:b.py\nimport sys\nprint(y)\n```'
  const blocs = v.blocsAVerifier(md)
  const c = v.appliquerCorrections(md, blocs, '```python:b.py\nimport sys\nprint(sys.argv)\n```\n```python:a.py\nimport os\nprint(os.sep)\n```')
  verifier('plusieurs fichiers : chaque correction va au fichier de même nom', c.remplaces === 2 && c.contenu.indexOf('os.sep') < c.contenu.indexOf('sys.argv'), c.contenu)
}
{
  const r = await vc.verifierCode([{ nom: 'w.py', langage: 'python', code: 'import discord\nclient = discord.Client(intents=discord.Intents.default())\nbot.run("x")\n' }])
  const n = v.noteFichierEcrit(r)
  verifier('fichier écrit par l\'agent : erreurs ajoutées à la sortie de l\'outil', /1 erreur/.test(n) && /ligne 3/.test(n) && /client/.test(n), n)
  verifier('fichier écrit juste : une ligne « aucune erreur »', /aucune erreur/.test(v.noteFichierEcrit(await vc.verifierCode([{ nom: 'w.py', langage: 'python', code: 'print(1)\n' }]))))
}

console.log('Pièges Discord (intents)')
{
  const sansIntention = BOT_JUSTE.replace('intents.message_content = True\n', '')
  const e = erreurs(await un('bot.py', 'python', sansIntention))
  verifier('discord.py : commandes « ! » sans message_content, signalé à la ligne de Intents.default()', e.length === 1 && e[0].code === 'discord-intents' && e[0].ligne === 5 && /message_content = True/.test(e[0].aide ?? ''), e)
  const enCommentaire = BOT_JUSTE.replace('intents.message_content = True', '# intents.message_content = True')
  verifier('discord.py : « message_content = True » en commentaire ne compte pas', erreurs(await un('bot.py', 'python', enCommentaire)).some((d) => d.code === 'discord-intents'))
  verifier('discord.py : Intents.all() suffit', erreurs(await un('bot.py', 'python', sansIntention.replace('Intents.default()', 'Intents.all()'))).length === 0)
  const slash = 'import discord\nfrom discord import app_commands\n\nclient = discord.Client(intents=discord.Intents.default())\ntree = app_commands.CommandTree(client)\n\n@tree.command(name="ping")\nasync def ping(interaction: discord.Interaction):\n    await interaction.response.send_message("pong")\n\nclient.run("x")\n'
  verifier('discord.py : commandes slash seules, pas besoin de message_content', erreurs(await un('bot.py', 'python', slash)).length === 0)
  const e2 = erreurs(await un('bot.py', 'python', 'import discord\nclient = discord.Client()\nclient.run("x")\n'))
  verifier('discord.py : Client() sans intents, signalé (plantage au démarrage)', e2.length === 1 && e2[0].code === 'discord-intents' && e2[0].ligne === 2, e2)
}
{
  const sansContenu = BOT_JS.replace('bot.on', 'client.on').replace(', GatewayIntentBits.MessageContent', '')
  const e = erreurs(await un('bot.js', 'javascript', sansContenu))
  verifier('discord.js : message.content lu sans MessageContent, signalé ligne 2', e.length === 1 && e[0].code === 'discord-intents' && e[0].ligne === 2 && /MessageContent/.test(e[0].message), e)
  const evenements = "const { Client, Events, GatewayIntentBits } = require('discord.js');\nconst client = new Client({\n  intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildMessages, GatewayIntentBits.MessageContent],\n});\nclient.on(Events.MessageCreate, (message) => {\n  if (message.content === '!ping') message.reply('pong');\n});\nclient.login(process.env.DISCORD_TOKEN);\n"
  verifier('discord.js : Events.MessageCreate avec toutes les intentions, aucune erreur', erreurs(await un('bot.js', 'javascript', evenements)).length === 0)
  const e2 = erreurs(await un('bot.js', 'javascript', evenements.replace(', GatewayIntentBits.GuildMessages', '').replace(', GatewayIntentBits.MessageContent', '')))
  verifier('discord.js : GuildMessages et MessageContent manquent, 2 erreurs ligne 3', e2.length === 2 && e2.every((d) => d.code === 'discord-intents' && d.ligne === 3), e2)
  const e3 = erreurs(await un('bot.mjs', 'javascript', "import { Client } from 'discord.js'\nconst client = new Client({})\nclient.login('x')\n"))
  verifier('discord.js : new Client sans intents, signalé', e3.length === 1 && e3[0].code === 'discord-intents' && e3[0].ligne === 2, e3)
  verifier('extrait (pas un fichier entier) : pas de contrôle Discord', (await vc.verifierCode([{ nom: 'extrait', langage: 'js', code: sansContenu, complet: false }])).fichiers[0].diagnostics.every((d) => d.code !== 'discord-intents'))
}

console.log('Réglages et consigne')
{
  const defauts = { temperature: 0.7, top_p: 0.9 }
  const e1 = v.echantillonnagePour(defauts, defauts, true)
  verifier('code, réglages par défaut : 0.6 / 0.95 / top_k 20 (Qwen, réflexion)', e1.temperature === 0.6 && e1.top_p === 0.95 && e1.top_k === 20, e1)
  const e2 = v.echantillonnagePour({ temperature: 0.2, top_p: 0.85 }, defauts, true)
  verifier('code, température choisie par l\'utilisateur (« Précis ») : gardée', e2.temperature === 0.2 && e2.top_p === 0.85, e2)
  const e3 = v.echantillonnagePour(defauts, defauts, false)
  verifier('hors code : réglages inchangés, pas de top_k', e3.temperature === 0.7 && e3.top_p === 0.9 && e3.top_k === undefined, e3)
  verifier('demande de code : bot Discord', v.demandeDeCode('Crée un bot Discord qui répond à !ping'))
  verifier('demande de code : suite d\'une réponse avec du code (« ajoute !ban »)', v.demandeDeCode('Ajoute une commande !ban', { precedentAvecCode: true }) && !v.demandeDeCode('Ajoute une commande !ban'))
  verifier('pas du code : « merci » après du code, une question générale', !v.demandeDeCode('Merci !', { precedentAvecCode: true }) && !v.demandeDeCode('Quelle est la capitale du Japon ?'))
  verifier('demande de code : fichier .py joint', v.demandeDeCode('Tu peux regarder ?', { fichiers: ['bot.py'] }))
  verifier(`consigne système courte (${v.CONSIGNE_CODE.length} caractères)`, v.CONSIGNE_CODE.length < 450 && /mêmes noms/.test(v.CONSIGNE_CODE) && /imports/.test(v.CONSIGNE_CODE))
}

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
process.exit(echecs.length ? 1 : 0)
