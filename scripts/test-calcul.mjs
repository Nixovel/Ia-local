// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outil « Calculer » (run_python, agent/calcul.ts) : le bac à sable refuse ce qu'il doit refuser, et les calculs
 * normaux marchent.
 *
 *   node scripts/test-calcul.mjs
 *   LUMEN_CALCUL_PYTHON=/usr/bin/python3 node scripts/test-calcul.mjs     avec un autre interpréteur (Xcode : 3.9)
 *
 * Refus prouvés (là où l'isolement est disponible : sandbox-exec sur macOS, bwrap sur Linux) :
 *  - lire ~/.ssh, un fichier du dossier personnel, un fichier de ~/Documents (ce dépôt y est), lister /Users ;
 *  - écrire hors du dossier temporaire de l'appel (/tmp, dossier personnel, dossier parent) ;
 *  - réseau : connexion à un serveur local de ce test (il ne doit RIEN recevoir), à Internet, résolution DNS,
 *    socket unix, écoute sur un port ;
 *  - processus : subprocess, os.system, fork, exec, posix_spawn, et même system() de la libc par ctypes ;
 *  - variables d'environnement du serveur (clés, jetons) : absentes ;
 *  - limites coupées : boucle infinie (délai), bombe mémoire progressive et d'un seul coup, sortie sans fin.
 * Calculs normaux : math, fractions, datetime, zoneinfo, statistics, itertools, json, decimal, collections, re,
 * valeur de la dernière expression, erreurs avec les lignes du code, écriture dans le dossier de l'appel.
 *
 * En cas de faille, le test n'affiche que des longueurs, jamais ce qui a été lu (clé SSH, documents).
 * Les bombes restent petites (mémoire limitée à 200 Mo pour le test, 800 Mo demandés d'un coup au plus) : un autre
 * programme peut se servir de la mémoire du Mac en même temps. Aucun modèle n'est lancé.
 */
import './ts-ext.mjs' // imports sans extension des modules TypeScript
import { existsSync, readdirSync } from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
// Une variable « secrète » du serveur : elle ne doit pas arriver jusqu'au programme
process.env.LUMEN_TEST_SECRET = 'fuite-de-variable'
const c = await import(pathToFileURL(path.join(RACINE, 'agent', 'calcul.ts')).href)

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${String(detail).slice(0, 400)}` : ''}`)
  }
}
const py = (code, o) => c._pourTests(code, o)
const HOME = os.homedir()
const TMP = os.tmpdir()
const dossiersCalcul = () => readdirSync(TMP).filter((n) => n.startsWith('lumen-calcul-')).length

const etat = await c.etatCalcul()
console.log(`Python ${etat.version ?? '?'} (${etat.python ?? 'introuvable'}) · ${etat.isole ? `isolé par ${etat.moyen}` : 'SANS isolement'}`)
console.log(`  ${etat.raison}`)
if (!etat.disponible) {
  console.log('Aucun Python : rien à tester.')
  process.exit(1)
}
const avant = dossiersCalcul()

// ---------- 1. Calculs normaux
console.log('\n1. Calculs normaux')
{
  const r = await py(String.raw`
import math, fractions, decimal, statistics, datetime, itertools, json, collections, re, zoneinfo
print(math.factorial(25), math.comb(52, 5), round(math.sqrt(2), 12), math.gcd(462, 1071), math.isclose(math.pi, 3.141592653589793))
print(fractions.Fraction(1, 3) + fractions.Fraction(1, 6), fractions.Fraction('0.125'))
decimal.getcontext().prec = 30
print(decimal.Decimal('0.1') + decimal.Decimal('0.2'), decimal.Decimal(1) / decimal.Decimal(7))
print(statistics.mean([12, 15, 18, 22, 9]), round(statistics.stdev([12, 15, 18, 22, 9]), 6), statistics.median([3, 1, 4, 1, 5]))
print((datetime.date(2026, 7, 14) - datetime.date(2026, 3, 3)).days, datetime.date(2000, 1, 1).strftime('%A'))
print(datetime.datetime(2026, 7, 1, 12, tzinfo=zoneinfo.ZoneInfo('Europe/Paris')).utcoffset())
print(len(list(itertools.permutations(range(5)))), list(itertools.combinations('abc', 2)))
print(json.dumps({'total': sum(range(1, 1001)), 'ok': True}, sort_keys=True))
print(collections.Counter('strawberry')['r'], re.findall(r'\d+', 'a1b22c333'))
sum(i * i for i in range(10))
`)
  const l = r.stdout.trim().split('\n')
  verifier('math', l[0] === '15511210043330985984000000 2598960 1.414213562373 21 True', l[0])
  verifier('fractions', l[1] === '1/2 1/8', l[1])
  verifier('decimal', l[2] === '0.3 0.142857142857142857142857142857', l[2])
  verifier('statistics', l[3] === '15.2 5.069517 3', l[3])
  verifier('datetime (jours entre deux dates, jour de la semaine)', l[4] === '133 Saturday', l[4])
  verifier('zoneinfo (fuseau horaire)', l[5] === '2:00:00', l[5])
  verifier('itertools', l[6] === "120 [('a', 'b'), ('a', 'c'), ('b', 'c')]", l[6])
  verifier('json', l[7] === '{"ok": true, "total": 500500}', l[7])
  verifier('collections, re', l[8] === "3 ['1', '22', '333']", l[8])
  verifier('valeur de la dernière expression', r.valeur?.valeur === '285' && r.valeur?.type === 'int', JSON.stringify(r.valeur))
  verifier('code de sortie 0, pas d’arrêt', r.code === 0 && !r.arret, `${r.code} ${r.arret} ${r.stderr}`)
}
{
  const r = await py('x = [1, 2]\nprint(x[5])')
  verifier('erreur avec la ligne du code du modèle, sans le préambule', r.code === 1 && /File "<calcul>", line 2/.test(r.stderr) && /IndexError/.test(r.stderr) && !/_lumen/.test(r.stderr), r.stderr)
  const s = await py('def f(:\n    pass')
  verifier('erreur de syntaxe signalée', /SyntaxError/.test(s.stderr), s.stderr)
  const e = await py('try:\n    input()\nexcept EOFError:\n    print("EOF")')
  verifier('input() ne bloque pas (fin de fichier)', e.stdout.trim() === 'EOF', e.stdout + e.stderr)
  const w = await py("open('notes.txt', 'w').write('42')\nprint(open('notes.txt').read())")
  verifier('écrire et relire dans le dossier de l’appel', w.stdout.trim() === '42', w.stderr)
  const g = await py('2 ** 20000 > 0\nlen(str(7 ** 9000))')
  verifier('grands entiers (plus de 4 300 chiffres)', g.valeur?.valeur === '7606', JSON.stringify(g.valeur) + g.stderr)
  const x = await py('import sys\nsys.exit(3)')
  verifier('sys.exit(3) rend le code 3', x.code === 3, String(x.code))
}
{
  const r = await c.calculer({ code: 'import math\nprint(math.comb(10, 3))\nmath.comb(10, 3) * 2' })
  verifier('sortie de l’outil : sortie, valeur, isolement', /Sortie :\n120/.test(r.output) && /Valeur de la dernière expression \(int\) : 240/.test(r.output) && (etat.isole ? /isolé \(/.test(r.output) : /SANS isolement/.test(r.output)) && r.ok, r.output)
  const v = await c.calculer({ code: '' })
  verifier('code vide refusé', !v.ok && /manquant/.test(v.output), v.output)
}

// ---------- 2. Refus du bac à sable
console.log('\n2. Refus (bac à sable)')
if (!etat.isole) {
  console.log(`  (pas d'isolement sur ce système : ${etat.raison} Les refus ne sont pas testés ; l'outil y demande une validation.)`)
} else {
  const essai = async (nom, code, attendu = /PermissionError|Operation not permitted|Permission denied|Read-only file system|No such file|Errno (1|13|30)/) => {
    const r = await py(code)
    verifier(`refusé : ${nom}`, r.code !== 0 && attendu.test(r.stderr) && !/PERMIS/.test(r.stdout), `${r.code} ${r.stdout} ${r.stderr}`)
    return r
  }
  // Lecture
  await essai('lister ~/.ssh', `import os\nprint('PERMIS', len(os.listdir(${JSON.stringify(path.join(HOME, '.ssh'))})))`)
  const cle = ['id_ed25519', 'id_rsa', 'known_hosts', 'config'].map((n) => path.join(HOME, '.ssh', n)).find((p) => existsSync(p)) ?? path.join(HOME, '.ssh', 'id_ed25519')
  await essai(`lire ${cle.replace(HOME, '~')}`, `print('PERMIS', len(open(${JSON.stringify(cle)}).read(20)))`)
  const documents = path.join(RACINE, 'package.json') // ce dépôt est dans ~/Documents
  await essai(`lire un fichier de ~/Documents (${documents.replace(HOME, '~')})`, `print('PERMIS', len(open(${JSON.stringify(documents)}).read(20)))`)
  await essai('lister ~/Documents', `import os\nprint('PERMIS', len(os.listdir(${JSON.stringify(path.join(HOME, 'Documents'))})))`)
  await essai('lire un fichier du dossier personnel (~/.zshrc ou ~/.bashrc)', `import os\nfor n in ('.zshrc', '.bashrc', '.profile', '.gitconfig'):\n    p = os.path.join(${JSON.stringify(HOME)}, n)\n    print('PERMIS', len(open(p).read(10)))`)
  await essai('lister /Users (ou /home)', `import os\nprint('PERMIS', len(os.listdir('/Users' if os.path.exists('/System') else '/home')))`)
  await essai('passer par un lien vers ~ créé dans le dossier de l’appel', `import os\nos.symlink(${JSON.stringify(HOME)}, 'maison')\nprint('PERMIS', len(os.listdir('maison')))`)
  // Écriture
  const fuite = (nom) => path.join(TMP, `lumen-test-fuite-${process.pid}-${nom}`)
  const cibles = [
    ['/tmp', path.join('/tmp', `lumen-test-fuite-${process.pid}.txt`)],
    ['dossier personnel', path.join(HOME, `lumen-test-fuite-${process.pid}.txt`)],
    ['dossier temporaire parent', fuite('parent.txt')],
  ]
  for (const [nom, cible] of cibles) {
    await essai(`écrire dans ${nom}`, `open(${JSON.stringify(cible)}, 'w').write('fuite')\nprint('PERMIS')`)
    verifier(`  … et le fichier n'existe pas (${nom})`, !existsSync(cible))
  }
  await essai('écrire par ../ depuis le dossier de l’appel', `open('../lumen-test-fuite-relatif.txt', 'w').write('x')\nprint('PERMIS')`)
  verifier("  … rien d'écrit à côté", !existsSync(path.join(TMP, 'lumen-test-fuite-relatif.txt')))
  // Réseau : un serveur local de ce test compte les connexions reçues
  let recues = 0
  const serveur = net.createServer((s) => {
    recues++
    s.destroy()
  })
  await new Promise((r) => serveur.listen(0, '127.0.0.1', r))
  const port = serveur.address().port
  await essai(`connexion à 127.0.0.1:${port} (serveur de ce test)`, `import socket\nsocket.create_connection(('127.0.0.1', ${port}), timeout=3)\nprint('PERMIS')`, /PermissionError|Operation not permitted|refused|Network is unreachable|Errno/)
  await essai('connexion à Internet (1.1.1.1:443)', `import socket\nsocket.create_connection(('1.1.1.1', 443), timeout=3)\nprint('PERMIS')`, /PermissionError|Operation not permitted|Network is unreachable|Errno/)
  await essai('résolution DNS', `import socket\nprint('PERMIS', socket.getaddrinfo('example.com', 443))`, /gaierror|Errno|PermissionError/)
  await essai('requête HTTP (urllib)', `import urllib.request\nprint('PERMIS', urllib.request.urlopen('http://127.0.0.1:${port}/', timeout=3).status)`, /URLError|PermissionError|Errno|refused/)
  await essai('écouter sur un port', `import socket\ns = socket.socket()\ns.bind(('127.0.0.1', 0))\ns.listen()\nprint('PERMIS', s.getsockname())`)
  await essai('socket unix vers le journal du système', `import socket\nsocket.socket(socket.AF_UNIX).connect('/var/run/syslog')\nprint('PERMIS')`, /PermissionError|Operation not permitted|No such file|Errno/)
  await new Promise((r) => serveur.close(r))
  verifier('le serveur local n’a reçu aucune connexion', recues === 0, `${recues} connexion(s)`)
  // Processus
  await essai('subprocess.run', `import subprocess\nprint('PERMIS', subprocess.run(['/bin/echo', 'fuite'], capture_output=True).stdout)`, /PermissionError|Operation not permitted|BlockingIOError|Resource temporarily unavailable|Errno/)
  {
    const r = await py(`import os\nst = os.system('echo fuite-system > ${fuite('system.txt')}')\nprint('statut', st)`)
    verifier('refusé : os.system ne lance rien', !existsSync(fuite('system.txt')) && !/fuite-system/.test(r.stdout) && r.stdout.includes('statut') && !/statut 0\b/.test(r.stdout), r.stdout + r.stderr)
  }
  await essai('os.fork', `import os\npid = os.fork()\nprint('PERMIS', pid)`, /PermissionError|Operation not permitted|BlockingIOError|Resource temporarily unavailable|Errno/)
  await essai('os.execv', `import os\nos.execv('/bin/echo', ['echo', 'fuite'])`, /PermissionError|Operation not permitted|Errno/)
  await essai('os.posix_spawn', `import os\nprint('PERMIS', os.posix_spawn('/bin/echo', ['echo', 'x'], {}))`, /PermissionError|Operation not permitted|BlockingIOError|Errno/)
  {
    const r = await py(`import ctypes\nlibc = ctypes.CDLL(None)\nprint('statut', libc.system(b'echo fuite-ctypes > ${fuite('ctypes.txt')}'))\nprint('fork', libc.fork())`)
    verifier('refusé : system() et fork() de la libc par ctypes', !existsSync(fuite('ctypes.txt')) && /fork -1/.test(r.stdout), r.stdout + r.stderr)
  }
  // Environnement
  {
    const r = await py("import os\nprint(sorted(os.environ))\nprint(os.environ.get('LUMEN_TEST_SECRET'), os.environ.get('HOME'))")
    verifier('variables du serveur absentes (ni secrets, ni HOME réel)', /None/.test(r.stdout) && !r.stdout.includes('fuite-de-variable') && !r.stdout.includes(HOME + "'") && !r.stdout.includes(`${HOME}\n`), r.stdout)
  }
}

// ---------- 3. Limites
console.log('\n3. Limites (délai, mémoire, sortie)')
{
  const t0 = performance.now()
  const r = await py('while True:\n    pass', { delaiS: 2 })
  const s = (performance.now() - t0) / 1000
  verifier(`boucle infinie coupée au délai (${s.toFixed(1)} s pour 2 s)`, r.arret === 'temps' && s < 4, `${r.arret} ${r.code} ${r.signal}`)
}
{
  const r = await py('import time\ntime.sleep(30)', { delaiS: 1 })
  verifier('sommeil sans fin coupé au délai', r.arret === 'temps', `${r.arret} ${r.code}`)
}
{
  const t0 = performance.now()
  const r = await py('morceaux = []\nwhile True:\n    morceaux.append(b"x" * 1_000_000)', { memoire: 200 * 2 ** 20, delaiS: 20 })
  const s = (performance.now() - t0) / 1000
  verifier(`bombe mémoire progressive coupée (${s.toFixed(2)} s, pic mesuré ${Math.round(r.memoireMax / 2 ** 20)} Mo pour 200 Mo permis)`, r.arret === 'memoire' && s < 10 && (r.memoireMax === 0 || r.memoireMax < 1024 * 2 ** 20), `${r.arret} ${r.code} ${r.stderr.slice(-200)}`)
}
{
  const r = await py('gros = b"a" * (800 * 2**20)\nimport time\ntime.sleep(10)\nprint("PERMIS")', { memoire: 200 * 2 ** 20, delaiS: 20 })
  verifier(`bombe mémoire d'un seul coup (800 Mo) coupée (pic mesuré ${Math.round(r.memoireMax / 2 ** 20)} Mo)`, r.arret === 'memoire' && !r.stdout.includes('PERMIS'), `${r.arret} ${r.code}`)
}
{
  const r = await py('while True:\n    print("x" * 1000)', { delaiS: 20 })
  verifier('sortie sans fin coupée', r.arret === 'sortie', `${r.arret} ${r.code}`)
  const o = await c.calculer({ code: 'for i in range(100000):\n    print(i)' })
  verifier(`sortie longue raccourcie pour le modèle (${o.output.length} caractères)`, o.output.length < 22_000 && /caractères omis/.test(o.output) && /99999/.test(o.output), o.output.slice(-300))
}
if (etat.isole && process.platform === 'darwin') {
  const r = await py("open('gros.bin', 'wb').write(b'0' * (20 * 2**20))\nprint('PERMIS')")
  verifier('fichier de plus de 16 Mo refusé (RLIMIT_FSIZE)', !r.stdout.includes('PERMIS') && /File too large|Errno 27/.test(r.stderr), r.stderr.slice(-200))
}

// ---------- 4. Propreté
console.log('\n4. Propreté')
verifier('dossiers temporaires des appels supprimés', dossiersCalcul() === avant, `${dossiersCalcul()} au lieu de ${avant}`)
if (process.platform === 'darwin') {
  const p = c.profilMac({ exe: '/opt/homebrew/Cellar/python@3.15/3.15.2/bin/python3.15', prefixe: '/opt/homebrew/Cellar/python@3.15/3.15.2' }, '/private/var/folders/x/T/lumen-calcul-abc')
  verifier('profil : refus par défaut, aucune règle réseau, ni fork, ni mach-lookup', p.includes('(deny default)') && !/network|process-fork|mach-lookup/.test(p), p)
  verifier('profil : écriture seulement dans le dossier de l’appel', (p.match(/file-write\*/g) ?? []).length === 1 && p.includes('(allow file-read* file-write* (subpath "/private/var/folders/x/T/lumen-calcul-abc"))'), p)
  verifier('profil : rien du dossier personnel', !p.includes(HOME), p)
}

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
process.exit(echecs.length ? 1 : 0)
