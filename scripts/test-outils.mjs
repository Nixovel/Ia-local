// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Outils économes en jetons (agent/edition.ts, agent/sortie.ts, agent/fichiers.ts, src/lib/edition.ts, src/lib/agent.ts) :
 *
 *   node scripts/test-outils.mjs
 *
 *  1. edit_file : remplacement unique, passage introuvable (lignes proches numérotées, causes probables), plusieurs
 *     occurrences (nombre et lignes), replace_all, fins de ligne CRLF / LF / mêlées gardées, espaces en fin de ligne
 *     tolérés seulement si c'est unique, BOM UTF-8 et UTF-16 gardés, fichier non UTF-8 refusé, « $& » pris tel quel.
 *  2. Vérification après édition : l'analyse statique porte sur le fichier ENTIER obtenu (numéro de ligne du fichier),
 *     et la note demande une correction ciblée (edit_file / lab_edit_file).
 *  3. Sorties raccourcies : codes ANSI, barres de progression, lignes répétées, début, fin, TOUTES les erreurs (traces
 *     Python entières, FAILED de pytest), ce qui est omis signalé avec le fichier de la sortie complète.
 *  4. read_file par plage : 400 lignes ou 30 Ko par défaut, total indiqué, suite donnée ; fichier court inchangé.
 *  5. list_dir : dossiers lourds comptés, 100 entrées au plus, le reste résumé ; l'interface garde l'ancien affichage.
 *  6. Définitions des outils (ajoutés en dernier, ordre des autres inchangé) et validations.
 * Tout se passe dans un dossier temporaire ; aucun modèle n'est appelé.
 */
import './ts-ext.mjs'
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const imp = (...p) => import(pathToFileURL(path.join(RACINE, ...p)).href)
const ed = await imp('agent', 'edition.ts')
const so = await imp('agent', 'sortie.ts')
const fi = await imp('agent', 'fichiers.ts')
const vc = await imp('agent', 'verif-code.ts')
const v = await imp('src', 'lib', 'verification.ts')
const ag = await imp('src', 'lib', 'agent.ts')
const diff = await imp('src', 'lib', 'edition.ts')

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` : ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`.slice(0, 900) : ''}`)
  }
}
const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-test-outils-'))
const lignesNum = (n, f = (i) => `ligne ${i}`) => Array.from({ length: n }, (_, i) => f(i + 1)).join('\n') + '\n'

try {
  // ---------- 1. edit_file ----------
  console.log('1. edit_file')
  {
    const t = 'def a():\n    return 1\n\ndef b():\n    return 2\n'
    const e = ed.appliquerEdition(t, '    return 2', '    return 3')
    verifier('remplacement unique', e.ok && e.contenu === 'def a():\n    return 1\n\ndef b():\n    return 3\n' && e.plages[0][0] === 5, e)
    const m = ed.appliquerEdition('x = 1\ny = 2\nx = 1\n', 'x = 1', 'x = 9')
    verifier('plusieurs occurrences : refus, avec le nombre et les lignes', !m.ok && /2 fois/.test(m.erreur) && /lignes 1, 3/.test(m.erreur) && /replace_all/.test(m.erreur), m)
    const tout = ed.appliquerEdition('x = 1\ny = 2\nx = 1\n', 'x = 1', 'x = 9', true)
    verifier('replace_all : toutes les occurrences', tout.ok && tout.contenu === 'x = 9\ny = 2\nx = 9\n' && tout.remplacements === 2, tout)
    const chev = ed.appliquerEdition('aaa', 'aa', 'b')
    verifier('occurrences chevauchantes comptées (« aa » dans « aaa » : pas unique)', !chev.ok && /2 fois/.test(chev.erreur), chev)
    const dollar = ed.appliquerEdition('prix = 0\n', 'prix = 0', 'prix = "$& $1 $$"')
    verifier('« $& », « $1 », « $$ » écrits tels quels', dollar.ok && dollar.contenu === 'prix = "$& $1 $$"\n', dollar)
    const suppr = ed.appliquerEdition('a\nb\nc\n', 'b\n', '')
    verifier('new_string vide : passage supprimé', suppr.ok && suppr.contenu === 'a\nc\n', suppr)
    verifier('old_string vide : refus (write_file)', !ed.appliquerEdition('a', '', 'b').ok && /write_file/.test(ed.appliquerEdition('a', '', 'b').erreur))
    verifier('old_string = new_string : refus', !ed.appliquerEdition('a', 'a', 'a').ok)
  }
  {
    // Introuvable : les lignes les plus proches, avec leur numéro
    const t = lignesNum(400, (i) => (i === 200 ? '    total = calculer_total(panier, remise=0.1)' : `    valeur_${i} = fonction_${i}(${i})`))
    const e = ed.appliquerEdition(t, '    total = calculer_total(panier, remise=0.2)', 'x')
    verifier('introuvable : lignes les plus proches avec leur numéro', !e.ok && /Passage introuvable/.test(e.erreur) && /\b200│ {5}total = calculer_total\(panier, remise=0\.1\)/.test(e.erreur) && /start_line=199/.test(e.erreur), e.erreur)
    const indent = ed.appliquerEdition('def f():\n\treturn 1\n', 'def f():\n    return 1', 'x')
    verifier('introuvable : indentation différente signalée', !indent.ok && /indentation diffère/.test(indent.erreur), indent.erreur)
    const nums = ed.appliquerEdition('a = 1\nb = 2\n', '1│ a = 1\n2│ b = 2', 'x')
    verifier('introuvable : numéros de ligne recopiés signalés', !nums.ok && /numéros de ligne/.test(nums.erreur), nums.erreur)
    const rien = ed.appliquerEdition('abc\n', 'zzzzzzzzzz qqqqqqq', 'x')
    verifier('introuvable sans rien de ressemblant : le dit', !rien.ok && /Rien de ressemblant/.test(rien.erreur), rien.erreur)
    const t0 = performance.now()
    ed.appliquerEdition(lignesNum(50_000, (i) => `ligne de code numéro ${i} avec du texte`), 'une ligne qui ne\nse trouve nulle part\ndans ce fichier', 'x')
    verifier('introuvable sur 50 000 lignes : rapide', performance.now() - t0 < 1500, `${Math.round(performance.now() - t0)} ms`)
  }
  {
    // Fins de ligne
    const crlf = 'a\r\nb\r\nc\r\n'
    const e = ed.appliquerEdition(crlf, 'b\nc', 'B\nC\nD')
    verifier('CRLF : passage écrit en LF trouvé, CRLF gardé', e.ok && e.contenu === 'a\r\nB\r\nC\r\nD\r\n', JSON.stringify(e.contenu))
    const e2 = ed.appliquerEdition(crlf, 'b\r\nc', 'X')
    verifier('CRLF : passage écrit en CRLF trouvé aussi', e2.ok && e2.contenu === 'a\r\nX\r\n', JSON.stringify(e2.contenu))
    const lf = ed.appliquerEdition('a\nb\nc\n', 'a\r\nb', 'A\r\nB')
    verifier('LF : un passage en CRLF du modèle garde le LF du fichier', lf.ok && lf.contenu === 'A\nB\nc\n', JSON.stringify(lf.contenu))
    const mele = ed.appliquerEdition('a\r\nb\nc\r\n', 'b\nc', 'X\nY')
    verifier('fins de ligne mêlées : le reste du fichier intact', mele.ok && mele.contenu.startsWith('a\r\n') && mele.contenu.endsWith('\r\n'), JSON.stringify(mele.ok && mele.contenu))
    const une = ed.appliquerEdition('a\r\nb\r\n', 'b', 'b1\nb2')
    verifier('CRLF : nouvelles lignes d\'un passage d\'une ligne en CRLF', une.ok && une.contenu === 'a\r\nb1\r\nb2\r\n', JSON.stringify(une.ok && une.contenu))
  }
  {
    // Espaces en fin de ligne
    const t = 'def f():   \n    x = 1\t\n    return x\n'
    const e = ed.appliquerEdition(t, 'def f():\n    x = 1\n', 'def f():\n    x = 2\n')
    verifier('espaces en fin de ligne : tolérés si unique (et signalé)', e.ok && e.tolerance && e.contenu === 'def f():\n    x = 2\n    return x\n', JSON.stringify(e))
    const e2 = ed.appliquerEdition('x = 1  \ny = 2\n', 'x = 1\ny = 2', 'z')
    verifier('espaces en fin de ligne dans le fichier, pas dans old_string', e2.ok && e2.contenu === 'z\n', JSON.stringify(e2))
    const e3 = ed.appliquerEdition('x = 1 \nx = 1\t\n', 'x = 1  ', 'y')
    verifier('tolérance refusée si la correspondance n\'est pas unique', !e3.ok, JSON.stringify(e3))
    verifier('résumé de la modification : lignes numérotées et contexte', /Modifié : f\.py \(1 remplacement, trouvé en ignorant les espaces/.test(ed.resumeEdition('f.py', e)) && /2│ {5}x = 2/.test(ed.resumeEdition('f.py', e)), ed.resumeEdition('f.py', e))
  }
  {
    // Guillemets typographiques, tirets Unicode, espaces insécables : tolérés si uniques
    const courbes = ed.appliquerEdition('const s = “bonjour”\n', 'const s = "bonjour"', 'const s = "salut"')
    verifier('guillemets courbes dans le fichier, ASCII dans old_string', courbes.ok && courbes.tolerance === 'les guillemets, tirets ou espaces spéciaux' && courbes.contenu === 'const s = "salut"\n', JSON.stringify(courbes))
    const inverse = ed.appliquerEdition('const s = "bonjour"\n', 'const s = “bonjour”', 'const s = "salut"')
    verifier('guillemets courbes dans old_string, ASCII dans le fichier', inverse.ok && inverse.contenu === 'const s = "salut"\n', JSON.stringify(inverse))
    const tiret = ed.appliquerEdition('x = a — b\n', 'x = a - b', 'x = 0')
    verifier('tiret cadratin toléré', tiret.ok && tiret.contenu === 'x = 0\n', JSON.stringify(tiret))
    const insec = ed.appliquerEdition('a = 1 + 2\n', 'a = 1 + 2', 'a = 3')
    verifier('espace insécable toléré', insec.ok && insec.contenu === 'a = 3\n', JSON.stringify(insec))
    // Le reste du fichier garde ses vrais caractères (seul le passage visé change)
    const garde = ed.appliquerEdition('let a = “gardé”\nlet b = "cible"\n', 'let b = "cible"', 'let b = "ok"')
    verifier('les autres caractères spéciaux du fichier sont gardés', garde.ok && garde.contenu === 'let a = “gardé”\nlet b = "ok"\n', JSON.stringify(garde))
    const exact = ed.appliquerEdition('x = "y"\n', 'x = "y"', 'x = "z"')
    verifier('correspondance exacte : aucune tolérance signalée', exact.ok && !exact.tolerance, JSON.stringify(exact))
  }
  {
    // Encodages
    const bom = Buffer.from('\ufeffprint("é")\n', 'utf8')
    const r = ed.editerOctets(bom, { old_string: 'print("é")', new_string: 'print("è")' }, 'x.py')
    verifier('UTF-8 avec BOM : BOM gardé', r.ok && r.octets.equals(Buffer.from('\ufeffprint("è")\n', 'utf8')), r)
    const u16 = Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('Write-Host "a"\r\nWrite-Host "b"\r\n', 'utf16le')])
    const r2 = ed.editerOctets(u16, { old_string: 'Write-Host "b"', new_string: 'Write-Host "c"' }, 'x.ps1')
    verifier('UTF-16 LE avec BOM (Windows) : encodage et CRLF gardés', r2.ok && r2.octets.equals(Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('Write-Host "a"\r\nWrite-Host "c"\r\n', 'utf16le')])), r2)
    const latin = Buffer.from([0x63, 0x61, 0x66, 0xe9, 0x0a])
    const r3 = ed.editerOctets(latin, { old_string: 'caf', new_string: 'the' }, 'l.txt')
    verifier('fichier Latin-1 (non UTF-8) : refusé, rien n\'est abîmé', !r3.ok && /UTF-8/.test(r3.output), r3)
    verifier('binaire : refusé', !ed.editerOctets(Buffer.from([1, 0, 2]), { old_string: 'a', new_string: 'b' }, 'b.bin').ok)
    verifier('paramètre new_string manquant : dit clairement', /new_string/.test(ed.editerOctets(Buffer.from('a'), { old_string: 'a' }, 'f').output))
    verifier('replace_all en texte (« true ») accepté', ed.editerOctets(Buffer.from('a a'), { old_string: 'a', new_string: 'b', replace_all: 'true' }, 'f').ok)
  }
  {
    // Sur le disque (pont de l'ordinateur)
    const f = path.join(TMP, 'app.py')
    writeFileSync(f, 'import os\r\n\r\ndef main():\r\n    print(os.getcwd())\r\n')
    const r = await fi.editerFichier(f, { old_string: '    print(os.getcwd())', new_string: '    print(os.listdir())' })
    verifier('editerFichier : fichier modifié, CRLF gardé, contenu entier renvoyé', r.ok && readFileSync(f, 'utf8') === 'import os\r\n\r\ndef main():\r\n    print(os.listdir())\r\n' && r.contenu === readFileSync(f, 'utf8'), r)
    const absent = await fi.editerFichier(path.join(TMP, 'absent.py'), { old_string: 'a', new_string: 'b' })
    verifier('editerFichier : fichier absent → write_file', !absent.ok && /introuvable/.test(absent.output) && /write_file/.test(absent.output), absent)
    const rate = await fi.editerFichier(f, { old_string: 'print(os.getcwd())', new_string: 'x' })
    verifier('editerFichier : échec sans toucher au fichier', !rate.ok && readFileSync(f, 'utf8').includes('os.listdir()'), rate)
    const ed2 = ed.editerOctets(Buffer.from('a\n'), { old_string: '', new_string: 'b' }, 'f', 'lab_write_file')
    verifier('labo : l\'outil d\'écriture proposé est lab_write_file', /lab_write_file/.test(ed2.output), ed2.output)
  }

  // ---------- 2. Vérification après édition ----------
  console.log('2. Vérification du fichier entier après édition')
  {
    const avant = ['import discord', '', 'client = discord.Client(intents=discord.Intents.default())', '', ...Array.from({ length: 30 }, (_, i) => `# ligne ${i}`), '@client.event', 'async def on_ready():', '    print("prêt")', '', 'client.run("x")', ''].join('\n')
    const e = ed.appliquerEdition(avant, 'client.run("x")', 'bot.run("x")')
    const rapport = await vc.verifierCode([{ nom: 'bot.py', langage: 'python', code: e.contenu, complet: true }])
    const n = v.noteFichierEcrit(rapport, 'edit_file')
    verifier('erreur introduite par l\'édition : trouvée dans le fichier entier (ligne 39)', /1 erreur/.test(n) && /ligne 39/.test(n) && /bot/.test(n), n)
    verifier('la note demande une correction ciblée (edit_file)', /Corrige-les avec edit_file/.test(n) && !/réécris le fichier en entier/.test(n), n)
    verifier('labo : la note propose lab_edit_file', /lab_edit_file/.test(v.noteFichierEcrit(rapport, 'lab_write_file')))
    const juste = ed.appliquerEdition(e.contenu, 'bot.run("x")', 'client.run("x")')
    verifier('correction par edit_file : plus d\'erreur', /aucune erreur/.test(v.noteFichierEcrit(await vc.verifierCode([{ nom: 'bot.py', langage: 'python', code: juste.contenu, complet: true }]))))
  }

  // ---------- 3. Sorties raccourcies ----------
  console.log('3. Sorties de commandes raccourcies')
  {
    const net = so.nettoyerSortie('\x1b[31mErreur\x1b[0m \x1b]0;titre\x07ok\r\n  0%\r 50%\r100% fini\nab\b\bxy\n')
    verifier('nettoyage : ANSI, CRLF, « \\r » (dernière version), retours arrière', net === 'Erreur ok\n100% fini\nxy\n', JSON.stringify(net))
    verifier('sortie courte : inchangée', so.compacterSortie('a\nb\nc').texte === 'a\nb\nc' && !so.compacterSortie('a').raccourci)
    const rep = Array(400).fill('Waiting for lock...').join('\n')
    const c = so.compacterSortie(rep)
    verifier('lignes répétées : une seule, avec ×N', c.texte.startsWith('Waiting for lock...  [×400]'), c.texte.slice(0, 200))
    const barres = Array.from({ length: 300 }, (_, i) => `   ━━━━━━━━━━━━━━━━━━━━ ${(i / 10).toFixed(1)}/30.0 MB 4.2 MB/s eta 0:00:0${i % 10}`).join('\n')
    const b = so.compacterSortie(`Downloading numpy-2.4.1.whl (30.0 MB)\n${barres}\nInstalling collected packages: numpy\nSuccessfully installed numpy-2.4.1`)
    verifier('barres de progression repliées (la dernière gardée)', /29\.9\/30\.0 MB.*\[barre de progression : 300 états repliés\]/.test(b.texte) && b.texte.length < 600, b.texte)
    // Longue sortie : 3 000 lignes de bruit, des erreurs au milieu, un résumé à la fin
    const lettres = (n) => { let t = ''; do { t += String.fromCharCode(97 + (n % 26)); n = Math.floor(n / 26) } while (n); return t }
    const bruit = Array.from({ length: 3000 }, (_, i) => `gyp info spawn args [ 'build', '--jobs', 'max', 'objet_${lettres(i * 7919)}' ]`)
    bruit[1200] = 'src/addon.cc:42:10: error: no member named \'Init\' in namespace \'Napi\''
    bruit[1201] = '   42 |   Napi::Init(env);'
    bruit[2100] = 'npm warn deprecated rimraf@3.0.2: Rimraf versions prior to v4 are no longer supported'
    bruit.push('npm error code 1', 'npm error command failed', 'npm error A complete log of this run can be found in: /x/.npm/_logs/debug.log')
    const g = so.compacterSortie(bruit.join('\n'), { aide: 'Sortie complète : /tmp/s.txt' })
    verifier('erreur du milieu gardée avec son contexte', /error: no member named 'Init'/.test(g.texte) && /Napi::Init\(env\)/.test(g.texte), g.texte)
    verifier('avertissement du milieu gardé', /npm warn deprecated rimraf/.test(g.texte))
    verifier('début et fin gardés', g.texte.includes("objet_a'") && /npm error A complete log/.test(g.texte))
    verifier('omissions signalées avec les numéros de lignes', /\[… \d+ lignes omises \(lignes \d+ à \d+\) …\]/.test(g.texte), g.texte.slice(0, 2000))
    verifier('note finale : taille d\'origine, comment lire la suite', /Sortie raccourcie par Lumen pour toi : 3003 lignes/.test(g.texte) && /\/tmp\/s\.txt/.test(g.texte))
    verifier(`≈ 4 000 caractères visés (${g.texte.length})`, g.texte.length < 5200, g.texte.length)
    // pytest -v : 300 tests, 2 échecs → les 2 FAILED (dans la liste et dans le résumé) et les lignes E
    const tests = Array.from({ length: 300 }, (_, i) => `tests/test_module_${String.fromCharCode(97 + (i % 26))}${i}.py::test_cas_${String.fromCharCode(97 + ((i * 3) % 26))} ${i === 40 || i === 250 ? 'FAILED' : 'PASSED'} [${String(Math.round((i / 300) * 100)).padStart(3)}%]`)
    const py = so.compacterSortie(['============================= test session starts ==============================', ...tests, '=================================== FAILURES ===================================', '___________________ test_cas_a ___________________', '    def test_cas_a():', '>       assert calcul(2) == 5', 'E       assert 4 == 5', 'E        +  where 4 = calcul(2)', '', 'tests/test_module_o40.py:12: AssertionError', '=========================== short test summary info ============================', 'FAILED tests/test_module_o40.py::test_cas_o - assert 4 == 5', 'FAILED tests/test_module_q250.py::test_cas_w - KeyError', '========================= 2 failed, 298 passed in 1.42s ========================='].join('\n'))
    verifier('pytest : les 2 tests FAILED de la liste gardés', /test_module_o40\.py::test_cas_\w FAILED/.test(py.texte) && /test_module_q250\.py::test_cas_\w FAILED/.test(py.texte), py.texte)
    verifier('pytest : lignes E et > gardées, résumé final gardé', /E {7}assert 4 == 5/.test(py.texte) && />\s+assert calcul/.test(py.texte) && /2 failed, 298 passed/.test(py.texte))
    // Trace Python entière, même au milieu de beaucoup de journal
    const journal = Array.from({ length: 800 }, (_, i) => `2026-12-11 10:00:${String(i % 60).padStart(2, '0')} INFO traitement du lot ${i} : ${(i * 37) % 1000} éléments`)
    const trace = ['Traceback (most recent call last):', '  File "/app/main.py", line 88, in <module>', '    main()', '  File "/app/main.py", line 80, in main', '    lot = charger(chemin)', '  File "/app/io.py", line 12, in charger', '    return json.load(f)', 'json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)']
    const tr = so.compacterSortie([...journal.slice(0, 400), ...trace, ...journal.slice(400)].join('\n'))
    verifier('trace Python gardée en entier (y compris les lignes File …)', trace.every((l) => tr.texte.includes(l)), tr.texte)
    // Beaucoup d'erreurs : plafond, les premières et les dernières gardées, le reste compté
    const beaucoup = so.compacterSortie(Array.from({ length: 2000 }, (_, i) => `src/f${i}.c:${i}:1: error: identificateur inconnu « x${i} » dans une expression assez longue pour peser`).join('\n'))
    verifier('2 000 lignes d\'erreur : plafonnées (≈ 10 000 caractères), début et fin gardés', beaucoup.texte.length < 12_500 && /f0\.c/.test(beaucoup.texte) && /f1999\.c/.test(beaucoup.texte) && /dont \d+ d'erreur/.test(beaucoup.texte), beaucoup.texte.length)
    const geante = so.compacterSortie(`{"donnees":"${'x'.repeat(100_000)}"}`)
    verifier('ligne géante coupée en son milieu', geante.texte.length < 2000 && /caractères …\]/.test(geante.texte), geante.texte.length)
    verifier('« 0 errors » n\'est pas une erreur', so.gravite('Compiled with 0 errors and 0 warnings') === 0 && so.gravite('TypeError: x is undefined') === 2 && so.gravite('npm warn deprecated glob') === 1)
    // sortiePourOutil : enregistre la sortie complète, l'interface garde la sortie entière
    const dossier = path.join(TMP, 'sorties')
    const s = await so.sortiePourOutil(bruit.join('\n'), { pied: '\n[code de sortie : 1]', enregistrer: (t) => fi.enregistrerSortie(t, dossier), outil: 'read_file', shell: 'posix' })
    const fichier = /Sortie complète \(lignes numérotées comme ci-dessus\) : (\S+)/.exec(s.output)?.[1]
    verifier('sortie complète enregistrée, lisible par read_file (mêmes numéros de ligne)', !!fichier && readFileSync(fichier, 'utf8').split('\n')[1200].includes("no member named 'Init'"), s.output.slice(-600))
    verifier('pied gardé à la fin (code de sortie)', s.output.endsWith('[code de sortie : 1]'))
    verifier('interface : la sortie entière (comme avant), pas la version raccourcie', s.complet && s.complet.length > 20_000 && s.complet.includes('objet_') && s.output.length < 6000, [s.complet?.length, s.output.length])
    const lue = await fi.lireFichier(fichier, { start_line: 1199, end_line: 1203 })
    verifier('lecture du passage omis par plage', lue.ok && /lignes 1199 à 1203 sur 3003/.test(lue.output) && /no member named/.test(lue.output), lue.output)
    const petite = await so.sortiePourOutil('\x1b[32mok\x1b[0m\n', { pied: '\n[code de sortie : 0]', outil: 'read_file', shell: 'posix' })
    verifier('sortie courte : nettoyée, sans « complet »', petite.output === 'ok\n[code de sortie : 0]' && !petite.complet, petite)
    const ps = so.aideSortie({ fichier: 'C:\\lumen\\sorties\\s.txt', outil: 'lab_read_file', lab: 'windows-vm', shell: 'powershell' })
    verifier('Windows (VM) : aide en PowerShell, lab_read_file', /lab_read_file \(lab « windows-vm »/.test(ps) && /Select-String/.test(ps), ps)
    // Collecte d'un processus : début et fin
    const col = so.collecteur(100, 50)
    for (let i = 0; i < 1000; i++) col.ajouter(`${i};`)
    const tx = col.texte()
    verifier('collecteur : le début et la fin gardés, le milieu compté', tx.startsWith('0;1;2;') && tx.endsWith('998;999;') && /caractères non conservés/.test(tx), tx)
  }

  // ---------- 4. read_file par plage ----------
  console.log('4. read_file par plage')
  {
    const t = lignesNum(1500, (i) => `const valeur${i} = ${i} // commentaire`)
    const x = ed.extraitLignes(t, undefined, undefined, 'gros.ts')
    verifier('sans plage : 400 lignes, total et suite indiqués', x.a === 400 && /\[gros\.ts : lignes 1 à 400 sur 1500\]/.test(x.texte) && /start_line=401/.test(x.texte), x.texte.slice(-300))
    const y = ed.extraitLignes(t, 700, 720, 'gros.ts')
    verifier('plage 700 à 720', y.de === 700 && y.a === 720 && y.texte.split('\n')[1] === 'const valeur700 = 700 // commentaire' && /780 lignes après/.test(y.texte), y.texte.slice(0, 200))
    const fin = ed.extraitLignes(t, 1490, undefined, 'gros.ts')
    verifier('jusqu\'à la fin', fin.a === 1500 && !/après celles-ci/.test(fin.texte))
    const neg = ed.extraitLignes(t, 1495, -2, 'gros.ts')
    verifier('end_line négatif : compté depuis la fin', neg.de === 1495 && neg.a === 1499, neg)
    verifier('start_line au-delà de la fin : le dit', /n'a que 1500 lignes/.test(ed.extraitLignes(t, 2000).texte))
    const larges = lignesNum(300, () => 'x'.repeat(200))
    const l = ed.extraitLignes(larges)
    verifier('30 Ko au plus', l.coupe && Buffer.byteLength(l.texte) < 31_500 && /30 Ko/.test(l.texte), [l.a, Buffer.byteLength(l.texte)])
    const court = 'a\nb\n'
    verifier('fichier court sans plage : tel quel, sans en-tête', ed.extraitLignes(court).texte === court)
    verifier('plage en texte (« 2 ») acceptée', ed.extraitLignes('a\nb\nc\n', '2', '2').texte.split('\n')[1] === 'b')
    verifier('CRLF : lignes sans « \\r »', !ed.extraitLignes('a\r\nb\r\n', 1, 2).texte.includes('\r'))
    const f = path.join(TMP, 'gros.ts')
    writeFileSync(f, t)
    const r = await fi.lireFichier(f, {})
    verifier('lireFichier : le modèle reçoit 400 lignes, l\'interface tout (comme avant)', r.ok && r.output.split('\n').length < 410 && r.complet === t, [r.output.length, r.complet?.length])
    const r2 = await fi.lireFichier(f, { start_line: 10, end_line: 12 })
    verifier('lireFichier avec plage : pas de « complet »', r2.ok && !r2.complet && /lignes 10 à 12 sur 1500/.test(r2.output))
    writeFileSync(path.join(TMP, 'petit.txt'), 'bonjour\n')
    const r3 = await fi.lireFichier(path.join(TMP, 'petit.txt'), {})
    verifier('lireFichier : fichier court, sortie identique à avant', r3.ok && r3.output === 'bonjour\n' && !r3.complet, r3)
    writeFileSync(path.join(TMP, 'b.bin'), Buffer.from([0, 1, 2]))
    verifier('lireFichier : binaire refusé', !(await fi.lireFichier(path.join(TMP, 'b.bin'), {})).ok)
  }

  // ---------- 5. list_dir ----------
  console.log('5. list_dir')
  {
    const d = path.join(TMP, 'projet')
    mkdirSync(path.join(d, 'node_modules'), { recursive: true })
    for (let i = 0; i < 250; i++) mkdirSync(path.join(d, 'node_modules', `paquet-${i}`))
    mkdirSync(path.join(d, '__pycache__'))
    writeFileSync(path.join(d, '__pycache__', 'a.pyc'), 'x')
    mkdirSync(path.join(d, 'src'))
    writeFileSync(path.join(d, 'package.json'), '{}')
    const r = await fi.listerDossier(d, {})
    verifier('node_modules et __pycache__ comptés, pas listés', /node_modules\/ {2}\(250 éléments, non listés\)/.test(r.output) && /__pycache__\/ {2}\(1 élément, non listés\)/.test(r.output) && /src\/\n/.test(r.output), r.output)
    const nm = await fi.listerDossier(path.join(d, 'node_modules'), {})
    verifier('dossier de 250 entrées : 100 montrées, le reste résumé', nm.output.split('\n').length === 102 && /\[… et 150 autres éléments non listés : 150 dossiers/.test(nm.output) && nm.complet?.split('\n').length === 251, nm.output.slice(-300))
    const petit = await fi.listerDossier(path.join(d, 'src'), {})
    verifier('petit dossier : sortie identique à avant', petit.output === `${path.join(d, 'src')}\n(dossier vide)` && !petit.complet, petit)
  }

  // ---------- 6. Définitions et validations ----------
  console.log('6. Définitions des outils et validations')
  {
    const noms = (l) => l.map((t) => t.function.name)
    verifier('edit_file, puis grep et glob ajoutés en dernier, ordre des autres inchangé', JSON.stringify(noms(ag.TOOLS)) === JSON.stringify(['set_working_dir', 'run_command', 'list_dir', 'read_file', 'write_file', 'open', 'screenshot', 'applescript', 'system_info', 'install_model', 'vpn', 'edit_file', 'grep', 'glob']), noms(ag.TOOLS))
    verifier('lab_edit_file ajouté en dernier, ordre des autres inchangé', JSON.stringify(noms(ag.LAB_TOOLS)) === JSON.stringify(['lab_run', 'lab_write_file', 'lab_read_file', 'lab_screenshot', 'lab_copy_in', 'android_adb', 'build_exe', 'lab_edit_file']), noms(ag.LAB_TOOLS))
    const edit = ag.TOOLS.find((t) => t.function.name === 'edit_file').function.parameters
    verifier('edit_file : path, old_string, new_string requis ; replace_all booléen', JSON.stringify(edit.required) === '["path","old_string","new_string"]' && edit.properties.replace_all.type === 'boolean')
    const rf = ag.TOOLS.find((t) => t.function.name === 'read_file').function.parameters
    verifier('read_file : start_line et end_line (nombres, optionnels)', rf.properties.start_line.type === 'number' && rf.properties.end_line.type === 'number' && JSON.stringify(rf.required) === '["path"]')
    const home = '/Users/u'
    const cwd = '/Users/u/projet'
    verifier('edit_file demande une validation (comme write_file)', ag.needsApproval('edit_file', { path: 'a.py' }, cwd, home, []) && ag.needsApproval('write_file', { path: 'a.py' }, cwd, home, []))
    verifier('« Toujours » vaut aussi pour edit_file', !ag.needsApproval('edit_file', { path: 'a.py' }, cwd, home, ['edit_file']))
    verifier('lab_edit_file : sans validation (labo isolé)', !ag.needsApproval('lab_edit_file', { lab: 'linux', path: 'a.py' }, cwd, home, []))
    const sorties = '/var/folders/x/T/lumen-sorties-u'
    verifier('relire une sortie complète enregistrée : sans validation', !ag.needsApproval('read_file', { path: `${sorties}/sortie-1.txt` }, cwd, home, [], false, sorties))
    verifier('… mais pas en sortant de ce dossier (« .. »)', ag.needsApproval('read_file', { path: `${sorties}/../../etc/passwd` }, cwd, home, [], false, sorties))
    verifier('… ni pour un autre outil', ag.needsApproval('edit_file', { path: `${sorties}/sortie-1.txt` }, cwd, home, [], false, sorties))
    verifier('consigne : edit_file pour modifier, write_file pour créer', /edit_file/.test(ag.consigneAction(false)) && /edit_file \(seulement le passage/.test(ag.agentSystemPrompt({ token: '', home, platform: 'darwin', shell: '/bin/zsh' })))
    const { wantsAction, wantsHostAction } = await imp('src', 'lib', 'intent.ts')
    const interdits = ["Tu as assez d'éléments. N'essaie plus d'adresses au hasard et n'exécute plus de commande : écris maintenant le rapport final.", 'ne lance pas le serveur', 'lance pas le vpn', 'explique sans rien installer', 'Réponds sans ouvrir Safari', 'ne lance surtout pas le VPN', 'n’ouvre rien, explique juste', 'tu ne supprimes rien', 'ne pas exécuter', 'ne le lance pas']
    const ordres = ['ouvre Safari', "n'oublie pas de lancer le serveur", 'ne ferme pas Safari et lance Firefox', 'Safari ne démarre pas', 'mon jeu ne se lance plus', 'ne me demande pas lance direct', "n'ouvre que le dossier photos", 'lance le VPN', 'mets-moi en Allemagne', 'supprime le fichier sans demander', "n'hésite pas à installer ce qu'il faut"]
    verifier('mode Agent : un ordre négatif ne l’active pas (« n’exécute plus de commande »)', !interdits.some((t) => wantsAction(t)), interdits.filter((t) => wantsAction(t)).join(' ; '))
    verifier('… écran du labo ouvert : pareil', !wantsHostAction('ne lance pas le VPN sur mon Mac', true) && wantsHostAction('ouvre Safari sur mon Mac', true))
    verifier('… mais un ordre, ou un problème à régler, l’active toujours', ordres.every((t) => wantsAction(t)), ordres.filter((t) => !wantsAction(t)).join(' ; '))
    const choix = (nom, args) => JSON.stringify(ag.corrigerChoix(nom, args))
    verifier('valeur de liste avec un signe de trop : corrigée (« linux> », « Linux », « windows-vm" »)', choix('lab_run', { lab: 'linux>', command: 'ls >x' }) === '{"lab":"linux","command":"ls >x"}' && choix('lab_run', { lab: ' Linux ' }) === '{"lab":"linux"}' && choix('lab_read_file', { lab: 'windows-vm"' }) === '{"lab":"windows-vm"}')
    verifier('… jamais devinée : une valeur inconnue part telle quelle, les autres arguments aussi', choix('lab_run', { lab: 'ubuntu' }) === '{"lab":"ubuntu"}' && choix('lab_run', { lab: '>' }) === '{"lab":">"}' && choix('run_command', { command: 'rm>' }) === '{"command":"rm>"}' && choix('outil_inconnu', { lab: 'linux>' }) === '{"lab":"linux>"}')
    verifier('lab_edit_file est un outil du labo', ag.LAB_TOOL_NAMES.has('lab_edit_file') && ag.TOOL_NAMES.has('edit_file'))
    const d = diff.diffEdition('a\nb\nc\nd\ne\nf', 'a\nb\nc\nX\ne\nf')
    verifier('aperçu de validation : avant / après avec contexte', JSON.stringify(d.map((l) => l.type + l.texte)) === JSON.stringify(['…1 ligne identique', ' b', ' c', '-d', '+X', ' e', ' f']), d)
  }
} finally {
  rmSync(TMP, { recursive: true, force: true })
}

console.log(`\n${ok} réussis, ${echecs.length} échecs`)
if (echecs.length) {
  for (const e of echecs) console.log(`  - ${e}`)
  process.exit(1)
}
