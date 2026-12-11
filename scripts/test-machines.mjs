// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mise en veille des machines de Lumen et « Ce qui occupe la mémoire » (agent/machines.ts, agent/winvm.ts,
 * agent/lab.ts, agent/occupation.ts) :
 *
 *   node scripts/test-machines.mjs
 *
 *  1. Logique de veille, avec de fausses machines : délai, réglage, outil en cours, machine occupée, attente d'une mise
 *     en veille par un outil qui arrive, délai 0 = jamais, machine inconnue refusée.
 *  2. « Ce qui occupe la mémoire » : lectures (tailles de top et docker, noms, verdict Flash-Next), résumé réel en
 *     lecture seule, et aucun moyen d'agir sur ce qui n'est pas à Lumen.
 *  3. Doublure de la VM Windows : un VRAI QEMU (mêmes options que winvm.ts) sur un disque jetable de 1 Go qui ne fait
 *     que démarrer le micrologiciel UEFI, dans un dossier temporaire, ports à part, faux ssh. Mise en veille (QEMU
 *     arrêté, mémoire rendue), reprise par le premier outil (écran identique, clavier vivant), veille automatique,
 *     refus quand un outil tourne ou que la fenêtre QEMU est ouverte, reprise impossible puis « Oublier la veille »,
 *     réinitialisation qui jette l'état.
 *  4. Doublure du labo Linux : un conteneur jetable créé depuis l'image locale lumen-lab-linux (jamais téléchargée,
 *     --pull never), sous un autre nom ; refus tant qu'une commande tourne, mise en veille, fichiers gardés, relance
 *     par le premier outil ; supprimé à la fin.
 *  5. Les vraies machines n'ont pas bougé (même PID de QEMU, même démarrage du conteneur, aucun fichier de veille).
 * Sans QEMU ou sans l'image locale, les parties 3 et 4 sont sautées (dit). Aucun téléchargement, aucun modèle.
 */
import './ts-ext.mjs'
import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { chmodSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, truncateSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const RACINE = fileURLToPath(new URL('..', import.meta.url))
const VRAI_HOME = os.homedir()
const TMP = mkdtempSync(path.join(os.tmpdir(), 'lumen-machines-'))
const VM = path.join(TMP, 'vm')
const PREFIXE = 'lumen-essai-machines'
const CTR = `${PREFIXE}-linux`
const QEMU = '/opt/homebrew/bin/qemu-system-aarch64'
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

// Tout pointe vers les doublures AVANT d'importer les modules (chemins lus au chargement)
mkdirSync(path.join(TMP, 'home'), { recursive: true })
process.env.HOME = path.join(TMP, 'home')
process.env.LUMEN_ETAT_DIR = path.join(TMP, 'etat')
process.env.LUMEN_WINVM_DIR = VM
process.env.LUMEN_WINVM_SSH_PORT = '31122'
process.env.LUMEN_WINVM_PORT_BASE = '31100'
process.env.LUMEN_WINVM_RAM_GO = '1'
process.env.LUMEN_QEMU = QEMU
process.env.LUMEN_SSH = path.join(TMP, 'faux-ssh')
process.env.LUMEN_LABO_PREFIXE = PREFIXE

let ok = 0
const echecs = []
function verifier(nom, cond, detail = '') {
  if (cond) {
    ok++
    console.log(`  ok  ${nom}`)
  } else {
    echecs.push(nom)
    console.log(`  ÉCHEC  ${nom}${detail ? ` — ${String(detail).slice(0, 400)}` : ''}`)
  }
}
const sh = (cmd, args) => spawnSync(cmd, args, { encoding: 'utf8', timeout: 60_000 })
const imp = (...p) => import(pathToFileURL(path.join(RACINE, ...p)).href)
const erreurDe = async (p) => p.then(() => null, (e) => e)

// ---------- Les vraies machines, notées avant tout essai (lecture seule) ----------
const vraiQemu = sh('pgrep', ['-f', 'qemu-system-aarch64 -name Lumen Labo Windows -machine']).stdout.trim().split('\n').filter(Boolean)
const vraiCtr = sh('docker', ['inspect', '--format', '{{.State.StartedAt}} {{.State.Running}}', 'lumen-lab-linux']).stdout.trim()
const vraiEtatVm = path.join(VRAI_HOME, '.lumen', 'windows-vm', 'state.json')
const vraiEtatVmAvant = existsSync(vraiEtatVm) ? statSync(vraiEtatVm).mtimeMs : null

// =====================================================================================================================
console.log('\n1. Logique de veille (fausses machines)')
const ma = await imp('agent', 'machines.ts')
{
  const journal = []
  const faux = (id, o = {}) => {
    const m = { allumee: true, occupe: null, dort: 0, ...o }
    ma.enregistrerMachine({
      id,
      nom: `Fausse ${id}`,
      eveillee: async () => m.allumee,
      occupee: async (manuel) => (manuel && m.occupeAuto ? null : m.occupe),
      endormir: async () => {
        journal.push(id)
        if (m.dort) await sleep(m.dort)
        m.allumee = false
      },
    })
    return m
  }
  const a = faux('essai-a')
  const b = faux('essai-b', { occupe: 'une commande tourne encore (serveur.py)' })
  const c = faux('essai-c', { occupeAuto: true, occupe: 'fenêtre ouverte' })
  verifier('délai par défaut : 15 min', (await ma.delaiVeille()) === 15)
  const t0 = Date.now()
  ma._reinitialiser(t0)
  await ma.verifierVeille(t0 + 14 * 60_000)
  verifier('rien avant le délai', journal.length === 0, journal)
  await ma.verifierVeille(t0 + 16 * 60_000)
  verifier('après le délai : la machine inutilisée est endormie', journal.includes('essai-a') && !a.allumee, journal)
  verifier('machine occupée : pas endormie, la raison est notée', !journal.includes('essai-b') && /commande tourne/.test((await ma.etatVeille()).machines['essai-b'].note?.texte ?? ''))
  verifier('fenêtre ouverte : pas endormie automatiquement', !journal.includes('essai-c'))
  verifier('note « En veille depuis… » pour la machine endormie', /En veille depuis/.test((await ma.etatVeille()).machines['essai-a'].note?.texte ?? ''))

  // Un outil en cours garde la machine éveillée
  journal.length = 0
  a.allumee = true
  ma._reinitialiser(t0)
  let finir
  const outil = ma.pendant('essai-a', () => new Promise((r) => (finir = r)))
  await ma.verifierVeille(Date.now() + 60 * 60_000)
  verifier('outil en cours : jamais endormie', !journal.includes('essai-a'))
  finir('fait')
  verifier('pendant() rend le résultat de l’outil', (await outil) === 'fait')

  // Un outil qui arrive pendant une mise en veille attend qu'elle finisse, puis s'exécute
  journal.length = 0
  a.allumee = true
  a.dort = 300
  ma._reinitialiser(t0)
  const tour = ma.verifierVeille(Date.now() + 60 * 60_000)
  await sleep(50)
  const ordre = []
  const tard = ma.pendant('essai-a', async () => ordre.push(a.allumee ? 'allumée' : 'endormie'))
  await Promise.all([tour, tard])
  verifier('outil arrivé pendant la mise en veille : attend sa fin (puis relance la machine lui-même)', journal.includes('essai-a') && ordre[0] === 'endormie', `${journal} ${ordre}`)
  a.dort = 0

  // Bouton : refusé si occupé (commande), accepté si seulement « fenêtre ouverte » (raison automatique)
  const e1 = await erreurDe(ma.endormirMaintenant('essai-b'))
  verifier('bouton refusé quand une commande tourne', /n'est pas mise en veille : une commande tourne/.test(e1?.message ?? ''), e1?.message)
  c.allumee = true
  verifier('bouton accepté malgré la fenêtre ouverte (choix de l’utilisateur)', (await erreurDe(ma.endormirMaintenant('essai-c'))) === null && !c.allumee)
  const e2 = await erreurDe(ma.endormirMaintenant('n8n'))
  verifier('machine inconnue (n8n) : refusée', /Machine inconnue/.test(e2?.message ?? ''), e2?.message)
  const e3 = await erreurDe(ma.endormirMaintenant('single-node-wazuh.indexer-1'))
  verifier('machine inconnue (Wazuh) : refusée', /Machine inconnue/.test(e3?.message ?? ''))

  // Délai réglable, 0 = jamais
  verifier('réglage enregistré (30 min)', (await ma.reglerVeille(30)) === 30 && (await ma.delaiVeille()) === 30)
  verifier('réglage dans LUMEN_ETAT_DIR (jamais ~/.lumen)', existsSync(path.join(TMP, 'etat', 'machines.json')) && !existsSync(path.join(VRAI_HOME, '.lumen', 'machines.json')))
  verifier('réglage invalide refusé', (await erreurDe(ma.reglerVeille(-3))) !== null && (await erreurDe(ma.reglerVeille('beaucoup'))) !== null)
  await ma.reglerVeille(0)
  journal.length = 0
  a.allumee = true
  ma._reinitialiser(t0)
  await ma.verifierVeille(Date.now() + 24 * 3600_000)
  verifier('délai 0 : jamais de mise en veille', journal.length === 0)
  // Les fausses machines s'éteignent pour la suite (elles restent inscrites mais ne font plus rien)
  a.allumee = b.allumee = c.allumee = false
}

// =====================================================================================================================
console.log('\n2. « Ce qui occupe la mémoire » (lecture seule)')
const oc = await imp('agent', 'occupation.ts')
const lab = await imp('agent', 'lab.ts')
const vm = await imp('agent', 'winvm.ts')
{
  verifier('tailles de top', oc.tailleTop('15G') === 15 * 2 ** 30 && oc.tailleTop('1776M') === 1776 * 2 ** 20 && oc.tailleTop('784K') === 784 * 1024 && oc.tailleTop('0B') === 0 && oc.tailleTop('2.5G+') === 2.5 * 2 ** 30)
  verifier('tailles de docker stats', oc.tailleDocker('1.707GiB ') === Math.round(1.707 * 2 ** 30) && oc.tailleDocker('447.2MiB') === Math.round(447.2 * 2 ** 20) && oc.tailleDocker('10.7MiB / 8GiB') === Math.round(10.7 * 2 ** 20))
  const q = oc.nomProgramme('/opt/homebrew/bin/qemu-system-aarch64 -name Lumen Labo Windows -machine virt', 42, 42)
  verifier('le QEMU de Lumen reconnu à son PID (pas à son nom)', q.machine === 'windows-vm' && q.lumen === true)
  const q2 = oc.nomProgramme('/opt/homebrew/bin/qemu-system-aarch64 -name Lumen Labo Windows -machine virt', 42, null)
  verifier('un QEMU qui n’est pas celui de Lumen : nommé, sans bouton', !q2.machine && /Lumen Labo Windows/.test(q2.nom), q2.nom)
  verifier('applications regroupées (Chrome et ses aides)', oc.nomProgramme('/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Helpers/Google Chrome Helper (Renderer).app/Contents/MacOS/x', 1, null).nom === 'Google Chrome')
  verifier('OrbStack reconnu', /OrbStack/.test(oc.nomProgramme('/Applications/OrbStack.app/Contents/Frameworks/OrbStack Helper.app/Contents/MacOS/OrbStack Helper', 1, null).nom))
  const v = (pression, swapGo, dispoGo, debitMo = null) =>
    oc.verdictFlashNext({ pression, swap: { utilise: swapGo * 2 ** 30, total: 0, ecritDepuisDemarrage: 0, parMinute: debitMo === null ? null : debitMo * 2 ** 20 }, disponible: dispoGo * 2 ** 30 }).niveau
  verifier('Flash-Next : à l’aise sans swap ni pression', v('normale', 0.5, 12) === 'ok')
  verifier('Flash-Next : attention avec 10 Go de swap', v('normale', 10, 12) === 'attention')
  verifier('Flash-Next : attention si peu de mémoire disponible', v('normale', 0, 3) === 'attention')
  verifier('Flash-Next : ralenti quand le Mac swappe en ce moment', v('normale', 10, 12, 900) === 'ralenti')
  verifier('Flash-Next : ralenti sous pression critique', v('critique', 0, 12) === 'ralenti')
  const t = Date.now()
  const r = await oc.occupationMemoire(false)
  verifier(`résumé réel en ${Date.now() - t} ms (sysctl + vm_stat seulement)`, Date.now() - t < 1500 && r.total > 0 && r.swap.total >= 0 && ['normale', 'tendue', 'critique'].includes(r.pression), JSON.stringify(r).slice(0, 300))
  verifier('résumé : ni programmes ni conteneurs (mesures lourdes seulement sur demande)', !r.programmes && !r.conteneurs)

  // Aucune action possible sur ce qui n'est pas à Lumen
  const src = readFileSync(path.join(RACINE, 'agent', 'occupation.ts'), 'utf8').replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, '')
  verifier('occupation.ts ne contient aucune commande qui arrête ou modifie', !/['"](stop|kill|pause|unpause|rm|restart|quit|down|update)['"]|process\.kill|\bqmp\b|endormir/.test(src))
  verifier('occupation.ts ne lance que des commandes de lecture', [...src.matchAll(/exec\('([\w-]+)'/g)].every((m) => ['sysctl', 'vm_stat', 'top', 'ps', 'docker'].includes(m[1])) && [...src.matchAll(/exec\('docker', \['(\w+)'/g)].every((m) => ['ps', 'stats'].includes(m[1])))
  const srcMa = readFileSync(path.join(RACINE, 'agent', 'machines.ts'), 'utf8')
  verifier('machines.ts ne connaît aucun conteneur ni programme (il n’endort que ce qui s’est inscrit)', !/docker|orbstack|qemu-system|n8n|wazuh/i.test(srcMa.replace(/\/\*[\s\S]*?\*\//g, '')))
  verifier('seules les machines de Lumen sont inscrites', JSON.stringify(Object.keys((await ma.etatVeille()).machines).filter((k) => !k.startsWith('essai-')).sort()) === JSON.stringify(['lab-android', 'lab-linux', 'windows-vm']))
  const e4 = await erreurDe(lab.labAction('veille', 'n8n', null, () => {}))
  verifier('labAction « veille » sur n8n : refusée (Labo inconnu)', /Labo inconnu/.test(e4?.message ?? ''), e4?.message)
  const e5 = await erreurDe(lab.labAction('veille', 'single-node-wazuh.manager-1', null, () => {}))
  verifier('labAction « veille » sur Wazuh : refusée', /Labo inconnu/.test(e5?.message ?? ''))
  verifier('essai : conteneurs de Lumen sous un autre préfixe (jamais les vrais)', lab.conteneursLumen().every((c) => c.nom.startsWith(`${PREFIXE}-`)))
  verifier('essai : dossier de la VM = dossier temporaire', vm.VM_DIR === VM && vm.VM_SSH_PORT === 31122)
}

// =====================================================================================================================
console.log('\n3. Doublure de la VM Windows (vrai QEMU, disque jetable, micrologiciel UEFI seul)')
const avecQemu = existsSync(QEMU) && existsSync('/opt/homebrew/share/qemu/edk2-arm-vars.fd') && process.arch === 'arm64'
const mesures = {}
if (!avecQemu) console.log('  (sautée : QEMU ou son micrologiciel absent)')
else {
  mkdirSync(VM, { recursive: true })
  execFileSync(path.join(path.dirname(QEMU), 'qemu-img'), ['create', '-q', '-f', 'qcow2', path.join(VM, 'disk.qcow2'), '1G'])
  execFileSync(path.join(path.dirname(QEMU), 'qemu-img'), ['snapshot', '-c', 'propre', path.join(VM, 'disk.qcow2')])
  copyFileSync('/opt/homebrew/share/qemu/edk2-arm-vars.fd', path.join(VM, 'efi-vars.fd'))
  writeFileSync(path.join(VM, 'state.json'), JSON.stringify({ phase: 'ready', license: 'essai', network: true, pwsh: true }))
  // Faux ssh : répond « ok » seulement si la doublure tourne vraiment (QMP query-status = running)
  writeFileSync(
    process.env.LUMEN_SSH,
    `#!/usr/bin/env python3
import json, os, socket, sys, time
d = os.environ['LUMEN_WINVM_DIR']
def statut():
    for _ in range(15):
        try:
            s = socket.socket(socket.AF_UNIX); s.settimeout(3); s.connect(os.path.join(d, 'qmp.sock'))
            f = s.makefile('rw'); f.readline()
            f.write('{"execute":"qmp_capabilities"}\\n'); f.flush()
            f.write('{"execute":"query-status"}\\n'); f.flush()
            while True:
                m = json.loads(f.readline())
                r = m.get('return')
                if isinstance(r, dict) and 'status' in r: return r['status']
        except Exception:
            time.sleep(0.2)
    return None
if statut() == 'running':
    if 'echo ok' in sys.argv[-1]: print('ok')
    sys.exit(0)
print('ssh: connect to host 127.0.0.1 port 31122: Connection refused', file=sys.stderr)
sys.exit(255)
`,
  )
  chmodSync(process.env.LUMEN_SSH, 0o755)
  const pidVm = () => {
    try {
      return Number(readFileSync(path.join(VM, 'qemu.pid'), 'utf8'))
    } catch {
      return 0
    }
  }
  const vivant = (pid) => pid > 0 && sh('ps', ['-p', String(pid), '-o', 'comm=']).stdout.includes('qemu-system')
  const empreinte = (pid) => oc.tailleTop(sh('top', ['-l', '1', '-pid', String(pid), '-stats', 'mem']).stdout.trim().split('\n').pop() ?? '0')
  const taper = async (texte) => {
    for (const ch of texte) {
      const code = ch === ' ' ? 'Space' : ch === '\n' ? 'Enter' : /\d/.test(ch) ? `Digit${ch}` : `Key${ch.toUpperCase()}`
      await vm.vmInput({ type: 'key', code, key: ch })
      await sleep(40)
    }
  }
  try {
    let t = Date.now()
    await vm.startVm()
    const pid1 = pidVm()
    verifier(`démarrage de la doublure (${Date.now() - t} ms), nommée « (essai) »`, vivant(pid1) && sh('ps', ['-p', String(pid1), '-o', 'args=']).stdout.includes('Lumen Labo Windows (essai)'))
    // Le micrologiciel démarre puis affiche son shell : on attend un écran stable (au curseur clignotant près)
    const stable = async (maxMs = 40_000) => {
      const t0 = Date.now()
      const vus = []
      while (Date.now() - t0 < maxMs) {
        vus.push({ t: Date.now(), e: (await vm.vmScreen())?.toString('base64') })
        const recents = vus.filter((v) => Date.now() - v.t <= 4000)
        if (Date.now() - t0 > 4000 && new Set(recents.map((v) => v.e)).size <= 2) return true
        await sleep(400)
      }
      return false
    }
    verifier('shell UEFI de la doublure affiché (écran stable)', await stable())
    await taper('echo lumen')
    await sleep(500)
    // Le curseur du shell UEFI clignote : deux captures, curseur allumé et éteint
    const ecransAvant = [await vm.vmScreen()]
    await sleep(700)
    ecransAvant.push(await vm.vmScreen())
    mesures.avant = empreinte(pid1)
    verifier(`empreinte mémoire de la doublure avant la veille : ${(mesures.avant / 2 ** 20).toFixed(0)} Mo`, mesures.avant > 50 * 2 ** 20)

    // ---- mise en veille par le bouton
    t = Date.now()
    await ma.endormirMaintenant('windows-vm')
    mesures.veilleMs = Date.now() - t
    const st = JSON.parse(readFileSync(path.join(VM, 'state.json'), 'utf8'))
    mesures.fichier = statSync(path.join(VM, 'veille.etat')).blocks * 512
    verifier(`mise en veille en ${mesures.veilleMs} ms : QEMU arrêté (toute sa mémoire rendue)`, !vivant(pid1) && !pidVm())
    verifier(`état enregistré : veille.etat (${(mesures.fichier / 2 ** 20).toFixed(0)} Mo sur le disque), machine versionnée`, existsSync(path.join(VM, 'veille.etat')) && /^virt-\d+\.\d+$/.test(st.veille?.machine ?? '') && st.veille?.memMo === 1024, JSON.stringify(st.veille))
    verifier('pas de fichier .part laissé', !existsSync(path.join(VM, 'veille.etat.part')))
    const s1 = await vm.vmStatus()
    verifier('état « en veille » pour l’interface', s1.state === 'off' && s1.veille && s1.veille.octets === mesures.fichier)
    const e6 = await erreurDe(vm.vmInput({ type: 'key', code: 'KeyA', key: 'a' }))
    verifier('écran piloté pendant la veille : message clair, rien ne démarre', /en veille/.test(e6?.message ?? '') && !pidVm())

    // ---- le premier outil attend la reprise, transparente
    t = Date.now()
    const r = await lab.labTool('lab_screenshot', { lab: 'windows-vm' }, TMP)
    mesures.repriseMs = Date.now() - t
    verifier(`le premier outil reprend la machine (${mesures.repriseMs} ms, capture comprise) et le dit en une ligne`, r.ok && /^\[Windows \(VM\) sorti de veille en \d+ s/.test(r.output) && typeof r.image === 'string', r.output)
    verifier('fichier d’état supprimé dès la reprise (il ne peut plus resservir)', !existsSync(path.join(VM, 'veille.etat')) && !JSON.parse(readFileSync(path.join(VM, 'state.json'), 'utf8')).veille)
    let ecranApres = null
    let pareil = false
    for (let i = 0; i < 8 && !pareil; i++) {
      ecranApres = await vm.vmScreen()
      pareil = !!ecranApres && ecransAvant.some((e) => e && e.equals(ecranApres))
      if (!pareil) await sleep(250)
    }
    if (!pareil && process.env.LUMEN_ESSAI_ECRANS) {
      ecransAvant.forEach((e, i) => e && writeFileSync(path.join(process.env.LUMEN_ESSAI_ECRANS, `avant-${i}.png`), e))
      if (ecranApres) writeFileSync(path.join(process.env.LUMEN_ESSAI_ECRANS, 'apres.png'), ecranApres)
    }
    verifier('écran identique après la reprise (« echo lumen » toujours tapé ; au clignotement du curseur près)', pareil)
    await taper(' 42\n')
    await sleep(800)
    const ecranVivant = await vm.vmScreen()
    verifier('machine vivante après la reprise (le shell répond au clavier)', !!ecranVivant && !ecranVivant.equals(ecranApres))
    mesures.apres = empreinte(pidVm())

    // ---- veille automatique : refus pendant un outil, si la fenêtre QEMU est ouverte, puis mise en veille
    await ma.reglerVeille(1)
    ma._reinitialiser(Date.now() - 2 * 60_000)
    let finir
    const outil = ma.pendant('windows-vm', () => new Promise((res) => (finir = res)))
    await ma.verifierVeille(Date.now() + 5 * 60_000)
    verifier('veille automatique : jamais pendant un outil', vivant(pidVm()))
    finir()
    await outil
    await vm.vmAction('vm-window', true, () => {})
    ma._reinitialiser(Date.now() - 2 * 60_000)
    await ma.verifierVeille(Date.now() + 5 * 60_000)
    verifier('veille automatique : pas quand la fenêtre QEMU est ouverte', vivant(pidVm()) && /fenêtre QEMU/.test((await ma.etatVeille()).machines['windows-vm'].note?.texte ?? ''))
    await vm.vmAction('vm-window', false, () => {})
    // Un autre Lumen (serveur d'aperçu…) s'en est servi il y a 30 s : sa marque d'activité la garde éveillée
    ma._reinitialiser(Date.now() - 2 * 60_000)
    writeFileSync(path.join(VM, 'activite'), 'autre Lumen')
    await ma.verifierVeille(Date.now() + 30_000)
    verifier('veille automatique : pas quand un autre Lumen s’en est servi récemment (marque partagée)', vivant(pidVm()))
    ma._reinitialiser(Date.now() - 2 * 60_000)
    await ma.verifierVeille(Date.now() + 5 * 60_000)
    verifier('veille automatique après le délai sans usage', !pidVm() && existsSync(path.join(VM, 'veille.etat')) && /En veille depuis/.test((await ma.etatVeille()).machines['windows-vm'].note?.texte ?? ''))
    await ma.reglerVeille(0)

    // ---- reprise impossible (état abîmé) : QEMU arrêté, état gardé, message ; « Oublier la veille » puis démarrage normal
    truncateSync(path.join(VM, 'veille.etat'), 4096)
    const e7 = await erreurDe(vm.startVm())
    const s2 = await vm.vmStatus()
    verifier('reprise impossible : erreur claire, état gardé, aucun QEMU laissé', /n'a pas pu reprendre/.test(e7?.message ?? '') && existsSync(path.join(VM, 'veille.etat')) && !pidVm() && !!s2.veilleErreur, e7?.message)
    await vm.vmAction('vm-veille-oublier', null, () => {})
    verifier('« Oublier la veille » : état supprimé', !existsSync(path.join(VM, 'veille.etat')) && !(await vm.vmStatus()).veilleErreur)
    await vm.startVm()
    verifier('puis démarrage normal', vivant(pidVm()))

    // ---- réinitialisation pendant la veille : l'état enregistré ne correspond plus au disque, il est jeté
    await ma.endormirMaintenant('windows-vm')
    await vm.resetVm()
    verifier('réinitialiser jette l’état de veille', !existsSync(path.join(VM, 'veille.etat')) && !JSON.parse(readFileSync(path.join(VM, 'state.json'), 'utf8')).veille)
  } catch (e) {
    verifier('doublure de la VM sans erreur', false, e.stack)
  } finally {
    await vm.deleteVm().catch(() => {})
    verifier('doublure de la VM arrêtée et supprimée', !pidVm() && !existsSync(path.join(VM, 'disk.qcow2')))
  }
}

// =====================================================================================================================
console.log('\n4. Doublure du labo Linux (conteneur jetable depuis l’image locale)')
const tag = (() => {
  const h = createHash('sha256')
  for (const f of ['linux.Dockerfile', 'entrypoint.sh']) h.update(readFileSync(path.join(RACINE, 'lab', f)))
  return `lumen-lab-linux:${h.digest('hex').slice(0, 12)}`
})()
const avecImage = sh('docker', ['image', 'inspect', '--format', '{{.Id}}', tag]).status === 0
if (!avecImage) console.log(`  (sautée : image locale ${tag} absente — rien n'est téléchargé)`)
else {
  const ws = path.join(TMP, 'home', 'Lumen Labo', 'linux')
  mkdirSync(ws, { recursive: true })
  sh('docker', ['rm', '-f', CTR])
  try {
    // Même nom, mais /workspace d'un autre Lumen : jamais endormi par celui-ci
    const autre = path.join(TMP, 'autre-lumen')
    mkdirSync(autre, { recursive: true })
    sh('docker', ['run', '-d', '--pull', 'never', '--name', CTR, '--label', 'lumen.lab=linux', '--label', `lumen.image=${tag}`, '--memory', '512m', '-v', `${autre}:/workspace`, tag])
    await sleep(1000)
    const e9 = await erreurDe(ma.endormirMaintenant('lab-linux'))
    verifier('conteneur d’un autre Lumen (autre /workspace) : jamais endormi', !!e9 && sh('docker', ['inspect', '--format', '{{.State.Running}}', CTR]).stdout.trim() === 'true', e9?.message)
    sh('docker', ['rm', '-f', CTR])
    const run = sh('docker', ['run', '-d', '--pull', 'never', '--name', CTR, '--hostname', 'labo-essai', '--label', 'lumen.lab=linux', '--label', `lumen.image=${tag}`, '--memory', '1g', '--security-opt', 'no-new-privileges', '-v', `${ws}:/workspace`, tag])
    verifier('conteneur jetable créé depuis l’image locale (--pull never)', run.status === 0, run.stderr)
    await sleep(1500)
    sh('docker', ['exec', CTR, 'sh', '-c', 'echo gardé > /root/marque.txt && echo partagé > /workspace/partage.txt'])
    // Une commande qui tourne : refus
    sh('docker', ['exec', '-d', CTR, 'sh', '-c', 'exec sleep 300'])
    await sleep(500)
    const e8 = await erreurDe(ma.endormirMaintenant('lab-linux'))
    verifier('refus tant qu’une commande tourne (et elle est nommée)', /une commande tourne encore \(sleep 300\)/.test(e8?.message ?? ''), e8?.message)
    verifier('…et le conteneur tourne toujours', sh('docker', ['inspect', '--format', '{{.State.Running}}', CTR]).stdout.trim() === 'true')
    sh('docker', ['exec', CTR, 'sh', '-c', 'for d in /proc/[0-9]*; do [ "$(tr "\\0" " " < $d/cmdline 2>/dev/null)" = "sleep 300 " ] && kill ${d#/proc/}; done; true'])
    await sleep(500)
    const memAvant = oc.tailleDocker(sh('docker', ['stats', '--no-stream', '--format', '{{.MemUsage}}', CTR]).stdout.split('/')[0])
    mesures.conteneur = memAvant
    let t = Date.now()
    await ma.endormirMaintenant('lab-linux')
    verifier(`mis en veille en ${Date.now() - t} ms (il occupait ${(memAvant / 2 ** 20).toFixed(1)} Mo)`, sh('docker', ['inspect', '--format', '{{.State.Running}}', CTR]).stdout.trim() === 'false')
    const s3 = await lab.labStatus()
    verifier('affiché « en veille » (et non « arrêté »)', s3.labs.linux.container === 'stopped' && typeof s3.labs.linux.veille === 'number')
    t = Date.now()
    const r = await lab.labTool('lab_run', { lab: 'linux', command: 'cat /root/marque.txt /workspace/partage.txt' }, TMP)
    verifier(`le premier outil relance le labo (${Date.now() - t} ms) et le dit`, r.ok && /^\[Labo Linux relancé/.test(r.output), r.output)
    verifier('fichiers gardés : dans le conteneur (/root) et partagés (/workspace)', /gardé/.test(r.output) && /partagé/.test(r.output), r.output)
    verifier('plus « en veille » après la relance', (await lab.labStatus()).labs.linux.veille === null)
    // Veille automatique
    await ma.reglerVeille(1)
    ma._reinitialiser(Date.now() - 2 * 60_000)
    await ma.verifierVeille(Date.now() + 5 * 60_000)
    verifier('veille automatique du labo après le délai', sh('docker', ['inspect', '--format', '{{.State.Running}}', CTR]).stdout.trim() === 'false')
    await ma.reglerVeille(0)
  } catch (e) {
    verifier('doublure du labo sans erreur', false, e.stack)
  } finally {
    sh('docker', ['rm', '-f', CTR])
    verifier('conteneur jetable supprimé', sh('docker', ['inspect', CTR]).status !== 0)
  }
}

// =====================================================================================================================
console.log('\n5. Les vraies machines n’ont pas bougé')
{
  const qemuApres = sh('pgrep', ['-f', 'qemu-system-aarch64 -name Lumen Labo Windows -machine']).stdout.trim().split('\n').filter(Boolean)
  verifier(`VM Windows de l’utilisateur : même processus (${vraiQemu.join(',') || 'aucun'})`, JSON.stringify(qemuApres) === JSON.stringify(vraiQemu))
  verifier('aucun fichier de veille ni état modifié dans ~/.lumen/windows-vm', !existsSync(path.join(VRAI_HOME, '.lumen', 'windows-vm', 'veille.etat')) && (existsSync(vraiEtatVm) ? statSync(vraiEtatVm).mtimeMs : null) === vraiEtatVmAvant)
  const ctrApres = sh('docker', ['inspect', '--format', '{{.State.StartedAt}} {{.State.Running}}', 'lumen-lab-linux']).stdout.trim()
  verifier(`conteneur lumen-lab-linux : même démarrage (${vraiCtr || 'absent'})`, ctrApres === vraiCtr)
}

rmSync(TMP, { recursive: true, force: true })
if (mesures.avant) {
  const mo = (n) => `${(n / 2 ** 20).toFixed(0)} Mo`
  console.log(`\nMesures (doublure 1 Go) : empreinte avant ${mo(mesures.avant)}, rendue en entier ; état sur le disque ${mo(mesures.fichier)} ; veille ${mesures.veilleMs} ms ; reprise + capture ${mesures.repriseMs} ms ; empreinte après reprise ${mo(mesures.apres ?? 0)}${mesures.conteneur ? ` ; conteneur au repos ${(mesures.conteneur / 2 ** 20).toFixed(1)} Mo` : ''}`)
}
console.log(`\n${ok} vérifications réussies, ${echecs.length} échec(s)`)
if (echecs.length) {
  for (const e of echecs) console.log(`  - ${e}`)
  process.exit(1)
}
process.exit(0)
