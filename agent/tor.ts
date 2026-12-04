// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Tor pour l'accès distant, SANS TOUCHER À LA BOX : aucun port à ouvrir, rien à régler, aucun compte.
 *  - côté PC (agent/distant.ts) : un SERVICE OIGNON. Tor publie une adresse « ….onion » qui mène à un écouteur de
 *    l'accès distant sur 127.0.0.1. Le PC ne reçoit aucune connexion de l'extérieur : c'est lui qui sort vers le réseau
 *    Tor, comme pour une page web. Ça passe donc la box, l'IPv4 partagée de l'opérateur (100.64/10) et les pare-feu
 *    qui laissent sortir le web ;
 *  - côté Mac (agent/pc-distant.ts) : un CLIENT Tor (port SOCKS sur 127.0.0.1) pour joindre cette adresse.
 * Le HTTPS au certificat épinglé et le jeton de l'appareil restent les mêmes : Tor chiffre en plus, de bout en bout
 * (l'adresse .onion est la clé publique du service).
 *
 * Chaque usage a son processus tor, son dossier (DataDirectory) et son torrc. Tor s'arrête de lui-même si Lumen
 * s'arrête (__OwningControllerProcess). Le programme tor : variable LUMEN_TOR, sinon %LOCALAPPDATA%\Lumen\tor (le
 * « Tor Expert Bundle » de torproject.org décompressé, sous Windows), sinon le PATH, Homebrew (Mac), /usr/bin (Linux).
 */
import { spawn } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import net from 'node:net'
import path from 'node:path'

const WINDOWS = process.platform === 'win32'

/** Chemin du programme tor, ou null s'il n'est pas installé. */
export function trouverTor(): string | null {
  const impose = process.env.LUMEN_TOR?.trim()
  if (impose) return existsSync(impose) ? impose : null
  const candidats: string[] = []
  if (WINDOWS && process.env.LOCALAPPDATA) {
    const d = path.join(process.env.LOCALAPPDATA, 'Lumen', 'tor')
    candidats.push(path.join(d, 'tor', 'tor.exe'), path.join(d, 'tor.exe'))
  }
  const nom = WINDOWS ? 'tor.exe' : 'tor'
  const dossiers = [...(process.env.PATH ?? '').split(path.delimiter), ...(WINDOWS ? [] : ['/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/usr/sbin'])]
  for (const d of dossiers) if (d) candidats.push(path.join(d, nom))
  return candidats.find((c) => existsSync(c)) ?? null
}

/** Que faire quand tor manque, selon le système. */
export const AIDE_INSTALLATION = WINDOWS
  ? 'Tor n’est pas installé sur cet ordinateur : décompressez le « Tor Expert Bundle » pour Windows (torproject.org) dans %LOCALAPPDATA%\\Lumen\\tor (tor.exe dans son sous-dossier tor), puis réessayez.'
  : process.platform === 'darwin'
    ? 'Tor n’est pas installé sur ce Mac : dans le Terminal, brew install tor, puis réessayez.'
    : 'Tor n’est pas installé : installez le paquet « tor » de votre distribution, puis réessayez.'

export type Tor = {
  /** Connexion au réseau Tor (bootstrap), de 0 à 100. */
  progression: number
  /** Port SOCKS ouvert sur 127.0.0.1 (client), sinon null. */
  socks: number | null
  /** Dernier message d'erreur de tor. */
  erreur: string | null
  /** Le processus s'est arrêté. */
  fini: boolean
  /** Résolu quand tor est connecté au réseau (100 %) ; rejeté s'il s'arrête avant, ou au bout de `delai`. */
  pret: Promise<void>
  arreter: () => Promise<void>
}

/** Chaîne du torrc entre guillemets : échappements à la C, donc les « \ » des chemins Windows sont doublés. */
const guillemets = (s: string) => JSON.stringify(s)

/**
 * Lance tor avec ces lignes de torrc (en plus du dossier de données, du journal et du lien avec ce processus).
 * `surFin` est appelé si tor s'arrête, même de lui-même.
 */
export async function lancerTor(o: { dossier: string; lignes: string[]; delai?: number; surFin?: (t: Tor) => void }): Promise<Tor> {
  const bin = trouverTor()
  if (!bin) throw new Error(AIDE_INSTALLATION)
  const donnees = path.join(o.dossier, 'donnees')
  await fs.mkdir(donnees, { recursive: true, mode: 0o700 })
  if (!WINDOWS) await fs.chmod(donnees, 0o700) // tor refuse un dossier de données lisible par d'autres
  const torrc = path.join(o.dossier, 'torrc')
  const lignes = [`DataDirectory ${guillemets(donnees)}`, 'Log notice stdout', `__OwningControllerProcess ${process.pid}`, ...o.lignes]
  await fs.writeFile(torrc, `${lignes.join('\n')}\n`, { mode: 0o600 })

  const p = spawn(bin, ['-f', torrc], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true })
  let finir: () => void = () => {}
  let echouer: (e: Error) => void = () => {}
  const t: Tor = {
    progression: 0,
    socks: null,
    erreur: null,
    fini: false,
    pret: new Promise<void>((ok, ko) => {
      finir = ok
      echouer = ko
    }),
    arreter: async () => {
      if (t.fini) return
      const sortie = new Promise<void>((r) => p.once('exit', () => r()))
      p.kill()
      const force = setTimeout(() => p.kill('SIGKILL'), 5000)
      await sortie
      clearTimeout(force)
    },
  }
  t.pret.catch(() => undefined) // personne n'attend peut-être : pas de rejet non traité
  const minuterie = setTimeout(() => echouer(new Error('Tor ne parvient pas à se connecter à son réseau (connexion à Internet coupée, ou Tor bloqué par ce réseau).')), o.delai ?? 120_000)
  minuterie.unref?.()

  let reste = ''
  const lire = (morceau: Buffer) => {
    reste += morceau.toString('utf8')
    const lignesLues = reste.split(/\r?\n/)
    reste = lignesLues.pop() ?? ''
    for (const l of lignesLues) {
      const b = /Bootstrapped (\d+)%/.exec(l)
      if (b) {
        t.progression = Number(b[1])
        if (t.progression >= 100) {
          clearTimeout(minuterie)
          finir()
        }
      }
      const s = /Opened Socks listener connection \(ready\) on 127\.0\.0\.1:(\d+)/.exec(l)
      if (s) t.socks = Number(s[1])
      const e = /\[err\]\s*(.*)$/.exec(l)
      if (e) t.erreur = e[1].slice(0, 300)
    }
  }
  p.stdout?.on('data', lire)
  p.stderr?.on('data', lire)
  p.on('error', (e) => {
    t.erreur = `tor ne démarre pas : ${e.message}`
    echouer(new Error(t.erreur))
  })
  p.on('exit', (code) => {
    t.fini = true
    clearTimeout(minuterie)
    echouer(new Error(t.erreur ? `Tor s’est arrêté : ${t.erreur}` : `Tor s’est arrêté (code ${code ?? '?'})`))
    o.surFin?.(t)
  })
  return t
}

/** Adresse .onion du service rangé dans `dossierService` : tor l'écrit dans « hostname » au démarrage. */
export async function lireOnion(dossierService: string, delai = 60_000): Promise<string> {
  const fin = Date.now() + delai
  for (;;) {
    const h = await fs.readFile(path.join(dossierService, 'hostname'), 'utf8').catch(() => '')
    const onion = h.trim()
    if (/^[a-z2-7]{56}\.onion$/.test(onion)) return onion
    if (Date.now() > fin) throw new Error('Tor n’a pas créé l’adresse .onion de cet ordinateur.')
    await new Promise((r) => setTimeout(r, 300))
  }
}

export const estOnion = (hote: string) => /^[a-z2-7]{56}\.onion$/i.test(hote)

/** Réponses SOCKS de tor (RFC 1928, puis les codes étendus des services .onion, avec « ExtendedErrors »). */
const ERREURS_SOCKS: Record<number, string> = {
  1: 'échec de Tor',
  2: 'refusé par Tor',
  3: 'réseau injoignable par Tor',
  4: 'adresse injoignable par Tor',
  5: 'connexion refusée par le PC (accès distant arrêté ?)',
  6: 'délai dépassé dans Tor',
  7: 'commande refusée par Tor',
  8: 'type d’adresse refusé par Tor',
  0xf0: 'adresse .onion introuvable (PC éteint, Lumen fermé, ou Tor coupé sur le PC ?)',
  0xf1: 'adresse .onion invalide',
  0xf2: 'le PC ne répond pas par Tor (introduction échouée)',
  0xf3: 'le PC ne répond pas par Tor (rendez-vous échoué)',
  0xf4: 'autorisation de client Tor manquante',
  0xf5: 'autorisation de client Tor refusée',
  0xf6: 'adresse .onion mal écrite',
  0xf7: 'le PC tarde à répondre par Tor',
}

/**
 * Connexion à `hote:port` par le port SOCKS de tor (SOCKS 5, sans mot de passe, nom transmis à Tor : rien n'est résolu
 * ici). Rend le socket prêt pour TLS.
 */
export function connecterSocks(portSocks: number, hote: string, port: number, delai: number): Promise<net.Socket> {
  return new Promise((ok, ko) => {
    const nom = Buffer.from(hote, 'ascii')
    if (nom.length > 255) return ko(new Error('nom trop long'))
    const s = net.connect({ host: '127.0.0.1', port: portSocks })
    let etape = 0
    let tampon = Buffer.alloc(0)
    let fini = false
    const terminer = (e?: Error) => {
      if (fini) return
      fini = true
      clearTimeout(minuterie)
      s.off('data', lire)
      s.off('error', erreur)
      if (e) {
        s.destroy()
        return ko(e)
      }
      s.on('error', () => s.destroy()) // la suite (TLS) prend la main ; une erreur tardive ferme le socket
      ok(s)
    }
    const minuterie = setTimeout(() => terminer(new Error('délai dépassé en passant par Tor')), delai)
    const erreur = (e: Error & { code?: string }) => terminer(new Error(`Tor injoignable sur cet ordinateur (${e.code ?? e.message})`))
    const lire = (c: Buffer) => {
      tampon = Buffer.concat([tampon, c])
      if (etape === 0) {
        if (tampon.length < 2) return
        if (tampon[0] !== 5 || tampon[1] !== 0) return terminer(new Error('Tor refuse la connexion SOCKS'))
        tampon = tampon.subarray(2)
        etape = 1
        s.write(Buffer.concat([Buffer.from([5, 1, 0, 3, nom.length]), nom, Buffer.from([port >> 8, port & 0xff])]))
      }
      if (etape === 1) {
        if (tampon.length < 5) return
        if (tampon[0] !== 5) return terminer(new Error('réponse SOCKS illisible'))
        if (tampon[1] !== 0) return terminer(new Error(ERREURS_SOCKS[tampon[1]] ?? `erreur Tor ${tampon[1]}`))
        const longueur = tampon[3] === 1 ? 10 : tampon[3] === 4 ? 22 : tampon[3] === 3 ? 7 + tampon[4] : -1
        if (longueur < 0) return terminer(new Error('réponse SOCKS illisible'))
        if (tampon.length < longueur) return
        terminer() // TLS : le client parle le premier, rien d'autre n'a pu arriver
      }
    }
    s.on('error', erreur)
    s.on('data', lire)
    s.on('connect', () => s.write(Buffer.from([5, 1, 0])))
  })
}
