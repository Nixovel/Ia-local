// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Mandataire (proxy HTTP) filtrant du navigateur sans interface de « Voir la page » (agent/navigateur.ts). TOUT le trafic
 * de Chrome passe par lui : Chrome le reçoit par --proxy-server, avec --proxy-bypass-list="<-loopback>" (même localhost
 * et 127.0.0.1 passent par ici) et --host-resolver-rules qui l'empêche de résoudre le moindre nom lui-même. Il écoute sur
 * 127.0.0.1, port choisi par le système, et n'accepte que deux formes :
 *   - CONNECT hôte:port (https, wss) : un tunnel TCP, ouvert seulement vers les ports de PORTS_TUNNEL (443, 8443, et 80
 *     pour le ws:// que Chrome fait aussi passer en tunnel) ;
 *   - GET http://hôte/… (http en clair, forme absolue) : relayé tel quel, sans les en-têtes propres au mandataire.
 * Chaque connexion suit EXACTEMENT les règles de lirePage (agent/web.ts, réutilisées : refusUrl, adresseVerifiee,
 * memeAdresse) : http(s) seulement, pas d'identifiants, ports réservés refusés, noms locaux refusés, le nom résolu UNE
 * fois, TOUTES ses adresses publiques, et la connexion part vers l'adresse vérifiée (épinglée), revérifiée une fois
 * établie : un DNS qui change de réponse (« DNS rebinding ») ne passe pas. Une adresse IP non publique (boucle locale,
 * privée, lien local dont 169.254.169.254, CGNAT, IPv4 cachée dans une IPv6…) n'est JAMAIS jointe, même depuis une page
 * publique qui la charge en image, en script, en iframe, en fetch ou en WebSocket.
 *
 * Limites : LIMITE_OCTETS (50 Mo) par page vue, entrée et sortie comptées ensemble ; au-delà, toutes les connexions sont
 * coupées et les suivantes refusées jusqu'à la page suivante (remettreAZero). 64 connexions à la fois ; 30 s d'inactivité
 * par connexion. Aucun cache, aucun cookie gardé ici : le mandataire ne fait que relayer.
 *
 * Refus : réponse 403 (texte « Lumen : … ») et une entrée dans `refus` (hôte, raison), que agent/navigateur.ts rapporte
 * au modèle (« 3 ressources bloquées : adresse locale ou privée… »).
 *
 * Dérogation RÉSERVÉE AUX TESTS (scripts/test-voir-page.mjs) : LUMEN_VOIR_PAGE_TEST_ORIGINE="127.0.0.1:PORT" laisse
 * passer cette seule adresse de boucle locale, à ce seul port (une page de test servie en local). Jamais une autre
 * adresse, jamais un autre port ; la variable n'est lue que dans l'environnement du serveur de Lumen.
 */
import http from 'node:http'
import net from 'node:net'
import type { Duplex } from 'node:stream'
import { adresseVerifiee, memeAdresse, refusUrl, resoudreDns, type IpResolue, type RaisonEchec } from './web'

/** Ports qu'un tunnel CONNECT peut joindre (https, https alternatif, et ws:// que Chrome fait passer en tunnel). */
export const PORTS_TUNNEL = new Set([443, 8443, 80])
export const LIMITE_OCTETS = 50 * 1024 * 1024
const MAX_CONNEXIONS = 64
const INACTIVITE_MS = 30_000
const DELAI_CONNEXION_MS = 10_000

/** En-têtes propres à une connexion (RFC 9110, § 7.6.1) ou au mandataire : jamais relayés. */
const SAUT_A_SAUT = new Set(['connection', 'proxy-connection', 'keep-alive', 'proxy-authorization', 'proxy-authenticate', 'te', 'trailer', 'transfer-encoding', 'upgrade'])

export type Refus = { hote: string; raison: string }
export type OptionsMandataire = {
  /** Tests : faux DNS (par défaut, la résolution du système, une fois par connexion). */
  resoudre?: (hote: string) => Promise<IpResolue[]>
}
export type Mandataire = {
  port: number
  /** Ce qui a été refusé depuis la dernière remise à zéro (au plus 200 entrées). */
  refus: Refus[]
  /** Octets relayés depuis la dernière remise à zéro (entrée et sortie). */
  octets: () => number
  /** Limite d'octets atteinte : connexions coupées, suivantes refusées. */
  coupe: () => boolean
  /** Connexions abouties depuis la dernière remise à zéro (hôte:port). */
  journal: string[]
  /** Toutes les destinations jointes depuis le démarrage (hôte:port, sans doublon ; tests). */
  connexions: Set<string>
  remettreAZero: () => void
  fermer: () => Promise<void>
}

/** La dérogation des tests (voir l'en-tête), lue à chaque appel : « 127.0.0.1:PORT », ou null. */
export function derogationTest(): { hote: string; port: number } | null {
  const m = /^127\.0\.0\.1:(\d{4,5})$/.exec(String(process.env.LUMEN_VOIR_PAGE_TEST_ORIGINE ?? '').trim())
  return m ? { hote: '127.0.0.1', port: Number(m[1]) } : null
}

const sansCrochets = (h: string) => h.replace(/^\[|\]$/g, '').replace(/\.$/, '')

/**
 * Où se connecter pour `u` : l'adresse IP vérifiée, ou un refus. Mêmes règles que lirePage (refusUrl puis
 * adresseVerifiee), plus la dérogation des tests.
 */
export async function cibleVerifiee(u: URL, resoudre: (h: string) => Promise<IpResolue[]>): Promise<IpResolue | { refus: string; raison: RaisonEchec }> {
  const d = derogationTest()
  const port = u.port ? Number(u.port) : u.protocol === 'https:' ? 443 : 80
  if (d && sansCrochets(u.hostname) === d.hote && port === d.port && !u.username && !u.password) return { address: d.hote, family: 4 }
  const r = refusUrl(u)
  if (r) return { refus: r.output, raison: r.raison }
  const ip = await adresseVerifiee(u, resoudre)
  if ('ok' in ip) return { refus: ip.output, raison: ip.raison }
  return ip
}

export function demarrerMandataire(options: OptionsMandataire = {}): Promise<Mandataire> {
  const resoudre = options.resoudre ?? resoudreDns
  const sockets = new Set<Duplex>()
  let octets = 0
  let coupe = false
  const refus: Refus[] = []
  const journal: string[] = []
  const connexions = new Set<string>()
  const noterConnexion = (c: string) => {
    if (journal.length < 1000) journal.push(c)
    if (connexions.size < 1000) connexions.add(c)
  }

  const noterRefus = (hote: string, raison: string) => {
    if (refus.length < 200) refus.push({ hote, raison })
  }
  /** Compte les octets d'un flux ; au-delà de la limite, tout est coupé. */
  const compter = (n: number) => {
    octets += n
    if (!coupe && octets > LIMITE_OCTETS) {
      coupe = true
      noterRefus('*', `limite de ${LIMITE_OCTETS / 1048576} Mo atteinte pour cette page`)
      for (const s of sockets) s.destroy()
    }
  }
  const suivre = (s: Duplex) => {
    sockets.add(s)
    s.on('close', () => sockets.delete(s))
    s.on('error', () => s.destroy())
    if (s instanceof net.Socket) {
      s.setTimeout(INACTIVITE_MS, () => s.destroy())
      s.on('data', (d: Buffer) => compter(d.length))
    }
  }
  /** Connexion TCP vers l'adresse vérifiée, revérifiée une fois établie. */
  const connecter = (ip: IpResolue, port: number) =>
    new Promise<net.Socket>((resolve, reject) => {
      const s = net.connect({ host: ip.address, port, family: ip.family })
      const minuterie = setTimeout(() => s.destroy(new Error('délai de connexion dépassé')), DELAI_CONNEXION_MS)
      s.once('connect', () => {
        clearTimeout(minuterie)
        if (!memeAdresse(s.remoteAddress ?? '', ip.address)) {
          s.destroy()
          return reject(new Error('connexion vers une autre adresse que celle vérifiée'))
        }
        resolve(s)
      })
      s.once('error', (e) => {
        clearTimeout(minuterie)
        reject(e)
      })
    })

  const refuser = (socket: Duplex, statut: number, raison: string) => {
    const corps = `Lumen : ${raison}\n`
    if (!socket.destroyed)
      socket.end(`HTTP/1.1 ${statut} ${statut === 403 ? 'Forbidden' : statut === 400 ? 'Bad Request' : 'Bad Gateway'}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: ${Buffer.byteLength(corps)}\r\nConnection: close\r\nX-Lumen-Refus: ${encodeURIComponent(raison)}\r\n\r\n${corps}`)
  }

  const serveur = http.createServer()
  serveur.maxConnections = MAX_CONNEXIONS
  serveur.on('connection', (s) => suivre(s))
  serveur.on('clientError', (_e, s) => s.destroy())

  // https, wss : tunnel CONNECT
  serveur.on('connect', (req: http.IncomingMessage, client: Duplex, tete: Buffer) => {
    // Rien ne doit couler avant le tunnel (le compteur d'octets tient le flux ouvert) : pipe() le relancera
    client.pause()
    void (async () => {
      const cible = String(req.url ?? '')
      let u: URL
      try {
        u = new URL(`https://${cible}`)
        if (!/^(\[[0-9a-f:.]+\]|[^:/@[\]\s]+):\d{1,5}$/i.test(cible)) throw new Error('forme')
      } catch {
        return refuser(client, 400, `tunnel invalide (${cible.slice(0, 100)})`)
      }
      const hote = sansCrochets(u.hostname)
      const port = Number(cible.slice(cible.lastIndexOf(':') + 1))
      if (coupe) return refuser(client, 403, 'limite de taille atteinte pour cette page')
      const d = derogationTest()
      if (!PORTS_TUNNEL.has(port) && !(d && hote === d.hote && port === d.port)) {
        noterRefus(hote, `port ${port} refusé`)
        return refuser(client, 403, `port ${port} refusé (tunnels vers ${[...PORTS_TUNNEL].join(', ')} seulement)`)
      }
      // refusUrl lit le port dans l'adresse : « https://hôte:80/ » garde son port, « :443 » disparaît (port par défaut)
      u.port = String(port)
      const ip = await cibleVerifiee(u, resoudre)
      if ('refus' in ip) {
        noterRefus(hote, ip.refus)
        return refuser(client, 403, ip.refus)
      }
      let distant: net.Socket
      try {
        distant = await connecter(ip, port)
      } catch (e) {
        return refuser(client, 502, `connexion impossible à ${hote} (${(e as Error).message})`)
      }
      if (client.destroyed || coupe) return distant.destroy()
      suivre(distant)
      noterConnexion(`${hote}:${port}`)
      client.write('HTTP/1.1 200 Connection Established\r\n\r\n')
      if (tete.length) distant.write(tete)
      distant.pipe(client)
      client.pipe(distant)
      distant.on('close', () => client.destroy())
      client.on('close', () => distant.destroy())
    })().catch(() => client.destroy())
  })

  // WebSocket en clair ou autre « Upgrade » sur une requête relayée : refusé (Chrome passe par CONNECT pour ws://)
  serveur.on('upgrade', (_req, s: Duplex) => refuser(s, 403, 'mise à niveau de connexion refusée'))

  // http en clair : requête en forme absolue, relayée vers l'adresse vérifiée
  serveur.on('request', (req: http.IncomingMessage, res: http.ServerResponse) => {
    void (async () => {
      let u: URL
      try {
        u = new URL(String(req.url ?? ''))
        if (u.protocol !== 'http:') throw new Error('protocole')
      } catch {
        res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8', Connection: 'close' })
        return res.end('Lumen : seules les requêtes http en forme absolue (et CONNECT) passent par ce mandataire.\n')
      }
      const hote = sansCrochets(u.hostname)
      const refusHttp = (statut: number, raison: string) => {
        if (statut === 403) noterRefus(hote, raison)
        if (res.headersSent) return res.destroy()
        res.writeHead(statut, { 'Content-Type': 'text/plain; charset=utf-8', 'X-Lumen-Refus': encodeURIComponent(raison), Connection: 'close' })
        res.end(`Lumen : ${raison}\n`)
      }
      if (coupe) return refusHttp(403, 'limite de taille atteinte pour cette page')
      const ip = await cibleVerifiee(u, resoudre)
      if ('refus' in ip) return refusHttp(403, ip.refus)
      const entetes: http.OutgoingHttpHeaders = {}
      for (const [k, v] of Object.entries(req.headers)) if (v !== undefined && !SAUT_A_SAUT.has(k)) entetes[k] = v
      entetes.host = u.host
      const port = Number(u.port) || 80
      const resolution = ((_nom: string, o: { all?: boolean } | undefined, rappel: (e: Error | null, a: unknown, f?: number) => void) => {
        if (o?.all) rappel(null, [{ address: ip.address, family: ip.family }])
        else rappel(null, ip.address, ip.family)
      }) as unknown as net.LookupFunction
      const sortante = http.request({ host: hote, port, path: `${u.pathname}${u.search}`, method: req.method, headers: entetes, agent: false, lookup: resolution, timeout: INACTIVITE_MS })
      sortante.on('socket', (s) => {
        suivre(s)
        s.once('connect', () => {
          if (!memeAdresse(s.remoteAddress ?? '', ip.address)) sortante.destroy(new Error('connexion vers une autre adresse que celle vérifiée'))
          else noterConnexion(`${hote}:${port}`)
        })
      })
      sortante.on('timeout', () => sortante.destroy(new Error('délai dépassé')))
      sortante.on('response', (r) => {
        const retour: http.OutgoingHttpHeaders = {}
        for (const [k, v] of Object.entries(r.headers)) if (v !== undefined && !SAUT_A_SAUT.has(k)) retour[k] = v
        res.writeHead(r.statusCode ?? 502, r.statusMessage, retour)
        r.pipe(res)
        r.on('error', () => res.destroy())
      })
      sortante.on('error', (e) => refusHttp(502, `connexion impossible à ${hote} (${e.message})`))
      req.pipe(sortante)
    })().catch(() => res.destroy())
  })

  return new Promise((resolve, reject) => {
    serveur.once('error', reject)
    serveur.listen(0, '127.0.0.1', () => {
      const adresse = serveur.address()
      const port = typeof adresse === 'object' && adresse ? adresse.port : 0
      resolve({
        port,
        refus,
        journal,
        connexions,
        octets: () => octets,
        coupe: () => coupe,
        remettreAZero: () => {
          octets = 0
          coupe = false
          refus.length = 0
          journal.length = 0
        },
        fermer: () =>
          new Promise<void>((r) => {
            for (const s of sockets) s.destroy()
            serveur.close(() => r())
          }),
      })
    })
  })
}
