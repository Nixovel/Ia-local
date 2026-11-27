// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Accès depuis Internet sans aucun service tiers (agent/distant.ts) : Lumen parle directement à la box de la maison,
 * en UPnP IGD (le protocole d'ouverture de ports intégré aux box : Freebox, Livebox, Bbox, box SFR…), sur le réseau
 * local seulement. Écrit pour Lumen, sans bibliothèque :
 *  - découverte de la box (SSDP : M-SEARCH en multidiffusion sur 239.255.255.250:1900) ;
 *  - description de la box (XML) → adresse de commande du service WANIPConnection (v1, v2) ou WANPPPConnection ;
 *  - commandes SOAP : GetExternalIPAddress (adresse publique, lue auprès de la box elle-même, jamais d'un site),
 *    AddPortMapping (port TCP vers cet ordinateur, bail d'une heure renouvelé, ou permanent si la box n'accepte que ça),
 *    DeletePortMapping (port refermé quand l'accès est coupé).
 * LUMEN_BOX_UPNP=<adresse de la description> force une box précise (réseau sans multidiffusion, essais).
 */
import dgram from 'node:dgram'
import http from 'node:http'

export type Box = {
  /** Adresse de commande SOAP du service de connexion Internet de la box. */
  commande: string
  service: string
  /** Adresse de cet ordinateur sur le réseau de la box (celle vers laquelle le port est redirigé). */
  ipLocale: string
  nom: string
}

export class ErreurBox extends Error {
  code: number | null
  constructor(message: string, code: number | null = null) {
    super(message)
    this.code = code
  }
}

const SERVICES = [
  'urn:schemas-upnp-org:service:WANIPConnection:2',
  'urn:schemas-upnp-org:service:WANIPConnection:1',
  'urn:schemas-upnp-org:service:WANPPPConnection:1',
]

/** SSDP : demande à toutes les box du réseau de se présenter ; première réponse avec une adresse de description. */
function decouvrir(delai: number): Promise<string | null> {
  return new Promise((resolve) => {
    const s = dgram.createSocket({ type: 'udp4', reuseAddr: true })
    let fini = false
    const finir = (v: string | null) => {
      if (fini) return
      fini = true
      clearTimeout(minuterie)
      s.close()
      resolve(v)
    }
    const minuterie = setTimeout(() => finir(null), delai)
    s.on('error', () => finir(null))
    s.on('message', (m) => {
      const lieu = /^location:\s*(\S+)/im.exec(m.toString('utf8'))?.[1]
      if (lieu && /^http:\/\//i.test(lieu)) finir(lieu)
    })
    s.bind(0, () => {
      for (const st of ['urn:schemas-upnp-org:device:InternetGatewayDevice:1', ...SERVICES]) {
        const demande = `M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: "ssdp:discover"\r\nMX: 2\r\nST: ${st}\r\n\r\n`
        s.send(demande, 1900, '239.255.255.250')
      }
    })
  })
}

/** Requête HTTP vers la box ; renvoie aussi l'adresse locale de cet ordinateur vue de la box. */
function versBox(url: string, options: { methode?: string; entetes?: Record<string, string>; corps?: string; delai?: number } = {}) {
  return new Promise<{ statut: number; texte: string; ipLocale: string }>((resolve, reject) => {
    const u = new URL(url)
    if (u.protocol !== 'http:') return reject(new ErreurBox('Adresse de box inattendue'))
    let ipLocale = ''
    const r = http.request(
      { host: u.hostname, port: u.port || 80, path: `${u.pathname}${u.search}`, method: options.methode ?? 'GET', headers: options.entetes, timeout: options.delai ?? 5000 },
      (res) => {
        const morceaux: Buffer[] = []
        let taille = 0
        res.on('data', (c: Buffer) => {
          taille += c.length
          if (taille < 512 * 1024) morceaux.push(c)
        })
        res.on('end', () => resolve({ statut: res.statusCode ?? 0, texte: Buffer.concat(morceaux).toString('utf8'), ipLocale }))
      },
    )
    r.on('socket', (s) => s.on('connect', () => (ipLocale = (s.localAddress ?? '').replace(/^::ffff:/, ''))))
    r.on('timeout', () => r.destroy(new ErreurBox('La box ne répond pas')))
    r.on('error', reject)
    r.end(options.corps)
  })
}

const balise = (xml: string, nom: string) => new RegExp(`<(?:\\w+:)?${nom}>([\\s\\S]*?)</(?:\\w+:)?${nom}>`, 'i').exec(xml)?.[1]?.trim() ?? ''
const echapper = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

/** Trouve la box et son service de connexion Internet. null : pas de box UPnP sur ce réseau (ou UPnP désactivé). */
export async function trouverBox(delai = 2500): Promise<Box | null> {
  const lieu = process.env.LUMEN_BOX_UPNP || (await decouvrir(delai))
  if (!lieu) return null
  const d = await versBox(lieu)
  if (d.statut !== 200) return null
  const base = balise(d.texte, 'URLBase') || lieu
  for (const service of SERVICES) {
    for (const bloc of d.texte.split(/<(?:\w+:)?service>/i).slice(1)) {
      if (balise(bloc, 'serviceType') !== service) continue
      const chemin = balise(bloc, 'controlURL')
      if (!chemin) continue
      return { commande: new URL(chemin, base).toString(), service, ipLocale: d.ipLocale, nom: balise(d.texte, 'friendlyName') || balise(d.texte, 'modelName') || 'box' }
    }
  }
  return null
}

async function soap(box: Box, action: string, arguments_: Record<string, string | number>): Promise<string> {
  const corps =
    `<?xml version="1.0"?>\r\n<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" s:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/">` +
    `<s:Body><u:${action} xmlns:u="${box.service}">` +
    Object.entries(arguments_).map(([k, v]) => `<${k}>${echapper(String(v))}</${k}>`).join('') +
    `</u:${action}></s:Body></s:Envelope>`
  const r = await versBox(box.commande, {
    methode: 'POST',
    entetes: { 'Content-Type': 'text/xml; charset="utf-8"', SOAPAction: `"${box.service}#${action}"`, 'Content-Length': String(Buffer.byteLength(corps)) },
    corps,
  })
  if (r.statut === 200) return r.texte
  const code = Number(balise(r.texte, 'errorCode')) || null
  throw new ErreurBox(balise(r.texte, 'errorDescription') || `La box a refusé (${r.statut})`, code)
}

/** Adresse publique de la box (IPv4), lue auprès d'elle. */
export async function adressePublique(box: Box): Promise<string> {
  const ip = balise(await soap(box, 'GetExternalIPAddress', {}), 'NewExternalIPAddress')
  if (!/^\d+\.\d+\.\d+\.\d+$/.test(ip)) throw new ErreurBox('La box ne donne pas son adresse publique')
  return ip
}

/**
 * Redirige le port TCP `port` de la box vers cet ordinateur. Bail d'une heure (à renouveler) ; si la box n'accepte que
 * les redirections permanentes (erreur 725), redirection permanente. Renvoie la durée du bail (0 = permanente).
 */
export async function ouvrirPort(box: Box, port: number, description = 'Lumen (accès depuis le téléphone)'): Promise<number> {
  const args = (bail: number) => ({
    NewRemoteHost: '',
    NewExternalPort: port,
    NewProtocol: 'TCP',
    NewInternalPort: port,
    NewInternalClient: box.ipLocale,
    NewEnabled: 1,
    NewPortMappingDescription: description,
    NewLeaseDuration: bail,
  })
  try {
    await soap(box, 'AddPortMapping', args(3600))
    return 3600
  } catch (e) {
    if (e instanceof ErreurBox && e.code === 725) {
      await soap(box, 'AddPortMapping', args(0))
      return 0
    }
    if (e instanceof ErreurBox && e.code === 718) throw new ErreurBox(`Le port ${port} de la box est déjà redirigé vers un autre appareil.`, 718)
    throw e
  }
}

export async function fermerPort(box: Box, port: number): Promise<void> {
  try {
    await soap(box, 'DeletePortMapping', { NewRemoteHost: '', NewExternalPort: port, NewProtocol: 'TCP' })
  } catch (e) {
    if (e instanceof ErreurBox && e.code === 714) return // déjà fermé (NoSuchEntryInArray)
    throw e
  }
}

/** Adresse sans adresse publique propre : box derrière le réseau de l'opérateur (CGNAT), ou double box. */
export function adresseNonPublique(ip: string): boolean {
  const [a, b] = ip.split('.').map(Number)
  return a === 10 || a === 127 || a === 0 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127) || (a === 169 && b === 254)
}
