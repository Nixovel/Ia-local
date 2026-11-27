// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Certificat HTTPS de l'accès depuis le téléphone (agent/distant.ts), fabriqué par Node seul : pas d'openssl, pas de
 * bibliothèque, même code sous macOS, Windows et Linux.
 *
 * Clé ECDSA P-256, certificat X.509 v3 auto-signé valable 10 ans. Aucune autorité ne le garantit : le téléphone
 * l'« épingle ». Le QR code de jumelage porte l'empreinte SHA-256 du certificat, lue sur l'écran du Mac ; l'appli
 * refuse tout serveur dont le certificat n'a pas exactement cette empreinte (personne ne peut se faire passer pour le
 * Mac, même sur un Wi-Fi public).
 *
 * Le certificat est écrit en DER à la main (ASN.1, quelques dizaines de lignes), signé par crypto.sign, puis relu et
 * vérifié par crypto.X509Certificate avant d'être gardé.
 */
import { createHash, generateKeyPairSync, randomBytes, sign, X509Certificate } from 'node:crypto'

// ---------- DER (ASN.1) minimal

function longueur(n: number): Buffer {
  if (n < 0x80) return Buffer.from([n])
  const octets: number[] = []
  for (let x = n; x > 0; x = Math.floor(x / 256)) octets.unshift(x & 0xff)
  return Buffer.from([0x80 | octets.length, ...octets])
}

const tlv = (tag: number, contenu: Buffer) => Buffer.concat([Buffer.from([tag]), longueur(contenu.length), contenu])
const sequence = (...parties: Buffer[]) => tlv(0x30, Buffer.concat(parties))
const ensemble = (...parties: Buffer[]) => tlv(0x31, Buffer.concat(parties))
const explicite = (n: number, contenu: Buffer) => tlv(0xa0 | n, contenu)
const utf8 = (s: string) => tlv(0x0c, Buffer.from(s, 'utf8'))
const booleen = (v: boolean) => tlv(0x01, Buffer.from([v ? 0xff : 0x00]))
const octets = (b: Buffer) => tlv(0x04, b)
/** BIT STRING sans bits inutilisés. */
const bits = (b: Buffer) => tlv(0x03, Buffer.concat([Buffer.from([0]), b]))

function entier(b: Buffer): Buffer {
  let i = 0
  while (i < b.length - 1 && b[i] === 0) i++
  let x = b.subarray(i)
  if (x[0] & 0x80) x = Buffer.concat([Buffer.from([0]), x]) // reste positif
  return tlv(0x02, x)
}

function oid(texte: string): Buffer {
  const n = texte.split('.').map(Number)
  const sortie = [40 * n[0] + n[1]]
  for (const v of n.slice(2)) {
    const groupe = [v & 0x7f]
    for (let x = Math.floor(v / 128); x > 0; x = Math.floor(x / 128)) groupe.unshift(0x80 | (x & 0x7f))
    sortie.push(...groupe)
  }
  return tlv(0x06, Buffer.from(sortie))
}

/** UTCTime AAMMJJhhmmssZ (valable jusqu'en 2049). */
function date(d: Date): Buffer {
  const p = (v: number) => String(v).padStart(2, '0')
  const s = `${p(d.getUTCFullYear() % 100)}${p(d.getUTCMonth() + 1)}${p(d.getUTCDate())}${p(d.getUTCHours())}${p(d.getUTCMinutes())}${p(d.getUTCSeconds())}Z`
  return tlv(0x17, Buffer.from(s, 'ascii'))
}

const ECDSA_SHA256 = sequence(oid('1.2.840.10045.4.3.2'))

/** GeneralName iPAddress (IPv4) ; null pour le reste. */
function adresseIp(ip: string): Buffer | null {
  if (/^\d+\.\d+\.\d+\.\d+$/.test(ip)) return tlv(0x87, Buffer.from(ip.split('.').map(Number)))
  return null
}

export type Certificat = {
  cle: string
  certificat: string
  /** SHA-256 du certificat (DER), en base64url : ce que le téléphone épingle. */
  empreinte: string
  expire: string
}

/** Empreinte épinglée par le téléphone : SHA-256 du certificat DER, en base64url (43 caractères). */
export const empreinteDe = (pem: string) => createHash('sha256').update(new X509Certificate(pem).raw).digest('base64url')

/**
 * Nouveau certificat auto-signé. `nom` va dans le sujet (« Lumen sur MacBook-Pro »), `adresses` dans le nom
 * alternatif (indicatif : le téléphone épingle l'empreinte, il ne vérifie pas le nom).
 */
export function creerCertificat(nom: string, adresses: string[] = []): Certificat {
  const { privateKey, publicKey } = generateKeyPairSync('ec', { namedCurve: 'P-256' })
  const debut = new Date(Date.now() - 24 * 3600_000)
  const fin = new Date(debut)
  fin.setUTCFullYear(fin.getUTCFullYear() + 10)

  const sujet = sequence(ensemble(sequence(oid('2.5.4.3'), utf8(nom.slice(0, 64)))))
  const noms = [tlv(0x82, Buffer.from('localhost', 'ascii')), ...adresses.map(adresseIp).filter((x): x is Buffer => !!x)]
  const extensions = explicite(
    3,
    sequence(
      // basicConstraints : pas une autorité
      sequence(oid('2.5.29.19'), booleen(true), octets(sequence())),
      // keyUsage : signature numérique (TLS ECDHE)
      sequence(oid('2.5.29.15'), booleen(true), octets(tlv(0x03, Buffer.from([0x07, 0x80])))),
      // extendedKeyUsage : serveur TLS
      sequence(oid('2.5.29.37'), octets(sequence(oid('1.3.6.1.5.5.7.3.1')))),
      // subjectAltName
      sequence(oid('2.5.29.17'), octets(sequence(...noms))),
    ),
  )
  const serie = randomBytes(16)
  serie[0] &= 0x7f
  serie[0] |= 0x01
  const aSigner = sequence(
    explicite(0, entier(Buffer.from([2]))), // v3
    entier(serie),
    ECDSA_SHA256,
    sujet, // émetteur = sujet (auto-signé)
    sequence(date(debut), date(fin)),
    sujet,
    publicKey.export({ type: 'spki', format: 'der' }),
    extensions,
  )
  const signature = sign('sha256', aSigner, { key: privateKey, dsaEncoding: 'der' })
  const der = sequence(aSigner, ECDSA_SHA256, bits(signature))

  // Relecture : un certificat mal formé ne sort pas d'ici
  const x = new X509Certificate(der)
  if (!x.verify(publicKey)) throw new Error('Certificat de l’accès distant : signature invalide')
  const pem = `-----BEGIN CERTIFICATE-----\n${der.toString('base64').replace(/.{1,64}/g, '$&\n')}-----END CERTIFICATE-----\n`
  return {
    cle: privateKey.export({ type: 'pkcs8', format: 'pem' }) as string,
    certificat: pem,
    empreinte: empreinteDe(pem),
    expire: fin.toISOString(),
  }
}
