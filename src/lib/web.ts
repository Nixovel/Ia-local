// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Accès Internet des modèles (option « Recherche Internet », désactivée par défaut) : recherche, lecture de pages, météo.
//  - Recherche et lecture : agent/web.ts, par le pont local, SANS COMPTE (Mwmbl, Wikipédia, Wikidata, et des sources
//    choisies selon la question ; Brave, Marginalia ou Mwmbl avec clé, en option). Adresses locales et privées refusées.
//  - Météo : Open-Meteo (gratuit, sans compte ni clé).
import { agentInfo, resetAgentInfo, type ToolResult } from './agent'

/** Appel au pont local (agent/web.ts) avec le jeton de session ; jeton périmé (serveur redémarré) : redemandé une fois. */
async function pont<T>(chemin: string, corps?: unknown, retry = true): Promise<T> {
  const { token } = await agentInfo()
  const r = await fetch(
    `/agent/web/${chemin}`,
    corps === undefined
      ? { headers: { 'x-lumen-token': token } }
      : { method: 'POST', headers: { 'Content-Type': 'application/json', 'x-lumen-token': token }, body: JSON.stringify(corps) },
  )
  if (r.status === 401 && retry) {
    resetAgentInfo()
    return pont<T>(chemin, corps, false)
  }
  return (await r.json()) as T
}

/** `complet` : la page entière pour l'interface quand le modèle n'en lit qu'un passage (agent/web.ts, pageEnTexte). */
const enOutil = (p: Promise<{ ok?: boolean; output?: string; complet?: unknown }>): Promise<ToolResult> =>
  p.then(
    (r) => ({ ok: r.ok !== false, output: String(r.output ?? ''), ...(typeof r.complet === 'string' && r.complet ? { complet: r.complet } : {}) }),
    (e: Error) => ({ ok: false, output: `Recherche web injoignable : ${e.message}` }),
  )

// ---------- Recherche ----------
export function webSearch(query: string, maxResults = 5, ville = ''): Promise<ToolResult> {
  const q = query.trim()
  if (!q) return Promise.resolve({ ok: false, output: 'Paramètre « query » manquant.' })
  const max = Math.min(10, Math.max(1, Math.round(maxResults) || 5))
  return enOutil(pont('search', { query: q, max_results: max, ville }))
}

// ---------- Lecture d'une page ----------
/**
 * Le modèle lit un passage de la page (≈ 6 000 caractères) ; `start` : où commence le passage suivant (donné à la fin
 * du précédent, avec les sections suivantes). L'interface reçoit la page entière (`complet`). `vue` : « technique »
 * (comment la page est faite) ou « source » (son code) au lieu du texte.
 */
export function webFetch(url: string, start = 0, vue = ''): Promise<ToolResult> {
  return enOutil(pont('fetch', { url: url.trim(), start: Math.max(0, Math.floor(Number(start)) || 0), ...(vue ? { vue } : {}) }))
}

// ---------- Voir une page (agent/navigateur.ts : navigateur sans interface, derrière le mandataire filtrant) ----------
type ReponseVue = { ok?: boolean; output?: string; image?: string; url?: string; titre?: string }

/**
 * Capture de l'écran (JPEG, data URL) et texte visible. La capture est gardée avec l'appel d'outil : affichée en miniature
 * dans le fil, et jointe au résultat pour les modèles qui lisent les images (src/chat.ts, buildMessages).
 */
export async function webView(url: string, defiler = 0): Promise<ToolResult> {
  const u = url.trim()
  if (!u) return { ok: false, output: 'Paramètre « url » manquant.' }
  try {
    const r = await pont<ReponseVue>('view', { url: u, defiler: Math.min(30, Math.max(0, Math.round(defiler) || 0)) })
    const image = typeof r.image === 'string' && r.image.startsWith('data:image/jpeg;base64,') ? r.image : undefined
    return {
      ok: r.ok !== false,
      output: String(r.output ?? ''),
      ...(image ? { image } : {}),
      ...(image || r.url ? { page: { url: String(r.url ?? u), titre: String(r.titre ?? '') } } : {}),
    }
  } catch (e) {
    return { ok: false, output: `Navigateur de Lumen injoignable : ${(e as Error).message}` }
  }
}

// ---------- Navigateur que l'IA pilote (agent/navigation.ts : un onglet gardé par conversation) ----------
type ReponseNav = ReponseVue & { accord?: { jeton?: unknown; categorie?: unknown; texte?: unknown } }

/**
 * Outil browser_* (open, click, type, key, scroll, back, read) dans l'onglet de la conversation `conv`. `accord` : jeton
 * rendu par une demande précédente, après « Autoriser » de l'utilisateur (src/chat.ts) ; jamais donné par le modèle.
 */
export async function navigateur(conv: string, outil: string, args: Record<string, unknown>, accord?: string): Promise<ToolResult> {
  try {
    const r = await pont<ReponseNav>('navigateur', { conv, outil, args, ...(accord ? { accord } : {}) })
    const image = typeof r.image === 'string' && r.image.startsWith('data:image/jpeg;base64,') ? r.image : undefined
    const a = r.accord
    return {
      ok: r.ok !== false,
      output: String(r.output ?? ''),
      ...(image ? { image } : {}),
      ...(r.url ? { page: { url: String(r.url), titre: String(r.titre ?? '') } } : {}),
      ...(a && typeof a.jeton === 'string' ? { accord: { jeton: a.jeton, categorie: String(a.categorie ?? ''), texte: String(a.texte ?? '') } } : {}),
    }
  } catch (e) {
    return { ok: false, output: `Navigateur de Lumen injoignable : ${(e as Error).message}` }
  }
}

export type EcranNavigateur = { image: Blob; url: string; titre: string; etat: 'libre' | 'ia' | 'pret' }

/** Image en direct de l'onglet de la conversation (panneau « Navigateur ») ; null s'il n'y en a pas. */
export async function ecranNavigateur(conv: string, signal?: AbortSignal, retry = true): Promise<EcranNavigateur | null> {
  const { token } = await agentInfo()
  const r = await fetch(`/agent/web/navigateur/ecran?conv=${encodeURIComponent(conv)}`, { headers: { 'x-lumen-token': token }, cache: 'no-store', signal })
  if (r.status === 401 && retry) {
    resetAgentInfo()
    return ecranNavigateur(conv, signal, false)
  }
  if (r.status === 204) return null
  if (!r.ok) throw new Error(`écran du navigateur : ${r.status}`)
  const lire = (k: string) => {
    try {
      return decodeURIComponent(r.headers.get(k) ?? '')
    } catch {
      return ''
    }
  }
  const etat = r.headers.get('x-lumen-etat')
  return { image: await r.blob(), url: lire('x-lumen-url'), titre: lire('x-lumen-titre'), etat: etat === 'libre' || etat === 'ia' ? etat : 'pret' }
}

/** Ce que fait l'utilisateur dans le panneau : clic, molette, touche, texte, adresse, retour, prise de main… */
export const entreeNavigateur = (conv: string, entree: Record<string, unknown>) => pont<{ ok: boolean; output?: string; libre?: boolean }>('navigateur/entree', { ...entree, conv })
export const fermerNavigateur = (conv: string) => pont<{ ok: boolean }>('navigateur/fermer', { conv })

// ---------- Réglages (Réglages → Recherche Internet) : clés facultatives et quota de Mwmbl ----------
export type CleWeb = 'brave' | 'marginalia' | 'mwmbl'
export type ReglagesWeb = { cles: Record<CleWeb, boolean>; mwmbl: { mois: string; utilisees: number; limite: number } }
export const reglagesWeb = () => pont<ReglagesWeb>('reglages')
/** {"brave": "…"} enregistre la clé, {"brave": null} la retire. Les valeurs ne reviennent jamais vers l'interface. */
export const enregistrerClesWeb = (cles: Partial<Record<CleWeb, string | null>>) => pont<ReglagesWeb>('reglages', { cles })

// ---------- Météo (Open-Meteo) ----------
const WMO: Record<number, string> = {
  0: 'ciel dégagé', 1: 'plutôt dégagé', 2: 'partiellement nuageux', 3: 'couvert', 45: 'brouillard', 48: 'brouillard givrant',
  51: 'bruine légère', 53: 'bruine', 55: 'bruine forte', 56: 'bruine verglaçante', 57: 'bruine verglaçante forte',
  61: 'pluie faible', 63: 'pluie', 65: 'pluie forte', 66: 'pluie verglaçante', 67: 'pluie verglaçante forte',
  71: 'neige faible', 73: 'neige', 75: 'neige forte', 77: 'grains de neige', 80: 'averses faibles', 81: 'averses',
  82: 'averses violentes', 85: 'averses de neige', 86: 'fortes averses de neige', 95: 'orage', 96: 'orage avec grêle', 99: 'orage avec forte grêle',
}
const sky = (code: number) => WMO[code] ?? `code météo ${code}`

type Place = { name: string; latitude: number; longitude: number; country?: string; country_code?: string; admin1?: string; timezone?: string }

async function geocode(location: string): Promise<Place | null> {
  const [name, ...rest] = location.split(',').map((x) => x.trim())
  const hint = rest.join(' ').toLowerCase()
  const r = await fetch(`https://geocoding-api.open-meteo.com/v1/search?count=5&language=fr&format=json&name=${encodeURIComponent(name)}`)
  if (!r.ok) throw new Error(`géocodage : ${r.status}`)
  const places = ((await r.json()) as { results?: Place[] }).results ?? []
  // « Paris, Texas » : on préfère le résultat qui correspond au pays / à la région donnés
  return (
    (hint && places.find((p) => [p.country, p.country_code, p.admin1].some((v) => v && hint.includes(v.toLowerCase())))) ||
    places[0] ||
    null
  )
}

export async function weather(location: string, days = 3): Promise<ToolResult> {
  if (!location.trim()) return { ok: false, output: "Ville inconnue : demande à l'utilisateur dans quelle ville il se trouve (il peut aussi la renseigner dans Réglages)." }
  const place = await geocode(location)
  if (!place) return { ok: false, output: `Lieu introuvable : « ${location} ». Demande une orthographe plus précise.` }
  const n = Math.min(7, Math.max(1, Math.round(days) || 3))
  const q = new URLSearchParams({
    latitude: String(place.latitude),
    longitude: String(place.longitude),
    timezone: 'auto',
    forecast_days: String(n),
    current: 'temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m,wind_gusts_10m',
    daily: 'weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max,sunrise,sunset',
  })
  const r = await fetch(`https://api.open-meteo.com/v1/forecast?${q}`)
  if (!r.ok) return { ok: false, output: `Service météo indisponible (${r.status}).` }
  const w = (await r.json()) as {
    current: Record<string, number | string>
    daily: Record<string, (number | string)[]>
  }
  const c = w.current
  const d = w.daily
  const hm = (iso: unknown) => String(iso).slice(11, 16)
  const day = (iso: string) =>
    new Date(`${iso}T12:00:00`).toLocaleDateString('fr-FR', { weekday: 'long', day: 'numeric', month: 'long' })
  const where = [place.name, place.admin1, place.country].filter(Boolean).join(', ')
  const lines = [
    `Météo pour ${where} (source : Open-Meteo, heure locale ${hm(c.time)}).`,
    `Maintenant : ${sky(Number(c.weather_code))}, ${c.temperature_2m} °C (ressenti ${c.apparent_temperature} °C), humidité ${c.relative_humidity_2m} %, vent ${c.wind_speed_10m} km/h (rafales ${c.wind_gusts_10m} km/h), précipitations ${c.precipitation} mm.`,
    '',
    'Prévisions :',
    ...(d.time as string[]).map(
      (t, i) =>
        `- ${day(t)} : ${sky(Number(d.weather_code[i]))}, ${d.temperature_2m_min[i]} à ${d.temperature_2m_max[i]} °C, pluie ${d.precipitation_sum[i]} mm (risque ${d.precipitation_probability_max[i] ?? '?'} %), vent max ${d.wind_speed_10m_max[i]} km/h, soleil ${hm(d.sunrise[i])}–${hm(d.sunset[i])}`,
    ),
  ]
  return { ok: true, output: lines.join('\n') }
}
