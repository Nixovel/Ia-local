// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Boîte à outils de l'IA : elle fabrique elle-même des outils réutilisables (install_tool), gardés d'une conversation
// à l'autre (IndexedDB). Deux sortes :
//  - « command » : un modèle de commande shell, exécuté par le pont via run_command (le mode Agent + validation s'appliquent).
//  - « web » : une recherche Internet (web_search) ou la lecture d'une page (web_fetch), en lecture seule (sans validation).
// Les paramètres sont déduits des {{accolades}} du modèle de commande : simple et robuste, même pour les petits modèles.
import { useSyncExternalStore } from 'react'
import { get as idbGet, set as idbSet } from 'idb-keyval'
import type { OllamaTool } from './ollama'
import { callTool, TOOL_NAMES, type ToolResult } from './agent'
import { webFetch, webSearch } from './web'

export type CustomTool = {
  name: string
  description: string
  kind: 'command' | 'web'
  web?: 'search' | 'fetch' // kind === 'web'
  template: string // commande / recherche / URL, avec des {{paramètres}}
  params: string[] // déduits des {{…}} du modèle
  createdAt: number
}

const KEY = 'lumen-toolbox'
const NAME_RE = /^[a-z][a-z0-9_]{1,39}$/
const PH = /\{\{\s*([a-zA-Z][a-zA-Z0-9_]*)\s*\}\}/g

// ---------- Méta-outils (fabriquer / lister / retirer) ----------
type Param = { type: string; description: string; enum?: string[] }
const fn = (name: string, description: string, properties: Record<string, Param>, required: string[]): OllamaTool => ({
  type: 'function',
  function: { name, description, parameters: { type: 'object', properties, required } },
})

export const META_TOOLS: OllamaTool[] = [
  fn(
    'install_tool',
    "Fabrique un outil réutilisable et le range dans ta boîte à outils (il restera disponible plus tard). À faire quand une même action risque de resservir. L'outil s'appelle ensuite comme n'importe quel autre.",
    {
      name: { type: 'string', description: 'Identifiant court en minuscules, chiffres et « _ » (ex. « cours_crypto », « ouvrir_projet »)' },
      description: { type: 'string', description: "À quoi sert l'outil et quand l'utiliser (c'est ce qui te permettra de le choisir plus tard)" },
      kind: { type: 'string', description: '« command » = une commande du terminal ; « web » = une recherche Internet ou la lecture d’une page', enum: ['command', 'web'] },
      command: {
        type: 'string',
        description:
          "Le modèle d'action, avec les paramètres entre accolades doubles. command : une commande shell, ex. « ffmpeg -i {{fichier}} {{sortie}}.mp3 ». web : la recherche, ex. « cours du {{crypto}} en euros » (web_mode=search), ou l'URL à lire, ex. « https://exemple.com/{{page}} » (web_mode=fetch).",
      },
      web_mode: { type: 'string', description: 'Pour kind=web : « search » (recherche, par défaut) ou « fetch » (lire une page à une URL)', enum: ['search', 'fetch'] },
    },
    ['name', 'description', 'kind', 'command'],
  ),
  fn('list_tools', 'Montre les outils déjà installés dans ta boîte à outils.', {}, []),
  fn('remove_tool', 'Retire un outil de ta boîte à outils.', { name: { type: 'string', description: "Nom de l'outil à retirer" } }, ['name']),
]
export const META_TOOL_NAMES = new Set(META_TOOLS.map((t) => t.function.name))
const RESERVED = new Set<string>([...TOOL_NAMES, ...META_TOOL_NAMES, 'fetch_url'])

// ---------- État persistant ----------
let tools: CustomTool[] = []
const listeners = new Set<() => void>()
const emit = () => {
  for (const l of listeners) l()
}
const save = () => {
  void idbSet(KEY, tools).catch((e) => console.error('Boîte à outils : sauvegarde impossible', e))
  emit()
}
function isValid(t: unknown): t is CustomTool {
  const o = t as CustomTool
  return !!o && typeof o.name === 'string' && (o.kind === 'command' || o.kind === 'web') && typeof o.template === 'string' && Array.isArray(o.params)
}
void idbGet<CustomTool[]>(KEY)
  .then((v) => {
    if (Array.isArray(v)) {
      tools = v.filter(isValid)
      emit()
    }
  })
  .catch(() => {})

const byName = (n: string) => tools.find((t) => t.name === n)
const placeholders = (t: string): string[] => {
  const out: string[] = []
  for (const m of t.matchAll(PH)) if (!out.includes(m[1])) out.push(m[1])
  return out
}
/** Guillemets simples POSIX : la valeur reste un seul argument, quoi qu'elle contienne. */
const shq = (v: string) => `'${v.replace(/'/g, "'\\''")}'`
const fill = (template: string, args: Record<string, unknown>, escape: (v: string) => string) =>
  template.replace(PH, (_, name: string) => {
    const v = args[name]
    return escape(v == null ? '' : String(v))
  })

// ---------- Définitions envoyées au modèle ----------
function toOllama(t: CustomTool): OllamaTool {
  const properties: Record<string, Param> = {}
  for (const p of t.params) properties[p] = { type: 'string', description: `Valeur de « ${p} »` }
  return fn(t.name, t.description, properties, [...t.params])
}

/** Outils custom proposés au modèle selon les modes actifs (command ↔ Agent, web ↔ Recherche Internet). */
export function customToolDefs(opts: { agent: boolean; web: boolean }): OllamaTool[] {
  return tools.filter((t) => (t.kind === 'command' ? opts.agent : opts.web)).map(toOllama)
}

// ---------- Nature d'un appel ----------
export type DynKind = 'meta' | 'command' | 'web'
export function dynamicKind(name: string): DynKind | undefined {
  if (META_TOOL_NAMES.has(name)) return 'meta'
  const t = byName(name)
  return t ? t.kind : undefined
}
export const isDynamicTool = (name: string) => META_TOOL_NAMES.has(name) || !!byName(name)

// ---------- Consignes système (ajoutées quand la fabrique est disponible) ----------
export function toolboxSystemPrompt(opts: { agent: boolean; web: boolean }): string {
  const lines = [
    'Tu peux te fabriquer tes propres outils et les garder dans ta boîte à outils (ils restent disponibles dans les prochaines conversations).',
    '- install_tool : un nom court, une description, kind = « command » (une commande du terminal) ou « web » (une recherche Internet ou la lecture d’une page), et « command » = le modèle d’action avec des {{paramètres}} entre accolades. Les paramètres sont déduits des accolades.',
    '- Fabrique un outil seulement quand la même action peut resservir ; sinon agis directement avec les outils de base. list_tools montre ta boîte, remove_tool enlève un outil.',
    opts.agent
      ? "- Les outils « command » s'exécutent sur l'ordinateur de l'utilisateur : il les valide à chaque fois, comme run_command."
      : '- Un outil « command » (terminal) ne peut s’exécuter que si le mode Agent est activé.',
  ]
  const installed = tools.filter((t) => (t.kind === 'command' ? opts.agent : opts.web))
  if (installed.length) lines.push(`Déjà dans ta boîte : ${installed.map((t) => t.name).join(', ')}.`)
  return lines.join('\n')
}

// ---------- Exécution ----------
function install(args: Record<string, unknown>): ToolResult {
  const name = String(args.name ?? '').trim()
  const description = String(args.description ?? '').trim()
  const kind = String(args.kind ?? '').trim()
  const template = String(args.command ?? '').trim()
  const web: 'search' | 'fetch' = String(args.web_mode ?? 'search').trim() === 'fetch' ? 'fetch' : 'search'
  if (!NAME_RE.test(name)) return { ok: false, output: '« name » invalide : minuscules, chiffres et « _ », 2 à 40 caractères (ex. « ouvrir_github »).' }
  if (RESERVED.has(name)) return { ok: false, output: `« ${name} » est déjà un outil de base de Lumen : choisis un autre nom.` }
  if (kind !== 'command' && kind !== 'web') return { ok: false, output: '« kind » doit être « command » (terminal) ou « web » (Internet).' }
  if (!description) return { ok: false, output: "« description » manquante : explique à quoi sert l'outil et quand l'utiliser." }
  if (!template) return { ok: false, output: '« command » manquant : la commande (kind=command) ou la recherche / l’URL (kind=web).' }
  if (kind === 'web' && web === 'fetch' && !/https?:\/\//i.test(template))
    return { ok: false, output: 'Pour web_mode=fetch, « command » doit être une URL http(s) (avec d’éventuels {{paramètres}}).' }
  const params = placeholders(template)
  const tool: CustomTool = { name, description, kind, ...(kind === 'web' ? { web } : {}), template, params, createdAt: Date.now() }
  const existed = !!byName(name)
  tools = [...tools.filter((t) => t.name !== name), tool]
  save()
  const how = kind === 'command' ? 'commande terminal' : web === 'fetch' ? 'lecture de page web' : 'recherche web'
  return {
    ok: true,
    output:
      `${existed ? 'Outil mis à jour' : 'Nouvel outil installé'} : « ${name} » (${how}).` +
      `${params.length ? ` Paramètres : ${params.join(', ')}.` : ''}` +
      ` Tu peux maintenant l'appeler comme n'importe quel outil.` +
      `${kind === 'command' ? " L'utilisateur validera chaque exécution." : ''}`,
  }
}

function listText(): string {
  if (!tools.length) return "Ta boîte à outils est vide. Utilise install_tool pour en fabriquer un."
  return [
    'Outils installés dans ta boîte :',
    ...tools.map(
      (t) => `- ${t.name} (${t.kind === 'command' ? 'terminal' : t.web === 'fetch' ? 'page web' : 'recherche web'})${t.params.length ? ` [${t.params.join(', ')}]` : ''} : ${t.description}`,
    ),
  ].join('\n')
}

/** Appelé par la boucle d'agent pour un méta-outil (install/list/remove). */
export async function runMetaTool(name: string, args: Record<string, unknown>): Promise<ToolResult> {
  if (name === 'list_tools') return { ok: true, output: listText() }
  if (name === 'remove_tool') {
    const n = String(args.name ?? '').trim()
    if (!byName(n)) return { ok: false, output: `Aucun outil « ${n} » dans ta boîte.` }
    tools = tools.filter((t) => t.name !== n)
    save()
    return { ok: true, output: `Outil « ${n} » retiré de ta boîte.` }
  }
  if (name === 'install_tool') return install(args)
  return { ok: false, output: `Méta-outil inconnu : ${name}` }
}

/** Appelé par la boucle d'agent pour un outil custom : on le déplie vers run_command ou web_search/web_fetch. */
export async function runCustomTool(name: string, args: Record<string, unknown>, cwd: string): Promise<ToolResult> {
  const t = byName(name)
  if (!t) return { ok: false, output: `Outil inconnu : ${name}` }
  if (t.kind === 'command') {
    const command = fill(t.template, args, shq)
    return callTool('run_command', { command, cwd }, cwd)
  }
  const value = fill(t.template, args, (v) => v).trim()
  return t.web === 'fetch' ? webFetch(value) : webSearch(value, 5)
}

/** Aperçu lisible avant validation (carte d'outil) : la commande réellement exécutée, ou la recherche / l'URL. */
export function previewCustom(name: string, args: Record<string, unknown>): string | null {
  const t = byName(name)
  if (!t) return null
  if (t.kind === 'command') return fill(t.template, args, shq)
  return `${t.web === 'fetch' ? 'Lire' : 'Rechercher'} : ${fill(t.template, args, (v) => v).trim()}`
}

// ---------- Interface (React) ----------
const subscribe = (cb: () => void) => {
  listeners.add(cb)
  return () => {
    listeners.delete(cb)
  }
}
export const toolboxTools = () => tools
export function useToolbox(): CustomTool[] {
  return useSyncExternalStore(subscribe, () => tools, () => tools)
}
export function removeToolByName(n: string) {
  if (!byName(n)) return
  tools = tools.filter((t) => t.name !== n)
  save()
}
