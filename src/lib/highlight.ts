// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import type { HLJSApi } from 'highlight.js'

/**
 * Coloration du code (highlight.js, ≈ 250 Ko) chargée à la demande : elle ne retarde pas le démarrage. Tant qu'elle
 * n'est pas là, le code s'affiche en texte (échappé) ; `useColoration` redessine les blocs dès qu'elle arrive. Elle est
 * demandée au premier bloc de code affiché, et de toute façon peu après le démarrage (prechargerColoration).
 */
let hljs: HLJSApi | null = null
let chargement: Promise<HLJSApi> | null = null
const abonnes = new Set<() => void>()

const escapeHtml = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

// Mermaid n'est pas chargé (dépendance trop lourde) : ses diagrammes s'affichent en code, colorés par cette
// petite grammaire (mots-clés, flèches, libellés, commentaires).
function grammaireMermaid(h: HLJSApi) {
  h.registerLanguage('mermaid', () => ({
    name: 'Mermaid',
    keywords: {
      $pattern: /[A-Za-z][\w-]*/,
      keyword:
        'graph flowchart sequenceDiagram classDiagram stateDiagram stateDiagram-v2 erDiagram gantt pie journey gitGraph ' +
        'mindmap timeline quadrantChart requirementDiagram sankey-beta xychart-beta block-beta C4Context subgraph end ' +
        'participant actor loop alt else opt par and critical break rect note over activate deactivate autonumber title ' +
        'section dateFormat axisFormat class classDef style linkStyle click direction state as commit branch checkout merge',
      literal: 'TB TD BT RL LR left right of',
    },
    contains: [
      { scope: 'comment', begin: /%%/, end: /$/ },
      { scope: 'string', begin: /"/, end: /"/ },
      { scope: 'string', begin: /\|/, end: /\|/ },
      { scope: 'operator', begin: /<?(?:-{2,}|={2,}|-\.+-?|~{3})[>xo]?|-->>|->>|-x|--x|-\)|<\|--|\*--|o--|\.\.>|\.\.\|>/ },
      { scope: 'string', begin: /\[/, end: /\]/ },
      { scope: 'string', begin: /\(\(?/, end: /\)?\)/ },
      { scope: 'string', begin: /\{\{?/, end: /\}?\}/ },
      { scope: 'number', begin: /\b\d+(\.\d+)?\b/ },
    ],
  }))
}

/** Charge highlight.js (une seule fois) ; les blocs affichés se recolorent quand il arrive. */
export function chargerColoration(): Promise<HLJSApi> {
  chargement ??= import('highlight.js/lib/common').then((m) => {
    const h = m.default
    grammaireMermaid(h)
    hljs = h
    for (const f of abonnes) f()
    return h
  })
  return chargement
}

/** Après le démarrage, quand la page n'a rien d'autre à faire : la coloration est prête avant le premier bloc. */
export function prechargerColoration() {
  const go = () => void chargerColoration().catch(() => {})
  // Pas pendant les premières secondes, où l'on commence souvent à taper (un bloc de code affiché, lui, la charge aussitôt)
  setTimeout(() => (typeof requestIdleCallback === 'function' ? requestIdleCallback(go, { timeout: 4000 }) : go()), 2500)
}

/** Pour useSyncExternalStore : prévient quand la coloration est chargée. */
export const abonnerColoration = (f: () => void) => {
  abonnes.add(f)
  return () => void abonnes.delete(f)
}
export const colorationPrete = () => hljs !== null

/** Renvoie le HTML coloré (classes .hljs-*) ou le texte échappé si le langage est inconnu (ou la coloration pas encore là). */
export function highlight(code: string, lang: string): string {
  const l = (lang || '').toLowerCase()
  if (!hljs) {
    if (l) void chargerColoration().catch(() => {})
    return escapeHtml(code)
  }
  if (l && hljs.getLanguage(l)) {
    try {
      return hljs.highlight(code, { language: l, ignoreIllegals: true }).value
    } catch {
      /* repli sur le texte brut */
    }
  }
  return escapeHtml(code)
}

const LABELS: Record<string, string> = {
  py: 'Python', python: 'Python', js: 'JavaScript', javascript: 'JavaScript', jsx: 'JSX', ts: 'TypeScript',
  typescript: 'TypeScript', tsx: 'TSX', html: 'HTML', xml: 'XML', svg: 'SVG', css: 'CSS', scss: 'SCSS', json: 'JSON',
  yaml: 'YAML', yml: 'YAML', bash: 'Bash', sh: 'Shell', shell: 'Shell', zsh: 'Zsh', sql: 'SQL', go: 'Go', rust: 'Rust',
  rs: 'Rust', java: 'Java', kotlin: 'Kotlin', swift: 'Swift', c: 'C', cpp: 'C++', csharp: 'C#', cs: 'C#', php: 'PHP',
  ruby: 'Ruby', markdown: 'Markdown', md: 'Markdown', dockerfile: 'Dockerfile', makefile: 'Makefile', lua: 'Lua',
  toml: 'TOML', ini: 'INI', diff: 'Diff', text: 'Texte', txt: 'Texte', plaintext: 'Texte', mermaid: 'Mermaid',
}
export const langLabel = (lang: string) => LABELS[lang.toLowerCase()] ?? (lang ? lang : 'Texte')
