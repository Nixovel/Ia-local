// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import hljs from 'highlight.js/lib/common'

const escapeHtml = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

// Mermaid n'est pas chargé (dépendance trop lourde) : ses diagrammes s'affichent en code, colorés par cette
// petite grammaire (mots-clés, flèches, libellés, commentaires).
hljs.registerLanguage('mermaid', () => ({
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

/** Renvoie le HTML coloré (classes .hljs-*) ou le texte échappé si le langage est inconnu. */
export function highlight(code: string, lang: string): string {
  const l = (lang || '').toLowerCase()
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
