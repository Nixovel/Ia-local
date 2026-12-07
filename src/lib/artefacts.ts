// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Artefacts : pages HTML, composants de démonstration (HTML + CSS + JS) et dessins SVG écrits par le modèle,
 * affichés en direct dans le panneau « Aperçu ».
 *
 * Sécurité de l'aperçu (vérifiée dans le navigateur) — le code du modèle n'atteint ni le réseau, ni Lumen :
 *   1. iframe extérieure `sandbox="allow-scripts"` SANS allow-same-origin : origine opaque, aucun accès à la page de
 *      Lumen, à son stockage (conversations, réglages) ni à ses cookies ; ni formulaires, ni fenêtres, ni téléchargements ;
 *   2. son document (l'« enveloppe ») porte une CSP stricte (`default-src 'none'`, aucune adresse autorisée) et
 *      `frame-src 'none'` : l'iframe intérieure, qui contient la page du modèle, ne peut naviguer NULLE PART — un
 *      `location.href = 'https://…'` est refusé AVANT la requête (la CSP du parent s'applique aux navigations de ses
 *      cadres ; sans cette enveloppe, une iframe srcdoc peut se rendre sur n'importe quel site) ;
 *   3. la page du modèle, elle aussi sandboxée, hérite de cette CSP (et la redéclare) : ni fetch, ni XHR, ni
 *      WebSocket, ni image, police, script ou feuille de style distants, ni worker, ni sous-cadre, ni formulaire envoyé ;
 *   4. un petit script de garde, exécuté avant le sien, retire WebRTC (seul moyen de joindre un serveur que la CSP
 *      ne couvre pas), refuse la création de sous-cadres (about:blank échapperait à la garde) et rejoue l'événement
 *      « submit » des formulaires (bloqués par le bac à sable) pour que les démonstrations restent utilisables.
 * Seul échange : la page peut signaler sa position de défilement à Lumen (un nombre, vérifié), pour que l'aperçu
 * reste au même endroit quand il se met à jour pendant l'écriture.
 */
import type { CodeFile } from './codeblocks'

export type GenreArtefact = 'html' | 'svg'

const nomDeBase = (p: string) => p.split('/').pop() || p

/** Bloc de code qui contient un dessin SVG (```svg, ou ```xml / ```html qui commence par <svg). */
export const isSvgCode = (code: string, lang: string, filename = '') =>
  lang === 'svg' || /\.svg$/i.test(filename) || (/^(xml|html|)$/i.test(lang) && /^\s*(<\?xml[^>]*>\s*)?(<!--[\s\S]*?-->\s*)?<svg[\s>]/i.test(code))

const DOCUMENT_HTML = /^\s*(<!--[\s\S]*?-->\s*)*<(!doctype\s+html|html[\s>]|head[\s>]|body[\s>])/i

/** Ce bloc peut-il s'afficher en aperçu ? */
export function genreArtefact(f: Pick<CodeFile, 'code' | 'lang' | 'filename'>): GenreArtefact | null {
  if (isSvgCode(f.code, f.lang, f.filename)) return 'svg'
  const l = f.lang.toLowerCase()
  if (/^(html|htm|xhtml)$/.test(l) || /\.html?$/i.test(f.filename)) return /<[a-z!]/i.test(f.code) ? 'html' : null
  if (/^(xml|)$/.test(l) && DOCUMENT_HTML.test(f.code)) return 'html'
  return null
}

export type Artefact = { id: string; genre: GenreArtefact; titre: string; versions: CodeFile[] }

const ENTITES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', '#39': "'" }
const decoder = (s: string) =>
  s
    .replace(/<[^>]*>/g, '')
    .replace(/&(amp|lt|gt|quot|apos|nbsp|#39);/g, (_m, e: string) => ENTITES[e])
    .replace(/\s+/g, ' ')
    .trim()

const titreBalise = (code: string) => {
  const t = code.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1]
  return t ? decoder(t).slice(0, 80) : ''
}

/** Titre lisible : <title>, sinon premier <h1>, sinon le nom du fichier, sinon le genre. */
export function titreArtefact(f: CodeFile, genre: GenreArtefact): string {
  const t = titreBalise(f.code)
  if (t) return t
  if (genre === 'html') {
    const h1 = f.code.match(/<h1[^>]*>([\s\S]*?)<\/h1>/i)?.[1]
    if (h1 && decoder(h1)) return decoder(h1).slice(0, 80)
  }
  if (f.named) return nomDeBase(f.filename)
  if (genre === 'svg') return 'Dessin SVG'
  return DOCUMENT_HTML.test(f.code) ? 'Page HTML' : 'Composant HTML'
}

/**
 * Artefacts de la conversation, versions successives regroupées : même fichier nommé, sinon même <title>,
 * sinon même genre (une conversation retouche en général une seule page à la fois).
 */
export function artefactsDe(files: CodeFile[]): Artefact[] {
  const map = new Map<string, Artefact>()
  for (const f of files) {
    if (f.source === 'upload') continue
    const genre = genreArtefact(f)
    if (!genre) continue
    const titre = titreBalise(f.code)
    const id = f.named ? `f:${f.filename}` : titre ? `t:${genre}:${titre.toLowerCase()}` : `g:${genre}`
    const a = map.get(id)
    if (a) {
      a.versions.push(f)
      a.titre = titreArtefact(f, genre)
    } else map.set(id, { id, genre, titre: titreArtefact(f, genre), versions: [f] })
  }
  return [...map.values()]
}

export function trouverArtefact(arts: Artefact[], key: string): { artefact: Artefact; index: number } | null {
  for (const a of arts) {
    const index = a.versions.findIndex((v) => v.key === key)
    if (index >= 0) return { artefact: a, index }
  }
  return null
}

// ---------- Assemblage : HTML + templates + CSS + JS de la conversation ----------

const isExternal = (url: string) => /^(https?:)?\/\//i.test(url) || url.startsWith('data:')

function findFile(all: CodeFile[], ref: string): CodeFile | undefined {
  const clean = ref.split(/[?#]/)[0].replace(/^\.?\/+/, '')
  if (!clean) return undefined
  return (
    all.find((f) => f.filename === clean) ??
    all.find((f) => f.filename.endsWith('/' + clean) || clean.endsWith('/' + f.filename)) ??
    all.find((f) => nomDeBase(f.filename) === nomDeBase(clean))
  )
}

const BLOCK = /\{%-?\s*block\s+(\w+)\s*-?%\}([\s\S]*?)\{%-?\s*endblock(?:\s+\w+)?\s*-?%\}/g

/** Simule le strict nécessaire de Jinja/Django pour un aperçu statique (pas de serveur dans l'aperçu). */
function renderTemplate(src: string, all: CodeFile[], depth = 0): string {
  let s = src.replace(/\{#[\s\S]*?#\}/g, '')
  const ext = s.match(/\{%-?\s*extends\s+["']([^"']+)["']\s*-?%\}/)
  if (ext && depth < 4) {
    const base = findFile(all, ext[1]) ?? findFile(all, `templates/${ext[1]}`)
    if (base) {
      const blocks = new Map<string, string>()
      for (const m of s.matchAll(BLOCK)) blocks.set(m[1], m[2])
      s = base.code.replace(BLOCK, (_m, name: string, def: string) => blocks.get(name) ?? def)
      return renderTemplate(s, all, depth + 1)
    }
  }
  return s
    .replace(/\{%-?\s*include\s+["']([^"']+)["'][^%]*%\}/g, (_m, p: string) => findFile(all, p)?.code ?? '')
    .replace(/\{\{\s*url_for\(\s*['"]static['"]\s*,\s*filename\s*=\s*['"]([^'"]+)['"]\s*\)\s*\}\}/g, 'static/$1')
    .replace(/\{%-?\s*(?:else|elif\b[^%]*)-?%\}[\s\S]*?(?=\{%-?\s*endif\s*-?%\})/g, '') // garde la 1re branche des if
    .replace(/\{%[\s\S]*?%\}/g, '')
    .replace(/\{\{[\s\S]*?\}\}/g, '')
}

/** HTML prêt pour l'aperçu : templates résolus, CSS et JS locaux intégrés. `inclus` : clés des fichiers intégrés. */
export function buildPreview(file: CodeFile, all: CodeFile[]): { html: string; jinja: boolean; inclus: Set<string> } {
  const inclus = new Set<string>()
  const jinja = /\{%|\{\{/.test(file.code)
  let s = jinja ? renderTemplate(file.code, all) : file.code
  s = s.replace(/<link\b[^>]*>/gi, (tag) => {
    const href = tag.match(/href=["']([^"']+)["']/i)?.[1]
    if (!href || isExternal(href) || !/stylesheet/i.test(tag)) return tag
    const css = findFile(all, href)
    if (!css) return tag
    inclus.add(css.key)
    return `<style>/* ${css.filename} */\n${css.code}\n</style>`
  })
  s = s.replace(/<script\b([^>]*?)\bsrc=["']([^"']+)["']([^>]*)>\s*<\/script>/gi, (tag, a: string, src: string, b: string) => {
    if (isExternal(src)) return tag
    const js = findFile(all, src)
    if (!js) return tag
    inclus.add(js.key)
    return `<script${a}${b}>/* ${js.filename} */\n${js.code.replace(/<\/script/gi, '<\\/script')}\n</script>`
  })
  return { html: s, jinja, inclus }
}

// ---------- Document de l'aperçu ----------

export const CSP_APERCU = [
  "default-src 'none'",
  "script-src 'unsafe-inline' 'unsafe-eval'",
  "style-src 'unsafe-inline'",
  'img-src data: blob:',
  'font-src data:',
  'media-src data: blob:',
  "connect-src 'none'",
  "frame-src 'none'",
  "child-src 'none'",
  "worker-src 'none'",
  "object-src 'none'",
  "manifest-src 'none'",
  "form-action 'none'",
  "base-uri 'none'",
].join('; ')

// Garde exécutée avant tout script de la page (voir l'en-tête de ce fichier).
const GARDE = `(()=>{'use strict';
const pd=Event.prototype.preventDefault;
addEventListener('click',e=>{const a=e.target instanceof Element?e.target.closest('a[href],area[href]'):null;if(a&&!/^\\s*(#|javascript:)/i.test(a.getAttribute('href')||''))pd.call(e)},true);
for(const k of ['RTCPeerConnection','webkitRTCPeerConnection','RTCDataChannel','RTCRtpSender','RTCRtpReceiver','RTCRtpTransceiver','RTCSessionDescription','RTCIceCandidate','RTCCertificate']){try{Object.defineProperty(window,k,{value:undefined,writable:false,configurable:false})}catch(_){}}
const cad=/^(iframe|frame|frameset|object|embed|portal|fencedframe)$/i,bal=/<\\s*(iframe|frame|frameset|object|embed|portal|fencedframe)\\b/gi;
const net=v=>typeof v==='string'?v.replace(bal,'<x-bloque'):v;
for(const[p,n]of[[Element.prototype,'innerHTML'],[Element.prototype,'outerHTML'],[ShadowRoot.prototype,'innerHTML']]){const d=Object.getOwnPropertyDescriptor(p,n);if(d&&d.set)Object.defineProperty(p,n,{get:d.get,set(v){d.set.call(this,net(v))},configurable:false,enumerable:d.enumerable})}
const enr=(p,n,f)=>{const o=p&&p[n];if(typeof o==='function')Object.defineProperty(p,n,{value:f(o),writable:false,configurable:false})};
enr(Element.prototype,'insertAdjacentHTML',o=>function(a,v){return o.call(this,a,net(v))});
enr(Element.prototype,'setHTMLUnsafe',o=>function(v,...r){return o.call(this,net(v),...r)});
enr(Range.prototype,'createContextualFragment',o=>function(v){return o.call(this,net(v))});
enr(Document.prototype,'write',o=>function(...a){return o.apply(this,a.map(net))});
enr(Document.prototype,'writeln',o=>function(...a){return o.apply(this,a.map(net))});
enr(Document.prototype,'createElement',o=>function(n,...r){return o.call(this,cad.test(String(n))?'x-bloque':n,...r)});
enr(Document.prototype,'createElementNS',o=>function(ns,n,...r){return o.call(this,ns,cad.test(String(n).split(':').pop())?'x-bloque':n,...r)});
const envoyer=(f,s)=>{if(!f.reportValidity())return;let ev;try{ev=new SubmitEvent('submit',{bubbles:true,cancelable:true,submitter:s||null})}catch(_){ev=new Event('submit',{bubbles:true,cancelable:true})}f.dispatchEvent(ev)};
enr(HTMLFormElement.prototype,'requestSubmit',()=>function(s){envoyer(this,s)});
addEventListener('click',e=>{const b=e.target instanceof Element?e.target.closest('button,input[type=submit],input[type=image]'):null;if(!b||!b.form||e.defaultPrevented)return;if(b.tagName==='BUTTON'&&(b.getAttribute('type')||'submit').toLowerCase()!=='submit')return;envoyer(b.form,b)});
addEventListener('keydown',e=>{const t=e.target;if(e.key!=='Enter'||e.defaultPrevented||e.isComposing||!(t instanceof HTMLInputElement)||!t.form)return;if(/^(button|checkbox|radio|file|color|range|submit|reset|image)$/i.test(t.type))return;pd.call(e);envoyer(t.form,null)});
let tm=0;addEventListener('scroll',()=>{clearTimeout(tm);tm=setTimeout(()=>{try{top.postMessage({lumenApercu:1,y:Math.round(scrollY)},'*')}catch(_){}},120)},{passive:true});
const y0=__Y0__;if(y0){const f=()=>scrollTo(0,y0);addEventListener('DOMContentLoaded',f);addEventListener('load',f)}
})();`

/** Adresses externes que la page voudrait charger (toutes bloquées) : pour l'expliquer à l'utilisateur. */
export function ressourcesExternes(html: string): string[] {
  const out = new Set<string>()
  const re = /(?:(?<![.\w-])(?:src|href|data|poster|action)\s*=\s*["']?|url\(\s*["']?|@import\s+["'])((?:https?:)?\/\/[^"'\s)>]+)/gi
  for (const m of html.matchAll(re)) {
    // un simple lien <a href> n'est pas une ressource chargée
    const avant = html.slice(Math.max(0, m.index - 200), m.index)
    if (/<a\b[^>]*$/i.test(avant)) continue
    out.add(m[1])
    if (out.size >= 30) break
  }
  return [...out]
}

const PARTIES_RETIREES: [RegExp, string][] = [
  [/<meta\b[^>]*http-equiv\s*=\s*["']?refresh[^>]*>/gi, ''],
  [/<base\b[^>]*>/gi, ''],
  [/<link\b[^>]*\brel\s*=\s*["']?(?:dns-prefetch|preconnect|prefetch|prerender|preload|modulepreload)[^>]*>/gi, ''],
  [/<\s*(iframe|frame|frameset|object|embed|portal|fencedframe)\b/gi, '<x-bloque'],
  [/<\/\s*(iframe|frame|frameset|object|embed|portal|fencedframe)\s*>/gi, '</x-bloque>'],
]

const FOND_SVG =
  'background-color:#f4f4f6;background-image:linear-gradient(45deg,#e9e9ee 25%,transparent 25%,transparent 75%,#e9e9ee 75%),linear-gradient(45deg,#e9e9ee 25%,transparent 25%,transparent 75%,#e9e9ee 75%);background-size:20px 20px;background-position:0 0,10px 10px'

/** Même message : CSS et JS séparés (composant de démonstration en trois blocs). */
function compagnons(f: CodeFile, all: CodeFile[], deja: Set<string>) {
  const voisins = all.filter((x) => x.msgId === f.msgId && x.key !== f.key && x.source !== 'upload' && !deja.has(x.key) && x.code.trim())
  const css = voisins.filter((x) => /^css$/i.test(x.lang) || /\.css$/i.test(x.filename))
  const js = voisins.filter(
    (x) =>
      (/^(js|javascript|mjs)$/i.test(x.lang) || /\.m?js$/i.test(x.filename)) &&
      // code pour Node (serveur, outils) : pas pour la page
      !/\brequire\s*\(|\bmodule\.exports\b|\bprocess\.(env|argv)\b|from\s+['"](express|fs|path|http|node:)/.test(x.code),
  )
  return { css, js }
}

/**
 * Document complet de l'aperçu (sans les protections, voir `securiser`). `scripts` faux pendant l'écriture : la
 * page se construit sans ses scripts (qui seraient coupés au milieu), ils démarrent quand le bloc est complet.
 */
export function documentApercu(f: CodeFile, all: CodeFile[], { scripts }: { scripts: boolean }): { html: string; jinja: boolean } {
  let code = f.code
  if (!scripts) {
    // Écriture en cours : on s'arrête à la dernière balise complète, sans les scripts
    const fin = code.lastIndexOf('>')
    code = fin >= 0 ? code.slice(0, fin + 1) : ''
    code = code.replace(/<script\b[\s\S]*?(<\/script>|$)/gi, '')
  }
  const genre = genreArtefact(f) ?? 'html'
  if (genre === 'svg') {
    const svg = code.replace(/^\s*<\?xml[^>]*>/, '')
    return {
      html: `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>html,body{margin:0;height:100%}body{display:grid;place-items:center;${FOND_SVG}}body>svg{max-width:calc(100vw - 48px);max-height:calc(100vh - 48px);height:auto}</style></head><body>${svg}</body></html>`,
      jinja: false,
    }
  }
  const base = buildPreview({ ...f, code }, all)
  let html = base.html
  const { css, js } = compagnons(f, all, base.inclus)
  const styles = css.map((x) => `<style>/* ${x.filename} */\n${x.code}\n</style>`).join('\n')
  const scriptsJoints = scripts ? js.map((x) => `<script>/* ${x.filename} */\n${x.code.replace(/<\/script/gi, '<\\/script')}\n</script>`).join('\n') : ''
  if (DOCUMENT_HTML.test(html)) {
    if (styles) html = /<\/head>/i.test(html) ? html.replace(/<\/head>/i, `${styles}\n</head>`) : styles + html
    if (scriptsJoints) html = /<\/body>/i.test(html) ? html.replace(/<\/body>(?![\s\S]*<\/body>)/i, `${scriptsJoints}\n</body>`) : html + scriptsJoints
  } else {
    // Fragment (composant) : une page minimale autour
    html =
      '<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
      '<style>body{margin:0;padding:24px;font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#18181b;background:#fff}</style>' +
      `${styles}</head><body>\n${html}\n${scriptsJoints}</body></html>`
  }
  return { html, jinja: base.jinja }
}

/** Ajoute la CSP et la garde en tête du document, retire ce qui pourrait sortir du bac à sable. */
export function securiser(html: string, defilement = 0): string {
  let s = html
  for (const [re, par] of PARTIES_RETIREES) s = s.replace(re, par)
  const tete = `<meta http-equiv="Content-Security-Policy" content="${CSP_APERCU}"><script>${GARDE.replace('__Y0__', String(Math.max(0, Math.round(defilement) || 0)))}</script>`
  // Juste après le doctype (le document reste en mode standard) ; le parseur range ces balises dans <head>
  const doctype = s.match(/^\s*(<!--[\s\S]*?-->\s*)*<!doctype[^>]*>/i)
  return doctype ? doctype[0] + tete + s.slice(doctype[0].length) : '<!doctype html>' + tete + s
}

const attr = (s: string) => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

// Script de l'enveloppe : quand la CSP bloque une navigation de la page (Chrome remplace alors le cadre par une page
// vide), la page est relancée et Lumen prévenu ; une page qui recommence sans cesse est arrêtée.
const RELANCE = `(()=>{let n=0,t0=Date.now();addEventListener('securitypolicyviolation',e=>{const d=e.effectiveDirective||e.violatedDirective||'';if(!/^(frame|child)-src/.test(d))return;try{top.postMessage({lumenApercu:1,bloque:String(e.blockedURI||'').slice(0,200)},'*')}catch(_){}if(Date.now()-t0>10000){n=0;t0=Date.now()}const f=document.querySelector('iframe');if(++n<=3&&f){f.srcdoc=f.srcdoc}else{document.body.innerHTML='<p style="margin:0;padding:28px;font:14px/1.5 system-ui,sans-serif;color:#71717a">Cette page essaie sans cesse de quitter l’aperçu : navigation bloquée.</p>'}})})()`

/**
 * Enveloppe : document de l'iframe extérieure. Sa CSP (frame-src 'none') interdit à l'iframe intérieure toute
 * navigation ; la page du modèle tourne dans l'iframe intérieure, elle aussi sandboxée.
 */
export function envelopper(docSecurise: string, titre: string, fond = '#fff'): string {
  return (
    `<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${CSP_APERCU}">` +
    `<title>${attr(titre)}</title><style>html,body{margin:0;height:100%;overflow:hidden;background:${fond}}iframe{display:block;border:0;width:100%;height:100%}</style>` +
    `<script>${RELANCE}</script></head><body><iframe sandbox="allow-scripts" title="${attr(titre)}" srcdoc="${attr(docSecurise)}"></iframe></body></html>`
  )
}
