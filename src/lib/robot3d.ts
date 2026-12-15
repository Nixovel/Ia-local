// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le robot de Lumen, en 3D avec three.js : matériaux physiques (coque laquée métallisée avec vernis, pièces sombres
 * satinées, chrome, verre noir de l'écran), reflets d'un vrai environnement (RoomEnvironment), trois lumières (blanche,
 * orangée aux couleurs de Lumen, contre-jour bleuté), cadre d'écran lumineux irisé (ambre, orange, rose, violet, bleu
 * glacier) avec son halo, yeux qui clignent et sourient, oreilles à anneau lumineux, antenne qui pulse, vis, panneau de
 * poitrine à voyants, épaules, coudes et mains articulées (quatre doigts à deux phalanges et un pouce).
 *
 * Il vit selon ce que fait l'IA (états lus par src/lib/robotEtat.ts) :
 *  - attente : la tête suit le curseur (ressort amorti), le buste l'accompagne, il respire ;
 *  - écoute (on tape) : il baisse les yeux vers le texte et sourit (^ ^) ;
 *  - réflexion : regard en l'air, yeux qui tournent, bulles de pensée, anneau violet qui pulse lentement ;
 *  - écriture : regard sur le fil, petit rythme de la tête et des voyants (et des doigts sur la zone de saisie) ;
 *  - recherche web : globe en hologramme qui tourne, regard qui balaie, anneau bleu glacier ;
 *  - calcul : les yeux laissent place à une grille de chiffres qui défilent sur l'écran du visage, anneau menthe ;
 *  - action sur l'ordinateur : fenêtre en hologramme où un curseur clique, anneau rose ;
 *  - attente d'accord : il regarde l'utilisateur, tête penchée, anneau ambre qui respire ;
 *  - erreur : moue (yeux en biais, bouche en ∩), petit « non » de la tête, anneau rouge qui s'éteint ;
 *  - réussite : hochement de tête, yeux ^ ^, éclat menthe bref.
 * Tout passe par des ressorts amortis et des lissages réglés en secondes : le rendu est le même à 30, 60 ou 120 images/s
 * et rien ne saute d'un état à l'autre (les oscillations gardent leur phase, seules leurs amplitudes changent).
 *
 * Cadrages : « accueil » (grand, ses mains sur le bord haut de la zone de saisie ; sous ce bord, un plan de coupe cache
 * tout son corps sauf les mains), « buste » (petit robot entier, sans bras, hologrammes au-dessus de sa tête, à côté de
 * la zone de saisie pendant une conversation), « tete » (la tête seule, dans la barre du haut).
 *
 * Rendu seulement quand quelque chose bouge, toile à l'écran et onglet visible, 60 images/s au plus. Au calme (attente,
 * aucun geste depuis 6 s), le souffle s'éteint doucement puis la boucle s'arrête ; un clignement la réveille le temps
 * d'une dizaine d'images. prefers-reduced-motion : ni souffle, ni rythme, ni suivi du curseur, ni hochement ; les
 * couleurs et les expressions changent en fondu.
 * monterRobot(toile, options) → { poserMains, regarder, reperes, etat, arreter } ; null sans WebGL. Utilisé par
 * src/components/Robot.tsx.
 */
import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'

export type EtatRobot = 'attente' | 'ecoute' | 'reflexion' | 'ecriture' | 'web' | 'calcul' | 'action' | 'accord' | 'erreur' | 'reussite'
export type Cadrage = 'accueil' | 'buste' | 'tete'
type Point = { x: number; y: number }

export type Robot = {
  /** Accueil : centre de chaque main (pixels CSS de la toile, origine en haut à gauche) et bord haut de la zone de saisie (y). */
  poserMains: (gauche: Point, droite: Point, bordY: number) => void
  /** Où regarder : un point en pixels CSS de la toile (le curseur), ou null pour revenir au repos. */
  regarder: (cible: Point | null) => void
  /** Repères en pixels CSS de la toile : la zone de saisie (regardée en écoute) et le fil (regardé en écriture). */
  reperes: (r: { saisie?: Point | null; fil?: Point | null }) => void
  /** Ce que fait l'IA (src/lib/robotEtat.ts). */
  etat: (e: EtatRobot) => void
  arreter: () => void
}

export type OptionsRobot = {
  cadrage?: Cadrage
  /** Première image dessinée : la toile peut apparaître (fondu). */
  pret?: () => void
  /** Contexte WebGL perdu (pilote, mémoire) : on revient à l'interface sans robot. */
  perdu?: () => void
}

/** Compteurs, lus pour les mesures (en développement : window.__lumenRobot) : images rendues, boucles qui tournent, toiles
 * montées, dernier état reçu. */
export const statsRobot: { images: number; boucles: number; toiles: number; etat: EtatRobot } = { images: 0, boucles: 0, toiles: 0, etat: 'attente' }
if (import.meta.env?.DEV && typeof window !== 'undefined') (window as unknown as Record<string, unknown>).__lumenRobot = statsRobot

/** Au calme depuis ce délai (attente, aucun geste) : le souffle s'éteint et la boucle s'arrête. */
const CALME_MS = 6000

function rectArrondi(w: number, h: number, r: number): THREE.Shape {
  const s = new THREE.Shape()
  const x = -w / 2
  const y = -h / 2
  s.moveTo(x + r, y)
  s.lineTo(x + w - r, y)
  s.quadraticCurveTo(x + w, y, x + w, y + r)
  s.lineTo(x + w, y + h - r)
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h)
  s.lineTo(x + r, y + h)
  s.quadraticCurveTo(x, y + h, x, y + h - r)
  s.lineTo(x, y + r)
  s.quadraticCurveTo(x, y, x + r, y)
  return s
}

/** Dégradé conique du cadre (couleurs de Lumen, reflet irisé), et halo radial. */
function textures() {
  const c = document.createElement('canvas')
  c.width = c.height = 512
  const g = c.getContext('2d')!
  const cg = g.createConicGradient(-Math.PI / 2, 256, 256)
  // Couleurs de l'aurore (direction « Aurore ») : teal → bleu → violet → rose
  ;['#7ff3df', '#22e1c3', '#3d7bff', '#8e5bff', '#ff5fa8', '#7ff3df'].forEach((col, i, t) => cg.addColorStop(i / (t.length - 1), col))
  g.fillStyle = cg
  g.fillRect(0, 0, 512, 512)
  const conique = new THREE.CanvasTexture(c)
  conique.colorSpace = THREE.SRGBColorSpace
  conique.center.set(0.5, 0.5) // il tourne autour du centre de l'écran (réflexion, recherche)
  const h = document.createElement('canvas')
  h.width = h.height = 256
  const gh = h.getContext('2d')!
  const rg = gh.createRadialGradient(128, 128, 0, 128, 128, 128)
  rg.addColorStop(0, 'rgba(255,255,255,0.9)')
  rg.addColorStop(0.35, 'rgba(255,255,255,0.35)')
  rg.addColorStop(1, 'rgba(255,255,255,0)')
  gh.fillStyle = rg
  gh.fillRect(0, 0, 256, 256)
  const halo = new THREE.CanvasTexture(h)
  return { conique, halo }
}

/** Coordonnées de texture d'une pièce plate tirées de sa position (x, y), pour que le dégradé conique tourne autour. */
function uvPlanes(geo: THREE.BufferGeometry, w: number, h: number) {
  const pos = geo.attributes.position
  const uv = geo.attributes.uv
  for (let i = 0; i < pos.count; i++) uv.setXY(i, pos.getX(i) / w + 0.5, pos.getY(i) / h + 0.5)
  uv.needsUpdate = true
}

const borne = (v: number, a = -1, b = 1) => Math.max(a, Math.min(b, v))

/** Ressort amorti (pulsation w en rad/s ; amortissement z < 1 : il dépasse un peu sa cible), intégré par pas de 1/240 s. */
class Ressort {
  x: number
  v = 0
  cible: number
  w: number
  z: number
  constructor(w: number, z: number, x = 0) {
    this.w = w
    this.z = z
    this.x = this.cible = x
  }
  pas(dt: number) {
    let n = Math.max(1, Math.ceil(dt * 240))
    const h = dt / n
    while (n--) {
      this.v += (this.w * this.w * (this.cible - this.x) - 2 * this.z * this.w * this.v) * h
      this.x += this.v * h
    }
    if (Math.abs(this.v) < 1e-5 && Math.abs(this.cible - this.x) < 1e-5) {
      this.x = this.cible
      this.v = 0
    }
  }
  get repos() {
    return this.v === 0 && this.x === this.cible
  }
}

/**
 * Lissage exponentiel (vitesse en 1/s : 63 % du chemin en 1/vitesse seconde), sans dépassement. `eps` : écart en dessous
 * duquel la valeur rejoint sa cible (invisible à l'écran), pour que la boucle puisse s'arrêter.
 */
class Lisse {
  x: number
  cible: number
  vitesse: number
  eps: number
  constructor(vitesse: number, x = 0, eps = 1e-4) {
    this.vitesse = vitesse
    this.eps = eps
    this.x = this.cible = x
  }
  pas(dt: number) {
    const d = this.cible - this.x
    if (Math.abs(d) < this.eps) this.x = this.cible
    else this.x += d * (1 - Math.exp(-this.vitesse * dt))
  }
  get repos() {
    return this.x === this.cible
  }
}

class LisseCouleur {
  x: THREE.Color
  cible: THREE.Color
  vitesse: number
  constructor(vitesse: number, hex: number) {
    this.vitesse = vitesse
    this.x = new THREE.Color(hex)
    this.cible = new THREE.Color(hex)
  }
  pas(dt: number) {
    const ecart = Math.abs(this.x.r - this.cible.r) + Math.abs(this.x.g - this.cible.g) + Math.abs(this.x.b - this.cible.b)
    if (ecart < 2e-3) this.x.copy(this.cible)
    else this.x.lerp(this.cible, 1 - Math.exp(-this.vitesse * dt))
  }
  get repos() {
    return this.x.equals(this.cible)
  }
}

/**
 * Ce que chaque état demande. teinte : couleur de l'anneau (null : garder la dernière, qui s'efface avec `melange`) ;
 * eclat : intensité du cadre ; pouls / frequence : pulsation (amplitude relative, Hz) ; tourne : rotation du dégradé
 * (rad/s) ; ouverture, largeur, joie, moue : les yeux ; penche : tête inclinée (rad) ; globe, fenetre, bulles :
 * hologrammes ; chiffres : écran de calcul ; rythme : battement d'écriture.
 */
type Profil = {
  teinte: number | null
  melange: number
  eclat: number
  pouls: number
  frequence: number
  tourne: number
  ouverture: number
  largeur: number
  joie: number
  moue: number
  penche: number
  globe: number
  fenetre: number
  bulles: number
  chiffres: number
  rythme: number
}
const REPOS: Profil = {
  teinte: null, melange: 0, eclat: 1.45, pouls: 0, frequence: 0, tourne: 0, ouverture: 1, largeur: 1, joie: 0, moue: 0, penche: 0,
  globe: 0, fenetre: 0, bulles: 0, chiffres: 0, rythme: 0,
}
const PROFILS: Record<EtatRobot, Profil> = {
  attente: REPOS,
  ecoute: { ...REPOS, eclat: 1.6, joie: 1 },
  reflexion: { ...REPOS, teinte: 0x9b7bff, melange: 0.5, pouls: 0.45, frequence: 0.4, tourne: 0.7, ouverture: 0.86, penche: 0.08, bulles: 1 },
  ecriture: { ...REPOS, teinte: 0xff8a4c, melange: 0.22, eclat: 1.55, pouls: 0.16, frequence: 2.2, tourne: 0.3, ouverture: 0.8, rythme: 1 },
  web: { ...REPOS, teinte: 0x62d8ff, melange: 0.6, eclat: 1.6, pouls: 0.14, frequence: 0.8, tourne: 1.1, ouverture: 0.95, globe: 1 },
  calcul: { ...REPOS, teinte: 0x4ff0b8, melange: 0.62, eclat: 1.5, pouls: 0.18, frequence: 1.6, ouverture: 0, chiffres: 1 },
  action: { ...REPOS, teinte: 0xff4f8b, melange: 0.55, eclat: 1.6, pouls: 0.14, frequence: 1, tourne: 0.4, ouverture: 0.82, penche: -0.05, fenetre: 1 },
  accord: { ...REPOS, teinte: 0xffb02e, melange: 0.9, eclat: 1.6, pouls: 0.5, frequence: 0.5, ouverture: 1.1, largeur: 1.08, penche: 0.13 },
  erreur: { ...REPOS, teinte: 0xff2e2e, melange: 1, eclat: 0.2, ouverture: 0.38, moue: 1, penche: -0.06 },
  reussite: { ...REPOS, teinte: 0x7dffb2, melange: 0.3, eclat: 1.9, joie: 1 },
}

/** Caméra de chaque cadrage, et l'endroit (repère du robot) où flottent ses hologrammes. */
const CADRAGES: Record<Cadrage, { fov: number; pos: [number, number, number]; vise: [number, number, number] }> = {
  accueil: { fov: 30, pos: [0, 1.6, 10.5], vise: [0, 1.2, 0] },
  buste: { fov: 24, pos: [0, 2.75, 13.6], vise: [0, 2.2, 0] },
  tete: { fov: 24, pos: [0, 2.68, 7.8], vise: [0, 2.42, 0] },
}
const ANCRES: Record<Cadrage, { x: number; y: number; z: number; echelle: number; regard: [number, number] } | null> = {
  accueil: { x: 2.35, y: 2.8, z: 0.3, echelle: 1, regard: [0.5, 0.22] },
  buste: { x: -1.02, y: 4.45, z: 0.4, echelle: 0.95, regard: [-0.38, 0.62] },
  tete: null,
}
const ORANGE = new THREE.Color(0xff8a4c)
const CYAN = new THREE.Color(0x7fe0ff)
const HALO = new THREE.Color(0xff9466)
const DEUX_PI = Math.PI * 2

export function monterRobot(toile: HTMLCanvasElement, options: OptionsRobot = {}): Robot | null {
  const cadrage = options.cadrage ?? 'accueil'
  const accueil = cadrage === 'accueil'
  let rendu: THREE.WebGLRenderer
  try {
    rendu = new THREE.WebGLRenderer({ canvas: toile, alpha: true, antialias: true, powerPreference: accueil ? 'high-performance' : 'default' })
  } catch {
    return null
  }
  try {
    return construire(toile, rendu, cadrage, options)
  } catch (e) {
    console.warn('Robot 3D indisponible :', e)
    const perte = rendu.getContext().getExtension('WEBGL_lose_context')
    rendu.dispose()
    setTimeout(() => {
      if (!toile.isConnected) perte?.loseContext()
    }, 0)
    return null
  }
}

function construire(toile: HTMLCanvasElement, rendu: THREE.WebGLRenderer, cadrage: Cadrage, options: OptionsRobot): Robot {
  const accueil = cadrage === 'accueil'
  rendu.setClearColor(0x000000, 0)
  rendu.outputColorSpace = THREE.SRGBColorSpace
  rendu.toneMapping = THREE.ACESFilmicToneMapping
  rendu.toneMappingExposure = 1.15
  rendu.localClippingEnabled = accueil

  const scene = new THREE.Scene()
  const pmrem = new THREE.PMREMGenerator(rendu)
  const piece = new RoomEnvironment()
  const environnement = pmrem.fromScene(piece, 0.04).texture
  piece.dispose() // la pièce n'a servi qu'à calculer les reflets
  scene.environment = environnement
  scene.environmentIntensity = 0.55
  const vue = CADRAGES[cadrage]
  const camera = new THREE.PerspectiveCamera(vue.fov, accueil ? 2.6 : 0.8, 0.1, 100)
  camera.position.set(...vue.pos)
  camera.lookAt(...vue.vise)
  camera.updateMatrixWorld()

  const cle = new THREE.DirectionalLight(0xfff1e6, 2.4)
  cle.position.set(-4, 6, 6)
  const orange = new THREE.DirectionalLight(0xff8a4c, 1.8)
  orange.position.set(6, 1, 3)
  const dos = new THREE.DirectionalLight(0x7fb4ff, 1.6)
  dos.position.set(1, 4, -6)
  scene.add(cle, orange, dos, new THREE.AmbientLight(0x404050, 0.4))

  // Plan de coupe (accueil) : sous le bord de la zone de saisie, seules les mains restent
  const coupe = new THREE.Plane(new THREE.Vector3(0, 1, 0), 10)
  const plans = [coupe]
  const { conique, halo } = textures()
  const M = {
    coque: new THREE.MeshPhysicalMaterial({ color: 0x34343b, metalness: 0.62, roughness: 0.34, clearcoat: 1, clearcoatRoughness: 0.14, envMapIntensity: 0.85, clippingPlanes: plans }),
    sombre: new THREE.MeshPhysicalMaterial({ color: 0x18181d, metalness: 0.45, roughness: 0.42, clearcoat: 0.5, clippingPlanes: plans }),
    chrome: new THREE.MeshStandardMaterial({ color: 0xc4c4d0, metalness: 1, roughness: 0.16, clippingPlanes: plans }),
    verre: new THREE.MeshStandardMaterial({ color: 0x000000, metalness: 0, roughness: 0.22, envMapIntensity: 0.12, clippingPlanes: plans }),
    cadre: new THREE.MeshStandardMaterial({ color: 0x0a0a0a, emissive: 0xffffff, emissiveMap: conique, emissiveIntensity: 1.45, roughness: 0.35, clippingPlanes: plans }),
    yeux: new THREE.MeshBasicMaterial({ color: 0xfff3e2, clippingPlanes: plans }),
    oreille: new THREE.MeshStandardMaterial({ color: 0x000000, emissive: 0xff8a4c, emissiveIntensity: 2.2, clippingPlanes: plans }),
    antenne: new THREE.MeshStandardMaterial({ color: 0x000000, emissive: 0x7fe0ff, emissiveIntensity: 2.5, clippingPlanes: plans }),
    // Les mains passent devant la zone de saisie : jamais coupées
    main: new THREE.MeshPhysicalMaterial({ color: 0x3c3c44, metalness: 0.62, roughness: 0.34, clearcoat: 1, clearcoatRoughness: 0.14, envMapIntensity: 0.85 }),
    mainSombre: new THREE.MeshPhysicalMaterial({ color: 0x1c1c22, metalness: 0.45, roughness: 0.42 }),
  }
  // Teinte de l'anneau selon l'état : mélangée au dégradé conique dans le shader (aucun second maillage, aucun z-fighting)
  const uTeinte = { value: new THREE.Color(0xffffff) }
  const uMelange = { value: 0 }
  M.cadre.onBeforeCompile = (sh) => {
    sh.uniforms.uTeinte = uTeinte
    sh.uniforms.uMelange = uMelange
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uTeinte;\nuniform float uMelange;')
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance = mix(totalEmissiveRadiance, uTeinte, uMelange);')
  }
  M.cadre.customProgramCacheKey = () => 'lumen-robot-cadre'
  const voyants = [0xff7a45, 0xffc36a, 0x62d8ff].map((c) => new THREE.MeshStandardMaterial({ color: 0x000000, emissive: c, emissiveIntensity: 2.4, clippingPlanes: plans }))
  const maille = (geo: THREE.BufferGeometry, mat: THREE.Material, x = 0, y = 0, z = 0) => {
    const m = new THREE.Mesh(geo, mat)
    m.position.set(x, y, z)
    return m
  }

  const robot = new THREE.Group()
  scene.add(robot)

  // ---- buste
  const buste = new THREE.Group()
  robot.add(buste)
  buste.add(maille(new RoundedBoxGeometry(1.9, 1.55, 1.2, 6, 0.4), M.coque, 0, 0.25, 0))
  buste.add(maille(new RoundedBoxGeometry(1.12, 0.56, 0.1, 4, 0.08), M.sombre, 0, 0.36, 0.6))
  voyants.forEach((mat, i) => buste.add(maille(new THREE.SphereGeometry(0.055, 20, 14), mat, (i - 1) * 0.22, 0.36, 0.66)))
  buste.add(maille(new THREE.CylinderGeometry(0.98, 0.9, 0.16, 48), M.sombre, 0, -0.5, 0))
  buste.add(maille(new THREE.CylinderGeometry(0.27, 0.34, 0.5, 32), M.sombre, 0, 1.2, 0))
  for (const y of [1.08, 1.26]) {
    const anneau = maille(new THREE.TorusGeometry(0.32, 0.035, 12, 40), M.chrome, 0, y, 0)
    anneau.rotation.x = Math.PI / 2
    buste.add(anneau)
  }
  buste.add(...[-1, 1].map((s) => maille(new THREE.SphereGeometry(0.33, 32, 24), M.sombre, s * 1.08, 0.82, 0)))

  // ---- tête (pivot au cou)
  const pivot = new THREE.Group()
  pivot.position.set(0, 1.4, 0)
  buste.add(pivot)
  const tete = new THREE.Group()
  tete.position.y = 0.98
  pivot.add(tete)
  tete.add(maille(new RoundedBoxGeometry(2.4, 1.95, 1.7, 10, 0.52), M.coque))
  // Cadre lumineux : un anneau épais aux coins arrondis, et l'écran de verre en retrait
  const forme = rectArrondi(1.98, 1.58, 0.44)
  forme.holes.push(rectArrondi(1.6, 1.2, 0.3))
  const geoCadre = new THREE.ExtrudeGeometry(forme, { depth: 0.1, bevelEnabled: true, bevelThickness: 0.035, bevelSize: 0.03, bevelSegments: 5, curveSegments: 28 })
  uvPlanes(geoCadre, 2.1, 1.7)
  tete.add(maille(geoCadre, M.cadre, 0, 0, 0.76))
  tete.add(maille(new THREE.ExtrudeGeometry(rectArrondi(1.66, 1.26, 0.33), { depth: 0.04, bevelEnabled: true, bevelThickness: 0.02, bevelSize: 0.02, bevelSegments: 4, curveSegments: 28 }), M.verre, 0, 0, 0.81))
  // Yeux (leur sourire « ^ ^ », et la bouche de la moue), qui glissent vers le regard
  const regardYeux = new THREE.Group()
  regardYeux.position.z = 0.885
  tete.add(regardYeux)
  const yeux = [-1, 1].map((s) => maille(new THREE.ShapeGeometry(rectArrondi(0.26, 0.4, 0.12), 12), M.yeux, s * 0.34, 0.03, 0))
  const sourires = [-1, 1].map((s) => {
    const arc = maille(new THREE.TorusGeometry(0.15, 0.045, 12, 40, Math.PI), M.yeux, s * 0.34, -0.04, 0)
    arc.scale.setScalar(0.001)
    return arc
  })
  const bouche = maille(new THREE.TorusGeometry(0.11, 0.032, 10, 28, Math.PI), M.yeux, 0, -0.36, 0)
  bouche.scale.setScalar(0.001)
  regardYeux.add(...yeux, ...sourires, bouche)
  // Écran de calcul : une grille de chiffres qui défilent, à la place des yeux
  const toileChiffres = document.createElement('canvas')
  toileChiffres.width = 256
  toileChiffres.height = 192
  const ctxChiffres = toileChiffres.getContext('2d')!
  const texChiffres = new THREE.CanvasTexture(toileChiffres)
  texChiffres.colorSpace = THREE.SRGBColorSpace
  const geoEcran = new THREE.ShapeGeometry(rectArrondi(1.52, 1.12, 0.27), 12)
  uvPlanes(geoEcran, 1.52, 1.12)
  const matEcran = new THREE.MeshBasicMaterial({ map: texChiffres, color: 0x4ff0b8, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, clippingPlanes: plans })
  const ecran = maille(geoEcran, matEcran, 0, 0, 0.874)
  ecran.visible = false
  tete.add(ecran)
  // Oreilles : disque sombre, anneau lumineux, vis chromée
  for (const s of [-1, 1]) {
    const disque = maille(new THREE.CylinderGeometry(0.38, 0.38, 0.24, 48), M.sombre, s * 1.27, 0.02, 0)
    disque.rotation.z = Math.PI / 2
    const anneau = maille(new THREE.TorusGeometry(0.25, 0.04, 14, 48), M.oreille, s * 1.4, 0.02, 0)
    anneau.rotation.y = Math.PI / 2
    const vis = maille(new THREE.CylinderGeometry(0.1, 0.1, 0.06, 24), M.chrome, s * 1.41, 0.02, 0)
    vis.rotation.z = Math.PI / 2
    tete.add(disque, anneau, vis)
  }
  tete.add(maille(new THREE.CylinderGeometry(0.045, 0.06, 0.48, 16), M.chrome, 0, 1.18, 0))
  tete.add(maille(new THREE.SphereGeometry(0.12, 28, 20), M.antenne, 0, 1.46, 0))
  // Halo derrière la tête
  const matLueur = new THREE.SpriteMaterial({ map: halo, color: 0xff9466, transparent: true, opacity: 0.32, blending: THREE.AdditiveBlending, depthWrite: false })
  const lueur = new THREE.Sprite(matLueur)
  lueur.scale.set(4.4, 3.6, 1)
  lueur.position.set(0, 0.05, -0.4)
  tete.add(lueur)

  // ---- hologrammes (recherche web, action, réflexion), au-dessus ou à côté de la tête selon le cadrage
  const ancre = ANCRES[cadrage]
  const cote = ancre && ancre.x < 0 ? -1 : 1
  const holo = new THREE.Group()
  robot.add(holo)
  if (ancre) {
    holo.position.set(ancre.x, ancre.y, ancre.z)
    holo.scale.setScalar(ancre.echelle)
  } else holo.visible = false
  const matsHolo: THREE.Material[] = []
  const plein = (couleur: number, opacite: number) => {
    const m = new THREE.MeshBasicMaterial({ color: couleur, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false })
    m.userData.base = opacite
    matsHolo.push(m)
    return m
  }
  const trait = (couleur: number, opacite: number) => {
    const m = new THREE.LineBasicMaterial({ color: couleur, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false })
    m.userData.base = opacite
    matsHolo.push(m)
    return m
  }
  const lueurHolo = new THREE.Sprite(new THREE.SpriteMaterial({ map: halo, color: 0x62d8ff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }))
  lueurHolo.scale.set(2.1, 2.1, 1)
  lueurHolo.position.z = -0.3
  holo.add(lueurHolo)
  // Globe : parallèles, méridiens, volume, et un satellite sur son orbite
  const globe = new THREE.Group()
  const sphereGlobe = new THREE.Group()
  const lignes: number[] = []
  const R = 0.5
  const cercle = (f: (a: number) => [number, number, number]) => {
    for (let i = 0; i < 48; i++) lignes.push(...f((i / 48) * DEUX_PI), ...f(((i + 1) / 48) * DEUX_PI))
  }
  for (const lat of [-1, -0.5, 0, 0.5, 1]) cercle((a) => [Math.cos(a) * Math.cos(lat) * R, Math.sin(lat) * R, Math.sin(a) * Math.cos(lat) * R])
  for (let k = 0; k < 6; k++) {
    const lon = (k / 6) * Math.PI
    cercle((b) => [Math.cos(b) * Math.cos(lon) * R, Math.sin(b) * R, Math.cos(b) * Math.sin(lon) * R])
  }
  const geoGlobe = new THREE.BufferGeometry()
  geoGlobe.setAttribute('position', new THREE.Float32BufferAttribute(lignes, 3))
  sphereGlobe.add(new THREE.LineSegments(geoGlobe, trait(0x62d8ff, 0.9)))
  sphereGlobe.add(new THREE.Mesh(new THREE.SphereGeometry(0.48, 28, 18), plein(0x62d8ff, 0.12)))
  sphereGlobe.rotation.z = 0.35
  const orbite = new THREE.Group()
  orbite.rotation.set(1.15, 0, -0.4)
  orbite.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 65 }, (_, i) => new THREE.Vector3(Math.cos((i / 64) * DEUX_PI) * 0.74, 0, Math.sin((i / 64) * DEUX_PI) * 0.74))), trait(0x9fe9ff, 0.5)))
  const satellite = maille(new THREE.SphereGeometry(0.045, 12, 8), plein(0xe6fbff, 1))
  orbite.add(satellite)
  globe.add(sphereGlobe, orbite)
  // Fenêtre (action sur l'ordinateur) : cadre, barre de titre, lignes de texte, et un curseur qui clique
  const fenetre = new THREE.Group()
  const matFenetre = trait(0xff6fa8, 0.95)
  fenetre.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(rectArrondi(1.1, 0.78, 0.1).getPoints(6).map((p) => new THREE.Vector3(p.x, p.y, 0))), matFenetre))
  const geoTraits = new THREE.BufferGeometry()
  geoTraits.setAttribute('position', new THREE.Float32BufferAttribute([[-0.55, 0.23, 0.55, 0.23], [-0.42, 0.06, 0.3, 0.06], [-0.42, -0.08, 0.12, -0.08], [-0.42, -0.22, 0.24, -0.22]].flatMap(([a, b, c, d]) => [a, b, 0, c, d, 0]), 3))
  fenetre.add(new THREE.LineSegments(geoTraits, matFenetre))
  const matPastilles = plein(0xff6fa8, 0.9)
  for (let i = 0; i < 3; i++) fenetre.add(maille(new THREE.CircleGeometry(0.026, 12), matPastilles, -0.47 + i * 0.065, 0.31, 0))
  fenetre.add(maille(new THREE.ShapeGeometry(rectArrondi(1.1, 0.78, 0.1), 6), plein(0xff6fa8, 0.08), 0, 0, -0.01))
  const fleche = new THREE.Shape()
  fleche.moveTo(0, 0)
  fleche.lineTo(0, -0.2)
  fleche.lineTo(0.05, -0.15)
  fleche.lineTo(0.09, -0.23)
  fleche.lineTo(0.12, -0.215)
  fleche.lineTo(0.08, -0.135)
  fleche.lineTo(0.145, -0.135)
  fleche.closePath()
  const curseur = maille(new THREE.ShapeGeometry(fleche), plein(0xffffff, 0.95), 0, 0, 0.02)
  const matClic = plein(0xffd1e3, 0.9)
  const clic = maille(new THREE.RingGeometry(0.03, 0.045, 24), matClic, 0, 0, 0.015)
  fenetre.add(curseur, clic)
  // Bulles de pensée (réflexion), de la tête vers l'hologramme
  const bulles = new THREE.Group()
  const BULLES: [number, number, number][] = [[-0.62, -0.55, 0.07], [-0.32, -0.22, 0.105], [0.1, 0.16, 0.17]]
  const geoBulle = new THREE.SphereGeometry(1, 20, 14)
  const matsBulles = BULLES.map(() => plein(0xb9a4ff, 0.8))
  const spheresBulles = BULLES.map(([x, y], i) => maille(geoBulle, matsBulles[i], x * cote, y, 0))
  bulles.add(...spheresBulles)
  holo.add(globe, fenetre, bulles)
  globe.visible = fenetre.visible = bulles.visible = false

  // ---- bras (cylindres étirés entre les articulations) et mains : seulement à l'accueil
  const cylindre = new THREE.CylinderGeometry(0.17, 0.17, 1, 28)
  const bras = accueil
    ? [0, 1].map(() => ({
        haut: maille(cylindre, M.coque),
        bas: maille(cylindre, M.coque),
        coude: maille(new THREE.SphereGeometry(0.22, 28, 20), M.sombre),
        poignet: maille(new THREE.SphereGeometry(0.17, 24, 18), M.mainSombre),
      }))
    : []
  bras.forEach((b) => robot.add(b.haut, b.bas, b.coude, b.poignet))
  const segment = (m: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3) => {
    const d = new THREE.Vector3().subVectors(b, a)
    m.position.copy(a).addScaledVector(d, 0.5)
    m.scale.set(1, d.length(), 1)
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize())
  }
  const fabriquerMain = (s: number) => {
    const g = new THREE.Group()
    g.add(maille(new RoundedBoxGeometry(0.66, 0.3, 0.52, 4, 0.13), M.main, 0, 0.06, -0.1))
    const phalange = new THREE.CapsuleGeometry(0.068, 0.16, 6, 14)
    for (let i = 0; i < 4; i++) {
      const x = (i - 1.5) * 0.15
      const p1 = maille(phalange, M.main, x, 0.05, 0.25)
      p1.rotation.x = Math.PI / 2 - 0.35
      const p2 = maille(phalange, M.mainSombre, x, -0.1, 0.38)
      p2.rotation.x = 0.25
      g.add(p1, p2)
    }
    const pouce = maille(new THREE.CapsuleGeometry(0.075, 0.18, 6, 14), M.main, -s * 0.36, -0.02, 0.05)
    pouce.rotation.z = s * 0.6
    pouce.rotation.x = 0.5
    g.add(pouce)
    robot.add(g)
    return g
  }
  const mains = accueil ? [fabriquerMain(-1), fabriquerMain(1)] : []
  if (!accueil) cylindre.dispose()

  // ---- état
  let etatCourant: EtatRobot = 'attente'
  let depuis = performance.now()
  let mainsCss: [Point, Point, number] = [{ x: 0, y: 0 }, { x: 0, y: 0 }, 0]
  let cible: Point | null = null
  let saisie: Point | null = null
  let fil: Point | null = null
  let t = 0 // horloge de l'animation : n'avance que pendant le rendu (une pause ne fait rien sauter)
  let phasePouls = 0
  let angleConique = 0
  let cligne = 0
  let prochainClin = performance.now() + 2500
  let dernierMouvement = performance.now()
  let fin = false
  let visible = true
  let enMarche = false
  let image = 0
  let precedent = 0
  let premiere = false
  let aTailler = true
  let reveil: ReturnType<typeof setTimeout> | undefined
  let erreurSignalee = false
  let largeurPx = 0
  let hauteurPx = 0
  let ratio = 0
  const requeteReduit = typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-reduced-motion: reduce)') : null
  let reduit = !!requeteReduit?.matches

  // Ressorts (regard, hochement, « non », petit saut, inclinaison, apparition des hologrammes) et lissages
  const regardX = new Ressort(18, reduit ? 1 : 0.55)
  const regardY = new Ressort(18, reduit ? 1 : 0.55)
  const hoche = new Ressort(12, 0.28)
  const secoue = new Ressort(16, 0.22)
  const saut = new Ressort(14, 0.35)
  const penche = new Ressort(9, 0.75)
  const poidsGlobe = new Ressort(11, 0.6)
  const poidsFenetre = new Ressort(11, 0.6)
  const poidsBulles = new Ressort(10, 0.65)
  const RESSORTS = [regardX, regardY, hoche, secoue, saut, penche, poidsGlobe, poidsFenetre, poidsBulles]
  const L = {
    melange: new Lisse(4.5),
    eclat: new Lisse(6, 1.45),
    pouls: new Lisse(3, 0, 2e-3),
    frequence: new Lisse(3, 0, 2e-3),
    tourne: new Lisse(2.5, 0, 2e-3),
    ouverture: new Lisse(10, 1),
    largeur: new Lisse(8, 1),
    joie: new Lisse(7.5),
    moue: new Lisse(8),
    chiffres: new Lisse(6),
    rythme: new Lisse(5),
    roule: new Lisse(4),
    balaie: new Lisse(4),
    // Souffle et regard de repos : s'éteignent en ~4 s au calme, en ~1 s si le mouvement doit être réduit
    souffle: new Lisse(reduit ? 4 : 1.2, reduit ? 0 : 1, 2e-3),
    errance: new Lisse(reduit ? 4 : 1.2, reduit ? 0 : 1, 2e-3),
  }
  const LISSES = Object.values(L)
  const teinte = new LisseCouleur(4.5, 0xffffff)

  // Écran de calcul : lignes de chiffres qui montent doucement, plus nettes au milieu
  const tirer = (k: number) => Array.from({ length: k }, () => Math.floor(Math.random() * 10)).join('')
  const OPS = ['+', '−', '×', '÷']
  const ligneAuHasard = () => {
    const r = Math.random()
    return r < 0.4 ? `${tirer(2)}.${tirer(2)} ${OPS[Math.floor(Math.random() * 4)]} ${tirer(2)}` : r < 0.75 ? `${tirer(3)} ${tirer(4)}` : `= ${tirer(3)}.${tirer(2)}`
  }
  const lignesChiffres = Array.from({ length: 10 }, ligneAuHasard)
  let defile = 0
  let chiffresDessines = false
  const dessinerChiffres = () => {
    const g = ctxChiffres
    g.clearRect(0, 0, 256, 192)
    g.globalAlpha = 1
    g.strokeStyle = 'rgba(255,255,255,0.11)'
    g.lineWidth = 1
    g.beginPath()
    for (let x = 8; x < 256; x += 20) {
      g.moveTo(x + 0.5, 0)
      g.lineTo(x + 0.5, 192)
    }
    for (let y = 6; y < 192; y += 20) {
      g.moveTo(0, y + 0.5)
      g.lineTo(256, y + 0.5)
    }
    g.stroke()
    g.font = '600 21px ui-monospace, SFMono-Regular, Menlo, monospace'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.fillStyle = '#ffffff'
    lignesChiffres.forEach((l, i) => {
      const y = 14 + i * 24 - defile
      const bord = borne(Math.min(y, 192 - y) / 40, 0, 1)
      g.globalAlpha = bord * (0.45 + 0.55 * bord)
      g.fillText(l, 128, y)
    })
    g.globalAlpha = 1
    texChiffres.needsUpdate = true
    chiffresDessines = true
  }

  const ray = new THREE.Raycaster()
  const plan = new THREE.Plane(new THREE.Vector3(0, 0, 1), -1.0)
  const teteEcran = new THREE.Vector3()

  /** Point 3D vu au pixel CSS (x, y) de la toile, sur le plan z = profondeur. */
  const vers3d = (x: number, y: number, profondeur: number) => {
    const w = toile.clientWidth || 1
    const h = toile.clientHeight || 1
    ray.setFromCamera(new THREE.Vector2((x / w) * 2 - 1, -(y / h) * 2 + 1), camera)
    plan.constant = -profondeur
    return ray.ray.intersectPlane(plan, new THREE.Vector3()) ?? new THREE.Vector3()
  }

  /** Un point de la toile (pixels CSS) en direction du regard, de -1 à 1 sur chaque axe. */
  const versRegard = (p: Point): [number, number] => {
    const w = toile.clientWidth || 1
    const h = toile.clientHeight || 1
    if (accueil) return [borne((p.x - w / 2) / Math.max(260, w * 0.5)), borne(-(p.y - h * 0.3) / Math.max(220, h * 0.85))]
    teteEcran.set(0, 2.38, 0).project(camera)
    return [borne((p.x - (teteEcran.x + 1) * 0.5 * w) / 420), borne(-(p.y - (1 - teteEcran.y) * 0.5 * h) / 320)]
  }

  /** Où l'état veut qu'il regarde (le curseur garde un peu d'attrait, sauf en attente où il commande). */
  const regardVise = (): [number, number] => {
    const curseur = cible ? versRegard(cible) : null
    let v: [number, number]
    switch (etatCourant) {
      case 'attente':
        return curseur ?? [Math.sin(t / 2.3) * 0.12 * L.errance.x, Math.sin(t / 3.1) * 0.06 * L.errance.x]
      case 'ecoute':
        v = accueil ? [0, -0.8] : saisie ? versRegard(saisie) : [-0.5, -0.45]
        break
      case 'ecriture':
        v = accueil ? [0, -0.55] : fil ? versRegard(fil) : [-0.55, 0.15]
        v = [v[0] + 0.06 * Math.sin(t * 1.3) * L.rythme.x, v[1] + 0.03 * Math.sin(t * 2.1) * L.rythme.x]
        break
      case 'reflexion':
        v = [cote * (0.34 + 0.1 * Math.sin(t * 0.5) * L.roule.x), 0.7]
        break
      case 'web':
        v = [0.6 * Math.sin(t * 1.25) * L.balaie.x, 0.2]
        break
      case 'calcul':
        v = [0.04 * Math.sin(t * 0.8), -0.12]
        break
      case 'action':
        v = ancre ? ancre.regard : [0, -0.2]
        break
      case 'accord':
        v = [0, 0.03]
        break
      case 'erreur':
        v = [0, -0.3]
        break
      case 'reussite':
        v = [0, 0.06]
        break
    }
    if (reduit) return [v[0] * 0.5, v[1] * 0.5]
    return curseur ? [v[0] + (curseur[0] - v[0]) * 0.15, v[1] + (curseur[1] - v[1]) * 0.15] : v
  }

  const tailler = () => {
    aTailler = false
    const w = Math.max(1, toile.clientWidth)
    const h = Math.max(1, toile.clientHeight)
    const r = Math.min(window.devicePixelRatio || 1, 2)
    // setSize réalloue la toile (même à taille égale) : seulement quand la taille ou la densité changent
    if (w === largeurPx && h === hauteurPx && r === ratio) return
    largeurPx = w
    hauteurPx = h
    ratio = r
    rendu.setPixelRatio(r)
    rendu.setSize(w, h, false)
    camera.aspect = w / h
    camera.updateProjectionMatrix()
    camera.updateMatrixWorld()
  }

  const animer = (dt: number, maintenant: number) => {
    t += dt
    const age = (maintenant - depuis) / 1000
    const p = PROFILS[etatCourant]
    const vif = !reduit
    const actif = etatCourant !== 'attente'
    // Au calme depuis un moment : souffle et regard de repos s'éteignent doucement (puis la boucle s'arrête)
    const eveille = vif && (actif || maintenant - dernierMouvement < CALME_MS)
    L.souffle.cible = eveille ? 1 : 0
    L.errance.cible = eveille ? 1 : 0
    if (p.teinte !== null) teinte.cible.setHex(p.teinte)
    L.melange.cible = p.melange
    L.eclat.cible = p.eclat
    L.joie.cible = p.joie
    if (etatCourant === 'erreur') L.eclat.cible = 0.08 + 2.6 * Math.exp(-age * 1.5)
    if (etatCourant === 'reussite') {
      L.eclat.cible = 1.45 + 0.9 * Math.exp(-age * 1.8)
      L.melange.cible = 0.35 * Math.exp(-age * 1.2)
      L.joie.cible = age < 1.3 ? 1 : 0
    }
    L.pouls.cible = vif ? p.pouls : 0
    L.frequence.cible = p.frequence
    L.tourne.cible = vif ? p.tourne : 0
    L.ouverture.cible = p.ouverture
    L.largeur.cible = p.largeur
    L.moue.cible = p.moue
    L.chiffres.cible = p.chiffres
    L.rythme.cible = vif ? p.rythme : 0
    L.roule.cible = vif && etatCourant === 'reflexion' ? 1 : 0
    L.balaie.cible = vif && etatCourant === 'web' ? 1 : 0
    penche.cible = reduit ? p.penche * 0.5 : p.penche
    poidsGlobe.cible = ancre ? p.globe : 0
    poidsFenetre.cible = ancre ? p.fenetre : 0
    poidsBulles.cible = ancre ? p.bulles : 0
    const [gx, gy] = regardVise()
    regardX.cible = gx
    regardY.cible = gy
    for (const r of RESSORTS) r.pas(dt)
    for (const l of LISSES) l.pas(dt)
    teinte.pas(dt)
    phasePouls += DEUX_PI * L.frequence.x * dt
    angleConique += L.tourne.x * dt

    // Clignement (jamais avec prefers-reduced-motion)
    if (vif && maintenant > prochainClin) {
      const a = maintenant - prochainClin
      cligne = a < 90 ? a / 90 : a < 180 ? 1 - (a - 90) / 90 : 0
      if (a >= 180) {
        prochainClin = maintenant + 2000 + Math.random() * 4000
        cligne = 0
      }
    } else if (!vif) cligne = 0

    // Pose : souffle, petit saut, tête (regard, hochement, « non », inclinaison, rythme), buste, yeux
    const battement = Math.sin(t * DEUX_PI * 2.2)
    robot.position.y = Math.sin(t * 1.6) * 0.04 * L.souffle.x + saut.x
    pivot.rotation.set(-regardY.x * 0.38 + hoche.x + L.rythme.x * 0.03 * battement, regardX.x * 0.62 + secoue.x, -regardX.x * 0.07 + penche.x)
    buste.rotation.y = regardX.x * 0.12
    regardYeux.position.x = regardX.x * 0.2 + L.roule.x * 0.1 * Math.cos(t * 2.3) + L.balaie.x * 0.12 * Math.sin(t * 2.5)
    regardYeux.position.y = regardY.x * 0.12 + L.roule.x * 0.065 * Math.sin(t * 2.3)
    const ouvert = Math.max(0.06, 1 - cligne) * L.ouverture.x * (1 - L.joie.x * 0.98)
    yeux.forEach((o, i) => {
      o.scale.set(L.largeur.x, Math.max(0.001, ouvert), 1)
      o.rotation.z = (i ? -1 : 1) * L.moue.x * 0.42 // moue : coins intérieurs relevés
    })
    sourires.forEach((s) => s.scale.setScalar(Math.max(0.001, L.joie.x)))
    bouche.scale.setScalar(Math.max(0.001, L.moue.x))

    // Lumières : cadre (dégradé ou teinte de l'état, pulsation), oreilles, antenne, halo, voyants
    const eclat = Math.max(0.05, L.eclat.x * (1 + L.pouls.x * Math.sin(phasePouls)))
    const part = Math.min(1, L.melange.x * 1.5)
    M.cadre.emissiveIntensity = eclat
    uTeinte.value.copy(teinte.x).multiplyScalar(eclat * 1.1)
    uMelange.value = L.melange.x
    conique.rotation = angleConique
    M.oreille.emissive.copy(ORANGE).lerp(teinte.x, part)
    M.oreille.emissiveIntensity = (2.2 * eclat) / 1.45
    M.antenne.emissive.copy(CYAN).lerp(teinte.x, part)
    M.antenne.emissiveIntensity = (vif ? 1.8 + 0.9 * Math.sin(t * 2.4) : 2) * Math.min(1.4, eclat / 1.45)
    matLueur.color.copy(HALO).lerp(teinte.x, L.melange.x)
    matLueur.opacity = 0.32 + 0.1 * L.melange.x * Math.min(1.5, eclat / 1.45)
    voyants.forEach((m, i) => {
      let v = 2.4
      v += (1 + 2.4 * Math.max(0, Math.sin(t * DEUX_PI * 2.2 - i * 0.9)) - v) * L.rythme.x
      if (vif) v += (1.2 + 2 * (0.5 + 0.5 * Math.sin(t * 13 + i * 2.1)) - v) * L.chiffres.x
      v += (1.4 + 1.3 * Math.sin(t * 2 - i * 0.8) - v) * L.roule.x
      v += (0.5 - v) * L.moue.x
      m.emissiveIntensity = v
    })

    // Hologrammes : apparition sur ressort (léger rebond), opacité, et leur petite vie
    if (ancre) {
      holo.position.y = ancre.y + (vif ? Math.sin(t * 1.3) * 0.05 : 0)
      const pG = poidsGlobe.x
      const pF = poidsFenetre.x
      const pB = poidsBulles.x
      globe.visible = pG > 0.002
      fenetre.visible = pF > 0.002
      bulles.visible = pB > 0.002
      for (const [groupe, poids] of [[globe, pG], [fenetre, pF], [bulles, pB]] as const) {
        groupe.scale.setScalar(Math.max(0.001, poids))
        const o = borne(poids, 0, 1)
        groupe.traverse((n) => {
          const m = (n as THREE.Mesh).material as THREE.Material | undefined
          if (m && m.userData.base !== undefined) m.opacity = m.userData.base * o
        })
      }
      if (globe.visible) {
        if (vif) sphereGlobe.rotation.y += dt * 0.9
        satellite.position.set(Math.cos(t * 2.2) * 0.74, 0, Math.sin(t * 2.2) * 0.74)
      }
      if (fenetre.visible) {
        curseur.position.set(0.24 * Math.sin(t * 1.1) - 0.04, -0.02 + 0.13 * Math.sin(t * 1.7), 0.02)
        const cycle = (t * 0.8) % 1
        clic.position.set(curseur.position.x, curseur.position.y, 0.015)
        clic.scale.setScalar(0.5 + 2.4 * cycle)
        matClic.opacity = (matClic.userData.base as number) * (1 - cycle) * borne(pF, 0, 1)
      }
      if (bulles.visible)
        spheresBulles.forEach((b, i) => {
          const onde = vif ? Math.sin(t * 3 - i * 0.9) : 0
          b.scale.setScalar(BULLES[i][2] * (0.88 + 0.12 * onde))
          matsBulles[i].opacity = (matsBulles[i].userData.base as number) * (0.7 + 0.3 * onde) * borne(pB, 0, 1)
        })
      const pMax = borne(Math.max(pG, pF, pB), 0, 1)
      lueurHolo.visible = pMax > 0.002
      lueurHolo.material.color.copy(teinte.x)
      lueurHolo.material.opacity = 0.3 * pMax
    }

    // Écran de calcul
    ecran.visible = L.chiffres.x > 0.002
    if (ecran.visible) {
      matEcran.opacity = L.chiffres.x
      if (vif) {
        defile += dt * 30
        while (defile >= 24) {
          defile -= 24
          lignesChiffres.shift()
          lignesChiffres.push(ligneAuHasard())
        }
      }
      if (vif || !chiffresDessines) dessinerChiffres()
    }

    // Accueil : mains sur le bord de la zone de saisie (doigts qui tapotent en écriture), bras de l'épaule au poignet
    if (accueil) {
      const [g, d, bord] = mainsCss
      ;[g, d].forEach((px, i) => {
        const s = i === 0 ? -1 : 1
        const m = vers3d(px.x, px.y, 1.0)
        m.y -= robot.position.y
        m.y += L.rythme.x * 0.05 * Math.max(0, Math.sin(t * DEUX_PI * 2.2 + i * Math.PI))
        mains[i].position.copy(m)
        mains[i].rotation.y = -s * 0.18
        const epaule = new THREE.Vector3(s * 1.08, 0.82, 0).applyAxisAngle(new THREE.Vector3(0, 1, 0), buste.rotation.y)
        const poignet = m.clone().add(new THREE.Vector3(0, 0.08, -0.32))
        const coude = epaule.clone().lerp(poignet, 0.5).add(new THREE.Vector3(s * 0.35, -0.28, 0.25))
        segment(bras[i].haut, epaule, coude)
        segment(bras[i].bas, coude, poignet)
        bras[i].coude.position.copy(coude)
        bras[i].poignet.position.copy(poignet)
      })
      // Plan de coupe : celui qui passe par l'œil de la caméra et la ligne du bord, dans l'espace du monde
      const a = vers3d(0, bord, 0)
      const b = vers3d(toile.clientWidth, bord, 0)
      coupe.setFromCoplanarPoints(camera.position, a, b)
      if (coupe.distanceToPoint(new THREE.Vector3(0, 3, 0)) < 0) coupe.negate()
    }
  }

  const auRepos = () => RESSORTS.every((r) => r.repos) && LISSES.every((l) => l.repos) && teinte.repos
  /** Encore quelque chose à montrer ? Sinon la boucle s'arrête jusqu'au prochain geste, état ou clignement. */
  const continuer = () => {
    if (cligne > 0) return true
    if (!reduit && (etatCourant !== 'attente' || L.souffle.x > 0)) return true
    return !auRepos()
  }

  const boucle = (maintenant: number) => {
    image = 0
    if (fin) return
    if (!visible || document.hidden) return arreterBoucle()
    // 60 images/s au plus (une sur deux sur un écran 120 Hz)
    if (precedent && maintenant - precedent < 1000 / 75) {
      image = requestAnimationFrame(boucle)
      return
    }
    const dt = precedent ? Math.min(0.05, (maintenant - precedent) / 1000) : 1 / 60
    precedent = maintenant
    try {
      if (aTailler || Math.min(window.devicePixelRatio || 1, 2) !== ratio) tailler()
      animer(dt, maintenant)
      rendu.render(scene, camera)
    } catch (e) {
      // Une image ratée ne doit pas figer le robot : on le signale une fois, la boucle continue
      if (!erreurSignalee) console.warn('Robot 3D : image non dessinée', e)
      erreurSignalee = true
    }
    statsRobot.images++
    if (!premiere) {
      premiere = true
      options.pret?.()
    }
    if (continuer()) image = requestAnimationFrame(boucle)
    else arreterBoucle()
  }
  const arreterBoucle = () => {
    if (enMarche) statsRobot.boucles--
    enMarche = false
    precedent = 0
    programmerClin()
  }
  const lancer = () => {
    if (fin || enMarche || !visible || document.hidden) return
    clearTimeout(reveil)
    enMarche = true
    statsRobot.boucles++
    image = requestAnimationFrame(boucle)
  }
  /** Boucle arrêtée : le prochain clignement la réveille (jamais avec prefers-reduced-motion). */
  const programmerClin = () => {
    clearTimeout(reveil)
    if (reduit || fin) return
    reveil = setTimeout(lancer, Math.max(16, prochainClin - performance.now()))
  }

  const surVisibilite = () => {
    if (!document.hidden) lancer()
  }
  const surReduit = () => {
    reduit = !!requeteReduit?.matches
    regardX.z = regardY.z = reduit ? 1 : 0.55
    L.souffle.vitesse = L.errance.vitesse = reduit ? 4 : 1.2
    if (reduit) cible = null
    lancer()
  }
  const surPerte = () => {
    if (!fin) options.perdu?.()
  }
  document.addEventListener('visibilitychange', surVisibilite)
  requeteReduit?.addEventListener?.('change', surReduit)
  toile.addEventListener('webglcontextlost', surPerte)
  const observateur =
    typeof IntersectionObserver !== 'undefined'
      ? new IntersectionObserver(([e]) => {
          visible = e.isIntersecting
          if (visible) lancer()
        })
      : null
  observateur?.observe(toile)
  const tailleObs =
    typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => {
          aTailler = true
          lancer()
        })
      : null
  tailleObs?.observe(toile)
  statsRobot.toiles++
  lancer()

  return {
    poserMains: (gauche, droite, bordY) => {
      mainsCss = [gauche, droite, bordY]
      lancer()
    },
    regarder: (c) => {
      if (reduit) return
      cible = c
      dernierMouvement = performance.now()
      lancer()
    },
    reperes: (r) => {
      if (r.saisie !== undefined) saisie = r.saisie
      if (r.fil !== undefined) fil = r.fil
      if (etatCourant === 'ecoute' || etatCourant === 'ecriture') lancer()
    },
    etat: (e) => {
      statsRobot.etat = e
      if (e === etatCourant) return
      etatCourant = e
      depuis = dernierMouvement = performance.now()
      // Une impulsion sur les ressorts : hochement (réussite), « non » (erreur), petit saut d'attention
      if (!reduit) {
        if (e === 'reussite') {
          hoche.v += 3.2
          saut.v += 0.5
        } else if (e === 'erreur') {
          secoue.v += 2.4
          hoche.v -= 0.5
        } else if (e === 'accord') saut.v += 0.75
        else if (e === 'web' || e === 'calcul' || e === 'action') saut.v += 0.3
      }
      lancer()
    },
    arreter: () => {
      if (fin) return
      fin = true
      cancelAnimationFrame(image)
      clearTimeout(reveil)
      if (enMarche) statsRobot.boucles--
      enMarche = false
      statsRobot.toiles--
      document.removeEventListener('visibilitychange', surVisibilite)
      requeteReduit?.removeEventListener?.('change', surReduit)
      toile.removeEventListener('webglcontextlost', surPerte)
      observateur?.disconnect()
      tailleObs?.disconnect()
      // three.js r181 : la table DFG des matériaux physiques est une texture partagée par tous les rendus du module ;
      // chaque rendu qui l'a envoyée y laisse un écouteur « dispose » qui retient tout son contexte WebGL (fuite à chaque
      // changement de page). La libérer retire ces écouteurs ; le prochain robot la renverra à la carte graphique.
      const proprietes = rendu.properties.get(M.coque) as { uniforms?: { dfgLUT?: { value?: THREE.Texture | null } } }
      proprietes.uniforms?.dfgLUT?.value?.dispose()
      // Tout ce que la carte graphique garde : géométries, matériaux, textures, environnement, contexte
      const texturesVues = new Set<THREE.Texture>([conique, halo, texChiffres])
      scene.traverse((o) => {
        const m = o as THREE.Mesh
        m.geometry?.dispose()
        const mats = Array.isArray(m.material) ? m.material : m.material ? [m.material] : []
        for (const mat of mats) {
          for (const v of Object.values(mat)) if (v instanceof THREE.Texture) texturesVues.add(v)
          mat.dispose()
        }
      })
      texturesVues.forEach((tx) => tx.dispose())
      scene.environment = null
      environnement.dispose()
      pmrem.dispose()
      // Le contexte WebGL est rendu tout de suite au navigateur si la toile a quitté la page. Toujours en place (React
      // en mode strict, rechargement à chaud) : un nouveau robot va reprendre ce même contexte, on ne le casse pas.
      const perte = rendu.getContext().getExtension('WEBGL_lose_context')
      rendu.dispose()
      setTimeout(() => {
        if (!toile.isConnected) perte?.loseContext()
      }, 0)
    },
  }
}
