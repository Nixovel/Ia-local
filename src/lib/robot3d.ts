// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Le robot de l'accueil, en 3D avec three.js : matériaux physiques (coque laquée métallisée avec vernis, pièces sombres
 * satinées, chrome, verre noir de l'écran), reflets d'un vrai environnement (RoomEnvironment), trois lumières (blanche,
 * orangée aux couleurs de Lumen, contre-jour bleuté), cadre d'écran lumineux irisé (ambre, orange, rose, violet, bleu
 * glacier) avec son halo, yeux qui clignent et sourient, oreilles à anneau lumineux, antenne qui pulse, vis, panneau de
 * poitrine à voyants, épaules, coudes et mains articulées (quatre doigts à deux phalanges et un pouce).
 *  - la tête suit le curseur (ressort amorti), le buste l'accompagne un peu ; quand on écrit, il baisse les yeux vers
 *    le texte et sourit ;
 *  - ses mains se posent sur le bord haut de la zone de saisie (pixels ramenés en 3D) ; sous ce bord, un plan de coupe
 *    cache tout son corps sauf les mains : ses doigts passent devant la zone de saisie, le reste derrière ;
 *  - rendu seulement à l'écran (page et toile visibles), à 30 images/s quand rien ne bouge.
 * monterRobot(toile) → { poserMains, regarder, ecrire, arreter } ; null sans WebGL. Utilisé par src/components/Robot.tsx.
 */
import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'

export type Robot = {
  /** Centre de chaque main (pixels CSS de la toile, origine en haut à gauche) et bord haut de la zone de saisie (y). */
  poserMains: (gauche: { x: number; y: number }, droite: { x: number; y: number }, bordY: number) => void
  /** Où regarder : un point en pixels CSS de la toile (le curseur), ou null pour revenir au repos. */
  regarder: (cible: { x: number; y: number } | null) => void
  /** L'utilisateur écrit : il baisse les yeux vers le texte et sourit (true), ou relève la tête (false). */
  ecrire: (oui: boolean) => void
  arreter: () => void
}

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
  ;['#ffd08a', '#ff7a45', '#ff4f8b', '#9b7bff', '#62d8ff', '#ffd08a'].forEach((col, i, t) => cg.addColorStop(i / (t.length - 1), col))
  g.fillStyle = cg
  g.fillRect(0, 0, 512, 512)
  const conique = new THREE.CanvasTexture(c)
  conique.colorSpace = THREE.SRGBColorSpace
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

export function monterRobot(toile: HTMLCanvasElement): Robot | null {
  let rendu: THREE.WebGLRenderer
  try {
    rendu = new THREE.WebGLRenderer({ canvas: toile, alpha: true, antialias: true, powerPreference: 'high-performance' })
  } catch {
    return null
  }
  rendu.setClearColor(0x000000, 0)
  rendu.outputColorSpace = THREE.SRGBColorSpace
  rendu.toneMapping = THREE.ACESFilmicToneMapping
  rendu.toneMappingExposure = 1.15
  rendu.localClippingEnabled = true

  const scene = new THREE.Scene()
  const pmrem = new THREE.PMREMGenerator(rendu)
  const environnement = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
  scene.environment = environnement
  scene.environmentIntensity = 0.55
  const camera = new THREE.PerspectiveCamera(30, 2.6, 0.1, 100)
  camera.position.set(0, 1.6, 10.5)
  camera.lookAt(0, 1.2, 0)

  const cle = new THREE.DirectionalLight(0xfff1e6, 2.4)
  cle.position.set(-4, 6, 6)
  const orange = new THREE.DirectionalLight(0xff8a4c, 1.8)
  orange.position.set(6, 1, 3)
  const dos = new THREE.DirectionalLight(0x7fb4ff, 1.6)
  dos.position.set(1, 4, -6)
  scene.add(cle, orange, dos, new THREE.AmbientLight(0x404050, 0.4))

  // Plan de coupe : sous le bord de la zone de saisie, seules les mains restent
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
  // Yeux (et leur sourire « ^ ^ »), qui glissent vers le regard
  const regardYeux = new THREE.Group()
  regardYeux.position.z = 0.885
  tete.add(regardYeux)
  const yeux = [-1, 1].map((s) => maille(new THREE.ShapeGeometry(rectArrondi(0.26, 0.4, 0.12), 12), M.yeux, s * 0.34, 0.03, 0))
  const sourires = [-1, 1].map((s) => {
    const arc = maille(new THREE.TorusGeometry(0.15, 0.045, 12, 40, Math.PI), M.yeux, s * 0.34, -0.04, 0)
    arc.scale.setScalar(0.001)
    return arc
  })
  regardYeux.add(...yeux, ...sourires)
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
  const lueur = new THREE.Sprite(new THREE.SpriteMaterial({ map: halo, color: 0xff9466, transparent: true, opacity: 0.32, blending: THREE.AdditiveBlending, depthWrite: false }))
  lueur.scale.set(4.4, 3.6, 1)
  lueur.position.set(0, 0.05, -0.4)
  tete.add(lueur)

  // ---- bras (cylindres étirés entre les articulations) et mains
  const cylindre = new THREE.CylinderGeometry(0.17, 0.17, 1, 28)
  const bras = [0, 1].map(() => ({
    haut: maille(cylindre, M.coque),
    bas: maille(cylindre, M.coque),
    coude: maille(new THREE.SphereGeometry(0.22, 28, 20), M.sombre),
    poignet: maille(new THREE.SphereGeometry(0.17, 24, 18), M.mainSombre),
  }))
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
  const mains = [fabriquerMain(-1), fabriquerMain(1)]

  // ---- état
  let mainsCss: [{ x: number; y: number }, { x: number; y: number }, number] = [{ x: 0, y: 0 }, { x: 0, y: 0 }, 0]
  let cible: { x: number; y: number } | null = null
  let ecrit = false
  const regard = { x: 0, y: 0, vx: 0, vy: 0 }
  let cligne = 0
  let prochainClin = performance.now() + 2500
  let joie = 0
  let dernierMouvement = performance.now()
  let fin = false
  let visible = true
  let image = 0
  let derniereImage = 0
  const ray = new THREE.Raycaster()
  const plan = new THREE.Plane(new THREE.Vector3(0, 0, 1), -1.0)

  /** Point 3D vu au pixel CSS (x, y) de la toile, sur le plan z = profondeur. */
  const vers3d = (x: number, y: number, profondeur: number) => {
    const w = toile.clientWidth || 1
    const h = toile.clientHeight || 1
    ray.setFromCamera(new THREE.Vector2((x / w) * 2 - 1, -(y / h) * 2 + 1), camera)
    plan.constant = -profondeur
    return ray.ray.intersectPlane(plan, new THREE.Vector3()) ?? new THREE.Vector3()
  }

  const tailler = () => {
    const w = Math.max(1, toile.clientWidth)
    const h = Math.max(1, toile.clientHeight)
    rendu.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    rendu.setSize(w, h, false)
    if (camera.aspect !== w / h) {
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
  }

  const dessiner = (maintenant: number) => {
    if (fin) return
    image = requestAnimationFrame(dessiner)
    if (!visible || document.hidden) return
    const calme = maintenant - dernierMouvement > 4000 && cligne === 0
    if (calme && maintenant - derniereImage < 33) return
    derniereImage = maintenant
    tailler()
    const t = maintenant / 1000

    // Regard visé : le curseur ; en écrivant, le texte ; sinon un léger mouvement de repos
    let tx = Math.sin(t / 2.3) * 0.12
    let ty = Math.sin(t / 3.1) * 0.06
    if (ecrit) {
      tx = 0
      ty = -0.8
    } else if (cible) {
      tx = Math.max(-1, Math.min(1, (cible.x - toile.clientWidth / 2) / Math.max(260, toile.clientWidth * 0.5)))
      ty = Math.max(-1, Math.min(1, -(cible.y - toile.clientHeight * 0.3) / Math.max(220, toile.clientHeight * 0.85)))
    }
    regard.vx = (regard.vx + (tx - regard.x) * 0.09) * 0.72
    regard.vy = (regard.vy + (ty - regard.y) * 0.09) * 0.72
    regard.x += regard.vx
    regard.y += regard.vy
    if (maintenant > prochainClin) {
      const age = maintenant - prochainClin
      cligne = age < 90 ? age / 90 : age < 180 ? 1 - (age - 90) / 90 : 0
      if (age >= 180) {
        prochainClin = maintenant + 2000 + Math.random() * 4000
        cligne = 0
      }
    }
    joie += ((ecrit ? 1 : 0) - joie) * 0.12

    // Pose : souffle, tête, buste, yeux
    robot.position.y = Math.sin(t * 1.6) * 0.04
    pivot.rotation.set(-regard.y * 0.38, regard.x * 0.62, -regard.x * 0.07)
    buste.rotation.y = regard.x * 0.12
    regardYeux.position.x = regard.x * 0.2
    regardYeux.position.y = regard.y * 0.12
    const ouvert = Math.max(0.06, 1 - cligne) * (1 - joie * 0.98)
    yeux.forEach((o) => o.scale.set(1, Math.max(0.001, ouvert), 1))
    sourires.forEach((s) => s.scale.setScalar(Math.max(0.001, joie)))
    M.antenne.emissiveIntensity = 1.8 + Math.sin(t * 2.4) * 0.9

    // Mains sur le bord de la zone de saisie, bras entre l'épaule et le poignet
    const [g, d, bord] = mainsCss
    ;[g, d].forEach((px, i) => {
      const s = i === 0 ? -1 : 1
      const m = vers3d(px.x, px.y, 1.0)
      m.y -= robot.position.y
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

    rendu.render(scene, camera)
  }

  const observateur = typeof IntersectionObserver !== 'undefined' ? new IntersectionObserver(([e]) => (visible = e.isIntersecting)) : null
  observateur?.observe(toile)
  image = requestAnimationFrame(dessiner)

  return {
    poserMains: (gauche, droite, bordY) => {
      mainsCss = [gauche, droite, bordY]
    },
    regarder: (c) => {
      cible = c
      dernierMouvement = performance.now()
    },
    ecrire: (oui) => {
      ecrit = oui
      dernierMouvement = performance.now()
    },
    arreter: () => {
      fin = true
      cancelAnimationFrame(image)
      observateur?.disconnect()
      scene.traverse((o) => (o as THREE.Mesh).geometry?.dispose())
      Object.values(M).forEach((m) => m.dispose())
      voyants.forEach((m) => m.dispose())
      conique.dispose()
      halo.dispose()
      environnement.dispose()
      pmrem.dispose()
      rendu.dispose()
    },
  }
}
