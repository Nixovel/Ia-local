# Lumen Android — étude de faisabilité (2026-11-25)

Recherches préparatoires à la version mobile. Rien n'est encore codé.
Légende : **[V]** vérifié sur une source, **[E]** estimé (à mesurer sur de vrais téléphones).

## Architecture retenue

- Même interface React, emballée avec **Capacitor 8** (minSdk 24, targetSdk 36 — conforme aux règles Play 2026) [V].
- Modèles exécutés sur le téléphone par **llama.cpp** dans un **plugin JNI maison** : contrôle de la version de llama.cpp, des variantes CPU (dotprod / i8mm / SME2), de l'alignement mémoire 16 Ko (NDK r28+, obligatoire sur Play au 1er février 2027) [V].
  Point d'entrée côté app : `src/lib/ollama.ts` (seul fichier qui parle au moteur) → une implémentation « téléphone » de la même interface.
- Livrer seulement `arm64-v8a`. **CPU partout** ; GPU OpenCL seulement sur Adreno 750/830/840 (S24 Snapdragon, S25, S26 Ultra, S26 région Snapdragon) [V]. Pas de GPU sur Mali / Xclipse (Vulkan trop lent ou instable) [V].
- Avant de charger un modèle : `ActivityManager.getMemoryInfo()` (refuser si fichier + contexte > ~55 % de la mémoire libre), `StatFs` avant téléchargement, téléchargement reprenable avec SHA-256, génération au premier plan, `onTrimMemory`, indicateur de chauffe (`PowerManager.getThermalHeadroom`).
- Edge-to-edge (targetSdk 36) : gérer les `safe-area-insets` dans le CSS.

## Téléphones Samsung (A13 → S26 Ultra)

| Palier | Téléphones | Mémoire utilisable par l'app [E] | Plus gros modèle | Vitesse [E] |
|---|---|---|---|---|
| 3 Go | A13 3 Go | ~1,0–1,3 Go | 0,5–0,8 B | 3–5 jetons/s |
| 4 Go | A13 4 Go, A14, A15, A16, A17 (4 Go) | ~1,8–2,2 Go | ~2 B | 3–8 jetons/s |
| 6 Go | A25, A26, A35, A36, A37 | ~3,0–3,5 Go | 3 B | 4–8 jetons/s |
| 8 Go | A55, A56, A57, S23 FE, S24 FE, S25 FE, S24 | ~4,5–5 Go | 4 B | 6–18 jetons/s selon la puce |
| 12 Go | S25, S25 Edge, S26, S26+, S26 Ultra | ~7–8 Go | 8–9 B | 7–13 jetons/s en 8 B |
| 16 Go | S26 Ultra 1 To | ~10–11 Go | 12 B (limite) | 9–13 jetons/s en 8 B |

Pièges : S26 / S26+ = Exynos 2600 en Europe (pas de GPU exploitable, mais SME2 ≈ ×1,5 sur CPU) ; A-series jusqu'à l'A37 sans i8mm → début de réponse lent sur les longs messages ; RAM Plus n'aide pas. À mesurer en priorité : A13 (Exynos 850), A16/A17 4 Go, A26/A36, A56, S25, S26 Exynos (outil de référence : benchmark de PocketPal AI).

## Catalogue de modèles (comme `recommend()` du PC)

Seuils par palier (confort / limite, en Go) : 3 → 1,0/1,25 · 4 → 1,5/1,8 · 6 → 2,4/3,0 · 8 → 3,4/4,0 · 12 → 5,0/6,0 · 16 → 6,5/8,0 [E].
Besoin d'un modèle ≈ fichier + KV (contexte 4k) + 0,3 Go, + mmproj si une image est jointe [E].
Quantification : Q4_0 quand il existe (repacking ARM, QAT officiel pour Gemma 4), sinon Q4_K_M (versions non censurées) [V dans le code de llama.cpp].
Tous les dépôts et fichiers ci-dessous existent sur Hugging Face (vérifié le 2026-11-25) ; les `ram*` sont estimés.

```ts
// tiers : RAM du téléphone en Go → 'Z' = choix par défaut, 'a' = alternative
export const ANDROID_CATALOG = [
  // ---- Standard ----
  { id:'qwen3.5-0.8b', cat:['general','office','code','reasoning','vision'], repo:'unsloth/Qwen3.5-0.8B-GGUF', file:'Qwen3.5-0.8B-Q4_0.gguf', mmproj:'mmproj-F16.gguf', fileGB:0.51, mmprojGB:0.20, ram4kGB:0.85, ramVisionGB:1.05, tiers:{3:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:1, note:'pensée off par défaut' },
  { id:'qwen3.5-2b', cat:['general','office','code','reasoning'], repo:'unsloth/Qwen3.5-2B-GGUF', file:'Qwen3.5-2B-Q4_0.gguf', mmproj:'mmproj-F16.gguf', fileGB:1.21, mmprojGB:0.67, ram4kGB:1.6, ramVisionGB:2.2, tiers:{4:'Z',6:'a'}, variant:'standard', licence:'apache-2.0', tools:true, fr:2 },
  { id:'lfm3-1.7b', cat:['general','office'], repo:'LiquidAI/LFM3-1.7B-GGUF', file:'LFM3-1.7B-QAD-Q4_0.gguf', fileGB:1.05, ram4kGB:1.45, tiers:{3:'a',4:'a'}, variant:'standard', licence:'LFM Open License v1.0 (limite 10 M$ de CA)', tools:true, fr:2 },
  { id:'lfm3-vl-2b', cat:['vision'], repo:'LiquidAI/LFM3-VL-2B-GGUF', file:'LFM3-VL-2B-QAD-Q4_0.gguf', mmproj:'mmproj-LFM3-VL-2B-Q8_0.gguf', fileGB:1.05, mmprojGB:0.20, ram4kGB:1.45, ramVisionGB:1.65, tiers:{4:'Z',6:'Z',8:'a'}, variant:'standard', licence:'LFM Open License v1.0', tools:true, fr:2 },
  { id:'granite-4.2-3b', cat:['code','reasoning','general'], repo:'ibm-granite/granite-4.2-3b-GGUF', file:'granite-4.2-3b-Q4_0.gguf', fileGB:2.13, ram4kGB:2.75, tiers:{6:'Z',8:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:3 },
  { id:'ministral-3-3b', cat:['general','office'], repo:'mistralai/Ministral-3-3B-Instruct-2512-GGUF', file:'Ministral-3-3B-Instruct-2512-Q4_K_M.gguf', mmproj:'Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf', fileGB:2.15, mmprojGB:0.84, ram4kGB:2.85, ramVisionGB:3.7, tiers:{6:'Z',8:'a'}, variant:'standard', licence:'apache-2.0', tools:true, fr:4 },
  { id:'qwen3.5-4b', cat:['general','reasoning','vision'], repo:'unsloth/Qwen3.5-4B-GGUF', file:'Qwen3.5-4B-Q4_0.gguf', mmproj:'mmproj-F16.gguf', fileGB:2.58, mmprojGB:0.67, ram4kGB:3.0, ramVisionGB:3.65, tiers:{6:'a',8:'Z',12:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:3 },
  { id:'gemma-4-e2b', cat:['general','office'], repo:'google/gemma-4-E2B-it-qat-q4_0-gguf', file:'gemma-4-E2B_q4_0-it.gguf', mmproj:'gemma-4-E2B-it-mmproj.gguf', fileGB:3.35, mmprojGB:0.99, ram4kGB:3.8, ramVisionGB:4.8, tiers:{8:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:4 },
  { id:'gemma-4-e4b', cat:['general','office','vision'], repo:'google/gemma-4-E4B-it-qat-q4_0-gguf', file:'gemma-4-E4B_q4_0-it.gguf', mmproj:'gemma-4-E4B-it-mmproj.gguf', fileGB:5.15, mmprojGB:0.99, ram4kGB:5.65, ramVisionGB:6.6, tiers:{12:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:4 },
  { id:'granite-4.2-8b', cat:['code','reasoning'], repo:'ibm-granite/granite-4.2-8b-GGUF', file:'granite-4.2-8b-Q4_0.gguf', fileGB:5.06, ram4kGB:5.9, tiers:{12:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:3 },
  { id:'qwen3.5-9b', cat:['code','reasoning'], repo:'unsloth/Qwen3.5-9B-GGUF', file:'Qwen3.5-9B-Q4_0.gguf', mmproj:'mmproj-F16.gguf', fileGB:5.38, mmprojGB:0.92, ram4kGB:5.8, ramVisionGB:6.7, tiers:{12:'a',16:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:3 },
  { id:'gemma-4-12b', cat:['general','office','code','vision'], repo:'google/gemma-4-12B-it-qat-q4_0-gguf', file:'gemma-4-12b-it-qat-q4_0.gguf', mmproj:'mmproj-gemma-4-12b-it-qat-q4_0.gguf', fileGB:6.98, mmprojGB:0.18, ram4kGB:7.6, ramVisionGB:7.8, tiers:{16:'Z'}, variant:'standard', licence:'apache-2.0', tools:true, fr:4 },

  // ---- Non censuré ----
  { id:'huihui-qwen3.5-0.8b', cat:['general','office','code','reasoning','vision'], repo:'mradermacher/Huihui-Qwen3.5-0.8B-abliterated-GGUF', file:'Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf', mmproj:'Huihui-Qwen3.5-0.8B-abliterated.mmproj-Q8_0.gguf', fileGB:0.53, mmprojGB:0.12, ram4kGB:0.87, ramVisionGB:1.0, tiers:{3:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:1 },
  { id:'huihui-qwen3.5-2b', cat:['general','office','code','reasoning'], repo:'mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF', file:'Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf', mmproj:'Huihui-Qwen3.5-2B-abliterated.mmproj-Q8_0.gguf', fileGB:1.27, mmprojGB:0.36, ram4kGB:1.65, ramVisionGB:2.0, tiers:{4:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:2 },
  { id:'lfm3-vl-2b-unc', cat:['vision'], repo:'mradermacher/LFM3-VL-2B-Uncensored-GGUF', file:'LFM3-VL-2B-Uncensored.Q4_K_M.gguf', mmproj:'LFM3-VL-2B-Uncensored.mmproj-Q8_0.gguf', fileGB:1.10, mmprojGB:0.20, ram4kGB:1.5, ramVisionGB:1.7, tiers:{4:'Z',6:'Z'}, variant:'uncensored', licence:'LFM Open License', tools:true, fr:2, trust:'tiers' },
  { id:'granite-4.2-3b-unc', cat:['code','reasoning','general'], repo:'mradermacher/Granite-4.2-3B-Surgical-Abliterated-GGUF', file:'Granite-4.2-3B-Surgical-Abliterated.Q4_K_M.gguf', fileGB:2.24, ram4kGB:2.85, tiers:{6:'Z',8:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:3, trust:'tiers' },
  { id:'huihui-qwen3.5-4b', cat:['general','reasoning','vision'], repo:'mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF', file:'Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf', mmproj:'Huihui-Qwen3.5-4B-abliterated.mmproj-Q8_0.gguf', fileGB:2.71, mmprojGB:0.37, ram4kGB:3.15, ramVisionGB:3.5, tiers:{6:'a',8:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:3 },
  { id:'huihui-gemma-4-e2b', cat:['general','office'], repo:'huihui-ai/Huihui-gemma-4-E2B-it-qat-q4_0-unquantized-abliterated-GGUF', file:'Huihui-gemma-4-E2B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf', mmproj:'mmproj-model-bf16.gguf', fileGB:3.42, mmprojGB:0.99, ram4kGB:3.9, ramVisionGB:4.9, tiers:{8:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:4 },
  { id:'huihui-gemma-4-e4b', cat:['general','office','vision'], repo:'huihui-ai/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-GGUF', file:'Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf', mmproj:'mmproj-model-bf16.gguf', fileGB:5.30, mmprojGB:0.99, ram4kGB:5.8, ramVisionGB:6.8, tiers:{12:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:4 },
  { id:'granite-4.2-8b-unc', cat:['code','reasoning'], repo:'mradermacher/Granite-4.2-8B-Surgical-Abliterated-GGUF', file:'Granite-4.2-8B-Surgical-Abliterated.Q4_K_M.gguf', fileGB:5.35, ram4kGB:6.2, tiers:{12:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:3, trust:'tiers' },
  { id:'huihui-qwen3.5-9b', cat:['code','reasoning'], repo:'mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF', file:'Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf', mmproj:'Huihui-Qwen3.5-9B-abliterated.mmproj-Q8_0.gguf', fileGB:5.63, mmprojGB:0.62, ram4kGB:6.1, ramVisionGB:6.7, tiers:{12:'a',16:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:3 },
  { id:'huihui-gemma-4-12b', cat:['general','office','code','vision'], repo:'huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated-GGUF', file:'Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf', mmproj:'mmproj-model-bf16.gguf', fileGB:7.38, mmprojGB:0.18, ram4kGB:8.0, ramVisionGB:8.2, tiers:{16:'Z'}, variant:'uncensored', licence:'apache-2.0', tools:true, fr:4, note:'au-dessus de la limite 16 Go : « possible » seulement' },
]
```

À surveiller : dépôts tiers (`trust:'tiers'`) à vérifier avant de les proposer par défaut ; mmproj bf16 à tester sur ARM ; Aion-1.0-Instruct-2.3B (Microsoft, 18/11/2026) si llama.cpp le prend en charge.

## VPN sur Android

- **Tor** : embarquer `tor-android` (Guardian Project, BSD-3) + `hev-socks5-tunnel` (MIT) dans un `VpnService`, avec `ExitNodes {pays}` + `StrictNodes 1`, DNS forcé via Tor. Arti ne choisit pas encore le pays de sortie (à revérifier). Ne pas dépendre d'Orbot, ne pas embarquer Privoxy (GPL).
- **VPN Gate** : piloter l'app « OpenVPN pour Android » par son API AIDL (ou passer un .ovpn). Ne pas intégrer ics-openvpn (GPL, incompatible avec « tous droits réservés »). Option native : openvpn3 sous MPL-2.0, avec avis juridique.
- **Coupure si le VPN tombe** : seul l'utilisateur peut activer « VPN permanent » + « Bloquer les connexions sans VPN » ; l'app le détecte (`isLockdownEnabled()`) et ouvre `Settings.ACTION_VPN_SETTINGS`.
- **Distribution** : APK d'abord ; Play ensuite avec la déclaration VpnService.
- **« Via le Mac »** (phase 2) : télécommande du VPN du Mac par le pont Lumen, avec appairage fort.

## VPN du Mac — vérification du 2026-11-25

- `npm run typecheck` : sans erreur.
- `node vpn/test.ts` (hors ligne) : non lancé, commande bloquée par l'environnement — à lancer à la main.
- Point fragile : en mode « total », les adresses de Claude ne sont résolues qu'à l'activation (`vpn/vpn.ts` vers la ligne 894) ; si elles changent pendant la connexion, Claude peut être coupé.
