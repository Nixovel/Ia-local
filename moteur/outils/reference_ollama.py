# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Références Ollama (lot R0 de docs/multiplateforme.md), relevées AVANT le retrait d'Ollama : sans elles, on ne pourra
plus prouver que notre moteur fait « pareil ou mieux ». Un modèle à la fois, déchargé (keep_alive 0) à la fin, et
seulement quand la puce est libre (ollama ps vide, moteur de Lumen arrêté, rien sur les ports 8080, 8081 et 8090).

  python3 outils/reference_ollama.py --lister
  python3 outils/reference_ollama.py --modele huihui_ai/qwen2.5-coder-abliterate:7b
  python3 outils/reference_ollama.py --tous
  python3 outils/reference_ollama.py --embeddings            (nomic-embed-text : 20 vecteurs, pour le lot E1)
  python3 outils/reference_ollama.py --fini --depuis 2026-11-26T20:30   (écrit mesures/R0-fini.json)

Pour chaque modèle, mesures/ollama-<modèle>-<date>.json contient :
  - tests   : « court », « histoire », « code » de banc.py en mode déterministe (température 0, graine 42, pénalités
              neutres, sans réflexion), avec les 5 jetons les plus probables des 64 premiers ; puis « long » (document
              coupé à ≈ 2 300 jetons, comme outils/profil.py) et « suite » (même début + un tour : reprise). Même format
              que banc.py : verifier.py --reference et banc.py --comparer relisent ce fichier ;
  - configs : vitesses de génération, de lecture du prompt et de reprise par réglage : « gpu » (réglages de Lumen :
              num_ctx 16 384, num_batch 256 ou 1 024 pour un MoE), « gpu_mtp » (draft_num_predict 4, qwen35 et gemma4),
              « cpu » et « cpu_mtp » (num_gpu 0, num_batch par défaut : référence du futur backend PC) ;
  - outil   : un appel de list_dir, puis la réponse après le résultat de l'outil (reprise) ;
  - image   : lecture d'un texte connu (mesures/r0-image-test.png, écrite ici sans Pillow) et description ;
  - reglages: version d'Ollama, variables du plist (OLLAMA_FLASH_ATTENTION, OLLAMA_KV_CACHE_TYPE), ligne de commande
              du llama-server lancé par Ollama pour chaque réglage.
Sorties brutes (lot T2) : mesures/ollama-brut-<famille>.json (prompt rendu par Ollama, jetons produits avant analyse,
et ce qu'Ollama en a tiré). Jetons (lot T1) : outils/reference_jetons.py, lancé sur le llama-server déjà chargé.
Rien n'est téléchargé, et rien n'est modifié dans ~/.ollama.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import plistlib
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI / "outils"))

from banc import TESTS  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
LUMEN_PS = "http://127.0.0.1:5173/lumen/api/ps"
PORTS_MOTEUR = (8080, 8081, 8090)
PLIST = Path.home() / "Library" / "LaunchAgents" / "sh.brew.ollama.plist"
MESURES = ICI / "mesures"
PYTHON_MOTEUR = ICI / ".venv" / "bin" / "python"

GRAINE = 42
N_LOGPROBS = 64
CIBLE_LONG = 2300                       # jetons du long prompt (outils/profil.py --long)
CONTEXTE = 16384                        # STABLE_CTX de src/lib/ollama.ts
LOTS = {"dense": 256, "moe": 1024}      # APPLE_BATCH de src/lib/ollama.ts
MTP = 4                                 # MTP_DRAFT_TOKENS de src/lib/ollama.ts
GARDER = "20m"
# Le mot le plus probable : température 0, graine fixe, et aucune pénalité (elles changeraient le mot choisi)
DETERMINISTE = {"temperature": 0, "seed": GRAINE, "repeat_penalty": 1.0, "presence_penalty": 0.0,
                "frequency_penalty": 0.0}

MODELES = [  # ordre de passage : du plus petit au plus gros, nomic à part (--embeddings)
    "huihui_ai/qwen2.5-coder-abliterate:7b",
    "WhiteRabbitNeo/WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B:latest",
    "mon-ia:latest",
    "hf.co/BaronSecurity/Cybersecurity-BaronLLM_Offensive_Security_LLM_Q6_K_GGUF:latest",
    "hf.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF:Q6_K",
    "hf.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced:Q4_K_M",
    "hf.co/HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP:Q4_K_M",
    "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q4_K_XL",
    "inkling-2-mini-uncensored:q4_k",
]
EMBEDDING = "nomic-embed-text:latest"
PROCESSEUR = {"huihui_ai/qwen2.5-coder-abliterate:7b",
              "hf.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF:Q6_K"}
AVEC_MTP = {"qwen35", "gemma4"}
FAMILLE = {"qwen35": "qwen35", "qwen2": "qwen2", "llama": "llama", "gemma4": "gemma4", "inkling2_loop": "inkling2"}
BRUT = {  # famille → modèle qui fournit les 10 sorties brutes du lot T2
    "qwen35": "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q4_K_XL",
    "qwen2": "huihui_ai/qwen2.5-coder-abliterate:7b",
    "llama": "hf.co/BaronSecurity/Cybersecurity-BaronLLM_Offensive_Security_LLM_Q6_K_GGUF:latest",
    "gemma4": "hf.co/HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP:Q4_K_M",
    "inkling2": "inkling-2-mini-uncensored:q4_k",
}


class ErreurOllama(RuntimeError):
    pass


# ---------- outils de Lumen (src/lib/agent.ts), consigne et résultat d'outil

def _fn(nom: str, description: str, proprietes: dict, requis: list[str]) -> dict:
    return {"type": "function", "function": {"name": nom, "description": description,
                                             "parameters": {"type": "object", "properties": proprietes,
                                                            "required": requis}}}


OUTILS = [
    _fn("set_working_dir", "Change le dossier de travail (comme « cd »). À utiliser en premier quand l'utilisateur "
                           "demande de travailler dans un dossier.",
        {"path": {"type": "string", "description": "Dossier, ex. « ~/Documents/projet »"}}, ["path"]),
    _fn("run_command", "Exécute une commande shell (zsh) sur l'ordinateur et renvoie sa sortie. Pas de commande "
                       "interactive.",
        {"command": {"type": "string", "description": "La commande à exécuter, ex. « ls -la » ou « python3 script.py »"},
         "cwd": {"type": "string", "description": "Dossier où exécuter la commande (optionnel, dossier de travail par "
                                                  "défaut)"}}, ["command"]),
    _fn("list_dir", "Liste le contenu d’un dossier (fichiers avec leur taille, sous-dossiers).",
        {"path": {"type": "string", "description": "Chemin du dossier (« ~ » = dossier personnel, « . » = dossier de "
                                                   "travail)"}}, ["path"]),
    _fn("read_file", "Lit le contenu d'un fichier texte.",
        {"path": {"type": "string", "description": "Chemin du fichier"}}, ["path"]),
    _fn("write_file", "Crée ou remplace un fichier texte avec le contenu donné (les dossiers manquants sont créés).",
        {"path": {"type": "string", "description": "Chemin du fichier"},
         "content": {"type": "string", "description": "Contenu complet du fichier"}}, ["path", "content"]),
]
CONSIGNE_AGENT = ("Tu es Lumen, un assistant qui agit sur l'ordinateur de l'utilisateur grâce à des outils. Quand "
                  "l'utilisateur demande une action sur ses fichiers, appelle l'outil adapté au lieu de répondre en "
                  "texte. Réponds en français.")
LISTING = ("~/Documents/projet :\n  README.md (2,1 Ko)\n  package.json (1,3 Ko)\n  notes.txt (480 o)\n  src/ (dossier)\n"
           "  tests/ (dossier)")


def _u(texte: str) -> dict:
    return {"role": "user", "content": texte}


def _appel(nom: str, arguments: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": nom, "arguments": arguments}}]}


# ---------- accès à Ollama

def _requete(url: str, corps: dict | None = None, delai: float = 1800):
    donnees = None if corps is None else json.dumps(corps).encode()
    req = urllib.request.Request(url, data=donnees, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=delai)
    except urllib.error.HTTPError as e:
        raise ErreurOllama(f"HTTP {e.code} : {e.read().decode(errors='replace')[:600]}") from None


def post(chemin: str, corps: dict, delai: float = 1800, base: str = OLLAMA) -> dict:
    with _requete(base + chemin, corps, delai) as r:
        return json.loads(r.read())


def get(url: str, delai: float = 10) -> dict:
    with _requete(url, None, delai) as r:
        return json.loads(r.read())


def _ns(x) -> float | None:
    return round(x / 1e9, 4) if isinstance(x, (int, float)) else None


def _debit(n, duree_s) -> float | None:
    return round(n / duree_s, 2) if n and duree_s else None


def ollama_ps() -> list[dict]:
    return get(OLLAMA + "/api/ps").get("models") or []


def serveurs_ollama() -> list[dict]:
    """Les llama-server lancés par Ollama : ligne de commande, modèle, projecteur et port."""
    sortie = subprocess.run(["ps", "-axo", "args"], capture_output=True, text=True).stdout
    trouves = []
    for ligne in sortie.splitlines():
        if "llama-server" not in ligne or "/ollama/" not in ligne:
            continue
        def val(opt):
            m = re.search(rf"(?:^|\s){re.escape(opt)}\s+(\S+)", ligne)
            return m.group(1) if m else None
        trouves.append({"ligne": ligne.strip(), "modele": val("--model"), "projecteur": val("--mmproj"),
                        "port": val("--port")})
    return trouves


def serveur_de(gguf: str | None) -> str | None:
    for s in serveurs_ollama():
        if s["port"] and (gguf is None or s["modele"] == gguf):
            return f"http://127.0.0.1:{s['port']}"
    return None


def occupe() -> str | None:
    """Pourquoi la puce n'est pas libre (ou None) : un modèle d'Ollama, le moteur de Lumen, un port du moteur."""
    charges = ollama_ps()
    if charges:
        return "ollama : " + ", ".join(m.get("name", "?") for m in charges)
    try:
        lumen = get(LUMEN_PS, 5)
        if lumen.get("models"):
            return "moteur de Lumen : " + ", ".join(str(m.get("name", m)) for m in lumen["models"])
    except (OSError, ValueError, ErreurOllama):
        pass                                        # Vite arrêté : pas de moteur de Lumen lancé par lui
    for port in PORTS_MOTEUR:
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return f"port {port} à l'écoute"
    return None


def attendre_libre(max_s: float = 4 * 3600) -> None:
    debut = time.time()
    while raison := occupe():
        if time.time() - debut > max_s:
            raise SystemExit(f"puce toujours occupée après {max_s / 60:.0f} min : {raison}")
        print(f"   en attente (puce occupée) : {raison}", flush=True)
        time.sleep(30)


def attendre_processeur_libre(max_s: float = 2 * 3600) -> None:
    """Avant une mesure sur processeur seul : aucune compilation en cours (elle fausserait la vitesse)."""
    debut = time.time()
    while True:
        p = subprocess.run(["pgrep", "-fl", "cmake|ninja|clang|cc1"], capture_output=True, text=True).stdout.strip()
        if not p:
            return
        if time.time() - debut > max_s:
            raise SystemExit(f"compilation toujours en cours après {max_s / 60:.0f} min : {p[:200]}")
        print(f"   en attente (compilation en cours) : {p.splitlines()[0][:100]}", flush=True)
        time.sleep(20)


def _sysctl(cle: str) -> str:
    return subprocess.run(["sysctl", "-n", cle], capture_output=True, text=True).stdout.strip()


def reglages() -> dict:
    try:
        env = plistlib.loads(PLIST.read_bytes()).get("EnvironmentVariables", {})
    except (OSError, ValueError) as e:
        env = {"erreur": repr(e)}
    return {
        "ollama_version": get(OLLAMA + "/api/version").get("version"),
        "plist": str(PLIST),
        "OLLAMA_FLASH_ATTENTION": env.get("OLLAMA_FLASH_ATTENTION"),
        "OLLAMA_KV_CACHE_TYPE": env.get("OLLAMA_KV_CACHE_TYPE"),
        "environnement_plist": env,
        "machine": {"puce": _sysctl("machdep.cpu.brand_string"),
                    "memoire_go": round(int(_sysctl("hw.memsize") or 0) / 2 ** 30, 1),
                    "coeurs_performance": _sysctl("hw.perflevel0.physicalcpu"),
                    "coeurs_efficacite": _sysctl("hw.perflevel1.physicalcpu"),
                    "macos": platform.mac_ver()[0]},
        "deterministe": DETERMINISTE,
    }


def infos_modele(nom: str) -> dict:
    r = post("/api/show", {"model": nom})
    info = r.get("model_info") or {}
    arch = str(info.get("general.architecture", ""))
    gabarit = r.get("template") or ""
    fichiers = [l.split(None, 1)[1] for l in (r.get("modelfile") or "").splitlines() if l.startswith("FROM ")]
    return {
        "architecture": arch,
        "capacites": r.get("capabilities") or [],
        "contexte_entrainement": int(info.get(f"{arch}.context_length") or 0),
        "moe": int(info.get(f"{arch}.expert_count") or 0) > 0,
        "tete_mtp": int(info.get(f"{arch}.nextn_predict_layers") or 0),
        "niveaux_reflexion": "reasoning_effort" in gabarit and "xhigh" in gabarit,
        "quantification": (r.get("details") or {}).get("quantization_level"),
        "parametres_modelfile": r.get("parameters"),
        "fichiers_modelfile": fichiers,
    }


def options_chargement(info: dict, config: str) -> dict:
    ctx = info["contexte_entrainement"]
    o = {"num_ctx": min(CONTEXTE, ctx) if ctx else CONTEXTE}
    if config.startswith("gpu"):
        o["num_batch"] = LOTS["moe"] if info["moe"] else LOTS["dense"]
    else:
        o["num_gpu"] = 0                            # processeur seul ; num_batch d'Ollama (512), comme sur PC
    if config.endswith("mtp"):
        o["draft_num_predict"] = MTP
    return o


def charger(nom: str, options: dict) -> dict:
    t0 = time.perf_counter()
    r = post("/api/generate", {"model": nom, "keep_alive": GARDER, "options": options})
    duree = time.perf_counter() - t0
    ps = [m for m in ollama_ps() if m.get("name") == nom or m.get("model") == nom]
    serveurs = serveurs_ollama()
    ligne = serveurs[0]["ligne"] if len(serveurs) == 1 else [s["ligne"] for s in serveurs]
    return {"options": options, "load_duration_s": _ns(r.get("load_duration")), "duree_s": round(duree, 2),
            "ps": {k: v for k, v in ps[0].items() if k not in ("details",)} if ps else None,
            "llama_server": ligne,
            "mtp_dans_la_ligne": any(k in str(ligne) for k in ("draft", "spec", "mtp", "nextn")),
            "fichiers": serveurs[0] if len(serveurs) == 1 else None}


def decharger(nom: str, embed: bool = False) -> None:
    try:
        if embed:
            post("/api/embed", {"model": nom, "input": [], "keep_alive": 0})
        else:
            post("/api/generate", {"model": nom, "keep_alive": 0})
    except (OSError, ErreurOllama) as e:
        print(f"   déchargement : {e}", flush=True)
    for _ in range(180):
        if not ollama_ps() and not serveurs_ollama():
            return
        time.sleep(1)
    raise SystemExit(f"{nom} toujours chargé 3 min après keep_alive 0 : arrêt, pour ne jamais charger deux modèles")


def discuter(nom: str, messages: list[dict], options: dict, num_predict: int, *, ident: str | None = None,
             think=None, outils: list | None = None, images: list[str] | None = None,
             logprobs: bool = False) -> dict:
    """Une réponse en flux (/api/chat), au format de banc.py, plus les compteurs exacts d'Ollama."""
    msgs = [dict(m) for m in messages]
    if images:
        msgs[-1]["images"] = images
    corps = {"model": nom, "messages": msgs, "stream": True, "keep_alive": GARDER,
             "options": {**options, **DETERMINISTE, "num_predict": num_predict}}
    if think is not None:
        corps["think"] = think
    if outils:
        corps["tools"] = outils
    if logprobs:
        corps.update(logprobs=True, top_logprobs=5)
    charge = os.getloadavg()[0]
    t0 = time.perf_counter()
    premier, texte, reflexion, appels, probas, fin, morceaux = None, "", "", [], [], {}, 0
    with _requete(OLLAMA + "/api/chat", corps) as r:
        for ligne in r:
            if not ligne.strip():
                continue
            ev = json.loads(ligne)
            if ev.get("error"):
                raise ErreurOllama(ev["error"])
            m = ev.get("message") or {}
            bout, bout_r = m.get("content") or "", m.get("thinking") or ""
            if bout or bout_r or m.get("tool_calls"):
                premier = premier or time.perf_counter()
                morceaux += 1
            texte += bout
            reflexion += bout_r
            appels += m.get("tool_calls") or []
            for lp in ev.get("logprobs") or []:
                if len(probas) < N_LOGPROBS:
                    probas.append({"jeton": lp.get("token"), "logprob": lp.get("logprob"), "octets": lp.get("bytes"),
                                   "top": [(t.get("token"), t.get("logprob")) for t in lp.get("top_logprobs") or []]})
            if ev.get("done"):
                fin = ev
    t1 = time.perf_counter()
    n_prompt, n_cache = fin.get("prompt_eval_count"), fin.get("prompt_eval_cached_count") or 0
    n_sortie = fin.get("eval_count") or morceaux
    lus = (n_prompt or 0) - n_cache              # prompt_eval_count compte aussi la part reprise du cache
    ecriture = t1 - (premier or t1)
    return {
        "id": ident,
        "jetons_prompt": n_prompt,
        "jetons_reutilises": n_cache,
        "jetons_sortie": n_sortie,
        "premier_mot_s": round((premier or t1) - t0, 3),
        # banc.py : (jetons - 1) / temps depuis le premier mot, à l'horloge ; « generation_par_s » : compteurs d'Ollama
        "jetons_par_s": round((n_sortie - 1) / ecriture, 2) if ecriture > 0 and n_sortie > 1 else None,
        "generation_par_s": _debit(fin.get("eval_count"), _ns(fin.get("eval_duration"))),
        "jetons_lus": lus,
        "lecture_par_s": _debit(lus, _ns(fin.get("prompt_eval_duration"))),
        "total_s": round(t1 - t0, 2),
        "texte": texte,
        "reflexion": reflexion,
        "appels_outils": appels,
        "logprobs": probas,
        "fin": fin.get("done_reason"),
        "ollama": {k: v for k, v in fin.items() if k not in ("message", "model", "created_at", "logprobs")},
        "charge_systeme_1min": round(charge, 2),
        "num_predict": num_predict,
    }


def _essai(f, *a, **k) -> dict:
    try:
        return f(*a, **k)
    except (OSError, ValueError, ErreurOllama) as e:
        return {"erreur": f"{type(e).__name__} : {e}"}


# ---------- prompts

def _test(ident: str) -> dict:
    return next(t for t in TESTS if t["id"] == ident)


def messages_long(ident: str, n: int) -> list[dict]:
    """« long » ou « suite » de banc.py, avec le document de référence coupé à n caractères (comme profil.py)."""
    doc = _test("long")["messages"][0]["content"]
    m = [dict(x) for x in _test(ident)["messages"]]
    m[0]["content"] = doc[:n]
    return m


def rendre(nom: str, messages: list[dict], options: dict, think=None, outils=None) -> str:
    """Le prompt exact qu'Ollama envoie au modèle (_debug_render_only : rien n'est généré)."""
    corps = {"model": nom, "messages": messages, "stream": False, "_debug_render_only": True, "keep_alive": GARDER,
             "options": {**options, **DETERMINISTE}}
    if think is not None:
        corps["think"] = think
    if outils:
        corps["tools"] = outils
    return post("/api/chat", corps)["_debug_info"]["rendered_template"]


def couper_long(nom: str, url: str, options: dict, think) -> dict:
    """Nombre de caractères du document pour que le prompt « long » fasse ≈ CIBLE_LONG jetons (tokeniseur d'Ollama)."""
    def n_jetons(n: int) -> int:
        prompt = rendre(nom, messages_long("long", n), options, think)
        return len(post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True}, base=url)["tokens"])
    doc = _test("long")["messages"][0]["content"]
    bas, haut = 0, len(doc)
    while haut - bas > 16:
        milieu = (bas + haut) // 2
        if n_jetons(milieu) < CIBLE_LONG:
            bas = milieu
        else:
            haut = milieu
    return {"caracteres": bas, "jetons_tokenize": n_jetons(bas), "document": "outils/banc.py LONG (README.md × 3)",
            "sha256_coupe": hashlib.sha256(doc[:bas].encode()).hexdigest()}


# ---------- image test (PNG écrit à la main : Pillow n'est pas installé)

TEXTE_IMAGE = "LUMEN 2026"
Q_IMAGE = {"lecture": "Quel texte est écrit en noir sur cette image ? Réponds uniquement par ce texte.",
           "description": "Décris cette image en une phrase : formes, couleurs et texte."}
POLICE = {  # 5 × 7
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "0": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
}


def fabriquer_image(chemin: Path) -> dict:
    """480 × 300, fond blanc : « LUMEN 2026 » en noir en haut, un disque rouge à gauche, un carré bleu à droite."""
    l, h, k = 480, 300, 7
    pix = bytearray(b"\xff" * (l * h * 3))

    def point(x, y, c):
        i = (y * l + x) * 3
        pix[i:i + 3] = bytes(c)
    avance = 6 * k
    x0, y0 = (l - (len(TEXTE_IMAGE) * avance - k)) // 2, 30
    for n, ch in enumerate(TEXTE_IMAGE):
        for j, ligne in enumerate(POLICE.get(ch, [])):
            for i, b in enumerate(ligne):
                if b == "1":
                    for dy in range(k):
                        for dx in range(k):
                            point(x0 + n * avance + i * k + dx, y0 + j * k + dy, (0, 0, 0))
    for y in range(h):
        for x in range(l):
            if (x - 150) ** 2 + (y - 200) ** 2 <= 55 ** 2:
                point(x, y, (220, 30, 30))
            if 280 <= x < 390 and 145 <= y < 255:
                point(x, y, (30, 60, 220))
    brut = b"".join(b"\x00" + bytes(pix[y * l * 3:(y + 1) * l * 3]) for y in range(h))

    def bloc(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + bloc(b"IHDR", struct.pack(">IIBBBBB", l, h, 8, 2, 0, 0, 0))
           + bloc(b"IDAT", zlib.compress(brut, 9)) + bloc(b"IEND", b""))
    chemin.write_bytes(png)
    return {"fichier": str(chemin.relative_to(ICI)), "sha256": hashlib.sha256(png).hexdigest(), "taille": [l, h],
            "texte_attendu": TEXTE_IMAGE, "contenu": "fond blanc ; « LUMEN 2026 » en noir en haut ; disque rouge à "
                                                     "gauche ; carré bleu à droite"}


def image_b64() -> tuple[str, dict]:
    MESURES.mkdir(exist_ok=True)
    chemin = MESURES / "r0-image-test.png"
    infos = fabriquer_image(chemin)
    return base64.b64encode(chemin.read_bytes()).decode(), infos


# ---------- sorties brutes (lot T2)

def cas_bruts(pense: bool, niveaux: bool) -> list[dict]:
    """10 cas par famille. `pense` : Ollama accepte `think` ; `niveaux` : Qwen3.8, où Lumen envoie « medium »."""
    oui = "medium" if niveaux else True
    a = {"role": "system", "content": CONSIGNE_AGENT}
    liste = [
        ("liste", "un appel de list_dir", [a, _u("Liste le contenu du dossier ~/Documents/projet.")], True, False),
        ("lire", "un appel de read_file (accents dans le chemin)",
         [a, _u("Lis le fichier ~/notes/idées.txt et dis-moi ce qu'il contient.")], True, oui),
        ("deux_appels", "deux appels dans le même tour",
         [a, _u("Liste en même temps les dossiers ~/Bureau et ~/Téléchargements.")], True, False),
        ("ecrire", "write_file : guillemets, accents, retours à la ligne dans les arguments",
         [a, _u("Crée le fichier ~/test/bonjour.py qui affiche « Bonjour, l'été ! » sur une ligne, puis \"fin\" "
                "entre guillemets doubles sur la suivante.")], True, oui),
        ("sans_outil", "outils proposés, aucun appel attendu",
         [a, _u("Quelle est la capitale de l'Australie ? Réponds en une phrase.")], True, False),
        ("commande", "run_command avec cwd, caractères spéciaux du shell",
         [a, _u('Dans ~/projet, exécute la commande ls -la | grep "\\.py$".')], True, oui),
        ("reprise", "réponse après le résultat d'un outil",
         [a, _u("Liste le contenu du dossier ~/Documents/projet."), _appel("list_dir", {"path": "~/Documents/projet"}),
          {"role": "tool", "content": LISTING, "tool_name": "list_dir"}], True, False),
        ("calcul", "sans outils, avec réflexion si possible",
         [_u("Combien font 17 × 23 ? Donne le résultat.")], False, oui),
        ("etapes", "plusieurs étapes (cd puis lecture)",
         [a, _u("Va dans le dossier ~/projet, puis lis son fichier README.md.")], True, oui),
        ("reflexion_max", "réflexion « true » (xhigh pour Qwen3.8) et deux lectures",
         [a, _u("Lis ~/a.txt et ~/b.txt, puis compare-les.")], True, True),
    ]
    return [{"id": i, "description": d, "messages": m, "outils": o, "think": (t if pense else None)}
            for i, d, m, o, t in liste]


def _jetons_bruts(logprobs: list[dict]) -> tuple[str, list[str]]:
    """Texte produit, reconstitué à partir des octets de chaque jeton (avant toute analyse par Ollama)."""
    octets, pieces = b"", []
    for lp in logprobs or []:
        b = bytes(lp.get("bytes") or [])
        octets += b
        pieces.append(lp.get("token") if lp.get("token") is not None else b.decode(errors="replace"))
    return octets.decode(errors="replace"), pieces


def relever_brut(nom: str, famille: str, info: dict, options: dict, config: str, reg: dict, debut: float) -> Path:
    pense = "thinking" in info["capacites"]
    sortie = {"famille": famille, "modele": nom, "date": datetime.now().isoformat(timespec="seconds"),
              "reglages": reg, "config": config, "options": {**options, **DETERMINISTE}, "num_predict": 1200,
              "methode": "1) _debug_render_only → « prompt », le prompt exact d'Ollama ; 2) /api/chat (stream false ; "
                         "logprobs quand Ollama les accepte, jamais avec des outils pour qwen35, gemma4, inkling) → "
                         "« ollama » : ce qu'Ollama en tire (content, thinking, tool_calls) ; 3) /api/generate raw "
                         "avec ce prompt et logprobs → « brut » : le texte complet produit par le modèle, octets de "
                         "chaque jeton, AVANT analyse (« brut_jetons » : les jetons). Paire du lot T2 : brut → ollama. "
                         "« coherent » : 2 et 3 ont produit autant de jetons et le texte analysé se retrouve dans "
                         "brut. Attention : les logprobs du chat (ollama.jetons) SAUTENT les jetons absorbés par "
                         "l'analyseur ; ce ne sont pas les jetons bruts.",
              "cas": []}
    chemin = MESURES / f"ollama-brut-{famille}.json"
    for cas in cas_bruts(pense, info["niveaux_reflexion"]):
        outils = OUTILS if cas["outils"] else None
        c = {k: cas[k] for k in ("id", "description", "messages", "think")}
        c["outils"] = [o["function"]["name"] for o in outils] if outils else None
        opts = {**options, **DETERMINISTE, "num_predict": 1200}
        try:
            c["prompt"] = rendre(nom, cas["messages"], options, cas["think"], outils)
            corps = {"model": nom, "messages": cas["messages"], "stream": False, "keep_alive": GARDER, "options": opts,
                     "logprobs": True}
            if cas["think"] is not None:
                corps["think"] = cas["think"]
            if outils:
                corps["tools"] = outils
            try:
                r = post("/api/chat", corps)
            except ErreurOllama as e:
                if "logprobs" not in str(e):
                    raise
                # gemma4 (et d'autres analyseurs intégrés) : « logprobs is not supported with tools + stream »
                c["chat_sans_logprobs"] = str(e)
                corps.pop("logprobs")
                r = post("/api/chat", corps)
            texte_chat, jetons_chat = _jetons_bruts(r.get("logprobs")) if r.get("logprobs") else (None, None)
            m = r.get("message") or {}
            c["ollama"] = {"content": m.get("content"), "thinking": m.get("thinking"),
                           "tool_calls": m.get("tool_calls"), "done_reason": r.get("done_reason"),
                           "eval_count": r.get("eval_count"), "prompt_eval_count": r.get("prompt_eval_count"),
                           "jetons": jetons_chat, "texte_des_jetons": texte_chat}
            corps_g = {"model": nom, "prompt": c["prompt"], "raw": True, "stream": False, "keep_alive": GARDER,
                       "options": opts, "logprobs": True}
            try:
                g = post("/api/generate", corps_g)
            except ErreurOllama as e:
                if "logprobs" not in str(e):
                    raise
                c["generate_sans_logprobs"] = str(e)
                corps_g.pop("logprobs")
                g = post("/api/generate", corps_g)
            if g.get("logprobs"):
                texte_brut, jetons_brut = _jetons_bruts(g.get("logprobs"))
            else:                                   # sans logprobs : la réponse brute telle qu'Ollama la rend
                texte_brut, jetons_brut = (g.get("thinking") or "") + (g.get("response") or ""), None
            c["brut"] = texte_brut
            c["brut_jetons"] = jetons_brut
            c["generate"] = {"response": g.get("response"), "thinking": g.get("thinking"),
                             "done_reason": g.get("done_reason"), "eval_count": g.get("eval_count")}
            # Les logprobs du chat sautent les jetons que l'analyseur d'Ollama absorbe (« thought\n » de Gemma 4, fin de
            # réflexion de Qwen3.8) : la cohérence se juge sur le nombre de jetons produits et sur le texte retrouvé
            bouts = [x for x in (m.get("content"), m.get("thinking")) if x and x.strip()]
            c["coherent"] = (g.get("eval_count") == r.get("eval_count")
                             and all(b.strip()[:200] in texte_brut for b in bouts))
            c["memes_jetons_que_le_chat"] = (jetons_brut == jetons_chat) if jetons_chat is not None else None
        except (OSError, ValueError, KeyError, ErreurOllama) as e:
            c["erreur"] = f"{type(e).__name__} : {e}"
        sortie["cas"].append(c)
        print(f"      brut {famille}/{cas['id']:13s} {('cohérent' if c.get('coherent') else 'ÉCART ou erreur'):16s} "
              f"{len(c.get('brut_jetons') or [])} jetons {c.get('erreur', '')}", flush=True)
        chemin.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    sortie["duree_s"] = round(time.time() - debut, 1)
    chemin.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    return chemin


def relever_brut_seul(nom: str) -> Path:
    """Les 10 sorties brutes d'un modèle, seules (chargé avec les réglages « gpu », puis déchargé)."""
    print(f"== {nom} : sorties brutes", flush=True)
    attendre_libre()
    info = infos_modele(nom)
    famille = FAMILLE.get(info["architecture"], info["architecture"])
    # Tête MTP : le réglage de Lumen, et la même sortie en mode déterministe (vérifié sur les textes), en ≈ 2 fois moins
    config = "gpu_mtp" if info["tete_mtp"] else "gpu"
    options = options_chargement(info, config)
    try:
        charger(nom, options)
        return relever_brut(nom, famille, info, options, config, reglages(), time.time())
    finally:
        decharger(nom)


# ---------- jetons (lot T1) : outils/reference_jetons.py sur le llama-server déjà chargé

def lancer_reference_jetons(nom: str, url: str) -> dict:
    """reference_jetons.py --serveur URL (pas « auto » : sa requête de chargement, sans num_ctx ni num_batch,
    ferait recharger le modèle). Il décharge le modèle à la fin."""
    script = ICI / "outils" / "reference_jetons.py"
    if not script.exists():
        return {"erreur": "outils/reference_jetons.py absent"}
    p = subprocess.run([str(PYTHON_MOTEUR), str(script), "--modele", nom, "--serveur", url], cwd=ICI,
                       capture_output=True, text=True, timeout=3600)
    fichier = re.findall(r"(jetons-\S+\.json)", p.stdout)
    return {"code_retour": p.returncode, "fichier": fichier[-1] if fichier else None, "serveur": url,
            "sortie": (p.stdout + p.stderr)[-1500:]}


# ---------- un modèle

def slug(nom: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", nom).strip("_")


def configs_de(nom: str, info: dict) -> list[str]:
    c = ["gpu"]
    if info["architecture"] in AVEC_MTP:
        c.append("gpu_mtp")
    if nom in PROCESSEUR:
        c.append("cpu")
        if info["architecture"] in AVEC_MTP:
            c.append("cpu_mtp")
    return c


def _resume(mesures: dict) -> dict:
    h, lo, s = mesures.get("histoire") or {}, mesures.get("long") or {}, mesures.get("suite") or {}
    return {"generation_par_s": h.get("generation_par_s"), "generation_jetons": h.get("jetons_sortie"),
            "lecture_par_s": lo.get("lecture_par_s"), "lecture_jetons": lo.get("jetons_lus"),
            "long_premier_mot_s": lo.get("premier_mot_s"),
            "reprise_jetons_lus": s.get("jetons_lus"), "reprise_jetons_reutilises": s.get("jetons_reutilises"),
            "reprise_premier_mot_s": s.get("premier_mot_s")}


def relever_modele(nom: str, a) -> Path:
    print(f"== {nom}", flush=True)
    attendre_libre()
    debut = time.time()
    info = infos_modele(nom)
    reg = reglages()
    famille = FAMILLE.get(info["architecture"], info["architecture"])
    think = False if "thinking" in info["capacites"] else None
    MESURES.mkdir(exist_ok=True)
    if a.fichier:                                   # compléter un relevé déjà fait (par exemple : processeur en dernier)
        chemin = Path(a.fichier)
        d = json.loads(chemin.read_text(encoding="utf-8"))
        if d.get("modele") != nom:
            raise SystemExit(f"{chemin.name} est le relevé de {d.get('modele')}, pas de {nom}")
        debut -= d.get("duree_s") or 0
        d.setdefault("reglages_complements", []).append(reg)
    else:
        chemin = MESURES / f"ollama-{slug(nom)}-{datetime.now():%Y%m%d-%H%M%S}.json"
        d = {"nom": f"ollama-{slug(nom)}", "modele": nom, "famille": famille, **info,
             "date": datetime.now().isoformat(timespec="seconds"), "reglages": reg,
             "deterministe": {"options": DETERMINISTE, "think": think, "config": "gpu", "logprobs_gardes": N_LOGPROBS},
             "tests": [], "configs": {}}

    def sauver():
        d["duree_s"] = round(time.time() - debut, 1)
        chemin.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    sauver()
    textes_ref: dict[str, str] = {t["id"]: t.get("texte", "") for t in d["tests"] if t["id"] in ("court", "histoire",
                                                                                                    "code")}
    for config in configs_de(nom, info):
        if a.configs and config not in a.configs:
            continue
        print(f"   [{config}]", flush=True)
        attendre_libre()
        if config.startswith("cpu"):
            attendre_processeur_libre()
        options = options_chargement(info, config)
        cfg = d["configs"][config] = {"mesures": {}}
        try:
            cfg["chargement"] = charger(nom, options)
            f = cfg["chargement"].get("fichiers") or {}
            if not d.get("gguf"):
                d["gguf"], d["projecteur"] = f.get("modele"), f.get("projecteur")
            url = serveur_de(f.get("modele"))
            if "coupe_long" not in d:
                d["coupe_long"] = couper_long(nom, url, options, think)
            n = d["coupe_long"]["caracteres"]
            M = cfg["mesures"]

            def mesurer(ident, maxi, messages=None, logprobs=False):
                r = _essai(discuter, nom, messages or _test(ident)["messages"], options, maxi, ident=ident,
                           think=think, logprobs=logprobs)
                print(f"      {ident:9s} prompt {r.get('jetons_prompt')!s:>5} (repris {r.get('jetons_reutilises')!s:>5})"
                      f" | lecture {r.get('lecture_par_s')!s:>7} j/s | écriture {r.get('generation_par_s')!s:>6} j/s"
                      f" | 1er mot {r.get('premier_mot_s')!s:>6} s {r.get('erreur', '')}", flush=True)
                return r
            if config == "gpu":
                for ident in ("court", "histoire", "code"):
                    r = mesurer(ident, _test(ident)["max"], logprobs=True)
                    d["tests"].append(r)
                    textes_ref[ident] = r.get("texte", "")
                    sauver()
                M["histoire"] = mesurer("histoire", _test("histoire")["max"])
                M["long"] = mesurer("long", _test("long")["max"], messages_long("long", n), logprobs=True)
                M["suite"] = mesurer("suite", _test("suite")["max"], messages_long("suite", n), logprobs=True)
                for ident in ("long", "suite"):
                    d["tests"].append({**M[ident], "messages": messages_long(ident, n)})
                sauver()
                if "tools" in info["capacites"] or a.forcer_outils:
                    d["outil"] = relever_outil(nom, options, think)
                else:
                    d["outil"] = {"non_pris_en_charge": "Ollama ne déclare pas la capacité « tools » pour ce modèle",
                                  "essai": _essai(discuter, nom, [{"role": "system", "content": CONSIGNE_AGENT},
                                                                  _u("Liste le contenu du dossier ~/Documents/projet.")],
                                                  options, 200, ident="outil", think=think, outils=OUTILS)}
                sauver()
                if "vision" in info["capacites"]:
                    d["image"] = relever_image(nom, options, think)
                    sauver()
                if a.brut and BRUT.get(famille) == nom:
                    d["brut"] = str(relever_brut(nom, famille, info, options, config, reg, time.time()).name)
                    sauver()
                if a.jetons:
                    d["jetons"] = lancer_reference_jetons(nom, url)
                    print(f"      jetons (T1) : {d['jetons'].get('fichier')} (code {d['jetons'].get('code_retour')})",
                          flush=True)
                    sauver()
            else:
                cpu = config.startswith("cpu")
                if not cpu:
                    for ident in ("court", "code"):
                        M[ident] = mesurer(ident, _test(ident)["max"])
                M["histoire"] = mesurer("histoire", 200 if cpu else _test("histoire")["max"])
                M["long"] = mesurer("long", 64 if cpu else _test("long")["max"], messages_long("long", n))
                M["suite"] = mesurer("suite", 64 if cpu else _test("suite")["max"], messages_long("suite", n))
                if not cpu and textes_ref:
                    cfg["textes_identiques_au_mode_deterministe"] = {
                        i: (M[i].get("texte") == textes_ref[i]) for i in ("court", "histoire", "code") if i in M}
            cfg["resume"] = _resume(M)
        except (OSError, ValueError, KeyError, ErreurOllama) as e:
            cfg["erreur"] = f"{type(e).__name__} : {e}"
            print(f"      ERREUR {cfg['erreur']}", flush=True)
        finally:
            decharger(nom)
            sauver()
    d["resume"] = {c: v.get("resume") for c, v in d["configs"].items()}
    if d.get("gguf"):
        d["rejouer"] = (f".venv/bin/python outils/verifier.py --modele {d['gguf']} --reference "
                        f"mesures/{chemin.name}   (et : outils/banc.py --comparer mesures/{chemin.name} <mesure>)")
    sauver()
    print(f"   → {chemin.name} ({d['duree_s']:.0f} s)", flush=True)
    return chemin


def relever_outil(nom: str, options: dict, think) -> dict:
    """Un appel d'outil (list_dir), puis le tour suivant avec le résultat de l'outil (reprise)."""
    messages = [{"role": "system", "content": CONSIGNE_AGENT}, _u("Liste le contenu du dossier ~/Documents/projet.")]
    appel = _essai(discuter, nom, messages, options, 512, ident="outil", think=think, outils=OUTILS)
    sortie = {"messages": messages, "outils": [o["function"]["name"] for o in OUTILS], "appel": appel}
    appels = appel.get("appels_outils") or []
    if "erreur" in appel:
        return sortie
    suite = messages + [{"role": "assistant", "content": appel.get("texte", ""),
                         "tool_calls": appels or _appel("list_dir", {"path": "~/Documents/projet"})["tool_calls"]},
                        {"role": "tool", "content": LISTING, "tool_name": "list_dir"}]
    sortie["appel_synthetique"] = not appels
    sortie["reprise_messages"] = suite
    sortie["reprise"] = _essai(discuter, nom, suite, options, 300, ident="outil_reprise", think=think, outils=OUTILS)
    a, r = sortie["appel"], sortie["reprise"]
    print(f"      outil     appels {[c.get('function', {}).get('name') for c in appels]} | reprise : prompt "
          f"{r.get('jetons_prompt')} (repris {r.get('jetons_reutilises')}) {r.get('erreur', '')}", flush=True)
    return sortie


def relever_image(nom: str, options: dict, think) -> dict:
    b64, infos = image_b64()
    lecture = _essai(discuter, nom, [_u(Q_IMAGE["lecture"])], options, 64, ident="image_texte", think=think,
                     images=[b64])
    description = _essai(discuter, nom, [_u(Q_IMAGE["description"])], options, 160, ident="image_description",
                         think=think, images=[b64])
    print(f"      image     texte {lecture.get('texte', '')[:40]!r} {lecture.get('erreur', '')}", flush=True)
    return {**infos, "questions": Q_IMAGE, "lecture": lecture, "description": description,
            "texte_exact": TEXTE_IMAGE in (lecture.get("texte") or "")}


def dernier_releve(nom: str) -> Path:
    fichiers = sorted(MESURES.glob(f"ollama-{slug(nom)}-2*.json"))
    if not fichiers:
        raise SystemExit(f"aucun relevé pour {nom}")
    return fichiers[-1]


def relever_rendus(nom: str, a) -> Path:
    """Ajoute au relevé le prompt exact qu'Ollama a envoyé au modèle pour chaque test (rien n'est généré), pour que
    nos gabarits s'y comparent. Pour un modèle sans la capacité « thinking », essaie aussi think: false."""
    chemin = Path(a.fichier) if a.fichier else dernier_releve(nom)
    d = json.loads(chemin.read_text(encoding="utf-8"))
    print(f"== {nom} : prompts rendus → {chemin.name}", flush=True)
    attendre_libre()
    info = infos_modele(nom)
    think = (d.get("deterministe") or {}).get("think")
    options = options_chargement(info, "gpu")
    try:
        charger(nom, options)
        n = d["coupe_long"]["caracteres"]
        rendus = {i: rendre(nom, _test(i)["messages"], options, think) for i in ("court", "histoire", "code")}
        rendus.update({i: rendre(nom, messages_long(i, n), options, think) for i in ("long", "suite")})
        outil = d.get("outil") or {}
        if outil.get("messages") and "tools" in info["capacites"]:
            rendus["outil"] = rendre(nom, outil["messages"], options, think, OUTILS)
            if outil.get("reprise_messages"):
                rendus["outil_reprise"] = rendre(nom, outil["reprise_messages"], options, think, OUTILS)
        if "image" in d:
            b64, _ = image_b64()
            for cle in ("lecture", "description"):
                rendus[f"image_{cle}"] = rendre(nom, [{**_u(Q_IMAGE[cle]), "images": [b64]}], options, think)
        d["prompts_rendus"] = rendus
        identiques = {}
        for t in d["tests"]:
            t["prompt_rendu"] = rendus.get(t["id"])
            # Les logprobs du chat sautent les jetons absorbés par l'analyseur d'Ollama (« thought\n » de Gemma 4) :
            # verifier.py compare position par position, il lui faut le fil exact. On le relève en raw sur ce prompt.
            g = post("/api/generate", {"model": nom, "prompt": t["prompt_rendu"], "raw": True, "stream": False,
                                       "keep_alive": GARDER, "logprobs": True, "top_logprobs": 5,
                                       "options": {**options, **DETERMINISTE, "num_predict": N_LOGPROBS}})
            brut = [{"jeton": lp.get("token"), "logprob": lp.get("logprob"), "octets": lp.get("bytes"),
                     "top": [(x.get("token"), x.get("logprob")) for x in lp.get("top_logprobs") or []]}
                    for lp in (g.get("logprobs") or [])[:N_LOGPROBS]]
            if "logprobs_chat" not in t:
                t["logprobs_chat"] = t.get("logprobs") or []
            t["logprobs"] = brut
            t["logprobs_source"] = ("/api/generate raw sur prompt_rendu (fil exact des jetons) ; logprobs_chat : "
                                    "/api/chat, qui saute les jetons absorbés par l'analyseur")
            t["texte_brut_debut"] = _jetons_bruts(g.get("logprobs"))[0]
            chat = [x["jeton"] for x in t["logprobs_chat"]]
            identiques[t["id"]] = [x["jeton"] for x in brut] == chat[:len(brut)]
        d["logprobs_raw_identiques_au_chat"] = identiques
        print(f"   logprobs raw = chat : {identiques}", flush=True)
        if "image" in d and not (d["image"]["lecture"].get("texte") or "").strip():
            # Modèle qui réfléchit de lui-même (Gemma 4) : la réflexion a mangé les 64 jetons, on relit plus loin
            b64, _ = image_b64()
            for cle in ("lecture", "description"):
                r = _essai(discuter, nom, [_u(Q_IMAGE[cle])], options, 1500, ident=f"image_{cle}_complete",
                           think=think, images=[b64])
                d["image"][f"{cle}_complete"] = r
                print(f"   image ({cle}, 1 500 jetons) : {(r.get('texte') or '')[:60]!r} {r.get('erreur', '')}",
                      flush=True)
            d["image"]["texte_exact_complet"] = TEXTE_IMAGE in (d["image"]["lecture_complete"].get("texte") or "")
        if think is None:
            essai = _essai(discuter, nom, _test("court")["messages"], options, 64, ident="court", think=False)
            d["essai_think_false"] = {
                "accepte": "erreur" not in essai, "erreur": essai.get("erreur"),
                "prompt_rendu": _essai(lambda: {"p": rendre(nom, _test("court")["messages"], options, False)}).get("p"),
                "meme_prompt": None, "reflexion": essai.get("reflexion"), "texte": essai.get("texte"),
                "change_la_reponse": None}
            e = d["essai_think_false"]
            e["meme_prompt"] = e["prompt_rendu"] == rendus["court"]
            ref = next((t for t in d["tests"] if t["id"] == "court"), {})
            e["change_la_reponse"] = (e["reflexion"] or "") + (e["texte"] or "") != \
                ((ref.get("reflexion") or "") + (ref.get("texte") or ""))[:len((e["reflexion"] or "") + (e["texte"] or ""))]
            print(f"   think false : accepté {e['accepte']}, même prompt {e['meme_prompt']}, réponse changée "
                  f"{e['change_la_reponse']}", flush=True)
        print(f"   {len(rendus)} prompts rendus", flush=True)
    except (OSError, ValueError, KeyError, ErreurOllama) as e:
        d["erreur_rendus"] = f"{type(e).__name__} : {e}"
        print(f"   ERREUR {d['erreur_rendus']}", flush=True)
    finally:
        decharger(nom)
        chemin.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return chemin


def logprobs_raw(nom: str, prompt: str, options: dict) -> tuple[list[dict], str]:
    """Le fil exact des N_LOGPROBS premiers jetons (5 meilleurs chacun) : /api/generate raw sur le prompt rendu."""
    g = post("/api/generate", {"model": nom, "prompt": prompt, "raw": True, "stream": False, "keep_alive": GARDER,
                               "logprobs": True, "top_logprobs": 5,
                               "options": {**options, **DETERMINISTE, "num_predict": N_LOGPROBS}})
    brut = [{"jeton": lp.get("token"), "logprob": lp.get("logprob"), "octets": lp.get("bytes"),
             "top": [(x.get("token"), x.get("logprob")) for x in lp.get("top_logprobs") or []]}
            for lp in (g.get("logprobs") or [])[:N_LOGPROBS]]
    return brut, _jetons_bruts(g.get("logprobs"))[0]


def refaire_sans_reflexion(nom: str, a) -> Path:
    """Modèle qui réfléchit de lui-même sans déclarer la capacité « thinking » (Gemma 4, Inkling) mais pour qui Ollama
    accepte think: false (prompt changé, réponse sans réflexion) : les tests déterministes sont refaits sans
    réflexion, comme le veut R0. Les premiers relevés restent dans « tests_reflexion_spontanee »."""
    chemin = Path(a.fichier) if a.fichier else dernier_releve(nom)
    d = json.loads(chemin.read_text(encoding="utf-8"))
    print(f"== {nom} : tests sans réflexion → {chemin.name}", flush=True)
    attendre_libre()
    info = infos_modele(nom)
    options = options_chargement(info, "gpu")
    try:
        charger(nom, options)
        n = d["coupe_long"]["caracteres"]
        if "tests_reflexion_spontanee" not in d:
            d["tests_reflexion_spontanee"] = d["tests"]
        tests = []
        for ident in ("court", "histoire", "code", "long", "suite"):
            messages = messages_long(ident, n) if ident in ("long", "suite") else _test(ident)["messages"]
            r = _essai(discuter, nom, messages, options, _test(ident)["max"], ident=ident, think=False, logprobs=True)
            if ident in ("long", "suite"):
                r["messages"] = messages
            r["prompt_rendu"] = rendre(nom, messages, options, False)
            r["logprobs_chat"] = r.get("logprobs") or []
            r["logprobs"], r["texte_brut_debut"] = logprobs_raw(nom, r["prompt_rendu"], options)
            r["logprobs_source"] = ("/api/generate raw sur prompt_rendu (fil exact des jetons) ; logprobs_chat : "
                                    "/api/chat, qui saute les jetons absorbés par l'analyseur")
            tests.append(r)
            print(f"      {ident:9s} think false : {r.get('jetons_sortie')} jetons, réflexion {len(r.get('reflexion') or '')}"
                  f" car. | texte {(r.get('texte') or '')[:50]!r} {r.get('erreur', '')}", flush=True)
        d["tests"] = tests
        d["deterministe"]["think"] = False
        d["deterministe"]["note"] = ("think: false accepté par Ollama (prompt changé) bien que la capacité « thinking » "
                                     "ne soit pas déclarée ; sans lui, le modèle réfléchit de lui-même "
                                     "(voir tests_reflexion_spontanee et essai_think_false)")
        d.setdefault("prompts_rendus", {}).update({t["id"]: t["prompt_rendu"] for t in tests})
        if "image" in d:
            b64, _ = image_b64()
            d["image"]["sans_reflexion"] = {
                cle: _essai(discuter, nom, [_u(Q_IMAGE[cle])], options, 64 if cle == "lecture" else 160,
                            ident=f"image_{cle}", think=False, images=[b64]) for cle in ("lecture", "description")}
            lu = d["image"]["sans_reflexion"]["lecture"].get("texte") or ""
            d["image"]["texte_exact_sans_reflexion"] = TEXTE_IMAGE in lu
            print(f"      image think false : {lu[:50]!r}", flush=True)
    except (OSError, ValueError, KeyError, ErreurOllama) as e:
        d["erreur_sans_reflexion"] = f"{type(e).__name__} : {e}"
        print(f"   ERREUR {d['erreur_sans_reflexion']}", flush=True)
    finally:
        decharger(nom)
        chemin.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return chemin


# ---------- embeddings (lot E1)

PHRASES = [
    "Bonjour, je m'appelle Lumen et j'aime les chats.",
    "Le chat dort sur le canapé du salon.",
    "Un félin se repose sur le sofa.",
    "La bourse de Paris a clôturé en hausse de 1,2 % aujourd'hui.",
    "The quick brown fox jumps over the lazy dog.",
    "A fast auburn fox leaps above a sleepy hound.",
    "def palindrome(s):\n    s = ''.join(c for c in s.lower() if c.isalnum())\n    return s == s[::-1]",
    "SELECT nom, COUNT(*) FROM modeles GROUP BY nom ORDER BY 2 DESC;",
    "search_query: comment installer un modèle d'IA en local ?",
    "search_document: Lumen fait tourner des modèles d'IA sur votre ordinateur, sans connexion à Internet.",
    "search_query: what is the capital of Australia?",
    "search_document: Canberra is the capital city of Australia.",
    "search_document: Sydney is the largest city in Australia.",
    "classification: Ce film était absolument génial, je le recommande !",
    "clustering: recette de la tarte aux pommes",
    "中文测试：你好，世界！今天天气很好。",
    "🌧️ Il pleut 😀 et 👍🏽 bravo !",
    "1 12 123 1234 12345 3.14159 6.022e23",
    "a",
    ("Dans un petit village au bord de la mer vivait un robot nommé Lumen. Chaque matin, il arrosait les tomates, "
     "taillait les rosiers et comptait les abeilles. ") * 12,
]


def _cosinus(u: list[float], v: list[float]) -> float:
    uv = sum(x * y for x, y in zip(u, v))
    nu, nv = sum(x * x for x in u) ** 0.5, sum(y * y for y in v) ** 0.5
    return uv / (nu * nv) if nu and nv else float("nan")


def relever_embeddings(a) -> Path:
    nom = EMBEDDING
    print(f"== {nom}", flush=True)
    attendre_libre()
    debut = time.time()
    d = {"nom": f"ollama-{slug(nom)}", "modele": nom, **infos_modele(nom),
         "date": datetime.now().isoformat(timespec="seconds"), "reglages": reglages(),
         "methode": "/api/embed, une phrase par requête (options par défaut, truncate vrai), puis les 20 en un seul "
                    "lot pour vérifier que le lot ne change rien. Vecteurs normalisés (norme 1) par Ollama."}
    chemin = MESURES / f"ollama-{slug(nom)}-{datetime.now():%Y%m%d-%H%M%S}.json"
    try:
        t0 = time.perf_counter()
        r = post("/api/embed", {"model": nom, "input": ["chargement"], "keep_alive": GARDER})
        d["chargement"] = {"load_duration_s": _ns(r.get("load_duration")), "duree_s": round(time.perf_counter() - t0, 2),
                           "llama_server": [s["ligne"] for s in serveurs_ollama()]}
        f = serveurs_ollama()
        d["gguf"] = f[0]["modele"] if f else None
        vecteurs = []
        for p in PHRASES:
            r = post("/api/embed", {"model": nom, "input": [p], "keep_alive": GARDER})
            vecteurs.append({"phrase": p, "jetons": r.get("prompt_eval_count"), "dimension": len(r["embeddings"][0]),
                             "vecteur": r["embeddings"][0]})
        t0 = time.perf_counter()
        lot = post("/api/embed", {"model": nom, "input": PHRASES, "keep_alive": GARDER})
        d["lot"] = {"duree_s": round(time.perf_counter() - t0, 3), "jetons": lot.get("prompt_eval_count"),
                    "cosinus_min_lot_contre_seul": round(min(_cosinus(v["vecteur"], w)
                                                             for v, w in zip(vecteurs, lot["embeddings"])), 7)}
        d["vecteurs"] = vecteurs
        d["cosinus_exemples"] = {
            "chat / félin": round(_cosinus(vecteurs[1]["vecteur"], vecteurs[2]["vecteur"]), 5),
            "chat / bourse": round(_cosinus(vecteurs[1]["vecteur"], vecteurs[3]["vecteur"]), 5),
            "question Australie / Canberra": round(_cosinus(vecteurs[10]["vecteur"], vecteurs[11]["vecteur"]), 5),
            "question Australie / Sydney": round(_cosinus(vecteurs[10]["vecteur"], vecteurs[12]["vecteur"]), 5),
        }
        print(f"   {len(vecteurs)} vecteurs de dimension {vecteurs[0]['dimension']} ; lot/seul cosinus min "
              f"{d['lot']['cosinus_min_lot_contre_seul']}", flush=True)
        if a.jetons:
            url = serveur_de(d["gguf"])
            d["jetons"] = lancer_reference_jetons(nom, url) if url else {"erreur": "llama-server introuvable"}
            print(f"   jetons (T1) : {d['jetons'].get('fichier')} (code {d['jetons'].get('code_retour')})", flush=True)
    except (OSError, ValueError, KeyError, ErreurOllama) as e:
        d["erreur"] = f"{type(e).__name__} : {e}"
        print(f"   ERREUR {d['erreur']}", flush=True)
    finally:
        decharger(nom, embed=True)
        d["duree_s"] = round(time.time() - debut, 1)
        chemin.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"   → {chemin.name} ({d['duree_s']:.0f} s)", flush=True)
    return chemin


# ---------- fin du lot

def _erreurs(objet, chemin="") -> list[str]:
    if isinstance(objet, dict):
        out = [f"{chemin} : {objet['erreur']}"] if isinstance(objet.get("erreur"), str) else []
        for k, v in objet.items():
            if k != "erreur":
                out += _erreurs(v, f"{chemin}/{k}" if chemin else k)
        return out
    if isinstance(objet, list):
        return [e for i, v in enumerate(objet) for e in _erreurs(v, f"{chemin}[{i}]")]
    return []


def fini(depuis: str) -> Path:
    seuil = datetime.fromisoformat(depuis).timestamp()
    fichiers = sorted(p for motif in ("ollama-*.json", "jetons-*.json", "r0-image-test.png")
                      for p in MESURES.glob(motif) if p.stat().st_mtime >= seuil)
    erreurs, resume = {}, {}
    for p in fichiers:
        if p.suffix != ".json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        e = _erreurs(d)
        if e:
            erreurs[p.name] = e
        if p.name.startswith("ollama-") and "resume" in d:
            resume[d["modele"]] = d["resume"]
    sortie = {"lot": "R0", "date": datetime.now().isoformat(timespec="seconds"), "debut": depuis,
              "duree_s": round(time.time() - seuil), "fichiers": [p.name for p in fichiers],
              "ollama_ps_vide": not ollama_ps(), "erreurs_et_manques": erreurs, "vitesses": resume,
              "reglages": reglages()}
    chemin = MESURES / "R0-fini.json"
    chemin.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {chemin} ({len(fichiers)} fichiers, ollama ps vide : {sortie['ollama_ps_vide']})")
    return chemin


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lister", action="store_true", help="modèles, capacités et réglages prévus")
    p.add_argument("--modele", action="append", default=[], help="nom Ollama (répétable)")
    p.add_argument("--tous", action="store_true", help="les 9 modèles de discussion, l'un après l'autre")
    p.add_argument("--embeddings", action="store_true", help="nomic-embed-text : vecteurs de 20 phrases")
    p.add_argument("--configs", nargs="*", help="seulement ces réglages (gpu, gpu_mtp, cpu, cpu_mtp)")
    p.add_argument("--fichier", help="compléter ce relevé (un seul --modele) au lieu d'en créer un nouveau")
    p.add_argument("--brut-seul", action="store_true", help="seulement les 10 sorties brutes (T2) de ce modèle")
    p.add_argument("--sans-reflexion", action="store_true",
                   help="refaire les tests déterministes avec think: false (modèle qui réfléchit de lui-même)")
    p.add_argument("--rendus", action="store_true",
                   help="ajouter au dernier relevé les prompts exacts rendus par Ollama (et l'essai de think false)")
    p.add_argument("--sans-brut", dest="brut", action="store_false", help="sans les sorties brutes (T2)")
    p.add_argument("--sans-jetons", dest="jetons", action="store_false", help="sans reference_jetons.py (T1)")
    p.add_argument("--forcer-outils", action="store_true", help="essayer les outils même sans la capacité « tools »")
    p.add_argument("--fini", action="store_true", help="écrit mesures/R0-fini.json")
    p.add_argument("--depuis", help="pour --fini : début du lot (ISO), fichiers modifiés depuis")
    a = p.parse_args()
    if a.fini:
        fini(a.depuis or datetime.now().strftime("%Y-%m-%dT00:00"))
        return
    if a.lister:
        for nom in MODELES + [EMBEDDING]:
            info = infos_modele(nom)
            print(f"{nom:85s} {info['architecture']:14s} {','.join(info['capacites']):38s} "
                  f"{configs_de(nom, info) if nom != EMBEDDING else ['embed']}")
        return
    choisis = MODELES if a.tous else a.modele
    for nom in choisis:
        if a.rendus:
            relever_rendus(nom, a)
        elif a.brut_seul:
            relever_brut_seul(nom)
        elif a.sans_reflexion:
            refaire_sans_reflexion(nom, a)
        else:
            relever_modele(nom, a)
    if a.embeddings:
        relever_embeddings(a)
    if not choisis and not a.embeddings:
        p.print_help()


if __name__ == "__main__":
    main()
