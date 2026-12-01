# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Références llama.cpp pour les modèles que l'utilisateur n'a PAS dans Ollama (lot A4 de docs/multiplateforme.md :
qwen3, qwen3moe, gemma3…), au format des références R0 d'Ollama : outils/verifier_r0.py --reference les relit tels
quels. Outil de test seulement, jamais livré (comme lancer.sh).

Le llama-server fourni avec Ollama (Homebrew : /opt/homebrew/Cellar/ollama/<version>/libexec/lib/ollama/llama-server ;
LUMEN_LLAMA_SERVER ou --serveur-binaire pour un autre) est lancé DIRECTEMENT sur le fichier GGUF : rien n'est copié
dans Ollama, rien n'est téléchargé, rien n'est écrit dans ~/.ollama. Sur le processeur par défaut (--device none,
-ngl 0, sous nice -n 19) ; sur la puce graphique seulement avec --puce (créneau du coordinateur : refusé tant que
~/.lumen/moteur/creneau-puce.verrou existe, posé pendant la mesure puis retiré).

  nice -n 19 .venv/bin/python outils/reference_llamacpp.py --gguf ~/modeles-test/Qwen3-0.6B-Q8_0.gguf
  … --nom qwen3:0.6b-q8_0          nom du modèle dans le fichier de sortie (défaut : nom du fichier)
  … --kv q8_0                      type du cache KV (défaut f16) ; repris par verifier_r0.py comme celui d'Ollama
  … --puce                         sur la puce graphique (config « gpu ») ; sinon config « cpu »
  … --completer mesures/llamacpp-….json   ajoute la config de ce lancement (vitesses) à un relevé existant, sans
                                   toucher à ses tests (relevé processeur, puis vitesse sur la puce dans un créneau)
  … --creneau-tenu                 le verrou de la puce est déjà posé par nous (texte « lot A4 ») pour toute une
                                   série (référence puis notre moteur) : l'outil ne le pose ni ne le retire
  … --a-blanc                      essai complet sans téléchargement : une miniature qwen3 (tests/fabrique.py, poids
                                   F32), relevée par llama-server sur le processeur, puis rejouée par verifier_r0.py
                                   sur numpy et ggml-cpu ; rien n'est écrit dans mesures/

Pour chaque test de outils/banc.py (« court », « histoire », « code » : 64 mots ; « long » : document coupé à ≈ 2 300
jetons, 64 mots) :
  1. prompt rendu par le gabarit du modèle : POST /apply-template de llama-server (son moteur jinja), sans réflexion
     (enable_thinking faux, comme R0) ; repli : notre gabarit.py ;
  2. jetons du prompt par POST /tokenize (avec le BOS du modèle, sauf si le prompt rendu commence déjà par lui) ;
     le prompt est ENVOYÉ en jetons, pour que /completion n'ajoute pas un second BOS ;
  3. POST /completion en mode brut : température 0 (le mot le plus probable), graine 42, pas de cache de prompt,
     n_probs 5 et post_sampling_probs faux : la log-probabilité de chaque mot et des 5 meilleurs, avant échantillonnage ;
  4. vitesses de lecture et de génération (timings de llama-server, après un échauffement).
Sortie : mesures/llamacpp-<modèle>-<date>.json (ou --sortie), les champs que verifier_r0.py lit :
  modele, famille, architecture, reglages.OLLAMA_KV_CACHE_TYPE (le type du cache KV), configs.<cpu|gpu>.chargement
  .fichiers.modele (le GGUF), configs.<cpu|gpu>.resume (lecture_par_s, generation_par_s), tests[] : id, prompt_rendu,
  jetons_prompt, logprobs [{jeton, logprob, octets, top: [[texte, logprob]…]}], texte ; et en plus : ids_prompt et
  ids_produits (les jetons de llama.cpp : notre tokeniseur se compare à eux), version et ligne de commande du
  llama-server. Un jeton qui laisse un caractère UTF-8 coupé n'a pas de probabilités chez llama-server : il est gardé
  à sa place avec logprob None et retenu True (voir logprobs_r0), et verifier_r0.py le compare par ses octets.
Vérification ensuite :
  nice -n 19 .venv/bin/python outils/verifier_r0.py --reference mesures/llamacpp-….json --backend ggml-cpu
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI / "outils"))

from banc import TESTS  # noqa: E402

MESURES = ICI / "mesures"
VERROU = Path("~/.lumen/moteur/creneau-puce.verrou").expanduser()
GRAINE = 42
N_PROBS = 5
MOTS = 64                    # mots relevés par test (verifier_r0.py en compare 32)
CIBLE_LONG = 2300            # jetons du prompt « long » (comme R0 et outils/profil.py)
CONTEXTE = 8192
TESTS_R0 = ("court", "histoire", "code", "long")
# Emplacements connus du llama-server livré avec Ollama, du plus probable au moins probable
EMPLACEMENTS = (
    "/opt/homebrew/Cellar/ollama/*/libexec/lib/ollama/llama-server",       # Homebrew, Mac à puce Apple
    "/usr/local/Cellar/ollama/*/libexec/lib/ollama/llama-server",          # Homebrew, Mac Intel
    "/Applications/Ollama.app/Contents/Resources/llama-server",            # application Ollama pour Mac
    "/Applications/Ollama.app/Contents/Resources/lib/ollama/llama-server",
    "/usr/local/lib/ollama/llama-server", "/usr/lib/ollama/llama-server",  # Linux (script d'installation d'Ollama)
    str(Path(os.environ.get("LOCALAPPDATA", "~")).expanduser() / "Programs/Ollama/lib/ollama/llama-server.exe"),
)


class ErreurServeur(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# Le binaire

def _cle_version(chemin: str) -> tuple:
    """Tri des dossiers Cellar par numéro de version (0.40.18 après 0.40.9)."""
    m = re.search(r"/(\d+(?:\.\d+)*)/", chemin)
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def trouver_serveur(explicite: str | None = None) -> Path:
    """Le llama-server à lancer : --serveur-binaire, LUMEN_LLAMA_SERVER, sinon celui d'Ollama (version la plus récente)."""
    for candidat in (explicite, os.environ.get("LUMEN_LLAMA_SERVER")):
        if candidat:
            p = Path(candidat).expanduser()
            if not p.is_file():
                raise SystemExit(f"llama-server introuvable : {p}")
            return p
    for motif in EMPLACEMENTS:
        trouves = sorted(glob.glob(motif), key=_cle_version)
        if trouves:
            return Path(trouves[-1])
    raise SystemExit("llama-server introuvable (celui d'Ollama : …/libexec/lib/ollama/llama-server) ; donner "
                     "--serveur-binaire ou LUMEN_LLAMA_SERVER")


def version_serveur(binaire: Path) -> str:
    r = subprocess.run([str(binaire), "--version"], capture_output=True, text=True, timeout=30)
    lignes = [l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip().startswith(("version", "built"))]
    return " ; ".join(lignes) or "?"


def fils_par_defaut() -> int:
    """Comme F-ggml (LUMEN_GGML_FILS, sinon les cœurs performants) : mêmes fils pour comparer les vitesses."""
    try:
        from lumen_moteur.calcul.ggml.graphe import fils_par_defaut as fils
        return int(fils())
    except Exception:                                  # ggml absent : la moitié des processeurs
        return max(1, (os.cpu_count() or 2) // 2)


def commande(binaire: Path, gguf: Path, port: int, *, puce: bool, kv: str, fils: int, contexte: int,
             echauffement: bool = True) -> list[str]:
    """Ligne de commande du llama-server : un seul fil de requêtes, cache de prompt coupé par requête ;
    processeur : aucune puce (--device none, -ngl 0) ; puce : toutes les couches dessus. echauffement=False :
    --no-warmup (lot G1 : sur un modèle plus gros que la RAM, l'échauffement lit tous les experts par le mmap)."""
    c = [str(binaire), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", str(contexte), "-np", "1",
         "-t", str(fils), "--cache-type-k", kv, "--cache-type-v", kv, "--seed", str(GRAINE), "--no-webui"]
    c += ["-ngl", "999"] if puce else ["--device", "none", "-ngl", "0"]
    if kv != "f16":
        c += ["-fa", "on"]                             # cache V quantifié : llama.cpp exige l'attention flash
    if not echauffement:
        c += ["--no-warmup"]
    return c


def port_libre() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------------------------------------------
# HTTP

def post(url: str, corps: dict, delai: float = 1800) -> dict:
    req = urllib.request.Request(url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=delai) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ErreurServeur(f"{url} : HTTP {e.code} {e.read()[:300]!r}") from e


def get(url: str, delai: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=delai) as r:
        return json.loads(r.read())


class Serveur:
    """Un llama-server lancé pour un GGUF, arrêté à la sortie du bloc with (même en cas d'erreur)."""

    def __init__(self, binaire: Path, gguf: Path, *, puce: bool, kv: str, fils: int, contexte: int = CONTEXTE,
                 journal: Path | None = None, delai: float = 900, echauffement: bool = True):
        self.port = port_libre()
        self.url = f"http://127.0.0.1:{self.port}"
        self.cmd = commande(binaire, gguf, self.port, puce=puce, kv=kv, fils=fils, contexte=contexte,
                            echauffement=echauffement)
        self.gguf, self.delai = gguf, delai
        self.journal = journal or Path(tempfile.mkstemp(prefix="llama-server-", suffix=".log")[1])
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "Serveur":
        sortie = open(self.journal, "wb")
        preexec = (lambda: os.nice(19)) if hasattr(os, "nice") else None   # sous nice -n 19 (Mac, Linux)
        self.proc = subprocess.Popen(self.cmd, stdout=sortie, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     preexec_fn=preexec)
        sortie.close()
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise ErreurServeur(f"llama-server arrêté (code {self.proc.returncode}) :\n{self.fin_du_journal()}")
            try:
                if get(f"{self.url}/health", 2).get("status") == "ok":
                    break
            except (OSError, ValueError):
                pass
            if time.time() - t0 > self.delai:
                raise ErreurServeur(f"llama-server pas prêt après {self.delai:.0f} s :\n{self.fin_du_journal()}")
            time.sleep(0.25)
        self.charge_s = round(time.time() - t0, 2)
        props = get(f"{self.url}/props")
        chemin = props.get("model_path")
        if chemin and Path(chemin).resolve() != self.gguf.resolve():
            raise ErreurServeur(f"llama-server sert {chemin}, pas {self.gguf}")
        self.props = {k: props.get(k) for k in ("build_info", "model_path", "total_slots", "n_ctx")
                      if props.get(k) is not None}
        return self

    def fin_du_journal(self, n: int = 30) -> str:
        try:
            return "\n".join(self.journal.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "(journal illisible)"

    def __exit__(self, *exc) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)


# ---------------------------------------------------------------------------------------------------------------
# Relevé

def _test(ident: str) -> dict:
    return next(t for t in TESTS if t["id"] == ident)


def messages_long(n: int) -> list[dict]:
    """« long » de banc.py, document de référence coupé à n caractères (comme reference_ollama.messages_long)."""
    m = [dict(x) for x in _test("long")["messages"]]
    m[0]["content"] = m[0]["content"][:n]
    return m


def rendre(url: str, messages: list[dict], meta: dict | None) -> tuple[str, str]:
    """Le prompt rendu par le gabarit du modèle, sans réflexion : (texte, source). /apply-template de llama-server,
    sinon notre gabarit.py (d'après l'en-tête du GGUF)."""
    try:
        r = post(f"{url}/apply-template", {"messages": messages, "add_generation_prompt": True,
                                           "chat_template_kwargs": {"enable_thinking": False}}, 120)
        if isinstance(r.get("prompt"), str):
            return r["prompt"], "llama-server /apply-template"
    except (ErreurServeur, OSError, ValueError):
        pass
    from lumen_moteur.gabarit import Gabarit
    return Gabarit(meta or {}).rendre(messages, reflexion=False), "gabarit.py (repli)"


def jetons_prompt(url: str, prompt: str, bos: str | None) -> list[int]:
    """Les jetons que llama.cpp lirait : BOS du modèle ajouté (add_special), sauf si le prompt rendu commence déjà
    par lui (gabarits Gemma et Llama 3 : « {{ bos_token }} » en tête)."""
    ajouter = not (bos and prompt.startswith(bos))
    return post(f"{url}/tokenize", {"content": prompt, "add_special": ajouter, "parse_special": True}, 300)["tokens"]


def couper_long(url: str, meta: dict | None, bos: str | None, cible: int = CIBLE_LONG) -> int:
    """Caractères du document pour que le prompt « long » fasse ≈ `cible` jetons (tokeniseur de llama.cpp)."""
    doc = _test("long")["messages"][0]["content"]

    def n_jetons(n: int) -> int:
        return len(jetons_prompt(url, rendre(url, messages_long(n), meta)[0], bos))

    bas, haut = 0, len(doc)
    if n_jetons(haut) <= cible:
        return haut
    while haut - bas > 16:
        milieu = (bas + haut) // 2
        if n_jetons(milieu) < cible:
            bas = milieu
        else:
            haut = milieu
    return bas


def utf8_coupe(octets: bytes) -> bool:
    """Vrai si le texte finit au milieu d'un caractère UTF-8 : la règle de validate_utf8 de llama-server (un octet de
    tête parmi les 4 derniers, qui annonce plus d'octets qu'il n'en reste)."""
    n = len(octets)
    for i in range(1, min(4, n) + 1):
        c = octets[n - i]
        if (c & 0xE0) == 0xC0 and i < 2 or (c & 0xF0) == 0xE0 and i < 3 or (c & 0xF8) == 0xF0 and i < 4:
            return True
    return False


def octets_des_jetons(meta: dict):
    """Fonction identifiant → octets du jeton tels que llama-server les ajoute au texte produit (pièce rendue sans
    les jetons spéciaux) : rien pour un jeton de contrôle (attributs de llama.cpp, tokeniseurs/commun.attributs :
    type contrôle, fins de génération, FIM) ; sinon notre tokeniseur s'il connaît la famille, ou la règle de
    SentencePiece (« <0xNN> » → l'octet, « ▁ » → espace)."""
    from lumen_moteur.tokeniseurs.commun import A_CONTROLE, attributs
    jetons = list(meta.get("tokenizer.ggml.tokens") or [])
    types = list(meta.get("tokenizer.ggml.token_type") or [1] * len(jetons))
    controle = [bool(a & A_CONTROLE) for a in attributs(jetons, types, meta, {j: i for i, j in enumerate(jetons)})]
    try:
        from lumen_moteur.tokeniseur import Tokeniseur
        tok = Tokeniseur(meta)
        piece = lambda i: bytes(tok.octets([i]))                                   # noqa: E731
    except Exception:
        def piece(i: int) -> bytes:
            j = jetons[i]
            if types[i] == 6 and re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", j):
                return bytes([int(j[3:5], 16)])
            return j.replace("▁", " ").encode("utf-8")
    return lambda i: b"" if controle[int(i)] else piece(int(i))


def logprobs_r0(probabilites: list[dict], jetons: list[int] | None = None, octets=None) -> list[dict]:
    """completion_probabilities de llama-server (post_sampling_probs faux) → liste de R0, un élément par jeton
    produit : {id, jeton, logprob, octets, top: [[texte, logprob]…]}.

    Deux pièges de llama-server, relevés à blanc le 27/11/2026 sur une miniature :
      - un jeton qui laisse le texte au milieu d'un caractère UTF-8 (octet seul d'un caractère coupé) est RETENU :
        il n'a pas d'entrée dans completion_probabilities (ni en flux), et l'entrée du jeton suivant porte le texte
        des deux. Avec `jetons` (la liste complète, return_tokens) et `octets` (identifiant → octets), on réaligne :
        un jeton retenu reçoit {logprob: None, top: [], retenu: True} (verifier_r0.py le compare par ses octets,
        sans écart de log-probabilité) ;
      - le texte et les octets de l'entrée sont le texte ENVOYÉ (« \\xe3GGUF » pour le jeton « GGUF ») : ceux du jeton
        sont pris dans son entrée de top_logprobs (même identifiant)."""
    def element(p: dict) -> dict:
        top = p.get("top_logprobs") or []
        meme = next((t for t in top if "id" in p and t.get("id") == p["id"]), None)
        source = meme or p
        return {"id": p.get("id"), "jeton": source.get("token"), "logprob": p.get("logprob"),
                "octets": source.get("bytes"), "top": [[t.get("token"), t.get("logprob")] for t in top]}

    if jetons is None or octets is None:
        return [element(p) for p in probabilites]
    sortie, suite, texte = [], iter(probabilites), b""
    for t in jetons:
        b = octets(t)
        texte += b
        if utf8_coupe(texte):
            sortie.append({"id": t, "jeton": b.decode("utf-8", "replace"), "logprob": None, "octets": list(b),
                           "top": [], "retenu": True})
            continue
        p = next(suite, None)
        if p is None:                                  # jeton de fin (EOS) sans entrée : la liste s'arrête là
            break
        if p.get("id") != t:
            raise ErreurServeur(f"réalignement impossible : jeton {t} produit, entrée de probabilités pour "
                                f"{p.get('id')}")
        sortie.append(element(p))
    return sortie


def completer(url: str, ids: list[int], mots: int) -> dict:
    corps = {"prompt": ids, "n_predict": mots, "temperature": 0, "seed": GRAINE, "cache_prompt": False,
             "n_probs": N_PROBS, "post_sampling_probs": False, "stream": False, "return_tokens": True,
             "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "top_k": 0, "top_p": 1.0,
             "min_p": 0.0, "ignore_eos": False}
    return post(f"{url}/completion", corps)


def relever_test(url: str, ident: str, messages: list[dict], meta: dict | None, bos: str | None, mots: int,
                 octets=None) -> dict:
    prompt, source = rendre(url, messages, meta)
    ids = jetons_prompt(url, prompt, bos)
    r = completer(url, ids, mots)
    probas = r.get("completion_probabilities") or []
    if not probas:
        raise ErreurServeur(f"{ident} : pas de completion_probabilities dans la réponse ({sorted(r)})")
    t = r.get("timings") or {}
    jetons = r.get("tokens") or None
    return {"id": ident, "prompt_rendu": prompt, "source_prompt": source, "jetons_prompt": len(ids),
            "ids_prompt": ids, "ids_produits": jetons, "logprobs": logprobs_r0(probas, jetons, octets),
            "texte": r.get("content", ""),
            "fin": r.get("stop_type") or ("eos" if r.get("stopped_eos") else "limite"),
            "lecture_par_s": t.get("prompt_per_second"), "generation_par_s": t.get("predicted_per_second"),
            "timings": t}


def _meta(gguf: Path) -> dict:
    from lumen_moteur.gguf import ouvrir
    g = ouvrir(gguf)                                   # en-tête complet : jetons, types, BOS (pas les poids)
    g.fermer()
    return g.meta


def _famille(meta: dict) -> str:
    from lumen_moteur import outils_appel
    try:
        return outils_appel.famille(meta)
    except Exception:
        return "?"


def _bos(meta: dict) -> str | None:
    i = meta.get("tokenizer.ggml.bos_token_id")
    jetons = meta.get("tokenizer.ggml.tokens") or []
    return jetons[i] if isinstance(i, int) and 0 <= i < len(jetons) else None


def _court(nom: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", nom).strip("_")


def relever(gguf: Path, *, nom: str, puce: bool, kv: str, fils: int, tests=TESTS_R0, mots: int = MOTS,
            binaire: Path | None = None, cible_long: int = CIBLE_LONG, contexte: int = CONTEXTE,
            journal=print, echauffement: bool = True) -> dict:
    """Lance llama-server sur `gguf`, relève les tests, l'arrête ; rend le dictionnaire au format R0."""
    binaire = binaire or trouver_serveur()
    meta = _meta(gguf)
    bos = _bos(meta) if meta.get("tokenizer.ggml.add_bos_token", True) else None
    octets = octets_des_jetons(meta)
    config = "gpu" if puce else "cpu"
    journal(f"llama-server : {binaire} ({version_serveur(binaire)})")
    with Serveur(binaire, gguf, puce=puce, kv=kv, fils=fils, contexte=contexte, echauffement=echauffement) as s:
        journal(f"{gguf.name} chargé en {s.charge_s} s ({config}, {fils} fils, cache KV {kv}) : {s.url}")
        relever_test(s.url, "echauffement", _test("court")["messages"], meta, bos, 8, octets)
        resultats = []
        for ident in tests:
            if ident == "long":
                n = couper_long(s.url, meta, bos, cible_long)
                messages = messages_long(n)
            else:
                messages = _test(ident)["messages"]
            r = relever_test(s.url, ident, messages, meta, bos, mots, octets)
            if ident == "long":
                r["caracteres_document"] = n
            resultats.append(r)
            journal(f"{ident:9s} prompt {r['jetons_prompt']} jetons ({r['source_prompt']}) | lecture "
                    f"{r['lecture_par_s'] or 0:.1f} jetons/s | génération {r['generation_par_s'] or 0:.1f} jetons/s"
                    f" | {r['texte'][:60]!r}")
        props, cmd = s.props, s.cmd
    long = next((r for r in resultats if r["id"] == "long"), None)
    resume = {"lecture_par_s": long["lecture_par_s"], "generation_par_s": long["generation_par_s"]} if long else {}
    return {
        "modele": nom, "source": "llama.cpp (llama-server livré avec Ollama, lancé directement sur le GGUF)",
        "famille": _famille(meta), "architecture": meta.get("general.architecture"),
        "quantification": meta.get("general.file_type"), "date": datetime.now().isoformat(timespec="seconds"),
        "deterministe": {"temperature": 0, "seed": GRAINE, "n_probs": N_PROBS, "think": False, "mots": mots},
        "reglages": {"OLLAMA_KV_CACHE_TYPE": kv, "llama_server": str(binaire), "version": version_serveur(binaire),
                     "systeme": f"{platform.system()} {platform.machine()}"},
        "configs": {config: {"chargement": {"fichiers": {"modele": str(gguf)}, "commande": cmd, "props": props},
                             "fils": fils, "resume": resume}},
        "tests": resultats,
    }


# ---------------------------------------------------------------------------------------------------------------
# Verrou de créneau puce

MARQUE_TENU = "lot A4"          # texte qui signe un verrou posé par nous (créneau tenu pour plusieurs mesures)
MARQUES_TENU = (MARQUE_TENU, "lot G1")   # lot G1 (Qwen3.5-397B) : son verrou vaut aussi


@contextlib.contextmanager
def creneau(puce: bool, ignorer: bool, quoi: str, tenu: bool = False):
    """Sur la puce : refusé si le verrou existe, sinon posé pendant la mesure puis retiré. Sur le processeur : refusé
    si le verrou existe (un autre agent mesure : pas de charge lourde), sauf ignorer=True (petit modèle, essai).
    tenu=True : le verrou a déjà été posé par nous (son texte contient MARQUE_TENU) pour toute une série de mesures
    (référence, puis notre moteur) : on s'en sert sans le poser ni le retirer ; un verrou d'un autre est refusé."""
    if tenu:
        contenu = VERROU.read_text(errors="replace") if VERROU.exists() else ""
        if not any(m in contenu for m in MARQUES_TENU):
            raise SystemExit(f"--creneau-tenu : le verrou {VERROU} n'est pas le nôtre ({contenu.strip()!r})")
        yield
        return
    if VERROU.exists():
        contenu = VERROU.read_text(errors="replace").strip()
        if puce or not ignorer:
            raise SystemExit(f"créneau puce occupé ({VERROU} : {contenu!r}) : attendre qu'il soit retiré"
                             + ("" if puce else " (ou --ignorer-verrou pour un petit modèle sur le processeur)"))
    if not puce:
        yield
        return
    VERROU.parent.mkdir(parents=True, exist_ok=True)
    VERROU.write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} outils/reference_llamacpp.py : {quoi}\n")
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            VERROU.unlink()


# ---------------------------------------------------------------------------------------------------------------
# Essai à blanc

def a_blanc(binaire: Path | None, fils: int) -> int:
    """Miniature qwen3 (poids F32 : aucun arrondi d'un côté ni de l'autre), relevée par llama-server sur le processeur,
    puis rejouée par verifier_r0.py (numpy, ggml-cpu) ; rien n'est écrit dans mesures/."""
    sys.path.insert(0, str(ICI / "tests"))
    import fabrique
    import verifier_r0
    with tempfile.TemporaryDirectory(prefix="lumen-a4-blanc-") as d:
        gguf = fabrique.fabriquer("qwen3", "F32", d, gabarit="maison")
        ref = relever(gguf, nom="miniature:qwen3", puce=False, kv="f16", fils=fils, mots=24, binaire=binaire,
                      cible_long=600, contexte=4096)
        chemin = Path(d) / "llamacpp-miniature-qwen3.json"
        chemin.write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
        verifies = {}
        for backend in ("numpy", "ggml-cpu"):
            print(f"--- verifier_r0.py --backend {backend}")
            verifies[backend] = verifier_r0.main(["--reference", str(chemin), "--backend", backend, "--mots", "24",
                                                  "--sans-fichier", "--vitesse"])
    bilan = ", ".join(f"{b} → " + ("JUSTE" if c == 0 else f"code {c}") for b, c in verifies.items())
    print(f"BILAN à blanc : {bilan}")
    return max(verifies.values())


# ---------------------------------------------------------------------------------------------------------------

def main(arguments=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gguf", help="fichier GGUF à relever (morceau 1 s'il est coupé)")
    p.add_argument("--nom", help="nom du modèle dans la sortie (défaut : nom du fichier)")
    p.add_argument("--kv", default="f16", choices=("f16", "q8_0", "f32"), help="type du cache KV (défaut f16)")
    p.add_argument("--puce", action="store_true", help="sur la puce graphique (créneau du coordinateur)")
    p.add_argument("--fils", type=int, default=None, help="fils du processeur (défaut : comme F-ggml)")
    p.add_argument("--tests", nargs="*", default=list(TESTS_R0))
    p.add_argument("--mots", type=int, default=MOTS)
    p.add_argument("--sortie", help="fichier de sortie (défaut : mesures/llamacpp-<modèle>-<date>.json)")
    p.add_argument("--completer", help="relevé existant : y ajouter la config (vitesses) de ce lancement")
    p.add_argument("--serveur-binaire", help="llama-server à lancer (défaut : celui d'Ollama)")
    p.add_argument("--ignorer-verrou", action="store_true", help="processeur seulement : relever malgré le verrou")
    p.add_argument("--creneau-tenu", action="store_true", help=f"le verrou est déjà posé par nous (texte « "
                   f"{MARQUE_TENU} ») pour une série de mesures : ne pas le poser ni le retirer")
    p.add_argument("--a-blanc", action="store_true", help="essai sur une miniature qwen3, sans téléchargement")
    p.add_argument("--sans-echauffement", action="store_true", help="llama-server --no-warmup (modèle plus gros que "
                   "la RAM : l'échauffement y lirait tous les experts)")
    a = p.parse_args(arguments)
    binaire = trouver_serveur(a.serveur_binaire)
    fils = a.fils or fils_par_defaut()
    if a.a_blanc:
        with creneau(False, True, "essai à blanc"):
            return a_blanc(binaire, min(fils, 2))
    if not a.gguf:
        p.error("donner --gguf (ou --a-blanc)")
    gguf = Path(a.gguf).expanduser()
    if not gguf.is_file():
        raise SystemExit(f"{gguf} introuvable")
    nom = a.nom or re.sub(r"\.gguf$", "", gguf.name)
    with creneau(a.puce, a.ignorer_verrou, nom, tenu=a.creneau_tenu):
        ref = relever(gguf, nom=nom, puce=a.puce, kv=a.kv, fils=fils, tests=a.tests, mots=a.mots, binaire=binaire,
                      echauffement=not a.sans_echauffement)
    if a.completer:
        chemin = Path(a.completer)
        ancien = json.loads(chemin.read_text(encoding="utf-8"))
        ancien.setdefault("configs", {}).update(ref["configs"])
        ancien.setdefault("tests_par_config", {})[next(iter(ref["configs"]))] = ref["tests"]
        ref = ancien
    else:
        MESURES.mkdir(exist_ok=True)
        chemin = Path(a.sortie) if a.sortie else MESURES / f"llamacpp-{_court(nom)}-{datetime.now():%Y%m%d-%H%M%S}.json"
    chemin.write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {chemin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
