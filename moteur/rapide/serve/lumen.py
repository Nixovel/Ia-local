# Lumen — © 2026 Nixovel. Ajout de Lumen au code de Basalt (MIT, voir ../LICENSE et ../LISEZ-MOI.md).
"""Ce que Lumen demande à son moteur, en plus de l'API OpenAI (les mêmes routes et champs que lumen_moteur/serveur.py) :

  POST /lumen/conclure {"texte"?, "suite"?}  referme tout de suite la réflexion en cours : la phrase y est écrite, puis
                                             le modèle répond (à la suite de « suite », si elle est donnée)
  POST /lumen/rappeler {"texte"}             écrit la phrase dans la réflexion SANS la refermer
  POST /lumen/memoire                        501 : pas de réglage à chaud ici, Lumen relance alors le modèle
  reflexion_max, reflexion_fin               plafond de réflexion d'une requête (jetons) et phrase qui la referme
  /props : lumen_*                           mémoire du processus et de la carte, réglage de mémoire, gabarit du modèle

Le lanceur (lumen_moteur/rapide.py) donne le reste par l'environnement : LUMEN_RAPIDE_GGUF (fichier du modèle montré à
Lumen), LUMEN_RAPIDE_GABARIT (fichier du gabarit d'origine), LUMEN_RAPIDE_MEMOIRE (réglage), LUMEN_RAPIDE_CARTE_AVANT
(octets occupés sur la carte avant le chargement), LUMEN_RAPIDE_PARENT=1 (s'arrêter quand l'entrée standard se ferme).
"""
from __future__ import annotations

import os
import re
import threading

ROUTES = frozenset({"/lumen/conclure", "/lumen/rappeler", "/lumen/memoire"})
FIN_PLAFOND = "Temps de réflexion écoulé : je m'appuie sur ce que j'ai déjà décidé et je réponds maintenant."
FIN_CONCLURE = "On me demande de répondre tout de suite : je m'appuie sur ce que j'ai déjà décidé et je réponds maintenant."

_BALISE = re.compile(r"<[|/]?[\w|:-]{1,40}\|?>")        # une phrase vient d'une requête : aucun jeton de contrôle dedans


def phrase(texte, limite: int = 400) -> str:
    return _BALISE.sub("", texte).strip()[:limite] if isinstance(texte, str) else ""


# ---------- requêtes

def preparer(req: dict) -> None:
    """Traduit sur place les champs propres à Lumen (et ceux de llama-server) vers ceux que lit ce serveur."""
    v = req.pop("reflexion_max", None)
    try:
        n = None if v is None or isinstance(v, bool) else int(v)
    except (TypeError, ValueError):
        n = None                                        # illisible : ignoré, la requête n'est pas refusée pour si peu
    fin = phrase(req.pop("reflexion_fin", None))
    if n and n > 0:
        if req.get("reasoning_budget_tokens") is None:
            req["reasoning_budget_tokens"] = n
        req["lumen_fin"] = fin or FIN_PLAFOND
    req.pop("lumen_socle", None)                        # ce moteur garde lui-même ses points de reprise
    if req.get("repetition_penalty") is None and req.get("repeat_penalty") is not None:
        req["repetition_penalty"] = req["repeat_penalty"]
    req.pop("repeat_penalty", None)


def rattacher(live, req: dict) -> None:
    """La phrase du plafond de cette requête, sur sa fiche (serve/live.py) : la boucle de réponse l'y lit."""
    if live is not None:
        live.fin = req.pop("lumen_fin", "") or ""


def _en_cours(router):
    """La dernière requête qui tourne, ou None."""
    with router.live.lock:
        return next((r for r in reversed(router.live.live.values()) if r.state != "finished"), None)


def conclure(router, corps: dict) -> dict:
    live = _en_cours(router)
    if live is None:
        return {"applique": False, "raison": "aucune génération"}
    if live.thinking is False or live.state != "thinking":
        return {"applique": False, "raison": "pas en réflexion"}
    live.suite = phrase(corps.get("suite"), 200)
    live.conclusion = phrase(corps.get("texte")) or FIN_CONCLURE
    live.answer_now.set()
    return {"applique": True}


def rappeler(router, corps: dict) -> dict:
    texte, live = phrase(corps.get("texte")), _en_cours(router)
    if live is None or not texte:
        return {"applique": False}
    if live.thinking is False or live.state != "thinking" or live.answer_now.is_set():
        return {"applique": False, "raison": "pas en réflexion"}
    live.rappel = texte
    return {"applique": True}


def fermeture(live, asked: bool, looped: bool, close: str) -> str | None:
    """Le texte qui referme la réflexion quand Lumen en a donné un, sinon None (celui du modèle)."""
    if live is None or looped:
        return None
    dit = live.conclusion if asked else live.fin
    return f"\n\n{dit}\n{close}" if dit else None


# ---------- refus d'une requête trop longue : mêmes mots et mêmes champs que llama-server (src/chat.ts les reconnaît)

def refus_contexte(e, contexte: int) -> dict:
    jetons = getattr(e, "prompt", None)
    ctx = getattr(e, "context", None) or contexte
    return {"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": jetons, "n_ctx": ctx,
                      "message": f"request ({jetons if jetons is not None else 'too many'} tokens) exceeds the available "
                                 f"context size ({ctx} tokens), try increasing it"}}


# ---------- /props

_gabarit: list[str] = []


def gabarit(defaut: str) -> str:
    """Le gabarit d'origine du modèle : Lumen y lit s'il réfléchit et ses niveaux."""
    if not _gabarit:
        texte, chemin = "", os.environ.get("LUMEN_RAPIDE_GABARIT")
        if chemin:
            try:
                with open(chemin, encoding="utf-8") as f:
                    texte = f.read()
            except OSError:
                pass
        _gabarit.append(texte)
    return _gabarit[0] or defaut


def octets_processus(pid: int) -> int:
    """Windows : pages du processus vraiment en RAM (ensemble de travail) ; 0 si illisible ou ailleurs."""
    if os.name != "nt":
        return 0
    import ctypes
    from ctypes import wintypes

    class Compteurs(ctypes.Structure):                  # PROCESS_MEMORY_COUNTERS
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    noyau = ctypes.WinDLL("kernel32", use_last_error=True)
    noyau.OpenProcess.restype = wintypes.HANDLE
    noyau.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    noyau.CloseHandle.argtypes = (wintypes.HANDLE,)
    lire = noyau.K32GetProcessMemoryInfo
    lire.argtypes = (wintypes.HANDLE, ctypes.POINTER(Compteurs), wintypes.DWORD)
    h = noyau.OpenProcess(0x1000, False, pid)           # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return 0
    try:
        c = Compteurs(cb=ctypes.sizeof(Compteurs))
        return int(c.WorkingSetSize) if lire(h, ctypes.byref(c), c.cb) else 0
    finally:
        noyau.CloseHandle(h)


def octets_carte() -> int | None:
    """Octets occupés sur la carte depuis le chargement : Windows ne dit pas combien prend chaque processus, on compare
    donc à ce qui l'était avant (LUMEN_RAPIDE_CARTE_AVANT)."""
    try:
        from serve.util.telemetry import gpu_reader
        carte = gpu_reader(0)
        pris = carte.read().get("mem_used") if carte.ok() else None
        return None if pris is None else max(0, int(pris) - int(os.environ.get("LUMEN_RAPIDE_CARTE_AVANT") or 0))
    except Exception:  # noqa: BLE001 - une mesure d'affichage ne fait jamais échouer /props
        return None


def props(svc, props: dict) -> dict:
    """Les champs que Lumen lit dans /props (lumen_moteur/serveur.py, props), ajoutés à ceux de Basalt."""
    proc = getattr(svc.engine, "proc", None)
    moteur = octets_processus(proc.pid) if proc is not None else 0
    props["chat_template"] = gabarit(props.get("chat_template") or "")
    props["chat_template_caps"] = {**props["chat_template_caps"], "supports_tools": True, "supports_system_role": True}
    props["lumen_rapide"] = {"moteur": props.get("build_info"), "paquet": props.get("model_path")}
    if os.environ.get("LUMEN_RAPIDE_GGUF"):
        props["model_path"] = os.environ["LUMEN_RAPIDE_GGUF"]
    props["build_info"] = "Lumen moteur rapide"
    props["embeddings"] = False
    props["lumen_memoire"] = os.environ.get("LUMEN_RAPIDE_MEMOIRE") or None
    props["lumen_empreinte_octets"] = octets_processus(os.getpid()) + moteur
    props["lumen_carte_octets"] = octets_carte()
    props["lumen_plan"] = None
    props["lumen_reflexion"] = {"plafond": True, "conclure": True, "rappeler": True}
    return props


# ---------- vie du processus

def surveiller_parent() -> None:
    """Lancé par lumen_moteur/rapide.py : l'entrée standard se ferme quand il s'arrête, ou s'il est tué ; ce serveur
    s'arrête alors proprement, et son moteur avec lui."""
    if os.environ.get("LUMEN_RAPIDE_PARENT") != "1":
        return

    def attendre() -> None:
        import _thread
        try:
            while os.read(0, 64):                       # sans sys.stdin : son verrou ferait planter l'arrêt de Python
                pass
        except OSError:
            pass
        _thread.interrupt_main()

    threading.Thread(target=attendre, daemon=True, name="lumen-parent").start()
