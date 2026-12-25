# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Moteur rapide pour carte NVIDIA : sert un modèle par moteur/rapide/ (code repris de Basalt, licence MIT, voir
moteur/rapide/LISEZ-MOI.md) au lieu des noyaux ggml de ce moteur. Même commande, même port, même nom, mêmes routes :
Lumen ne voit pas la différence.

Il sert un modèle quand tout est réuni (raison_absence) : une carte NVIDIA, le programme du moteur rapide, et le
« paquet » du modèle, un fichier .basalt rangé dans le dossier du GGUF (les mêmes poids, mis en forme pour la carte).
Sinon, ou s'il ne démarre pas, __main__ continue avec le moteur habituel : rien n'est perdu.

Réglages (variables d'environnement) :
  LUMEN_RAPIDE=non            ne jamais s'en servir
  LUMEN_RAPIDE_PAQUET=FICHIER ce paquet au lieu de celui du dossier du modèle
  LUMEN_RAPIDE_OPTIONS=…      options de plus pour le moteur rapide (séparées par des espaces)

Le serveur est un processus fils (son moteur, un petit-fils). Il s'arrête avec nous : arrêt demandé, l'entrée standard
que nous tenons se ferme et il finit proprement ; si nous sommes tués, elle se ferme aussi.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent.parent / "rapide"
PROGRAMME = Path(os.environ.get("LUMEN_RAPIDE_PROGRAMME") or DOSSIER / "bin" / ("basalt.exe" if os.name == "nt" else "basalt"))
NON = ("0", "non", "faux", "false", "no")
CLE_SANS_POIDS = "lumen.rapide_seul"      # en-tête d'une fiche sans poids (outils/fiche_rapide.py)
CONTEXTE_DEFAUT = 65536                 # --contexte auto, pour une architecture qui n'en demande pas un plus grand

# Options propres à une architecture (general.architecture du GGUF)
OPTIONS = {
    "qwen4exp": ["--kv", "int8"],
    "deepseek41": ["--prompt-cache-root", "256"],   # lu sur le SSD : relire même une petite consigne coûte 7 s
}
# Tirage des mots quand la requête ne dit rien : celui du moteur habituel (serveur.py). D'origine, ce serveur prend une
# température de 1 : DeepSeek en IQ1_M y rate plus d'appels d'outils
TIRAGE = ["--temperature", "0.6", "--top-p", "0.95", "--top-k", "20"]
# Variables d'environnement propres à une architecture (celles de l'utilisateur gagnent). DeepSeek V4.1 déborde de la
# mémoire vive : plus il en est épinglé, plus la carte garde de copies (marge d'origine du moteur : 3072 Mio)
ENVIRONNEMENT = {
    "deepseek41": {"LUMEN_EPINGLE_MARGE_MIO": "512"},
}
# Mémoire laissée au reste du PC (Mio), par réglage de mémoire de Lumen : le moteur prend ce qui dépasse
RESERVE_RAM = {"rapide": 2048, "auto": 4096, "econome": 6144}


def paquet(modele: str | os.PathLike) -> Path | None:
    """Le fichier .basalt de ce modèle : LUMEN_RAPIDE_PAQUET, sinon celui de son dossier (le plus récent)."""
    force = os.environ.get("LUMEN_RAPIDE_PAQUET", "").strip()
    if force:
        p = Path(force).expanduser()
        return p if p.is_file() else None
    try:
        trouves = [p for p in Path(modele).expanduser().absolute().parent.glob("*.basalt") if p.is_file()]
    except OSError:
        return None
    return max(trouves, key=lambda p: p.stat().st_mtime, default=None)


def sans_poids(modele: str | os.PathLike) -> bool:
    """Le fichier du modèle n'est qu'une fiche (outils/fiche_rapide.py) : seul le moteur rapide peut le servir."""
    from .gguf import ouvrir
    try:
        return bool(ouvrir(modele, leger=True).meta.get(CLE_SANS_POIDS))
    except (OSError, ValueError):
        return False


def _nvml():
    """La bibliothèque de mesure de NVIDIA, prête, ou None (pas de carte NVIDIA)."""
    import ctypes
    for nom in (["nvml.dll"] if os.name == "nt" else ["libnvidia-ml.so.1", "libnvidia-ml.so"]):
        try:
            lib = ctypes.CDLL(nom)
            if lib.nvmlInit_v2() == 0:
                return lib
        except (OSError, AttributeError):
            continue
    return None


def octets_carte() -> int | None:
    """Octets occupés sur la première carte, tous programmes compris ; None sans carte NVIDIA."""
    import ctypes

    class Memoire(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("total", "libre", "pris")]

    lib = _nvml()
    if lib is None:
        return None
    carte, m = ctypes.c_void_p(), Memoire()
    try:
        if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(0), ctypes.byref(carte)) != 0:
            return None
        return int(m.pris) if lib.nvmlDeviceGetMemoryInfo(carte, ctypes.byref(m)) == 0 else None
    except (AttributeError, OSError):
        return None


def raison_absence(modele: str | os.PathLike) -> str | None:
    """Pourquoi le moteur rapide ne peut pas servir ce modèle ; None s'il le peut."""
    if os.environ.get("LUMEN_RAPIDE", "").strip().lower() in NON:
        return "désactivé (LUMEN_RAPIDE)"
    if paquet(modele) is None:
        return "pas de paquet .basalt à côté du modèle"
    if not PROGRAMME.is_file():
        return f"programme absent ({PROGRAMME})"
    if octets_carte() is None:
        return "pas de carte NVIDIA"
    return None


def _gabarit_et_contexte(modele: str, nom: str) -> tuple[Path | None, str, int]:
    """(fichier où est écrit le gabarit du GGUF, architecture, contexte de --contexte auto)."""
    from . import architectures
    from .gguf import ouvrir
    meta = ouvrir(modele).meta
    arch = str(meta.get("general.architecture") or "")
    try:
        voulu = getattr(architectures.classe(arch), "contexte_defaut_auto", None)
    except architectures.ArchitectureInconnue:
        voulu = None
    contexte = min(max(voulu or 0, CONTEXTE_DEFAUT), int(meta.get(f"{arch}.context_length") or CONTEXTE_DEFAUT))
    texte = meta.get("tokenizer.chat_template")
    if not isinstance(texte, str) or not texte:
        return None, arch, contexte
    base = Path(os.environ.get("LUMEN_ETAT_DIR") or Path.home() / ".lumen") / "moteur" / "rapide"
    try:
        base.mkdir(parents=True, exist_ok=True)
        fichier = base / (re.sub(r"[^\w.-]", "_", nom) + ".jinja")
        fichier.write_text(texte, encoding="utf-8")
        return fichier, arch, contexte
    except OSError:
        return None, arch, contexte


def commande(modele: str, nom: str, hote: str, port: int, contexte: int, memoire: str, arch: str = "",
             images: bool = True) -> list[str]:
    """La ligne de commande du serveur rapide pour ce modèle."""
    return [sys.executable, "-X", "utf8", "-m", "serve.server", "--engine-bin", str(PROGRAMME),
            "--model", str(paquet(modele)), "--alias", nom, "--host", hote, "--port", str(port),
            "--max-context", str(contexte), "--fit-max-tokens",
            "--ram-reserve-mib", str(RESERVE_RAM.get(memoire, RESERVE_RAM["rapide"])),
            *(["--vision", "dynamic"] if images else []),
            *TIRAGE, *OPTIONS.get(arch, []), *os.environ.get("LUMEN_RAPIDE_OPTIONS", "").split()]


def environnement(arch: str) -> dict[str, str]:
    """L'environnement du serveur : les réglages de l'architecture, que ceux de l'utilisateur remplacent."""
    return {**ENVIRONNEMENT.get(arch, {}), **os.environ}


def _sante(hote: str, port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://{hote}:{port}/health", timeout=3) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return {}


def servir(modele: str, nom: str, hote: str, port: int, contexte: int | None, memoire: str,
           images: bool = True) -> int | None:
    """Sert le modèle jusqu'à l'arrêt et rend le code de sortie ; None si le moteur rapide n'a pas pu démarrer (la
    raison est dans le journal) : l'appelant prend alors le moteur habituel."""
    t0 = time.perf_counter()
    try:
        gabarit, arch, defaut = _gabarit_et_contexte(modele, nom)
    except Exception as e:  # noqa: BLE001 - le moteur habituel dira mieux ce qui ne va pas dans ce fichier
        print(f"Moteur rapide : modèle illisible ({e})", file=sys.stderr, flush=True)
        return None
    contexte = contexte or defaut
    env = {**environnement(arch), "LUMEN_RAPIDE_PARENT": "1", "LUMEN_RAPIDE_GGUF": str(Path(modele).absolute()),
           "LUMEN_RAPIDE_MEMOIRE": memoire, "LUMEN_RAPIDE_CARTE_AVANT": str(octets_carte() or 0),
           "PYTHONPATH": "", **({"LUMEN_RAPIDE_GABARIT": str(gabarit)} if gabarit else {})}
    arret = threading.Event()
    anciens = {}
    for s in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, s):
            anciens[s] = signal.signal(getattr(signal, s), lambda *_: arret.set())
    try:
        fils = subprocess.Popen(commande(modele, nom, hote, port, contexte, memoire, arch, images), cwd=DOSSIER, env=env,
                                stdin=subprocess.PIPE)
    except OSError as e:
        print(f"Moteur rapide : ne se lance pas ({e})", file=sys.stderr, flush=True)
        return None
    pret = False
    try:
        while fils.poll() is None and not arret.wait(0.5):
            if not pret and _sante(hote, port).get("loaded"):
                pret = True
                print(f"Prêt en {time.perf_counter() - t0:.0f} s : http://{hote}:{port}/v1 (modèle « {nom} », moteur "
                      f"rapide, mémoire {memoire}, contexte {contexte} jetons)", flush=True)
        if arret.is_set():
            t1 = time.perf_counter()
            fils.stdin.close()                          # le serveur la surveille : il ferme son moteur et s'arrête
            try:
                fils.wait(20)
            except subprocess.TimeoutExpired:
                fils.kill()
            print(f"Arrêté en {time.perf_counter() - t1:.1f} s", flush=True)
            return 0
    finally:
        for s, avant in anciens.items():
            signal.signal(getattr(signal, s), avant)
    if pret:
        print(f"Moteur rapide arrêté (code {fils.returncode})", file=sys.stderr, flush=True)
        return fils.returncode or 1
    print(f"Moteur rapide : n'a pas démarré (code {fils.returncode}), le moteur habituel prend le relais",
          file=sys.stderr, flush=True)
    return None
