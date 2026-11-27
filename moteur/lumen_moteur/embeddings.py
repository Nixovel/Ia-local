# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Service des plongements (embeddings, lot E1 ; docs/multiplateforme.md § 6, n° 15) : servir(requête) → réponse, sans
HTTP, aux deux formats que Lumen connaît.

  POST /v1/embeddings          OpenAI (et llama-server)
      {"model", "input": "texte" | ["texte", …] | [jeton, …] | [[jeton, …], …], "encoding_format": "float" | "base64",
       "dimensions": n, "truncate": false}
      → {"object": "list", "data": [{"object": "embedding", "index": i, "embedding": [...] ou "base64…"}], "model",
         "usage": {"prompt_tokens", "total_tokens"}}
  POST /api/embed              Ollama (et /lumen/api/embed, la même chose sous le préfixe de Lumen, § 6)
      {"model", "input": "texte" | ["texte", …], "truncate": true, "dimensions": n, "keep_alive", "options"}
      → {"model", "embeddings": [[...], …], "total_duration", "load_duration", "prompt_eval_count"} (durées en ns)

Ce que font les deux formats, comme Ollama 0.40 (relevé R0) :
  - le texte est plongé tel quel : AUCUN préfixe (« search_query: »…) n'est ajouté ; l'appelant l'écrit ;
  - vecteurs de norme 1 ; « dimensions » garde les n premières composantes puis renormalise (Matryoshka, comme
    Ollama) ;
  - trop long : tronqué si truncate (défaut d'Ollama), sinon erreur 400. OpenAI : truncate faux par défaut (comme
    l'API d'OpenAI et llama-server, qui refusent), vrai sur demande (extension de Lumen) ;
  - Ollama : "" ou [] → "embeddings": [] (Ollama s'en sert pour charger ou décharger) ; OpenAI : entrée vide refusée.
  - jetons (OpenAI seulement) : pris tels quels, sans [CLS] ni [SEP] ajoutés.

L'encodeur (architectures/nomic_bert.py, ou toute architecture au drapeau `embeddings`) se charge par charger(chemin),
une fois par processus, comme le générateur du serveur ; il calcule sur le PROCESSEUR : le modèle est petit (137 M de
paramètres) et la puce graphique reste au modèle de discussion. Backend : LUMEN_CALCUL_EMBEDDINGS s'il est donné,
sinon le premier qui se charge de PREFERENCES (mlx-cpu : 2 900 jetons/s sur le M5 ; ggml-cpu : 600 ; numpy : 460).

Branchement : serveur.py sert ROUTES par repondre() dans tout processus (503 sans encodeur) ; __main__.py appelle
charger(chemin) quand architectures.classe(arch).embeddings, puis sert serveur.ServeurEmbeddings (pas de discussion).
"""
from __future__ import annotations

import base64
import os
import threading
import time
from typing import Any

import numpy as np

from . import architectures, calcul
from .architectures.nomic_bert import TexteTropLong, normer
from .catalogue import ModeleNonPrisEnCharge
from .gguf import ouvrir

ROUTES = {"/v1/embeddings": "openai", "/api/embed": "ollama", "/lumen/api/embed": "ollama"}
VARIABLE = "LUMEN_CALCUL_EMBEDDINGS"
PREFERENCES = ("mlx-cpu", "ggml-cpu", "numpy")      # processeur seulement, du plus rapide au plus lent (mesuré)
MAX_ENTREES = 2048                                    # textes par requête (la limite de l'API d'OpenAI)

_VERROU = threading.Lock()                            # un encodage à la fois (les backends ne sont pas réentrants)
_ACTIF: dict[str, Any] = {"encodeur": None, "duree_chargement_ns": 0}


class ErreurRequete(ValueError):
    """Requête refusée : `statut` HTTP (400, 404, 503) et message en français. `champs` : ce qu'on ajoute à l'objet
    d'erreur au format OpenAI (type, nombres de jetons…)."""

    def __init__(self, message: str, statut: int = 400, **champs):
        super().__init__(message)
        self.statut, self.champs = statut, champs


# ---------------------------------------------------------------------------------------------------------------
# Chargement

def choisir_calcul(nom: str | None = None):
    """Le backend de l'encodeur : `nom`, sinon LUMEN_CALCUL_EMBEDDINGS, sinon le premier de PREFERENCES qui se charge
    (numpy, la référence, est toujours là)."""
    nom = nom or os.environ.get(VARIABLE, "").strip().lower() or None
    if nom:
        return calcul.charger(nom)
    raisons = []
    for candidat in PREFERENCES:
        try:
            return calcul.charger(candidat)
        except Exception as e:                       # pas écrit, pas compilé pour cette machine, module absent
            raisons.append(f"{candidat} : {e}")
    raise calcul.CalculIndisponible("aucun backend de calcul pour les embeddings (" + " ; ".join(raisons) + ")")


def charger(chemin, F=None, plan: architectures.Plan | None = None):
    """Ouvre le GGUF `chemin` (en entier : le tokeniseur a besoin des jetons), vérifie que c'est un modèle
    d'embeddings, le charge avec F (choisir_calcul() par défaut) et le garde comme encodeur de ce processus."""
    t0 = time.perf_counter_ns()
    g = ouvrir(chemin)
    nom = str(g.meta.get("general.architecture", ""))
    if not getattr(architectures.classe(nom), "embeddings", False):
        raise ModeleNonPrisEnCharge(f"architecture « {nom} » : ce n'est pas un modèle d'embeddings")
    encodeur = architectures.ouvrir(g, F if F is not None else choisir_calcul(), plan)
    _ACTIF.update(encodeur=encodeur, duree_chargement_ns=time.perf_counter_ns() - t0)
    return encodeur


def actif():
    """L'encodeur chargé par charger(), ou None."""
    return _ACTIF["encodeur"]


def decharger() -> None:
    e = _ACTIF["encodeur"]
    _ACTIF.update(encodeur=None, duree_chargement_ns=0)
    if e is not None:
        e.fermer()


# ---------------------------------------------------------------------------------------------------------------
# Requêtes

def _booleen(requete: dict, cle: str, defaut: bool) -> bool:
    v = requete.get(cle, defaut)
    if v is None:
        return defaut
    if not isinstance(v, bool):
        raise ErreurRequete(f"« {cle} » : booléen attendu, reçu {v!r}")
    return v


def _entier(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _entrees(requete: dict, format: str) -> tuple[list[str], list[list[int]] | None]:
    """(textes, None) ou ([], séquences de jetons) d'après « input »."""
    if "input" not in requete:
        raise ErreurRequete("champ « input » absent : texte ou liste de textes attendu")
    x = requete["input"]
    if isinstance(x, str):
        if format == "ollama":
            return ([x] if x else []), None
        if not x:
            raise ErreurRequete("« input » : chaîne vide")
        return [x], None
    if not isinstance(x, list):
        raise ErreurRequete(f"« input » : texte ou liste attendu, reçu {type(x).__name__}")
    if len(x) > MAX_ENTREES:
        raise ErreurRequete(f"« input » : {len(x)} entrées, {MAX_ENTREES} au plus par requête")
    if not x:
        if format == "ollama":
            return [], None
        raise ErreurRequete("« input » : liste vide")
    if all(isinstance(t, str) for t in x):
        if format == "openai" and not all(x):
            raise ErreurRequete("« input » : chaîne vide dans la liste")
        return list(x), None
    if format == "openai":
        if all(_entier(i) for i in x):
            return [], [list(x)]
        if all(isinstance(s, list) and s and all(_entier(i) for i in s) for s in x):
            return [], [list(s) for s in x]
        raise ErreurRequete("« input » : textes, ou jetons (liste d'entiers, ou liste de listes d'entiers), sans "
                            "mélange")
    raise ErreurRequete("« input » : liste de textes attendue")


def _dimensions(requete: dict, dimension: int) -> int | None:
    d = requete.get("dimensions")
    if d is None:
        return None
    if not _entier(d) or not 1 <= d <= dimension:
        raise ErreurRequete(f"« dimensions » = {d!r} : entier de 1 à {dimension} attendu")
    return d


def _liste(v: np.ndarray) -> list[float]:
    """Les composantes float32 en nombres Python, écrites au plus court (« 0.017939465 », comme Ollama) : la valeur
    float32 relue est exacte, et le JSON fait moitié moins."""
    return [float(str(x)) for x in np.asarray(v, dtype=np.float32)]


def servir(requete: dict, *, route: str = "/v1/embeddings", encodeur=None) -> dict:
    """
    La réponse à `requete` (JSON déjà décodé) pour `route` (ROUTES : format OpenAI ou Ollama), calculée par `encodeur`
    (actif() par défaut). Lève ErreurRequete (statut 400, 404 ou 503) ; repondre() en fait le corps d'erreur.
    """
    t0 = time.perf_counter_ns()
    format = ROUTES.get(route)
    if format is None:
        raise ErreurRequete(f"route inconnue : {route}", 404)
    if not isinstance(requete, dict):
        raise ErreurRequete("corps JSON : objet attendu")
    enc = encodeur if encodeur is not None else actif()
    if enc is None:
        raise ErreurRequete("aucun modèle d'embeddings chargé dans ce moteur", 503)
    textes, sequences = _entrees(requete, format)
    tronquer = _booleen(requete, "truncate", format == "ollama")
    dimensions = _dimensions(requete, enc.dimension)
    encodage = requete.get("encoding_format") or "float"
    if format == "openai" and encodage not in ("float", "base64"):
        raise ErreurRequete(f"« encoding_format » = {encodage!r} : float ou base64")
    modele = requete.get("model") or getattr(enc, "nom", "")
    try:
        with _VERROU:
            if sequences is None:
                sequences = enc.jetons(textes, tronquer=tronquer)
            elif tronquer:
                sequences = [s[: enc.capacite] for s in sequences]
            vecteurs = enc.encoder_ids(sequences) if sequences else np.zeros((0, enc.dimension), np.float32)
    except TexteTropLong as e:
        raise ErreurRequete(str(e), 400, type="exceed_context_size_error", n_prompt_tokens=e.jetons,
                            n_ctx=e.contexte) from None
    except (TypeError, ValueError) as e:
        raise ErreurRequete(str(e)) from None
    if dimensions is not None:
        vecteurs = normer(vecteurs[:, :dimensions])
    jetons = sum(len(s) for s in sequences)
    if format == "ollama":
        return {"model": modele, "embeddings": [_liste(v) for v in vecteurs],
                "total_duration": time.perf_counter_ns() - t0, "load_duration": 0, "prompt_eval_count": jetons}
    if encodage == "base64":
        donnees = [base64.b64encode(np.ascontiguousarray(v, dtype="<f4").tobytes()).decode("ascii") for v in vecteurs]
    else:
        donnees = [_liste(v) for v in vecteurs]
    return {"object": "list",
            "data": [{"object": "embedding", "index": i, "embedding": d} for i, d in enumerate(donnees)],
            "model": modele, "usage": {"prompt_tokens": jetons, "total_tokens": jetons}}


def repondre(requete, route: str, encodeur=None) -> tuple[int, dict]:
    """(statut HTTP, corps JSON) : servir(), ou l'erreur au format de la route ({"error": {"code", "message", "type"}}
    pour OpenAI, comme llama-server ; {"error": "…"} pour Ollama)."""
    try:
        return 200, servir(requete, route=route, encodeur=encodeur)
    except ErreurRequete as e:
        if ROUTES.get(route) == "ollama":
            return e.statut, {"error": str(e)}
        corps = {"code": e.statut, "message": str(e), "type": "invalid_request_error"}
        corps.update(e.champs)
        return e.statut, {"error": corps}


__all__ = ["ErreurRequete", "MAX_ENTREES", "PREFERENCES", "ROUTES", "VARIABLE", "actif", "charger", "choisir_calcul",
           "decharger", "repondre", "servir"]
