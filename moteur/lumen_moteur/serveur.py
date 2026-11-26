# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Serveur HTTP du moteur, compatible avec le sous-ensemble de l'API OpenAI qu'utilise Lumen (comme Strata) :
  GET  /v1/models, /props, /health
  POST /v1/chat/completions  (flux SSE ou réponse unique ; réflexion séparée ; appels d'outils)

La génération elle-même est fournie par un « générateur » (voir Generateur) : notre moteur, ou un faux
générateur pour les tests. Le serveur s'occupe du reste : gabarit, jetons, découpage de la sortie.

Découpage de la sortie, jeton par jeton (les balises sont des jetons uniques chez Qwen3.8) :
  <think> … </think>          → reasoning_content
  <tool_call> … </tool_call>  → tool_calls (format XML du modèle : <function=nom><parameter=clé>valeur</parameter>)
  le reste                    → content
"""
from __future__ import annotations

import codecs
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator, Protocol

from .gabarit import Gabarit
from .tokeniseur import Tokeniseur


@dataclass
class Echantillonnage:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    graine: int | None = None


class Generateur(Protocol):
    nom: str                 # nom du modèle annoncé dans /v1/models
    contexte: int            # nombre maximal de jetons (prompt + réponse)
    chemin_modele: str
    reutilises: int          # jetons du dernier prompt repris d'un cache (au lieu d'être relus)

    def generer(self, ids: list[int], max_jetons: int, ech: Echantillonnage, arret: set[int]) -> Iterator[int]:
        """Lit le prompt `ids` puis produit les jetons un par un, jusqu'à un jeton d'arrêt (inclus) ou max_jetons."""
        ...


# ---------- découpage de la sortie

_RE_FONCTION = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.S)
_RE_PARAMETRE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def lire_appel_outil(texte: str, outils: list[dict] | None) -> dict | None:
    """« <function=meteo>\\n<parameter=ville>\\nLyon\\n</parameter>\\n</function> » → {"name", "arguments": dict}."""
    m = _RE_FONCTION.search(texte)
    if not m:
        return None
    nom = m.group(1).strip()
    types = {}
    for o in outils or []:
        f = o.get("function", o)
        if f.get("name") == nom:
            types = {k: (v or {}).get("type") for k, v in ((f.get("parameters") or {}).get("properties") or {}).items()}
    arguments: dict[str, Any] = {}
    for cle, valeur in _RE_PARAMETRE.findall(m.group(2)):
        cle = cle.strip()
        if types.get(cle) in ("integer", "number", "boolean", "object", "array", "null"):
            try:
                arguments[cle] = json.loads(valeur)
                continue
            except ValueError:
                pass
        arguments[cle] = valeur
    return {"name": nom, "arguments": arguments}


class Decoupeur:
    """Reçoit les jetons produits et rend des évènements (« reflexion », texte) / (« texte », texte) / (« outil », appel)."""

    def __init__(self, tok: Tokeniseur, reflexion_ouverte: bool, outils: list[dict] | None):
        self.tok, self.outils = tok, outils
        self.mode = "reflexion" if reflexion_ouverte else "texte"
        self.ids = {s: tok.ids[s] for s in ("<think>", "</think>", "<tool_call>", "</tool_call>")}
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._debut = True          # début d'un segment : on saute les espaces et retours à la ligne
        self._retenue = ""          # espaces de fin retenus : envoyés seulement si du texte suit
        self._outil = ""

    def _texte(self, morceau: str) -> list[tuple[str, Any]]:
        if self.mode == "outil":
            self._outil += morceau
            return []
        if self._debut:
            morceau = morceau.lstrip()
            if not morceau:
                return []
            self._debut = False
        morceau = self._retenue + morceau
        coeur = morceau.rstrip()
        self._retenue = morceau[len(coeur):]
        return [(self.mode, coeur)] if coeur else []

    def _changer(self, mode: str) -> list[tuple[str, Any]]:
        sortie = self._texte(self._utf8.decode(b"", final=True))
        self._utf8.reset()
        self.mode, self._debut, self._retenue = mode, True, ""
        return sortie

    def ajouter(self, i: int) -> list[tuple[str, Any]]:
        if i == self.ids["<think>"]:
            return self._changer("reflexion")
        if i == self.ids["</think>"]:
            return self._changer("texte")
        if i == self.ids["<tool_call>"]:
            sortie = self._changer("outil")
            self._outil = ""
            return sortie
        if i == self.ids["</tool_call>"]:
            sortie = self._changer("texte")
            appel = lire_appel_outil(self._outil, self.outils)
            return sortie + ([("outil", appel)] if appel else [("texte", self._outil)])
        if i in self.tok.speciaux.values():
            return []                                   # autres jetons spéciaux (fin de tour…) : rien à afficher
        return self._texte(self._utf8.decode(self.tok.octets([i])))

    def finir(self) -> list[tuple[str, Any]]:
        sortie = self._texte(self._utf8.decode(b"", final=True))
        if self.mode == "outil" and self._outil:        # appel d'outil non refermé : on le tente quand même
            appel = lire_appel_outil(self._outil, self.outils)
            sortie.append(("outil", appel) if appel else ("texte", self._outil))
        return sortie


# ---------- requêtes

def _messages_pour_gabarit(messages: list[dict]) -> list[dict]:
    """OpenAI → gabarit : les arguments d'outils (chaîne JSON chez OpenAI) deviennent des dictionnaires."""
    sortie = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            appels = []
            for a in m["tool_calls"]:
                f = dict(a.get("function", a))
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"] or "{}")
                    except ValueError:
                        f["arguments"] = {}
                appels.append({**a, "function": f, **f})
            m["tool_calls"] = appels
        sortie.append(m)
    return sortie


def empreinte_octets() -> int:
    """Empreinte physique du processus (ri_phys_footprint de proc_pid_rusage, macOS), comme le « Mémoire » du
    Moniteur d'activité : compte la mémoire de la puce graphique de MLX, que la RSS sous-estime. 0 si inconnue."""
    try:
        import ctypes
        import struct

        tampon = ctypes.create_string_buffer(512)
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, tampon) != 0:
            return 0
        return struct.unpack_from("<Q", tampon, 16 + 7 * 8)[0]      # rusage_info_v4 : 8e champ après l'uuid
    except (OSError, AttributeError):
        return 0


class Serveur:
    def __init__(self, gen: Generateur, tok: Tokeniseur, gabarit: Gabarit, meta: dict):
        self.gen, self.tok, self.gabarit, self.meta = gen, tok, gabarit, meta
        self.arret = {tok.ids["<|im_end|>"], tok.ids["<|endoftext|>"]}
        self._verrou = threading.Lock()                 # une génération à la fois

    # Réponse de /props : ce que lit agent/strata.ts (gabarit, fichier, capacités)
    def props(self) -> dict:
        return {
            "model_alias": self.gen.nom,
            "model_path": self.gen.chemin_modele,
            "chat_template": self.meta.get("tokenizer.chat_template", ""),
            "chat_template_caps": {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True},
            "modalities": {"vision": False},
            "default_generation_settings": {"n_ctx": self.gen.contexte},
            "build_info": "Lumen moteur",
            # Réglage de mémoire du moteur (« rapide » ou « econome ») : Lumen le compare au réglage choisi
            "lumen_memoire": getattr(getattr(self.gen, "modele", None), "memoire", None)
                             or getattr(self.gen, "memoire", None),
            # Empreinte mémoire réelle du processus (octets), que Lumen affiche dans /api/ps
            "lumen_empreinte_octets": empreinte_octets(),
        }

    def modeles(self) -> dict:
        return {"object": "list", "data": [{
            "id": self.gen.nom, "object": "model", "owned_by": "lumen", "status": {"value": "loaded"},
            "context_length": self.gen.contexte, "max_model_len": self.gen.contexte,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }]}

    def completer(self, corps: dict) -> Iterator[dict]:
        """Rend les évènements d'une réponse : {"reflexion"|"texte": str}, {"outil": appel}, puis {"fin": …}."""
        kw = corps.get("chat_template_kwargs") or {}
        outils = corps.get("tools") or None
        prompt = self.gabarit.rendre(
            _messages_pour_gabarit(corps.get("messages") or []), outils=outils,
            reflexion=kw.get("enable_thinking"), niveau=kw.get("reasoning_effort"),
            garder_reflexions=kw.get("preserve_thinking"),
        )
        ids = self.tok.encoder(prompt)
        reste = self.gen.contexte - len(ids)
        if reste <= 0:
            raise ValueError(f"le prompt ({len(ids)} jetons) dépasse le contexte ({self.gen.contexte})")
        max_jetons = min(int(corps.get("max_tokens") or corps.get("max_completion_tokens") or reste), reste)
        ech = Echantillonnage(
            temperature=float(corps.get("temperature", 0.6)), top_p=float(corps.get("top_p", 0.95)),
            top_k=int(corps.get("top_k", 20)), graine=corps.get("seed"),
        )
        decoupe = Decoupeur(self.tok, prompt.rstrip("\n").endswith("<think>"), outils)
        n, raison = 0, "length"
        with self._verrou:
            for i in self.gen.generer(ids, max_jetons, ech, self.arret):
                n += 1
                if i in self.arret:
                    raison = "stop"
                    break
                for genre, valeur in decoupe.ajouter(i):
                    yield {genre: valeur}
            else:
                raison = "length" if n >= max_jetons else "stop"
            for genre, valeur in decoupe.finir():
                yield {genre: valeur}
        yield {"fin": raison, "jetons_prompt": len(ids), "jetons_sortie": n, "reutilises": self.gen.reutilises}


# ---------- HTTP

def _gestionnaire(serveur: Serveur):
    class Gestionnaire(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):                    # pas de journal à chaque requête
            pass

        def _json(self, statut: int, donnees: Any):
            corps = json.dumps(donnees, ensure_ascii=False).encode()
            self.send_response(statut)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_GET(self):
            chemin = self.path.split("?")[0]
            if chemin == "/v1/models":
                return self._json(200, serveur.modeles())
            if chemin == "/props":
                return self._json(200, serveur.props())
            if chemin == "/health":
                return self._json(200, {"status": "ok"})
            self._json(404, {"error": {"message": f"route inconnue : {chemin}"}})

        def do_POST(self):
            if self.path.split("?")[0] != "/v1/chat/completions":
                return self._json(404, {"error": {"message": "route inconnue"}})
            try:
                corps = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._json(400, {"error": {"message": "JSON invalide"}})
            ident, cree, modele = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), serveur.gen.nom
            try:
                evenements = serveur.completer(corps)
                if corps.get("stream"):
                    self._flux(evenements, corps, ident, cree, modele)
                else:
                    self._unique(evenements, ident, cree, modele)
            except (BrokenPipeError, ConnectionResetError):
                pass                                       # le client est parti (bouton « Arrêter ») : on s'arrête
            except ValueError as e:
                self._json(400, {"error": {"message": str(e)}})

        def _flux(self, evenements, corps, ident, cree, modele):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def envoyer(donnees: dict):
                self.wfile.write(f"data: {json.dumps(donnees, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            def morceau(delta: dict, fin: str | None = None):
                envoyer({"id": ident, "object": "chat.completion.chunk", "created": cree, "model": modele,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]})

            morceau({"role": "assistant", "content": ""})
            nb_outils = 0
            for ev in evenements:
                if "reflexion" in ev:
                    morceau({"reasoning_content": ev["reflexion"]})
                elif "texte" in ev:
                    morceau({"content": ev["texte"]})
                elif "outil" in ev:
                    a = ev["outil"]
                    morceau({"tool_calls": [{"index": nb_outils, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                                             "function": {"name": a["name"], "arguments": json.dumps(a["arguments"], ensure_ascii=False)}}]})
                    nb_outils += 1
                elif "fin" in ev:
                    morceau({}, "tool_calls" if nb_outils else ev["fin"])
                    if (corps.get("stream_options") or {}).get("include_usage"):
                        envoyer({"id": ident, "object": "chat.completion.chunk", "created": cree, "model": modele, "choices": [],
                                 "usage": {"prompt_tokens": ev["jetons_prompt"], "completion_tokens": ev["jetons_sortie"],
                                           "total_tokens": ev["jetons_prompt"] + ev["jetons_sortie"],
                                           "prompt_tokens_details": {"cached_tokens": ev["reutilises"]}}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def _unique(self, evenements, ident, cree, modele):
            texte, reflexion, appels, fin = "", "", [], {}
            for ev in evenements:
                texte += ev.get("texte", "")
                reflexion += ev.get("reflexion", "")
                if "outil" in ev:
                    a = ev["outil"]
                    appels.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                                   "function": {"name": a["name"], "arguments": json.dumps(a["arguments"], ensure_ascii=False)}})
                if "fin" in ev:
                    fin = ev
            message: dict[str, Any] = {"role": "assistant", "content": texte}
            if reflexion:
                message["reasoning_content"] = reflexion
            if appels:
                message["tool_calls"] = appels
            self._json(200, {
                "id": ident, "object": "chat.completion", "created": cree, "model": modele,
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if appels else fin.get("fin", "stop")}],
                "usage": {"prompt_tokens": fin.get("jetons_prompt", 0), "completion_tokens": fin.get("jetons_sortie", 0),
                          "total_tokens": fin.get("jetons_prompt", 0) + fin.get("jetons_sortie", 0),
                          "prompt_tokens_details": {"cached_tokens": fin.get("reutilises", 0)}},
            })

    return Gestionnaire


def servir(serveur: Serveur, hote: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Démarre le serveur HTTP (dans un fil séparé) et le renvoie ; .shutdown() pour l'arrêter."""
    http = ThreadingHTTPServer((hote, port), _gestionnaire(serveur))
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    return http
