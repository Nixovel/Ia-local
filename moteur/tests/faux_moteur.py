# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Faux moteur pour tester Lumen sans modèle réel ni puce graphique : le vrai serveur (serveur.py, même API que Strata)
avec un générateur qui récite une phrase. Il ne lit que l'en-tête du GGUF (jetons et gabarit), jamais les poids.

  .venv/bin/python tests/faux_moteur.py --port 18081 --nom lumen-… [--delai 3] [--pause 0.02] [--detache] [--fichier-pid F]
                                        [--memoire rapide|econome|auto] [--plan PLAN.json]

  --delai       attente avant d'écouter, comme le chargement du vrai modèle ;
  --pause       attente entre deux jetons (génération lente) ;
  --detache     lance le serveur en arrière-plan, attend qu'il réponde puis rend la main (comme « strata launch --no-tui ») ;
  --fichier-pid y écrit le numéro du processus serveur (pour une commande d'arrêt « kill $(cat F) ») ;
  --memoire     réglage de mémoire annoncé dans /props (« lumen_memoire »), comme le vrai moteur ; à défaut, la variable
                d'environnement LUMEN_MEMOIRE (rien n'est annoncé sans l'une ni l'autre) ;
  --plan        fichier JSON du plan de placement que /props annonce (« lumen_plan »), comme le fera le vrai moteur sur
                PC (lot C3) ; absent ou introuvable : aucun plan.

Variable LUMEN_FAUX_PROPS_MUET : tant que le fichier qu'elle nomme existe, /props ne répond pas (connexion fermée sans
réponse), comme un moteur trop occupé pour répondre.

Variable LUMEN_FAUX_SANS_AUTO : si elle vaut 1, ou nomme un fichier qui existe, POST /lumen/memoire {"memoire": "auto"}
répond 400, comme un moteur d'avant le réglage « auto » (Lumen doit alors passer en « econome »).

Appels d'outils : « [[outil nom {json}]] » (une ou plusieurs fois) dans le dernier message de l'utilisateur fait écrire
ces appels, à la suite, au format du modèle (un à un dans le flux, comme le vrai moteur) ; après leurs résultats, la
réponse est « Fait. ».

Utilisé par scripts/test-moteurs.mjs (démarrage et arrêt automatiques des moteurs par Lumen).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.serveur import Serveur, servir  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

MODELE = os.environ.get(
    "LUMEN_MODELE",
    "~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf",
)


class FauxGenerateur:
    reutilises = 0

    def __init__(self, tok: Tokeniseur, nom: str, contexte: int, chemin: str, pause: float, memoire: str | None = None):
        self.tok, self.nom, self.contexte, self.chemin_modele, self.pause = tok, nom, contexte, chemin, pause
        self.memoire = memoire                           # lu par Serveur.props() (« lumen_memoire »)
        self.changements = 0                             # réglages de mémoire appliqués à chaud (POST /lumen/memoire)

    def changer_memoire(self, memoire: str) -> dict:
        """Comme le vrai moteur (POST /lumen/memoire) : réglage changé à chaud (« rapide », « econome » ou « auto »),
        sans redémarrer. La route échoue si la variable LUMEN_FAUX_MEMOIRE_ECHEC vaut 1, ou nomme un fichier qui existe
        (Lumen doit alors redémarrer le moteur, en secours) ; « auto » seul répond 400 avec LUMEN_FAUX_SANS_AUTO."""
        panne = os.environ.get("LUMEN_FAUX_MEMOIRE_ECHEC", "")
        if panne == "1" or (panne and os.path.exists(panne)):
            raise NotImplementedError("réglage à chaud désactivé (LUMEN_FAUX_MEMOIRE_ECHEC)")
        sans_auto = os.environ.get("LUMEN_FAUX_SANS_AUTO", "")
        if memoire == "auto" and (sans_auto == "1" or (sans_auto and os.path.exists(sans_auto))):
            raise ValueError("réglage de mémoire « auto » inconnu (LUMEN_FAUX_SANS_AUTO : moteur d'avant ce réglage)")
        self.memoire = memoire
        self.changements += 1
        return {"changements": self.changements}

    def reponse(self, prompt: str) -> str:
        """« Bonjour de … ! », ou les appels « [[outil nom {json}]] » du dernier message de l'utilisateur (« Fait. » après
        leurs résultats)."""
        dernier = prompt.rsplit("<|im_start|>user", 1)[-1]
        if "<tool_response>" in dernier:
            return "Fait."
        appels = re.findall(r"\[\[outil\s+(\w+)\s*(\{.*?\})?\]\]", dernier, re.S)
        if not appels:
            return f"Bonjour de {self.nom} !"
        blocs = []
        for nom, brut in appels:
            args = json.loads(brut or "{}")
            params = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in args.items())
            blocs.append(f"<tool_call>\n<function={nom}>\n{params}</function>\n</tool_call>")
        return "\n".join(blocs)

    def generer(self, ids, max_jetons, ech, arret):
        # Réflexion ouverte par le gabarit (« <think> » en fin de prompt) : une courte réflexion, puis la réponse
        prompt = self.tok.decoder(ids)
        reflexion = prompt.rstrip("\n").endswith("<think>")
        texte = ("Je réfléchis.\n</think>\n\n" if reflexion else "") + f"{self.reponse(prompt)}<|im_end|>"
        for n, i in enumerate(self.tok.encoder(texte)):
            if n >= max_jetons:
                return
            if self.pause:
                time.sleep(self.pause)
            yield i


class FauxServeur(Serveur):
    """Le vrai serveur ; /props annonce en plus le plan de placement de --plan (« lumen_plan »), s'il y en a un."""

    def __init__(self, *args, plan: dict | None = None, **kw):
        super().__init__(*args, **kw)
        self.plan = plan

    def props(self) -> dict:
        muet = os.environ.get("LUMEN_FAUX_PROPS_MUET", "")
        if muet and Path(muet).exists():
            raise ConnectionAbortedError("/props muet (LUMEN_FAUX_PROPS_MUET)")
        d = super().props()
        if self.plan is not None:
            d["lumen_plan"] = self.plan
        return d


def _detacher(a: argparse.Namespace) -> None:
    """Lance le serveur dans sa propre session, attend qu'il réponde, puis rend la main (code 0), comme Strata."""
    args = [x for x in sys.argv[1:] if x != "--detache"]
    enfant = subprocess.Popen([sys.executable, __file__, *args], start_new_session=True, stdin=subprocess.DEVNULL)
    limite = time.time() + a.delai + 30
    while time.time() < limite:
        if enfant.poll() is not None:
            print(f"le serveur s'est arrêté (code {enfant.returncode})", flush=True)
            sys.exit(1)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=1):
                print(f"Serveur prêt : http://127.0.0.1:{a.port}/v1", flush=True)
                return
        except OSError:
            time.sleep(0.2)
    print("le serveur n'a pas répondu à temps", flush=True)
    sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--nom", required=True, help="nom annoncé dans /v1/models")
    p.add_argument("--modele", default=MODELE, help="GGUF dont on lit seulement l'en-tête (jetons, gabarit)")
    p.add_argument("--contexte", type=int, default=32768)
    p.add_argument("--delai", type=float, default=0.0)
    p.add_argument("--pause", type=float, default=0.0)
    p.add_argument("--detache", action="store_true")
    p.add_argument("--fichier-pid")
    p.add_argument("--memoire", choices=["rapide", "econome", "auto"], default=os.environ.get("LUMEN_MEMOIRE") or None)
    p.add_argument("--plan", help="plan de placement annoncé dans /props (JSON)")
    a = p.parse_args()
    if a.detache:
        return _detacher(a)

    t0 = time.perf_counter()
    if a.fichier_pid:
        Path(a.fichier_pid).write_text(str(os.getpid()))
    chemin = Path(a.modele).expanduser()
    m = ouvrir(chemin)
    tok, gabarit = Tokeniseur(m.meta), Gabarit(m.meta)
    m.fermer()
    time.sleep(a.delai)                                  # « chargement » : un arrêt pendant ce temps est immédiat
    # Comme le vrai moteur : Ctrl-C et arrêt bloqués avant de lancer les fils du serveur, puis attendus ici
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    gen = FauxGenerateur(tok, a.nom, a.contexte, str(chemin), a.pause, a.memoire)
    plan = json.loads(Path(a.plan).read_text()) if a.plan and Path(a.plan).is_file() else None
    http = servir(FauxServeur(gen, tok, gabarit, m.meta, plan=plan), "127.0.0.1", a.port)
    print(f"Prêt en {time.perf_counter() - t0:.0f} s : http://127.0.0.1:{a.port}/v1 (modèle « {a.nom} », faux moteur)", flush=True)
    signal.sigwait({signal.SIGINT, signal.SIGTERM})
    http.shutdown()
    if a.fichier_pid:
        Path(a.fichier_pid).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
