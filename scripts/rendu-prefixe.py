# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Rendu des requêtes de Lumen tel que le voit le moteur, SANS modèle ni puce graphique : le gabarit et le tokeniseur
sont ceux de l'en-tête du GGUF (jamais les poids), le rendu est celui du vrai serveur (Serveur.prompt) et la reprise du
cache est celle du vrai générateur (Generateur.generer : instantanés à chaque frontière de message, socles), joué sur
une « architecture » qui ne calcule rien (elle retient seulement les jetons lus). On obtient donc, pour chaque requête,
les mêmes nombres que la ligne « prompt : N jetons dont M repris » du journal du moteur.

Deux usages :

  python scripts/rendu-prefixe.py --jsonl
      Lit une commande JSON par ligne sur l'entrée, écrit une réponse JSON par ligne (scripts/test-prefixe.mjs) :
        {"op": "rendre", "id": "a3", "corps": {…requête OpenAI, telle qu'agent/strata.ts l'envoie au moteur…}}
          → {"id", "jetons", "repris", "commun", "frontieres", "apercu"}
             repris : jetons repris du cache par le vrai générateur (simulation, voir --memoire) ;
             commun : préfixe commun, en jetons, avec la requête rendue juste avant ;
             apercu : le texte de part et d'autre de la première différence avec elle.
        {"op": "comparer", "a": "a2", "b": "a3"} → {"commun", "apercu"} entre deux requêtes déjà rendues ;
        {"op": "reinit"} : cache du moteur vidé (moteur redémarré) ; {"op": "texte", "id"} : le prompt rendu ;
        {"op": "position", "id", "texte"} : jeton où commence ce texte dans le prompt ; {"op": "gabarit"} : le gabarit.

  python scripts/rendu-prefixe.py --serveur 18093 [--journal requetes.jsonl]
      Faux moteur de Lumen qui ENREGISTRE ce qu'il reçoit (pour l'interface lancée sur un port de test, avec
      LUMEN_MOTEUR_URL) : le vrai serveur HTTP, la simulation du cache, et une réponse récitée (une courte réflexion si
      le gabarit l'ouvre, puis « Réponse de test. », ou l'appel d'outil demandé par « [[outil nom {json}]] » dans le
      dernier message de l'utilisateur ; après un résultat d'outil, « Fait. »). Chaque requête : une ligne
      « prompt : N jetons dont M repris (commun avec la précédente : K) » et, avec --journal, la requête et ces nombres.

Options : --modele GGUF (sinon LUMEN_MODELE, sinon Flash-Next IQ3_XXS de ~/modeles-geants), --memoire econome|rapide
(2 ou 4 instantanés de conversation, comme le moteur ; econome par défaut, celui de Lumen sur un Mac de 32 Go).
Lancer avec le Python d'un environnement du moteur (moteur/.venv/bin/python) : numpy, regex et jinja2 suffisent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "moteur"))

import numpy as np  # noqa: E402

from lumen_moteur import outils_appel  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.serveur import Echantillonnage, Serveur, images_des_messages, servir  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

MODELE = os.environ.get(
    "LUMEN_MODELE",
    "~/modeles-geants/flash-next-iq3_xxs/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf",
)
INSTANTANES = {"econome": 2, "rapide": 4}


# ---------- un « modèle » qui ne calcule rien : il retient les jetons lus (assez pour la reprise du générateur)

class EtatFaux:
    def __init__(self, ids: list[int] | None = None):
        self.ids = list(ids or [])
        self.longueur = len(self.ids)

    def copie(self) -> "EtatFaux":
        return EtatFaux(self.ids)


class ArchitectureFausse:
    chemin = ""
    contexte_max = 1 << 22
    mtp = None

    def __init__(self, instantanes: int):
        self.instantanes = instantanes

    def etat_neuf(self) -> EtatFaux:
        return EtatFaux()

    def copier_etat(self, etat: EtatFaux) -> EtatFaux:
        return etat.copie()

    def avancer(self, ids, etat: EtatFaux, images=None):
        etat.ids.extend(int(i) for i in ids)
        etat.longueur = len(etat.ids)
        return [np.zeros(1, dtype=np.float32)]


class Rendu:
    """Gabarit, tokeniseur et cache simulé d'un modèle (en-tête du GGUF seulement)."""

    def __init__(self, modele: str, memoire: str = "econome"):
        chemin = Path(modele).expanduser()
        g = ouvrir(chemin)
        self.meta = g.meta
        g.fermer()
        self.tok = Tokeniseur(self.meta)
        self.gabarit = Gabarit(self.meta)
        self.analyseur = outils_appel.analyseur(self.meta, self.tok)
        self.memoire = memoire
        self.journal: list[str] = []
        self.reinit()
        jetons = self.meta.get("tokenizer.ggml.tokens", [])
        self.pad = next((i for i, t in enumerate(jetons) if t == "<|image_pad|>"), None)

    def reinit(self) -> None:
        """Moteur redémarré : plus aucun instantané ni socle."""
        self.gen = GenerateurLumen(ArchitectureFausse(INSTANTANES[self.memoire]), "simulation", 1 << 22,
                              debut_reponse=self.analyseur.debut_reponse, journal=self.journal.append, mtp="non")
        self.serveur = Serveur(self.gen, self.tok, self.gabarit, self.meta, analyseur=self.analyseur)

    def texte(self, corps: dict) -> str:
        return self.serveur.prompt(corps)

    def jetons(self, corps: dict) -> list[int]:
        """Les jetons du prompt ; chaque <|image_pad|> devient un faux jeton propre à son image (deux images
        différentes ne donnent pas le même préfixe, comme dans le moteur, qui compare leurs empreintes)."""
        ids = self.tok.encoder(self.texte(corps))
        sources = images_des_messages(corps.get("messages") or [])
        if sources and self.pad is not None:
            k = 0
            for j, i in enumerate(ids):
                if i == self.pad and k < len(sources):
                    ids[j] = -1 - int(hashlib.sha1(sources[k].encode()).hexdigest()[:12], 16)
                    k += 1
        return ids

    def socle(self, corps: dict, ids: list[int]) -> int | None:
        """Place du socle intermédiaire demandé par « lumen_socle » (comme le vrai serveur : Serveur.place_socle)."""
        return self.serveur.place_socle(corps, self.texte(corps), ids)

    def repris(self, ids: list[int], socle: int | None = None) -> int:
        """Jetons que le vrai générateur reprendrait de son cache pour ce prompt (et ce qu'il garde pour la suite)."""
        it = self.gen.generer(ids, 1, Echantillonnage(temperature=0.0), set(), socle=socle)
        next(it, None)
        it.close()
        return int(self.gen.reutilises)

    def frontieres(self, ids: list[int]) -> list[int]:
        d = self.analyseur.debut_reponse
        return [i for i, x in enumerate(ids) if x == d]

    def apercu(self, a: list[int], b: list[int], n: int) -> dict:
        """Le texte de part et d'autre de la première différence (n = préfixe commun)."""
        def dec(ids):
            return self.tok.decoder([i for i in ids if i >= 0])
        return {"avant": dec(a[max(0, n - 40):n]), "ancien": dec(a[n:n + 40]), "nouveau": dec(b[n:n + 40])}


def commun(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ---------- --jsonl : commandes du test

def boucle_jsonl(r: Rendu) -> None:
    rendus: dict[str, list[int]] = {}
    precedent: list[int] | None = None
    for ligne in sys.stdin:
        ligne = ligne.strip()
        if not ligne:
            continue
        try:
            c = json.loads(ligne)
            op = c.get("op")
            if op == "reinit":
                r.reinit()
                precedent = None
                sortie = {"ok": True}
            elif op == "rendre":
                ids = r.jetons(c["corps"])
                rendus[str(c.get("id"))] = ids
                k = commun(precedent, ids) if precedent is not None else 0
                socle = r.socle(c["corps"], ids)
                sortie = {"id": c.get("id"), "jetons": len(ids), "repris": r.repris(ids, socle), "commun": k,
                          "socle": socle,
                          "frontieres": r.frontieres(ids),
                          **({"apercu": r.apercu(precedent, ids, k)} if precedent is not None else {})}
                precedent = ids
            elif op == "comparer":
                a, b = rendus[str(c["a"])], rendus[str(c["b"])]
                k = commun(a, b)
                sortie = {"commun": k, "apercu": r.apercu(a, b, k), "jetons_a": len(a), "jetons_b": len(b)}
            elif op == "gabarit":
                sortie = {"gabarit": r.meta.get("tokenizer.chat_template", "")}
            elif op == "position":
                # Jeton où commence `texte` dans le prompt rendu (première occurrence ; -1 s'il n'y est pas)
                prompt = r.tok.decoder([i for i in rendus[str(c["id"])] if i >= 0])
                k = prompt.find(c["texte"])
                sortie = {"position": len(r.tok.encoder(prompt[:k])) if k >= 0 else -1}
            elif op == "texte":
                sortie = {"texte": r.tok.decoder([i for i in rendus[str(c["id"])] if i >= 0])}
            else:
                sortie = {"erreur": f"commande inconnue : {op}"}
        except Exception as e:  # une requête illisible ne doit pas arrêter le test
            sortie = {"erreur": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(sortie, ensure_ascii=False) + "\n")
        sys.stdout.flush()


# ---------- --serveur : faux moteur qui enregistre

OUTIL_DEMANDE = re.compile(r"\[\[outil\s+(\w+)\s*(\{.*?\})?\]\]", re.S)


class GenerateurEnregistreur:
    """Protocole Generateur de serveur.py : simule la reprise du cache, note la requête, puis récite une réponse."""

    def __init__(self, r: Rendu, nom: str, journal: Path | None):
        self.r, self.nom, self.journal = r, nom, journal
        self.contexte = 1 << 20
        self.chemin_modele = ""
        self.reutilises = 0
        self.precedent: list[int] | None = None
        self.corps: dict = {}
        self.verrou = threading.Lock()

    def reponse(self, ids: list[int]) -> str:
        msgs = self.corps.get("messages") or []
        dernier = msgs[-1] if msgs else {}
        reflexion = self.r.tok.decoder(ids[-4:]).rstrip("\n").endswith("<think>")
        debut = "Je réfléchis brièvement à la demande.\n</think>\n\n" if reflexion else ""
        if dernier.get("role") == "tool":
            return debut + "Fait.<|im_end|>"
        texte = dernier.get("content") if isinstance(dernier.get("content"), str) else ""
        m = OUTIL_DEMANDE.search(texte or "")
        if m and dernier.get("role") == "user":
            args = json.loads(m.group(2) or "{}")
            params = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in args.items())
            return debut + f"<tool_call>\n<function={m.group(1)}>\n{params}</function>\n</tool_call><|im_end|>"
        return debut + "Réponse de test.<|im_end|>"

    def generer(self, ids, max_jetons, ech, arret, images=None, injection=None):
        with self.verrou:
            ids = list(ids)
            repris = self.r.repris(ids)
            self.reutilises = repris
            k = commun(self.precedent, ids) if self.precedent is not None else 0
            ligne = f"prompt : {len(ids)} jetons dont {repris} repris (commun avec la précédente : {k})"
            print(ligne, flush=True)
            if self.journal:
                with self.journal.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"quand": time.time(), "jetons": len(ids), "repris": repris, "commun": k,
                                        "apercu": self.r.apercu(self.precedent or [], ids, k), "corps": self.corps},
                                       ensure_ascii=False) + "\n")
            self.precedent = ids
            sortie = self.r.tok.encoder(self.reponse(ids))
        for n, i in enumerate(sortie):
            if n >= max_jetons:
                return
            yield i


class ServeurEnregistreur(Serveur):
    def completer(self, corps: dict):
        self.gen.corps = corps
        return super().completer(corps)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", default=MODELE)
    p.add_argument("--memoire", choices=sorted(INSTANTANES), default="econome")
    p.add_argument("--jsonl", action="store_true")
    p.add_argument("--serveur", type=int)
    p.add_argument("--nom", default="lumen-faux-prefixe")
    p.add_argument("--journal")
    a = p.parse_args()
    r = Rendu(a.modele, a.memoire)
    if a.serveur:
        gen = GenerateurEnregistreur(r, a.nom, Path(a.journal) if a.journal else None)
        http = servir(ServeurEnregistreur(gen, r.tok, r.gabarit, r.meta, analyseur=r.analyseur), "127.0.0.1", a.serveur)
        print(f"Prêt : http://127.0.0.1:{a.serveur}/v1 (faux moteur « {a.nom} » qui enregistre)", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            http.shutdown()
        return
    boucle_jsonl(r)


if __name__ == "__main__":
    main()
