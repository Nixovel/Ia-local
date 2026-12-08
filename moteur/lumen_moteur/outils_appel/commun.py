# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Briques communes des analyseurs de sortie (un par famille, registre dans __init__.py).

  - Analyseur : ce que le serveur et le générateur demandent à une famille : jetons d'arrêt, jeton de frontière de
    message (debut_reponse, pour les instantanés de conversation), réglages de réflexion transmis au gabarit, et le
    découpeur d'une réponse ;
  - DecoupeurBase : décodage UTF-8 au fil des jetons (un caractère peut être coupé entre deux jetons) et segments
    sans blancs aux bords : le découpage historique de Qwen3.8, inchangé. Un mode autre que « texte » et
    « reflexion » (appel d'outil en cours, en-tête…) accumule le texte dans `_outil` sans rien montrer ;
  - lecture des appels écrits en JSON : {"name", "arguments" | "parameters" | "args"}, ou {"function": {…}}.

Un découpeur rend des évènements (« texte », str), (« reflexion », str) et (« outil », {"name", "arguments": dict}).
"""
from __future__ import annotations

import codecs
import json
from typing import Any

VISIBLES = ("texte", "reflexion")          # modes montrés tels quels ; les autres retiennent leur texte
Evenements = list[tuple[str, Any]]


class DecoupeurBase:
    def __init__(self, tok, mode: str = "texte"):
        self.tok, self.mode = tok, mode
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._debut = True          # début d'un segment : on saute les espaces et retours à la ligne
        self._retenue = ""          # espaces de fin retenus : envoyés seulement si du texte suit
        self._outil = ""            # texte d'un mode caché (appel d'outil en cours…)

    def _texte(self, morceau: str) -> Evenements:
        if self.mode not in VISIBLES:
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

    def _changer(self, mode: str) -> Evenements:
        sortie = self._texte(self._utf8.decode(b"", final=True))
        self._utf8.reset()
        self.mode, self._debut, self._retenue = mode, True, ""
        return sortie

    def _ordinaire(self, i: int) -> Evenements:
        """Un jeton ordinaire : ses octets passent par le décodeur, puis par le mode en cours."""
        return self._texte(self._utf8.decode(self.tok.octets([i])))

    def ajouter(self, i: int) -> Evenements:
        raise NotImplementedError

    def finir(self) -> Evenements:
        raise NotImplementedError


class Analyseur:
    """Une famille de modèles, vue par le serveur. Les sous-classes donnent DEBUT, ARRETS et decoupeur()."""

    famille = "?"
    DEBUT: str | None = None          # jeton qui ouvre un message : frontière des instantanés de generateur.py
    ARRETS: tuple[str, ...] = ()      # jetons qui arrêtent la génération (plus la fin de texte de l'en-tête)
    FIN_REFLEXION: str | None = "</think>"     # jeton qui referme la réflexion (plafond, « Répondre directement »)

    def __init__(self, tok, meta: dict | None = None):
        self.tok, self.meta = tok, meta or {}
        ids = tok.ids
        self.debut_reponse: int | None = ids.get(self.DEBUT) if self.DEBUT else None
        self.arrets: set[int] = {ids[j] for j in self.ARRETS if j in ids}
        for cle in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"):
            v = self.meta.get(cle)
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                self.arrets.add(v)
        self.source_gabarit: str = self.meta.get("tokenizer.chat_template") or ""

    def fin_reflexion(self) -> int | None:
        """Le jeton qui referme la réflexion (FIN_REFLEXION), s'il est dans le vocabulaire ; None : le moteur ne sait pas
        refermer la réflexion de cette famille (plafond et « Répondre directement » ignorés : Lumen coupe lui-même)."""
        return self.tok.ids.get(self.FIN_REFLEXION) if self.FIN_REFLEXION else None

    def reglages_reflexion(self, reflexion: bool | None, niveau: str | None) -> tuple[bool | None, str | None]:
        """Réflexion demandée (think : booléen ou niveau) → (enable_thinking, reasoning_effort) pour le gabarit.
        Par défaut : seulement les variables que le gabarit lit ; None = ne rien transmettre."""
        return (reflexion if "enable_thinking" in self.source_gabarit else None,
                niveau if "reasoning_effort" in self.source_gabarit else None)

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurBase:
        """Le découpeur d'une réponse ; `prompt` dit où le gabarit s'est arrêté (réflexion déjà ouverte…)."""
        raise NotImplementedError


# ---------- appels écrits en JSON

def noms_outils(outils: list[dict] | None) -> set[str]:
    """Noms des outils proposés (format OpenAI {"type": "function", "function": {…}} ou {"name": …})."""
    noms = set()
    for o in outils or []:
        f = o.get("function", o) if isinstance(o, dict) else {}
        if isinstance(f, dict) and isinstance(f.get("name"), str):
            noms.add(f["name"])
    return noms


def appel_json(objet: Any, noms: set[str] | None = None) -> dict | None:
    """{"name": …, "arguments" | "parameters" | "args": {…}} (ou {"function": {…}}) → {"name", "arguments": dict} ;
    None si ce n'est pas un appel. noms : si donné, le nom doit en faire partie (comme Ollama pour Llama 3, qui ne
    reconnaît que les outils proposés). Des arguments en chaîne JSON (forme OpenAI) sont relus."""
    if not isinstance(objet, dict):
        return None
    f = objet["function"] if isinstance(objet.get("function"), dict) else objet
    nom = f.get("name")
    if not isinstance(nom, str) or not nom.strip() or (noms is not None and nom not in noms):
        return None
    args = next((f[k] for k in ("arguments", "parameters", "args") if k in f), {})
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return {"name": nom, "arguments": args}


def objets_json(texte: str) -> list | None:
    """Suite de valeurs JSON séparées par des blancs, « ; » ou « , » → liste ; None si le texte n'est pas que cela."""
    lecteur, i, n, objets = json.JSONDecoder(), 0, len(texte), []
    while True:
        while i < n and (texte[i].isspace() or texte[i] in ";,"):
            i += 1
        if i >= n:
            return objets
        try:
            objet, i = lecteur.raw_decode(texte, i)
        except ValueError:
            return None
        objets.append(objet)


def appels_json(texte: str, noms: set[str] | None = None) -> list[dict]:
    """Tous les appels d'un bloc de JSON (un objet, plusieurs, ou une liste) ; [] si un seul morceau n'en est pas un."""
    objets = objets_json(texte)
    if not objets:
        return []
    appels = []
    for objet in objets:
        for x in objet if isinstance(objet, list) else [objet]:
            a = appel_json(x, noms)
            if a is None:
                return []
            appels.append(a)
    return appels
