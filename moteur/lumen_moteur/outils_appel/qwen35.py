# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen35 : Qwen3.8 (Flash-Next, CYBER-FROST, 27B, 9B) et tout gabarit qui demande les appels en XML.

Le découpage historique de serveur.py, déplacé tel quel. Jeton par jeton (les balises sont des jetons uniques) :
  <think> … </think>          → réflexion (ouverte d'avance si le prompt finit par « <think> »)
  <tool_call> … </tool_call>  → appel : <function=nom><parameter=clé>valeur</parameter>…</function>
  le reste                    → texte ; les autres jetons spéciaux (fin de tour…) ne s'affichent pas.
Valeurs des paramètres : texte brut, relu en JSON quand le schéma de l'outil annonce un nombre, un booléen, un objet…
Un appel non refermé à la fin est tenté quand même ; un appel illisible est rendu en texte.

Défaut connu, gardé tel quel pour qwen35 (comportement inchangé exigé pour Flash-Next et CYBER-FROST) : un
« </tool_call> » isolé, hors d'un appel, relit le dernier appel et le double (ou envoie un texte vide s'il n'y en a
pas eu). FERMETURE_ISOLEE_IGNOREE = True le corrige ; qwen2, qui hérite de ce découpeur, l'a.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .commun import Analyseur, DecoupeurBase, Evenements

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


class Decoupeur(DecoupeurBase):
    """Reçoit les jetons produits et rend des évènements (« reflexion », texte) / (« texte », texte) / (« outil », appel).
    lire() donne les appels d'un bloc <tool_call>…</tool_call> : XML ici, JSON chez qwen2 (qui hérite du reste)."""

    BALISES = ("<think>", "</think>", "<tool_call>", "</tool_call>")
    FERMETURE_ISOLEE_IGNOREE = False    # voir l'en-tête : False = comportement historique

    def __init__(self, tok, reflexion_ouverte: bool, outils: list[dict] | None):
        super().__init__(tok, "reflexion" if reflexion_ouverte else "texte")
        self.outils = outils
        self.ids = {s: tok.ids.get(s, -1) for s in self.BALISES}
        self._speciaux = set(tok.speciaux.values())

    def lire(self, texte: str) -> list[dict]:
        appel = lire_appel_outil(texte, self.outils)
        return [appel] if appel else []

    def _appels(self) -> Evenements:
        appels = self.lire(self._outil)
        return [("outil", a) for a in appels] if appels else [("texte", self._outil)]

    def ajouter(self, i: int) -> Evenements:
        if i == self.ids["<think>"]:
            return self._changer("reflexion")
        if i == self.ids["</think>"]:
            return self._changer("texte")
        if i == self.ids["<tool_call>"]:
            sortie = self._changer("outil")
            self._outil = ""
            return sortie
        if i == self.ids["</tool_call>"]:
            if self.FERMETURE_ISOLEE_IGNOREE and self.mode != "outil":
                return []                               # « </tool_call> » isolé : rien à refermer
            return self._changer("texte") + self._appels()
        if i in self._speciaux:
            return []                                   # autres jetons spéciaux (fin de tour…) : rien à afficher
        return self._ordinaire(i)

    def finir(self) -> Evenements:
        sortie = self._texte(self._utf8.decode(b"", final=True))
        if self.mode == "outil" and self._outil:        # appel d'outil non refermé : on le tente quand même
            sortie += self._appels()
        return sortie


class Qwen35(Analyseur):
    famille = "qwen35"
    DEBUT = "<|im_start|>"
    ARRETS = ("<|im_end|>", "<|endoftext|>")

    def reglages_reflexion(self, reflexion, niveau):
        # Tels quels, comme avant le registre : enable_thinking et reasoning_effort (« low », « medium », « high » =
        # « xhigh » chez Qwen3.8 ; le 9B n'a pas de niveaux et ignore reasoning_effort)
        return reflexion, niveau

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> Decoupeur:
        return Decoupeur(self.tok, prompt.rstrip("\n").endswith("<think>"), outils)
