# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
deepseek : DeepSeek V2, V2.5, V3, R1 (architecture deepseek2) et les distillations de R1 sur Qwen ou Llama (leur
vocabulaire a <｜User｜> et <｜Assistant｜>). Les balises sont des jetons ; ｜ est la barre pleine chasse (U+FF5C) et ▁
le « ▁ » de SentencePiece (U+2581).

  <think> … </think>                                         → réflexion (R1 ; ouverte d'avance si le prompt finit par
                                                               « <think> », comme le gabarit du premier R1)
  <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>list_dir
  ```json
  {"path": "~"}
  ```<｜tool▁call▁end｜> … <｜tool▁calls▁end｜>                     → appels (V2.5, V3, R1 : un bloc par appel)
  <｜tool▁call▁begin｜>list_dir<｜tool▁sep｜>{"path": "~"}<｜tool▁call▁end｜>
                                                             → appel (V3.1 : le nom avant <｜tool▁sep｜>, JSON nu)
  le reste                                                   → texte

Rien d'un appel n'est montré avant <｜tool▁call▁end｜> ; un appel non refermé à la fin est tenté quand même ; illisible,
il est rendu en texte. DeepSeek-V2-Lite-Chat n'a ni outils ni réflexion : son texte passe tel quel.
Arrêts : <｜end▁of▁sentence｜>, <｜User｜> (le modèle écrirait le tour de l'utilisateur), <｜tool▁outputs▁begin｜> (il
inventerait le résultat d'un outil). Frontière des instantanés : <｜User｜>.

Les gabarits officiels ne décrivent pas les outils au modèle (ni V2.5, ni V3, ni R1) : c'est au message système de le
faire. Ils collent les arguments des appels passés à du texte : gabarit.py les y écrit en JSON (voir son en-tête).
"""
from __future__ import annotations

import json

from .commun import Analyseur, DecoupeurBase, Evenements

APPELS_DEBUT, APPELS_FIN = "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"
APPEL_DEBUT, APPEL_FIN, SEPARATEUR = "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>"


def lire_appel_deepseek(avant: str, apres: str) -> dict | None:
    """Ce qui entoure <｜tool▁sep｜> → {"name", "arguments": dict} ; None si illisible.
    V2.5, V3, R1 : avant = « function », apres = « nom\\n```json\\n{…}\\n``` » ; V3.1 : avant = nom, apres = « {…} »."""
    avant = avant.strip()
    if avant in ("function", ""):
        nom, _, reste = apres.lstrip().partition("\n")
    else:
        nom, reste = avant, apres
    nom, reste = nom.strip(), reste.strip()
    if reste.startswith("```"):
        reste = reste[3:]
        if reste.startswith("json"):
            reste = reste[4:]
        fin = reste.rfind("```")
        if fin >= 0:                                    # bloc non refermé (fin de génération) : lu quand même
            reste = reste[:fin]
    try:
        arguments = json.loads(reste.strip() or "{}")
    except ValueError:
        return None
    if not nom or any(c.isspace() for c in nom) or not isinstance(arguments, dict):
        return None
    return {"name": nom, "arguments": arguments}


class DecoupeurDeepseek(DecoupeurBase):
    """Modes : texte, reflexion, outil (un appel, caché ; `_avant` garde ce qui précède <｜tool▁sep｜>)."""

    def __init__(self, tok, mode: str = "texte"):
        super().__init__(tok, mode)
        g = tok.ids.get
        self.pense, self.fin_pense = g("<think>", -1), g("</think>", -1)
        self.debut, self.fin, self.sep = g(APPEL_DEBUT, -1), g(APPEL_FIN, -1), g(SEPARATEUR, -1)
        self._speciaux = set(tok.speciaux.values())
        self._avant: str | None = None

    def _conclure(self) -> Evenements:
        sortie = self._changer("texte")                 # vide le décodeur dans l'appel
        avant, apres = (self._avant, self._outil) if self._avant is not None else ("", self._outil)
        self._outil, self._avant = "", None
        appel = lire_appel_deepseek(avant, apres)
        if appel:
            return sortie + [("outil", appel)]
        brut = (avant + apres if avant.strip() != "function" else apres).strip()
        return sortie + ([("texte", brut)] if brut else [])

    def ajouter(self, i: int) -> Evenements:
        if i == self.debut:
            sortie = self._conclure() if self.mode == "outil" else []
            sortie += self._changer("outil")
            self._outil, self._avant = "", None
            return sortie
        if self.mode == "outil":
            if i == self.sep and self._avant is None:
                self._texte(self._utf8.decode(b"", final=True))
                self._utf8.reset()
                self._avant, self._outil = self._outil, ""
                return []
            if i == self.fin:
                return self._conclure()
            if i in self._speciaux:
                return []
            return self._ordinaire(i)
        if i == self.pense:
            return self._changer("reflexion")
        if i == self.fin_pense:
            return self._changer("texte")
        if i in self._speciaux:
            return []                                   # <｜tool▁calls▁begin｜>, <｜tool▁calls▁end｜>, fin de tour…
        return self._ordinaire(i)

    def finir(self) -> Evenements:
        if self.mode == "outil":                        # appel non refermé : tenté quand même
            return self._conclure()
        return self._texte(self._utf8.decode(b"", final=True))


class Deepseek(Analyseur):
    famille = "deepseek"
    DEBUT = "<｜User｜>"
    ARRETS = ("<｜end▁of▁sentence｜>", "<｜User｜>", "<｜tool▁outputs▁begin｜>", "<|EOT|>")

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurDeepseek:
        return DecoupeurDeepseek(self.tok, "reflexion" if prompt.rstrip().endswith("<think>") else "texte")
