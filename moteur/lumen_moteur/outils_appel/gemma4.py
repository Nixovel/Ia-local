# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
gemma4 : Gemma 4 (12B dense, 26B-A4B MoE). Ce que le modèle écrit (relevés R0, mesures/ollama-brut-gemma4.json) :

  <|channel>thought\\n … <channel|>                         → réflexion (la ligne « thought » n'est pas montrée)
  <|tool_call>call:list_dir{path:<|"|>~/Bureau<|"|>}<tool_call|>
                                                          → appel ; puis le modèle s'arrête sur <|tool_response>
  le reste                                                → texte

Arguments : clés nues, chaînes entre <|"|> (un jeton spécial ; dedans, tout est littéral : guillemets, retours à la
ligne, barres obliques inverses), nombres, true / false / null nus, objets {…} et listes […] imbriqués : la forme que
le gabarit donne aux appels passés (format_argument).

Réflexion (gabarit : enable_thinking → <|think|> en tête du prompt, sinon un canal de réflexion vide à la fin) :
comme Ollama, Gemma 4 réfléchit si l'on ne dit rien ; think false l'en empêche ; il n'y a pas de niveaux (un niveau
vaut « oui »).
"""
from __future__ import annotations

import json
from typing import Any

from .commun import Analyseur, DecoupeurBase, Evenements

GUILLEMET = '<|"|>'


def _blancs(t: str, i: int) -> int:
    while i < len(t) and t[i].isspace():
        i += 1
    return i


def _valeur(t: str, i: int) -> tuple[Any, int]:
    """Une valeur à la position i → (valeur, position après elle) ; ValueError si elle est mal formée."""
    i = _blancs(t, i)
    if t.startswith(GUILLEMET, i):
        fin = t.find(GUILLEMET, i + len(GUILLEMET))
        if fin < 0:
            raise ValueError("chaîne non refermée")
        return t[i + len(GUILLEMET):fin], fin + len(GUILLEMET)
    if t.startswith("{", i):
        objet: dict[str, Any] = {}
        i = _blancs(t, i + 1)
        if t.startswith("}", i):
            return objet, i + 1
        while True:
            i = _blancs(t, i)
            if t.startswith(GUILLEMET, i):
                cle, i = _valeur(t, i)
            else:
                deux_points = t.find(":", i)
                if deux_points < 0:
                    raise ValueError("clé sans valeur")
                cle, i = t[i:deux_points].strip(), deux_points
            i = _blancs(t, i)
            if not t.startswith(":", i) or not cle:
                raise ValueError("clé mal formée")
            objet[cle], i = _valeur(t, i + 1)
            i = _blancs(t, i)
            if t.startswith(",", i):
                i += 1
            elif t.startswith("}", i):
                return objet, i + 1
            else:
                raise ValueError("objet mal formé")
    if t.startswith("[", i):
        liste: list[Any] = []
        i = _blancs(t, i + 1)
        if t.startswith("]", i):
            return liste, i + 1
        while True:
            v, i = _valeur(t, i)
            liste.append(v)
            i = _blancs(t, i)
            if t.startswith(",", i):
                i += 1
            elif t.startswith("]", i):
                return liste, i + 1
            else:
                raise ValueError("liste mal formée")
    fin = i                                             # nombre, true, false, null… ou mot nu
    while fin < len(t) and t[fin] not in ",}]":
        fin += 1
    brut = t[i:fin].strip()
    if not brut:
        raise ValueError("valeur vide")
    try:
        return json.loads(brut), fin
    except ValueError:
        return brut, fin


def lire_appel_gemma4(texte: str) -> dict | None:
    """« call:write_file{content:<|"|>…<|"|>,path:<|"|>~/a<|"|>} » → {"name", "arguments": dict} ; None si illisible."""
    t = texte.strip()
    if t.startswith("call:"):
        t = t[len("call:"):]
    accolade = t.find("{")
    nom = (t[:accolade] if accolade >= 0 else t).strip()
    if not nom or any(c.isspace() for c in nom):
        return None
    if accolade < 0:
        return {"name": nom, "arguments": {}}
    try:
        arguments, fin = _valeur(t, accolade)
    except ValueError:
        return None
    if t[fin:].strip() or not isinstance(arguments, dict):
        return None
    return {"name": nom, "arguments": arguments}


class DecoupeurGemma4(DecoupeurBase):
    """Modes : texte, reflexion, canal (nom du canal, jusqu'au retour à la ligne : caché), outil (caché)."""

    def __init__(self, tok, mode: str = "texte", canal: str = ""):
        super().__init__(tok, mode)
        g = tok.ids.get
        self.ouvre_canal, self.ferme_canal = g("<|channel>", -1), g("<channel|>", -1)
        self.ouvre_appel, self.ferme_appel = g("<|tool_call>", -1), g("<tool_call|>", -1)
        self.guillemet = g(GUILLEMET, -1)
        self._speciaux = set(tok.speciaux.values())
        self._outil = canal

    def _appel(self) -> Evenements:
        appel = lire_appel_gemma4(self._outil)
        return [("outil", appel)] if appel else [("texte", self._outil)]

    def ajouter(self, i: int) -> Evenements:
        if i == self.ouvre_canal:
            sortie = self._changer("canal")
            self._outil = ""
            return sortie
        if i == self.ferme_canal:
            sortie = self._changer("texte")
            self._outil = ""                            # canal refermé sans retour à la ligne : réflexion vide
            return sortie
        if i == self.ouvre_appel:
            sortie = self._changer("outil")
            self._outil = ""
            return sortie
        if i == self.ferme_appel:
            if self.mode != "outil":
                return []
            sortie = self._changer("texte") + self._appel()
            self._outil = ""
            return sortie
        if i == self.guillemet and self.mode == "outil":
            return self._ordinaire(i)                   # délimiteur des chaînes, gardé pour lire les arguments
        if i in self._speciaux:
            return []                                   # fin de tour, <|tool_response>… : rien à afficher
        sortie = self._ordinaire(i)
        if self.mode == "canal" and "\n" in self._outil:
            reste = self._outil.split("\n", 1)[1]       # « thought\n » lu : la réflexion commence
            self._outil = ""
            self.mode, self._debut, self._retenue = "reflexion", True, ""
            sortie += self._texte(reste)
        return sortie

    def finir(self) -> Evenements:
        sortie = self._texte(self._utf8.decode(b"", final=True))
        if self.mode == "outil" and self._outil:        # appel non refermé : on le tente quand même
            sortie += self._appel()
        return sortie


class Gemma4(Analyseur):
    famille = "gemma4"
    DEBUT = "<|turn>"
    # <|tool_response> : le modèle a fini ses appels et attend leurs résultats ; <|turn> et <bos> : arrêts du Modelfile
    ARRETS = ("<eos>", "<turn|>", "<|tool_response>", "<|turn>", "<bos>")

    def reglages_reflexion(self, reflexion, niveau):
        if "enable_thinking" not in self.source_gabarit:
            return None, None
        return reflexion is not False, None

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurGemma4:
        ouvre, ferme = prompt.rfind("<|channel>"), prompt.rfind("<channel|>")
        if ouvre >= 0 and ouvre > ferme:                # le prompt laisse un canal ouvert
            reste = prompt[ouvre + len("<|channel>"):]
            if "\n" in reste:
                return DecoupeurGemma4(self.tok, "reflexion")
            return DecoupeurGemma4(self.tok, "canal", reste)
        return DecoupeurGemma4(self.tok)
