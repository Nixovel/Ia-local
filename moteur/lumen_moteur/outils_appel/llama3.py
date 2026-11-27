# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
llama3 : Llama 3.x (BaronLLM). Pas de réflexion ; les appels sont du JSON nu :

  {"name": "list_dir", "parameters": {"path": "~"}}            (« arguments » accepté aussi)
  <|python_tag|>{"name": …, "parameters": …}; {"name": …}      (forme de Llama 3.1 : après la balise, objets séparés
                                                                par « ; »)

Ce que faisait Ollama (relevés R0, mesures/ollama-brut-llama.json), et que l'on refait :
  - un appel n'est cherché que si des outils sont proposés, et seulement quand la réponse COMMENCE par « { » (blancs
    permis) ; une réponse qui commence par du texte reste du texte, accolades comprises ;
  - l'objet est retenu, sans rien montrer, jusqu'à son accolade fermante ; s'il se lit en JSON et nomme un outil
    proposé, c'est un appel ; sinon TOUT ce qui était retenu devient du texte, et la suite aussi. BaronLLM écrit
    souvent « "parameters{… » (deux-points oubliés) : JSON illisible, donc texte, comme chez Ollama ;
  - après un appel, d'autres objets séparés par des blancs, « ; » ou « , » sont d'autres appels.
Écart voulu : du texte après les appels est montré (Ollama le jetait).
"""
from __future__ import annotations

import json

from .commun import Analyseur, DecoupeurBase, Evenements, appel_json, noms_outils


class DecoupeurLlama3(DecoupeurBase):
    def __init__(self, tok, outils: list[dict] | None):
        super().__init__(tok, "texte")
        self.noms = noms_outils(outils)
        self.balise = tok.ids.get("<|python_tag|>", -1)
        self._speciaux = set(tok.speciaux.values())
        # attente : que des blancs jusqu'ici ; objet : un objet JSON en cours ; entre : après un appel (ou la balise) ;
        # libre : du texte, jusqu'au bout (ou jusqu'à une balise <|python_tag|>)
        self._etat = "attente" if self.noms else "libre"
        self._avant = ""            # blancs et séparateurs retenus avant l'objet en cours
        self._objet = ""
        self._profondeur, self._chaine, self._echappe = 0, False, False
        self._sans_liste = False    # après <|python_tag|> sans outils proposés : tout nom est accepté

    def ajouter(self, i: int) -> Evenements:
        if i == self.balise:                            # ce qui précède est du texte ; des appels suivent
            sortie = self._lire(self._utf8.decode(b"", final=True))
            if self._etat == "entre":
                self._avant = ""
            sortie += self._liberer() + self._changer("texte")
            self._etat, self._sans_liste = "entre", not self.noms
            return sortie
        if i in self._speciaux:
            return []                                   # fin de tour, en-têtes… : rien à afficher
        return self._lire(self._utf8.decode(self.tok.octets([i])))

    def _liberer(self) -> Evenements:
        """Ce qui était retenu (séparateurs, objet inachevé ou illisible) devient du texte."""
        texte, self._avant, self._objet, self._etat = self._avant + self._objet, "", "", "libre"
        return self._texte(texte) if texte else []

    def _lire(self, s: str) -> Evenements:
        sortie: Evenements = []
        k = 0
        while k < len(s):
            if self._etat == "libre":
                sortie += self._texte(s[k:])
                break
            c = s[k]
            if self._etat in ("attente", "entre"):
                if c.isspace() or (self._etat == "entre" and c in ";,"):
                    self._avant += c
                    k += 1
                elif c == "{":
                    self._etat, self._objet, self._profondeur = "objet", "", 0
                    self._chaine = self._echappe = False
                else:                                   # du texte : rien d'autre ne sera un appel
                    if self._etat == "entre":
                        self._avant = ""                # séparateurs entre deux appels : pas du texte
                    sortie += self._liberer()
                continue
            # objet : on suit les accolades, hors des chaînes
            self._objet += c
            k += 1
            if self._chaine:
                if self._echappe:
                    self._echappe = False
                elif c == "\\":
                    self._echappe = True
                elif c == '"':
                    self._chaine = False
            elif c == '"':
                self._chaine = True
            elif c == "{":
                self._profondeur += 1
            elif c == "}":
                self._profondeur -= 1
                if self._profondeur == 0:
                    sortie += self._fin_objet()
        return sortie

    def _fin_objet(self) -> Evenements:
        try:
            objet = json.loads(self._objet)
        except ValueError:
            objet = None
        appel = appel_json(objet, None if self._sans_liste else self.noms) if objet is not None else None
        if appel is None:
            return self._liberer()
        self._avant, self._objet, self._etat = "", "", "entre"
        return [("outil", appel)]

    def finir(self) -> Evenements:
        sortie = self._lire(self._utf8.decode(b"", final=True))
        if self._etat == "objet":                       # objet jamais refermé : du texte
            sortie += self._liberer()
        return sortie


class Llama3(Analyseur):
    famille = "llama3"
    DEBUT = "<|start_header_id|>"
    # <|eom_id|> : fin d'un message qui attend le résultat d'un outil (Llama 3.1) ; les en-têtes : arrêts des Modelfile
    ARRETS = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>")

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurLlama3:
        return DecoupeurLlama3(self.tok, outils)
