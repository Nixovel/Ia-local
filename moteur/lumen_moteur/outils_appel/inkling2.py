# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
inkling2 : Inkling-2-Mini (inkling2_loop). La réponse est une suite de messages du modèle, chacun ouvert par
<|message_model|> et refermé par <|end_message|> (le gabarit n'ouvre pas la réponse : le prompt finit par le
<|end_message|> du dernier message), puis <|content_model_end_sampling|> (fin de texte de l'en-tête) :

  <|message_model|><|content_thinking|> … <|end_message|>                       → réflexion
  <|message_model|><|content_text|> … <|end_message|>                           → texte
  <|message_model|>list_dir<|content_invoke_tool_json|>{"name":"list_dir","args":{"path":"~"}}<|end_message|>
                                                                                → appel (un message par appel)

Le nom écrit dans l'en-tête sert si le JSON n'en a pas. Rien d'un appel n'est montré avant <|end_message|> ; un JSON
illisible est rendu en texte. Les jetons de contrôle n'apparaissent pas dans le texte brut d'Ollama (R0) : ils sont
remis à leur place dans tests/test_outils.py, d'après ce gabarit.

Réflexion : le gabarit ne lit que reasoning_effort (« none », « minimal », « low », « medium », « high », « xhigh »,
« max », ou un nombre de 0 à 0,99 ; 0,9 par défaut). think false → « none » ; un niveau passe tel quel ; true → le
défaut du gabarit. Écart avec Ollama, qui ignorait think false (le prompt restait à 0,9).
"""
from __future__ import annotations

from .commun import Analyseur, DecoupeurBase, Evenements, appel_json, objets_json


class DecoupeurInkling2(DecoupeurBase):
    """Modes : texte, reflexion, entete (le nom d'un appel, caché), outil (son JSON, caché)."""

    def __init__(self, tok, outils: list[dict] | None):
        super().__init__(tok, "texte")
        g = tok.ids.get
        self.message = g("<|message_model|>", -1)
        self.pensee, self.texte = g("<|content_thinking|>", -1), g("<|content_text|>", -1)
        self.appel = {g("<|content_invoke_tool_json|>", -1), g("<|content_invoke_tool_text|>", -1)} - {-1}
        self.fin = g("<|end_message|>", -1)
        self._speciaux = set(tok.speciaux.values())
        self._nom = ""

    def _lire_appel(self) -> dict | None:
        objets = objets_json(self._outil.strip())
        if not objets or len(objets) != 1 or not isinstance(objets[0], dict):
            return None
        objet = dict(objets[0])
        if not isinstance(objet.get("name"), str):
            objet["name"] = self._nom                   # nom de l'en-tête du message
        return appel_json(objet)

    def ajouter(self, i: int) -> Evenements:
        if i == self.message:
            sortie = self._changer("entete")
            self._outil = ""
            return sortie
        if i in (self.pensee, self.texte):
            sortie = self._changer("reflexion" if i == self.pensee else "texte")
            self._outil = ""
            return sortie
        if i in self.appel:
            sortie = self._changer("outil")
            self._nom, self._outil = self._outil.strip(), ""
            return sortie
        if i == self.fin:
            mode = self.mode
            sortie = self._changer("texte")
            if mode == "outil":
                appel = self._lire_appel()
                sortie += [("outil", appel)] if appel else self._texte(self._outil)
            elif mode == "entete" and self._outil.strip():   # en-tête sans contenu : montré en texte
                sortie += self._texte(self._outil)
            self._outil = ""
            return sortie
        if i in self._speciaux:
            return []                                   # fin d'échantillonnage, autres rôles… : rien à afficher
        return self._ordinaire(i)

    def finir(self) -> Evenements:
        mode = self.mode
        sortie = self._changer("texte")
        if mode == "outil" and self._outil:             # appel non refermé : on le tente quand même
            appel = self._lire_appel()
            sortie += [("outil", appel)] if appel else self._texte(self._outil)
        return sortie


class Inkling2(Analyseur):
    famille = "inkling2"
    # Frontière des instantanés : <|end_message|>. Le prompt finit par celui du dernier message et la réponse suivante
    # commence juste après : l'état gardé juste avant lui sert au tour suivant (tout sauf un jeton est repris).
    DEBUT = "<|end_message|>"
    # Les autres rôles : le modèle écrirait un message qui n'est pas le sien
    ARRETS = ("<|content_model_end_sampling|>", "<|endoftext|>", "<|message_user|>", "<|message_system|>",
              "<|message_tool|>")

    def reglages_reflexion(self, reflexion, niveau):
        if "reasoning_effort" not in self.source_gabarit:
            return None, None
        return None, ("none" if reflexion is False else niveau)

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurInkling2:
        return DecoupeurInkling2(self.tok, outils)
