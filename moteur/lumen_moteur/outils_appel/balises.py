# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Deux aides au fil des jetons pour les familles du lot A7 (mistral, phi) :

  - SuiviJson : suit une valeur JSON (objet ou liste) écrite morceau par morceau, hors des chaînes, et dit où elle se
    referme ; un appel peut ainsi sortir au jeton qui écrit sa dernière accolade, jamais avant ;
  - Balises : repère des balises ÉCRITES EN TEXTE (« <think> », « </think> » de Magistral 2506), même coupées entre
    deux jetons : la fin d'un morceau qui pourrait commencer une balise est retenue jusqu'au jeton suivant.
"""
from __future__ import annotations


class SuiviJson:
    def __init__(self):
        self.profondeur, self.chaine, self.echappe, self.ouverte = 0, False, False, False

    def avancer(self, s: str) -> int:
        """Lit s ; rend la position juste après la fermeture de la valeur, ou -1 si elle n'est pas encore refermée."""
        for k, c in enumerate(s):
            if self.chaine:
                if self.echappe:
                    self.echappe = False
                elif c == "\\":
                    self.echappe = True
                elif c == '"':
                    self.chaine = False
            elif c == '"':
                self.chaine = True
            elif c in "{[":
                self.profondeur += 1
                self.ouverte = True
            elif c in "}]":
                self.profondeur -= 1
                if self.ouverte and self.profondeur <= 0:
                    return k + 1
        return -1


class Balises:
    def __init__(self, balises: tuple[str, ...]):
        self.balises = balises
        self._attente = ""

    def lire(self, s: str) -> list[tuple[str, str]]:
        """→ [(« texte », morceau) | (« balise », balise)], dans l'ordre ; un début possible de balise est retenu."""
        s = self._attente + s
        sortie: list[tuple[str, str]] = []
        while True:
            trouvees = [(s.find(b), b) for b in self.balises if b in s]
            if not trouvees:
                break
            k, b = min(trouvees)
            if k:
                sortie.append(("texte", s[:k]))
            sortie.append(("balise", b))
            s = s[k + len(b):]
        garde = 0
        for b in self.balises:
            for n in range(min(len(b) - 1, len(s)), garde, -1):
                if s.endswith(b[:n]):
                    garde = n
                    break
        self._attente = s[len(s) - garde:] if garde else ""
        if len(s) > garde:
            sortie.append(("texte", s[:len(s) - garde]))
        return sortie

    def vider(self) -> list[tuple[str, str]]:
        """Ce qui était retenu, en texte (fin de la réponse, ou jeton spécial qui coupe le texte)."""
        s, self._attente = self._attente, ""
        return [("texte", s)] if s else []
