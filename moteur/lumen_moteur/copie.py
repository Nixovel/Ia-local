# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Brouillon par copie du contexte (« prompt lookup », décembre 2026, branche opti-ecriture ; docs/mlx-et-ssd.md § 15).

Quand la réponse recopie un passage déjà présent dans la conversation (un fichier lu puis réécrit avec une
modification, l'« old_string » d'un appel edit_file recopié du fichier lu, un chemin, un nom, des arguments d'outil),
la suite la plus probable est la suite de ce passage. On la propose comme brouillon, sans aucun calcul : le modèle la
vérifie en une passe (Architecture.verifier, au bit près comme jeton par jeton), comme un brouillon de la tête MTP. Le
texte ne change donc jamais (speculation.accepter : un seul choix par jeton écrit, le même qu'en écrivant jeton par
jeton) ; seule la vitesse change.

  Copie(ids)                  index des NG jetons consécutifs (n-grammes) du contexte ; ajouter(jetons) le prolonge
  Copie.chercher(k)           → (suite, accord) : la suite d'une occurrence antérieure des derniers jetons de la suite,
                              celle dont l'accord (jetons identiques en remontant, au plus ACCORD_MAX) est le plus long
                              (à égalité : la plus récente) ; ([], 0) sans occurrence d'au moins NG jetons
  ReglageCopie                acceptation de chaque position du brouillon, par classe d'accord (2 à 3 jetons, 4 à 7,
                              8 à 15, 16 et plus : plus l'accord est long, plus la suite se recopie) ; choisir(…) rend
                              le nombre de jetons à proposer, ou 0 si le brouillon de la tête MTP (ou le jeton seul)
                              rapporte plus, d'après les temps de vérification mesurés par speculation.Reglage

COUPÉ PAR DÉFAUT (LUMEN_COPIE=1 l'active, generateur.py) : mesuré sur Flash-Next IQ3_XXS (econome, puis arène de 7,7 Gio),
la copie n'a jamais été plus rapide que la tête MTP seule (code recopié −1 à +3 %, edit_file −1 à −17 %, prose −1 à
−7 %) : la tête accepte déjà 92 à 99 % des jetons recopiés, et chaque jeton vérifié de plus lit ses experts sur le SSD
(≈ 150 lectures, 60 ms en econome). Gardé, testé, pour une machine où la vérification coûterait moins.

Le coût d'une vérification de k + 1 jetons croît avec k (Flash-Next : les experts de chaque jeton, lus sur le SSD s'ils
ne sont pas en cache : l'union de leurs choix) ; une suite recopiée n'est proposée que si son espérance de jetons gardés
par seconde bat celle du brouillon MTP et celle du jeton seul. Aucune dépendance au calcul : on ne voit que des listes de
jetons.
"""
from __future__ import annotations

NG = 2                  # jetons consécutifs indexés (le plus court accord qui donne une proposition)
ACCORD_MAX = 32         # accord mesuré en remontant au plus sur tant de jetons
CANDIDATS = 8           # occurrences examinées au plus (les plus récentes) pour trouver le plus long accord
K_MAX = 7               # jetons de brouillon au plus (lignes_exactes.NT_EXACT = 8 lignes vérifiées en une passe)
CLASSES = (2, 4, 8, 16) # bornes basses des classes d'accord (en jetons)
# Acceptation a priori de chaque position (succès, échecs fictifs) par classe : mesurée sur Flash-Next (code recopié,
# appels edit_file, prose ; diagnostic du 11/12/2026, docs/mlx-et-ssd.md § 15) puis suivie en glissant
A_PRIORI = {2: (1.0, 2.0), 4: (2.0, 1.0), 8: (7.0, 1.0), 16: (9.0, 1.0)}
OUBLI = 0.97            # poids des anciennes observations à chaque tour (comme speculation.OUBLI)
MARGE = 1.02            # la copie doit battre l'autre choix d'au moins 2 %


def classe(accord: int) -> int:
    """La classe d'un accord (borne basse de CLASSES), ou 0 s'il est trop court."""
    c = 0
    for b in CLASSES:
        if accord >= b:
            c = b
    return c


class Copie:
    """Index des n-grammes (NG jetons) d'une suite de jetons, prolongée au fil de la génération."""

    def __init__(self, ids: list[int] | None = None):
        self.ids: list[int] = []
        self.index: dict[tuple, list[int]] = {}    # NG jetons → places p du jeton qui les SUIT (ids[p − NG : p])
        if ids:
            self.ajouter(ids)

    def ajouter(self, jetons) -> None:
        """Prolonge la suite (jetons écrits ou lus) et son index."""
        ids, index = self.ids, self.index
        debut = len(ids)
        ids.extend(int(t) for t in jetons)
        for p in range(max(NG, debut + 1), len(ids) + 1):     # p = len(ids) : les NG derniers, suite encore inconnue
            index.setdefault((ids[p - 2], ids[p - 1]) if NG == 2 else tuple(ids[p - NG : p]), []).append(p)

    def chercher(self, k: int = K_MAX) -> tuple[list[int], int]:
        """Brouillon pour la suite de self.ids : (jusqu'à k jetons, accord), ou ([], 0)."""
        ids = self.ids
        n = len(ids)
        if n <= NG or k < 1:
            return [], 0
        places = self.index.get(tuple(ids[n - NG :]))
        if not places:
            return [], 0
        meilleur, accord, vus = None, 0, 0
        for p in reversed(places):
            if p >= n:                                  # la fin de la suite elle-même
                continue
            vus += 1
            a = NG
            while a < ACCORD_MAX and p - a - 1 >= 0 and ids[p - a - 1] == ids[n - a - 1]:
                a += 1
            if a > accord:
                meilleur, accord = p, a
            if vus >= CANDIDATS or accord >= ACCORD_MAX:
                break
        if meilleur is None:
            return [], 0
        return ids[meilleur : min(n, meilleur + k)], accord


class ReglageCopie:
    """Acceptation des brouillons recopiés, position par position et par classe d'accord ; choix du nombre de jetons."""

    def __init__(self):
        self.stats = {c: [[0.0, 0.0] for _ in range(K_MAX)] for c in CLASSES}
        self.proposes = self.acceptes = self.tours = 0

    def alpha(self, c: int, j: int) -> float:
        a, b = A_PRIORI[c]
        s, e = self.stats[c][j - 1]
        return (s + a) / (s + e + a + b)

    def esperance(self, c: int, k: int) -> float:
        total, p, prec = 1.0, 1.0, 1.0
        for j in range(1, k + 1):
            prec = min(prec, self.alpha(c, j))
            p *= prec
            total += p
        return total

    def choisir(self, accord: int, disponibles: int, verif, autre: float, limite: int | None = None) -> int:
        """Jetons de la suite recopiée à proposer (0 : pas de copie ce tour). verif(T) : temps estimé d'une
        vérification de T jetons ; autre : jetons par seconde du meilleur autre choix (brouillon MTP ou jeton seul)."""
        c = classe(accord)
        haut = min(disponibles, K_MAX, limite if limite is not None else K_MAX)
        if c == 0 or haut < 1:
            return 0
        k = max(range(1, haut + 1), key=lambda n: self.esperance(c, n) / verif(n + 1))
        if self.esperance(c, k) / verif(k + 1) < MARGE * autre:
            return 0
        return k

    def noter(self, accord: int, propose: int, accepte: int) -> None:
        c = classe(accord)
        if c == 0 or propose < 1:
            return
        for j in range(min(propose, K_MAX)):
            if j > accepte:
                break
            s, e = self.stats[c][j]
            self.stats[c][j] = [s * OUBLI + (1 if j < accepte else 0), e * OUBLI + (1 if j == accepte else 0)]
        self.proposes += propose
        self.acceptes += accepte
        self.tours += 1

    def resume(self) -> dict:
        return {"tours": self.tours, "proposes": self.proposes, "acceptes": self.acceptes,
                "acceptation": round(self.acceptes / self.proposes, 4) if self.proposes else None,
                "alpha": {str(c): [round(self.alpha(c, j), 3) for j in range(1, 4)] for c in CLASSES}}


__all__ = ["ACCORD_MAX", "Copie", "K_MAX", "NG", "ReglageCopie", "classe"]
