# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Décodage spéculatif par la tête MTP du modèle (lot M1 de docs/multiplateforme.md), pour generateur.py. Aucune
dépendance au backend de calcul : on ne voit que des logits NumPy.

  distribution(logits, ech)   candidats et probabilités du tirage (température, top-k, top-p), exactement ceux de
                              generateur.choisir
  accepter(logits, brouillon, ech, rng) → (acceptés, suivant)
        logits (n + 1, V) de la vérification de [suivant] + brouillon (n jetons) : la ligne j donne la loi du jeton
        qui suit le j-ième jeton lu.
        Température 0 : un jeton du brouillon est gardé s'il est le plus probable pour le modèle (np.argmax, comme
        choisir) ; le premier refusé est remplacé par celui du modèle ; tout accepté, le jeton suivant est celui du
        modèle après le dernier. La sortie est celle du décodage jeton par jeton, jeton pour jeton.
        Sinon : échantillonnage spéculatif (Leviathan et al. 2023 ; Chen et al. 2023) avec un brouillon déterministe
        (loi q = 1 sur le jeton proposé d) : d est gardé avec la probabilité min(1, p(d)/q(d)) = p(d) ; refusé, on tire
        dans (p − q)⁺ renormalisée, c'est-à-dire p privée de d ; tout accepté, on tire dans la loi de la dernière
        ligne. Chaque jeton suit ainsi EXACTEMENT la loi du tirage jeton par jeton (seule la suite des nombres
        aléatoires diffère).
  Reglage     n automatique (N_MIN à N_MAX jetons de brouillon) : taux d'acceptation α d'une position du brouillon
              (moyenne glissante, a priori 0,75), temps mesuré d'une étape de brouillon et d'une vérification de T
              jetons ; n maximise E(n) / coût(n), E(n) = 1 + α + … + αⁿ jetons gardés par tour, coût(n) =
              vérification de n + 1 jetons + n étapes de brouillon. Les premiers tours essaient chaque n.
"""
from __future__ import annotations

import numpy as np

N_MIN, N_MAX = 2, 4
OUBLI = 0.97                   # poids des anciennes observations (moyennes glissantes) à chaque tour
A_PRIORI = (3.0, 1.0)          # succès et échecs fictifs : α = 0,75 au départ
ESSAIS = 2                     # mesures de chaque taille de vérification avant de ne plus l'essayer d'office


def distribution(logits: np.ndarray, ech) -> tuple[np.ndarray, np.ndarray]:
    """(candidats, probabilités) du tirage avec température, top-k et top-p (ech.temperature > 0) : le calcul de
    generateur.choisir, qui tire ensuite rng.choice(candidats, p=probabilités)."""
    z = logits.astype(np.float64) / ech.temperature
    k = min(ech.top_k, z.size) if ech.top_k and ech.top_k > 0 else z.size
    candidats = np.argpartition(-z, k - 1)[:k]
    candidats = candidats[np.argsort(-z[candidats])]
    p = np.exp(z[candidats] - z[candidats[0]])
    p /= p.sum()
    if 0 < ech.top_p < 1:
        garder = int(np.searchsorted(np.cumsum(p), ech.top_p) + 1)
        candidats, p = candidats[:garder], p[:garder] / p[:garder].sum()
    return candidats, p


def accepter(logits: np.ndarray, brouillon: list[int], ech, rng: np.random.Generator) -> tuple[list[int], int]:
    """Les jetons du brouillon gardés (un préfixe) et le jeton qui les suit (voir l'en-tête du module)."""
    L = np.asarray(logits)
    if L.ndim != 2 or L.shape[0] != len(brouillon) + 1:
        raise ValueError(f"accepter : logits {L.shape} pour un brouillon de {len(brouillon)} jetons")
    acceptes: list[int] = []
    if ech.temperature <= 0:
        for j, d in enumerate(brouillon):
            choisi = int(np.argmax(L[j]))
            if choisi != d:
                return acceptes, choisi
            acceptes.append(d)
        return acceptes, int(np.argmax(L[-1]))
    for j, d in enumerate(brouillon):
        candidats, p = distribution(L[j], ech)
        pd = float(p[candidats == d].sum())
        if rng.random() < pd:
            acceptes.append(int(d))
            continue
        garde = candidats != d                     # refusé : p privée de d (pd < 1, il reste au moins un candidat)
        q = p[garde]
        return acceptes, int(rng.choice(candidats[garde], p=q / q.sum()))
    candidats, p = distribution(L[-1], ech)
    return acceptes, int(rng.choice(candidats, p=p))


class Reglage:
    """Choix automatique du nombre de jetons de brouillon, et statistiques (servies par /props)."""

    def __init__(self, n_min: int = N_MIN, n_max: int = N_MAX):
        self.n_min, self.n_max = n_min, n_max
        self.succes, self.echecs = 0.0, 0.0          # positions du brouillon acceptées, refusées (glissant)
        self.t_brouillon: float | None = None       # secondes par étape de brouillon (glissant)
        self.t_verif: dict[int, float] = {}         # T jetons vérifiés → secondes (glissant)
        self.mesures: dict[int, int] = {}
        self.proposes = self.acceptes = self.tours = 0
        self.dernier_n = 0

    @property
    def alpha(self) -> float:
        a, b = A_PRIORI
        return (self.succes + a) / (self.succes + self.echecs + a + b)

    def _verif(self, T: int) -> float:
        """Temps estimé d'une vérification de T jetons : mesuré, sinon droite par les mesures (a + b·T), sinon une
        pente de 10 % du temps d'un jeton par jeton de plus (passe limitée par la lecture des poids)."""
        if T in self.t_verif:
            return self.t_verif[T]
        connus = sorted(self.t_verif.items())
        if len(connus) >= 2:
            (t0, v0), (t1, v1) = connus[0], connus[-1]
            b = max((v1 - v0) / (t1 - t0), 0.0)
            return max(v0 + b * (T - t0), 1e-6)
        if connus:
            t0, v0 = connus[0]
            return v0 * (1.0 + 0.1 * (T - t0)) / (1.0 + 0.1 * (t0 - 1))
        return 1.0 + 0.1 * (T - 1)

    def esperance(self, n: int) -> float:
        """Jetons gardés en moyenne par tour avec n jetons de brouillon : 1 + α + … + αⁿ."""
        a = self.alpha
        return float(sum(a ** j for j in range(n + 1)))

    def choisir(self, limite: int | None = None) -> int:
        """n pour le prochain tour : 0 si limite == 0 (MTP coupé pour cette requête), au plus `limite`."""
        if limite is not None and limite <= 0:
            return 0
        haut = self.n_max if limite is None else min(self.n_max, int(limite))
        bas = min(self.n_min, haut)
        for n in range(bas, haut + 1):                       # premiers tours : chaque taille mesurée
            if self.mesures.get(n + 1, 0) < ESSAIS:
                self.dernier_n = n
                return n
        t_b = self.t_brouillon if self.t_brouillon is not None else 0.15 * self._verif(1)
        self.dernier_n = max(range(bas, haut + 1), key=lambda n: self.esperance(n) / (self._verif(n + 1) + n * t_b))
        return self.dernier_n

    def noter(self, propose: int, accepte: int, t_brouillon: float, t_verif: float) -> None:
        """Un tour : `propose` jetons de brouillon, `accepte` gardés ; temps du brouillon et de la vérification."""
        if propose < 1:
            return
        self.succes = self.succes * OUBLI + accepte
        self.echecs = self.echecs * OUBLI + (1 if accepte < propose else 0)
        par_etape = t_brouillon / propose
        self.t_brouillon = par_etape if self.t_brouillon is None else 0.8 * self.t_brouillon + 0.2 * par_etape
        T = propose + 1
        self.t_verif[T] = t_verif if T not in self.t_verif else 0.8 * self.t_verif[T] + 0.2 * t_verif
        self.mesures[T] = self.mesures.get(T, 0) + 1
        self.proposes += propose
        self.acceptes += accepte
        self.tours += 1

    def resume(self) -> dict:
        return {"n": self.dernier_n, "n_min": self.n_min, "n_max": self.n_max, "tours": self.tours,
                "proposes": self.proposes, "acceptes": self.acceptes,
                "acceptation": round(self.acceptes / self.proposes, 4) if self.proposes else None,
                "alpha": round(self.alpha, 4),
                "ms_brouillon": None if self.t_brouillon is None else round(1000 * self.t_brouillon, 2),
                "ms_verification": {str(T): round(1000 * v, 2) for T, v in sorted(self.t_verif.items())}}


__all__ = ["N_MAX", "N_MIN", "Reglage", "accepter", "distribution"]
