# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Décodage spéculatif par la tête MTP du modèle (lot M1 de docs/multiplateforme.md), pour generateur.py. Aucune
dépendance au backend de calcul : on ne voit que des logits NumPy.

  distribution(logits, ech)   candidats et probabilités du tirage (température, top-k, top-p)
  choisir(logits, ech, rng)   le jeton suivant : le plus probable si température 0, sinon UN tirage dans distribution
                              (rng.choice) ; generateur.choisir est cette fonction
  accepter(logits, brouillon, ech, rng) → (acceptés, suivant)
        logits (n + 1, V) de la vérification de [suivant] + brouillon (n jetons) : la ligne j donne la loi du jeton
        qui suit le j-ième jeton lu. À chaque position, le jeton du modèle est choisi par choisir, exactement comme
        sans MTP ; le jeton du brouillon est gardé s'il est ce jeton-là, et le premier qui diffère est remplacé par
        lui ; tout accepté, le jeton suivant est choisi sur la dernière ligne. Le brouillon de la tête est
        déterministe (une loi concentrée sur le jeton proposé d) : garder d quand le tirage du modèle donne d,
        c'est l'accepter avec la probabilité p(d), et sinon rendre un jeton tiré dans p privée de d, ce que fait
        l'échantillonnage spéculatif (Leviathan et al. 2023 ; Chen et al. 2023) ; la loi de chaque jeton est donc
        EXACTEMENT celle du tirage jeton par jeton. Mieux : un seul tirage est fait par jeton écrit, dans l'ordre,
        comme sans MTP ; avec les mêmes logits (au bit près) et la même graine, la sortie est la MÊME avec et sans
        MTP, quels que soient n et le découpage des tours, en mode déterministe comme avec échantillonnage.
  Reglage     n automatique (N_MIN à N_MAX jetons de brouillon, ou 0 : jeton par jeton) : taux d'acceptation α_j de
              chaque position j du brouillon (moyennes glissantes, a priori 0,75 ; décembre 2026 : par position, et un
              jeton seul remesuré tous les REFRAIS tours), temps mesurés d'un jeton seul, d'une étape de
              brouillon et d'une vérification de T jetons ; n maximise E(n) / coût(n), E(n) = 1 + α₁ + α₁α₂ + … jetons
              gardés par tour, coût(n) = vérification de n + 1 jetons + n étapes de brouillon. Si aucun n ne bat le
              jeton par jeton (1 / temps d'un jeton), le tour se fait sans brouillon, avec un essai tous les REESSAI
              tours pour suivre l'acceptation : le MTP ne ralentit jamais la génération. Les premiers tours mesurent
              chaque taille (un jeton seul compris). Créneau puce du 28/11/2026 : vérifier 2 jetons coûte 1,06 (9B)
              et 1,18 (27B) fois un jeton, 3 jetons 1,21 et 2,4 fois, d'où n = 1 ou 2 le plus souvent. Lot O3a
              (même jour, 27B, noyaux d'ordre 4 à 6, IQ4_XS et porte-haut à formats mélangés) : 2 à 5 jetons
              1,04 / 1,16 / 1,57 / 2,07 fois un jeton (avant : 1,08 / 1,49 / 1,93 / 2,35).
"""
from __future__ import annotations

import numpy as np

BLOC_MAXIMA = 512              # valeurs par bloc, pour trouver les k plus grandes sans tout trier (meilleurs)
N_MIN, N_MAX = 1, 4
OUBLI = 0.97                   # poids des anciennes observations (moyennes glissantes) à chaque tour
A_PRIORI = (3.0, 1.0)          # succès et échecs fictifs : α = 0,75 au départ
ESSAIS = 2                     # mesures de chaque taille de vérification avant de ne plus l'essayer d'office
REESSAI = 16                   # sans brouillon (il ne paie pas) : un tour avec brouillon tous les REESSAI tours
MARGE = 1.02                   # le brouillon doit battre le jeton par jeton d'au moins 2 %
REFRAIS = 64                   # avec brouillon : un tour jeton par jeton tous les REFRAIS tours, pour que le temps d'un
                               # jeton seul suive l'état du cache d'experts (Flash-Next, décembre 2026 : mesuré une fois
                               # au départ, il restait celui d'un cache froid, et le brouillon semblait payer plus qu'il
                               # ne payait)


def meilleurs(logits: np.ndarray, k: int) -> np.ndarray:
    """Indices d'un petit sous-ensemble de `logits` (V,) qui contient ses k plus grandes valeurs, sans trier tout le
    vocabulaire : k blocs ont un maximum d'au moins `seuil`, donc la k-ième plus grande valeur aussi. Pour 248 320
    jetons et k = 20, distribution passe de 1,5 ms à ≈ 0,1 par jeton écrit (13/12/2026)."""
    blocs = logits.size // BLOC_MAXIMA
    if blocs < 2 * k:
        return np.arange(logits.size)
    maxima = logits[: blocs * BLOC_MAXIMA].reshape(blocs, BLOC_MAXIMA).max(axis=1)
    seuil = np.partition(maxima, blocs - k)[blocs - k]
    return np.flatnonzero(logits >= seuil)


def distribution(logits: np.ndarray, ech) -> tuple[np.ndarray, np.ndarray]:
    """(candidats, probabilités) du tirage avec température, top-k et top-p (ech.temperature > 0) : le calcul de
    generateur.choisir, qui tire ensuite rng.choice(candidats, p=probabilités)."""
    k = min(ech.top_k, logits.size) if ech.top_k and ech.top_k > 0 else logits.size
    parmi = meilleurs(logits, k)
    z = logits[parmi].astype(np.float64) / ech.temperature
    ordre = np.argpartition(-z, k - 1)[:k]
    ordre = ordre[np.argsort(-z[ordre])]
    candidats = parmi[ordre]
    p = np.exp(z[ordre] - z[ordre[0]])
    p /= p.sum()
    if 0 < ech.top_p < 1:
        garder = int(np.searchsorted(np.cumsum(p), ech.top_p) + 1)
        candidats, p = candidats[:garder], p[:garder] / p[:garder].sum()
    return candidats, p


def choisir(logits: np.ndarray, ech, rng: np.random.Generator) -> int:
    """Le jeton suivant : le plus probable (température 0), sinon un tirage (un seul nombre aléatoire)."""
    if ech.temperature <= 0:
        return int(np.argmax(logits))
    candidats, p = distribution(logits, ech)
    return int(rng.choice(candidats, p=p))


def accepter(logits: np.ndarray, brouillon: list[int], ech, rng: np.random.Generator) -> tuple[list[int], int]:
    """Les jetons du brouillon gardés (un préfixe) et le jeton qui les suit (voir l'en-tête du module)."""
    L = np.asarray(logits)
    if L.ndim != 2 or L.shape[0] != len(brouillon) + 1:
        raise ValueError(f"accepter : logits {L.shape} pour un brouillon de {len(brouillon)} jetons")
    acceptes: list[int] = []
    for j, d in enumerate(brouillon):
        choisi = choisir(L[j], ech, rng)
        if choisi != d:
            return acceptes, choisi
        acceptes.append(int(d))
    return acceptes, choisir(L[-1], ech, rng)


class Reglage:
    """Choix automatique du nombre de jetons de brouillon, et statistiques (servies par /props)."""

    def __init__(self, n_min: int = N_MIN, n_max: int = N_MAX):
        self.n_min, self.n_max = n_min, n_max
        self.succes, self.echecs = 0.0, 0.0          # positions du brouillon acceptées, refusées (glissant)
        # Acceptation POSITION PAR POSITION (décembre 2026) : P(jeton j du brouillon accepté | les j − 1 premiers l'ont
        # été). Sur Flash-Next, elle baisse avec j (80 %, 78 %, … au pas 1, 2 ; bien moins sur du code) : avec une seule
        # α, le réglage prenait 4 jetons là où 2 payaient le mieux (code : 15,5 au lieu de 16,4 jetons/s)
        self.par_position = [[0.0, 0.0] for _ in range(n_max)]   # [succès, échecs] glissants de chaque position
        self.depuis_pas = 0                         # tours avec brouillon depuis le dernier jeton seul mesuré
        self.t_brouillon: float | None = None       # secondes par étape de brouillon (glissant)
        self.t_verif: dict[int, float] = {}         # T jetons vérifiés → secondes (glissant)
        self.mesures: dict[int, int] = {}
        self.proposes = self.acceptes = self.tours = 0
        self.dernier_n = 0
        self.sans_brouillon = 0                     # tours faits jeton par jeton parce que le brouillon ne payait pas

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

    def alpha_position(self, j: int) -> float:
        """P(le jeton j (1, 2, …) du brouillon est accepté | les précédents l'ont été), a priori A_PRIORI."""
        a, b = A_PRIORI
        s, e = self.par_position[j - 1] if j - 1 < len(self.par_position) else (0.0, 0.0)
        return (s + a) / (s + e + a + b)

    def esperance(self, n: int) -> float:
        """Jetons gardés en moyenne par tour avec n jetons de brouillon : 1 + α₁ + α₁α₂ + … (acceptation de chaque
        position, jamais plus que celle de la précédente)."""
        total, p, prec = 1.0, 1.0, 1.0
        for j in range(1, n + 1):
            prec = min(prec, self.alpha_position(j))
            p *= prec
            total += p
        return float(total)

    def choisir(self, limite: int | None = None) -> int:
        """n pour le prochain tour, au plus `limite` ; 0 : ce tour se fait jeton par jeton (MTP coupé pour cette
        requête si limite == 0, mesure du temps d'un jeton seul, ou brouillon qui ne paie pas)."""
        if limite is not None and limite <= 0:
            return 0
        haut = self.n_max if limite is None else min(self.n_max, int(limite))
        bas = min(self.n_min, haut)
        if self.mesures.get(1, 0) < ESSAIS:                  # premiers tours : un jeton seul, puis chaque taille
            self.dernier_n = 0
            return 0
        for n in range(bas, haut + 1):
            if self.mesures.get(n + 1, 0) < ESSAIS:
                self.dernier_n = n
                return n
        t_b = self.t_brouillon if self.t_brouillon is not None else 0.15 * self._verif(1)
        score = lambda n: self.esperance(n) / (self._verif(n + 1) + n * t_b)       # noqa: E731
        n = max(range(bas, haut + 1), key=score)
        if score(n) < MARGE / self._verif(1):                # jetons par seconde : le jeton par jeton fait mieux
            self.sans_brouillon += 1
            if self.sans_brouillon % REESSAI:
                self.dernier_n = 0
                return 0
        elif self.depuis_pas >= REFRAIS:                     # le brouillon paie : le temps d'un jeton seul est quand
            self.dernier_n = 0                               # même remesuré de temps en temps
            return 0
        self.dernier_n = n
        return n

    def temps_verif(self, T: int) -> float:
        """Temps estimé (s) d'une vérification de T jetons (mesuré, sinon extrapolé : _verif)."""
        return self._verif(T)

    def debit(self, limite: int | None = None) -> float:
        """Jetons gardés par seconde du meilleur choix de la tête MTP (n de N_MIN à `limite`, ou le jeton seul), sans
        rien changer au réglage : ce que le brouillon par copie (copie.py) doit battre."""
        seul = 1.0 / self._verif(1)
        haut = self.n_max if limite is None else min(self.n_max, int(limite))
        if haut < self.n_min:
            return seul
        t_b = self.t_brouillon if self.t_brouillon is not None else 0.15 * self._verif(1)
        return max([seul] + [self.esperance(n) / (self._verif(n + 1) + n * t_b) for n in range(self.n_min, haut + 1)])

    def noter_verif(self, T: int, t: float) -> None:
        """Temps d'une vérification de T jetons dont le brouillon ne vient pas de la tête (copie.py) : seul le temps
        compte (l'acceptation de la tête n'en dit rien)."""
        if T >= 2:
            self.t_verif[T] = t if T not in self.t_verif else 0.8 * self.t_verif[T] + 0.2 * t

    def debut_requete(self) -> None:
        """Nouvelle requête (generateur.py) : chaque taille de vérification et le jeton seul seront remesurés une fois
        dans ses premiers tours (moyennes glissantes gardées). Sur Flash-Next, le coût d'une vérification dépend de
        l'état du cache d'experts, qui change d'une requête à l'autre (froid, chaud) : des temps mesurés à froid,
        gardés tels quels, faisaient choisir de mauvaises tailles (banc du 07/12/2026)."""
        self.mesures = {T: min(c, ESSAIS - 1) for T, c in self.mesures.items()}

    def noter_pas(self, t: float) -> None:
        """Un jeton lu seul (tour sans brouillon) en t secondes."""
        self.t_verif[1] = t if 1 not in self.t_verif else 0.8 * self.t_verif[1] + 0.2 * t
        self.mesures[1] = self.mesures.get(1, 0) + 1
        self.depuis_pas = 0

    def noter(self, propose: int, accepte: int, t_brouillon: float, t_verif: float, mesure: bool = True) -> None:
        """Un tour : `propose` jetons de brouillon, `accepte` gardés ; temps du brouillon et de la vérification.
        mesure=False (vérification « de chauffe » : graphe rejoué tracé ou capturé, voir Architecture.chauffe) :
        l'acceptation compte, pas les temps, qui fausseraient longtemps la moyenne glissante."""
        if propose < 1:
            return
        self.succes = self.succes * OUBLI + accepte
        self.echecs = self.echecs * OUBLI + (1 if accepte < propose else 0)
        for j in range(min(propose, len(self.par_position))):          # positions vues : 1 … accepte + 1
            if j > accepte:
                break
            s, e = self.par_position[j]
            self.par_position[j] = [s * OUBLI + (1 if j < accepte else 0), e * OUBLI + (1 if j == accepte else 0)]
        self.depuis_pas += 1
        if mesure:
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
                "tours_sans_brouillon": self.sans_brouillon,
                "proposes": self.proposes, "acceptes": self.acceptes,
                "acceptation": round(self.acceptes / self.proposes, 4) if self.proposes else None,
                "alpha": round(self.alpha, 4),
                "alpha_positions": [round(self.alpha_position(j), 4) for j in range(1, self.n_max + 1)],
                "ms_brouillon": None if self.t_brouillon is None else round(1000 * self.t_brouillon, 2),
                "ms_verification": {str(T): round(1000 * v, 2) for T, v in sorted(self.t_verif.items())}}


__all__ = ["N_MAX", "N_MIN", "Reglage", "accepter", "choisir", "distribution"]
