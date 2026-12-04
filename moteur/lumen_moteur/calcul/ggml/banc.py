# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Micro-banc du premier lancement pour F-ggml (lot C2 ; placement.MicroBanc, docs/multiplateforme.md § 4.3).

  MicroBancGgml(octets=256 Mio, duree_s=1.0, fils=None).mesurer(puce) -> placement.Mesure
      Processeur (pilote « cpu ») : des poids Q4_0 plus gros que les caches, un produit matrice × vecteur rejoué
      (F.rejouable, comme une étape de génération) pendant ~duree_s ; bande passante = octets de poids lus par
      seconde. Puis le coût des petits lots (lot P3, Mesure.lots) : un produit de 1, 2, … LOTS lignes par des poids
      Q4_K (le format des modèles K-quants), relatif à une ligne ; c'est ce que coûte, sur le processeur, la
      vérification d'un brouillon MTP de 1 à LOTS − 1 jetons (placement.planifier_carte en tire la place de la tête
      MTP). Les autres pilotes (vulkan, cuda, hip, sycl, metal) ne sont pas mesurés dans ce lot : Mesure(erreur=…),
      sans jamais toucher la puce graphique (lots P2 et P3). Ne lève jamais d'exception (contrat de MicroBanc).
      F : le CalculGgml à mesurer (celui du modèle qu'on charge, carte comprise : les poids du banc restent en RAM et
      un produit de moins de 32 lignes se calcule sur le processeur) ; None : un F-ggml processeur à part.
  choisir_fils(candidats, …) -> (meilleur, {fils: octets/s})
      Le nombre de fils qui lit le plus vite les poids (la génération est bornée par la mémoire : au-delà d'un
      certain nombre, plus de fils n'apportent rien).

Usage (placement.py) : machine = appliquer_banc(machine, lancer_banc(machine, MicroBancGgml())) avant planifier().
"""
from __future__ import annotations

import time

import numpy as np

from ...placement import LOTS_BANC, Mesure, Puce

MIO = 1 << 20


def _q4_0(rng: np.random.Generator, lignes: int, entrees: int) -> np.ndarray:
    """Octets Q4_0 aléatoires valides : par bloc de 32 poids, d (f16, petit) puis 16 octets de codes 4 bits."""
    nb = lignes * entrees // 32
    b = rng.integers(0, 256, (nb, 18), dtype=np.uint8)
    d = (rng.uniform(0.5, 1.5, nb) * 0.01).astype("<f2")
    b[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    return b.reshape(-1)


def _q4_k(rng: np.random.Generator, lignes: int, entrees: int) -> np.ndarray:
    """Octets Q4_K aléatoires valides : par bloc de 256 poids (144 octets), d et dmin (f16, petits), 12 octets
    d'échelles 6 bits puis 128 octets de codes 4 bits."""
    nb = lignes * entrees // 256
    b = rng.integers(0, 256, (nb, 144), dtype=np.uint8)
    for k in (0, 2):
        v = (rng.uniform(0.5, 1.5, nb) * 0.001).astype("<f2")
        b[:, k:k + 2] = v.view(np.uint8).reshape(nb, 2)
    return b.reshape(-1)


class MicroBancGgml:
    """Mesure de la bande passante utile en génération, par F-ggml (voir l'en-tête)."""

    ENTREES = 4096

    def __init__(self, octets: int = 256 * MIO, duree_s: float = 1.0, fils: int | None = None, F=None):
        self.octets, self.duree_s, self.fils, self._F = int(octets), float(duree_s), fils, F

    def _calcul(self):
        if self._F is None:
            from .. import charger
            self._F = charger("ggml-cpu")
        return self._F

    def debit(self, fils: int | None = None) -> tuple[float, float]:
        """(octets de poids lus par seconde, durée mesurée) pour `fils` fils (None : réglage courant)."""
        F = self._calcul()
        ancien = F.fils
        if fils is not None:
            F.regler_fils(fils)
        try:
            lignes = max(32, self.octets // (self.ENTREES // 32 * 18))
            brut = _q4_0(np.random.default_rng(20261126), lignes, self.ENTREES)
            w = F.poids_octets(brut, "Q4_0", (lignes, self.ENTREES), nom="banc")
            x = F.entree(np.random.default_rng(1).standard_normal((1, self.ENTREES)).astype(np.float32))
            produit = F.rejouable(lambda v: F.lin(v, w))
            F.vers_numpy(produit(x))                                     # traçage et premier calcul (pages chaudes)
            n, t0 = 0, time.perf_counter()
            while True:
                y = produit(x)
                n += 1
                if n % 4 == 0:
                    F.vers_numpy(y)
                    if time.perf_counter() - t0 >= self.duree_s:
                        break
            F.vers_numpy(y)
            duree = time.perf_counter() - t0
            return brut.nbytes * n / duree, duree
        finally:
            if fils is not None:
                F.regler_fils(ancien)

    def lots(self, n: int = LOTS_BANC, duree_s: float | None = None) -> tuple[float, ...]:
        """Temps d'un produit de 1, 2, … n lignes d'activations par des poids Q4_K plus gros que les caches, relatif
        à une ligne : (1,0, t₂/t₁, …). Les tailles sont mesurées en alternance (plusieurs tours), pour que la
        fréquence du processeur et le reste de la machine pèsent autant sur chacune ; on garde le meilleur temps."""
        F = self._calcul()
        duree = self.duree_s if duree_s is None else float(duree_s)
        lignes = max(32, self.octets // (self.ENTREES // 256 * 144))
        brut = _q4_k(np.random.default_rng(20261204), lignes, self.ENTREES)
        w = F.poids_octets(brut, "Q4_K", (lignes, self.ENTREES), nom="banc_lots")
        rng = np.random.default_rng(2)
        produit = F.rejouable(lambda v: F.lin(v, w))
        entrees = {}
        for T in range(1, n + 1):
            entrees[T] = F.entree(rng.standard_normal((T, self.ENTREES)).astype(np.float32))
            F.vers_numpy(produit(entrees[T]))                         # traçage, premier calcul, pages chaudes
        meilleurs = {T: float("inf") for T in entrees}
        fin = time.perf_counter() + duree
        while time.perf_counter() < fin or any(v == float("inf") for v in meilleurs.values()):
            for T, x in entrees.items():
                t0 = time.perf_counter()
                for _ in range(2):
                    y = produit(x)
                F.vers_numpy(y)
                meilleurs[T] = min(meilleurs[T], (time.perf_counter() - t0) / 2)
        t1 = meilleurs[1]
        return tuple(round(meilleurs[T] / t1, 3) for T in sorted(meilleurs))

    def mesurer(self, puce: Puce) -> Mesure:
        if puce.pilote != "cpu":
            return Mesure(puce.pilote, puce.nom, erreur=f"pilote « {puce.pilote} » : micro-banc pas encore écrit "
                                                        f"(lots P2 et P3)", version_pilote=puce.version_pilote)
        try:
            debit, duree = self.debit(self.fils)
        except Exception as e:                                            # contrat : jamais d'exception
            return Mesure("cpu", puce.nom, erreur=f"{type(e).__name__} : {e}", version_pilote=puce.version_pilote)
        try:
            lots = self.lots()
        except Exception:                                                 # noqa: BLE001 (le débit suffit au plan)
            lots = None
        return Mesure("cpu", puce.nom, bande_passante=debit, duree_s=duree, version_pilote=puce.version_pilote,
                      lots=lots)

    def choisir_fils(self, candidats=(1, 2, 4, 6, 8, 12, 16), marge: float = 0.03) -> tuple[int, dict[int, float]]:
        """Le plus petit nombre de fils à moins de `marge` du meilleur débit (moins de fils : moins de chaleur, et
        de la place pour le Python et le disque)."""
        mesures = {f: self.debit(f)[0] for f in candidats}
        meilleur = max(mesures.values())
        choix = min(f for f, d in mesures.items() if d >= (1 - marge) * meilleur)
        return choix, mesures


__all__ = ["MicroBancGgml"]
