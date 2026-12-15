# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Experts de qwen4exp calculés tout entiers par la carte, quand ils ne tiennent PAS tous dans sa mémoire et dans la RAM
épinglée : trois étages, carte, RAM épinglée, SSD. Suite d'experts_directs.py (mêmes fiches, mêmes numéros de place),
pour les modèles trop gros pour lui (Qwen3.8-Flash-Next IQ3_XXS : 40 Gio d'experts, dont ≈ 20 en mémoire).

Génération : un jeton reste UN graphe de la carte, mais il s'arrête à chaque couche, une fois ses experts choisis
(F.arret, calcul/ggml/graphe.Etapes ; ≈ 15 µs). servir() regarde où ils sont rangés, lit sur le SSD ceux qui manquent
(LecturesGroupees : ≈ 0,5 ms l'un), à la place des moins utiles de la RAM, et donne leurs places à la suite du graphe.
Qui manque : avec 20 Gio en mémoire, ≈ 11 experts par jeton sur les 480 demandés (relevé du 13/12/2026, 13 conversations),
parce que ceux qui viennent de servir restent.

Qui reste en RAM : les plus récemment demandés, avec une avance pour ceux que le profil du modèle dit courants (AVANCE).
Simulé sur ce relevé, aucun dosage de récence et de fréquence ne fait mieux, à 2 % près. Entre deux jetons, adapter()
échange comme avant les experts de la carte contre de plus demandés de la RAM.

Prompts : relais_choisis() rassemble sur la carte (le relais) les seuls experts que ces jetons demandent, d'où qu'ils
viennent, dans l'ordre où ils arrivent ; les produits par lots y lisent des rangs. Ceux du SSD passent par un petit tampon
épinglé, sans chasser personne ; rapatrier() range ensuite en RAM ceux que le prompt rend utiles.
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from .experts_directs import GIO, LOT_LECTURE, ExpertsDirects, _Classe

ABSENT = -(1 << 31)                   # place d'un expert qui n'est ni sur la carte ni en RAM
TRANSIT = 64                          # fiches du tampon épinglé des prompts, sauf avis contraire
FILE = 64                             # victimes préparées d'avance par classe
PLACES_MIN = 2                        # places de RAM par classe, au moins : autant de fois les experts d'un jeton
PERIODE_FILE = 4                      # jetons après lesquels cette liste est refaite
AVANCE = 600.0                        # jetons d'avance, en récence, par demande attendue et par jeton (profil du modèle)


class ExpertsEtages(ExpertsDirects):
    """Voir l'en-tête du module. budget_ram : octets de RAM épinglée, transit compris ; k : experts demandés par couche
    et par jeton ; fiches_relais, fiches_transit : places de ces deux tampons (moins pour de gros experts)."""

    def __init__(self, F, gguf, couches: Sequence[int], budget: int, budget_ram: int, k: int, score=None,
                 journal=print, fiches_relais: int | None = None, fiches_transit: int = TRANSIT):
        super().__init__(F, gguf, couches, budget, score, journal, fiches_relais)
        self.k, self.fiches_transit = int(k), int(fiches_transit)
        self.lecteurs: dict = {}
        self.groupe = self.boite = self.transit = None
        self.jeton = 1                                           # numéro du jeton en cours
        self.lus = self.octets_lus = self.demandes = 0
        self.attente_s = 0.0
        p = self.score / np.maximum(self.score.sum(axis=1, keepdims=True), 1e-9) * self.k    # demandes par jeton
        for c in self.classes:
            c.avance = AVANCE * p[c.couches].reshape(-1)
            c.vu = np.full(c.total, int(-AVANCE), np.int64)      # dernier jeton qui a demandé l'expert
        self._relais_rangs = None
        n = len(self.couches)
        self.choix = np.zeros((n, self.k), np.int32)             # choix du routeur, jeton en cours
        self.octets_transit = self.fiches_transit * max(c.pas for c in self.classes)
        self._repartir_ram(int(budget_ram) - self.octets_transit)

    # ---------- répartition

    def _repartir_ram(self, budget: int) -> None:
        """Les experts de la RAM : les mieux notés par octet parmi ceux que la carte n'a pas. Au moins PLACES_MIN × k
        places par classe, plus une libre : un jeton doit toujours pouvoir loger les experts d'une couche."""
        minimum = [min(c.total - c.n_carte, PLACES_MIN * self.k) for c in self.classes]
        budget -= sum((m + 2) * c.pas for m, c in zip(minimum, self.classes))
        candidats = []
        for i, c in enumerate(self.classes):
            s = np.where(c.sur, -np.inf, self.score[c.couches].reshape(-1))
            ordre = np.argsort(-s, kind="stable")[:c.total - c.n_carte]
            c.ram = ordre[:minimum[i]]
            reste = ordre[minimum[i]:]
            candidats.append((s[reste] / c.pas, np.full(len(reste), c.pas, np.int64), np.full(len(reste), i), reste))
        notes, pas, cl, ex = (np.concatenate(v) for v in zip(*candidats))
        ordre = np.argsort(-notes, kind="stable")
        pris = ordre[np.cumsum(pas[ordre]) <= max(0, budget)]
        self.suffisant = budget >= 0
        for i, c in enumerate(self.classes):
            c.ram = np.concatenate([c.ram, ex[pris[cl[pris] == i]]]).astype(np.int64)
        self.octets_ram = self.octets_transit + sum((len(c.ram) + 1 + -(-(len(c.ram) + 1) // self._par_morceau(c))) * c.pas
                                                    for c in self.classes)
        total = max(float(self.score[self.couches].sum()), 1e-9)
        self.part_memoire = sum(float(s[c.sur].sum() + s[c.ram].sum()) for c, s in
                                ((c, self.score[c.couches].reshape(-1)) for c in self.classes)) / total

    def besoin(self) -> int:
        return self.octets_ram

    # ---------- chargement

    def _lecteur(self, mat):
        from ..es.lecteur import Lecteur
        if mat.fichier not in self.lecteurs:
            self.lecteurs[mat.fichier] = Lecteur(mat.fichier, sans_cache=True)
        return self.lecteurs[mat.fichier]

    def charger(self) -> None:
        from ..es.lecteur import LecturesGroupees
        t0 = time.perf_counter()
        F = self.F
        pas_max = max(c.pas for c in self.classes)
        try:
            for c in self.classes:
                c.arene = F.arene(c.n_carte * c.pas, "carte")
            self.relais = F.arene(self.octets_relais, "carte")
            self.boite = F.boite(max(self.couches) + 1, self.k)
            transit = F.arene(self.octets_transit + pas_max, "hote_epingle")
            for c in self.classes:
                self._epingler(c)
                c.source = F.table_fiches(c.arene, c.pas, c.n_carte)
            self.transit = transit
            self.groupe = LecturesGroupees()
            petit = min(LOT_LECTURE, self.fiches_transit)
            for c in self.classes:
                ids = np.flatnonzero(c.sur)
                c.occupants = ids.copy()
                c.place[ids] = np.arange(len(ids), dtype=np.int32)
                for a in range(0, len(ids), petit):
                    lot = ids[a:a + petit]
                    self._lire(c, lot, [transit.stockage.adresse + i * c.pas for i in range(len(lot))], self._lecteur)
                    c.arene.stockage.ecrire(a * c.pas, transit.stockage.vue_hote(0, len(lot) * c.pas))
                presents = c.ram[c.ram >= 0]
                for a in range(0, len(presents), 4 * LOT_LECTURE):
                    lot = presents[a:a + 4 * LOT_LECTURE]
                    self._lire(c, lot, [c.adresse(p) for p in c.place[lot]], self._lecteur)
        except BaseException:
            self.fermer()
            raise
        self._vues = {l: (self.classe[l], self.classe[l].rang[l] * self.nombre,
                          self._tranche(l, self.classe[l].place), self._tranche(l, self.classe[l].vu))
                      for l in self.couches}
        total = max(float(self.score[self.couches].sum()), 1e-9)
        self.part_usage = sum(float(self.score[c.couches].reshape(-1)[c.sur].sum()) for c in self.classes) / total
        nc, nr = sum(c.n_carte for c in self.classes), sum(len(c.ram) - 1 for c in self.classes)
        self.journal(f"experts lus par la carte : {nc} dans sa mémoire ({self.octets_arene / GIO:.2f} Gio) et {nr} en RAM "
                     f"épinglée ({self.besoin() / GIO:.2f} Gio) sur {self.nombre * len(self.couches)}, les autres sur le SSD "
                     f"({100 * (1 - self.part_memoire):.0f} % des demandes du profil) ; lus en "
                     f"{time.perf_counter() - t0:.1f} s")

    def _tranche(self, l: int, t: np.ndarray) -> np.ndarray:
        a = self.classe[l].rang[l] * self.nombre
        return t[a:a + self.nombre]

    def _epingler(self, c: _Classe) -> None:
        """Les places de RAM de la classe, une libre comprise. c.ram[i] : l'expert de la place c.places[i] (−1 : libre) ;
        c.case[expert] : ce rang i (−1 : pas en RAM)."""
        n, base = len(c.ram) + 1, c.arene.stockage.adresse
        places = []
        while n:
            m = min(n, self._par_morceau(c))
            S = self.F.arene((m + 1) * c.pas, "hote_epingle")
            c.epinglees.append(S)
            premiere = -(-(S.stockage.adresse - base) // c.pas)
            places.extend(range(premiere, premiere + m))
            n -= m
        if max(abs(places[0]), abs(places[-1])) >= -ABSENT:
            raise MemoryError("RAM épinglée trop loin de la mémoire de la carte pour un numéro de place sur 32 bits")
        c.places = np.asarray(places, np.int64)
        c.place[:] = ABSENT
        c.place[c.ram] = c.places[:len(c.ram)]
        c.case = np.full(c.total, -1, np.int64)
        c.case[c.ram] = np.arange(len(c.ram))
        c.ram = np.concatenate([c.ram, [-1]])
        c.libre = len(c.ram) - 1                                 # rang i de la place libre
        c.file, c.file_jeton, c.recours = [], 0, False       # victimes prêtes ; recours : certaines servent à ce jeton

    # ---------- un jeton de génération

    def poids(self, l: int, ids, w=None) -> tuple:
        """Dans une fonction rejouable : arrêt après les choix de la couche l (ids (1, k), leurs poids w), puis fiches
        lues aux places que servir() a mises dans la boîte."""
        F, c = self.F, self.classe[l]
        F.arret([ids] if w is None else [ids, w], lambda choix, l=l: self.servir(l, choix))
        places = F.reshape(F.vue(self.boite.tenseur, 0, l, l + 1), (self.k,))
        return F.lire_fiches(c.source, places, c.matrices, ids, self.relais if c.deborde else None)

    def servir(self, l: int, choix: np.ndarray) -> None:
        """Dans le fil de calcul, la carte au repos : les experts `choix` de la couche l ont tous une place au retour."""
        ids = choix.reshape(-1)
        c, _, place, vu = self._vues[l]
        self.choix[l] = ids
        vu[ids] = self.jeton
        p = place[ids]
        if p.min() == ABSENT:
            self._faire_venir(l, c, dict.fromkeys(ids[p == ABSENT].tolist()))
            p = place[ids]
        self.boite.ecrire(l, p)

    def _faire_venir(self, l: int, c: _Classe, manquants) -> None:
        t0 = time.perf_counter()
        a, demandes, arrivees = c.rang[l] * self.nombre, [], []
        for e in manquants:
            i = self._victime(l, c, [r for _, r in arrivees])
            adresse = c.adresse(c.places[i])
            c.bourrer(adresse)
            for mat, (_, _, d) in zip(self.matrices[l], c.matrices):
                demandes.append((self._lecteur(mat), mat.debut + e * mat.octets, mat.octets, adresse + d))
            arrivees.append((a + e, i))
        # la place garde son ancien occupant dans les tables jusqu'à la fin des lectures, mais plus ses octets : en cas
        # d'erreur, il est noté absent
        try:
            self.groupe.lire(demandes)
        except BaseException:
            for _, i in arrivees:
                self._vider(c, i)
            raise
        for x, i in arrivees:
            self._vider(c, i)
            c.ram[i], c.case[x], c.place[x] = x, i, c.places[i]
        self.lus += len(arrivees)
        self.octets_lus += len(arrivees) * c.pas
        self.attente_s += time.perf_counter() - t0

    def _vider(self, c: _Classe, i: int) -> None:
        v = int(c.ram[i])
        if v >= 0:
            c.ram[i], c.case[v], c.place[v] = -1, -1, ABSENT

    def _victime(self, l: int, c: _Classe, prises: list) -> int:
        """Le rang d'une place de RAM à reprendre pour la couche l : la moins bien notée, hors de `prises` et des experts
        demandés par cette couche ; ceux des couches précédentes de ce jeton (déjà calculées), en dernier recours."""
        a = c.rang[l] * self.nombre
        b = a + self.nombre
        if self.jeton - c.file_jeton >= PERIODE_FILE:
            c.file = []
        for _ in range(2):
            while c.file:
                i = c.file.pop()
                x = c.ram[i]
                if i == c.libre or i in prises:
                    continue
                if x < 0 or c.vu[x] != self.jeton or (c.recours and not a <= x < b):
                    return i
            # liste vide : les moins bien notées, la pire en dernier (pop)
            occ = c.ram
            note = np.where(occ < 0, -1e9, c.vu[occ] + c.avance[occ])
            courants = (occ >= 0) & (c.vu[occ] == self.jeton)
            note[courants] += 1e9
            note[courants & (occ >= a) & (occ < b)] = np.inf
            note[c.libre] = np.inf
            note[prises] = np.inf
            n = min(FILE, len(occ))
            pires = np.argpartition(note, n - 1)[:n]
            pires = pires[np.argsort(-note[pires], kind="stable")]
            pires = pires[np.isfinite(note[pires])]
            c.file, c.file_jeton = pires.tolist(), self.jeton
            c.recours = bool(len(pires)) and note[pires[0]] >= 5e8
        raise RuntimeError("experts : plus une place de RAM libre pour ce jeton")

    def finir_jeton(self) -> np.ndarray:
        """Après le calcul d'un jeton : ses choix (couches, k)."""
        self.jeton += 1
        self.demandes += self.choix.size
        return self.choix

    def finir_prompt(self, choix: np.ndarray) -> None:
        """Les choix (couches, T, k) d'un prompt entrent dans la récence, comme autant de jetons."""
        T = choix.shape[1]
        rangs = np.broadcast_to(self.jeton + np.arange(T)[:, None], choix.shape[1:])
        for l in self.couches:
            np.maximum.at(self._vues[l][3], choix[l].reshape(-1), rangs.reshape(-1))
        self.jeton += T

    # ---------- prompts

    def ouvrir_relais(self, l: int) -> None:
        """Le relais est vide, pour la couche l."""
        self._relais_rangs = np.full(self.nombre, -1, np.int32)
        self._relais_n, self._relais_couche = 0, l

    def relais_choisis(self, choix: np.ndarray) -> tuple:
        """Les experts `choix` (T, k) de la couche du relais, rassemblés sur la carte : (poids, rangs (T, k) i32). Les
        appels suivants, pour la même couche, gardent ceux qui y sont."""
        F, l = self.F, self._relais_couche
        c, a, place, _ = self._vues[l]
        rangs = self._relais_rangs
        voulus = np.unique(choix)
        voulus = voulus[rangs[voulus] < 0]
        ici = place[voulus] != ABSENT
        for lot, transit in ((voulus[ici], False), *((m, True) for m in self._morceaux(voulus[~ici]))):
            if not len(lot):
                continue
            if transit:
                places = self._par_transit(l, c, lot)
            else:
                places = place[lot]
            F.copier_fiches(c.source, F.entree_carte(np.ascontiguousarray(places, np.int32)), self.relais,
                            self._relais_n)
            rangs[lot] = np.arange(self._relais_n, self._relais_n + len(lot), dtype=np.int32)
            self._relais_n += len(lot)
            if transit:
                F.synchroniser()                                 # le transit peut resservir
        return (F.poids_fiches(self.relais, 0, c.pas, max(1, self._relais_n), c.matrices), rangs[choix])

    def _morceaux(self, v: np.ndarray) -> list:
        n = self.fiches_transit
        return [v[i:i + n] for i in range(0, len(v), n)]

    def _par_transit(self, l: int, c: _Classe, experts) -> np.ndarray:
        """Ces experts absents lus sur le SSD dans le tampon épinglé ; rend leurs places."""
        t0 = time.perf_counter()
        premiere = -(-(self.transit.stockage.adresse - c.arene.stockage.adresse) // c.pas)
        places = np.arange(premiere, premiere + len(experts), dtype=np.int64)
        a = c.rang[l] * self.nombre
        self._lire(c, [a + int(e) for e in experts], [c.adresse(p) for p in places], self._lecteur)
        self.lus += len(experts)
        self.octets_lus += len(experts) * c.pas
        self.attente_s += time.perf_counter() - t0
        return places

    # ---------- entre deux jetons

    def rapatrier(self, maximum: int) -> int:
        """Après un prompt (finir_prompt) : les experts absents les mieux notés prennent la place des moins bien notés de la
        RAM, `maximum` au plus. Aucun calcul ne doit être en cours."""
        propositions = []
        for j, c in enumerate(self.classes):
            s = c.vu + c.avance
            absents = np.flatnonzero(c.place == ABSENT)
            rangs = np.flatnonzero(c.ram >= 0)
            m = min(maximum, len(absents), len(rangs))
            if m <= 0:
                continue
            entrants = absents[np.argpartition(-s[absents], m - 1)[:m]]
            entrants = entrants[np.argsort(-s[entrants], kind="stable")]
            so = s[c.ram[rangs]]
            sortants = np.argpartition(so, m - 1)[:m]
            sortants = sortants[np.argsort(so[sortants], kind="stable")]
            gains = s[entrants] - so[sortants]
            propositions += [(float(g), j, int(x), int(rangs[i])) for g, x, i in zip(gains, entrants, sortants) if g > 0]
        propositions.sort(key=lambda g: -g[0])
        propositions = propositions[:maximum]
        for j, c in enumerate(self.classes):
            miens = [(x, i) for _, jj, x, i in propositions if jj == j]
            for x, i in miens:
                self._vider(c, i)
            for b in range(0, len(miens), 4 * LOT_LECTURE):
                lot = miens[b:b + 4 * LOT_LECTURE]
                self._lire(c, [x for x, _ in lot], [c.adresse(c.places[i]) for _, i in lot], self._lecteur)
                for x, i in lot:
                    c.ram[i], c.case[x], c.place[x] = x, i, c.places[i]
            if miens:
                c.file = []
                self.lus += len(miens)
                self.octets_lus += len(miens) * c.pas
        return len(propositions)

    def adapter(self, score: np.ndarray, maximum: int, seuil: float) -> int:
        """Comme ExpertsDirects.adapter, entre la carte et la RAM (les absents n'y entrent pas)."""
        propositions = []
        for j, c in enumerate(self.classes):
            s = score[c.couches].reshape(-1)
            rangs = np.flatnonzero(c.ram >= 0)
            dedans, dehors = s[c.occupants], s[c.ram[rangs]]
            m = min(maximum, c.n_carte, len(rangs))
            if m <= 0:
                continue
            sortants = np.argpartition(dedans, m - 1)[:m]
            sortants = sortants[np.argsort(dedans[sortants], kind="stable")]
            entrants = np.argpartition(-dehors, m - 1)[:m]
            entrants = entrants[np.argsort(-dehors[entrants], kind="stable")]
            gains = dehors[entrants] - dedans[sortants]
            propositions += [(float(g), j, int(p), int(rangs[i])) for g, p, i in zip(gains, sortants, entrants) if g > seuil]
        propositions.sort(key=lambda g: -g[0])
        propositions = propositions[:maximum]
        for j, c in enumerate(self.classes):
            echanges = []
            for _, jj, p, i in propositions:
                if jj != j:
                    continue
                v, x, q = int(c.occupants[p]), int(c.ram[i]), c.libre     # v sort de la carte, x y entre
                echanges.append((p, c.adresse(c.places[q]), c.adresse(c.places[i])))
                c.ram[q], c.case[v], c.place[v], c.sur[v] = v, q, c.places[q], False
                c.ram[i], c.case[x], c.place[x], c.sur[x] = -1, -1, p, True
                c.occupants[p], c.libre = x, i
            if echanges:
                self.F.echanger_fiches(c.arene, c.pas, echanges)
                self.echanges += len(echanges)
                self.octets_echanges += 2 * len(echanges) * c.pas
        return len(propositions)

    def stats(self) -> dict:
        s = super().stats()
        s.update(processeur="aucun : RAM épinglée lue par la carte, le reste lu sur le SSD",
                 ram={"mode": "RAM épinglée et SSD", "octets_arene": self.besoin(),
                      "places": sum(len(c.ram) for c in self.classes), "lus": self.lus, "octets_lus": self.octets_lus,
                      "demandes": self.demandes, "attente_ssd_s": round(self.attente_s, 3)})
        return s

    def fermer(self) -> None:
        super().fermer()
        self.boite = self.transit = None
        if self.groupe is not None:
            self.groupe.fermer()
            self.groupe = None
        for lec in self.lecteurs.values():
            lec.fermer()
        self.lecteurs = {}


__all__ = ["ExpertsEtages"]
