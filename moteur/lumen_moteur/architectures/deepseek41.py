# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
DeepSeek V4.1 (« deepseek41 » : DeepSeek-V4.1-Flash) écrit contre F-ggml. Le calcul suit l'implémentation publique de
DeepSeek (licence MIT, huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017, dossier inference/ : model.py, engram.py,
kernel.py) ; le code est le nôtre.

Une couche :
  - Hyper-connexions : le flux a quatre copies. Chaque sous-bloc (attention, experts) tire de ces copies, d'un seul
    produit, trois mélanges : pre (entrée du sous-bloc SUIVANT), post (où verser la sortie) et comb (4 × 4, rendue
    doublement stochastique par Sinkhorn).
  - Attention : 64 têtes de 512 sur une clé unique qui est aussi la valeur. Chaque jeton voit les 128 derniers, et, à
    partir de la couche 2, les 512 positions comprimées que choisit un indexeur, plus un puits par tête. La mémoire d'une
    conversation est donc petite : un anneau de 128 lignes par couche, et quatre caches comprimés (couches 2, 8, 14 : une
    ligne pour deux jetons ; couche 20 : une par jeton), que les couches suivantes relisent.
  - Experts : 6 sur 384, notes √softplus, sorties bornées, plus un expert partagé.
  - Engram (couches 1 et 14) : 24 lignes d'une table de 110 Go, choisies par les quatre derniers jetons, versées dans le
    flux à travers une porte. Lues à la demande dans leur fichier, jamais chargées.

Où vont les choses : la partie dense et les états sur la carte ; les experts sur trois étages (experts_etages.py : carte,
RAM épinglée, SSD). Un jeton de génération est un graphe rejoué qui s'arrête à chaque couche le temps de trouver ses
experts. Un prompt se lit couche par couche, GROUPE jetons à la fois : chaque expert n'est lu qu'une fois par groupe.

Laissé de côté : l'arrondi des activations sur 8 et 4 bits du code officiel (il imite la mémoire de ses serveurs), la
vision et le brouillon DSpark.
"""
from __future__ import annotations

import math
import os
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS, decoder
from . import Architecture, LectureInterrompue, Plan, inscrire, rejeu_ggml_permis
from .experts_etages import ExpertsEtages

ARCH = "deepseek41"
GIO = 1 << 30
GROUPE = 2048                 # jetons d'un prompt lus ensemble, couche par couche
MORCEAU = 128                 # jetons par passe d'attention d'un prompt (≈ 1 Mio de clés choisies par jeton, deux fois)
PALIERS = (1024, 4096, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)   # positions vues par un graphe rejoué
SEUIL_JETONS = 3              # au plus ce nombre de jetons : un par un, par le graphe rejoué
FICHES_RELAIS = 48            # experts d'un prompt rassemblés ensemble sur la carte
FICHES_TRANSIT = 16           # experts lus ensemble sur le SSD pour un prompt
FILS_ENGRAM = 16
MARGE_CARTE = 2.0             # Gio de la carte laissés aux calculs, au-delà des états et du relais
MARGE_RAM = 4.0               # Gio de RAM laissés libres
PART_RAM = 0.45               # part de la RAM pour les experts, au plus (Windows en épingle la moitié)
MIN_RAM = 3.0                 # Gio : en dessous, inutile d'essayer
RAPATRIES = 400               # experts remontés du SSD en RAM après un prompt, au plus
PART_ECONOME = 0.5            # mémoire « econome » : la moitié des experts sur la carte et en RAM
DEMI_VIE = 256.0              # jetons : oubli de l'usage récent des experts
JETONS_PROFIL = 64.0          # poids du profil du modèle face à l'usage récent, en jetons
PERIODE = 8                   # jetons entre deux révisions des experts de la carte
ECHANGES, ECHANGES_PROMPT, SEUIL_ECHANGE = 2, 64, 0.02
VAR_CARTE, VAR_RAM = "LUMEN_GGML_EXPERTS_GIO", "LUMEN_GGML_EXPERTS_RAM_GIO"


def _entiers(v) -> list[int]:
    return [int(x) for x in (v or [])]


class Config:
    """Les dimensions du modèle, lues dans l'en-tête ; refuse ce que ce module ne calcule pas."""

    def __init__(self, gguf):
        m = gguf.meta

        def lire(*cles, defaut=None):
            for cle in cles:
                v = m.get(f"{ARCH}.{cle}")
                if v is not None:
                    return v
            if defaut is None:
                raise ModeleNonPrisEnCharge(f"{ARCH} : {cles[0]} absent de l'en-tête")
            return defaut

        def refuser(quoi):
            raise ModeleNonPrisEnCharge(f"{ARCH} : {quoi}")

        self.couches = int(lire("block_count"))
        self.contexte = int(lire("context_length"))
        self.D = int(lire("embedding_length"))
        self.H = int(lire("attention.head_count"))
        self.d = int(lire("attention.key_length"))
        self.dr = int(lire("rope.dimension_count"))
        self.eps = float(lire("attention.layer_norm_rms_epsilon"))
        self.fenetre = int(lire("attention.sliding_window"))
        self.groupes = int(lire("attention.output_group_count"))
        self.rang_sortie = int(lire("attention.output_lora_rank"))
        self.Hi = int(lire("attention.indexer.head_count"))
        self.di = int(lire("attention.indexer.key_length"))
        self.choisis = int(lire("attention.indexer.top_k"))
        self.ratios = _entiers(lire("attention.compress_ratios"))[:self.couches]
        self.sources = _entiers(lire("kv_source_layer_ids", "attention.kv_source_layers"))
        self.indexees = _entiers(lire("index_source_layer_ids", "attention.indexer.source_layers"))
        self.candidate = int(lire("attention.candidate_source_layer_id", "attention.indexer.candidate_source_layer",
                                  defaut=-1))
        self.blocs_candidats = int(lire("attention.candidate_topk_blocks", "attention.indexer.candidate_top_k_blocks",
                                        defaut=2048))
        self.bloc = int(lire("attention.candidate_block_size", "attention.indexer.candidate_block_size", defaut=8))
        self.experts, self.k = int(lire("expert_count")), int(lire("expert_used_count"))
        self.gain = float(lire("expert_weights_scale", defaut=1.0))
        self.borne = float(np.ravel(lire("swiglu_clamp_exp", defaut=0.0))[0])
        self.hc = int(lire("hyper_connection.count"))
        self.tours = int(lire("hyper_connection.sinkhorn_iterations"))
        self.hc_eps = float(lire("hyper_connection.epsilon"))
        self.base = float(lire("rope.freq_base"))
        self.base_comprimee = float(lire("attention.compress_rope_freq_base", defaut=self.base))
        self.yarn = (float(lire("rope.scaling.factor", defaut=1.0)),
                     int(lire("rope.scaling.original_context_length", defaut=0)),
                     float(lire("rope.scaling.yarn_beta_fast", defaut=32.0)),
                     float(lire("rope.scaling.yarn_beta_slow", defaut=1.0)))
        self.engram = _entiers(lire("engram.layer_ids", "ple.layers", defaut=[]))
        if self.hc != 4 or self.groupes < 1 or self.H % self.groupes:
            refuser(f"{self.hc} copies du flux et {self.groupes} groupes de sortie")
        if int(lire("attention.head_count_kv")) != 1 or int(lire("attention.value_length")) != self.d:
            refuser("clés et valeurs séparées")
        if int(lire("expert_gating_func")) != 4 or not bool(lire("expert_weights_norm", defaut=True)):
            refuser("notes des experts autres que √softplus normalisées")
        if int(lire("expert_shared_count")) != 1 or self.borne <= 0:
            refuser("experts partagés ou bornes inattendus")
        if len(self.ratios) != self.couches or not set(self.ratios) <= {0, 1, 2}:
            refuser(f"rapports de compression {sorted(set(self.ratios))}")
        # la couche source de chacune, et les erreurs d'ordre que le calcul ne verrait pas
        self.source: list[int | None] = []
        for l, r in enumerate(self.ratios):
            s = max((x for x in self.sources if x <= l), default=None) if r else None
            if r and (s is None or self.ratios[s] != r or not any(s <= i <= l for i in self.indexees)):
                refuser(f"couche {l} sans source de clés comprimées")
            self.source.append(s)
        if "blk.0.ffn_gate_exps.weight" not in gguf.tenseurs:
            refuser("experts absents du fichier")
        inconnus = sorted({t.nom_type for t in gguf.tenseurs.values()} - set(DECODEURS) - {"I32", "I64"})
        if inconnus:
            refuser(f"format de poids {', '.join(inconnus)}")


def fichier_engram(gguf) -> Path | None:
    """Le fichier de la table Engram : celui que nomme l'en-tête, à côté du modèle."""
    nom = str(gguf.meta.get(f"{ARCH}.engram.file") or "")
    fichiers = getattr(gguf, "fichiers", None)
    if not fichiers:
        return None
    dossier = Path(fichiers[0]).parent
    if nom and Path(nom).name == nom and (dossier / nom).is_file():
        return dossier / nom
    return next((p for p in sorted(dossier.glob("*ngram*.gguf"))), None)


def _a_sa_table(gguf, couches: Sequence[int]) -> bool:
    return all(any(f"blk.{l}.engram_embd{fin}" in gguf.tenseurs for fin in ("", ".weight")) for l in couches)


def diagnostic(gguf) -> str | None:
    """Pour le catalogue : la raison d'un refus, ou None."""
    c = Config(gguf)
    if not _a_sa_table(gguf, c.engram) and fichier_engram(gguf) is None:
        return (f"table Engram absente : le fichier {gguf.meta.get(f'{ARCH}.engram.file') or '…Engram….gguf'} doit être à "
                f"côté du modèle")
    return None


class TableEngram:
    """Les lignes de la table Engram que demandent les quatre derniers jetons, lues dans le fichier projeté."""

    def __init__(self, gguf, couches: Sequence[int]):
        from ..gguf import ouvrir
        self.couches = list(couches)

        def lire(nom, *formes):
            t = gguf.tenseurs.get(nom)
            if t is None:
                raise ModeleNonPrisEnCharge(f"{ARCH} : {nom} absent du fichier")
            v = np.frombuffer(gguf.octets(nom), np.int32 if t.nom_type == "I32" else np.int64).astype(np.int64)
            return v.reshape(*formes) if formes else v

        n = len(self.couches)
        self.jetons = lire("engram_token_map.weight")
        self.mult = lire("engram_multipliers.weight", n, -1)                   # [couche][recul]
        self.premiers = lire("engram_primes.weight", n, -1)                    # [couche][(ordre − 2) × têtes + tête]
        self.decalages = lire("engram_offsets.weight", n, -1)
        self.ordre = self.mult.shape[1]
        self.tetes = self.premiers.shape[1] // (self.ordre - 1)
        self.vide = int(self.jetons[int(gguf.meta.get(f"{ARCH}.engram_pad_token_id", 2))])
        self.a_fermer, self.gguf = None, gguf
        if not _a_sa_table(gguf, self.couches):
            chemin = fichier_engram(gguf)
            if chemin is None:
                raise ModeleNonPrisEnCharge(f"{ARCH} : table Engram absente")
            self.gguf = self.a_fermer = ouvrir(chemin)
            if not _a_sa_table(self.gguf, self.couches):
                raise ModeleNonPrisEnCharge(f"{ARCH} : {chemin.name} n'est pas la table Engram de ce modèle")
        noms = [f"blk.{l}.engram_embd" for l in self.couches]
        self.noms = [nom if nom in self.gguf.tenseurs else nom + ".weight" for nom in noms]
        t = self.gguf.tenseurs[self.noms[0]]
        self.largeur, self.nom_type = int(t.dims[0]), t.nom_type
        self.par_ligne = [self.gguf.tenseurs[nom].nb_octets // int(self.gguf.tenseurs[nom].dims[1]) for nom in self.noms]
        self._fils = ThreadPoolExecutor(FILS_ENGRAM, thread_name_prefix="lumen-engram")

    def lignes(self, ids: Sequence[int], avant: Sequence[int]) -> np.ndarray:
        """(couches, T, colonnes) : les lignes à lire pour ids, précédés de `avant` (les derniers jetons de la suite)."""
        n, T = self.ordre - 1, len(ids)
        avant = list(avant)[-n:]
        c = self.jetons[np.asarray(avant + list(ids), dtype=np.int64)]
        c = np.concatenate([np.full(n - len(avant), self.vide, np.int64), c])
        recul = np.stack([c[n - i:n - i + T] for i in range(self.ordre)])          # [recul][jeton]
        sorties = []
        for mult, premiers, decal in zip(self.mult, self.premiers, self.decalages):
            h, colonnes = recul[0] * mult[0], []
            for i in range(1, self.ordre):
                h = h ^ (recul[i] * mult[i])
                colonnes.append(h[:, None] % premiers[(i - 1) * self.tetes:i * self.tetes][None, :])
            sorties.append(np.concatenate(colonnes, axis=1) + decal[None, :])
        return np.stack(sorties)

    def lire(self, ids: Sequence[int], avant: Sequence[int]) -> list[np.ndarray]:
        """Par couche Engram : (T, colonnes × largeur) float32."""
        sorties, T = [], len(ids)
        for nom, octets, lignes in zip(self.noms, self.par_ligne, self.lignes(ids, avant)):
            uniques, ou = np.unique(lignes.reshape(-1), return_inverse=True)
            table = np.frombuffer(self.gguf.octets(nom), np.uint8).reshape(-1, octets)
            morceaux = np.array_split(uniques, min(FILS_ENGRAM, max(1, uniques.size // 3)))
            brut = np.concatenate(list(self._fils.map(table.__getitem__, morceaux)))
            del table
            valeurs = np.asarray(decoder(self.nom_type, brut), np.float32).reshape(-1, self.largeur)
            sorties.append(valeurs[ou].reshape(T, -1))
        return sorties

    def fermer(self) -> None:
        self._fils.shutdown(wait=True)
        if self.a_fermer is not None:
            try:
                self.a_fermer.fermer()
            except BufferError:
                pass


def facteurs_yarn(dims: int, base: float, facteur: float, origine: int, rapide: float, lente: float) -> np.ndarray:
    """Ce par quoi YaRN divise chaque fréquence : 1 pour les courtes longueurs d'onde, `facteur` pour les longues, une
    rampe entre les deux."""
    f = 1.0 / base ** (np.arange(0, dims, 2, dtype=np.float64) / dims)

    def rang(tours):
        return dims * math.log(origine / (tours * 2 * math.pi)) / (2 * math.log(base))

    bas, haut = max(math.floor(rang(rapide)), 0), min(math.ceil(rang(lente)), dims - 1)
    doux = 1.0 - np.clip((np.arange(dims // 2) - bas) / max(haut - bas, 1e-3), 0.0, 1.0)
    return (f / (f / facteur * (1.0 - doux) + f * doux)).astype(np.float32)


@dataclass
class EtatDeepSeek:
    """Une conversation. Ses tenseurs sont ceux de la carte tant qu'elle y est (arch._occupant) ; sinon `ram`, une copie
    que plus rien ne modifie (deux états peuvent la partager)."""
    arch: "DeepSeek41"
    longueur: int = 0
    ids: list[int] = field(default_factory=list)
    ram: list | None = None

    def copie(self) -> "EtatDeepSeek":
        return self.arch.copier_etat(self)


class _Couche:
    def __init__(self, p: dict, experts):
        self.p, self.experts = p, experts


@inscrire(ARCH)
class DeepSeek41(Architecture):
    """Voir l'en-tête du module."""

    contexte_extensible = False
    # Long contexte pour peu de mémoire : seules 4 couches sources gardent K et I compressés (float16, d + di par ligne,
    # rapports 2, 2, 2, 1), ≈ 3,2 Ko par jeton : 32 768 → 0,1 Go, 262 144 → 0,84 Go sur la carte (le reste va aux
    # experts). Les instantanés en RAM ne copient que les lignes écrites (_vers_ram). LUMEN_CONTEXTE=<n> passe devant.
    contexte_defaut_auto = 262144

    def __init__(self, journal=None) -> None:
        self.journal = journal or (lambda s: sys.stderr.write(f"[lumen] {s}\n"))
        self.experts = self.table = self._interrompre = None
        self._etape_rejouee = None

    # ================================================================================================ chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None or getattr(F, "indexeur_eclair", None) is None:
            raise ModeleNonPrisEnCharge(f"{ARCH} : seulement avec le calcul ggml")
        t0 = time.perf_counter()
        self.F, self.plan = F, replace(plan) if plan is not None else Plan()
        c = self.c = Config(gguf)
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.contexte_max = c.contexte
        self.capacite_max = min(c.contexte, max(1024, -(-int(self.plan.contexte) // 1024) * 1024))
        self.instantanes = 2 if self.plan.memoire == "econome" else 4
        self.mtp, self.mtp_raison = None, "pas de brouillon pour DeepSeek V4.1 dans ce moteur"
        carte = bool(getattr(F, "sur_carte", False))
        F.hors_carte = lambda nom: "_exps." in nom
        regler = getattr(getattr(F, "m", None), "regler_dechargement", None)
        if callable(regler):
            regler(False)
        entree = getattr(F, "entree_carte", F.entree)
        self.emb = F.poids(gguf, "token_embd.weight")
        self.vocabulaire = F.forme(self.emb)[0]
        self.sortie = F.poids(gguf, "output.weight") if "output.weight" in gguf.tenseurs else self.emb
        self.norme = F.poids(gguf, "output_norm.weight", dense=True)
        par_couche: list[dict] = [{} for _ in range(c.couches)]
        for nom, t in gguf.tenseurs.items():
            if not nom.startswith("blk.") or "engram_embd" in nom or "_exps." in nom:
                continue
            l, reste = nom[4:].split(".", 1)
            if int(l) < c.couches:
                cle = reste[:-7] if reste.endswith(".weight") else reste
                par_couche[int(l)][cle] = F.poids(gguf, nom, dense=t.nom_type == "F32")
        self.couches = []
        for l, p in enumerate(par_couche):
            for x in ("attn", "ffn"):                       # échelles des mélanges, et leurs bases, rangées sur la carte
                e = np.asarray(F.vers_numpy(p[f"hc_{x}_scale"]), np.float32).reshape(-1)
                b = np.asarray(F.vers_numpy(p[f"hc_{x}_base"]), np.float32).reshape(-1)
                p[f"hc_{x}_scale"], p[f"hc_{x}_base"] = entree(e), entree(b)
                p[f"hc_{x}_s8"] = entree(np.repeat(e[:2], c.hc)[None, :])
                p[f"hc_{x}_b8"] = entree(b[None, :2 * c.hc])
            if l in c.engram:
                w = (np.asarray(F.vers_numpy(F.dense(p["engram_q"])), np.float32)
                     * np.asarray(F.vers_numpy(F.dense(p["engram_k"])), np.float32)).reshape(1, c.hc, c.D)
                p["engram_qk"] = entree(w * np.float32(c.D ** -0.5))
                del p["engram_q"], p["engram_k"]
            experts = None
            if not carte:
                experts = tuple(F.poids(gguf, f"blk.{l}.ffn_{e}_exps.weight") for e in ("gate", "up", "down"))
            self.couches.append(_Couche(p, experts))
        self.table = TableEngram(gguf, c.engram) if c.engram else None
        self.facteurs = entree(facteurs_yarn(c.dr, c.base_comprimee, *c.yarn)) if c.yarn[1] else None
        self.blocs = None
        if 0 <= c.candidate < c.couches:
            n = self._lignes(self.capacite_max, c.ratios[c.candidate])
            if n > c.bloc * c.blocs_candidats:
                self.blocs = entree(np.arange(n, dtype=np.int32).reshape(-1, c.bloc))
        self._tables: dict = {}
        self._creer_etats()
        rep = getattr(F, "repartition", None)
        self.journal(f"partie dense chargée en {time.perf_counter() - t0:.1f} s"
                     + (f" ({rep.explication()})" if rep is not None else ""))
        self._usage = np.zeros((c.couches, c.experts))
        self._jetons_usage, self._jetons_generes = 0.0, 0
        self.usage_total = np.zeros((c.couches, c.experts), np.int64)       # depuis le chargement (outils/profil_f.py)
        self._profil_jeton = None
        self.etages = False
        if carte:
            self._charger_experts(gguf)
        self._etape_rejouee = F.rejouable(self._etape)
        self.rejouer = rejeu_ggml_permis()
        self.chauffe = False

    def _creer_etats(self) -> None:
        """La mémoire d'une conversation, une seule fois, à des adresses fixes (graphes rejoués)."""
        F, c = self.F, self.c
        entree = getattr(F, "entree_carte", F.entree)
        self._etats = []
        for l in range(c.couches):
            e = {"w": entree(np.zeros((c.fenetre, c.d), np.float32))}
            if c.source[l] == l:
                n = self._lignes(self.capacite_max, c.ratios[l])
                e["K"] = entree(np.zeros((n, c.d), np.float16), "f16")
                e["I"] = entree(np.zeros((n, c.di), np.float16), "f16")
                if c.ratios[l] > 1:
                    e["pk"] = entree(np.zeros((2, c.d), np.float32))
                    e["ps"] = entree(np.zeros((2, c.d), np.float32))
            self._etats.append(e)
        self._occupant = None

    def _charger_experts(self, gguf) -> None:
        """Les experts sur trois étages ; avec moins de RAM si le système en refuse."""
        F, c = self.F, self.c
        from ..placement import _ram, _systeme
        profil = self._profil()
        if profil is not None and np.shape(profil) == (c.couches, c.experts):
            p = np.asarray(profil, np.float64)
            self._profil_jeton = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-9) * c.k
        else:
            profil = None
        libre, _ = F.m.memoire_carte()
        part_mode = PART_ECONOME if self.plan.memoire == "econome" else 1.0
        budget = self._gio(VAR_CARTE, max(0.0, libre / GIO - MARGE_CARTE) * part_mode)
        totale, _, disponible = _ram(_systeme())
        permis = self._gio(VAR_RAM, min(disponible / GIO - MARGE_RAM, PART_RAM * totale / GIO) * part_mode)
        raison = ""
        for essai, part in enumerate((1.0, 0.85, 0.7, 0.5)):
            ram = permis * part
            if ram < MIN_RAM and not os.environ.get(VAR_RAM, "").strip():
                raison = raison or f"{max(0.0, permis):.1f} Gio de RAM libres, {MIN_RAM:.0f} au moins"
                break
            e = ExpertsEtages(F, gguf, range(c.couches), int(budget * GIO), int(ram * GIO), c.k, profil, self.journal,
                              fiches_relais=FICHES_RELAIS, fiches_transit=FICHES_TRANSIT)
            if not e.suffisant or e.octets_relais >= budget * GIO:
                raison = raison or "pas assez de mémoire sur la carte"
                break
            try:
                e.charger()
            except MemoryError as erreur:
                raison = f"{e.besoin() / GIO:.1f} Gio demandés, {erreur}"
                self.journal(f"experts : {raison}")
                time.sleep(0.5 * essai)
                continue
            self.experts, self.etages = e, True
            self.budget_experts_gio = round(e.octets_arene / GIO, 2)
            self.budget_ram_gio = round(e.besoin() / GIO, 2)
            self._lacher_fichiers(gguf)
            return
        raise ModeleNonPrisEnCharge(f"DeepSeek V4.1 : mémoire insuffisante pour les experts ({raison})")

    def _lacher_fichiers(self, gguf) -> None:
        """Les fichiers des experts, lus en direct à chaque jeton, ne restent pas projetés (Gguf.lacher : Windows
        vérifierait chaque page). La table des mots, si elle y est lue, passe en RAM."""
        if getattr(self.emb, "projection", False):
            t, liee = gguf.tenseurs["token_embd.weight"], self.sortie is self.emb
            self.emb = self.F.poids_octets(np.frombuffer(gguf.octets("token_embd.weight"), np.uint8).copy(), t.nom_type,
                                           tuple(reversed(t.dims)), nom="token_embd.weight")
            self.sortie = self.emb if liee else self.sortie
        for fichier in {m.fichier for ms in self.experts.matrices.values() for m in ms}:
            if not gguf.lacher(fichier):
                self.journal(f"{os.path.basename(fichier)} reste projeté en mémoire : experts lus moins vite sur le SSD")

    @staticmethod
    def _gio(variable: str, defaut: float) -> float:
        try:
            return float(os.environ.get(variable, "").strip().replace(",", ".") or defaut)
        except ValueError:
            return defaut

    def _profil(self):
        if not self.chemin:
            return None
        try:
            from ..preparation import chemin_profil
            p = chemin_profil(self.chemin)
            return np.load(p) if p.exists() else None
        except (OSError, ValueError, ImportError):
            return None

    def fermer(self) -> None:
        liberer = getattr(self._etape_rejouee, "liberer", None)
        if callable(liberer):
            liberer()
        self._etape_rejouee = None
        if self.experts is not None:
            self.experts.fermer()
            self.experts = None
        if self.table is not None:
            self.table.fermer()
            self.table = None
        self._etats, self._occupant, self._tables = [], None, {}

    @property
    def memoire(self) -> str:
        return self.plan.memoire

    def changer_memoire(self, memoire: str) -> dict:
        """Les places des experts se décident au chargement : refusé (501), et Lumen redémarre le moteur (≈ 15 s)."""
        raise NotImplementedError("DeepSeek V4.1 : le réglage de mémoire se prend au chargement")

    def regler_interruption(self, interrompre) -> bool:
        self._interrompre = interrompre
        return True

    # ================================================================================================ états

    def signature_etat(self) -> str:
        return f"{type(self).__name__}-1:{self.c.couches}x{self.c.d}"

    def exporter_etat(self, etat: EtatDeepSeek) -> tuple[dict, dict]:
        """(tableaux NumPy, description) d'un état, pour le disque : les lignes écrites, telles quelles."""
        copies = self._vers_ram(etat.longueur) if self._est_la(etat) else etat.ram
        if not etat.longueur or copies is None:
            raise ValueError("DeepSeek V4.1 : état vide")
        return ({f"{l}.{k}": np.array(self.F.vers_numpy(t)) for l, d in enumerate(copies) for k, t in d.items()},
                {"longueur": etat.longueur})

    def importer_etat(self, tableaux: dict, meta: dict) -> EtatDeepSeek:
        """L'état écrit par exporter_etat ; ses jetons (ids) sont remis par l'appelant."""
        F, n = self.F, int(meta["longueur"])
        if not 0 < n <= self.capacite_max:
            raise ValueError(f"DeepSeek V4.1 : état de {n} jetons, au-delà du contexte ({self.capacite_max})")
        ram = []
        for l, e in enumerate(self._etats):
            d = {}
            for k, t in e.items():
                v, forme = tableaux[f"{l}.{k}"], F.forme(t)
                lignes = min(forme[0], -(-n // self.c.ratios[l])) if k in ("K", "I") else forme[0]
                if v.shape != (lignes, *forme[1:]) or v.dtype != (np.float16 if k in ("K", "I") else np.float32):
                    raise ValueError(f"DeepSeek V4.1 : {l}.{k} de forme {v.shape}, {v.dtype}")
                d[k] = F.entree(np.ascontiguousarray(v))
            ram.append(d)
        return EtatDeepSeek(self, n, [], ram)

    @staticmethod
    def _lignes(positions: int, ratio: int) -> int:
        return positions // ratio

    def etat_neuf(self) -> EtatDeepSeek:
        return EtatDeepSeek(self)

    def copier_etat(self, etat: EtatDeepSeek) -> EtatDeepSeek:
        ram = self._vers_ram(etat.longueur) if self._est_la(etat) else etat.ram
        return EtatDeepSeek(self, etat.longueur, list(etat.ids), ram)

    def _est_la(self, etat) -> bool:
        return self._occupant is not None and self._occupant() is etat

    def _vers_ram(self, longueur: int) -> list | None:
        """Copie en RAM de la conversation qui est sur la carte : les seules lignes écrites."""
        if not longueur:
            return None
        F, copies = self.F, []
        for l, e in enumerate(self._etats):
            d = {}
            for k, t in e.items():
                n = F.forme(t)[0]
                if k in ("K", "I"):
                    n = min(n, -(-longueur // self.c.ratios[l]))
                d[k] = F.copier(F.vue(t, 0, 0, n) if n < F.forme(t)[0] else t, "ram")
            copies.append(d)
        F.calculer(*[t for d in copies for t in d.values()])
        return copies

    def _activer(self, etat: EtatDeepSeek) -> None:
        """Les états de la carte deviennent ceux de cette conversation ; l'ancienne, si elle sert encore, en garde copie."""
        if self._est_la(etat):
            return
        if etat.longueur and etat.ram is None:
            raise RuntimeError("DeepSeek V4.1 : état de conversation perdu")
        ancien = self._occupant() if self._occupant is not None else None
        if ancien is not None:
            ancien.ram = self._vers_ram(ancien.longueur)
        F, ecrits = self.F, []
        for e, d in zip(self._etats, etat.ram or []):
            for k, v in d.items():
                e[k] = F.set_rows(e[k], F.entree(np.arange(F.forme(v)[0], dtype=np.int32)), v)
                ecrits.append(e[k])
        if ecrits:
            F.calculer(*ecrits)
        etat.ram = None
        self._occupant = weakref.ref(etat)

    # ================================================================================================ positions

    def _palier(self, n: int) -> int:
        return min(self.capacite_max, next((p for p in PALIERS if p >= n), n))

    def _positions(self, p0: int, T: int, palier: int) -> dict:
        """Tout ce que T jetons, de p0 à p0 + T − 1, demandent de connaître de leurs positions."""
        F, c, W = self.F, self.c, self.c.fenetre

        def i32(v):
            return F.entree(np.asarray(v, np.int32))

        p = np.arange(p0, p0 + T)
        pos = {"p": i32(p), "fin": i32(p[-min(T, W):] % W)}
        # la fenêtre : l'anneau (T = 1, le jeton y est déjà), ou l'anneau d'avant suivi des T jetons
        cases = np.arange(W)
        if T == 1:
            vus = cases[None, :] <= p0
        else:
            cles = np.concatenate([p0 - 1 - (p0 - 1 - cases) % W, p])                 # position que porte chaque case
            vus = (cles[None, :] >= 0) & (cles[None, :] <= p[:, None]) & (p[:, None] - cles[None, :] < W)
        pos["mw"] = F.entree(np.where(vus, 0.0, -np.inf).astype(np.float32))
        for r in sorted(set(c.ratios) - {0}):
            portee = (p + 1) // r
            n = self._lignes(palier, r)
            pos[f"portee{r}"] = F.entree(portee[:, None].astype(np.float32))
            pos[f"m{r}"] = F.entree(np.where(np.arange(n)[None, :] < portee[:, None], np.float16(0), np.float16(-np.inf)))
            if r > 1:
                lignes = np.arange(p0 // r, p0 // r + max(1, (p0 % r + T) // r))
                pos[f"g{r}"], pos[f"q{r}"] = i32(lignes), i32(lignes * r)
                pos["paire"] = i32(p[-min(T, r):] % r)
        if 0 <= c.candidate < c.couches:
            r = c.ratios[c.candidate]
            n = self._lignes(palier, r)
            if n > c.bloc * c.blocs_candidats:                                        # le bloc du plus récent reste toujours
                dernier = ((p + 1) // r - 1) // c.bloc
                pos["epingle"] = F.entree(np.where(np.arange(n // c.bloc)[None, :] == dernier[:, None], 1e30, 0.0)
                                          .astype(np.float32))
        return pos

    def _tourner(self, x, pos, ratio: int, inverse: bool = False):
        """Rotation des positions sur les dernières dimensions de x (T, têtes, D)."""
        F, c = self.F, self.c
        D = F.forme(x)[2]
        u = F.rope(F.vue(x, 2, D - c.dr, D), pos, dims=c.dr, mode="normal", echelle=-1.0 if inverse else 1.0,
                   base=c.base_comprimee if ratio else c.base, facteurs=self.facteurs if ratio else None)
        return F.concat([F.vue(x, 2, 0, D - c.dr), u], 2)

    def _suite(self, T: int, n: int):
        """(T, n) i32 : 0 … n − 1 à chaque ligne, sur la carte."""
        if (T, n) not in self._tables:
            entree = getattr(self.F, "entree_carte", self.F.entree)
            self._tables[T, n] = entree(np.tile(np.arange(n, dtype=np.int32), (T, 1)))
        return self._tables[T, n]

    # ================================================================================================ blocs

    def _melanges(self, R, p: dict, x: str) -> tuple:
        """(pre, post, comb) que le sous-bloc x tire des quatre copies."""
        F, c = self.F, self.c
        T = F.forme(R)[0]
        plat = F.rms_norm(F.reshape(R, (T, c.hc * c.D)), eps=c.eps)
        m = F.lin(plat, p[f"hc_{x}_fn"])
        g = F.sigmoid(F.add(F.mul(F.vue(m, 1, 0, 2 * c.hc), p[f"hc_{x}_s8"]), p[f"hc_{x}_b8"]))
        pre = F.decaler(F.vue(g, 1, 0, c.hc), 1.0, c.hc_eps)
        post = F.scale(F.vue(g, 1, c.hc, 2 * c.hc), 2.0)
        return pre, post, F.hc_combiner(m, p[f"hc_{x}_scale"], p[f"hc_{x}_base"], c.hc_eps, c.tours)

    def _engram(self, R, p: dict, e):
        """Les lignes lues (T, 24 × 256) versées dans les quatre copies, chacune à travers sa porte."""
        F, c = self.F, self.c
        T = F.forme(R)[0]
        kv = F.lin(e, p["engram_wkv"])
        cle = F.reshape(F.contigu(F.vue(kv, 1, 0, c.hc * c.D)), (T, c.hc, c.D))
        accord = F.mul(F.mul(F.rms_norm(R, eps=c.eps), p["engram_qk"]), F.rms_norm(cle, eps=c.eps))
        porte = F.sigmoid(F.racine_signee(F.sum(accord, -1), 1e-6))
        return F.hc_etendre(F.vue(kv, 1, c.hc * c.D, (c.hc + 1) * c.D), R, porte)

    def _comprimer(self, l: int, x, p: dict, e: dict, pos: dict) -> None:
        """Couche source : les groupes de jetons que ceux-ci terminent entrent dans le cache comprimé et l'index."""
        F, c, r = self.F, self.c, self.c.ratios[l]
        T = F.forme(x)[0]
        kv = F.lin(x, p["attn_compressor_kv"])
        lignes, ou = pos["p"], pos["p"]
        if r == 2:
            note = F.lin(x, p["attn_compressor_gate"])
            lignes, ou = pos["g2"], pos["q2"]
            if T == 1:                                       # un groupe pas fini donne une ligne que personne ne voit encore
                e["pk"], e["ps"] = F.set_rows(e["pk"], pos["paire"], kv), F.set_rows(e["ps"], pos["paire"], note)
                ka, kb, na, nb = (F.vue(t, 0, i, i + 1) for t in (e["pk"], e["ps"]) for i in (0, 1))
            else:
                n = F.forme(lignes)[0]
                suites = []
                for cle, t in (("pk", kv), ("ps", note)):
                    s = F.concat([F.vue(e[cle], 0, 0, 1), t], 0) if pos["impair"] else t
                    suites.append(F.reshape(F.contigu(F.vue(s, 0, 0, 2 * n)), (n, 2, c.d)))
                ka, kb, na, nb = (F.reshape(F.contigu(F.vue(s, 1, i, i + 1)), (n, c.d)) for s in suites for i in (0, 1))
                F.calculer_async(ka, kb, na, nb)             # l'ancien groupe en attente est lu avant d'être remplacé
                e["pk"] = F.set_rows(e["pk"], pos["paire"], F.vue(kv, 0, T - 2, T))
                e["ps"] = F.set_rows(e["ps"], pos["paire"], F.vue(note, 0, T - 2, T))
            kv = F.add(ka, F.mul(F.sigmoid(F.sub(nb, na)), F.sub(kb, ka)))
        n = F.forme(kv)[0]
        kv = F.rms_norm(kv, p["attn_compressor_norm"], eps=c.eps)
        cle = F.rms_norm(F.lin(kv, p["indexer.attn_k"]), p["indexer.k_norm"], eps=c.eps)
        cle = F.reshape(self._tourner(F.reshape(cle, (n, 1, c.di)), ou, r), (n, c.di))
        kv = F.reshape(self._tourner(F.reshape(kv, (n, 1, c.d)), ou, r), (n, c.d))
        e["I"], e["K"] = F.set_rows(e["I"], lignes, cle), F.set_rows(e["K"], lignes, kv)

    def _choisir(self, l: int, x, qr, p: dict, e: dict, pos: dict, pub: dict, palier: int) -> None:
        """Couche indexée : les positions comprimées que chaque jeton regardera, publiées pour les couches suivantes."""
        F, c, r = self.F, self.c, self.c.ratios[l]
        T, n = F.forme(x)[0], self._lignes(palier, r)
        q = self._tourner(F.reshape(F.lin(qr, p["indexer.attn_q_b"]), (T, c.Hi, c.di)), pos["p"], r)
        w = F.scale(F.lin(x, p["indexer.proj"]), (c.di * c.Hi) ** -0.5)
        masque = pub.get("candidats") if l > c.candidate >= 0 else None
        notes = F.indexeur_eclair(q, F.vue(e["I"], 0, 0, n), w, pos[f"m{r}"] if masque is None else masque)
        if l == c.candidate and "epingle" in pos:
            blocs = F.add(F.max(F.reshape(notes, (T, n // c.bloc, c.bloc)), -1), pos["epingle"])
            pub["candidats"] = F.masque_blocs(pos[f"m{r}"], F.meilleurs(blocs, c.blocs_candidats), blocs,
                                              F.vue(self.blocs, 0, 0, n // c.bloc))
        ids = F.meilleurs(notes, min(c.choisis, n))
        pub["ids"], pub["mc"] = ids, F.masque_portee(ids, pos[f"portee{r}"])

    def _attention(self, l: int, x, p: dict, etats: list, pos: dict, pub: dict, palier: int):
        F, c, r = self.F, self.c, self.c.ratios[l]
        T, W = F.forme(x)[0], c.fenetre
        qr = F.rms_norm(F.lin(x, p["attn_q_a"]), p["attn_q_a_norm"], eps=c.eps)
        q = self._tourner(F.reshape(F.lin(qr, p["attn_q_b"]), (T, c.H, c.d)), pos["p"], r)
        kv = F.rms_norm(F.lin(x, p["attn_kv"]), p["attn_kv_a_norm"], eps=c.eps)
        kv = F.reshape(self._tourner(F.reshape(kv, (T, 1, c.d)), pos["p"], r), (T, c.d))
        e = etats[l]
        if T == 1:
            e["w"] = cles = F.set_rows(e["w"], pos["fin"], kv)
        else:
            cles = F.concat([e["w"], kv], 0)
            F.calculer_async(cles)                           # l'anneau est lu avant d'être réécrit
            m = min(T, W)
            e["w"] = F.set_rows(e["w"], pos["fin"], F.vue(kv, 0, T - m, T))
        choisies, k = None, 0
        if r:
            s = etats[c.source[l]]
            if c.source[l] == l:
                self._comprimer(l, x, p, s, pos)
            if l in c.indexees:
                self._choisir(l, x, qr, p, s, pos, pub, palier)
            k = F.forme(pub["ids"])[1]
            choisies = F.get_rows(F.vue(s["K"], 0, 0, self._lignes(palier, r)), F.reshape(pub["ids"], (T * k,)))
        echelle = c.d ** -0.5
        puits = F.reshape(p["attn_sinks"], (1, c.H, 1))
        if T == 1:
            masque = pos["mw"]
            if choisies is not None:
                cles, masque = F.concat([cles, choisies], 0), F.concat([masque, pub["mc"]], 1)
            n = F.forme(cles)[0]
            notes = F.add(F.scale(F.lin(F.reshape(q, (c.H, c.d)), cles), echelle), masque)              # (H, n)
            parts = F.softmax(F.concat([notes, F.reshape(puits, (c.H, 1))], 1), -1)
            o = F.reshape(F.matmul(F.vue(parts, 1, 0, n), cles), (1, c.H, c.d))
        else:
            n = F.forme(cles)[0]
            notes = [F.add(F.scale(F.lin(q, cles), echelle), F.reshape(pos["mw"], (T, 1, n)))]          # (T, H, n)
            if choisies is not None:
                choisies = F.reshape(choisies, (T, k, c.d))
                notes.append(F.add(F.scale(F.matmul(q, choisies, transposer_b=True), echelle),
                                   F.reshape(pub["mc"], (T, 1, k))))
            parts = F.softmax(F.concat(notes + [F.repeat(puits, T, 0)], 2), -1)
            o = F.matmul(F.vue(parts, 2, 0, n), cles)
            if choisies is not None:
                o = F.add(o, F.matmul(F.vue(parts, 2, n, n + k), choisies))
        o = self._tourner(o, pos["p"], r, inverse=True)
        o = F.lin_id(F.reshape(o, (T, c.groupes, c.H * c.d // c.groupes)), p["attn_output_a"], self._suite(T, c.groupes))
        return F.lin(F.reshape(o, (T, c.groupes * c.rang_sortie)), p["attn_output_b"])

    def _router(self, x, p: dict) -> tuple:
        """(ids (T, k), poids (T, k)) : les experts de chaque jeton. Le biais compte pour choisir, pas pour peser."""
        F, c = self.F, self.c
        notes = F.sqrt(F.softplus(F.lin(x, p["ffn_gate_inp"])))
        ids = F.meilleurs(F.add(notes, p["exp_probs_b.bias"]), c.k)
        w = F.gather(notes, ids)
        return ids, F.scale(F.div(w, F.reshape(F.sum(w, -1), (F.forme(w)[0], 1))), c.gain)

    def _swiglu(self, x, porte, haut, bas, ids=None):
        F = self.F
        if ids is None:
            return F.lin(F.swiglu_borne(F.lin(x, porte), F.lin(x, haut), self.c.borne), bas)
        x = F.reshape(x, (F.forme(x)[0], 1, self.c.D))
        return F.lin_id(F.swiglu_borne(F.lin_id(x, porte, ids), F.lin_id(x, haut, ids), self.c.borne), bas, ids)

    def _partage(self, x, p: dict):
        return self._swiglu(x, p["ffn_gate_shexp"], p["ffn_up_shexp"], p["ffn_down_shexp"])

    def _sous_bloc_attention(self, l: int, R, pre, etats, pos, pub, e, palier) -> tuple:
        """(flux, mélanges du bloc d'experts, entrée normée des experts)."""
        F, c, p = self.F, self.c, self.couches[l].p
        if e is not None:
            R = self._engram(R, p, e)
        pre_ffn, post, comb = self._melanges(R, p, "attn")
        x = F.rms_norm(F.somme_ponderee(R, pre), p["attn_norm"], eps=c.eps)
        R = F.hc_etendre(self._attention(l, x, p, etats, pos, pub, palier), R, post, comb)
        melanges = self._melanges(R, p, "ffn")
        return R, melanges, F.rms_norm(F.somme_ponderee(R, pre_ffn), p["ffn_norm"], eps=c.eps)

    def _tete(self, R, pre):
        F = self.F
        return F.lin(F.rms_norm(F.somme_ponderee(R, pre), self.norme, eps=self.c.eps), self.sortie)

    def _depart(self, ids):
        """Les quatre copies du flux, égales au plongement ; la première seule est lue d'abord."""
        F, c = self.F, self.c
        T = F.forme(ids)[0]
        R = F.repeat(F.reshape(F.get_rows(self.emb, ids), (T, 1, c.D)), c.hc, 1)
        if ("pre", T) not in self._tables:
            entree = getattr(F, "entree_carte", F.entree)
            self._tables["pre", T] = entree(np.tile(np.eye(1, c.hc, dtype=np.float32), (T, 1)))
        return R, self._tables["pre", T]

    # ================================================================================================ un jeton

    def _etape(self, ids, pos: dict, engram: list, etats: list, palier: int):
        """Un jeton, en pur graphe (F.rejouable)."""
        F, c = self.F, self.c
        etats = [dict(e) for e in etats]
        R, pre = self._depart(ids)
        pub: dict = {}
        for l, couche in enumerate(self.couches):
            e = engram[c.engram.index(l)] if l in c.engram else None
            R, (suivant, post, comb), x = self._sous_bloc_attention(l, R, pre, etats, pos, pub, e, palier)
            choix, w = self._router(x, couche.p)
            if self.etages:
                poids, rangs = self.experts.poids(l, choix, w), self._suite(1, c.k)
            else:
                poids, rangs = couche.experts, choix
            y = F.add(F.somme_ponderee(self._swiglu(x, *poids, rangs), w), self._partage(x, couche.p))
            R, pre = F.hc_etendre(y, R, post, comb), suivant
        return self._tete(R, pre), etats

    def _un_jeton(self, i: int, etat: EtatDeepSeek) -> np.ndarray:
        F, p0 = self.F, etat.longueur
        palier = self._palier(p0 + 1)
        engram = [F.entree(e) for e in self.table.lire([i], etat.ids[-8:])] if self.table is not None else []
        etape = self._etape_rejouee
        logits, self._etats = etape(F.entree(np.array([i], np.int32)), self._positions(p0, 1, palier), engram, self._etats,
                                    palier)
        self.chauffe = bool(getattr(etape, "chauffe", False))
        etat.longueur += 1
        etat.ids.append(i)
        sortie = F.vers_numpy(logits)
        if self.etages:
            self._noter_usage(self.experts.finir_jeton()[:, None, :])
            self._jetons_generes += 1
            if self._jetons_generes % PERIODE == 0:
                self.experts.adapter(self._score(), ECHANGES, SEUIL_ECHANGE)
        return sortie

    # ================================================================================================ prompts

    def avancer(self, ids: Sequence[int], etat: EtatDeepSeek, images=None, *, tous_les_logits: bool = False):
        if images:
            raise ValueError("DeepSeek V4.1 : ce fichier ne lit pas les images")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : jeton hors du vocabulaire (0 … {self.vocabulaire - 1})")
        if etat.longueur + len(ids) > self.capacite_max:
            raise ValueError(f"DeepSeek V4.1 : {etat.longueur + len(ids)} jetons, au-delà du contexte prévu "
                             f"({self.capacite_max})")
        self._activer(etat)
        sorties = []
        if self.rejouer and len(ids) <= SEUIL_JETONS:
            for i in ids:
                sorties.append(self._un_jeton(i, etat))
        else:
            for a in range(0, len(ids), GROUPE):
                sorties.append(self._passe(ids[a:a + GROUPE], etat, tous_les_logits, a + GROUPE >= len(ids)))
        return np.concatenate(sorties) if tous_les_logits else sorties[-1]

    def _passe(self, ids: list[int], etat: EtatDeepSeek, tous: bool, dernier: bool):
        """Un groupe de jetons, couche par couche : l'attention par morceaux, puis les experts de tout le groupe."""
        F, c = self.F, self.c
        T, p0 = len(ids), etat.longueur
        palier = self._palier(p0 + T)
        bornes = [(a, min(T, a + MORCEAU)) for a in range(0, T, MORCEAU)]
        lues = self.table.lire(ids, etat.ids[-8:]) if self.table is not None else []
        positions, flux, pres = [], [], []
        for a, b in bornes:
            pos = self._positions(p0 + a, b - a, palier)
            pos["impair"] = bool((p0 + a) % 2)
            positions.append(pos)
            R, pre = self._depart(F.entree(np.asarray(ids[a:b], np.int32)))
            flux.append(R)
            pres.append(pre)
        publics: list[dict] = [{} for _ in bornes]
        choix = np.zeros((c.couches, T, c.k), np.int32) if self.etages else None
        for l, couche in enumerate(self.couches):
            if self._interrompre is not None and self._interrompre():
                raise LectureInterrompue(f"lecture interrompue à la couche {l}")
            rang = c.engram.index(l) if l in c.engram else None
            suites, entrees, routes = [], [], []
            for i, (a, b) in enumerate(bornes):
                e = None if rang is None else F.entree(lues[rang][a:b])
                R, melanges, x = self._sous_bloc_attention(l, flux[i], pres[i], self._etats, positions[i], publics[i], e,
                                                           palier)
                route = self._router(x, couche.p)
                suites.append((R, melanges))
                entrees.append(x)
                routes.append(route)
                F.calculer_async(R, *melanges, x, *route, *self._etats[l].values(), *publics[i].values())
                flux[i] = None
            if self.etages:
                choix[l] = np.concatenate([F.vers_numpy(r[0]) for r in routes])
                sorties = self._experts_du_groupe(l, entrees, choix[l], bornes)
            else:
                sorties = [self._swiglu(x, *couche.experts, r[0]) for x, r in zip(entrees, routes)]
            for i, ((R, (pre, post, comb)), x, y, (_, w)) in enumerate(zip(suites, entrees, sorties, routes)):
                y = F.add(F.somme_ponderee(y, w), self._partage(x, couche.p))
                flux[i], pres[i] = F.hc_etendre(y, R, post, comb), pre
                F.calculer_async(flux[i])
        etat.longueur += T
        etat.ids.extend(ids)
        F.calculer(*flux)
        if self.etages:
            self._noter_usage(choix)
            self.experts.finir_prompt(choix)
            self.experts.rapatrier(RAPATRIES)
            self.experts.adapter(self._score(), ECHANGES_PROMPT, SEUIL_ECHANGE)
        if tous:
            return np.concatenate([F.vers_numpy(self._tete(R, pre)) for R, pre in zip(flux, pres)])
        if not dernier:
            return None
        R, pre = flux[-1], pres[-1]
        n = F.forme(R)[0]
        return F.vers_numpy(self._tete(F.contigu(F.vue(R, 0, n - 1, n)), F.contigu(F.vue(pre, 0, n - 1, n))))

    def _experts_du_groupe(self, l: int, entrees: list, choix: np.ndarray, bornes: list) -> list:
        """Les sorties (t, k, D) des experts de chaque morceau. Les experts demandés passent sur la carte par paquets de
        FICHES_RELAIS ; chaque paquet sert tous les jetons qui le demandent."""
        F, c, ex = self.F, self.c, self.experts
        voulus, inverse = np.unique(choix, return_inverse=True)
        inverse = inverse.reshape(choix.shape)
        x = entrees[0] if len(entrees) == 1 else F.concat(entrees, 0)        # tout le groupe d'un coup : chaque expert
        parts, places, jetons = [], [], []                                   # calcule ensemble tous les siens
        for d in range(0, len(voulus), FICHES_RELAIS):
            ex.ouvrir_relais(l)
            poids, rangs = ex.relais_choisis(voulus[d:d + FICHES_RELAIS])
            t, r = np.nonzero((inverse >= d) & (inverse < d + FICHES_RELAIS))                          # t croissants
            ids = F.entree(rangs[inverse[t, r] - d][:, None].astype(np.int32))
            y = F.reshape(self._swiglu(F.get_rows(x, F.entree(t.astype(np.int32))), *poids, ids), (len(t), c.D))
            F.calculer_async(y)
            parts.append(y)
            places.append(t * c.k + r)
            jetons.append(t)
        sorties = []
        for a, b in bornes:
            ys, ps = [], []
            for y, p, t in zip(parts, places, jetons):
                i, j = np.searchsorted(t, (a, b))
                if j > i:
                    ys.append(F.vue(y, 0, int(i), int(j)))
                    ps.append(p[i:j])
            ordre = np.argsort(np.concatenate(ps), kind="stable").astype(np.int32)
            y = F.contigu(ys[0]) if len(ys) == 1 else F.concat(ys, 0)
            sorties.append(F.reshape(F.get_rows(y, F.entree(ordre)), (b - a, c.k, c.D)))
        return sorties

    # ================================================================================================ usage des experts

    def _noter_usage(self, choix: np.ndarray) -> None:
        """Les choix (couches, T, k) entrent dans l'usage récent."""
        oubli, T = 0.5 ** (1.0 / DEMI_VIE), choix.shape[1]
        poids = oubli ** np.arange(T - 1, -1, -1, dtype=np.float64)
        self._usage *= oubli ** T
        self._jetons_usage = self._jetons_usage * oubli ** T + float(poids.sum())
        couches = np.arange(len(choix))[:, None, None]
        np.add.at(self._usage, (couches, choix), poids[None, :, None])
        np.add.at(self.usage_total, (couches, choix), 1)

    def _score(self) -> np.ndarray:
        """Demandes attendues de chaque expert par jeton : l'usage récent et le profil du modèle."""
        a_priori = self.c.k / self.c.experts if self._profil_jeton is None else self._profil_jeton
        return (self._usage + JETONS_PROFIL * a_priori) / (self._jetons_usage + JETONS_PROFIL)


__all__ = ["Config", "DeepSeek41", "EtatDeepSeek", "TableEngram", "diagnostic", "facteurs_yarn"]
