# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen4exp (Qwen3.8-Flash-Next et ses dérivés) écrit contre l'interface de calcul F : lot P4 de docs/multiplateforme.md
(§ 5, vague 4), pour les PC (F-ggml : processeur, et carte NVIDIA). Sur Mac (calcul mlx), qwen4exp.py garde son
enveloppe de modele.py (MLX et noyaux Metal) ; ailleurs, qwen4exp.Qwen4Exp() rend une instance de cette classe.

Même calcul que modele.py et ses blocs (docs/blocs.md, docs/attention.md), réécrit avec F :
  x0 = plongements(ids)                      R = 4 copies de x0 (4 flux de 2 560, hyper-connexions)
  pour chaque couche l :
      couche PLE (l = 1) :                   R ← R + G + C           (table n-gram hachée, avant le mélange)
      xin, inj = mélange(R, hc_attn_*)       y = GDN(xin) ou QSA(xin) R ← R + inj ⊗ y
      xin, inj = mélange(R, hc_ffn_*)        y = MoE(xin)             R ← R + inj ⊗ y
  logits = output · mélange(R, output_hc_*)  (le mélangeur final tient lieu de norme)
  mélange : X = rms_norm(R) par flux × gain ; xin = moyenne des flux de σ(up · silu(down · X / 4)) ⊙ X ;
            inj = 2 σ(inject · X / 4) (blocs/hyper.py).
  GDN : qwen35.gdn_generique, porte SIGMOÏDE (blocs/gdn.py). QSA : entrée de qwen35 (q | porte, normes, RoPE sur 64
  dimensions), cache KV, puis l'indexeur (blocs/qsa.py) : clés brutes indexer.k_proj · x de chaque jeton (f32) ; clé
  d'un bloc de 4 jetons = RoPE(rms_norm(moyenne) · k_norm, 4b) ; au-delà de BLOCS_MAX blocs complets (2 050 jetons),
  chaque requête ne voit que les BLOCS_MAX blocs de meilleur score Σ_h ReLU(q_h · K_b) / √128 et la queue incomplète,
  par un masque additif calculé dans le graphe (top_k, seuil ; une égalité exacte au seuil peut garder un bloc de plus,
  où Strata et modele.py départagent par indice).
  MoE : routeur en f32 exact (softmax sur 512, top-10, renormalisé) + expert partagé sous porte σ(w · x).

Experts (lot P4, § 5) : ExpertsCarte.
  - Carte : une arène FIXE (F.arene « carte ») avec, pour chaque couche, les experts les plus demandés d'après le profil
    d'usage (moteur/profils/<nom>.npy), au plus que la mémoire libre de la carte permet. Lus une fois au chargement,
    sur le SSD, en lecture directe (es.Lecteur : FILE_FLAG_NO_BUFFERING sous Windows).
  - Processeur : les autres, calculés par ggml sur le fichier projeté en mémoire (mmap) : le cache de fichiers du
    système sert d'étage RAM (les experts déjà lus y restent tant que la RAM est libre), le SSD d'étage froid.
  - Aucun aller-retour Python par couche : la correspondance numéro d'expert → place de l'arène est une table (512, 1)
    sur la carte, lue dans le graphe (get_rows) ; un expert absent de l'arène y pointe vers la place 0 avec un poids
    nul, et côté processeur un expert de l'arène vers un expert « factice » (le plus demandé hors de l'arène) au poids
    nul : ggml calcule une seule fois un expert demandé par plusieurs lignes. Un jeton de génération est donc UN graphe
    rejoué (F.rejouable, CUDA graphs), coupé par ggml_backend_sched entre la carte et le processeur.
  - Le déchargement des gros produits vers la carte (op_offload) est coupé : il recopierait les 512 experts d'une
    couche à chaque passe d'un prompt (essayé : 153 s au lieu de 39 pour un prompt de 1 350 jetons).
  - Long prompt (plus de SEUIL_COUCHE jetons) : lu COUCHE PAR COUCHE (tous ses jetons passent la couche l, par morceaux
    de MORCEAU, avant la couche l + 1), comme modele._avancer_par_couche sur Mac : les experts d'une couche ne sont lus
    qu'une fois par prompt, et un Prechargeur lit d'avance ceux de la couche suivante dans le cache du système, en
    grosses lectures parallèles, au lieu de défauts de page de quelques Kio dans les fils de calcul.
  - À partir de SEUIL_RELAIS jetons (presque tous les experts d'une couche servent), le RELAIS : les 512 experts de la
    couche sont copiés sur la carte (un tampon fixe à la taille de la plus grosse couche, ≈ 1 Gio, pris sur l'arène)
    et la carte les calcule tous ; la couche suivante se lit pendant ce temps dans un tampon en RAM.

État d'une séquence (EtatCouches) : GDN {"conv", "S"} ; QSA {"K", "V" (f16), "kb" (clés brutes f32), "Kb" (clés de
blocs f32)} par paliers de PAS positions ; extra {"ple_hist" (9, 10 240) f32, "ple_derniers" [id t−1, id t−2]}.

Réglages : Plan.memoire « rapide » (la plus grande arène que la carte permet) ou « econome » (moitié de la carte
laissée aux autres programmes) ; LUMEN_GGML_EXPERTS_CARTE (Gio) impose la taille de l'arène (0 : tous les experts sur
le processeur).
"""
from __future__ import annotations

import os
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Sequence

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from ..quants import decoder
from . import EtatCouches, Plan, rejeu_ggml_permis
from . import qwen35
from .qwen35 import Qwen35, _court, entree_porte_generique, gdn_generique

ARCH = "qwen4exp"
GIO = 1 << 30
EPS_HC = 1e-6                     # normes des hyper-connexions et de la PLE (blocs/hyper.py, blocs/ple.py)
BLOC = 4                          # jetons par bloc de l'indexeur (compress_ratios)
GRAND = 1e30                      # masque additif de l'indexeur : 0 ou −GRAND
PAS = 1024                        # palier des caches KV, en positions (multiple de BLOC)
MORCEAU = 512                     # jetons par passe d'un prompt
SEUIL_COUCHE = 64                 # au-delà de ce nombre de jetons, lecture couche par couche (voir l'en-tête)
SEUIL_RELAIS = 256                # à partir de ce nombre de jetons, tous les experts d'une couche passent sur la carte
VAR_RELAIS = "LUMEN_GGML_RELAIS"  # 0 : pas de relais (prompts calculés comme la génération, experts du processeur)
GROUPE_COUCHE = 4096              # jetons lus ensemble couche par couche (les flux de tous ces jetons restent en mémoire)
PRECHARGE_FILS = 8                # lectures d'avance en parallèle
PRECHARGE_PIECE = 16 << 20        # octets par lecture d'avance
FILS_PLE = 16                     # lectures parallèles de la table n-gram (blocs/ple.py)
TABLE_PLE = "per_layer_token_embd.weight"
MARGE_RAPIDE = 2.75               # Gio laissés libres sur la carte après l'arène des experts : garde de la ReserveCarte
                                  # (0,75), tampons de calcul, cuBLAS et graphes (≈ 1), états GDN, caches KV et
                                  # instantanés de conversation (≈ 1)
PART_ECONOME = 0.5                # mémoire « econome » : l'arène ne prend que la moitié de ce que permet « rapide »
VAR_EXPERTS = "LUMEN_GGML_EXPERTS_CARTE"
_DENSES = {"hc_attn_norm.weight", "hc_ffn_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
           "ssm_a", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
           "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
           "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"}
_EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def _vers_qwen35(meta: dict) -> dict:
    """Les clés qwen4exp.* relues sous leur nom qwen35.* (même sémantique pour le mélangeur ; qwen35.dimensions)."""
    m = {("qwen35." + c[len(ARCH) + 1:] if c.startswith(ARCH + ".") else c): v for c, v in meta.items()}
    m["general.architecture"] = "qwen35"
    m.setdefault("qwen35.feed_forward_length", meta.get(f"{ARCH}.expert_shared_feed_forward_length", 640))
    return m


def dimensions(meta: dict) -> qwen35.Dimensions:
    if meta.get("general.architecture") != ARCH:
        raise ModeleNonPrisEnCharge(f"general.architecture = {meta.get('general.architecture')!r}, « {ARCH} » attendu")
    try:
        return qwen35.dimensions(_vers_qwen35(meta))
    except ModeleNonPrisEnCharge as e:
        raise ModeleNonPrisEnCharge(str(e).replace("qwen35 :", "qwen4exp :").replace("qwen35.", f"{ARCH}.")) from None


def _haut(n: int, a: int) -> int:
    return -(-n // a) * a


# ---------------------------------------------------------------------------------------------------------------
# Table n-gram (PLE) : hachage et lecture des lignes (mêmes règles que blocs/ple.py, sans MLX)

class TableNgram:
    """per_layer_token_embd (160 valeurs par ligne, IQ4_NL pour Flash-Next) lue ligne par ligne dans le fichier
    projeté : 16 lignes par jeton, jamais la table entière (27 Go)."""

    def __init__(self, gguf, meta: dict):
        k = f"{ARCH}.ple."
        self.mult = [int(v) for v in meta[k + "layer_multipliers"]]
        self.vocab = [int(v) for v in meta[k + "head_vocab_sizes"]]
        self.decal = [int(v) for v in meta[k + "head_offsets"]]
        self.eos = int(meta[k + "eos_token_id"])
        self.ordre = int(meta[k + "ngram_size"])
        self.tetes = int(meta[k + "heads_per_ngram"])
        self.noyau = int(meta[k + "conv_kernel"])
        if self.ordre != 3 or len(self.mult) != 3 or len(self.vocab) != 2 * self.tetes or len(self.decal) != len(
                self.vocab):
            raise ModeleNonPrisEnCharge(f"qwen4exp : constantes PLE inattendues (ordre {self.ordre})")
        t = gguf.tenseurs[TABLE_PLE]
        self.gguf, self.nom_type = gguf, t.nom_type
        self.largeur, self.nb_lignes = (int(d) for d in t.dims)
        self.par_ligne = t.nb_octets // self.nb_lignes
        self._fils: ThreadPoolExecutor | None = None

    def lignes(self, tok: int, p1, p2) -> list[int]:
        ctx, coupe = [int(tok)], False
        for q in (p1, p2):
            coupe = coupe or q is None or int(q) == self.eos
            ctx.append(self.eos if coupe else int(q))
        sortie = []
        for n in range(2, self.ordre + 1):
            melange = 0
            for j in range(n):
                melange ^= ctx[j] * self.mult[j]
            for g in range(self.tetes):
                h = (n - 2) * self.tetes + g
                sortie.append(melange % self.vocab[h] + self.decal[h])
        return sortie

    def lire(self, ids: Sequence[int], derniers: list) -> tuple[np.ndarray, list]:
        """(e (T, 16·160) float32 pour ces jetons, derniers ids après eux)."""
        p1, p2 = derniers
        idx = []
        for tok in ids:
            idx.append(self.lignes(tok, p1, p2))
            p1, p2 = int(tok), p1
        plat = np.asarray(idx, dtype=np.int64).reshape(-1)
        table = np.frombuffer(self.gguf.octets(TABLE_PLE), dtype=np.uint8).reshape(self.nb_lignes, self.par_ligne)
        if plat.size < 8:
            brut = table[plat]
        else:
            if self._fils is None:
                self._fils = ThreadPoolExecutor(FILS_PLE, thread_name_prefix="lumen-ple")
            morceaux = np.array_split(plat, min(FILS_PLE, plat.size // 2))
            brut = np.concatenate(list(self._fils.map(table.__getitem__, morceaux)))
        del table
        e = decoder(self.nom_type, brut).reshape(len(ids), -1).astype(np.float32)
        return e, [p1, p2]

    def fermer(self) -> None:
        if self._fils is not None:
            self._fils.shutdown(wait=False)
            self._fils = None


# ---------------------------------------------------------------------------------------------------------------
# Experts : une partie fixe sur la carte, le reste sur le processeur

class ExpertsCarte:
    """Voir l'en-tête du module. poids_carte[l] : (gate, up, down) de l'arène, ids = places ; poids_cpu[l] : les tenseurs
    du fichier, ids = numéros d'experts ; table_carte[l] (512, 1) i32, masque_carte[l] (512, 1) f32, table_cpu[l]
    (512, 1) i32 : tables de correspondance lues dans le graphe."""

    def __init__(self, F, gguf, couches: Sequence[int], budget: int, profil, journal=print):
        from ..experts_ssd import matrices_experts
        self.F = F
        self.couches = list(couches)
        self.matrices = matrices_experts(gguf, self.couches)
        self.nombre = int(gguf.tenseurs[f"blk.{self.couches[0]}.ffn_gate_exps.weight"].dims[2])
        self.poids_cpu = {l: tuple(F.poids(gguf, f"blk.{l}.{p}.weight") for p in _EXPERTS) for l in self.couches}
        self.poids_carte: dict = {}
        self.table_carte: dict = {}
        self.masque_carte: dict = {}
        self.table_cpu: dict = {}
        self.choisis: dict[int, np.ndarray] = {}
        self.arene = None
        self.octets_arene = 0
        self.part_usage = 0.0                 # part des demandes du profil que l'arène couvre
        self.relais = None                    # tampon de la carte pour tous les experts d'une couche (long prompt)
        self.octets_relais = self.octets_hote_relais = 0
        self.relais_regions: dict = {}
        self.relais_hote: dict = {}
        if budget <= 0 or not getattr(F, "sur_carte", False):
            return
        usage = None if profil is None else np.asarray(profil, dtype=np.float64)
        if usage is not None and (usage.ndim != 2 or usage.shape[1] != self.nombre
                                  or usage.shape[0] < max(self.couches) + 1):
            journal(f"profil d'usage des experts de forme {usage.shape} ignoré")
            usage = None
        m = F.m
        # Relais (voir l'en-tête du module) : place de la plus grosse couche, prise sur le budget de l'arène
        if os.environ.get(VAR_RELAIS, "").strip().lower() not in ("0", "non", "faux", "false", "no"):
            plus = 0
            for l in self.couches:
                regions, hote, pos, h = [], [], 0, 0
                for mat in self.matrices[l]:
                    regions.append(pos)
                    hote.append(h)
                    pos += _haut(m.octets_sur_carte(_code(mat.nom_type), (mat.forme[1], mat.forme[0], self.nombre, 1)),
                                 256)
                    h += mat.octets * self.nombre
                self.relais_regions[l], self.relais_hote[l] = regions, hote
                plus, self.octets_hote_relais = max(plus, pos), max(self.octets_hote_relais, h)
            if 2 * plus < budget:
                try:
                    self.relais = F.arene(plus, "carte")
                    self.octets_relais = plus
                    budget -= plus
                except MemoryError as e:
                    journal(f"relais des longs prompts sur la carte : {e}")
        taille = {l: sum(mat.octets for mat in self.matrices[l]) for l in self.couches}
        # Choix : les experts au meilleur usage par octet, toutes couches confondues, dans le budget (moins la place des
        # alignements et du bourrage de ggml-cuda : ≈ 4 Kio par tenseur)
        reste = budget - len(self.couches) * 3 * 4096
        score = np.ones((max(self.couches) + 1, self.nombre)) if usage is None else usage + 1e-3
        cand = sorted(((score[l, e] / taille[l], l, e) for l in self.couches for e in range(self.nombre)),
                      key=lambda c: -c[0])
        choix: dict[int, list[int]] = {l: [] for l in self.couches}
        for _, l, e in cand:
            if taille[l] > reste:
                continue
            choix[l].append(e)
            reste -= taille[l]
        for l in self.couches:                                       # au moins une place par couche (place 0 factice)
            if not choix[l]:
                choix[l].append(int(np.argmax(score[l])))
        total = 0
        regions = {}
        for l in self.couches:
            n = len(choix[l])
            regions[l] = []
            for mat in self.matrices[l]:
                regions[l].append(total)
                total += _haut(m.octets_sur_carte(_code(mat.nom_type), (mat.forme[1], mat.forme[0], n, 1)), 256)
        self.arene = F.arene(total, "carte")
        self.octets_arene = total
        t0 = time.perf_counter()
        lecteurs = {}
        from ..es.lecteur import Lecteur
        entree = getattr(F, "entree_carte", F.entree)
        try:
            for l in self.couches:
                ids = np.asarray(sorted(choix[l]), dtype=np.int64)
                self.choisis[l] = ids
                n = len(ids)
                poids = []
                for k, (mat, debut) in enumerate(zip(self.matrices[l], regions[l])):
                    lec = lecteurs.get(mat.fichier)
                    if lec is None:
                        lec = lecteurs[mat.fichier] = Lecteur(mat.fichier, sans_cache=True)
                    tampon = np.empty(n * mat.octets, dtype=np.uint8)
                    lec.lire_plusieurs([(mat.debut + int(e) * mat.octets, mat.octets,
                                         tampon[i * mat.octets:(i + 1) * mat.octets]) for i, e in enumerate(ids)])
                    F.ecrire(self.arene, debut, tampon)
                    poids.append(F.poids_arene(self.arene, debut, mat.nom_type, (n, mat.forme[0], mat.forme[1]),
                                               nom=f"blk.{l}.{_EXPERTS[k]}[carte]"))
                self.poids_carte[l] = tuple(poids)
                table = np.zeros((self.nombre, 1), np.int32)
                masque = np.zeros((self.nombre, 1), np.float32)
                table[ids, 0] = np.arange(n, dtype=np.int32)
                masque[ids, 0] = 1.0
                hors = np.setdiff1d(np.arange(self.nombre), ids)
                factice = int(hors[np.argmax(score[l, hors])]) if hors.size else 0
                cpu = np.arange(self.nombre, dtype=np.int32).reshape(-1, 1)
                cpu[ids, 0] = factice
                self.table_carte[l], self.masque_carte[l], self.table_cpu[l] = entree(table), entree(masque), entree(cpu)
        finally:
            for lec in lecteurs.values():
                lec.fermer()
        if usage is not None:
            couvert = sum(usage[l, self.choisis[l]].sum() for l in self.couches)
            self.part_usage = float(couvert / max(usage[self.couches].sum(), 1.0))
        n = sum(len(v) for v in self.choisis.values())
        journal(f"experts sur la carte : {n} sur {self.nombre * len(self.couches)} ({total / GIO:.2f} Gio, lus en "
                f"{time.perf_counter() - t0:.1f} s)" + (f", {100 * self.part_usage:.0f} % des demandes du profil"
                                                         if usage is not None else ""))

    def poids_relais(self, l: int) -> tuple:
        """Les 512 experts de la couche l dans le relais (ids = numéros d'experts), après envoyer_relais(l, …)."""
        return tuple(self.F.poids_arene(self.relais, r, mat.nom_type, (self.nombre, mat.forme[0], mat.forme[1]),
                                        nom=f"blk.{l}.{_EXPERTS[k]}[relais]")
                     for k, (r, mat) in enumerate(zip(self.relais_regions[l], self.matrices[l])))

    def envoyer_relais(self, l: int, hote: np.ndarray) -> None:
        """Les experts de la couche l, lus dans `hote` (Prechargeur.lire_vers), copiés dans le relais de la carte.
        Aucun calcul en cours ne doit lire le relais (l'appelant a attendu la couche précédente)."""
        for r, h, mat in zip(self.relais_regions[l], self.relais_hote[l], self.matrices[l]):
            self.F.ecrire(self.relais, r, hote[h:h + mat.octets * self.nombre])

    def stats(self) -> dict:
        """Pour /props du serveur : experts sur la carte, taille de l'arène, part des demandes du profil couverte."""
        places = sum(len(v) for v in self.choisis.values())
        return {"places_carte": places, "experts": self.nombre * len(self.couches), "octets_arene": self.octets_arene,
                "octets_relais": self.octets_relais, "part_usage_profil": round(self.part_usage, 3),
                "processeur": "fichier projeté (cache du système)"}

    def fermer(self) -> None:
        self.poids_carte, self.table_carte, self.masque_carte, self.table_cpu = {}, {}, {}, {}
        self.poids_cpu = {}
        self.arene = self.relais = None


def _code(nom_type: str) -> int:
    from ..calcul.ggml.graphe import CODES_GGUF
    return CODES_GGUF[nom_type]


class Prechargeur:
    """Lecture d'avance des experts d'une couche dans le cache de fichiers du système (lecture couche par couche d'un
    long prompt) : PRECHARGE_FILS lectures de PRECHARGE_PIECE octets en parallèle, avec tampon (es.Lecteur
    sans_cache=False). Les fils de calcul de ggml, qui lisent ces experts dans le fichier projeté, n'ont plus que des
    défauts de page « doux » (pages déjà en RAM). Les octets lus sont jetés : seul compte le cache du système."""

    def __init__(self, matrices: dict, nombre: int):
        self.matrices, self.nombre = matrices, int(nombre)
        self._pool = ThreadPoolExecutor(PRECHARGE_FILS, thread_name_prefix="lumen-precharge")
        self._lecteurs: dict = {}
        self._tampons = threading.local()
        self._lancees: dict[int, list] = {}

    def _lire(self, lecteur, debut: int, taille: int) -> None:
        t = getattr(self._tampons, "t", None)
        if t is None:
            t = self._tampons.t = np.empty(PRECHARGE_PIECE, np.uint8)
        lecteur.lire(debut, taille, t[:taille])

    def lancer(self, l: int) -> None:
        """Lecture d'avance des trois tenseurs d'experts de la couche l (sans attendre)."""
        if l in self._lancees or l not in self.matrices:
            return
        futurs = []
        for mat in self.matrices[l]:
            lec = self._lecteur(mat.fichier)
            fin = mat.debut + mat.octets * self.nombre
            for a in range(mat.debut, fin, PRECHARGE_PIECE):
                futurs.append(self._pool.submit(self._lire, lec, a, min(PRECHARGE_PIECE, fin - a)))
        self._lancees[l] = futurs
        for vieille in [k for k in self._lancees if k < l - 1]:
            del self._lancees[vieille]

    def lire_vers(self, l: int, hote: np.ndarray, decalages: Sequence[int]) -> list:
        """Les trois tenseurs d'experts de la couche l lus dans `hote` (aux décalages donnés), en parallèle et sans le
        cache du système : les Future de ces lectures (relais des longs prompts)."""
        futurs = []
        for mat, d in zip(self.matrices[l], decalages):
            lec = self._lecteur(mat.fichier, direct=True)   # sans le cache : il garde les experts de la génération
            n = mat.octets * self.nombre
            for a in range(0, n, PRECHARGE_PIECE):
                t = min(PRECHARGE_PIECE, n - a)
                futurs.append(self._pool.submit(lec.lire, mat.debut + a, t, hote[d + a:d + a + t]))
        return futurs

    def _lecteur(self, fichier, direct: bool = False):
        """Lecteur avec le cache du système (lecture d'avance : les fils de calcul relisent ces pages), ou sans
        (direct : relais, dont les octets vont tout droit à la carte)."""
        from ..es.lecteur import Lecteur
        lec = self._lecteurs.get((fichier, direct))
        if lec is None:
            lec = self._lecteurs[(fichier, direct)] = Lecteur(fichier, sans_cache=direct)
        return lec

    def oublier(self) -> None:
        """Fin d'un prompt : la prochaine lecture d'avance relira (le système a pu rendre ces pages)."""
        self._lancees.clear()

    def fermer(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        for lec in self._lecteurs.values():
            lec.fermer()
        self._lecteurs.clear()


# ---------------------------------------------------------------------------------------------------------------

class Qwen4ExpF(Qwen35):
    """qwen4exp contre F (voir l'en-tête du module). Hérite de qwen35 les outils d'état (copier_etat, _ecrire_sur_place) ;
    le calcul est le sien."""

    noms = ()
    pas = PAS
    morceau = MORCEAU
    porte_gdn = "sigmoid"
    appariement = "tuile"

    def __init__(self, journal=print) -> None:
        super().__init__()
        self.journal = journal
        self.experts: ExpertsCarte | None = None
        self.table: TableNgram | None = None
        self.budget_experts_gio = 0.0
        self._relais = None                      # (couche, poids du relais) pendant un long prompt

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ValueError("qwen4exp sur F : donner un backend (calcul.charger())")
        from ..catalogue import diagnostic
        raison = diagnostic(gguf)
        if raison:
            raise ModeleNonPrisEnCharge(raison)
        t0 = time.perf_counter()
        self.F, self.plan = F, replace(plan) if plan is not None else Plan()
        meta = gguf.meta
        d = self.dim = dimensions(meta)
        self.meta = meta
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.contexte_max = d.contexte
        self.capacite_max = _haut(max(1, min(int(self.plan.contexte), d.contexte)), BLOC)
        self.instantanes = 2 if self.plan.memoire == "econome" else 4
        self.hc = int(meta.get(f"{ARCH}.hyper_connection.count", 4))
        self.k = int(meta.get(f"{ARCH}.expert_used_count", 10))
        self.couches_ple = {int(l) for l in meta.get(f"{ARCH}.ple.layers", []) or []}
        self.tetes_idx = int(meta.get(f"{ARCH}.attention.indexer.head_count", 4))
        self.dim_idx = int(meta.get(f"{ARCH}.attention.indexer.key_length", 128))
        self.budget_blocs = int(meta.get(f"{ARCH}.attention.indexer.top_k", 2048)) // BLOC
        ratios = [int(r) for r in (meta.get(f"{ARCH}.attention.compress_ratios") or [])]
        if any(r not in (0, BLOC) for r in ratios):
            raise ModeleNonPrisEnCharge(f"qwen4exp : compress_ratios {sorted(set(ratios))} (0 ou {BLOC} attendus)")
        # indexeur actif si compress_ratios vaut 4 pour la couche (Flash-Next) ; 0 partout (CYBER-FROST) : dense
        self.indexeur = [l < len(ratios) and ratios[l] > 0 for l in range(d.couches)]
        self.mtp, self.crochet_mtp = None, None
        self.mtp_raison = "pas de couche MTP lue pour qwen4exp sur F"
        # Carte : les experts routés et la table n-gram restent hors de la répartition (ils sont placés ici), et le
        # déchargement des gros produits vers la carte est coupé (voir l'en-tête)
        F.hors_carte = lambda nom: "_exps." in nom or nom == TABLE_PLE
        regler = getattr(getattr(F, "m", None), "regler_dechargement", None)
        if callable(regler):
            regler(False)
        self.emb = F.poids(gguf, "token_embd.weight")
        self.vocabulaire = F.forme(self.emb)[0]
        self.sortie = F.poids(gguf, "output.weight") if "output.weight" in gguf.tenseurs else self.emb
        self.norme_hc_sortie = F.reshape(F.poids(gguf, "output_hc_norm.weight", dense=True), (self.hc, d.plongement))
        self.hc_sortie = (F.poids(gguf, "output_hc_down.weight"), F.poids(gguf, "output_hc_up.weight"))
        entree = getattr(F, "entree_carte", F.entree)
        self.couches = []
        for l in range(d.couches):
            b, gdn = f"blk.{l}.", d.est_gdn(l)
            p = {}
            for nom in gguf.tenseurs:
                if not nom.startswith(b) or any(f".{e}." in nom for e in _EXPERTS):
                    continue
                cle = nom[len(b):]
                if cle == "ple_conv1d.weight":
                    continue
                p[_court(cle)] = F.poids(gguf, nom, dense=cle in _DENSES)
            for cle in ("hc_attn_norm", "hc_ffn_norm", "ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                if cle in p:
                    p[cle] = F.reshape(p[cle], (self.hc, d.plongement))
            if gdn != ("attn_qkv" in p):
                raise ModeleNonPrisEnCharge(f"qwen4exp : couche {l} de type inattendu")
            if l in self.couches_ple:
                t = gguf.tenseurs[f"{b}ple_conv1d.weight"]
                brut = np.frombuffer(gguf.octets(f"{b}ple_conv1d.weight"), np.uint8)
                w = brut.view(np.float16) if t.nom_type == "F16" else decoder(t.nom_type, brut)
                w = np.asarray(w, dtype=np.float32).reshape(self.hc * d.plongement, -1)    # w[ch, k], k = 3 : courant
                p["ple_conv"] = [entree(np.ascontiguousarray(w[:, j])) for j in range(w.shape[1])]
            self.couches.append(qwen35._Couche(gdn, p))
        self.a_attention = True
        self.table = TableNgram(gguf, meta) if self.couches_ple else None
        if self.table is not None and self.table.noyau != len(self.couches[min(self.couches_ple)].p["ple_conv"]):
            raise ModeleNonPrisEnCharge("qwen4exp : noyau de la convolution PLE incohérent")
        rep = getattr(F, "repartition", None)
        self.journal(f"partie dense chargée en {time.perf_counter() - t0:.1f} s"
                     + (f" ({rep.explication()})" if rep is not None else ""))
        # Experts
        self.experts = ExpertsCarte(F, gguf, range(d.couches), self._budget_experts(), self._profil(), self.journal)
        self.budget_experts_gio = round(self.experts.octets_arene / GIO, 2)
        self.prechargeur = Prechargeur(self.experts.matrices, self.experts.nombre)
        self._etape_rejouee = F.rejouable(self._etape)
        self._etape_verif_rejouee = None
        self.rejouer = str(getattr(F, "nom", "")).startswith("ggml") and rejeu_ggml_permis()
        self._fixes, self._fixes_extra, self._proprio, self._sauvegardes = None, None, None, None
        self.chauffe = False

    def _profil(self):
        if not self.chemin:
            return None
        try:
            from ..preparation import chemin_profil
            p = chemin_profil(self.chemin)
            return np.load(p) if p.exists() else None
        except (OSError, ValueError, ImportError):
            return None

    def _budget_experts(self) -> int:
        """Octets de l'arène des experts sur la carte (voir MARGE_RAPIDE, PART_ECONOME, VAR_EXPERTS)."""
        F = self.F
        if not getattr(F, "sur_carte", False):
            return 0
        env = os.environ.get(VAR_EXPERTS, "").strip().replace(",", ".")
        if env:
            try:
                return max(0, int(float(env) * GIO))
            except ValueError:
                pass
        libre, _ = F.m.memoire_carte()
        budget = max(0, libre - int(MARGE_RAPIDE * GIO))
        if self.plan.memoire == "econome":
            budget = int(budget * PART_ECONOME)
        return budget

    def fermer(self) -> None:
        liberer = getattr(getattr(self, "_etape_rejouee", None), "liberer", None)
        if callable(liberer):
            liberer()
        self._etape_rejouee = None
        if self.experts is not None:
            self.experts.fermer()
            self.experts = None
        if getattr(self, "prechargeur", None) is not None:
            self.prechargeur.fermer()
            self.prechargeur = None
        if self.table is not None:
            self.table.fermer()
        self._fixes, self._fixes_extra, self._proprio = None, None, None
        self.couches, self.emb, self.sortie = [], None, None

    def changer_memoire(self, memoire: str) -> dict:
        """Instantanés de conversation (4 ou 2) ; l'arène des experts garde sa taille jusqu'au prochain chargement."""
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"mémoire « {memoire} » inconnue (rapide, econome)")
        self.plan.memoire = memoire
        self.instantanes = 2 if memoire == "econome" else 4
        return {"memoire": memoire, "pris_en_compte": True, "budget_experts_gio": self.budget_experts_gio}

    @property
    def memoire(self) -> str:
        return self.plan.memoire

    # ---------- états

    def _zeros(self, forme):
        F = self.F
        entree = getattr(F, "entree_carte", None)
        return entree(np.zeros(forme, np.float32)) if entree is not None else F.zeros(forme)

    def etat_neuf(self) -> EtatCouches:
        d = self.dim
        couches = []
        for c in self.couches:
            if c.gdn:
                couches.append({"conv": self._zeros((d.noyau - 1, d.canaux)),
                                "S": self._zeros((d.tetes_v, d.dim_k, d.dim_v))})
            else:
                couches.append({"K": None, "V": None, "kb": None, "Kb": None})
        extra = {"ple_derniers": [None, None]}
        if self.table is not None:
            extra["ple_hist"] = self._zeros(((self.table.noyau - 1) * self.table.ordre, self.hc * d.plongement))
        return EtatCouches(self.F, couches, extra=extra)

    @staticmethod
    def _tenseurs(etat: EtatCouches) -> list:
        t = [v for c in etat.couches for v in c.values() if v is not None]
        if etat.extra.get("ple_hist") is not None:
            t.append(etat.extra["ple_hist"])
        return t

    def tronquable(self, n: int, c: int) -> bool:
        return False

    def _reserver(self, c: dict, utile: int, besoin: int) -> None:
        """Caches d'une couche QSA (K, V, clés brutes, clés de blocs) assez grands pour `besoin` positions : agrandis
        par paliers, les `utile` premières positions (et leurs blocs) recopiées."""
        F, d = self.F, self.dim
        capacite = 0 if c["K"] is None else F.forme(c["K"])[0]
        if besoin <= capacite:
            return
        nouvelle = min(_haut(besoin, self.pas), self.capacite_max)
        if nouvelle < besoin:
            raise ValueError(f"qwen4exp : {besoin} positions, au-delà du contexte prévu ({self.capacite_max})")
        blocs = _haut(utile, BLOC) // BLOC
        for cle, lignes, largeur, type_, n in (("K", nouvelle, d.tetes_kv * d.dim_tete, self.plan.type_kv, utile),
                                               ("V", nouvelle, d.tetes_kv * d.dim_valeur, self.plan.type_kv, utile),
                                               ("kb", nouvelle, self.dim_idx, "f32", utile),
                                               ("Kb", nouvelle // BLOC, self.dim_idx, "f32", blocs)):
            neuf = F.cache_kv(lignes, largeur, type_)
            if n and c[cle] is not None:
                neuf = F.set_rows(neuf, F.entree(np.arange(n, dtype=np.int32)),
                                  F.convertir(F.vue(c[cle], 0, 0, n), "f32"))
            c[cle] = neuf

    def _adopter(self, etat: EtatCouches) -> None:
        """Comme qwen35._adopter (mémoire FIXE des états du jeton en cours, pour des adresses stables d'une requête à
        l'autre dans les graphes rejoués de la carte), pour les états de qwen4exp : conv et S (GDN), K, V, kb, Kb (QSA)
        et l'historique de la PLE."""
        F = self.F
        if not getattr(F, "sur_carte", False):
            return
        if self._fixes is None:
            self._fixes, self._fixes_extra = [{} for _ in self.couches], {}
        ancien = self._proprio() if self._proprio is not None else None
        if ancien is not None and ancien is not etat:
            copies = []
            for c, f in list(zip(ancien.couches, self._fixes)) + [(ancien.extra, self._fixes_extra)]:
                for k, v in list(c.items()):
                    if k != "ple_derniers" and v is not None and v is f.get(k):
                        c[k] = F.copier(v)
                        copies.append(c[k])
            if copies:
                F.calculer_async(*copies)
        for c, f in list(zip(etat.couches, self._fixes)) + [(etat.extra, self._fixes_extra)]:
            for k, v in list(c.items()):
                if k == "ple_derniers" or v is None:
                    continue
                fixe = f.get(k)
                if v is fixe:
                    continue
                cache = k in ("K", "V", "kb", "Kb")
                if fixe is None or (cache and F.forme(fixe)[0] < F.forme(v)[0]):
                    f[k] = v
                    continue
                if cache:
                    r = F.set_rows(fixe, F.entree(np.arange(F.forme(v)[0], dtype=np.int32)), v)
                else:
                    r = self._ecrire_sur_place(fixe, v)
                f[k] = c[k] = r
        self._proprio = weakref.ref(etat)

    # ---------- blocs

    def _melange(self, R, norme, down, up, inject=None):
        """Lecture des HC flux (blocs/hyper.py hc_mix) : (xin (T, D), inj (T, HC) ou None)."""
        F, d, hc = self.F, self.dim, self.hc
        T = F.forme(R)[0]
        X = F.rms_norm(R, norme, eps=EPS_HC)
        x = F.reshape(X, (T, hc * d.plongement))
        lo = F.silu(F.scale(F.lin(x, down), 1.0 / hc))
        gt = F.sigmoid(F.reshape(F.lin(lo, up), (T, hc, d.plongement)))
        xin = F.mean(F.mul(gt, X), axe=1)
        inj = None if inject is None else F.scale(F.sigmoid(F.scale(F.lin(x, inject), 1.0 / hc)), 2.0)
        return xin, inj

    def _combiner(self, R, inj, y):
        """R_c ← R_c + inj_c · y."""
        F, d, hc = self.F, self.dim, self.hc
        T = F.forme(R)[0]
        Y = F.repeat(F.reshape(y, (T, 1, d.plongement)), hc, 1)
        return F.add(R, F.mul(Y, F.reshape(inj, (T, hc, 1))))

    def _ple(self, R, p: dict, e, hist):
        """R + G + C (blocs/ple.py) ; e (T, 2560) : les 16 lignes de chaque jeton ; hist (9, 10 240). Rend (R, hist)."""
        F, d, hc = self.F, self.dim, self.hc
        D = d.plongement
        T = F.forme(R)[0]
        k = F.reshape(F.lin(e, p["ple_key"]), (T, hc, D))
        v = F.lin(e, p["ple_value"])
        s = F.scale(F.sum(F.mul(F.rms_norm(k, p["ple_norm_key"], eps=EPS_HC),
                                F.rms_norm(R, p["ple_norm_query"], eps=EPS_HC))), D ** -0.5)        # (T, HC)
        # σ(signe(s)·√max(|s|, 1e-6)) = σ(s / √max(|s|, 1e-6)) dès que |s| ≥ 1e-6 (en deçà, l'argument diffère d'au
        # plus 1e-3 : sans effet visible)
        absolu = F.sqrt(F.mul(s, s))
        g = F.sigmoid(F.div(s, F.sqrt(F.add(F.relu(F.sub(absolu, 1e-6)), 1e-6))))
        G = F.mul(F.repeat(F.reshape(v, (T, 1, D)), hc, 1), F.reshape(g, (T, hc, 1)))             # (T, HC, D)
        N = F.reshape(F.rms_norm(G, p["ple_norm_conv"], eps=EPS_HC), (T, hc * D))
        H = F.concat([hist, N], 0)                                                                  # (9 + T, C)
        dil = self.table.ordre
        acc = None
        for j, w in enumerate(p["ple_conv"]):                 # prise j : N_{t − (noyau − 1 − j)·dilatation}
            t = F.mul(F.vue(H, 0, j * dil, j * dil + T), w)
            acc = t if acc is None else F.add(acc, t)
        C = F.silu(acc)
        retard = F.forme(hist)[0]
        hist = F.contigu(F.vue(H, 0, T, T + retard))
        return F.add(F.add(R, G), F.reshape(C, (T, hc, D))), hist

    def _gdn4(self, xin, p: dict, conv, S):
        F = self.F
        coeur = F.noyau("gdn_qwen35", gdn_generique)
        qkv, z, a, b = (F.lin(xin, p[c]) for c in ("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"))
        y, conv, S = coeur(F, qkv, z, a, b, conv, S, p, dim=self.dim, appariement=self.appariement,
                           porte=self.porte_gdn)
        return F.lin(y, p["ssm_out"]), conv, S

    def _qsa(self, l: int, xin, p: dict, c: dict, pos: dict, Tk: int | None):
        """Couche QSA : caches écrits (set_rows, sur place), clés des blocs touchés recalculées, attention dense ou
        clairsemée (indexeur). Tk : clés lues (None : toute la capacité, graphe rejoué). Rend la sortie (T, D)."""
        F, d = self.F, self.dim
        T = F.forme(xin)[0]
        H, Hkv, D, Dv = d.tetes, d.tetes_kv, d.dim_tete, d.dim_valeur
        qg, k, v = F.lin(xin, p["attn_q"]), F.lin(xin, p["attn_k"]), F.lin(xin, p["attn_v"])
        q, porte, k, v = entree_porte_generique(F, qg, k, v, p["attn_q_norm"], p["attn_k_norm"], pos["rope"], c["K"],
                                                H=H, Hkv=Hkv, D=D, Dv=Dv, eps=d.eps, dims=d.dims_rope,
                                                base=d.base_rope, sections=d.sections)
        lignes = pos["lignes"]
        c["K"], c["V"] = F.set_rows(c["K"], lignes, k), F.set_rows(c["V"], lignes, v)
        c["kb"] = F.set_rows(c["kb"], lignes, F.lin(xin, p["indexer.k_proj"]))
        # Clés des blocs touchés par ces jetons (un bloc incomplet est recalculé quand il se complète)
        rangs, blocs, pos_blocs = pos["blocs"]
        nbk = F.forme(blocs)[0]
        brut = F.reshape(F.get_rows(c["kb"], rangs), (nbk, BLOC, self.dim_idx))
        cles = F.rms_norm(F.mean(brut, axe=1), p["indexer.k_norm"], eps=d.eps)
        cles = F.rope(F.reshape(cles, (nbk, 1, self.dim_idx)), pos_blocs, dims=d.dims_rope, mode="neox",
                      base=d.base_rope)
        c["Kb"] = F.set_rows(c["Kb"], blocs, F.reshape(cles, (nbk, self.dim_idx)))
        cap = F.forme(c["K"])[0]
        clairseme = pos["clairseme"] and self.indexeur[l]
        if Tk is None:
            Tk = cap
        elif clairseme:
            Tk = min(cap, _haut(Tk, BLOC))
        K = F.reshape(F.vue(c["K"], 0, 0, Tk), (Tk, Hkv, D))
        V = F.reshape(F.vue(c["V"], 0, 0, Tk), (Tk, Hkv, Dv))
        masque = self._masque_indexeur(xin, p, c["Kb"], pos, Tk) if clairseme else None
        o = F.attention(q, K, V, echelle=D ** -0.5, causale=True, masque=masque, pos_q=lignes)
        o = F.mul(F.reshape(o, (T, H * Dv)), porte)
        return F.lin(o, p["attn_output"])

    def _masque_indexeur(self, xin, p: dict, Kb, pos: dict, Tk: int):
        """Masque additif (T, Tk) de l'indexeur : 0 pour les positions des BLOCS_MAX meilleurs blocs visibles de chaque
        requête et de son bloc incomplet, −GRAND ailleurs (voir l'en-tête ; la causalité est appliquée en plus)."""
        F, d = self.F, self.dim
        T = F.forme(xin)[0]
        nb = Tk // BLOC
        qi = F.reshape(F.lin(xin, p["indexer.q_proj"]), (T, self.tetes_idx, self.dim_idx))
        qi = F.rope(F.rms_norm(qi, p["indexer.q_norm"], eps=d.eps), pos["lignes"], dims=d.dims_rope, mode="neox",
                    base=d.base_rope)
        s = F.matmul(F.reshape(qi, (T * self.tetes_idx, self.dim_idx)), F.vue(Kb, 0, 0, nb), transposer_b=True)
        s = F.scale(F.sum(F.reshape(F.relu(s), (T, self.tetes_idx, nb)), axe=1), self.dim_idx ** -0.5)   # (T, nb)

        def borne01(u):
            """min(max(u, 0), 1), juste aussi pour u immense (relu(u) − relu(u − 1) y vaudrait 0 en float32)."""
            return F.add(F.scale(F.relu(F.add(F.scale(F.relu(u), -1.0), 1.0)), -1.0), 1.0)

        ecart = F.add(F.sub(F.repeat(F.entree(np.arange(nb, dtype=np.float32).reshape(1, nb)), T, 0), pos["nc"]), 1.0)
        invisible = borne01(ecart)                                       # bloc b ≥ blocs complets de la requête
        sa = F.sub(F.sub(s, F.mul(s, invisible)), invisible)             # visibles : score (≥ 0) ; autres : −1
        budget = min(self.budget_blocs, nb)
        rang = F.top_k(sa, budget)
        seuil = F.gather(sa, F.contigu(F.vue(rang, 1, budget - 1, budget)))          # (T, 1)
        garde = F.add(F.scale(borne01(F.scale(F.sub(sa, seuil), -GRAND)), -1.0), 1.0)  # score ≥ seuil
        e = F.sub(ecart, 1.0)                                            # b − blocs complets
        queue = F.add(F.scale(borne01(F.add(F.relu(e), F.relu(F.scale(e, -1.0)))), -1.0), 1.0)   # b = bloc incomplet
        garde = borne01(F.add(garde, queue))
        mb = F.scale(F.sub(garde, 1.0), GRAND)                            # 0 ou −GRAND
        return F.reshape(F.repeat(F.reshape(mb, (T, nb, 1)), BLOC, 2), (T, nb * BLOC))

    def _moe(self, l: int, x, p: dict):
        """Experts routés (carte et processeur) et expert partagé."""
        F = self.F
        T = F.forme(x)[0]
        k = self.k
        probs = F.softmax(F.lin(x, p["ffn_gate_inp"]))                  # routeur en f32 exact (poids décodés)
        ids = F.top_k(probs, k)
        w = F.gather(probs, ids)
        w = F.div(w, F.reshape(F.sum(w), (T, 1)))
        ex = self.experts
        cpu = ex.poids_cpu[l]
        relais = getattr(self, "_relais", None)
        if relais is not None and relais[0] == l:                       # long prompt : toute la couche sur la carte
            y = F.moe(x, relais[1], ids, w)
        elif l in ex.poids_carte:
            plat = F.reshape(ids, (T * k,))
            pc = F.reshape(F.get_rows(ex.table_carte[l], plat), (T, k))
            wc = F.mul(w, F.reshape(F.get_rows(ex.masque_carte[l], plat), (T, k)))
            pp = F.reshape(F.get_rows(ex.table_cpu[l], plat), (T, k))
            y = F.moe(x, ex.poids_carte[l], pc, wc)                      # d'abord la carte (elle calcule pendant que
            y = F.add(y, F.moe(x, cpu, pp, F.sub(w, wc)))                # le processeur fait sa part)
        else:
            y = F.moe(x, cpu, ids, w)
        porte = F.sigmoid(F.reshape(F.sum(F.mul(x, p["ffn_gate_inp_shexp"])), (T, 1)))
        f = F.swiglu(F.lin(x, p["ffn_gate_shexp"]), F.lin(x, p["ffn_up_shexp"]))
        return F.add(y, F.mul(F.lin(f, p["ffn_down_shexp"]), porte))

    def _couche(self, l: int, R, c: dict, pos: dict, e, hist, Tk, sur_place: bool):
        """Une couche (voir l'en-tête du module). Rend (R, hist) ; met à jour c (états GDN : sur place dans un graphe
        rejoué, sinon de nouveaux tenseurs ; caches : set_rows)."""
        couche = self.couches[l]
        p = couche.p
        if l in self.couches_ple:
            R, hist_n = self._ple(R, p, e, hist)
            hist = self._ecrire_sur_place(hist, hist_n) if sur_place else hist_n
        xin, inj = self._melange(R, p["hc_attn_norm"], p["hc_attn_down"], p["hc_attn_up"], p["hc_attn_inject"])
        if couche.gdn:
            y, conv, S = self._gdn4(xin, p, c["conv"], c["S"])
            if sur_place:
                c["conv"], c["S"] = self._ecrire_sur_place(c["conv"], conv), self._ecrire_sur_place(c["S"], S)
            else:
                c["conv"], c["S"] = conv, S
        else:
            y = self._qsa(l, xin, p, c, pos, Tk)
        R = self._combiner(R, inj, y)
        xin, inj = self._melange(R, p["hc_ffn_norm"], p["hc_ffn_down"], p["hc_ffn_up"], p["hc_ffn_inject"])
        return self._combiner(R, inj, self._moe(l, xin, p)), hist

    def _tete(self, R):
        x, _ = self._melange(R, self.norme_hc_sortie, *self.hc_sortie)
        return self.F.lin(x, self.sortie)

    def _positions(self, p0: int, T: int) -> tuple[dict, bool]:
        """Tenseurs de positions d'une passe de T jetons à p0, et si l'indexeur trie déjà les blocs (clairsemé)."""
        F = self.F
        r = np.arange(p0, p0 + T, dtype=np.int32)
        b0, b1 = p0 // BLOC, (p0 + T - 1) // BLOC
        blocs = np.arange(b0, b1 + 1, dtype=np.int32)
        nc = ((r + 1) // BLOC).astype(np.float32).reshape(T, 1)
        pos = {"lignes": F.entree(r), "rope": F.entree(np.stack([r, r, r, np.zeros_like(r)]).astype(np.int32)),
               "blocs": (F.entree(np.arange(BLOC * b0, BLOC * (b1 + 1), dtype=np.int32)), F.entree(blocs),
                         F.entree(blocs * BLOC)),
               "nc": F.entree(nc)}
        return pos, (p0 + T) // BLOC > self.budget_blocs

    # ---------- calcul

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        if images:
            raise ValueError("qwen4exp : ce modèle ne lit pas d'images")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : jeton hors du vocabulaire (0 … {self.vocabulaire - 1})")
        if etat.longueur + len(ids) > self.capacite_max:
            raise ValueError(f"qwen4exp : {etat.longueur + len(ids)} jetons, au-delà du contexte prévu "
                             f"({self.capacite_max})")
        if len(ids) == 1 and not tous_les_logits and getattr(self, "rejouer", False):
            return self._un_jeton(ids[0], etat)
        par_couche = len(ids) > SEUIL_COUCHE and getattr(self, "prechargeur", None) is not None
        pas = GROUPE_COUCHE if par_couche else self.morceau
        sorties = []
        for a in range(0, len(ids), pas):
            dernier = a + pas >= len(ids)
            passe = self._passe_par_couche if par_couche else self._passe
            logits = passe(ids[a:a + pas], etat, tous_les_logits, dernier)
            if logits is not None:
                sorties.append(logits)
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties)

    def _passe_par_couche(self, ids: list[int], etat: EtatCouches, tous: bool, dernier: bool):
        """Long prompt, couche par couche (voir l'en-tête) : tous les jetons passent la couche l, par morceaux de
        MORCEAU dans l'ordre (états GDN, caches et historique de la PLE avancent d'un morceau au suivant), avant la
        couche l + 1 ; les experts de la couche l + 1 se lisent d'avance pendant ce temps. Mêmes logits que _passe."""
        F, d, hc = self.F, self.dim, self.hc
        T, p0 = len(ids), etat.longueur
        for couche, c in zip(self.couches, etat.couches):
            if not couche.gdn:
                self._reserver(c, p0, p0 + T)
        e = self._e_ple(ids, etat)
        bornes = [(a, min(T, a + self.morceau)) for a in range(0, T, self.morceau)]
        positions = []
        for a, b in bornes:
            pos, clairseme = self._positions(p0 + a, b - a)
            pos["clairseme"] = clairseme
            positions.append(pos)
        x0 = F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32)))
        R0 = F.repeat(F.reshape(x0, (T, 1, d.plongement)), hc, 1)
        R = [F.contigu(F.vue(R0, 0, a, b)) for a, b in bornes]
        hist = etat.extra.get("ple_hist")
        pre, ex = self.prechargeur, self.experts
        relais = T >= SEUIL_RELAIS and ex is not None and ex.relais is not None
        hote = np.empty(ex.octets_hote_relais, np.uint8) if relais else None
        futurs = pre.lire_vers(0, hote, ex.relais_hote[0]) if relais else []
        if not relais:
            pre.lancer(0)
        try:
            for l, c in enumerate(etat.couches):
                if relais:                      # couche l : de la RAM au relais de la carte ; couche l + 1 : lue
                    for f in futurs:            # dans la RAM pendant le calcul de la couche l
                        f.result()
                    ex.envoyer_relais(l, hote)
                    self._relais = (l, ex.poids_relais(l))
                    futurs = pre.lire_vers(l + 1, hote, ex.relais_hote[l + 1]) if l + 1 in ex.relais_hote else []
                else:
                    pre.lancer(l + 1)
                for i, ((a, b), pos) in enumerate(zip(bornes, positions)):
                    ei = None if e is None else F.vue(e, 0, a, b)
                    R[i], hist = self._couche(l, R[i], c, pos, ei, hist, p0 + b, False)
                F.calculer(*R, *[v for v in c.values() if v is not None], *([] if hist is None else [hist]))
        finally:
            self._relais = None
            for f in futurs:                    # plus rien n'écrit dans `hote` après ce point
                try:
                    f.result()
                except Exception:               # noqa: BLE001 (l'erreur d'origine, s'il y en a une, remonte déjà)
                    pass
            pre.oublier()
        if hist is not None:
            etat.extra["ple_hist"] = hist
        etat.longueur += T
        etat.ids.extend(ids)
        if not (tous or dernier):
            F.calculer(*self._tenseurs(etat))
            return None
        Rf = (R[0] if len(R) == 1 else F.concat(R, 0)) if tous else F.vue(R[-1], 0, bornes[-1][1] - bornes[-1][0] - 1,
                                                                          bornes[-1][1] - bornes[-1][0])
        logits = self._tete(Rf)
        F.calculer(logits, *self._tenseurs(etat))
        return F.vers_numpy(logits)

    def _e_ple(self, ids: list[int], etat: EtatCouches):
        if self.table is None:
            return None
        e, etat.extra["ple_derniers"] = self.table.lire(ids, etat.extra.get("ple_derniers", [None, None]))
        return self.F.entree(e)

    def _passe(self, ids: list[int], etat: EtatCouches, tous: bool, dernier: bool):
        F, d, hc = self.F, self.dim, self.hc
        T, p0 = len(ids), etat.longueur
        n = p0 + T
        for couche, c in zip(self.couches, etat.couches):
            if not couche.gdn:
                self._reserver(c, p0, n)
        e = self._e_ple(ids, etat)
        pos, clairseme = self._positions(p0, T)
        pos["clairseme"] = clairseme
        x0 = F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32)))
        R = F.repeat(F.reshape(x0, (T, 1, d.plongement)), hc, 1)
        hist = etat.extra.get("ple_hist")
        for l, c in enumerate(etat.couches):
            R, hist = self._couche(l, R, c, pos, e, hist, n, False)
        if hist is not None:
            etat.extra["ple_hist"] = hist
        etat.longueur += T
        etat.ids.extend(ids)
        if not (tous or dernier):
            F.calculer(*self._tenseurs(etat))
            return None
        if not tous:
            R = F.vue(R, 0, T - 1, T)
        logits = self._tete(R)
        F.calculer(logits, *self._tenseurs(etat))
        return F.vers_numpy(logits)

    def _un_jeton(self, i: int, etat: EtatCouches):
        """Un jeton de génération par F.rejouable (_etape) : même calcul que _passe pour T = 1 ; caches agrandis
        d'abord (leur capacité est dans la signature), états écrits sur place."""
        F = self.F
        p0 = etat.longueur
        for couche, c in zip(self.couches, etat.couches):
            if not couche.gdn:
                self._reserver(c, p0, p0 + 1)
        self._adopter(etat)
        e = self._e_ple([i], etat)
        pos, clairseme = self._positions(p0, 1)
        cles = [("conv", "S") if couche.gdn else ("K", "V", "kb", "Kb") for couche in self.couches]
        etats = [c[a] for c, ab in zip(etat.couches, cles) for a in ab]
        logits, etats, hist = self._etape_rejouee(F.entree(np.array([i], dtype=np.int32)), e, pos, etats,
                                                  etat.extra.get("ple_hist"), clairseme)
        self.chauffe = bool(getattr(self._etape_rejouee, "chauffe", False))
        it = iter(etats)
        for c, ab in zip(etat.couches, cles):
            for a in ab:
                c[a] = next(it)
        if hist is not None:
            etat.extra["ple_hist"] = hist
        etat.longueur += 1
        etat.ids.append(i)
        return F.vers_numpy(logits)

    def _etape(self, ids, e, pos: dict, etats: list, hist, clairseme: bool):
        """Un jeton en pur graphe pour F.rejouable : états et caches écrits sur place (mêmes adresses d'un appel à
        l'autre). Rend (logits (1, V), états, historique PLE)."""
        d, hc = self.dim, self.hc
        F = self.F
        etats = list(etats)
        pos = dict(pos, clairseme=clairseme)
        x0 = F.get_rows(self.emb, ids)
        R = F.repeat(F.reshape(x0, (1, 1, d.plongement)), hc, 1)
        j = 0
        for l, couche in enumerate(self.couches):
            noms = ("conv", "S") if couche.gdn else ("K", "V", "kb", "Kb")
            c = dict(zip(noms, etats[j:j + len(noms)]))
            R, hist = self._couche(l, R, c, pos, e, hist, None, True)
            etats[j:j + len(noms)] = [c[a] for a in noms]
            j += len(noms)
        return self._tete(R), etats, hist


__all__ = ["ExpertsCarte", "Qwen4ExpF", "TableNgram", "dimensions"]
