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

Experts DIRECTS (experts_directs.py ; mode rapide, carte NVIDIA) : quand toute la RAM qu'il faut est disponible
(MARGE_DIRECTS Gio laissés au système, au plus PART_DIRECTS de la RAM), les experts hors de la carte vont en RAM
épinglée, que la carte lit elle-même ; le processeur ne calcule plus rien et un jeton est UN graphe de la carte.
Qwen4-35B-A3B UD-Q4_K_XL, RTX 5080, 32 Go de RAM (13/12/2026, par le serveur) : 24-26 → 85-90 jetons/s ; 72 avec une
conversation de 10 000 jetons, 65 avec 20 000. Ce qui compte, dans l'ordre :
  - aucun aller-retour avec le processeur (40 par jeton avant) ;
  - le profil d'usage du modèle (profils/) et l'arène adaptative : ≈ 92 % des experts demandés sont sur la carte ;
  - moins de noyaux lancés (≈ 2 µs chacun) : motifs que ggml-cuda fusionne (F.noyau, F.somme_ponderee), matrices de
    même entrée jointes en un produit (JOINTS, F.poids_joints) ;
  - la place des caches KV réservée sur la carte (COPIES_CACHE).
Sinon (RAM trop juste, mode econome, modèle plus gros que la RAM comme Flash-Next), ExpertsCarte et ExpertsRam :

Experts (lot P4, § 5) : ExpertsCarte, ExpertsRam.
  - Carte : une arène (F.arene « carte ») avec, pour chaque couche, les experts les plus demandés d'après le profil
    d'usage (moteur/profils/<nom>.npy), au plus que la mémoire libre de la carte permet. Lus une fois au chargement,
    sur le SSD, en lecture directe (es.Lecteur : FILE_FLAG_NO_BUFFERING sous Windows). ADAPTATIVE : tous les
    PERIODE_ADAPTATION jetons, au plus ECHANGES_MAX de ses experts cèdent leur place aux experts hors de la carte que
    la génération demande davantage (score : usage récent, demi-vie DEMI_VIE_USAGE jetons, et PART_PROFIL du profil) ;
    l'expert entrant est copié depuis l'arène en RAM (ou lu sur le SSD), et les tables de la couche réécrites sur place
    (mêmes adresses : les graphes rejoués restent valables).
  - Processeur, génération (un jeton) : ExpertsRam, une arène en RAM (experts_ssd.ExpertsSSD : LRU par classe de
    formats, remplie au chargement des experts les plus demandés hors de la carte). Le rappel hôte de chaque couche
    (F.rappel_hote : nœud du graphe calculé par le processeur, dans le fil de calcul, juste avant les experts de la
    couche) reçoit les 10 choix du routeur, lit sur le SSD les absents (lecture directe, 16 fils, au lieu des défauts de
    page du fichier projeté) et rend leurs places ; il peut aussi lancer la lecture d'avance des ANTICIPES experts les
    plus probables de la couche suivante (le routeur de l + 1 appliqué à l'entrée du MoE de l, calculé sur la carte ;
    coupée par défaut, voir ANTICIPES) ; il compte l'usage réel de chaque expert (arène de la carte adaptative). Sans
    arène en RAM (LUMEN_GGML_EXPERTS_RAM=0), le rappel ne fait que compter l'usage et rendre les numéros d'experts :
    calcul sur le fichier projeté, comme avant. Un prompt court (au plus SEUIL_COUCHE jetons, s'il tient dans les
    places de l'arène) passe aussi par l'arène en RAM : les experts de ses ADOPTES_PROMPT derniers jetons y entrent
    « récents », les autres « anciens », et la lecture d'avance prend les choix les plus fréquents de la couche suivante.
  - Processeur, lecture d'un long prompt : le fichier projeté en mémoire (mmap) ; le cache de fichiers du système sert
    d'étage RAM, le SSD d'étage froid.
  - Aucun aller-retour Python par couche hors du graphe : la correspondance numéro d'expert → place de l'arène de la
    carte est une table (512, 1) sur la carte, lue dans le graphe (get_rows) ; un expert absent de l'arène y pointe vers
    la place 0 avec un poids nul, et côté processeur un expert de l'arène vers un autre expert de la ligne (ou un expert
    « factice », le plus demandé hors de l'arène) au poids nul : ggml calcule une seule fois un expert demandé par
    plusieurs lignes. Un jeton de génération est donc UN graphe rejoué (F.rejouable, CUDA graphs), coupé par
    ggml_backend_sched entre la carte et le processeur ; les rappels hôte en font partie.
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
blocs f32)} par paliers de PAS positions ; extra {"ple_hist" (9, 10 240) f32, "ple_derniers" [id t−1, id t−2]}, et
avec des images {DECALAGE (entier), QUEUE_ROPE (positions des jetons du bloc incomplet)}.

Images (lot V1 bis, vision de Flash-Next ; encodeur : vision/qwen35.py, le projecteur du 27B projeté sur 2 560) :
avancer(ids, etat, images) reçoit les ImageEncodee placées de TOUT le prompt (comme qwen35). Les jetons d'une image
prennent ses plongements au lieu de token_embd (qwen35.inserer_plongements), avant les 4 flux ; la PLE hache leurs ids
(<|image_pad|> = ple.image_token_id), comme transformers. Positions M-RoPE entrelacées (sections [11, 11, 10, 0]) de
qwen35.positions_images : image commencée à r0 = place + décalage → (r0, r0 + ligne, r0 + colonne) ; le texte reprend
à r0 + max(gh, gw) (etat.extra[DECALAGE]). Où elles servent (Qwen4ExpTextQSAIndexer et Qwen4ExpTextAttention de
transformers) :
  - attention : q et k (entree_porte_generique, déjà en M-RoPE) ;
  - requêtes de l'indexeur : la position 3D de chaque jeton ;
  - clé du bloc b : la position 3D de son PREMIER jeton, 4b. Une passe recalcule les blocs qu'elle touche, dont le
    premier peut commencer avant elle : les positions de ces 0 à 3 jetons sont gardées dans etat.extra[QUEUE_ROPE].
Une passe sans jeton d'image (t = h = w partout, génération comprise) garde la RoPE « neox » de l'indexeur, aux
positions décalées : seul pos["idx"] change, et le jeton rejoué reste le même graphe. Une passe avec des jetons
d'image (pos["mrope"]) passe l'indexeur en M-RoPE (qwen35.MODE_ROPE). Texte seul depuis le début : rien de cela,
positions = places, comme avant.

Réglages : Plan.memoire « rapide » (la plus grande arène que la carte permet ; en RAM, la RAM disponible moins
MARGE_RAM, au plus PART_RAM de la RAM) ou « econome » (moitié de chacune laissée aux autres programmes) ;
LUMEN_GGML_EXPERTS_CARTE (Gio) impose la taille de l'arène de la carte (0 : tous les experts sur le processeur),
LUMEN_GGML_EXPERTS_RAM celle de l'arène en RAM (0 : fichier projeté), LUMEN_GGML_ANTICIPES le nombre d'experts lus
d'avance par couche (0 : aucun), LUMEN_GGML_CARTE_ADAPTATIVE=0 fige l'arène de la carte,
LUMEN_GGML_EXPERTS_DIRECTS=0 coupe les experts directs.
"""
from __future__ import annotations

import copy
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
from .experts_directs import ExpertsDirects
from .experts_etages import ExpertsEtages
from .qwen35 import Qwen35, _court, entree_porte_generique, gdn_generique

ARCH = "qwen4exp"
GIO = 1 << 30
EPS_HC = 1e-6                     # normes des hyper-connexions et de la PLE (blocs/hyper.py, blocs/ple.py)
BLOC = 4                          # jetons par bloc de l'indexeur (compress_ratios)
DECALAGE = qwen35.DECALAGE        # etat.extra, images : position RoPE − place du prochain jeton de texte
QUEUE_ROPE = "rope_queue"         # etat.extra, images : positions (t, h, w) des jetons du bloc incomplet (0 à 3)
_HORS_TENSEURS = ("ple_derniers", DECALAGE, QUEUE_ROPE)   # entrées de etat.extra qui ne sont pas des tenseurs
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
VAR_RAM = "LUMEN_GGML_EXPERTS_RAM"     # Gio de l'arène des experts en RAM (0 : fichier projeté, comme avant)
MARGE_RAM = 6.0                       # Gio de RAM disponible laissés au système et aux autres programmes
PART_RAM = 0.5                        # l'arène en RAM ne prend jamais plus de cette part de la RAM totale
MIN_RAM = 1.0                         # Gio : en deçà, pas d'arène en RAM
FILS_RAM = 16                         # lectures directes en parallèle (8 à 16 saturent un NVMe)
MIN_PLACES_RAM = None                 # places au moins par classe de l'arène en RAM (None : experts_ssd.MIN_PLACES ;
                                      # les tests le baissent pour forcer les remplacements)
VAR_ANTICIPES = "LUMEN_GGML_ANTICIPES"
ANTICIPES = 0                         # experts de la couche l + 1 lus d'avance pendant la couche l. Flash-Next IQ3_XXS,
                                      # RTX 5080 (04/12/2026, 300 jetons) : 0 → 13,4 à 13,7 jetons/s ; 1 → 13,1 ;
                                      # 4 → 11,4 (11 à 14 % des lectures d'avance servent, et elles évincent du LRU)
CANDIDATS_ANTICIPES = 16              # choix du routeur de l + 1 passés au rappel (ceux de la carte écartés ensuite)
ADOPTES_PROMPT = 8                    # prompt court : experts de ses 8 derniers jetons gardés « récents » dans le LRU
VAR_PROMPT_RAM = "LUMEN_GGML_PROMPT_RAM"   # 0 : prompts courts lus par le fichier projeté
VAR_ADAPTATIVE = "LUMEN_GGML_CARTE_ADAPTATIVE"
DEMI_VIE_USAGE = 256                  # jetons : demi-vie de l'usage récent des experts (arène de la carte adaptative)
PERIODE_ADAPTATION = 8                # jetons de génération entre deux révisions de l'arène de la carte
ECHANGES_MAX = 16                     # experts échangés au plus par révision (≈ 2 Mio chacun, copiés vers la carte)
SEUIL_ECHANGE = 0.03                  # gain de score minimal d'un échange (demandes par jeton)
PART_PROFIL = 0.25                    # poids du profil d'usage dans le score (le reste : usage récent)
VAR_ETAGES = "LUMEN_GGML_EXPERTS_ETAGES"     # 0 : jamais d'experts lus sur le SSD en cours de jeton (experts_etages.py)
VAR_DIRECTS = "LUMEN_GGML_EXPERTS_DIRECTS"   # 0 : jamais d'experts en RAM épinglée lus par la carte (experts_directs.py)
MARGE_DIRECTS = 3.0                   # Gio de RAM disponible laissés au système à côté de la RAM épinglée
PART_DIRECTS = 0.5                    # RAM épinglée : au plus cette part de la RAM totale (limite de Windows)
CACHE_COMPRIS = 0.3                   # Gio de caches KV déjà comptés dans MARGE_RAPIDE (conversation de ≈ 12 000 jetons)
COPIES_CACHE = 2                      # place des caches KV d'une conversation pleine, en plus : la conversation en cours
                                      # et son instantané (en RAM, la carte les relirait à chaque jeton)
PAUSE_DIRECTS = 2.0                   # secondes avant un dernier essai, si le système refuse la RAM épinglée
LOT_DIRECTS = 8                       # jetons par passe hors du relais (MMVQ_MAX_BATCH_SIZE de ggml-cuda)
SEUIL_RELAIS_DIRECTS = 32             # au-delà de ce nombre de jetons, prompt lu couche par couche par le relais
ECHANGES_DIRECTS = 64                 # échanges au plus par révision (tous les PERIODE_ADAPTATION jetons)
ECHANGES_PROMPT = 512                 # et après un prompt : ses experts annoncent ceux de la réponse
SEUIL_DIRECTS = 0.02                  # gain de score minimal d'un échange (demandes par jeton)
DEMI_VIE_DIRECTS = 128                # jetons : demi-vie de l'usage récent
MARGE_ETAGES = 4.0                    # experts sur trois étages (experts_etages.py) : Gio de RAM disponible laissés au système
PART_ETAGES = 0.45                    # et part de la RAM totale à ne pas dépasser (RAM épinglée)
MIN_ETAGES = 4.0                      # Gio de RAM épinglée : en deçà, trop de lectures du SSD, experts partagés avec le processeur
SEUIL_JETONS_ETAGES = 4               # jusqu'à ce nombre de jetons, un prompt se lit comme la génération, un jeton à la fois
RAPATRIES_PROMPT = 400                # experts du SSD rangés en RAM au plus après un prompt (≈ 0,3 ms chacun)
JETONS_PROFIL = 64                    # le profil d'usage pèse autant que ce nombre de jetons récents
                                      # (ces cinq réglages : les moins chers de 162 essayés en simulation, sur les choix
                                      # du routeur de 23 conversations de Qwen4-35B-A3B, 13/12/2026 ; 28 experts lus
                                      # en RAM par jeton sur 320, contre 142 sans profil et avec les réglages d'avant)
_DENSES = {"hc_attn_norm.weight", "hc_ffn_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
           "ssm_a", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
           "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
           "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"}
_EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def _texte(pos: np.ndarray) -> bool:
    """Positions (3, n) de jetons de texte : t = h = w pour chacun (la M-RoPE s'y réduit à la RoPE « neox »)."""
    return bool((pos[1] == pos[0]).all() and (pos[2] == pos[0]).all())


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


def routeur_generique(F, logits, k: int):
    """Routeur (contrat de F.noyau("routeur_softmax")) : les k plus fortes probabilités de softmax(logits (T, E)),
    renormalisées → (ids (T, k) i32, poids (T, k))."""
    probs = F.softmax(logits)
    ids = F.top_k(probs, k)
    w = F.gather(probs, ids)
    return ids, F.div(w, F.reshape(F.sum(w), (F.forme(logits)[0], 1)))


def hc_lire_generique(F, portes, flux):
    """Lecture des hyper-connexions (F.noyau("hc_lire")) : moyenne sur HC de σ(portes) · flux, (T, HC, D) → (T, D)."""
    return F.mean(F.mul(F.sigmoid(portes), flux), axe=1)


def hc_ecrire_generique(F, flux, porte, y):
    """Écriture des hyper-connexions (F.noyau("hc_ecrire")) : flux (T, HC, D) + 2σ(porte (T, HC) / HC) · y (T, D)."""
    T, hc, D = F.forme(flux)
    inj = F.scale(F.sigmoid(F.scale(porte, 1.0 / hc)), 2.0)
    return F.add(flux, F.mul(F.repeat(F.reshape(y, (T, 1, D)), hc, 1), F.reshape(inj, (T, hc, 1))))


# Matrices d'une couche qui lisent la même entrée, dans l'ordre où leurs sorties se suivent : un seul produit si le
# backend sait les joindre (F.poids_joints)
JOINTS = (("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"), ("attn_q", "attn_k", "attn_v"),
          ("hc_attn_down", "hc_attn_inject"), ("hc_ffn_down", "hc_ffn_inject"), ("ffn_gate_inp", "ffn_gate_inp_shexp"))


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
    (512, 1) i32 : tables de correspondance lues dans le graphe. Côté Python (mêmes valeurs, tenues à jour par
    adapter) : occupants[l] (expert de chaque place), sur_carte[l] (512 booléens), factice[l]."""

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
        self.occupants: dict[int, np.ndarray] = {}   # place → expert, par couche (arène adaptative)
        self.sur_carte: dict[int, np.ndarray] = {}   # expert → dans l'arène ? (lu par les rappels hôte d'ExpertsRam)
        self.factice: dict[int, int] = {}
        self.regions: dict[int, list] = {}
        self._tables: dict[int, tuple] = {}          # copies NumPy de (table, masque, cpu)
        self.echanges = 0                            # experts remplacés dans l'arène depuis le chargement
        self.octets_echanges = 0
        self._lecteurs = {}
        self.etage_ram = None                        # ExpertsRam (stats)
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
        regions = self.regions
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
                self.occupants[l] = ids.copy()
                self.sur_carte[l] = masque[:, 0] > 0
                self.factice[l] = factice
                self._tables[l] = (table, masque, cpu)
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
        """Pour /props du serveur : experts sur la carte, taille de l'arène, part des demandes du profil couverte,
        échanges de l'arène adaptative."""
        places = sum(len(v) for v in self.choisis.values())
        ram = self.etage_ram
        return {"places_carte": places, "experts": self.nombre * len(self.couches), "octets_arene": self.octets_arene,
                "octets_relais": self.octets_relais, "part_usage_profil": round(self.part_usage, 3),
                "echanges": self.echanges, "octets_echanges": self.octets_echanges,
                "processeur": "fichier projeté (cache du système)" if ram is None or ram.cache is None else
                "arène en RAM (génération), fichier projeté (prompts)",
                "ram": None if ram is None else ram.stats()}

    # ---------- arène adaptative

    def echanges_proposes(self, score: np.ndarray, maximum: int, seuil: float) -> list[tuple[float, int, int, int]]:
        """Les échanges qui rapportent le plus : (gain, couche, place, expert entrant), au plus `maximum`, chacun d'un
        gain de score de plus de `seuil` (score[l, e] : demandes de l'expert par jeton). Dans une couche, le k-ième
        meilleur expert hors de l'arène prend la place du k-ième moins bon de l'arène, tant que le gain dépasse le
        seuil ; puis les meilleurs gains, toutes couches confondues."""
        propositions = []
        for l, occ in self.occupants.items():
            s = score[l]
            hors = np.flatnonzero(~self.sur_carte[l])
            if not hors.size or not occ.size:
                continue
            entrants = hors[np.argsort(-s[hors], kind="stable")[:maximum]]
            places = np.argsort(s[occ], kind="stable")[:maximum]
            for c, p in zip(entrants.tolist(), places.tolist()):
                gain = float(s[c] - s[occ[p]])
                if gain <= seuil:
                    break
                propositions.append((gain, l, p, c))
        propositions.sort(key=lambda g: -g[0])
        return propositions[:maximum]

    def adapter(self, score: np.ndarray, octets_expert, maximum: int = ECHANGES_MAX,
                seuil: float = SEUIL_ECHANGE) -> int:
        """Arène adaptative (voir l'en-tête du module) : applique echanges_proposes. octets_expert(l, e) rend les trois
        matrices de l'expert (np.uint8, celles de l'arène en RAM) ou None (lues alors sur le SSD). Aucun calcul ne doit
        être en cours (l'appelant est entre deux jetons ; F.ecrire_tenseur attend de toute façon). Rend le nombre
        d'échanges."""
        if self.arene is None or not self.occupants:
            return 0
        propositions = self.echanges_proposes(score, maximum, seuil)
        if not propositions:
            return 0
        F = self.F
        F.synchroniser()
        touchees = set()
        for _, l, p, c in propositions:
            mats = octets_expert(l, c) if octets_expert is not None else None
            if mats is None:
                mats = self._lire_expert(l, c)
            for mat, debut, brut in zip(self.matrices[l], self.regions[l], mats):
                F.ecrire(self.arene, debut + p * mat.octets, brut)
                self.octets_echanges += mat.octets
            occ = self.occupants[l]
            v = int(occ[p])
            occ[p] = c
            sur = self.sur_carte[l]
            sur[v], sur[c] = False, True
            table, masque, _ = self._tables[l]
            table[c, 0] = p
            masque[v, 0], masque[c, 0] = 0.0, 1.0
            self.echanges += 1
            touchees.add(l)
        for l in touchees:
            table, masque, cpu = self._tables[l]
            sur = self.sur_carte[l]
            if sur[self.factice[l]]:                    # le factice est entré sur la carte : le mieux noté des autres
                hors = np.flatnonzero(~sur)
                self.factice[l] = int(hors[np.argmax(score[l, hors])]) if hors.size else 0
            cpu[:, 0] = np.arange(self.nombre, dtype=np.int32)
            cpu[sur, 0] = self.factice[l]
            F.ecrire_tenseur(self.table_carte[l], table)
            F.ecrire_tenseur(self.masque_carte[l], masque)
            F.ecrire_tenseur(self.table_cpu[l], cpu)
            self.choisis[l] = np.sort(self.occupants[l])
        return len(propositions)

    def _lire_expert(self, l: int, e: int) -> list:
        """Les trois matrices de l'expert e de la couche l, lues sur le SSD (lecture directe)."""
        from ..es.lecteur import Lecteur
        sortie = []
        for mat in self.matrices[l]:
            lec = self._lecteurs.get(mat.fichier)
            if lec is None:
                lec = self._lecteurs[mat.fichier] = Lecteur(mat.fichier, sans_cache=True)
            tampon = np.empty(mat.octets, np.uint8)
            lec.lire(mat.debut + e * mat.octets, mat.octets, tampon)
            sortie.append(tampon)
        return sortie

    def fermer(self) -> None:
        self.poids_carte, self.table_carte, self.masque_carte, self.table_cpu = {}, {}, {}, {}
        self.poids_cpu = {}
        self.arene = self.relais = None
        for lec in self._lecteurs.values():
            lec.fermer()
        self._lecteurs = {}


def _code(nom_type: str) -> int:
    from ..calcul.ggml.graphe import CODES_GGUF
    return CODES_GGUF[nom_type]


class _Rappel:
    """Rappel hôte d'une couche (F.rappel_hote) : ExpertsRam.servir. F-ggml n'en garde qu'une référence faible ;
    ExpertsRam les tient."""

    __slots__ = ("ram", "l", "erreur", "__weakref__")

    def __init__(self, ram: "ExpertsRam", l: int):
        self.ram, self.l, self.erreur = weakref.ref(ram), int(l), None

    def __call__(self, sortie, ids, pred=None):
        ram = self.ram()
        if ram is None:
            raise RuntimeError("experts en RAM déjà fermés")
        ram.servir(self.l, sortie, ids, pred)


class ExpertsRam:
    """Experts hors de la carte pendant la génération (un jeton ; voir l'en-tête du module). cache : ExpertsSSD (arène
    en RAM) ou None (mode « fichier » : les rappels comptent l'usage et rendent des numéros d'experts, que ggml lit
    dans le fichier projeté). carte : l'ExpertsCarte, dont les rappels lisent sur_carte et factice.

    Le rappel de la couche l tourne dans le fil de calcul, quand les experts des couches précédentes sont calculés
    (leurs sorties sont les entrées de la couche l) : il désépingle tout, épingle les experts de la couche l (lus en
    urgence s'ils manquent), lance la lecture d'avance de la couche l + 1, attend ses lectures, et écrit les places."""

    def __init__(self, F, gguf, couches: Sequence[int], budget: int, carte: ExpertsCarte, profil=None,
                 anticipes: int = ANTICIPES, journal=print, min_places: int | None = None):
        self.F = F
        self.couches = list(couches)
        self.premiere = min(self.couches)
        self.carte = carte
        self.nombre = carte.nombre
        self.anticipes = max(0, int(anticipes))
        self.erreur: BaseException | None = None
        self.usage = np.zeros((max(self.couches) + 1, self.nombre))     # demandes récentes par jeton (moyenne mobile)
        self._oubli = 0.5 ** (1.0 / DEMI_VIE_USAGE)
        self.jetons = 0
        self.attente_s = 0.0                    # temps passé dans les rappels (lectures attendues comprises)
        self.rappels = {l: _Rappel(self, l) for l in self.couches}
        self.cache = None
        # jamais plus que tous les experts (et leurs alignements) : utile pour les petits modèles
        tous = sum(mat.octets for l in self.couches for mat in carte.matrices[l]) * self.nombre
        budget = min(int(budget), tous + 3 * len(self.couches) * 16384)
        if budget > 0:
            from ..experts_ssd import MIN_PLACES, ExpertsSSD
            t0 = time.perf_counter()
            if min_places is None:
                min_places = MIN_PLACES if MIN_PLACES_RAM is None else MIN_PLACES_RAM
            self.cache = ExpertsSSD(F, gguf, self.couches, budget, fils=FILS_RAM, sans_cache=True, ou="cpu",
                                    min_places=min_places)
            n = 0
            if profil is not None and np.shape(profil) == (len(self.usage), self.nombre):
                usage = np.array(profil, dtype=np.float64)
                for l, sur in carte.sur_carte.items():
                    usage[l, sur] = 0.0                 # déjà sur la carte : jamais demandés ici
                n = self.cache.prechauffer(usage)
            journal(f"experts en RAM : arène de {self.cache.octets_arene / GIO:.2f} Gio, "
                    f"{sum(c.places for c in self.cache.classes)} places, {n} experts lus en "
                    f"{time.perf_counter() - t0:.1f} s")

    def accepte(self, T: int, k: int) -> bool:
        """Une passe de T jetons peut-elle prendre ce chemin ? Un jeton toujours ; un prompt court seulement avec
        l'arène en RAM (sauf LUMEN_GGML_PROMPT_RAM=0), si ses T × k choix (et les lectures d'avance en vol) tiennent
        dans la plus petite classe."""
        if T == 1:
            return True
        c = self.cache
        if c is None or os.environ.get(VAR_PROMPT_RAM, "").strip() == "0":
            return False
        return T * k + c.max_anticipes <= min(cl.places for cl in c.classes)

    def poids(self, l: int) -> tuple:
        """Les poids que lit le produit des experts du processeur (ids : ce que rend le rappel de la couche l)."""
        return self.cache.poids(l) if self.cache is not None else self.carte.poids_cpu[l]

    def servir(self, l: int, sortie: np.ndarray, ids: np.ndarray, pred: np.ndarray | None) -> None:
        """Le rappel de la couche l (voir la classe) ; sortie (T, k) : places dans l'arène en RAM (ou numéros d'experts
        en mode fichier) ; un choix rangé sur la carte (poids nul côté processeur) prend la place d'un autre choix de sa
        ligne, sinon celle de l'expert factice de la couche."""
        t0 = time.perf_counter()
        try:
            plats = ids.reshape(-1)
            T = ids.shape[0]
            if l == self.premiere:
                self.usage *= self._oubli ** T
                self.jetons += T == 1
            np.add.at(self.usage[l], plats, 1.0 - self._oubli)
            sur = self.carte.sur_carte.get(l)
            choix = plats.tolist()
            hors = choix if sur is None else [e for e in choix if not sur[e]]
            if not hors:
                hors = [self.carte.factice.get(l, choix[0])]
            demandes = list(dict.fromkeys(hors))
            out = sortie.reshape(-1)
            c = self.cache
            if c is None:
                place_de = {e: e for e in demandes}
            else:
                c.liberer()                             # les couches précédentes sont calculées (voir la classe)
                chauds = None if T == 1 else ids[-ADOPTES_PROMPT:]
                d = c.demander(l, demandes, chauds)
                if pred is not None and self.anticipes and l + 1 in self.rappels:
                    s1 = self.carte.sur_carte.get(l + 1)
                    if T == 1:
                        cand, n = pred.reshape(-1).tolist(), self.anticipes
                    else:                               # prompt court : les plus fréquents parmi les k premiers
                        v, nb = np.unique(pred[:, :ids.shape[1]], return_counts=True)
                        cand, n = v[np.argsort(-nb, kind="stable")].tolist(), c.max_anticipes
                    cand = [e for e in cand if s1 is None or not s1[e]]
                    if cand:
                        c.anticiper(l + 1, cand, n)
                place_de = dict(zip(demandes, d.attendre().tolist()))
            defaut = place_de[demandes[0]]
            for i, e in enumerate(choix):
                out[i] = place_de.get(e, defaut)
        except BaseException as e:
            if self.erreur is None:
                self.erreur = e
            raise
        finally:
            self.attente_s += time.perf_counter() - t0

    def octets_expert(self, l: int, e: int) -> list | None:
        """Les trois matrices de l'expert (vues NumPy dans l'arène en RAM, sans copie), s'il y est tout entier ; sinon
        None. Entre deux jetons seulement (aucun rappel en cours)."""
        c = self.cache
        if c is None or c._vue is None or not c.en_memoire(l, e):
            return None
        cl = c.classe(l)
        ent = cl.lru.get((l, e)) or cl.anticipes.get((l, e))
        return [c._vue[r + ent.place * o: r + (ent.place + 1) * o] for r, o in zip(cl.regions, cl.octets)]

    def verifier(self) -> None:
        """Après un calcul qui a appelé les rappels : lève l'erreur d'un rappel (sa sortie était fausse)."""
        e = self.erreur
        if e is not None:
            self.erreur = None
            raise RuntimeError(f"experts en RAM : {e}") from e

    def redimensionner(self, budget: int) -> dict:
        """Nouvelle taille de l'arène en RAM (aucun graphe ne doit plus la lire : l'appelant a libéré ses graphes
        rejoués) ; les plus récemment utilisés y sont relus."""
        if self.cache is None:
            return {}
        return self.cache.redimensionner(budget)

    def stats(self) -> dict:
        s = {"jetons": self.jetons, "rappels_s": round(self.attente_s, 3), "anticipes_par_couche": self.anticipes}
        if self.cache is None:
            return dict(s, mode="fichier projeté")
        c = self.cache.stats()
        return dict(s, mode="arène en RAM", octets_arene=c["octets_arene"], places=c["places"], trouves=c["trouves"],
                    lus=c["lus"], taux=round(c["taux"], 4), octets_lus=c["octets_lus"], attente_ssd_s=c["attente_s"],
                    anticipes_lus=c["anticipes_lus"], anticipes_utiles=c["anticipes_utiles"],
                    anticipes_annules=c["anticipes_annules"], anticipes_perdus=c["anticipes_perdus"])

    def remettre_compteurs(self) -> None:
        self.attente_s = 0.0
        if self.cache is not None:
            self.cache.remettre_compteurs()

    def fermer(self) -> None:
        self.rappels = {}
        if self.cache is not None:
            self.cache.fermer()
            self.cache = None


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
        self.ram: ExpertsRam | None = None
        self.adaptative = False
        self.table: TableNgram | None = None
        self.budget_experts_gio = 0.0
        self.budget_ram_gio = 0.0
        self._jetons_generes = 0
        self._profil_jeton = None
        self._par_couche = False                 # pendant _passe_par_couche : pas de rappel hôte (fichier projeté)
        self._relais = None                      # (couche, poids du relais) pendant un long prompt
        self.directs = False                     # experts : ExpertsDirects (tout sur la carte) au lieu d'ExpertsCarte
        self._carte_pleine = False               # trois étages : dit une fois
        self.etages = False                      # … et ils ne tiennent pas en mémoire : ExpertsEtages (carte, RAM, SSD)
        self._choix: list | None = None          # experts directs : choix du routeur de la passe, pour l'usage
        self._rangs: dict = {}                   # (T, k) → rangs 0 … T·k − 1 sur la carte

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
        self.hc_sortie = {c: F.poids(gguf, f"output_hc_{c}.weight") for c in ("down", "up")}
        entree = getattr(F, "entree_carte", F.entree)
        self.couches = []
        for l in range(d.couches):
            b, gdn = f"blk.{l}.", d.est_gdn(l)
            p, joints = {}, set()
            for groupe in JOINTS if getattr(F, "poids_joints", None) is not None else ():
                noms = [f"{b}{c}.weight" for c in groupe]
                if any(f"{c}.weight" in _DENSES and gguf.tenseurs[nom].nom_type != "F32"
                       for c, nom in zip(groupe, noms) if nom in gguf.tenseurs):
                    continue                                             # (poids à décoder en f32 : routeur)
                w = F.poids_joints(gguf, noms)
                if w is not None:
                    p[groupe] = w, [int(np.prod(gguf.tenseurs[nom].dims[1:])) for nom in noms]
                    joints.update(noms)
            for nom in gguf.tenseurs:
                if not nom.startswith(b) or any(f".{e}." in nom for e in _EXPERTS):
                    continue
                cle = nom[len(b):]
                if cle == "ple_conv1d.weight" or nom in joints:
                    continue
                p[_court(cle)] = F.poids(gguf, nom, dense=cle in _DENSES)
            for cle in ("hc_attn_norm", "hc_ffn_norm", "ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                if cle in p:
                    p[cle] = F.reshape(p[cle], (self.hc, d.plongement))
            if gdn != (f"{b}attn_qkv.weight" in gguf.tenseurs):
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
        profil = self._profil()
        directs = self._experts_directs(gguf, profil)
        self.directs = directs is not None
        self.etages = isinstance(directs, ExpertsEtages)
        self.experts = directs or ExpertsCarte(F, gguf, range(d.couches), self._budget_experts(), profil, self.journal)
        self.budget_experts_gio = round(self.experts.octets_arene / GIO, 2)
        self._profil_jeton = None                    # profil en demandes par jeton (score de l'arène adaptative)
        if profil is not None and np.shape(profil) == (d.couches, self.experts.nombre):
            p = np.asarray(profil, dtype=np.float64)
            self._profil_jeton = p / np.maximum(p.sum(axis=1, keepdims=True), 1.0) * self.k
        self.ram = None
        if self.directs:
            self.budget_ram_gio = round(directs.besoin() / GIO, 2)
            self.adaptative = os.environ.get(VAR_ADAPTATIVE, "").strip().lower() not in ("0", "non", "faux", "false", "no")
            self._usage = np.zeros((d.couches, directs.nombre))     # demandes récentes, qui s'oublient
            self._jetons_usage = 0.0                                # et sur combien de jetons
        elif getattr(F, "rappel_hote", None) is not None and str(getattr(F, "nom", "")).startswith("ggml"):
            budget = self._budget_ram()
            self.adaptative = (self.experts.arene is not None and os.environ.get(VAR_ADAPTATIVE, "").strip().lower()
                               not in ("0", "non", "faux", "false", "no"))
            if budget > 0 or self.adaptative:
                try:
                    self.ram = ExpertsRam(F, gguf, range(d.couches), budget, self.experts, profil,
                                          self._anticipes(), self.journal)
                except MemoryError as e:
                    self.journal(f"experts en RAM : {e} ; fichier projeté")
                    self.ram = ExpertsRam(F, gguf, range(d.couches), 0, self.experts, None, 0, self.journal)
            if self.ram is not None and self.ram.cache is not None:
                self.budget_ram_gio = round(self.ram.cache.octets_arene / GIO, 2)
            self.experts.etage_ram = self.ram
        self.prechargeur = None if self.directs else Prechargeur(self.experts.matrices, self.experts.nombre)
        if self.etages:
            brut = w = p = None                      # les dernières vues du fichier
            self._lacher_fichiers(gguf)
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

    def _experts_directs(self, gguf, profil) -> ExpertsDirects | None:
        """Les experts calculés tout entiers par la carte (experts_directs.py), si elle est là, si ses fonctions y sont
        (F-ggml) et si toute la RAM qu'il faut est disponible ; None : ExpertsCarte et ExpertsRam, comme avant."""
        F = self.F
        if (not getattr(F, "sur_carte", False) or getattr(F, "lire_fiches", None) is None
                or self.plan.memoire == "econome"
                or os.environ.get(VAR_DIRECTS, "").strip().lower() in ("0", "non", "faux", "false", "no")):
            return None
        score = None if profil is None or np.shape(profil) != (self.dim.couches, self._nombre_experts(gguf)) else profil
        from ..placement import _ram, _systeme
        totale, _, disponible = _ram(_systeme())
        permis, budget = min(disponible - MARGE_DIRECTS * GIO, PART_DIRECTS * totale), self._budget_experts()
        caches = max(0, int(COPIES_CACHE * self._octets_caches(self.capacite_max) - CACHE_COMPRIS * GIO))
        if os.environ.get(VAR_EXPERTS, "").strip():             # arène imposée : telle quelle
            caches = 0
        # Moins de place aux caches (donc plus d'experts sur la carte, et moins de RAM épinglée) si la RAM manque ou si le
        # système la refuse : un autre programme de la carte peut en tenir une part, parfois pour un instant seulement.
        # Jamais moins que les caches d'UNE conversation pleine (plancher) : sans eux, le cache qui grandit au-delà de
        # CACHE_COMPRIS part en RAM, ses calculs avec, et la génération y reste jusqu'au chargement suivant (Qwen4
        # 35B-A3B, RTX 5080, 15/12/2026 : 80 jetons/s, puis 36 dès une réponse de 6 800 jetons, même dans une conversation
        # neuve). Si la RAM manque encore : les trois étages (SSD), avec toute la place des caches.
        plancher = min(caches, max(0, int(self._octets_caches(self.capacite_max) - CACHE_COMPRIS * GIO)))
        reserves, raison, refuse = sorted({caches, plancher}, reverse=True), "", False
        for reserve in reserves + [None]:
            if reserve is None:
                if not refuse:
                    break
                time.sleep(PAUSE_DIRECTS)
                reserve = plancher
            directs = ExpertsDirects(F, gguf, range(self.dim.couches), budget - reserve, score, self.journal)
            besoin = directs.besoin()
            if besoin > permis or directs.octets_relais >= budget - reserve:
                raison = f"{besoin / GIO:.1f} Gio de RAM à réserver pour {max(0, permis) / GIO:.1f} permis"
                continue
            try:
                directs.charger()
                if reserve < caches:
                    self.journal(f"caches de conversation : {(reserve + CACHE_COMPRIS * GIO) / GIO:.2f} Gio sur la carte "
                                 f"au lieu de {(caches + CACHE_COMPRIS * GIO) / GIO:.2f} (RAM limitée)")
                return directs
            except MemoryError as e:
                raison, refuse = f"{besoin / GIO:.1f} Gio demandés, {e}", True
                self.journal(f"experts lus par la carte : {raison}")
        etages, pourquoi = self._experts_etages(gguf, score, budget - reserves[0], disponible, totale)
        if etages is None:
            self.journal(f"experts lus par la carte : impossible ({raison} ; avec le SSD : {pourquoi}) ; experts partagés "
                         f"avec le processeur")
        return etages

    def _experts_etages(self, gguf, score, budget: int, disponible: int, totale: int) -> tuple:
        """Les experts sur trois étages, carte, RAM épinglée et SSD (experts_etages.py) : (ExpertsEtages, "") ou (None,
        raison). Si le système refuse la RAM épinglée, deux essais avec moins."""
        if (os.environ.get(VAR_ETAGES, "").strip().lower() in ("0", "non", "faux", "false", "no")
                or not rejeu_ggml_permis() or getattr(self.F, "arret", None) is None):
            return None, "désactivé"
        permis, raison = min(disponible - MARGE_ETAGES * GIO, PART_ETAGES * totale), ""
        for essai, part in enumerate((1.0, 0.85, 0.7)):
            budget_ram = int(permis * part)
            if budget_ram < MIN_ETAGES * GIO:
                return None, raison or f"{max(0, permis) / GIO:.1f} Gio de RAM permis, {MIN_ETAGES:.0f} au moins"
            etages = ExpertsEtages(self.F, gguf, range(self.dim.couches), budget, budget_ram, self.k, score, self.journal)
            if etages.octets_relais >= budget or not etages.suffisant:
                return None, "pas assez de mémoire sur la carte"
            try:
                etages.charger()
                return etages, ""
            except MemoryError as e:
                raison = f"{etages.besoin() / GIO:.1f} Gio demandés, {e}"
                self.journal(f"experts lus par la carte et le SSD : {raison}")
                time.sleep(PAUSE_DIRECTS if essai else 0.0)
        return None, raison

    def _lacher_fichiers(self, gguf) -> None:
        """Trois étages : les fichiers des experts, lus en direct à chaque jeton, ne restent pas projetés en mémoire (sous
        Windows, un expert prend sinon 0,75 ms au lieu de 0,46 : Gguf.lacher). La table des mots, si elle y est lue,
        passe en RAM ; la table n-gram reste projetée, c'est un autre fichier pour Flash-Next."""
        if getattr(self.emb, "projection", False):
            t = gguf.tenseurs["token_embd.weight"]
            liee = self.sortie is self.emb
            self.emb = self.F.poids_octets(np.frombuffer(gguf.octets("token_embd.weight"), np.uint8).copy(), t.nom_type,
                                           tuple(reversed(t.dims)), nom="token_embd.weight")
            self.sortie = self.emb if liee else self.sortie
        table = gguf.tenseurs[TABLE_PLE].fichier if self.table is not None else None
        for fichier in {mat.fichier for mats in self.experts.matrices.values() for mat in mats}:
            if fichier == table or not gguf.lacher(fichier):
                self.journal(f"{os.path.basename(fichier)} reste projeté en mémoire : experts lus moins vite sur le SSD")

    def _octets_caches(self, positions: int) -> int:
        """Octets des caches (K, V, clés de l'indexeur) d'une conversation de `positions` jetons (voir _reserver)."""
        d, par_valeur = self.dim, {"f32": 4.0, "f16": 2.0, "q8_0": 34 / 32}[self.plan.type_kv]
        ligne = d.tetes_kv * (d.dim_tete + d.dim_valeur) * par_valeur + 4 * self.dim_idx * (1 + 1 / BLOC)
        return int(positions * ligne * sum(not d.est_gdn(l) for l in range(d.couches)))

    @staticmethod
    def _nombre_experts(gguf) -> int:
        return int(gguf.tenseurs["blk.0.ffn_gate_exps.weight"].dims[2])

    def _anticipes(self) -> int:
        env = os.environ.get(VAR_ANTICIPES, "").strip()
        try:
            return max(0, int(env)) if env else ANTICIPES
        except ValueError:
            return ANTICIPES

    def _budget_ram(self) -> int:
        """Octets de l'arène des experts en RAM (voir MARGE_RAM, PART_RAM, PART_ECONOME, VAR_RAM ; 0 : aucune)."""
        env = os.environ.get(VAR_RAM, "").strip().replace(",", ".")
        if env:
            try:
                return max(0, int(float(env) * GIO))
            except ValueError:
                pass
        from ..placement import _ram, _systeme
        totale, _, disponible = _ram(_systeme())
        budget = min(disponible - MARGE_RAM * GIO, PART_RAM * totale)
        if self.plan.memoire == "econome":
            budget *= PART_ECONOME
        return int(budget) if budget >= MIN_RAM * GIO else 0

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
        self._choix, self._rangs = None, {}
        if self.experts is not None:
            self.experts.fermer()
            self.experts = None
        if self.ram is not None:
            self.ram.fermer()
            self.ram = None
        if getattr(self, "prechargeur", None) is not None:
            self.prechargeur.fermer()
            self.prechargeur = None
        if self.table is not None:
            self.table.fermer()
        self._fixes, self._fixes_extra, self._proprio = None, None, None
        self.couches, self.emb, self.sortie = [], None, None

    def changer_memoire(self, memoire: str) -> dict:
        """Instantanés de conversation (4 ou 2) et taille de l'arène en RAM (sauf LUMEN_GGML_EXPERTS_RAM) ; l'arène de
        la carte garde sa taille jusqu'au prochain chargement. Experts directs : leur RAM épinglée ne change pas à
        chaud ; « applique » : false le dit à Lumen, qui redémarre alors le moteur dans le nouveau mode."""
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"mémoire « {memoire} » inconnue (rapide, econome)")
        ancien = self.plan.memoire
        self.plan.memoire = memoire
        self.instantanes = 2 if memoire == "econome" else 4
        sortie = {"memoire": memoire, "pris_en_compte": True, "budget_experts_gio": self.budget_experts_gio}
        if self.directs and memoire != ancien:
            sortie.update(pris_en_compte=False, applique=False)
        ram = self.ram
        if ram is not None and ram.cache is not None and memoire != ancien and not os.environ.get(VAR_RAM, "").strip():
            budget = max(self._budget_ram(), int(MIN_RAM * GIO))
            # les graphes rejoués gardent l'ancienne arène vivante (poids) : rendus d'abord
            liberer = getattr(getattr(self, "_etape_rejouee", None), "liberer", None)
            if callable(liberer):
                liberer()
            sortie["ram"] = ram.redimensionner(budget)
            self.budget_ram_gio = round(ram.cache.octets_arene / GIO, 2)
        sortie["budget_ram_gio"] = self.budget_ram_gio
        return sortie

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

    def copier_etat(self, etat: EtatCouches) -> EtatCouches:
        """Trois étages : la carte n'a de place que pour la conversation en cours (elle doit y être tout entière, voir
        _monter). Une copie va donc toujours en RAM ; avancer la remonte sur la carte si elle reprend du service."""
        if not self.etages:
            return super().copier_etat(etat)
        F, n = self.F, etat.longueur

        def copie(k, v):
            return None if v is None else self._copie_utile(k, v, n, "ram")

        neuf = EtatCouches(F, [{k: copie(k, v) for k, v in c.items()} for c in etat.couches], n, list(etat.ids),
                           {k: copie(k, v) if k == "ple_hist" else copy.deepcopy(v) for k, v in etat.extra.items()})
        F.calculer_async(*self._tenseurs(neuf))                          # dans l'ordre : avant les jetons qui suivent
        return neuf

    def _copie_utile(self, k: str, v, longueur: int, ou: str):
        """Copie d'un tenseur d'état ; d'un cache, seulement les paliers que `longueur` positions occupent."""
        F = self.F
        if k in ("K", "V", "kb", "Kb"):
            n = min(F.forme(v)[0], _haut(max(1, longueur), self.pas) // (BLOC if k == "Kb" else 1))
            v = F.vue(v, 0, 0, n) if n < F.forme(v)[0] else v
        return F.copier(v, ou)

    def _ceder_fixes(self, etat: EtatCouches) -> None:
        """La conversation dont les états sont dans la mémoire fixe, si ce n'est pas `etat` et si elle sert encore
        (instantané), en reçoit une copie à elle."""
        ancien = self._proprio() if self._proprio is not None else None
        if ancien is None or ancien is etat:
            return
        F, copies = self.F, []
        for c, f in list(zip(ancien.couches, self._fixes)) + [(ancien.extra, self._fixes_extra)]:
            for k, v in list(c.items()):
                if k not in _HORS_TENSEURS and v is not None and v is f.get(k):
                    c[k] = self._copie_utile(k, v, ancien.longueur, "ram") if self.etages else F.copier(v)
                    copies.append(c[k])
        if copies:
            F.calculer_async(*copies)
        self._proprio = None

    def _monter(self, etat: EtatCouches) -> bool:
        """Trois étages : les états de cette conversation, tous sur la carte (la génération s'arrête à chaque couche, et un
        graphe à cheval sur la RAM ne le peut pas). Au besoin, la mémoire fixe de la conversation d'avant est rendue."""
        F, etats = self.F, self._tenseurs(etat)
        if F.monter_sur_carte(etats):
            return True
        if self._fixes is not None and (self._proprio is None or self._proprio() is not etat):
            self._ceder_fixes(etat)
            F.m.synchroniser()
            self._fixes = self._fixes_extra = self._proprio = None
        liberer = getattr(self._etape_rejouee, "liberer", None)
        if callable(liberer):
            liberer()                                                    # leurs tampons de calcul, et les états qu'ils lisent
        F.m.reserve_carte.vider()
        if F.monter_sur_carte(etats):
            return True
        if not self._carte_pleine:
            self._carte_pleine = True
            self.journal(f"carte pleine : conversation de {etat.longueur} jetons en partie en RAM, génération plus lente")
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
        self._ceder_fixes(etat)
        for c, f in list(zip(etat.couches, self._fixes)) + [(etat.extra, self._fixes_extra)]:
            for k, v in list(c.items()):
                if k in _HORS_TENSEURS or v is None:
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

    def _lins(self, x, p: dict, *cles) -> list:
        """[F.lin(x, p[c]) pour c dans cles], par un seul produit quand ces matrices sont jointes (JOINTS)."""
        F = self.F
        if cles not in p:
            return [F.lin(x, p[c]) for c in cles]
        (w, tailles), a, sorties = p[cles], 0, []
        y, ranger = F.lin(x, w), F.noyau("ranger", F.contigu)
        for n in tailles:
            sorties.append(ranger(F.vue(y, 1, a, a + n)))
            a += n
        return sorties

    def _routeur(self, x, p: dict) -> tuple:
        """(logits du routeur (T, experts), porte de l'expert partagé (T, 1) avant σ)."""
        F = self.F
        cles = ("ffn_gate_inp", "ffn_gate_inp_shexp")
        if cles in p:
            return tuple(self._lins(x, p, *cles))
        return (F.lin(x, p[cles[0]]),                                   # (poids f32 exacts)
                F.reshape(F.sum(F.mul(x, p[cles[1]])), (F.forme(x)[0], 1)))

    def _melange(self, R, norme, p: dict, down, up, inject=None):
        """Lecture des HC flux (blocs/hyper.py hc_mix) : (xin (T, D), porte d'écriture (T, HC) avant σ, ou None)."""
        F, d, hc = self.F, self.dim, self.hc
        T = F.forme(R)[0]
        X = F.rms_norm(R, norme, eps=EPS_HC)
        x = F.reshape(X, (T, hc * d.plongement))
        bas, porte = self._lins(x, p, down, inject) if inject is not None else (F.lin(x, p[down]), None)
        lo = F.silu(F.scale(bas, 1.0 / hc))
        xin = F.noyau("hc_lire", hc_lire_generique)(F, F.reshape(F.lin(lo, p[up]), (T, hc, d.plongement)), X)
        return xin, porte

    def _combiner(self, R, inj, y):
        """R_c ← R_c + 2σ(inj_c / HC) · y."""
        return self.F.noyau("hc_ecrire", hc_ecrire_generique)(self.F, R, inj, y)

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
        qkv, z, a, b = self._lins(xin, p, "attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta")
        y, conv, S = coeur(F, qkv, z, a, b, conv, S, p, dim=self.dim, appariement=self.appariement,
                           porte=self.porte_gdn)
        return F.lin(y, p["ssm_out"]), conv, S

    def _rope_indexeur(self, u, positions, pos: dict):
        """RoPE de l'indexeur (requêtes ou clés de blocs, (n, têtes, 128)) : « neox » aux positions 1D (n,) d'une passe
        sans jeton d'image, M-RoPE entrelacée aux positions (4, n) sinon (pos["mrope"] ; voir l'en-tête)."""
        d = self.dim
        if pos.get("mrope"):
            return self.F.rope(u, positions, dims=d.dims_rope, mode=qwen35.MODE_ROPE, base=d.base_rope,
                               sections=d.sections)
        return self.F.rope(u, positions, dims=d.dims_rope, mode="neox", base=d.base_rope)

    def _qsa(self, l: int, xin, p: dict, c: dict, pos: dict, Tk: int | None):
        """Couche QSA : caches écrits (set_rows, sur place), clés des blocs touchés recalculées, attention dense ou
        clairsemée (indexeur). Tk : clés lues (None : toute la capacité, graphe rejoué). Rend la sortie (T, D)."""
        F, d = self.F, self.dim
        T = F.forme(xin)[0]
        H, Hkv, D, Dv = d.tetes, d.tetes_kv, d.dim_tete, d.dim_valeur
        qg, k, v = self._lins(xin, p, "attn_q", "attn_k", "attn_v")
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
        cles = self._rope_indexeur(F.reshape(cles, (nbk, 1, self.dim_idx)), pos_blocs, pos)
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
        qi = self._rope_indexeur(F.rms_norm(qi, p["indexer.q_norm"], eps=d.eps),
                                 pos["rope"] if pos.get("mrope") else pos["idx"], pos)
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
        choix, porte = self._routeur(x, p)
        ids, w = F.noyau("routeur_softmax", routeur_generique)(F, choix, k)
        ex = self.experts
        relais = getattr(self, "_relais", None)
        if self.etages:
            if relais is None:                                          # génération : arrêt, places, fiches
                y = F.moe(x, ex.poids(l, ids, w), self._rangs_fiches(T, k), w)
            else:                                                       # prompt : les experts demandés, au relais
                F.calculer(x, ids, w)
                demandes = F.vers_numpy(ids)
                self._choix.append((l, demandes))
                poids, rangs = ex.relais_choisis(demandes)
                y = F.moe(x, poids, F.entree(rangs), w)
            return self._avec_partage(x, p, y, porte)
        if self.directs:
            if self._choix is not None:
                self._choix.append((l, ids))
            if relais is not None and relais[0] == l:
                y = F.moe(x, relais[1], ids, w)
            else:                                                       # fiches recopiées, puis calculées par la carte
                y = F.moe(x, ex.poids(l, F.reshape(ids, (T * k,))), self._rangs_fiches(T, k), w)
            return self._avec_partage(x, p, y, porte)
        cpu = ex.poids_cpu[l]
        ram = self.ram
        if ram is not None and (self._par_couche or not ram.accepte(T, k)):
            ram = None
        if relais is not None and relais[0] == l:                       # long prompt : toute la couche sur la carte
            y = F.moe(x, relais[1], ids, w)
        elif ram is not None:                                           # génération : rappel hôte (ExpertsRam)
            entrees = [ids]
            if ram.anticipes and ram.cache is not None and l + 1 < len(self.couches):
                suivant, _ = self._routeur(x, self.couches[l + 1].p)    # routeur de l + 1 sur l'entrée de l
                entrees.append(F.top_k(suivant, min(CANDIDATS_ANTICIPES, ex.nombre)))
            places = F.rappel_hote(ram.rappels[l], entrees, (T, k), "i32")
            if l in ex.poids_carte:
                plat = F.reshape(ids, (T * k,))
                pc = F.reshape(F.get_rows(ex.table_carte[l], plat), (T, k))
                wc = F.mul(w, F.reshape(F.get_rows(ex.masque_carte[l], plat), (T, k)))
                y = F.moe(x, ex.poids_carte[l], pc, wc)
                y = F.add(y, F.moe(x, ram.poids(l), places, F.sub(w, wc)))
            else:
                y = F.moe(x, ram.poids(l), places, w)
        elif l in ex.poids_carte:
            plat = F.reshape(ids, (T * k,))
            pc = F.reshape(F.get_rows(ex.table_carte[l], plat), (T, k))
            wc = F.mul(w, F.reshape(F.get_rows(ex.masque_carte[l], plat), (T, k)))
            pp = F.reshape(F.get_rows(ex.table_cpu[l], plat), (T, k))
            y = F.moe(x, ex.poids_carte[l], pc, wc)                      # d'abord la carte (elle calcule pendant que
            y = F.add(y, F.moe(x, cpu, pp, F.sub(w, wc)))                # le processeur fait sa part)
        else:
            y = F.moe(x, cpu, ids, w)
        return self._avec_partage(x, p, y, porte)

    def _rangs_fiches(self, T: int, k: int):
        r = self._rangs.get((T, k))
        if r is None:
            r = self._rangs[(T, k)] = self.F.entree_carte(np.arange(T * k, dtype=np.int32).reshape(T, k))
        return r

    def _avec_partage(self, x, p: dict, y, porte):
        """y (experts routés) + l'expert partagé sous sa porte (T, 1)."""
        F = self.F
        f = F.swiglu(F.lin(x, p["ffn_gate_shexp"]), F.lin(x, p["ffn_up_shexp"]))
        return F.add(y, F.mul(F.lin(f, p["ffn_down_shexp"]), F.sigmoid(porte)))

    def _couche(self, l: int, R, c: dict, pos: dict, e, hist, Tk, sur_place: bool):
        """Une couche (voir l'en-tête du module). Rend (R, hist) ; met à jour c (états GDN : sur place dans un graphe
        rejoué, sinon de nouveaux tenseurs ; caches : set_rows)."""
        couche = self.couches[l]
        p = couche.p
        if l in self.couches_ple:
            R, hist_n = self._ple(R, p, e, hist)
            hist = self._ecrire_sur_place(hist, hist_n) if sur_place else hist_n
        xin, inj = self._melange(R, p["hc_attn_norm"], p, "hc_attn_down", "hc_attn_up", "hc_attn_inject")
        if couche.gdn:
            y, conv, S = self._gdn4(xin, p, c["conv"], c["S"])
            if sur_place:
                c["conv"], c["S"] = self._ecrire_sur_place(c["conv"], conv), self._ecrire_sur_place(c["S"], S)
            else:
                c["conv"], c["S"] = conv, S
        else:
            y = self._qsa(l, xin, p, c, pos, Tk)
        R = self._combiner(R, inj, y)
        xin, inj = self._melange(R, p["hc_ffn_norm"], p, "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
        return self._combiner(R, inj, self._moe(l, xin, p)), hist

    def _tete(self, R):
        x, _ = self._melange(R, self.norme_hc_sortie, self.hc_sortie, "down", "up")
        return self.F.lin(x, self.sortie)

    def _plan_rope(self, etat: EtatCouches, T: int, images=None) -> tuple[np.ndarray | None, list]:
        """Images (voir l'en-tête) : positions (3, q + T) des jetons p0 − q … p0 + T − 1 de la passe (p0 =
        etat.longueur, q = p0 mod 4 : le début du bloc incomplet, gardé dans etat.extra[QUEUE_ROPE]) et segments
        d'image (qwen35.positions_images) ; met à jour etat.extra[DECALAGE] et [QUEUE_ROPE] pour la passe suivante.
        Texte seul depuis le début (ni image, ni décalage) : (None, []), rien n'est écrit."""
        decalage = etat.extra.get(DECALAGE)
        if not images and decalage is None:
            return None, []
        p0 = etat.longueur
        rope, morceaux, apres = qwen35.positions_images(images or [], p0, T, int(decalage or 0))
        q = p0 % BLOC
        queue = etat.extra.get(QUEUE_ROPE)
        if decalage is None or queue is None or len(queue) != q:     # première image : texte seul jusqu'ici
            avant = np.tile(np.arange(p0 - q, p0, dtype=np.int64), (3, 1)) + int(decalage or 0)
        else:
            avant = np.array(queue, dtype=np.int64).reshape(q, 3).T
        ext = np.concatenate([avant, rope[:3].astype(np.int64)], axis=1)
        reste = (p0 + T) % BLOC
        etat.extra[DECALAGE] = int(apres)
        etat.extra[QUEUE_ROPE] = tuple(tuple(int(v) for v in ext[:, j]) for j in range(ext.shape[1] - reste,
                                                                                         ext.shape[1]))
        return ext, morceaux

    def _positions(self, p0: int, T: int, ext: np.ndarray | None = None, base: int = 0) -> tuple[dict, bool]:
        """Tenseurs de positions d'une passe de T jetons à p0, et si l'indexeur trie déjà les blocs (clairsemé).
        ext : None (texte seul : position = place), ou les positions (3, n) des jetons base … base + n − 1 (_plan_rope),
        qui couvrent 4·(p0 // 4) … p0 + T − 1. Clés : lignes (places dans les caches), rope (4, T) de l'attention,
        idx (T,) de l'indexeur hors images, mrope (des jetons d'image : l'indexeur en M-RoPE), blocs (lignes des clés
        brutes, blocs touchés, positions de leur premier jeton : (n,) ou (4, n) si mrope), nc."""
        F = self.F
        r = np.arange(p0, p0 + T, dtype=np.int32)
        b0, b1 = p0 // BLOC, (p0 + T - 1) // BLOC
        blocs = np.arange(b0, b1 + 1, dtype=np.int32)
        nc = ((r + 1) // BLOC).astype(np.float32).reshape(T, 1)
        if ext is None:
            rope, idx, debuts, mrope = np.stack([r, r, r, np.zeros_like(r)]), r, blocs * BLOC, False
        else:
            t = ext[:, p0 - base : p0 + T - base]                       # (3, T) : (t, h, w) des jetons de la passe
            d = ext[:, blocs * BLOC - base]                             # (3, n) : ceux du premier jeton de chaque bloc
            mrope = not (_texte(t) and _texte(d))
            rope = np.concatenate([t, np.zeros((1, T), np.int64)])
            idx = t[0]
            debuts = np.concatenate([d, np.zeros((1, len(blocs)), np.int64)]) if mrope else d[0]
        pos = {"lignes": F.entree(r), "rope": F.entree(np.ascontiguousarray(rope, dtype=np.int32)),
               "idx": F.entree(np.ascontiguousarray(idx, dtype=np.int32)), "mrope": bool(mrope),
               "blocs": (F.entree(np.arange(BLOC * b0, BLOC * (b1 + 1), dtype=np.int32)), F.entree(blocs),
                         F.entree(np.ascontiguousarray(debuts, dtype=np.int32))),
               "nc": F.entree(nc)}
        return pos, (p0 + T) // BLOC > self.budget_blocs

    # ---------- calcul

    def _verifier_images(self, images) -> list[tuple]:
        """Les ImageEncodee du prompt vérifiées (qwen35.verifier_images), en (debut, plongements, gh, gw) triés."""
        if not self.vision:
            raise ValueError(f"{ARCH} : aucun projecteur de vision branché (vision.qwen35.Projecteur.brancher)")
        return qwen35.verifier_images(images, self.dim.plongement, ARCH)

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        images = self._verifier_images(images) if images else None
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : jeton hors du vocabulaire (0 … {self.vocabulaire - 1})")
        if etat.longueur + len(ids) > self.capacite_max:
            raise ValueError(f"qwen4exp : {etat.longueur + len(ids)} jetons, au-delà du contexte prévu "
                             f"({self.capacite_max})")
        if len(ids) == 1 and not tous_les_logits and not images and getattr(self, "rejouer", False):
            return self._un_jeton(ids[0], etat)
        if len(ids) == 1 and self.ram is not None:
            sortie = self._passe(ids, etat, tous_les_logits, True, images)
            self._apres_jeton()
            return sortie
        if (self.etages and len(ids) <= SEUIL_JETONS_ETAGES and not tous_les_logits and not images
                and getattr(self, "rejouer", False)):
            for i in ids:
                sortie = self._un_jeton(i, etat)
            return sortie
        if self.directs:
            par_couche, morceau = self.etages or len(ids) > SEUIL_RELAIS_DIRECTS, LOT_DIRECTS
            self._choix = []
        else:
            par_couche, morceau = len(ids) > SEUIL_COUCHE and getattr(self, "prechargeur", None) is not None, self.morceau
        pas = GROUPE_COUCHE if par_couche else morceau
        if self.etages:
            self._monter(etat)
        sorties = []
        for a in range(0, len(ids), pas):
            dernier = a + pas >= len(ids)
            passe = self._passe_par_couche if par_couche else self._passe
            logits = passe(ids[a:a + pas], etat, tous_les_logits, dernier, images)
            if logits is not None:
                sorties.append(logits)
        if self.directs:
            self._apres_prompt()
        if self.ram is not None:
            self.ram.verifier()
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties)

    def _passe_par_couche(self, ids: list[int], etat: EtatCouches, tous: bool, dernier: bool, images=None):
        """Long prompt, couche par couche (voir l'en-tête) : tous les jetons passent la couche l, par morceaux de
        MORCEAU dans l'ordre (états GDN, caches et historique de la PLE avancent d'un morceau au suivant), avant la
        couche l + 1 ; les experts de la couche l + 1 se lisent d'avance pendant ce temps. Mêmes logits que _passe."""
        F, d, hc = self.F, self.dim, self.hc
        T, p0 = len(ids), etat.longueur
        for couche, c in zip(self.couches, etat.couches):
            if not couche.gdn:
                self._reserver(c, p0, p0 + T)
        e = self._e_ple(ids, etat)
        ext, morceaux = self._plan_rope(etat, T, images)
        bornes = [(a, min(T, a + self.morceau)) for a in range(0, T, self.morceau)]
        positions = []
        for a, b in bornes:
            pos, clairseme = self._positions(p0 + a, b - a, ext, p0 - p0 % BLOC)
            pos["clairseme"] = clairseme
            positions.append(pos)
        x0 = F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32)))
        x0 = qwen35.inserer_plongements(F, x0, morceaux, T)                # images : leurs plongements
        R0 = F.repeat(F.reshape(x0, (T, 1, d.plongement)), hc, 1)
        R = [F.contigu(F.vue(R0, 0, a, b)) for a, b in bornes]
        hist = etat.extra.get("ple_hist")
        pre, ex = self.prechargeur, self.experts
        directs = self.directs
        relais = not directs and T >= SEUIL_RELAIS and ex is not None and ex.relais is not None
        hote = np.empty(ex.octets_hote_relais, np.uint8) if relais else None
        futurs = pre.lire_vers(0, hote, ex.relais_hote[0]) if relais else []
        if not relais and not directs:
            pre.lancer(0)
        try:
            self._par_couche = True
            for l, c in enumerate(etat.couches):
                if self.etages:                 # couche l : ses experts viendront au relais une fois choisis (_moe)
                    ex.ouvrir_relais(l)
                    self._relais = (l, None)
                elif directs:                   # couche l : recopiée par la carte, après les calculs déjà lancés
                    self._relais = (l, ex.charger_relais(l))
                elif relais:                    # couche l : de la RAM au relais de la carte ; couche l + 1 : lue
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
            self._par_couche = False
            for f in futurs:                    # plus rien n'écrit dans `hote` après ce point
                try:
                    f.result()
                except Exception:               # noqa: BLE001 (l'erreur d'origine, s'il y en a une, remonte déjà)
                    pass
            if pre is not None:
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

    def _passe(self, ids: list[int], etat: EtatCouches, tous: bool, dernier: bool, images=None):
        F, d, hc = self.F, self.dim, self.hc
        T, p0 = len(ids), etat.longueur
        n = p0 + T
        for couche, c in zip(self.couches, etat.couches):
            if not couche.gdn:
                self._reserver(c, p0, n)
        e = self._e_ple(ids, etat)
        ext, morceaux = self._plan_rope(etat, T, images)
        pos, clairseme = self._positions(p0, T, ext, p0 - p0 % BLOC)
        pos["clairseme"] = clairseme
        x0 = F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32)))
        x0 = qwen35.inserer_plongements(F, x0, morceaux, T)                # images : leurs plongements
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
        if self.etages and not self._monter(etat):
            # carte pleine : le graphe à arrêts veut tout sur la carte, la lecture couche par couche s'en passe
            self._choix = []
            sortie = self._passe_par_couche([i], etat, False, True)
            self._apres_prompt()
            return sortie
        e = self._e_ple([i], etat)
        ext, _ = self._plan_rope(etat, 1)                 # après une image : positions décalées (texte, neox)
        pos, clairseme = self._positions(p0, 1, ext, p0 - p0 % BLOC)
        cles = [("conv", "S") if couche.gdn else ("K", "V", "kb", "Kb") for couche in self.couches]
        etats = [c[a] for c, ab in zip(etat.couches, cles) for a in ab]
        logits, etats, hist, choix = self._etape_rejouee(F.entree(np.array([i], dtype=np.int32)), e, pos, etats,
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
        sortie = F.vers_numpy(logits)
        if self.etages:
            self._noter_usage(self.experts.finir_jeton()[:, None, :])
        elif choix is not None:
            self._noter_usage(F.vers_numpy(choix)[:, None, :])
        self._apres_jeton()
        return sortie

    def _noter_usage(self, choix: np.ndarray) -> None:
        """Experts directs : les choix (couches, T, k) du routeur entrent dans l'usage récent."""
        oubli = 0.5 ** (1.0 / DEMI_VIE_DIRECTS)
        T = choix.shape[1]
        poids = oubli ** np.arange(T - 1, -1, -1, dtype=np.float64)
        self._usage *= oubli ** T
        self._jetons_usage = self._jetons_usage * oubli ** T + float(poids.sum())
        np.add.at(self._usage, (np.arange(len(choix))[:, None, None], choix), poids[None, :, None])

    def _score_directs(self) -> np.ndarray:
        """Demandes attendues de chaque expert par jeton : l'usage récent, et le profil (à défaut, un usage égal) pour
        JETONS_PROFIL jetons."""
        a_priori = self.k / self.experts.nombre if self._profil_jeton is None else self._profil_jeton
        return (self._usage + JETONS_PROFIL * a_priori) / (self._jetons_usage + JETONS_PROFIL)

    def _apres_prompt(self) -> None:
        """Experts directs, après un prompt : son usage, et l'arène de la carte révisée d'un coup."""
        F, choix, self._choix = self.F, self._choix, None
        if not choix:
            return
        if not self.etages:
            F.calculer(*(i for _, i in choix))
        par_couche: list[list] = [[] for _ in self.couches]         # les morceaux d'une couche, dans l'ordre du prompt
        for l, i in choix:
            par_couche[l].append(i if self.etages else F.vers_numpy(i))
        choix = np.stack([np.concatenate(m) for m in par_couche])
        self._noter_usage(choix)
        if self.etages:
            self.experts.finir_prompt(choix)
            self.experts.rapatrier(RAPATRIES_PROMPT)
        if self.adaptative:
            self.experts.adapter(self._score_directs(), ECHANGES_PROMPT, SEUIL_DIRECTS)

    def _apres_jeton(self) -> None:
        """Après le calcul d'un jeton de génération : erreur d'un rappel hôte, puis (tous les PERIODE_ADAPTATION jetons)
        révision de l'arène de la carte (voir l'en-tête du module)."""
        if self.directs:
            self._jetons_generes += 1
            if self.adaptative and self._jetons_generes % PERIODE_ADAPTATION == 0:
                self.experts.adapter(self._score_directs(), ECHANGES_DIRECTS, SEUIL_DIRECTS)
            return
        ram = self.ram
        if ram is None:
            return
        ram.verifier()
        self._jetons_generes += 1
        if self.adaptative and self._jetons_generes % PERIODE_ADAPTATION == 0:
            score = (1.0 - PART_PROFIL) * ram.usage
            if self._profil_jeton is not None:
                score = score + PART_PROFIL * self._profil_jeton
            self.experts.adapter(score, ram.octets_expert, ECHANGES_MAX, SEUIL_ECHANGE)

    def _etape(self, ids, e, pos: dict, etats: list, hist, clairseme: bool):
        """Un jeton en pur graphe pour F.rejouable : états et caches écrits sur place (mêmes adresses d'un appel à
        l'autre). Rend (logits (1, V), états, historique PLE, choix du routeur (couches, k) ou None)."""
        d, hc = self.dim, self.hc
        F = self.F
        etats = list(etats)
        pos = dict(pos, clairseme=clairseme)
        x0 = F.get_rows(self.emb, ids)
        R = F.repeat(F.reshape(x0, (1, 1, d.plongement)), hc, 1)
        j = 0
        self._choix = [] if self.directs and not self.etages else None
        for l, couche in enumerate(self.couches):
            noms = ("conv", "S") if couche.gdn else ("K", "V", "kb", "Kb")
            c = dict(zip(noms, etats[j:j + len(noms)]))
            R, hist = self._couche(l, R, c, pos, e, hist, None, True)
            etats[j:j + len(noms)] = [c[a] for a in noms]
            j += len(noms)
        choix, self._choix = self._choix, None
        return self._tete(R), etats, hist, (F.concat([i for _, i in choix], 0) if choix else None)


__all__ = ["ExpertsCarte", "Qwen4ExpF", "TableNgram", "dimensions"]
