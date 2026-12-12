# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Assemblage de la passe avant de Qwen3.8-Flash-Next (architecture GGUF « qwen4exp »), d'après docs/blocs.md §1 :

  x0 = plongements(ids)                    R = 4 copies de x0 (4 flux de 2560)
  pour chaque couche l :
      si l est une couche PLE (l = 1) :    R = ple(R, ids)            (table n-gram, avant le mix d'attention)
      xin, inj = hc_mix(R, hc_attn_*)      y = gdn(xin) ou qsa(xin)   R = combiner(R, inj, y)
      xin, inj = hc_mix(R, hc_ffn_*)       y = moe(xin)               R = combiner(R, inj, y)
  logits = tete(R)                         (mixeur final puis output.weight)

Les couches GDN sont celles où (l + 1) % full_attention_interval ≠ 0 ; les autres sont des attentions QSA.
L'état d'une séquence (Etat) regroupe l'état de chaque couche, celui de la table n-gram et le nombre de jetons lus.

Vitesse : en génération (≤ noyaux.NT_MAX jetons), les couches s'enchaînent sans mx.eval ; la seule attente par
couche est celle du routeur (il faut connaître les experts pour les lire sur le SSD), et l'expert partagé part vers
la puce pendant ce temps. Un long prompt (> SEUIL_COUCHE jetons) est lu couche par couche (_avancer_par_couche) :
chaque couche d'experts n'est lue qu'une fois, en fond, pendant le calcul de la précédente.

Images (vision de Flash-Next, lot V1 bis de docs/multiplateforme.md ; encodeur : vision/qwen35.py sur F-mlx, branché
par architectures/qwen4exp.py) : avancer(…, images=[(debut, plongements (n, 2560), gh, gw)]) reçoit les images de TOUT
le prompt, déjà vérifiées et triées. Les jetons debut … debut + n − 1 (des <|image_pad|>) prennent les plongements de
l'image au lieu de token_embd, avant les 4 flux ; la PLE hache, elle, leurs ids (248056 = ple.image_token_id, comme
transformers qui lui passe input_ids). Positions M-RoPE comme qwen35 (architectures/qwen35.positions_images : image
commencée à r0 = place + décalage → (r0, r0 + ligne, r0 + colonne), le texte reprend à r0 + max(gh, gw)) ; elles vont
dans Etat.rope, table (3, capacité) des positions de TOUS les jetons lus, créée à la première image (avant : texte seul,
position = place), et Etat.decalage. Les couches QSA la lisent (blocs/qsa.py : attention, indexeur, clés de blocs) ;
GDN, hyper-connexions et MoE ne voient pas les positions. Sans image, rien ne change (Etat.rope reste None).

Décodage spéculatif (décembre 2026) : verifier(ids, etat) lit les n + 1 jetons d'un brouillon de la tête MTP
(architectures/qwen4exp_mtp.py) en UNE passe, chaque ligne au bit près comme la passe d'un jeton seul (lignes_exactes.py,
attention ligne après ligne, PLE jeton après jeton) ; retenir(etat, n) ramène l'état aux n premiers (récurrence GDN
refaite à partir de l'état d'avant, longueurs des caches QSA, état PLE gardé, tête MTP prévenue). crochet_mtp reçoit le
résidu final de chaque passe (cache de la tête). Lecture d'avance (lecture_avance.py) : en génération, chaque MoE lit
aussi le routeur de la couche suivante et lance en fond la lecture de ses premiers choix absents du cache.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from .blocs.entree_sortie import plongements, tete
from .blocs.gdn import EtatGDN, gdn
from .blocs.gdn import reprendre as reprendre_gdn
from .blocs.hyper import combiner_mix, combiner_rapide, hc_mix_rapide
from .blocs.moe import moe, moe_couche, moe_couche_generique
from .blocs.ple import EtatPLE, TablePLE, ple
from .blocs.qsa import CacheQSA, qsa
from .cache_experts import ExpertsEnCache
from .catalogue import ModeleNonPrisEnCharge, couches, diagnostic
from .gguf import ouvrir
from . import lignes_exactes, noyaux
from .noyaux import NT_MAX
from .poids import Lineaire, Poids
from .preparation import chemin_profil


LIMITE_POOL = 1 << 30          # octets de tampons libres que MLX peut garder pour les réutiliser
# Deux réglages de mémoire (option --memoire du moteur, ou variable LUMEN_MEMOIRE) :
#   rapide  : le plus de cache d'experts possible sans faire échanger macOS (≈ 20 Go au total avec Flash-Next) ;
#   econome : viser 11 à 14 Go au total, comme Strata (cache d'experts réduit, moins d'instantanés de conversation,
#             pool de tampons plus petit) ; plus de lectures sur le SSD, donc un peu moins de jetons/s.
# experts_gio : arène des experts pour une partie dense de 3,5 Gio (Flash-Next), corrigée par budget_par_defaut.
MODES_MEMOIRE = {
    "rapide": {"experts_gio": 14.0, "pool": LIMITE_POOL, "instantanes": 4},
    "econome": {"experts_gio": 6.5, "pool": 1 << 29, "instantanes": 2},
}
SEUIL_COUCHE = 256             # au-delà de ce nombre de jetons, lecture couche par couche (_avancer_par_couche) ;
                               # en deçà, « à la demande » : seuls les experts choisis par le routeur sont lus.
                               # Mesuré le 07/12/2026 (Flash-Next IQ3_XXS, econome, segment lu juste après les
                               # consignes de Lumen, cache du démarrage ; outils/mesure_opti.py segments) : couche par
                               # couche 6,3 à 6,8 s quelle que soit la taille (≈ 22 800 experts lus : tous les absents) ;
                               # à la demande 2,2 s (48 jetons), 2,8 (65), 3,2 (96), 3,8 (128), 5,0 (192), 6,1 (256),
                               # 7,9 (384). Était 64 : la question d'une nouvelle conversation (65 à 90 jetons avec ses
                               # repères) passait par le chemin lent.
MORCEAU = 1024                 # jetons calculés ensemble dans une couche (mémoire bornée)
PREDITS = 10                   # lecture d'un prompt par union (experts autres que Q2_0, _couches_generiques) : choix du
                               # routeur de la couche l + 1, appliqué à l'entrée du MoE de la couche l, gardés par jeton
                               # pour prédire l'union de la couche suivante (lue en fond pendant le calcul)
PETIT = 16                     # experts génériques : jusqu'à ce nombre de jetons, un segment passe par le chemin de
                               # génération (≤ NT_MAX jetons par passe) ; mesuré (préchauffage de Lumen, 10 jetons neufs
                               # dont une frontière) : 0,4 à 0,5 s en deux passes, 0,5 à 0,6 s couche par couche
SEUIL_ZONES = 512              # jusqu'à ce nombre de jetons, l'union est lue DANS le cache, au bout froid du LRU
                               # (ExpertsEnCache.lancer_cache) : les zones tampon restent prêtées au cache et rien n'y est
                               # oublié ; au-delà, dans les zones tampon (qui sont alors reprises au cache)
SEUIL_TOUT = 2048              # à partir de ce nombre de jetons, l'union d'une couche approche ses 512 experts : on lit
                               # tous les absents de la couche suivante dès le début de la couche (comme avant)
GROUPE_MOE = 4096              # experts autres que Q2_0 : jetons calculés ensemble par le MoE d'une couche
ADOPTES = 8                    # derniers jetons du prompt dont on garde les experts en cache
DENSE = 1 << 40                # budget de l'indexeur « illimité » : attention dense quelle que soit la longueur
SEUIL_KV8 = 4096               # K et V des couches QSA sur 8 bits au-delà de cette position (blocs/qsa.py), quand
                               # LUMEN_KV8 le demande : COUPÉ PAR DÉFAUT (qualité mesurée sur une seule conversation, à
                               # 11 000 et 16 000 jetons : écarts de logits au niveau de ceux de deux découpages du même
                               # prompt en float16 ; pas encore sur des contenus variés, docs/mlx-et-ssd.md § 15) ;
                               # seulement avec l'indexeur (Flash-Next : au-delà de 2 050 jetons, un jeton n'en lit que
                               # 2 051) ; l'arène d'econome ne rétrécit plus qu'à ≈ 25 000 jetons au lieu de ≈ 16 500
ECONOMIE_KV8 = 2 * 2 * (256 * 2 - (256 + 2 * (256 // 64) * 2))
                               # = 960 o épargnés par position et par cache QSA : K et V, 2 têtes de 256, chacune 512 o en
                               # float16 → 256 o de codes et 4 groupes × (échelle, décalage) float16 = 272 o
PAS_ROPE = 4096                # palier de la table des positions M-RoPE (Etat.rope), en jetons


@dataclass
class Etat:
    couches: list                    # EtatGDN ou CacheQSA, une entrée par couche
    ple: EtatPLE
    longueur: int = 0                # jetons déjà lus
    ids: list[int] = field(default_factory=list)
    rope: np.ndarray | None = None   # images : (3, capacité) int32, positions (t, h, w) des jetons lus ; None : texte seul
    decalage: int = 0                # images : position RoPE − place du prochain jeton de texte
    mtp: object | None = None        # état de la tête MTP (architectures/qwen4exp_mtp.EtatMTP : son cache, son état
                                     # caché) ; None sans tête. Il a copie() et tableaux(), comme le reste.

    def copie(self) -> "Etat":
        rope = None if self.rope is None else self.rope[:, : self.longueur].copy()
        e = Etat([c.copie() for c in self.couches], self.ple.copie(), self.longueur, list(self.ids), rope,
                 self.decalage, None if self.mtp is None else self.mtp.copie())
        mx.eval(e.tableaux())          # copie calculée tout de suite (voir tableaux)
        return e

    def tableaux(self) -> list:
        """Tous les tableaux MLX de l'état. MLX attache chaque calcul paresseux au flux du fil qui l'a créé : un état
        laissé paresseux par une requête (clés brutes de l'indexeur, copies d'instantanés…) ne pourrait pas être
        calculé par la requête suivante, servie par un autre fil. On les évalue donc avant de rendre la main."""
        sortie = [self.ple.hist]
        for c in self.couches:
            if isinstance(c, CacheQSA):
                sortie.extend(c.tableaux())
                continue
            for nom in ("conv", "S"):
                a = getattr(c, nom, None)
                if isinstance(a, mx.array):
                    sortie.append(a)
        if self.mtp is not None:
            sortie.extend(self.mtp.tableaux())
        return sortie


class Modele:
    def __init__(self, chemin: str, compact: bool = True, budget_experts_gio: float | None = None,
                 memoire: str = "rapide", gguf=None, reserve_gio: float = 0.0):
        # 14 Gio pour Flash-Next (et non 16) : à 16, le moteur atteignait 23–24 Go avec les instantanés de conversation,
        # au bord des 25 Go que macOS laisse à la puce graphique ; le système échangeait sur disque et tout ralentissait
        # (×3 mesuré). Un modèle dont la partie dense est plus petite reçoit la différence (budget_par_defaut).
        """
        compact : partie dense gardée compressée sans perte (format affine de MLX) au lieu du float16.
        budget_experts_gio : mémoire de l'arène des experts (cache + 2 zones tampon de 512 experts pour les longs
                             prompts, prêtées au cache pendant la génération) ; le reste est lu sur le SSD à la demande.
                             None : selon le mode (14 Gio en « rapide », 6,5 en « econome »), plus ce que la partie
                             dense a de moins que celle de Flash-Next (3,5 Gio).
        memoire : « rapide » ou « econome » (MODES_MEMOIRE).
        gguf : le fichier `chemin` déjà ouvert par gguf.ouvrir (architectures/qwen4exp.py : __main__ l'a ouvert pour
               le tokeniseur), pour ne pas relire l'en-tête ; None : ouvert ici.
        reserve_gio : mémoire prise sur l'arène des experts de chaque mode (tête MTP, ≈ 0,83 Gio : architectures/
                      qwen4exp.py) ; l'empreinte totale du mode reste celle d'avant.
        """
        if memoire not in MODES_MEMOIRE:
            raise ValueError(f"réglage de mémoire « {memoire} » inconnu (rapide ou econome)")
        self.memoire = memoire
        self.reserve_gio = float(reserve_gio)
        # Tête MTP (architectures/qwen4exp_mtp.py), branchée par architectures/qwen4exp.py : crochet_mtp(R, ids, etat)
        # reçoit le résidu final (T, 4, 2560) de chaque passe (avancer, verifier) ; retenir le prévient aussi.
        self.mtp = None
        self.crochet_mtp = None
        self._retour = None                      # vérification en cours (verifier → retenir)
        # Lecture d'avance des experts de la couche suivante (lecture_avance.py), en génération seulement
        from .lecture_avance import LectureAvance
        self.lecture_avance = LectureAvance(self)
        mode = MODES_MEMOIRE[memoire]
        self.instantanes = mode["instantanes"]                         # instantanés de conversation (generateur.py)
        # Réglage « auto » (pression.py, generateur.py) : Gio d'arène en plus de celle du mode, quand le Mac a de la
        # mémoire vraiment libre ; le plafond du mode (arène élastique) grandit d'autant
        self.bonus_gio = 0.0
        self.chemin = chemin
        # Mémoire « câblée » : sans elle, macOS peut compresser ou sortir de la RAM des pages de l'arène des experts
        # et des poids, que la puce doit alors remettre en place à chaque envoi de calcul (mesuré : 130 → 84 ms par
        # jeton). Le pool de tampons recyclés de MLX est borné (sinon il gardait 5 à 7 Gio de tampons libres).
        mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
        mx.set_cache_limit(mode["pool"])
        self.gguf = gguf if gguf is not None else ouvrir(chemin)
        m = self.gguf.meta
        # Tout se décide d'après l'en-tête : architecture, dimensions, format de chaque tenseur (catalogue.diagnostic).
        # Un fichier illisible est refusé ici, avec la raison en français, plutôt qu'au milieu du calcul.
        raison = diagnostic(self.gguf)
        if raison:
            self.gguf.fermer()
            raise ModeleNonPrisEnCharge(raison)
        arch = m["general.architecture"]
        self.meta = m
        # Couches de la passe avant : sans les couches MTP en plus (« blk.48 » de CYBER-FROST, nextn_predict_layers)
        self.nb_couches = couches(m)
        intervalle = int(m[f"{arch}.full_attention_interval"])
        recurrentes = m.get(f"{arch}.attention.recurrent_layers")          # Qwen4-35B-A3B : donné couche par couche
        if recurrentes is not None and len(recurrentes) >= self.nb_couches:
            self.types = ["gdn" if bool(r) else "qsa" for r in list(recurrentes)[: self.nb_couches]]
        else:
            self.types = ["qsa" if (l + 1) % intervalle == 0 else "gdn" for l in range(self.nb_couches)]
        # Flux du résidu (4 × largeur : Flash-Next 10 240, Qwen4-35B-A3B 8 192) : état de la PLE
        self.canaux = int(m.get(f"{arch}.hyper_connection.count", 4)) * int(m[f"{arch}.embedding_length"])
        # Têtes des couches GDN (k, v) : Flash-Next 16 et 48, Qwen4-35B-A3B 16 et 32 (blocs/gdn.py)
        self.tetes_gdn = (int(m.get(f"{arch}.ssm.group_count", 16)), int(m.get(f"{arch}.ssm.time_step_rank", 48)))
        self.couches_ple = set(int(l) for l in m.get(f"{arch}.ple.layers", []))
        self.contexte_max = int(m[f"{arch}.context_length"])
        # Indexeur de l'attention QSA : actif si compress_ratios vaut 4 pour la couche (Flash-Next). À 0 (CYBER-FROST),
        # llama.cpp fait une attention dense à toute longueur : on fait de même (budget illimité).
        ratios = [int(r) for r in (m.get(f"{arch}.attention.compress_ratios") or [])]
        self.budgets = [None if (l < len(ratios) and ratios[l] > 0) or not ratios else DENSE
                        for l in range(self.nb_couches)]
        self.k = int(m.get(f"{arch}.expert_used_count", 10))
        self.seuil_kv8 = seuil_kv8(self.budgets, types=self.types)
        if budget_experts_gio is None:
            budget_experts_gio = self.budget_nominal(memoire)
        self.budget_experts_gio = budget_experts_gio
        self.poids = Poids(self.gguf, compact=compact)
        # Le profil d'usage des experts (s'il existe) règle aussi la part de chaque taille de place du cache
        profil = self.chemin_profil()
        self.experts = ExpertsEnCache(self.gguf, budget_experts_gio, nb_couches=self.nb_couches,
                                      profil=np.load(profil) if profil.exists() else None)
        self.table = TablePLE(self.gguf) if self.couches_ple else None
        self.interrompre = None          # lecture de fond qui cède la place (_peut_continuer, generateur.py)

    def charger(self, journal=print, prechauffer: bool = True) -> None:
        """Charge (et décode) toute la partie dense en mémoire ; les experts restent sur le SSD. Si un profil
        d'utilisation des experts existe (chemin_profil), le cache est rempli d'avance avec les plus demandés."""
        t0 = time.perf_counter()
        for l in range(self.nb_couches):
            p = self.poids.couche(l)
            mx.eval([v for v in _tableaux(p)])
        mx.eval([v for v in _tableaux(self.poids.globaux())])
        journal(f"partie dense chargée en {time.perf_counter() - t0:.1f} s "
                f"({mx.get_active_memory() / 2**30:.1f} Gio en mémoire)")
        chemin = self.chemin_profil()
        if prechauffer and chemin.exists() and hasattr(self.experts, "prechauffer"):
            t1 = time.perf_counter()
            n = self.experts.prechauffer(np.load(chemin))
            journal(f"cache d'experts préchauffé : {n} experts lus en {time.perf_counter() - t1:.1f} s "
                    f"(profil {chemin.name})")

    def changer_memoire(self, memoire: str) -> dict:
        """Passe au réglage de mémoire `memoire` (« rapide » / « econome ») SANS recharger le modèle : la partie dense
        reste en place, l'arène des experts change de taille (ExpertsEnCache.redimensionner : les experts les plus
        récents sont gardés, une arène plus grande finit de se remplir en fond), le pool de tampons de MLX suit. Le
        nombre d'instantanés de conversation est ajusté par le générateur. Aucun calcul ne doit être en cours."""
        if memoire not in MODES_MEMOIRE:
            raise ValueError(f"réglage de mémoire « {memoire} » inconnu (rapide ou econome)")
        mode = MODES_MEMOIRE[memoire]
        chemin = self.chemin_profil()
        profil = np.load(chemin) if chemin.exists() else None
        self.bonus_gio = 0.0                                               # un réglage manuel annule le bonus d'auto
        budget = self.budget_nominal(memoire)
        mx.set_cache_limit(mode["pool"])
        sortie = self.experts.redimensionner(budget, profil)
        mx.clear_cache()
        self.memoire, self.instantanes, self.budget_experts_gio = memoire, mode["instantanes"], budget
        return {"memoire": memoire, "budget_experts_gio": budget, **sortie}

    def regler_bonus(self, bonus_gio: float, journal=print) -> dict | None:
        """Réglage « auto » (generateur.py, pression.py) : l'arène des experts prend `bonus_gio` Gio de plus que celle du
        mode (econome), ou les rend. Une arène réduite par un long contexte garde sa réduction (le plafond du mode grandit
        du même bonus : contexte.arene_cible). Aucun calcul ne doit être en cours (verrou du générateur ; entre deux
        jetons, mx.synchronize). Rend ce qui a été fait, ou None (rien à faire)."""
        bonus = max(0.0, float(bonus_gio))
        if bonus == self.bonus_gio:
            return None
        avant = float(self.budget_experts_gio)
        reduction = max(0.0, self.budget_nominal() - avant)                 # rendue à un long contexte
        self.bonus_gio = bonus
        cible = round(max(self.plancher_arene(), self.budget_nominal() - reduction), 3)
        if cible == avant:
            return None
        t0 = time.perf_counter()
        mx.synchronize()
        chemin = self.chemin_profil()
        sortie = self.experts.redimensionner(cible, np.load(chemin) if chemin.exists() else None)
        mx.clear_cache()
        self.budget_experts_gio = cible
        journal(f"mémoire auto : arène des experts {avant:g} → {cible:g} Gio en {time.perf_counter() - t0:.1f} s "
                f"(bonus {bonus:g} Gio)")
        return {"avant_gio": avant, "apres_gio": cible, "bonus_gio": bonus, **sortie}

    # ---------- contexte long : arène des experts élastique (contexte.py, décembre 2026)

    def regler_contexte(self, *, plafonds: dict, par_jeton: int, fixes: int, base_sans_arene: int,
                        reserve_pool: int) -> None:
        """Appelé par __main__ une fois le modèle chargé : de quoi rendre l'arène élastique (preparer_contexte).
        plafonds : {mode: octets} (contexte.plafond) ; base_sans_arene : empreinte du processus moins l'arène."""
        self._elastique = {"plafonds": dict(plafonds), "par_jeton": int(par_jeton), "fixes": int(fixes),
                           "base": int(base_sans_arene), "pool": int(reserve_pool)}

    def budget_nominal(self, memoire: str | None = None) -> float:
        """Taille de l'arène des experts d'un mode (Gio), celle d'une conversation courte (moins reserve_gio : tête
        MTP) ; pour le mode en place, plus le bonus du réglage « auto » (bonus_gio)."""
        base = budget_par_defaut(self.gguf, self.nb_couches, MODES_MEMOIRE[memoire or self.memoire]["experts_gio"])
        bonus = getattr(self, "bonus_gio", 0.0) if memoire in (None, self.memoire) else 0.0
        return round(base - getattr(self, "reserve_gio", 0.0) + bonus, 3)

    def plancher_arene(self) -> float:
        """Taille la plus petite de l'arène (Gio) : PLANCHER_EXPERTS de sa taille nominale, mais jamais sous ce qu'il
        faut pour garder ses deux zones tampon (ExpertsEnCache.budget_min_zones_gio) si la taille nominale les a. Sans
        elles, un long prompt est lu « à la demande », sans lecture des experts en fond : 7 218 jetons en 108 s au lieu
        d'≈ 50 (journal de Lumen du 08/12/2026, arène réduite à 4,25 Gio en econome)."""
        from .contexte import PLANCHER_EXPERTS
        nominal = self.budget_nominal()
        plancher = (nominal - getattr(self, "bonus_gio", 0.0)) * PLANCHER_EXPERTS
        seuil = getattr(self.experts, "budget_min_zones_gio", None)
        if callable(seuil) and nominal >= seuil():
            plancher = max(plancher, seuil())
        return min(nominal, plancher)

    def preparer_contexte(self, jetons: int, jetons_prompt: int, octets_gardes: int,
                          budget_instantanes: int | None = None, journal=print, a_lire: int | None = None,
                          agrandir: bool = True, jetons_repris_max: int = 0) -> dict | None:
        """Avant de lire un prompt, et quand la réponse dépasse la place réservée (generateur.py) : l'arène des experts
        rend la place qu'il faut à une longue conversation, ou la reprend quand la conversation redevient courte.
        jetons : ce que la conversation occupera vraiment (contexte.reservation : le prompt et un bloc de réponse, PAS
        le contexte entier, que Lumen ne remplit presque jamais) ; jetons_prompt : le prompt ; octets_gardes :
        instantanés et socles déjà en mémoire ; a_lire : jetons du prompt qui restent à lire (None : tous) ; agrandir :
        False pendant une réponse (on n'y fait que de la place) ; jetons_repris_max : le plus long instantané gardé (une
        conversation qu'on peut reprendre : l'arène ne regrandit pas au-delà de ce que sa reprise permettrait).
        Calcul : contexte.arene_cible (ne rétrécit que sous la pression du plafond du mode, jamais sous
        plancher_arene). Rend ce qui a été fait, ou None (rien à faire, ou pas réglé par __main__).

        Avant (jusqu'au 08/12/2026) : jetons = prompt + max_tokens, et sans max_tokens (toutes les requêtes de Lumen)
        le contexte entier, 49 152 en econome : l'arène tombait de 5,67 à 3,25 Gio pour chaque message, puis
        regrandissait pour le préchauffage suivant (max_tokens 1) ; deux redimensionnements par message, et la
        génération se faisait avec 43 % de cache en moins."""
        e = getattr(self, "_elastique", None)
        if not e:
            return None
        from . import contexte as C
        actuel = float(self.budget_experts_gio)
        # K et V sur 8 bits au-delà du seuil (blocs/qsa.py) : la place d'un jeton, en moyenne sur la conversation
        n_ref = max(int(jetons), int(jetons_prompt), 1)
        par_jeton = e["par_jeton"] - self.octets_kv8(n_ref) // n_ref if hasattr(self, "types") else e["par_jeton"]
        cible = C.arene_cible(plafond=e["plafonds"][self.memoire] + int(getattr(self, "bonus_gio", 0.0) * C.GIO),
                              base=e["base"], pool=e["pool"],
                              par_jeton=par_jeton, fixes=e["fixes"], jetons=int(jetons),
                              jetons_prompt=int(jetons_prompt), octets_gardes=int(octets_gardes),
                              budget_instantanes=budget_instantanes,
                              a_lire=int(jetons_prompt if a_lire is None else a_lire),
                              nominal=self.budget_nominal(), plancher=self.plancher_arene(), actuel=actuel,
                              agrandir=agrandir, jetons_repris_max=int(jetons_repris_max))
        if cible is None or cible == actuel:
            return None
        t0 = time.perf_counter()
        mx.synchronize()                    # aucun calcul en vol ne lit encore l'arène (appel possible entre deux jetons)
        chemin = self.chemin_profil()
        sortie = self.experts.redimensionner(cible, np.load(chemin) if chemin.exists() else None)
        mx.clear_cache()
        self.budget_experts_gio = cible
        journal(f"contexte de {jetons} jetons : arène des experts {actuel:g} → {cible:g} Gio en "
                f"{time.perf_counter() - t0:.1f} s")
        return {"avant_gio": actuel, "apres_gio": cible, **sortie}

    # ---------- état d'une conversation sur le disque (socles de generateur.py)

    def signature_etat(self) -> str:
        """Ce qui change les nombres d'un état pour les mêmes jetons (en plus du fichier et des sources du moteur)."""
        from .blocs import qsa as _qsa
        mtp = f"|mtp={self.mtp.chemin.rsplit('/', 1)[-1]}" if self.mtp is not None else ""
        kv8 = "" if getattr(self, "seuil_kv8", None) is None else f"|kv8>={self.seuil_kv8}"
        return f"qwen4exp-mlx|blocs={_qsa.BLOCS_MAX}|kv={_qsa.DTYPE_KV}{kv8}|budgets={self.budgets}{mtp}"

    def octets_kv8(self, jetons: int) -> int:
        """Octets que les K et V sur 8 bits épargnent à une conversation de `jetons` jetons (couches QSA et tête MTP)."""
        S = getattr(self, "seuil_kv8", None)
        if S is None or jetons <= S:
            return 0
        caches = sum(1 for t in self.types if t == "qsa") + (1 if getattr(self, "mtp", None) is not None else 0)
        return (int(jetons) - S) * caches * ECONOMIE_KV8

    def exporter_etat(self, etat: Etat, numpy: bool = True) -> tuple[dict, dict]:
        """(tableaux NumPy, description) d'un état SANS image, pour le disque : états GDN tels quels, caches QSA
        coupés à leur longueur (K, V en float16 ; clés de l'indexeur en float32), historique PLE. Valeurs exactes.
        numpy=False : les tableaux restent ceux de MLX (calculés ; des vues, sans copie) : cache_disque.py les
        convertit un par un, sous le verrou du calcul (generateur.py), sans tout copier d'un coup en mémoire."""
        if etat.rope is not None:
            raise ValueError("état avec images : pas de socle sur le disque")
        tableaux, couches = {}, []
        for l, c in enumerate(etat.couches):
            if isinstance(c, EtatGDN):
                tableaux[f"{l}.conv"], tableaux[f"{l}.S"] = c.conv, c.S
                couches.append({"type": "gdn"})
            else:
                n = c.longueur
                if n and c.K is not None:
                    _exporter_qsa(c, f"{l}.", tableaux)
                couches.append({"type": "qsa", "longueur": n, "n_blocs": c.n_blocs, "seuil": c.seuil})
        tableaux["ple.hist"] = etat.ple.hist
        mtp = None
        if etat.mtp is not None and self.mtp is not None and etat.mtp.h is not None:
            # Tête MTP : ses lignes en attente écrites d'abord, puis son cache et son état caché (signature_etat)
            em = etat.mtp
            self.mtp.ecrire_attente(em)
            n = em.cache.longueur
            if n and em.cache.K is not None:
                _exporter_qsa(em.cache, "mtp.", tableaux)
            tableaux["mtp.h"] = em.h
            mtp = {"longueur": n, "n_blocs": em.cache.n_blocs, "seuil": em.cache.seuil}
        mx.eval(list(tableaux.values()), *etat.tableaux())   # rien de paresseux ne reste attaché au flux de ce fil
        sortie = {}
        for k, v in tableaux.items():
            if v.dtype not in (mx.float16, mx.float32, mx.uint32):
                raise ValueError(f"{k} : type {v.dtype} non prévu sur le disque")
            sortie[k] = np.array(v) if numpy else v
        meta = {"longueur": etat.longueur, "couches": couches,
                "ple": [-1 if d is None else int(d) for d in etat.ple.derniers]}
        if mtp is not None:
            meta["mtp"] = mtp
        return sortie, meta

    def importer_etat(self, tableaux: dict, meta: dict) -> Etat:
        """L'état écrit par exporter_etat (ids remis par le générateur). Les caches QSA ont la capacité de leur
        longueur : la prochaine écriture les agrandit par paliers (blocs/qsa.py, _reserver), comme d'habitude."""
        if len(meta["couches"]) != self.nb_couches:
            raise ValueError("état d'un autre modèle")
        couches = []
        for l, c in enumerate(meta["couches"]):
            if c["type"] != self.types[l]:
                raise ValueError(f"couche {l} : {self.types[l]} attendue")
            if c["type"] == "gdn":
                couches.append(EtatGDN(mx.array(tableaux[f"{l}.conv"]), mx.array(tableaux[f"{l}.S"])))
                continue
            couches.append(_importer_qsa(c, f"{l}.", tableaux))
        ple = EtatPLE.nouveau(self.canaux)
        ple.derniers = [None if d < 0 else int(d) for d in meta["ple"]]
        ple.hist = mx.array(tableaux["ple.hist"])
        etat = Etat(couches, ple, int(meta["longueur"]))
        if meta.get("mtp") is not None and self.mtp is not None and "mtp.h" in tableaux:
            from .architectures.qwen4exp_mtp import EtatMTP
            etat.mtp = EtatMTP(_importer_qsa(meta["mtp"], "mtp.", tableaux), mx.array(tableaux["mtp.h"]))
        mx.eval(etat.tableaux())
        return etat

    def chemin_profil(self) -> Path:
        """Profil d'utilisation des experts de ce modèle (outils/profil.py --calibrer) : moteur/profils/<nom>.npy,
        avec la règle de preparation.chemin_profil : <nom> est le nom du fichier sans « .gguf » ni « -0000k-of-0000N »
        (Flash-Next, CYBER-FROST : le même nom qu'avant), ou celui de son dossier pour un fichier sans nom propre
        (« modele.gguf » d'un modèle repris d'Ollama), pour que deux modele.gguf n'aient pas le même profil."""
        return chemin_profil(self.chemin)

    def etat_neuf(self) -> Etat:
        couches = [EtatGDN.nouveau(*self.tetes_gdn) if t == "gdn" else CacheQSA(getattr(self, "seuil_kv8", None))
                   for t in self.types]
        return Etat(couches, EtatPLE.nouveau(self.canaux))

    def _positions(self, etat: Etat, T: int, images) -> tuple[np.ndarray | None, list]:
        """Images (voir l'en-tête) : positions M-RoPE des T jetons à lire, écrites dans etat.rope (créée à la première
        image, agrandie par paliers de PAS_ROPE) et etat.decalage ; rend (etat.rope, segments d'image (a, b,
        plongements) relatifs à la passe). Texte seul depuis le début (aucune image, etat.rope None) : (None, [])."""
        if not images and etat.rope is None:
            return None, []
        from .architectures.qwen35 import positions_images
        p0 = etat.longueur
        pos, morceaux, decalage = positions_images(images or [], p0, T, etat.decalage)
        rope = etat.rope
        if rope is None or rope.shape[1] < p0 + T:
            neuve = np.zeros((3, max(p0 + T, PAS_ROPE * -(-(p0 + T) // PAS_ROPE))), np.int32)
            neuve[:, :p0] = np.arange(p0, dtype=np.int32) if rope is None else rope[:, :p0]   # avant : texte seul
            rope = neuve
        rope[:, p0 : p0 + T] = pos[:3]
        etat.rope, etat.decalage = rope, int(decalage)
        return rope, morceaux

    def _entree(self, ids: list[int], morceaux: list) -> mx.array:
        """(T, 2560) : les lignes de token_embd, et les plongements des images à la place de leurs jetons."""
        x0 = plongements(self.gguf, ids)
        if not morceaux:
            return x0
        pieces, cur = [], 0
        for a, b, p in morceaux:
            if a > cur:
                pieces.append(x0[cur:a])
            pieces.append(mx.array(np.ascontiguousarray(p, dtype=np.float32)))
            cur = b
        if cur < len(ids):
            pieces.append(x0[cur:])
        return pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=0)

    def avancer(self, ids: list[int], etat: Etat, tous_les_logits: bool = False, images=None) -> mx.array:
        """
        Lit les jetons `ids` à la suite de ce que contient `etat` (qu'il met à jour) et rend les logits :
        (T, 248320) si tous_les_logits, sinon seulement ceux du dernier jeton (1, 248320). En float32.
        images : celles de tout le prompt, (debut, plongements (n, 2560), gh, gw) triées (voir l'en-tête), ou None.
        """
        rope, morceaux = self._positions(etat, len(ids), images)
        if self._par_couche(len(ids)):
            return self._avancer_par_couche(ids, etat, tous_les_logits, rope, morceaux)
        R = self._passe(ids, etat, rope, morceaux)
        logits = tete(R if tous_les_logits else R[-1:], self.poids.globaux())
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        if self.crochet_mtp is not None:
            self.crochet_mtp(R, ids, etat)
        mx.async_eval(logits, *etat.tableaux())                            # état complet calculé dans ce fil
        return logits

    def _generiques(self) -> bool:
        """Experts autres que Q2_0 « classique », calculés par tuiles (noyaux.moe_tuiles) : Flash-Next IQ3_XXS…"""
        disp = getattr(self.experts, "dispositions", {})
        return bool(disp) and all(not d.q2_0_classique and noyaux.tuiles_possibles(d) for d in disp.values())

    def _par_couche(self, T: int) -> bool:
        """Lecture couche par couche (une lecture de chaque couche d'experts pour tout le segment, en fond) ? Il faut
        les deux zones tampon. Experts génériques : au-delà de PETIT jetons (seule l'union des experts choisis est
        lue, prédite une couche d'avance : _couches_generiques) ; Q2_0 : au-delà de SEUIL_COUCHE (tous les absents)."""
        if getattr(self.experts, "zones", 0) < 2:
            return False
        return T > (PETIT if self._generiques() else SEUIL_COUCHE)

    def avancer_points(self, ids: list[int], etat: Etat, points: list[int]) -> tuple[mx.array, list[Etat]]:
        """Comme avancer(ids, etat), et rend aussi l'état après ids[:c] pour chaque c de `points` (0 < c < len(ids),
        croissants), des états indépendants comme Etat.copie() : les points de sauvegarde du générateur (frontières
        de message). Lecture couche par couche : les experts de chaque couche ne sont lus qu'UNE fois pour tout le
        segment, au lieu d'une passe (et d'une lecture de ses experts sur le SSD) par morceau entre deux points ; seuls
        les états qui en dépendent (GDN, caches QSA, PLE, tête MTP) sont copiés au passage de chaque point. Sinon (pas
        de zones, Q2_0, images, peu de jetons) : lecture morceau par morceau, comme avant."""
        points = sorted({int(c) for c in points if 0 < int(c) < len(ids)})
        if not points or etat.rope is not None or not self._par_couche(len(ids)) or not self._generiques():
            copies, fait = [], 0
            for c in points + [len(ids)]:
                logits = self.avancer(ids[fait:c], etat)
                if c < len(ids):
                    copies.append(etat.copie())
                fait = c
            return logits, copies
        return self._avancer_par_couche(ids, etat, False, None, (), points=points)

    def _passe(self, ids: list[int], etat: Etat, rope, morceaux, gardes: list | None = None,
               etats_ple: list | None = None) -> mx.array:
        """Les couches pour les T jetons `ids` (≤ SEUIL_COUCHE) : rend le résidu final R (T, 4, 2560), avant la tête.
        gardes, etats_ple : vérification d'un brouillon MTP (verifier) ; les couches GDN y ajoutent de quoi revenir en
        arrière, la PLE est lue jeton après jeton et chaque état intermédiaire y est ajouté."""
        x0 = self._entree(ids, morceaux)                                   # (T, 2560)
        R = mx.broadcast_to(x0[:, None, :], (x0.shape[0], 4, x0.shape[1]))  # 4 flux identiques
        # Génération (peu de jetons) : les couches s'enchaînent sans mx.eval ; la seule attente par couche est celle
        # du routeur (il faut connaître les experts pour les lire). Prompt : une couche à la fois (mémoire bornée).
        generation = len(ids) <= NT_MAX
        xin = inj = None                                                   # mix d'attention déjà fait (fusionné)
        n = self.nb_couches
        # Lecture d'avance des experts de la couche suivante (lecture_avance.py) : en génération seulement
        anticipation = self.lecture_avance if generation and self.lecture_avance.actif else None
        for l in range(n):
            p = self.poids.couche(l)
            if l in self.couches_ple:
                if etats_ple is None:
                    R = ple(R, ids, p, self.table, etat.ple, self.meta)
                else:                                                      # vérification : jeton après jeton
                    lignes = []
                    for t in range(len(ids)):
                        lignes.append(ple(R[t : t + 1], ids[t : t + 1], p, self.table, etat.ple, self.meta))
                        etats_ple.append(etat.ple.copie())
                    R = mx.concatenate(lignes, axis=0)
                xin = None
            if xin is None:
                xin, inj = hc_mix_rapide(R, p["hc_attn_norm"], p["hc_attn_down"], p["hc_attn_up"], p["hc_attn_inject"])
            y = (gdn(xin, p, etat.couches[l], gardes) if self.types[l] == "gdn"
                 else qsa(xin, p, etat.couches[l], blocs_max=self.budgets[l], rope=rope))
            R, xin, inj = combiner_mix(R, inj, y, p["hc_ffn_norm"], p["hc_ffn_down"], p["hc_ffn_up"], p["hc_ffn_inject"])
            if anticipation is None:
                ym = moe(xin, p, self.experts, l)
            else:
                ym = moe(xin, p, self.experts, l, anticipation=anticipation,
                         suivante=self.poids.couche(l + 1) if l + 1 < n else None)
            if l + 1 < n and (l + 1) not in self.couches_ple:
                q = self.poids.couche(l + 1)
                R, xin, inj = combiner_mix(R, inj, ym, q["hc_attn_norm"], q["hc_attn_down"], q["hc_attn_up"],
                                           q["hc_attn_inject"])
            else:
                R, xin = combiner_rapide(R, inj, ym), None
            if generation:
                mx.async_eval(R)                                           # la puce calcule pendant que Python avance
            else:
                mx.eval(R, xin) if xin is not None else mx.eval(R)
        if generation and hasattr(self.experts, "anticiper"):
            self.lecture_avance.fin_de_passe()                             # lectures inutilisées rendues, réglage
        return R

    # ---------- vérification d'un brouillon MTP (décembre 2026 ; voir architectures.TeteMTP)

    def verifier(self, ids: list[int], etat: Etat) -> mx.array:
        """Lit les T = len(ids) jetons (1 à lignes_exactes.NT_EXACT) en UNE passe et rend leurs T lignes de logits
        (T, 248320), chacune AU BIT PRÈS celle qu'aurait donnée la lecture de ce jeton seul (avancer d'un jeton) :
        projections par les noyaux d'une ligne de MLX (lignes_exactes.mode_exact), attention ligne après ligne
        (blocs/qsa.py), PLE jeton après jeton ; les autres opérations (normes, RoPE, routeurs, experts, récurrence GDN)
        sont déjà les mêmes ligne par ligne (tests/test_lignes_exactes.py ; outils/mesure_opti.py exactitude sur le
        vrai modèle). Les poids ne sont lus qu'une fois pour les T jetons. Garde de quoi revenir ensuite à l'état après
        les n premiers (retenir)."""
        T = len(ids)
        if not 1 <= T <= lignes_exactes.NT_EXACT:
            raise ValueError(f"verifier : {T} jetons (1 à {lignes_exactes.NT_EXACT})")
        p0 = etat.longueur
        rope, morceaux = self._positions(etat, T, None)
        gardes, etats_ple = [], []
        with lignes_exactes.mode_exact():
            R = self._passe(list(ids), etat, rope, morceaux, gardes, etats_ple)
            logits = tete(R, self.poids.globaux())
        etat.longueur += T
        etat.ids.extend(ids)
        self._retour = (etat, p0, T, gardes, etats_ple)
        if self.crochet_mtp is not None:
            self.crochet_mtp(R, list(ids), etat)
        mx.async_eval(logits, *etat.tableaux())
        return logits

    def retenir(self, etat: Etat, n: int) -> None:
        """Après verifier : etat revient à son état après les n premiers jetons de la passe (1 ≤ n ≤ T), exactement
        celui qu'aurait donné la lecture de ces n jetons un par un. GDN : récurrence refaite sur les n jetons à partir
        de l'état d'avant (blocs/gdn.reprendre) ; QSA : longueur ramenée (les lignes suivantes seront réécrites) ; PLE :
        l'état gardé après le n-ième jeton ; tête MTP : prévenue (son cache, son état caché)."""
        vu, p0, T, gardes, etats_ple = self._retour or (None, 0, 0, [], [])
        self._retour = None
        if vu is not etat or not 1 <= n <= T:
            raise ValueError("retenir : pas de verifier en cours sur cet état, ou n hors de [1, len(ids)]")
        if n < T:
            for g in gardes:
                reprendre_gdn(g, n)
            for c in etat.couches:
                if isinstance(c, CacheQSA):
                    c.longueur = p0 + n
            if etats_ple:
                etat.ple = etats_ple[n - 1].copie()
            etat.longueur = p0 + n
            del etat.ids[p0 + n :]
        if self.mtp is not None:
            self.mtp.retenir(etat, n)
        mx.async_eval(*etat.tableaux())

    def _avancer_par_couche(self, ids: list[int], etat: Etat, tous_les_logits: bool, rope: np.ndarray | None = None,
                            morceaux: list = (), points: list[int] | None = None):
        """
        Long prompt, couche par couche : tous les jetons passent la couche l (par morceaux de MORCEAU jetons, dans
        l'ordre, pour borner la mémoire) avant la couche l + 1. Chaque couche d'experts n'est donc lue qu'une fois
        sur le SSD, en fond, pendant le calcul de la couche précédente (deux zones tampon en alternance), et les
        experts déjà en cache ne sont pas relus. Même résultat que la lecture morceau par morceau.
        rope, morceaux : ceux de _positions (images ; None et () pour du texte seul).
        """
        T, n = len(ids), self.nb_couches
        k = self.k
        x0 = self._entree(ids, list(morceaux))
        R = mx.contiguous(mx.broadcast_to(x0[:, None, :], (T, 4, x0.shape[1])))
        coupes = sorted({*range(MORCEAU, T, MORCEAU), *(points or [])})           # morceaux : aussi aux points
        bornes = list(zip([0, *coupes], [*coupes, T]))
        ex = self.experts
        generique = self._generiques()
        avant = (etat.longueur, list(etat.ids), etat.mtp)                         # pour les états aux points
        # États aux points : leurs couches et leur PLE sont copiées au passage (_couches_generiques)
        etats_points = {c: Etat([None] * n, etat.ple.copie(), etat.longueur + c, decalage=etat.decalage)
                        for c in (points or [])}
        # Petit segment aux experts génériques : l'union lue dans le cache lui-même (mode cache, zones gardées prêtées)
        cache = generique and T <= SEUIL_ZONES and hasattr(ex, "lancer_cache") and ex.places >= 2 * ex.nombre
        if not cache:
            ex.liberer_zones()
        if not generique or T >= SEUIL_TOUT:
            ex.lancer_couche(0, 0)
        Lineaire.garder_deq = True
        try:
            if generique:
                boite, R = [R], None                   # l'entrée de la couche 0 n'est gardée que par la boîte (vidée)
                logits, R = self._couches_generiques(ids, etat, tous_les_logits, boite, bornes, k, rope, etats_points,
                                                     cache=cache)
            else:
                logits, R = self._couches_du_prompt(ids, etat, tous_les_logits, R, bornes, k, rope)
        finally:
            if cache:
                ex.finir_cache()
            else:
                ex.rendre_zones()
            Lineaire.garder_deq = False
            for l in range(n):
                for v in self.poids.couche(l).values():
                    if isinstance(v, Lineaire):
                        v.oublier()
        copies = []
        for c, e in sorted(etats_points.items()):
            e.ids = avant[1] + list(ids[:c])
            e.mtp = None if avant[2] is None else avant[2].copie()
            if self.crochet_mtp is not None:              # tête MTP : les c premiers jetons de la passe ; peu de
                # jetons : leurs lignes restent en attente dans l'état, d'où une copie (une tranche de R garderait R entier)
                self.crochet_mtp(R[:c] * 1 if c <= 64 else R[:c], ids[:c], e)
            mx.eval(e.tableaux())
            copies.append(e)
        if self.crochet_mtp is not None:                   # hors de garder_deq : la tête ne garde rien de déquantifié
            self.crochet_mtp(R, ids, etat)
        mx.async_eval(logits, *etat.tableaux())
        return logits if points is None else (logits, copies)

    def _couches_du_prompt(self, ids, etat, tous_les_logits, R, bornes, k, rope=None) -> mx.array:
        T, n, ex = len(ids), self.nb_couches, self.experts
        for l in range(n):
            self._peut_continuer()
            p = self.poids.couche(l)
            disp = ex.dispositions[l]
            if l + 1 < n:
                ex.lancer_couche(l + 1, (l + 1) % 2)                          # lecture en fond de la suivante
            places = ex.places_couche(l, l % 2)
            morceaux, derniers = [], None
            if disp.q2_0_classique:
                # Experts Q2_0 (Flash-Next) : les 512 de la couche au format affine de MLX, pour tous les morceaux
                poids = noyaux.experts_affines(ex.arene, mx.array(places), disp)
                for a, b in bornes:
                    Rc, xin, inj = self._avant_moe(R[a:b], ids[a:b], p, etat, l, rope)
                    ym, derniers = moe_couche(xin, p, poids, k)
                    Rc = combiner_rapide(Rc, inj, ym)
                    mx.eval(Rc)
                    morceaux.append(Rc)
                del poids
            else:
                # Autres formats (CYBER-FROST) : l'attention par morceaux, puis les experts pour GROUPE_MOE jetons à la
                # fois, chaque expert choisi étant déquantifié une seule fois pour tout le groupe.
                for g0 in range(0, len(bornes), GROUPE_MOE // MORCEAU):
                    parts = []
                    for a, b in bornes[g0 : g0 + GROUPE_MOE // MORCEAU]:
                        Rc, xin, inj = self._avant_moe(R[a:b], ids[a:b], p, etat, l, rope)
                        mx.eval(Rc, xin, inj)
                        parts.append((Rc, xin, inj))
                    Rg, Xg, Ig = (mx.concatenate([q[i] for q in parts], axis=0) if len(parts) > 1 else parts[0][i]
                                  for i in range(3))
                    ym, derniers = moe_couche_generique(Xg, p, ex, places, disp, k)
                    Rg = combiner_rapide(Rg, Ig, ym)
                    mx.eval(Rg)
                    morceaux.append(Rg)
            R = morceaux[0] if len(morceaux) == 1 else mx.concatenate(morceaux, axis=0)
            for v in p.values():
                if isinstance(v, Lineaire):
                    v.oublier()
            ex.adopter(l, l % 2, np.unique(derniers[-ADOPTES:]), places)      # pour les premiers mots de la réponse
        logits = tete(R if tous_les_logits else R[-1:], self.poids.globaux())
        etat.longueur += T
        etat.ids.extend(ids)
        return logits, R

    def _couches_generiques(self, ids, etat, tous_les_logits, R, bornes, k, rope, etats_points: dict,
                            cache: bool = False):
        """Long prompt (ou segment de plus de NT_MAX jetons), experts autres que Q2_0, couche par couche (décembre 2026,
        branche opti-prefill ; docs/mlx-et-ssd.md § 13) :
          - l'attention (et la PLE) de la couche l pour tous les morceaux, puis le routeur pour TOUS les jetons : l'union
            des experts choisis par la couche ;
          - le routeur de la couche l + 1, appliqué à la même entrée, en prédit l'union (PREDITS choix par jeton) ;
          - les experts de l'union absents du cache viennent de la zone tampon de la couche (lus en fond depuis la
            prédiction de la couche précédente ; ceux qu'elle avait manqués, lus ici en urgence ; les prédits inutiles,
            annulés), puis l'union prédite de l + 1 part en lecture vers l'autre zone pendant le calcul de l ;
          - le MoE par tuiles (noyaux.moe_tuiles) : chaque expert décodé une fois pour ses jetons.
        Avant, chaque couche lisait TOUS ses experts absents (≈ 470 sur 512 en econome, 40 Go par passe, 6 s de SSD)
        quel que soit le nombre de jetons, et un segment de ≤ 256 jetons lisait son union sans recouvrement. Au-delà de
        SEUIL_TOUT jetons, l'union approche 512 : tous les absents de l + 1 sont lancés dès le début de la couche l.
        etats_points : {c: Etat} des points de sauvegarde (avancer_points) ; leurs couches et leur PLE sont copiées
        au passage du point c (fin d'un morceau).
        cache : petit segment (≤ SEUIL_ZONES jetons) : l'union est lue dans le cache, au bout froid du LRU, protégée le
        temps de sa couche (ExpertsEnCache.lancer_cache, places_cache), au lieu des zones tampon ; les experts des
        derniers jetons passent ensuite au bout chaud (rechauffer)."""
        from .blocs.moe import _partage, _projection_f32, router
        T, n, ex = len(ids), self.nb_couches, self.experts
        tout = T >= SEUIL_TOUT
        R = R.pop() if isinstance(R, list) else R          # (boîte : l'appelant ne garde pas l'entrée de la couche 0)
        for l in range(n):
            self._peut_continuer()
            p = self.poids.couche(l)
            disp = ex.dispositions[l]
            if tout and l + 1 < n:
                ex.lancer_couche(l + 1, (l + 1) % 2)                          # tous les absents de l + 1, en fond
            parts = []
            for a, b in bornes:
                Rc, xin, inj = self._avant_moe(R[a:b], ids[a:b], p, etat, l, rope)
                mx.eval(Rc, xin, inj)
                parts.append((a, b, Rc, xin, inj))
                e = etats_points.get(b)
                if e is not None:                                               # point de sauvegarde : état de la
                    e.couches[l] = etat.couches[l].copie()                      # couche après les b premiers jetons
                    if l in self.couches_ple:
                        e.ple = etat.ple.copie()
            R = None                                                            # l'entrée de la couche n'est plus utile
            X = parts[0][3] if len(parts) == 1 else mx.concatenate([q[3] for q in parts], axis=0)
            idx, w = router(X, p, k)
            if tout:
                places = ex.places_couche(l, l % 2)
            else:
                if l + 1 < n:
                    # Union prédite de la couche suivante (calculée avant d'attendre les lectures de celle-ci)
                    q = self.poids.couche(l + 1)
                    pr = _projection_f32(q["ffn_gate_inp"], X)
                    kp = min(PREDITS, pr.shape[-1])
                    choix = mx.argpartition(-pr, kth=kp - 1, axis=-1)[:, :kp]
                    # Les plus prédits d'abord (nombre de jetons qui les choisissent) : les moins sûrs, en fin de file,
                    # sont souvent encore à lire quand la couche annule ses prédictions fausses (places_*)
                    votes = np.bincount(np.array(choix).reshape(-1), minlength=pr.shape[-1])
                    suivante = np.argsort(-votes, kind="stable")[: int((votes > 0).sum())]
                if cache:
                    places = ex.places_cache(l, np.unique(idx))
                    if l + 1 < n:
                        ex.lancer_cache(l + 1, suivante)
                else:
                    if l == 0:
                        ex.lancer_experts(0, 0, np.unique(idx))
                    places = ex.places_experts(l, l % 2, np.unique(idx))
                    if l + 1 < n:
                        ex.lancer_experts(l + 1, (l + 1) % 2, suivante)
            pl = places[idx].astype(np.int32)
            morceaux = []
            for g0 in range(0, len(parts), GROUPE_MOE // MORCEAU):
                groupe = parts[g0 : g0 + GROUPE_MOE // MORCEAU]
                a, b = groupe[0][0], groupe[-1][1]
                Rg, Xg, Ig = (mx.concatenate([q[i] for q in groupe], axis=0) if len(groupe) > 1 else groupe[0][i]
                              for i in (2, 3, 4))
                ym = noyaux.moe_tuiles(Xg, ex.arene, pl[a:b], w[a:b], disp) + _partage(Xg, p)
                Rg = combiner_rapide(Rg, Ig, ym)
                mx.eval(Rg)
                morceaux.append(Rg)
                for i in range(g0, g0 + len(groupe)):
                    parts[i] = None
            R = morceaux[0] if len(morceaux) == 1 else mx.concatenate(morceaux, axis=0)
            del X, parts
            for v in p.values():
                if isinstance(v, Lineaire):
                    v.oublier()
            if cache:                                                          # pour les premiers mots de la réponse
                ex.rechauffer(l, np.unique(idx[-ADOPTES:]))
            else:
                ex.adopter(l, l % 2, np.unique(idx[-ADOPTES:]), places)
        logits = tete(R if tous_les_logits else R[-1:], self.poids.globaux())
        etat.longueur += T
        etat.ids.extend(ids)
        return logits, R

    def _peut_continuer(self) -> None:
        """Entre deux couches d'une lecture couche par couche : une lecture de fond (socle préparé au démarrage,
        generateur.py) cède la place à une vraie requête (Architecture.regler_interruption) ; l'appelant jette l'état.
        Le cache d'experts est remis en ordre par le finally de _avancer_par_couche (zones rendues, lectures finies)."""
        f = getattr(self, "interrompre", None)
        if f is not None and f():
            from .architectures import LectureInterrompue
            raise LectureInterrompue("lecture de fond interrompue : une requête passe devant")

    def _avant_moe(self, Rc, ids_c, p, etat, l, rope=None):
        """Un morceau de prompt jusqu'à l'entrée du MoE de la couche l : (PLE), mix, attention, combine, mix (rope :
        la table des positions M-RoPE de la séquence, images ; None pour du texte seul)."""
        if l in self.couches_ple:
            Rc = ple(Rc, ids_c, p, self.table, etat.ple, self.meta)
        xin, inj = hc_mix_rapide(Rc, p["hc_attn_norm"], p["hc_attn_down"], p["hc_attn_up"], p["hc_attn_inject"])
        y = (gdn(xin, p, etat.couches[l]) if self.types[l] == "gdn"
             else qsa(xin, p, etat.couches[l], blocs_max=self.budgets[l], rope=rope))
        return combiner_mix(Rc, inj, y, p["hc_ffn_norm"], p["hc_ffn_down"], p["hc_ffn_up"], p["hc_ffn_inject"])


def seuil_kv8(budgets: list, env=None, types: list | None = None) -> int | None:
    """Seuil des K et V sur 8 bits, ou None (float16 partout, le défaut). LUMEN_KV8 : « 1 » / « oui » → SEUIL_KV8 (4 096),
    un nombre de jetons → ce seuil, absent, « 0 » ou « non » → None. Toujours None sans indexeur (une couche dense lirait
    tout le cache à chaque jeton : CYBER-FROST) ou sans mx.quantize. Arrondi au palier du cache (blocs/qsa.PAS), au moins
    4 096 (l'attention dense, jusqu'à 2 050 jetons, ne voit que du float16)."""
    import os
    from .blocs import qsa as _qsa
    v = str((os.environ if env is None else env).get("LUMEN_KV8", "") or "").strip().lower()
    if v in ("", "0", "non", "false", "off"):
        return None
    if v in ("1", "oui", "true", "on"):
        seuil = SEUIL_KV8
    else:
        try:
            seuil = int(v)
        except ValueError:
            return None
    qsa = [b for b, t in zip(budgets, types or ["qsa"] * len(budgets)) if t == "qsa"]   # (les GDN n'ont pas de K, V)
    if not qsa or any(b == DENSE for b in qsa) or not hasattr(mx, "quantize"):
        return None
    return max(4096, -(-seuil // _qsa.PAS) * _qsa.PAS)


def _exporter_qsa(c: CacheQSA, prefixe: str, tableaux: dict) -> None:
    """Les tableaux d'un cache QSA coupés à sa longueur (float16 sous le seuil, codes et échelles 8 bits au-delà)."""
    n = c.longueur
    n16 = n if c.seuil is None else min(n, c.seuil)
    tableaux[prefixe + "K"], tableaux[prefixe + "V"] = c.K[:, :, :n16], c.V[:, :, :n16]
    tableaux[prefixe + "k_brut"], tableaux[prefixe + "K_blocs"] = c.k_brut[:n], c.K_blocs[: c.n_blocs]
    if c.seuil is not None and n > c.seuil:
        for nom in CacheQSA.HUIT_BITS:
            tableaux[prefixe + nom] = getattr(c, nom)[:, :, : n - c.seuil]


def _importer_qsa(meta: dict, prefixe: str, tableaux: dict) -> CacheQSA:
    q = CacheQSA(meta.get("seuil"))
    if meta["longueur"]:
        for nom in ("K", "V", "k_brut", "K_blocs") + CacheQSA.HUIT_BITS:
            if prefixe + nom in tableaux:
                setattr(q, nom, mx.array(tableaux[prefixe + nom]))
    q._longueur, q.n_blocs = int(meta["longueur"]), int(meta["n_blocs"])
    return q


def budget_par_defaut(g, nb_couches: int, base: float = 14.0) -> float:
    """Mémoire des experts par défaut : `base` (14 Gio en mode rapide, réglé sur Flash-Next dont la partie dense fait
    3,5 Gio), plus ce que la partie dense de ce modèle a de moins (par pas de 0,25 Gio, 2 Gio au plus) : même mémoire
    totale. CYBER-FROST : 15,75 Gio en mode rapide."""
    dense = 0
    for nom, t in g.tenseurs.items():
        m = re.match(r"blk\.(\d+)\.", nom)
        if (m and int(m.group(1)) >= nb_couches) or "_exps." in nom or nom in ("per_layer_token_embd.weight",
                                                                                  "token_embd.weight"):
            continue
        dense += t.nb_octets
    bonus = max(0.0, min(2.0, 3.5 - dense / 2**30))
    return base + int(bonus / 0.25) * 0.25


def _tableaux(d: dict):
    for v in d.values():
        if isinstance(v, mx.array):
            yield v
        elif getattr(v, "W", None) is not None:
            yield v.W
        elif getattr(v, "affine", None) is not None:
            yield from v.affine
        elif getattr(v, "brut", None) is not None:
            yield v.brut
