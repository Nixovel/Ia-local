# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen35moe (Qwen3.5 à experts : Qwen3.5-397B-A17B et ses dérivés, dont la version « heretic » débridée) en TEXTE,
écrite contre l'interface de calcul F seulement (lot G1). Réutilise les blocs de qwen35.py (couches GDN, attention
complète à porte, dimensions, états, retour arrière) ; seul le FFN change : un bloc d'experts lu sur le SSD.

  Qwen35Moe           l'Architecture, inscrite pour general.architecture = « qwen35moe »
  diagnostic(gguf)    None si le fichier est lisible, sinon la raison en français (en-tête seulement)
  dimensions(meta)    (qwen35.Dimensions, DimensionsMoe) lues dans l'en-tête

Une couche principale l (sémantique de transformers, Qwen3_5MoeDecoderLayer ; llama.cpp, lu pour comprendre) :
  x ← x + mélangeur(rms_norm(x, attn_norm))                    GDN ou attention complète à porte, comme qwen35
  h = rms_norm(x, post_attention_norm)
  p = softmax(ffn_gate_inp · h) sur les N experts (512) ; les k plus grands (10) ; poids w = p / Σ p (choisis)
  x ← x + Σ w · down_e(silu(gate_e · h) ⊙ up_e · h)            experts ffn_{gate,up,down}_exps
        + σ(ffn_gate_inp_shexp · h) · down_s(silu(gate_s · h) ⊙ up_s · h)      expert partagé (ffn_*_shexp)
Le routeur (F32 dans le fichier) et la porte de l'expert partagé sont calculés en float32 exact (« lin_exact » : sur
F-mlx, produit float32 sans TF32 au-delà de 16 jetons ; le choix des experts ne doit pas dépendre d'un arrondi).

Experts (mode choisi au chargement, attribut experts_en_ram : None = automatique) :
  ram   les tenseurs ffn_*_exps chargés par F.poids (miniatures, petits modèles) : ids = numéros d'experts ;
  ssd   experts_ssd.ExpertsSSD : une arène d'experts (LRU), lue sur le SSD à la demande ; ids = PLACES de l'arène.
        Le budget de l'arène : Plan.budget_experts_gio, sinon experts_ssd.budget_par_defaut selon Plan.memoire.

Génération (1 jeton) en mode ssd, pour chaque couche :
  1. puce : mélangeur, norme, routeur, softmax, top-k ; un seul point d'attente (vers_numpy des k numéros) ; l'expert
     partagé part vers la puce juste derrière le routeur et se calcule pendant l'attente ;
  2. processeur : places des k experts (cache.demander) ; les absents sont lus sur le SSD par 16 fils ;
  3. recouvrement (réglage `recouvrement`) : les experts déjà en mémoire sont calculés tout de suite, pendant que les
     absents se lisent ; les absents ensuite ;
  4. anticipation (réglage `anticipation` = n > 0) : le routeur de la couche l + 1 appliqué à h (entrée du MoE de la
     couche l) donne les experts probables de l + 1 ; les n plus probables absents sont lus en fond (priorité basse),
     dans des places hors du LRU.
Lecture d'un prompt : couche par couche (tous les jetons passent la couche l avant la couche l + 1 : les experts de
chaque couche ne sont lus qu'une fois), le mélangeur par morceaux de `morceau` jetons ; les experts de la couche par
l'union de leurs choix, en groupes qui tiennent dans le cache (capacité de la classe), « moe_places » sur F-mlx
(seuls les experts utilisés sont déquantifiés).

État d'une séquence : celui de qwen35 (EtatCouches, états GDN et caches KV par paliers). Pas de tête MTP dans les
fichiers connus (aucune couche nextn) ; une couche nextn serait ignorée (mtp_raison).
"""
from __future__ import annotations

import functools
import os
import time
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS
from . import EtatCouches, Plan, inscrire, qwen35
from .qwen35 import DECALAGE, MORCEAU, MORCEAU_PUCE, Qwen35, _Couche, _court

ARCH = "qwen35moe"
GIO = 1 << 30
_DENSES = qwen35._DENSES | {"ffn_gate_inp_shexp.weight"}
_EXPERTS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
ANTICIPATION = 4                  # experts de la couche suivante lus d'avance par couche (0 : pas d'anticipation).
                                  # Qwen3.5-397B entier, A/B entrelacé (28/11/2026, arène de 14 Gio) : recouvrement seul
                                  # 4,47 mots/s, avec 4 anticipés 5,13 à 5,31, avec 8 4,90 (trop de lectures perdues)
RECOUVREMENT = True               # génération : experts déjà en mémoire calculés pendant la lecture des absents
                                  # (397B : 4,14 → 4,47 mots/s)
NT_EXPERTS = 8                    # jusque-là, F.moe direct sur les places (noyaux de génération) ; au-delà, moe_places
ADOPTES = 8                       # lecture d'un prompt : experts de ses ADOPTES derniers jetons gardés « récents » dans le
                                  # LRU (les premiers mots de la réponse les reprennent) ; les autres y entrent « anciens »
SEUIL_COUCHE_SUIVANTE = 256       # prompt d'au moins ce nombre de jetons : les experts absents de la couche suivante
                                  # sont lus en fond pendant le calcul de la couche (presque tous y serviront)


@dataclass(frozen=True)
class DimensionsMoe:
    """Le bloc d'experts : N experts, k actifs, largeur d'un expert et de l'expert partagé (0 : sans)."""
    experts: int
    actifs: int
    ff_expert: int
    ff_partage: int


def _cle(meta: dict, nom: str):
    return meta.get(f"{ARCH}.{nom}")


def dimensions(meta: dict) -> tuple[qwen35.Dimensions, DimensionsMoe]:
    """Dimensions de l'en-tête, vérifiées entre elles ; ModeleNonPrisEnCharge (en français) sinon. Le mélangeur est
    celui de qwen35 : ses clés sont relues par qwen35.dimensions sous leur nom qwen35.*."""
    if meta.get("general.architecture") != ARCH:
        raise ModeleNonPrisEnCharge(f"general.architecture = {meta.get('general.architecture')!r}, « {ARCH} » attendu")
    vals = {}
    for nom in ("expert_count", "expert_used_count", "expert_feed_forward_length"):
        v = _cle(meta, nom)
        if v is None or isinstance(v, (list, tuple)) or int(v) != v or int(v) < 1:
            raise ModeleNonPrisEnCharge(f"qwen35moe : {ARCH}.{nom} = {v!r}, entier ≥ 1 attendu")
        vals[nom] = int(v)
    partage = _cle(meta, "expert_shared_feed_forward_length")
    partage = int(partage) if partage is not None else 0
    N, k, Fe = vals["expert_count"], vals["expert_used_count"], vals["expert_feed_forward_length"]
    if k > N:
        raise ModeleNonPrisEnCharge(f"qwen35moe : {k} experts actifs pour {N}")
    if _cle(meta, "expert_gating_func") not in (None, 1):
        raise ModeleNonPrisEnCharge(f"qwen35moe : expert_gating_func = {_cle(meta, 'expert_gating_func')!r} "
                                    f"(seule la softmax, 1, est prise en charge)")
    # Les clés du mélangeur, relues par qwen35 (même sémantique) ; feed_forward_length : l'expert partagé
    meta2 = {("qwen35." + c[len(ARCH) + 1:] if c.startswith(ARCH + ".") else c): v for c, v in meta.items()}
    meta2["general.architecture"] = "qwen35"
    meta2.setdefault("qwen35.feed_forward_length", partage or Fe)
    try:
        d = qwen35.dimensions(meta2)
    except ModeleNonPrisEnCharge as e:
        raise ModeleNonPrisEnCharge(str(e).replace("qwen35 :", "qwen35moe :").replace("qwen35.", f"{ARCH}.")) from None
    return d, DimensionsMoe(N, k, Fe, partage)


def formes(d: qwen35.Dimensions, m: DimensionsMoe, gdn: bool) -> dict[str, tuple[int, ...]]:
    """Formes attendues (ordre NumPy) des tenseurs d'une couche principale."""
    f = {c: v for c, v in d.formes(gdn).items() if not c.startswith("ffn_")}
    E, N, Fe, Fs = d.plongement, m.experts, m.ff_expert, m.ff_partage
    f.update({"ffn_gate_inp.weight": (N, E), "ffn_gate_exps.weight": (N, Fe, E), "ffn_up_exps.weight": (N, Fe, E),
              "ffn_down_exps.weight": (N, E, Fe)})
    if Fs:
        f.update({"ffn_gate_inp_shexp.weight": (E,), "ffn_gate_shexp.weight": (Fs, E), "ffn_up_shexp.weight": (Fs, E),
                  "ffn_down_shexp.weight": (E, Fs)})
    return f


def _forme(t) -> tuple[int, ...]:
    return tuple(int(x) for x in reversed(t.dims))


def diagnostic(gguf) -> str | None:
    """None si ce GGUF qwen35moe est lisible par Qwen35Moe, sinon la raison en français. N'ouvre que l'en-tête : sûr
    sur un fichier de 130 Go (gguf.ouvrir(chemin, leger=True) suffit)."""
    try:
        d, m = dimensions(gguf.meta)
    except ModeleNonPrisEnCharge as e:
        return str(e)
    T = gguf.tenseurs
    problemes: list[str] = []
    plong = T.get("token_embd.weight")
    if plong is None or len(plong.dims) != 2 or plong.dims[0] != d.plongement:
        return "qwen35moe : token_embd.weight absent ou de largeur différente de embedding_length"
    V = int(plong.dims[1])

    def verifier(nom: str, forme: tuple[int, ...]) -> None:
        t = T.get(nom)
        if t is None:
            problemes.append(f"tenseur {nom} absent")
        elif _forme(t) != forme:
            problemes.append(f"{nom} de forme {_forme(t)}, {forme} attendue")
        elif t.nom_type not in DECODEURS:
            problemes.append(f"{nom} au format {t.nom_type}, non pris en charge")

    verifier("token_embd.weight", (V, d.plongement))
    verifier("output_norm.weight", (d.plongement,))
    if "output.weight" in T:
        verifier("output.weight", (V, d.plongement))
    for l in range(d.couches):
        b = f"blk.{l}."
        gdn = f"{b}attn_qkv.weight" in T
        if not gdn and f"{b}attn_q.weight" not in T:
            problemes.append(f"couche {l} : ni attn_qkv (GDN) ni attn_q (attention)")
            continue
        if gdn != d.est_gdn(l):
            problemes.append(f"couche {l} : {'GDN' if gdn else 'attention'}, alors que full_attention_interval = "
                             f"{d.intervalle} en fait une couche {'GDN' if d.est_gdn(l) else 'd’attention'}")
        attendues = formes(d, m, gdn)
        for cle, forme in attendues.items():
            t = T.get(b + cle)
            if cle == "ssm_norm.weight" and t is not None and _forme(t) == (d.tetes_v, d.dim_v):
                forme = (d.tetes_v, d.dim_v)
            verifier(b + cle, forme)
        autres = sorted(n[len(b):] for n in T if n.startswith(b) and n[len(b):] not in attendues)
        if autres:
            problemes.append(f"couche {l} : tenseurs inattendus {', '.join(autres)}")
    hors = sorted(n for n in T if not n.startswith("blk.") and n not in qwen35._GLOBAUX)
    if hors:
        problemes.append(f"tenseurs inattendus {', '.join(hors)}")
    if problemes:
        return "qwen35moe : " + " ; ".join(problemes[:6]) + (f" (et {len(problemes) - 6} autres)"
                                                             if len(problemes) > 6 else "")
    return None


def octets_experts(gguf, couches: int) -> tuple[int, int]:
    """(octets des experts routés, octets du reste lu en mémoire) des `couches` premières couches."""
    exp = dense = 0
    for nom, t in gguf.tenseurs.items():
        if nom.startswith("blk."):
            l = int(nom.split(".")[1])
            if l >= couches:
                continue
            if nom.endswith("_exps.weight"):
                exp += t.nb_octets
                continue
        dense += t.nb_octets
    return exp, dense


@inscrire(ARCH)
class Qwen35Moe(Qwen35):
    """qwen35moe en texte, contre F (voir l'en-tête du module)."""

    noms = ()
    experts_en_ram: bool | None = None      # None : automatique (RAM si tout le modèle tient dans le budget)
    anticipation: int = ANTICIPATION
    recouvrement: bool = RECOUVREMENT
    mode_lecture: str = "exact"             # experts_ssd : « exact » ou « decoupe » (alignée sur 16 Kio)
    fils_lecture: int = 16
    min_places: int | None = None           # places au moins par classe du cache (None : experts_ssd.MIN_PLACES)
    adoptes: int = ADOPTES                  # 0 : les experts d'un prompt entrent tous « récents » dans le LRU
    prechauffage: bool = True               # cache rempli au chargement d'après moteur/profils/<nom>.npy s'il existe
    politique: str = "lru"                  # remplacement dans le cache : « lru » ou « mixte » (experts_ssd)
    seuil_anticipation: float = 0.0         # anticipation : probabilité prédite minimale (0 : les plus probables, sans
                                            # seuil)
    prediction: str = "x"                   # anticipation : « x » (résidu normé avec les gains de la couche suivante) ou
                                            # « h » (entrée du MoE de la couche en cours)

    def __init__(self) -> None:
        super().__init__()
        self.moe: DimensionsMoe | None = None
        self.experts = None
        self.budget_experts_gio: float | None = None
        self.trace: list | None = None      # (couche, ids (T, k) np) de chaque routage, si une liste (mesures)
        self._en_vol = None                 # experts de la couche en cours, tenus jusqu'au point d'attente suivant
        self.chrono: dict | None = None     # si un dictionnaire : temps d'attente de la puce par couche (mesures)
        self.predictions: list | None = None  # (couche, experts prédits par ordre de probabilité), si une liste
        self.prediction_relevee = 0         # prédire (et relever) ce nombre d'experts même sans anticipation

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ValueError("qwen35moe se calcule par l'interface F : donner un backend (calcul.charger())")
        raison = diagnostic(gguf)
        if raison:
            raise ModeleNonPrisEnCharge(raison)
        self.F, self.plan = F, replace(plan) if plan is not None else Plan()
        d, m = dimensions(gguf.meta)
        self.dim, self.moe = d, m
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.contexte_max = d.contexte
        self.capacite_max = max(1, min(int(self.plan.contexte), d.contexte))
        self.instantanes = 2 if self.plan.memoire == "econome" else 4
        if getattr(F, "nom", "") == "mlx" and self.morceau == MORCEAU:
            self.morceau = MORCEAU_PUCE
        self._lin_groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
        self._porte_haut = F.noyau("porte_haut", lambda x, porte, haut, act: F.swiglu(F.lin(x, porte), F.lin(x, haut)))
        self._entree_porte = F.noyau("entree_porte_qwen35", functools.partial(qwen35.entree_porte_generique, F))
        self._lin_exact = F.noyau("lin_exact", lambda x, w: F.lin(x, w))
        self._moe_places = F.noyau("moe_places", self._moe_places_generique)
        self.emb = F.poids(gguf, "token_embd.weight")
        self.vocabulaire = F.forme(self.emb)[0]
        self.sortie = F.poids(gguf, "output.weight") if "output.weight" in gguf.tenseurs else self.emb
        self.norme_sortie = F.poids(gguf, "output_norm.weight", dense=True)
        # Mode des experts et budget
        exp, dense = octets_experts(gguf, d.couches)
        self._octets_denses = dense
        budget = self.plan.budget_experts_gio
        if budget is None:
            from ..experts_ssd import budget_par_defaut
            budget = budget_par_defaut(dense, self.plan.memoire) / GIO
        en_ram = self.experts_en_ram
        env = os.environ.get("LUMEN_EXPERTS", "").strip().lower()
        if en_ram is None and env in ("ram", "ssd"):
            en_ram = env == "ram"
        if en_ram is None:
            en_ram = exp <= budget * GIO
        self.experts_en_ram = bool(en_ram)
        self.budget_experts_gio = None if en_ram else float(budget)
        self.couches = []
        for l in range(d.couches):
            b, gdn = f"blk.{l}.", d.est_gdn(l)
            p = {}
            for cle in formes(d, m, gdn):
                if cle in _EXPERTS and not en_ram:
                    continue
                # (porte de l'expert partagé ffn_gate_inp_shexp : vecteur (E,) f32, dans _DENSES ; rien de paresseux
                # n'est créé ici : un tableau MLX paresseux de ce fil ne se calculerait pas dans celui d'une requête)
                p[_court(cle)] = F.poids(gguf, b + cle, dense=cle in _DENSES)
            if en_ram:
                p["exps"] = (p.pop("ffn_gate_exps"), p.pop("ffn_up_exps"), p.pop("ffn_down_exps"))
            self.couches.append(_Couche(gdn, p))
        self.a_attention = any(not c.gdn for c in self.couches)
        self.couches_mtp, self.mtp, self.crochet_mtp = [], None, None
        self.mtp_raison = ("couches nextn présentes mais pas encore lues pour qwen35moe" if d.mtp
                           else "pas de couche MTP (nextn_predict_layers = 0)")
        if not en_ram:
            from ..experts_ssd import ExpertsSSD
            self._regler_memoire(dense + budget * GIO)
            reglages = {} if self.min_places is None else {"min_places": self.min_places}
            self.experts = ExpertsSSD(F, gguf, range(d.couches), int(budget * GIO), fils=self.fils_lecture,
                                      mode_lecture=self.mode_lecture, profil=self._profil(),
                                      politique=self.politique, **reglages)
        else:
            self.experts = None

    def _regler_memoire(self, octets: float) -> None:
        """F-mlx (extension « regler_memoire », sans effet ailleurs) : réserve de tampons libres de MLX bornée dans les
        deux modes ; partie dense et arène des experts câblées en mode rapide seulement (même règle que qwen35, lot
        O3a ; en econome, rien de plus que le minimum de l'extension n'est câblé)."""
        cable = int(octets) if self.plan.memoire == "rapide" else 0
        self.F.noyau("regler_memoire", lambda o, p: None)(cable, qwen35.POOL_PUCE)

    def _profil(self):
        """Profil d'usage des experts (moteur/profils/<nom>.npy, comme Flash-Next), s'il existe."""
        if not self.chemin or not self.prechauffage:
            return None
        try:
            from ..preparation import chemin_profil
            p = chemin_profil(self.chemin)
            return np.load(p) if p.exists() else None
        except (OSError, ValueError, ImportError):
            return None

    def fermer(self) -> None:
        if self.experts is not None:
            self.experts.fermer()
            self.experts = None
        super().fermer()

    def changer_memoire(self, memoire: str) -> dict:
        """« econome » : arène d'experts plus petite et 2 instantanés ; « rapide » : la plus grande arène qui ne fait
        pas échanger macOS et 4 instantanés. Sans recharger : les experts les plus récents sont gardés."""
        sortie = super().changer_memoire(memoire)
        if self.experts is not None and self.plan.budget_experts_gio is None:
            from ..experts_ssd import budget_par_defaut
            budget = budget_par_defaut(self._octets_denses, memoire)
            sortie.update(self.redimensionner_experts(budget))
            self.budget_experts_gio = budget / GIO
            sortie["budget_experts_gio"] = round(self.budget_experts_gio, 2)
        return sortie

    def redimensionner_experts(self, octets: int) -> dict:
        """Nouvelle taille d'arène (experts_ssd.redimensionner), la mémoire câblée relevée AVANT d'allouer une arène plus
        grande (sinon une partie de la nouvelle arène n'est pas câblée et la puce la lit plus lentement) et ramenée
        ensuite à sa juste valeur."""
        ex = self.experts
        self._regler_memoire(self._octets_denses + max(int(octets), ex.octets_arene))
        sortie = ex.redimensionner(int(octets))
        self._regler_memoire(self._octets_denses + ex.octets_arene)
        return sortie

    # ---------- calcul

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        if images:
            raise ValueError("qwen35moe : pas de vision (aucun projecteur pour ce modèle)")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : jeton hors du vocabulaire (0 … {self.vocabulaire - 1})")
        if self.a_attention and etat.longueur + len(ids) > self.capacite_max:
            raise ValueError(f"qwen35moe : {etat.longueur + len(ids)} jetons, au-delà du contexte prévu "
                             f"({self.capacite_max} : Plan.contexte et {ARCH}.context_length)")
        return self._passe(ids, etat, tous_les_logits)

    def _passe(self, ids: list[int], etat: EtatCouches, tous: bool, dernier: bool = True, images=None):
        """Tous les jetons, couche par couche (voir l'en-tête) ; les logits du dernier (ou de tous)."""
        F, d = self.F, self.dim
        T, p0 = len(ids), etat.longueur
        x = F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32)))
        bornes = [(a, min(T, a + self.morceau)) for a in range(0, T, self.morceau)]
        positions = {}
        if self.a_attention:
            decalage = np.int32(etat.extra.get(DECALAGE, 0))
            for a, b in bornes:
                r = np.arange(p0 + a, p0 + b, dtype=np.int32)
                t = r + decalage
                rope = np.stack([t, t, t, np.zeros_like(r)]).astype(np.int32)
                positions[a] = (F.entree(r), F.entree(rope), rope)
        try:
            for l, (couche, c) in enumerate(zip(self.couches, etat.couches)):
                p = couche.p
                if len(bornes) == 1:
                    x = self._melange(x, p, c, couche.gdn, p0, positions.get(0))
                else:
                    morceaux = []
                    for a, b in bornes:
                        morceaux.append(self._melange(F.vue(x, 0, a, b), p, c, couche.gdn, p0 + a, positions.get(a)))
                        F.calculer(morceaux[-1], *[v for v in c.values() if v is not None])
                    x = F.concat(morceaux, 0)
                h = F.rms_norm(x, p["post_attention_norm"], eps=d.eps)
                x = F.add(x, self._bloc_moe(l, h, p, x))
            etat.longueur += T
            etat.ids.extend(ids)
            if not tous:
                x = F.vue(x, 0, T - 1, T)
            logits = F.lin(F.rms_norm(x, self.norme_sortie, eps=d.eps), self.sortie)
            F.calculer(logits, *self._tenseurs(etat))
        finally:
            self._en_vol = None
            if self.experts is not None:
                self.experts.liberer()
        return F.vers_numpy(logits)

    def _melange(self, x, p: dict, c: dict, gdn: bool, p0: int, positions):
        """x + mélangeur(rms_norm(x, attn_norm)) pour un morceau de jetons (couche GDN ou attention de qwen35)."""
        h = self.F.rms_norm(x, p["attn_norm"], eps=self.dim.eps)
        y = self._gdn(h, p, c) if gdn else self._attention(h, p, c, p0, positions)
        return self.F.add(x, y)

    # ---------- bloc d'experts

    def _routeur(self, h, p: dict):
        """Logits du routeur, en float32 exact."""
        return self._lin_exact(h, p["ffn_gate_inp"])

    def _partage(self, h, p: dict):
        """σ(ffn_gate_inp_shexp · h) · down_s(silu(gate_s · h) ⊙ up_s · h), ou None sans expert partagé."""
        if "ffn_gate_shexp" not in p:
            return None
        F = self.F
        T = F.forme(h)[0]
        porte = F.sigmoid(F.reshape(F.sum(F.mul(h, p["ffn_gate_inp_shexp"])), (T, 1)))   # (T, 1), float32 exact
        f = self._porte_haut(h, p["ffn_gate_shexp"], p["ffn_up_shexp"], "silu")
        return F.mul(F.lin(f, p["ffn_down_shexp"]), porte)

    def _bloc_moe(self, l: int, h, p: dict, x=None):
        F, m = self.F, self.moe
        T = F.forme(h)[0]
        logits = self._routeur(h, p)
        probs = F.softmax(logits)
        ids = F.top_k(probs, m.actifs)                                          # (T, k), plus probable d'abord
        w = F.gather(probs, ids)
        w = F.div(w, F.reshape(F.sum(w), (T, 1)))
        pred = None
        ex = self.experts
        kp = max(self.anticipation, self.prediction_relevee)
        if ex is not None and kp > 0 and T == 1 and l + 1 < len(self.couches):
            q = self.couches[l + 1].p
            # Entrée du routeur l + 1 estimée : le résidu de la couche l (avant ses experts) normé avec les gains de la
            # couche l + 1 (prediction="x"), ou h tel quel (normé avec les gains de la couche l : prediction="h")
            hp = h if self.prediction == "h" or x is None else F.rms_norm(x, q["post_attention_norm"], eps=self.dim.eps)
            lp = self._routeur(hp, q)
            pred = F.top_k(lp, min(m.experts, max(m.actifs, kp)))
            if self.seuil_anticipation > 0:
                pred = (pred, F.gather(F.softmax(lp), pred))                  # probabilités prédites, même ordre
        attendus = [ids, w] + ([] if pred is None else list(pred) if isinstance(pred, tuple) else [pred])
        F.calculer_async(*attendus)                                             # le routeur d'abord…
        partage = self._partage(h, p)
        if partage is not None:
            F.calculer_async(partage)                                           # … l'expert partagé pendant l'attente
        t0 = time.perf_counter() if self.chrono is not None else 0.0
        I = np.asarray(F.vers_numpy(ids), dtype=np.int64)                       # point d'attente de la couche
        if self.chrono is not None:
            self.chrono["attente_puce_s"] = self.chrono.get("attente_puce_s", 0.0) + time.perf_counter() - t0
        # Le résultat du bloc précédent, tenu jusqu'ici, est maintenant calculé et gardé (F-ggml ne garde que les
        # tenseurs que le Python tient : sans cela, un nœud d'experts pouvait être recalculé plus tard, après que ses
        # places de l'arène avaient été réécrites ; vu sur ggml-cpu, cache de 8 places)
        self._en_vol = None
        if self.trace is not None:
            self.trace.append((l, I.copy()))
        if ex is None:
            y = F.moe(h, p["exps"], F.entree(I.astype(np.int32)), w)
        else:
            ex.liberer()                    # tout ce qui précède le routeur est calculé (file de la puce dans l'ordre)
            y = self._experts_ssd(l, h, I, w, pred)
            self._en_vol = y
        return y if partage is None else F.add(y, partage)

    def _experts_ssd(self, l: int, h, I: np.ndarray, w, pred):
        F, ex = self.F, self.experts
        T, k = I.shape
        poids = ex.poids(l)
        uniques = np.unique(I)
        if len(uniques) > ex.capacite(l):
            return self._par_groupes(l, h, I, w, uniques)
        if T > NT_EXPERTS:                                                     # prompt : l'union, une seule fois
            chauds = np.unique(I[-self.adoptes:]) if self.adoptes else None
            places_u = ex.places(l, uniques, chauds=chauds).astype(np.int32)
            if T >= SEUIL_COUCHE_SUIVANTE and l + 1 < len(self.couches):
                suivante = np.argsort(-ex.usage[l + 1], kind="stable")          # les plus demandés d'abord
                ex.anticiper(l + 1, suivante, ex.nombre, maximum=ex.nombre)
            locaux = np.searchsorted(uniques, I).astype(np.int32)
            return self._moe_places(h, poids, places_u, locaux, w)
        dem = ex.demander(l, I)
        if pred is not None:
            pv = None
            if isinstance(pred, tuple):
                pred, pv = pred
                pv = np.asarray(F.vers_numpy(pv)).reshape(-1)
            P = np.asarray(F.vers_numpy(pred)).reshape(-1)
            if self.predictions is not None:
                self.predictions.append((l + 1, P.copy()))
            if self.anticipation > 0:
                # seuil : seuls les experts que le routeur l + 1 estime assez probables (moins de lectures perdues)
                ex.anticiper(l + 1, P if pv is None else P[pv >= self.seuil_anticipation], self.anticipation)
        prets = dem.prets.reshape(-1)
        if T == 1 and self.recouvrement and prets.any() and not prets.all():
            # les experts déjà en mémoire partent vers la puce pendant que les absents se lisent
            ok, ko = np.nonzero(prets)[0], np.nonzero(~prets)[0]
            places = dem.places.reshape(1, k)
            y1 = F.moe(h, poids, F.entree(places[:, ok]), F.gather(w, F.entree(ok[None].astype(np.int32))))
            F.calculer_async(y1)
            dem.attendre()
            y2 = F.moe(h, poids, F.entree(places[:, ko]), F.gather(w, F.entree(ko[None].astype(np.int32))))
            return F.add(y1, y2)
        dem.attendre()
        return F.moe(h, poids, F.entree(dem.places.astype(np.int32)), w)

    def _par_groupes(self, l: int, h, I: np.ndarray, w, uniques: np.ndarray):
        """Union des choix plus grande que ce que la classe peut épingler : les experts par groupes, chaque groupe
        calculé (F.calculer) avant que ses places ne soient rendues ; les choix hors du groupe ont un poids nul."""
        F, ex = self.F, self.experts
        poids = ex.poids(l)
        acc = None
        reste = list(uniques)
        while reste:
            n = max(1, ex.capacite(l))
            groupe, reste = np.asarray(reste[:n]), reste[n:]
            places = ex.places(l, groupe, chauds=np.unique(I[-self.adoptes:]) if self.adoptes else None).astype(np.int32)
            dans = np.isin(I, groupe)
            locaux = np.where(dans, np.searchsorted(groupe, I).clip(0, len(groupe) - 1), 0).astype(np.int32)
            wg = F.mul(w, F.entree(dans.astype(np.float32)))
            y = self._moe_places(h, poids, places, locaux, wg)
            acc = y if acc is None else F.add(acc, y)
            F.calculer(acc)
            ex.liberer()
        return acc

    def _moe_places_generique(self, h, poids, places_u, locaux, w):
        """Contrat « moe_places » : Σ_r w[t, r] · expert(places_u[locaux[t, r]])(h_t), experts aux places de poids.
        Repli : F.moe sur les places (les backends qui lisent seulement les experts choisis : numpy, ggml)."""
        F = self.F
        places = np.asarray(places_u, dtype=np.int32)[np.asarray(locaux)]
        return F.moe(h, poids, F.entree(places), w)


__all__ = ["ARCH", "DimensionsMoe", "Qwen35Moe", "diagnostic", "dimensions", "formes", "octets_experts"]
