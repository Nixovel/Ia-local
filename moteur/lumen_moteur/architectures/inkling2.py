# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Inkling 2 « à boucle » (general.architecture = inkling2_loop : Inkling-2-Mini, 128 experts de 1,8 milliard), texte
seulement, écrit UNE fois contre l'interface de calcul F (calcul/interface.py) : docs/multiplateforme.md, lot A5.
La vision (projecteur à part, lot V3) n'est pas lue : des tenseurs « v.* », « mm.* » ou « a.* » dans le fichier sont
ignorés, et avancer refuse des images.

Sémantique relue (pour comprendre, sans recopier) dans llama.cpp, src/models/inkling2.cpp et inkling2-loop.cpp : c'est
le llama-server qu'Ollama 0.40.18 lance pour ce modèle (ses messages d'erreur inkling2 sont les mêmes).

Notations : E plongement, H têtes de q, Hkv têtes kv, D dimension d'une tête (q, k et v), K = shortconv.l_cache,
R = attention.relative_length, W = attention.sliding_window, rms(x) = x / √(moyenne(x²) + ε).

Entrée : x = rms(token_embd[ids]) ⊙ token_embd_norm. Pas de RoPE : les positions passent par le biais relatif.

Couches visitées : le prélude [0, début), puis le cœur [début, fin) parcouru loop.count fois, puis [fin, L). Chaque
visite a sa « case » : ses caches K et V et ses quatre états de convolution (la case = la couche au premier tour,
L + (tour − 1)·(fin − début) + (couche − début) ensuite), les poids de la couche physique étant partagés.

Requêtes de résidu (attn_res, blocs de B = attn_res.block_size couches) : `blocs` est la liste des flux de résidu
achevés. mélange(blocs, x, Q) = Σ_s softmax_s(Q·ŝ / √E) ŝ sur les états ŝ = rms(s) (sans gain, ε = 1e-6) des blocs et
de x : une attention sur la profondeur, une sortie par ligne de Q.

Une visite de la couche physique c (case s), sur x :
  entrées q, k, v = x (c = 0), sinon mélange(blocs, x, attn_res_query) : une requête (couche à fenêtre) ou trois
                    (couche à attention complète : une pour q, k et v)
  tours ≥ 2 du cœur : chaque entrée j passe par son contrôleur, avec le message m_j (voir plus bas) :
                    porte = lin(rms(e) ‖ rms(m_j), ctrl_down) ; e ← e − tanh(lin(porte, ctrl_forget)) ⊙ e
                                                                   + tanh(lin(porte, ctrl_gain)) ⊙ m_j
  normes            fenêtre : rms ⊙ attn_norm ; complète : attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm
  q = écrêter(lin(eq, attn_q) ⊙ attn_q_clip, qk_clip)       écrêter(x, t) = t·x / max(|x|, t), par tête
  k = écrêter(conv(lin(ek, attn_k), attn_k_conv, prises k), qk_clip)
  v = rms(conv(lin(ev, attn_v), attn_v_conv, prises v)) par tête, sans gain
  r = écrêter(lin(eq, attn_rel) ⊙ attn_rel_clip, relative_clip)                     (T, H, R)
  couche complète : q et r multipliés par τ(p) = 1 + α·log(max(1, (p + 1)/plancher))  (log_scale_floor, _alpha)
  puits t = lin(eq, attn_sink_proj) (T, H), un logit de puits PAR REQUÊTE et par tête
  score(i, j) = q_i·k_j / √D + r_i·attn_rel_bias[d] si 0 ≤ d = p_i − p_j < étendue, sinon + 0 ; étendue = W (fenêtre)
                ou attention.relative_extent (complète) ; fenêtre : visible si d < W
  o_i = Σ_j e^score v_j / (e^t + Σ_j e^score)
  a = conv(lin(o ⊙ σ(lin(eq, attn_gate)), attn_output), attn_post_conv)
  si c mod B = 0 : x (l'entrée de la couche) rejoint les blocs et a commence un nouveau flux ; sinon a ← x + a
  f = mélange(blocs, a, ffn_res_query) ; tours ≥ 2 : contrôleur « ffn » ; f = rms(f) ⊙ ffn_norm
  experts : p = σ(lin(f, ffn_gate_inp)) ; choix = top-k(p + exp_probs_b) ; poids = p[choix] / Σ × expert_weights_scale
            sortie = Σ poids · bas_e(situ(porte_e f, haut_e f)), porte et haut dans ffn_gate_up_exps
            situ(g, u) = β·tanh(g/β)·σ(g) · βl·tanh(u/βl)     (activation.situ_beta, situ_linear_beta)
  x = a + conv(sortie, ffn_post_conv)

conv(y, w, prises) : convolution causale courte en profondeur sur les K − 1 entrées précédentes (état de la case) et
y, plus, aux couches complètes, des prises dépendant de l'entrée : Σ_lag lin(e, attn_*_conv_proj)[t, tête, lag] ·
y_{t − lag} ; puis (y + conv) / √(K·(2 si prises, sinon 1) + 1).

Boucle : au tour n ≥ 2 on repart de la sortie du prélude (et de ses blocs) ; le message de chaque couche du cœur est
mélange(banque, sortie, loop_msg_query) (quatre lignes : q, k, v, ffn), banque = les blocs du tour précédent après
le premier bloc du cœur, sortie = sa sortie.

Sortie : rms(mélange(blocs, x, output_res_query)) ⊙ output_norm → output.weight → 30·tanh(z/30)
(final_logit_softcapping), limités aux vocab_size_unpadded premiers jetons (la table est bourrée jusqu'à vocab_size).

État (architectures.EtatCouches) : une entrée par case : caches K et V (F.cache_kv, Plan.type_kv), et états cK, cV,
cA, cF des quatre convolutions. Les caches des couches à fenêtre sont CIRCULAIRES (W + morceau positions au plus : la
position p va à la ligne p mod capacité) ; ceux des couches complètes grandissent par paliers jusqu'au contexte. Les
longs prompts sont lus par morceaux de `morceau` jetons (512).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from ..calcul.interface import Poids, octets_attendus
from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS
from . import Architecture, ArchitectureInconnue, EtatCouches, Plan, inscrire
from .inkling2_ops import VIDE, attention_biais_indexe, indices_relatifs, moe_situ, tau_np

PAS_CACHE = 256        # palier de capacité des caches K et V, en jetons
MORCEAU = 512          # jetons par passe dans une lecture de prompt
RELAIS_PUCE = 2        # génération sur F-mlx : F.calculer_async toutes les 2 visites de couche (voir Inkling2.charger)
NUMPY_MAX_OCTETS = 2_000_000_000   # au-delà, la référence numpy refuse le modèle
TYPES_KV = ("f16", "f32", "q8_0")
EPS_MELANGE = 1e-6     # rms des états mélangés et des entrées des contrôleurs (constante de llama.cpp)
CONTROLES = ("q", "k", "v", "ffn")              # ordre des lignes de loop_msg_query (LOOP_CTRL_* de llama.cpp)
PREFIXES_VISION = ("v.", "mm.", "a.")           # tenseurs d'un projecteur fusionné : ignorés (lot V3)
CONVS = ("cK", "cV", "cA", "cF")                # états des convolutions courtes d'une case


@dataclass(frozen=True)
class Hyper:
    """Hyperparamètres d'un GGUF inkling2_loop, lus dans l'en-tête et vérifiés contre les tenseurs."""

    couches: int                  # couches physiques L
    plongement: int               # E
    tetes: int                    # H
    tetes_kv: int                 # Hkv
    dim_tete: int                 # D (q, k et v)
    experts: int
    experts_actifs: int
    ff_expert: int                # largeur de la porte (et du haut) d'un expert
    vocab_bourre: int             # vocab_size : lignes de token_embd et output
    vocabulaire: int              # vocab_size_unpadded : jetons du tokeniseur, largeur des logits
    contexte: int
    eps: float
    fenetre: int                  # W
    glissantes: tuple[bool, ...]  # par couche physique : attention à fenêtre (True) ou complète
    noyau: int                    # K
    bloc: int                     # B
    relatif: int                  # R
    etendue: int                  # attention.relative_extent (couches complètes)
    qk_clip: float
    rel_clip: float
    log_plancher: int
    log_alpha: float
    situ_beta: float
    situ_lineaire: float
    echelle_experts: float
    plafond: float                # final_logit_softcapping (0 : aucun)
    debut: int                    # loop.start
    fin: int                      # loop.end
    tours: int                    # loop.count
    rang: int                     # loop.gate_rank

    @property
    def cases(self) -> int:
        """Cases de cache : les couches physiques, plus le cœur répété pour chaque tour suivant."""
        return self.couches + (self.tours - 1) * (self.fin - self.debut)

    def visites(self) -> list[tuple[int, int, int]]:
        """(case, couche physique, tour) dans l'ordre du calcul."""
        v = [(c, c, 0) for c in range(self.debut)]
        for tour in range(self.tours):
            for c in range(self.debut, self.fin):
                case = c if tour == 0 else self.couches + (tour - 1) * (self.fin - self.debut) + (c - self.debut)
                v.append((case, c, tour))
        return v + [(c, c, 0) for c in range(self.fin, self.couches)]

    def physique(self, case: int) -> int:
        return case if case < self.couches else self.debut + (case - self.couches) % (self.fin - self.debut)


def _refus(meta: dict, message: str) -> ModeleNonPrisEnCharge:
    nom = meta.get("general.name") or meta.get("general.architecture") or "?"
    return ModeleNonPrisEnCharge(f"{nom} : {message}")


def lire_hyper(gguf) -> Hyper:
    """
    Lit et vérifie les hyperparamètres de `gguf` (la lecture légère suffit : clés et dimensions des tenseurs, jamais
    les poids). Refuse par ModeleNonPrisEnCharge, en français : clé ou tenseur obligatoire absent, forme ou valeur
    incohérente, format que quants.py ne décode pas, ce qui n'est pas encore calculé (têtes variables d'une couche à
    l'autre, MTP).
    """
    m = gguf.meta
    arch = str(m.get("general.architecture", ""))
    if arch != "inkling2_loop":
        raise ArchitectureInconnue(f"architecture « {arch} » : architectures/inkling2.py lit inkling2_loop")
    a = arch + "."
    t = gguf.tenseurs

    def cle(nom, defaut=None, *, obligatoire=True):
        v = m.get(a + nom, defaut)
        if v is None and obligatoire:
            raise _refus(m, f"clé {a}{nom} absente de l'en-tête (fichier GGUF incomplet)")
        return v

    def entier(nom, defaut=None, *, obligatoire=True, positif=True) -> int:
        v = cle(nom, defaut, obligatoire=obligatoire)
        if isinstance(v, (list, tuple)):
            if not v or len(set(v)) != 1:
                raise _refus(m, f"{a}{nom} varie d'une couche à l'autre ({sorted(set(v))}) : pas encore pris en charge")
            v = v[0]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or (positif and int(v) <= 0):
            raise _refus(m, f"{a}{nom} = {v!r} : entier {'positif ' if positif else ''}attendu")
        return int(v)

    def reel(nom, defaut=None, *, obligatoire=True, positif=True) -> float:
        v = cle(nom, defaut, obligatoire=obligatoire)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or (positif and v <= 0):
            raise _refus(m, f"{a}{nom} = {v!r} : réel fini {'positif ' if positif else ''}attendu")
        return float(v)

    L, E = entier("block_count"), entier("embedding_length")
    H, Hkv = entier("attention.head_count"), entier("attention.head_count_kv")
    D = entier("attention.key_length")
    for nom in ("attention.value_length", "attention.key_length_swa", "attention.value_length_swa"):
        if cle(nom, obligatoire=False) is not None and entier(nom) != D:
            raise _refus(m, f"{a}{nom} = {entier(nom)} ≠ attention.key_length = {D} : pas encore pris en charge")
    if H % Hkv:
        raise _refus(m, f"{H} têtes de requêtes pour {Hkv} têtes kv : il faut un multiple (GQA)")
    N, k = entier("expert_count"), entier("expert_used_count")
    if k > N:
        raise _refus(m, f"{k} experts actifs pour {N} experts")
    Fe = entier("expert_feed_forward_length", cle("feed_forward_length", obligatoire=False))
    Vb, V = entier("vocab_size"), entier("vocab_size_unpadded")
    if V > Vb:
        raise _refus(m, f"vocab_size_unpadded = {V} > vocab_size = {Vb}")
    jetons = m.get("tokenizer.ggml.tokens")
    if jetons is not None and len(jetons) != V:
        raise _refus(m, f"{len(jetons)} jetons dans le tokeniseur pour vocab_size_unpadded = {V}")
    W = entier("attention.sliding_window")
    motif = cle("attention.sliding_window_pattern")
    if not isinstance(motif, (list, tuple)) or len(motif) != L or not all(isinstance(b, bool) for b in motif):
        raise _refus(m, f"{a}attention.sliding_window_pattern : {L} booléens attendus")
    Kc = entier("shortconv.l_cache")
    if not 2 <= Kc <= 64:
        raise _refus(m, f"{a}shortconv.l_cache = {Kc} : entre 2 et 64 attendu")
    B = entier("attn_res.block_size")
    nextn = m.get(a + "nextn_predict_layers")
    if nextn:
        raise _refus(m, f"{nextn} couche(s) MTP : pas encore prises en charge")
    debut, fin, tours, rang = entier("loop.start"), entier("loop.end"), entier("loop.count"), entier("loop.gate_rank")
    variable = bool(cle("loop.varying", False, obligatoire=False))
    if tours < (1 if variable else 2) or not 0 < debut < fin <= L or debut % B or fin % B:
        raise _refus(m, f"boucle [{debut}, {fin}) en {tours} tours, blocs de {B} couches, {L} couches : incohérent")
    h = Hyper(couches=L, plongement=E, tetes=H, tetes_kv=Hkv, dim_tete=D, experts=N, experts_actifs=k, ff_expert=Fe,
              vocab_bourre=Vb, vocabulaire=V, contexte=entier("context_length"),
              eps=reel("attention.layer_norm_rms_epsilon"), fenetre=W, glissantes=tuple(bool(b) for b in motif),
              noyau=Kc, bloc=B, relatif=entier("attention.relative_length"),
              etendue=entier("attention.relative_extent"), qk_clip=reel("attention.qk_clip"),
              rel_clip=reel("attention.relative_clip"), log_plancher=entier("attention.log_scale_floor"),
              log_alpha=reel("attention.log_scale_alpha", positif=False),
              situ_beta=reel("activation.situ_beta"), situ_lineaire=reel("activation.situ_linear_beta"),
              echelle_experts=reel("expert_weights_scale", 1.0, obligatoire=False),
              plafond=reel("final_logit_softcapping", 0.0, obligatoire=False, positif=False),
              debut=debut, fin=fin, tours=tours, rang=rang)
    if h.log_alpha < 0 or h.plafond < 0:
        raise _refus(m, "log_scale_alpha et final_logit_softcapping doivent être positifs ou nuls")

    # Tenseurs : présence, formes (ordre NumPy = dims retournées) et formats
    def exiger(nom, *attendues):
        x = t.get(nom)
        if x is None:
            raise _refus(m, f"tenseur {nom} absent du fichier")
        f = tuple(reversed(x.dims))
        if attendues and f not in attendues:
            raise _refus(m, f"tenseur {nom} de forme {f}, attendu {' ou '.join(map(str, attendues))} d'après l'en-tête")
        if x.nom_type not in DECODEURS:
            raise _refus(m, f"tenseur {nom} au format {x.nom_type}, pas encore décodé (quants.py)")

    exiger("token_embd.weight", (Vb, E))
    exiger("output.weight", (Vb, E))
    for nom in ("token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"):
        exiger(nom, (E,))
    for c in range(L):
        b = f"blk.{c}."
        ext = W if h.glissantes[c] else h.etendue
        formes = {"attn_q": (H * D, E), "attn_k": (Hkv * D, E), "attn_v": (Hkv * D, E), "attn_output": (E, H * D),
                  "attn_gate": (H * D, E), "attn_q_clip": (H, D), "attn_sink_proj": (H, E),
                  "attn_rel": (H * h.relatif, E), "attn_rel_bias": (ext, h.relatif), "attn_rel_clip": (H, h.relatif),
                  "attn_k_conv": (Hkv * D, Kc), "attn_v_conv": (Hkv * D, Kc), "attn_post_conv": (E, Kc),
                  "ffn_post_conv": (E, Kc), "ffn_res_query": (E,), "ffn_norm": (E,), "ffn_gate_inp": (N, E),
                  "ffn_gate_up_exps": (N, 2 * Fe, E), "ffn_down_exps": (N, E, Fe)}
        if h.glissantes[c]:
            formes["attn_norm"] = (E,)
        else:
            formes.update({"attn_q_inp_norm": (E,), "attn_k_inp_norm": (E,), "attn_v_inp_norm": (E,),
                           "attn_k_conv_proj": (Kc * Hkv, E), "attn_v_conv_proj": (Kc * Hkv, E)})
        for nom, f in formes.items():
            exiger(b + nom + ".weight", f)
        if c:
            exiger(b + "attn_res_query.weight", *(((E,), (1, E)) if h.glissantes[c] else ((3, E),)))
        if b + "exp_probs_b.bias" in t:
            exiger(b + "exp_probs_b.bias", (N,))
        if debut <= c < fin:
            exiger(b + "loop_msg_query.weight", (len(CONTROLES), E))
            for x in CONTROLES:
                exiger(f"{b}loop_{x}_ctrl_down.weight", (rang, 2 * E))
                exiger(f"{b}loop_{x}_ctrl_gain.weight", (E, rang))
                exiger(f"{b}loop_{x}_ctrl_forget.weight", (E, rang))
    if f"blk.{L}.attn_q.weight" in t:
        raise _refus(m, f"tenseurs au-delà de {a}block_count = {L} (couche MTP ou fichier incohérent)")
    return h


def _arrondi(n: int, pas: int) -> int:
    return -(-n // pas) * pas


def _tenseurs_derives(o, sortie: list | None = None) -> list:
    """Les tenseurs de o (dictionnaires, listes et tuples parcourus), sans les Poids ni les nombres."""
    sortie = [] if sortie is None else sortie
    if isinstance(o, dict):
        for v in o.values():
            _tenseurs_derives(v, sortie)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _tenseurs_derives(v, sortie)
    elif o is not None and not isinstance(o, (Poids, bool, int, float, str, bytes, np.ndarray)):
        sortie.append(o)
    return sortie


@inscrire("inkling2_loop")
class Inkling2(Architecture):
    """inkling2_loop contre F (voir l'en-tête du module)."""

    morceau: int = MORCEAU
    relais: int = 0                # génération : F.calculer_async toutes les `relais` visites de couche (0 : jamais)

    def __init__(self):
        self.h: Hyper | None = None
        self.plan = Plan()
        self.couches: list[dict] = []

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ModeleNonPrisEnCharge("architectures/inkling2.py calcule avec l'interface F : backend de calcul requis")
        plan = replace(plan) if plan is not None else Plan()
        if plan.type_kv not in TYPES_KV:
            raise ValueError(f"Plan.type_kv = {plan.type_kv!r} : {', '.join(TYPES_KV)}")
        h = lire_hyper(gguf)
        octets = sum(int(getattr(x, "nb_octets", 0)) for n, x in gguf.tenseurs.items()
                     if not n.startswith(PREFIXES_VISION))
        if getattr(F, "exact", False) and octets > NUMPY_MAX_OCTETS:
            raise ModeleNonPrisEnCharge(f"{octets / 1e9:.1f} Go de poids : la référence numpy (poids décodés en float32, "
                                        f"calcul en float64) est réservée aux miniatures ; prendre ggml-cpu ou mlx")
        if plan.type_kv == "q8_0" and (h.tetes_kv * h.dim_tete) % 32:
            raise ModeleNonPrisEnCharge(f"cache KV q8_0 : largeur {h.tetes_kv * h.dim_tete} non multiple de 32 ; "
                                        f"prendre type_kv f16")
        self.F, self.plan, self.h = F, plan, h
        if getattr(F, "nom", "") == "mlx":
            # Génération sur F-mlx (paresseux) : ~4 500 opérations par jeton, dont Python écrit le graphe en ≈ 13 ms ;
            # sans relais, la puce attendait tout ce temps. Avec calculer_async toutes les RELAIS_PUCE visites, elle
            # calcule pendant que Python écrit la suite (créneau puce du 27/11/2026, 300 jetons de contexte).
            self.relais = RELAIS_PUCE
        self.chemin = str(getattr(gguf, "fichiers", [""])[0])
        self.contexte_max, self.vocabulaire = h.contexte, h.vocabulaire
        self.capacite_max = max(1, min(int(plan.contexte), h.contexte))
        self.meta = gguf.meta
        E = h.plongement

        def dense(nom):
            return F.poids(gguf, nom, dense=True)

        def requetes(nom, n):
            return F.reshape(dense(nom), (1, n, E))

        self.emb = F.poids(gguf, "token_embd.weight")
        # Tête de sortie : les vocab_size_unpadded premières lignes seulement (des blocs entiers par ligne)
        sortie = gguf.tenseurs["output.weight"]
        par_ligne = octets_attendus(sortie.nom_type, (1, E))
        self.sortie = F.poids_octets(gguf.octets("output.weight")[: h.vocabulaire * par_ligne], sortie.nom_type,
                                     (h.vocabulaire, E), nom="output.weight")
        self.norme_emb, self.norme_sortie = dense("token_embd_norm.weight"), dense("output_norm.weight")
        self.q_sortie = requetes("output_res_query.weight", 1)
        self.couches = []
        for c in range(h.couches):
            b = f"blk.{c}."
            g = h.glissantes[c]
            d = {nom: F.poids(gguf, b + nom + ".weight")
                 for nom in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_sink_proj", "attn_rel",
                             "ffn_gate_inp", "ffn_gate_up_exps", "ffn_down_exps")}
            d.update({nom: dense(b + nom + ".weight")
                      for nom in ("attn_q_clip", "attn_rel_clip", "attn_k_conv", "attn_v_conv", "attn_post_conv",
                                  "ffn_post_conv", "ffn_norm")})
            biais = dense(b + "attn_rel_bias.weight")                                   # (étendue, R)
            d["table_rel"] = F.concat([biais, F.zeros((1, h.relatif))], 0)             # + colonne de biais nul
            if g:
                d["normes"] = (dense(b + "attn_norm.weight"),) * 3
                d["prises"] = (None, None)
            else:
                d["normes"] = tuple(dense(b + f"attn_{x}_inp_norm.weight") for x in "qkv")
                d["prises"] = tuple(F.poids(gguf, b + f"attn_{x}_conv_proj.weight") for x in "kv")
            d["q_attn"] = requetes(b + "attn_res_query.weight", 1 if g else 3) if c else None
            d["q_ffn"] = requetes(b + "ffn_res_query.weight", 1)
            d["biais_experts"] = dense(b + "exp_probs_b.bias") if b + "exp_probs_b.bias" in gguf.tenseurs else None
            if h.debut <= c < h.fin:
                d["q_messages"] = requetes(b + "loop_msg_query.weight", len(CONTROLES))
                d["controles"] = [{x: F.poids(gguf, f"{b}loop_{n}_ctrl_{x}.weight") for x in ("down", "gain", "forget")}
                                  for n in CONTROLES]
            self.couches.append(d)
        F.calculer(*(d["table_rel"] for d in self.couches))           # calculées une fois (backends paresseux)
        if getattr(F, "nom", "").startswith("mlx"):
            # Tous les tenseurs dérivés au chargement (requêtes remises en forme…) sont calculés ici, dans le fil qui
            # charge : un tenseur MLX paresseux garde le flux MLX de ce fil, et le serveur calcule chaque requête
            # dans un fil neuf (« There is no Stream(gpu, 0) in current thread » à chaque requête : créneau puce du
            # 27/11/2026).
            F.calculer(*_tenseurs_derives([self.norme_emb, self.norme_sortie, self.q_sortie, self.couches]))
        self.glissante_case = [h.glissantes[h.physique(s)] for s in range(h.cases)]

    # ---------- états

    @property
    def instantanes(self) -> int:
        return 2 if self.plan.memoire == "econome" else 4

    @property
    def anneau(self) -> int:
        """Capacité des caches circulaires des couches à fenêtre : W + un morceau (les clés qu'un morceau de requêtes
        peut encore voir), sans dépasser le contexte."""
        return min(self.capacite_max, self.h.fenetre + self.morceau)

    def changer_memoire(self, memoire: str) -> dict:
        """« econome » : 2 instantanés de conversation au lieu de 4 (caches KV et états de convolution)."""
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"mémoire « {memoire} » : rapide ou econome")
        self.plan.memoire = memoire
        return {"memoire": memoire, "pris_en_compte": True, "instantanes_max": self.instantanes}

    def etat_neuf(self) -> EtatCouches:
        """Caches vides (créés au premier avancer, à la taille du prompt) et états de convolution à zéro."""
        F, h = self.F, self.h
        Kc, kv, E = h.noyau, h.tetes_kv * h.dim_tete, h.plongement
        largeurs = {"cK": kv, "cV": kv, "cA": E, "cF": E}
        return EtatCouches(F, [{"K": None, "V": None, **{n: F.zeros((Kc - 1, w)) for n, w in largeurs.items()}}
                               for _ in range(h.cases)])

    def _capacite(self, etat: EtatCouches, glissante: bool) -> int:
        for s, c in enumerate(etat.couches):
            if self.glissante_case[s] == glissante:
                return 0 if c["K"] is None else int(self.F.forme(c["K"])[0])
        return 0

    def _reserver(self, etat: EtatCouches, besoin: int) -> None:
        """Garantit la place de `besoin` positions : caches complets d'au moins `besoin` lignes, caches circulaires
        d'au moins min(besoin, anneau) lignes (ils ne tournent qu'une fois à leur taille finale, donc avant cela la
        position p est à la ligne p et l'agrandissement ne recopie que les etat.longueur premières lignes)."""
        if besoin > self.capacite_max:
            raise ValueError(f"contexte dépassé : {besoin} jetons pour {self.capacite_max} au plus (Plan.contexte = "
                             f"{self.plan.contexte}, inkling2_loop.context_length = {self.h.contexte})")
        F, h, n = self.F, self.h, etat.longueur
        largeur = h.tetes_kv * h.dim_tete
        nouveaux = []
        for glissante in (True, False):
            plafond = self.anneau if glissante else self.capacite_max
            cible, cap = min(besoin, plafond), self._capacite(etat, glissante)
            if cible <= cap:
                continue
            neuve = min(plafond, _arrondi(max(cible, cap + cap // 2), PAS_CACHE))
            utiles = F.entree(np.arange(n, dtype=np.int32)) if n else None
            for s, c in enumerate(etat.couches):
                if self.glissante_case[s] != glissante:
                    continue
                for nom in ("K", "V"):
                    cache = F.cache_kv(neuve, largeur, self.plan.type_kv)
                    if n:
                        cache = F.set_rows(cache, utiles, F.convertir(F.vue(c[nom], 0, 0, n), "f32"))
                    c[nom] = cache
                    nouveaux.append(cache)
        if nouveaux:
            F.calculer(*nouveaux)

    # ---------- passe avant

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        if images is not None:
            raise ValueError("inkling2_loop : la vision n'est pas encore lue par le moteur (lot V3)")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : identifiant de jeton hors de [0, {self.vocabulaire})")
        self._reserver(etat, etat.longueur + len(ids))
        sorties = []
        for a in range(0, len(ids), self.morceau):
            bout = ids[a : a + self.morceau]
            z = self._passe(bout, etat, tous_les_logits or a + len(bout) == len(ids), tous_les_logits)
            if z is not None:
                sorties.append(z)
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties, axis=0)

    # Morceaux de calcul (F seulement)

    def _melanger(self, blocs: list, x, requetes):
        """mélange(blocs, x, Q) : `blocs` sont déjà normés (rms sans gain), x ne l'est pas. → (T, nq, E)."""
        F = self.F
        T, E = F.forme(x)
        etats = [F.reshape(b, (T, 1, E)) for b in blocs]
        etats.append(F.reshape(F.rms_norm(x, eps=EPS_MELANGE), (T, 1, E)))
        if len(etats) == 1:
            # un seul état (banque vide : cœur d'un seul bloc) : softmax sur un élément = 1, le mélange est cet état
            nq = F.forme(requetes)[1]
            return etats[0] if nq == 1 else F.repeat(etats[0], nq, 1)
        S = F.concat(etats, 1)                                                          # (T, ns, E)
        p = F.softmax(F.scale(F.matmul(requetes, S, transposer_b=True), 1.0 / math.sqrt(E)))     # (T, nq, ns)
        return F.matmul(p, S)                                                           # (T, nq, E)

    def _ligne(self, m, j: int):
        """Ligne j d'un mélange (T, nq, E) → (T, E)."""
        F = self.F
        T, nq, E = F.forme(m)
        return F.reshape(m if nq == 1 else F.contigu(F.vue(m, 1, j, j + 1)), (T, E))

    def _controler(self, e, message, ctrl: dict):
        F = self.F
        porte = F.lin(F.concat([F.rms_norm(e, eps=EPS_MELANGE), F.rms_norm(message, eps=EPS_MELANGE)], 1),
                      ctrl["down"])
        oubli, gain = F.tanh(F.lin(porte, ctrl["forget"])), F.tanh(F.lin(porte, ctrl["gain"]))
        return F.add(F.sub(e, F.mul(oubli, e)), F.mul(gain, message))

    def _ecreter(self, x, echelle, seuil: float):
        F = self.F
        if echelle is not None:
            x = F.mul(x, echelle)
        return F.scale(F.l2_norm(x, eps=seuil, eps_dans_racine=False), seuil)

    def _conv(self, y, w, prises, case: dict, nom: str):
        """Convolution courte avec résidu (voir l'en-tête) ; met à jour l'état `nom` de la case."""
        F, Kc = self.F, self.h.noyau
        T, C = F.forme(y)
        etat = case[nom]
        z, case[nom] = F.conv1d_causale(y, etat, w)
        if prises is not None:
            nh = F.forme(prises)[1] // Kc
            X = F.concat([etat, y], 0)                                                  # (K − 1 + T, C)
            p = F.reshape(prises, (T, nh, Kc))
            for lag in range(Kc):
                fenetre = F.reshape(F.vue(X, 0, Kc - 1 - lag, Kc - 1 - lag + T), (T, nh, C // nh))
                z = F.add(z, F.reshape(F.mul(fenetre, F.contigu(F.vue(p, 2, lag, lag + 1))), (T, C)))
        return F.scale(F.add(y, z), 1.0 / math.sqrt(Kc * (2 if prises is not None else 1) + 1))

    def _experts(self, f, c: dict):
        F, h = self.F, self.h
        T = F.forme(f)[0]
        p = F.sigmoid(F.lin(f, c["ffn_gate_inp"]))                                     # (T, N)
        choix = F.top_k(p if c["biais_experts"] is None else F.add(p, c["biais_experts"]), h.experts_actifs)
        w = F.gather(p, choix)                                                          # (T, k)
        w = F.div(w, F.add(F.reshape(F.sum(w), (T, 1)), 1e-20))
        if h.echelle_experts != 1.0:
            w = F.scale(w, h.echelle_experts)
        return moe_situ(F, f, c["ffn_gate_up_exps"], c["ffn_down_exps"], choix, w, h.situ_beta, h.situ_lineaire)

    def _couche(self, ip: int, case: dict, x, blocs: list, ctx: dict, messages=None):
        F, h = self.F, self.h
        c = self.couches[ip]
        g = h.glissantes[ip]
        T = F.forme(x)[0]
        H, Hkv, D = h.tetes, h.tetes_kv, h.dim_tete
        if c["q_attn"] is not None:
            m = self._melanger(blocs, x, c["q_attn"])
            entrees = [self._ligne(m, 0 if g else j) for j in range(3)]
        else:
            entrees = [x, x, x]
        if messages is not None:
            entrees = [self._controler(e, self._ligne(messages, j), c["controles"][j]) for j, e in enumerate(entrees)]
        if g and messages is None:
            entrees = [F.rms_norm(entrees[0], c["normes"][0], eps=h.eps)] * 3
        else:
            entrees = [F.rms_norm(e, n, eps=h.eps) for e, n in zip(entrees, c["normes"])]
        eq, ek, ev = entrees
        pk, pv = (None, None) if g else (F.lin(ek, c["prises"][0]), F.lin(ev, c["prises"][1]))

        q = self._ecreter(F.reshape(F.lin(eq, c["attn_q"]), (T, H, D)), c["attn_q_clip"], h.qk_clip)
        k = self._conv(F.lin(ek, c["attn_k"]), c["attn_k_conv"], pk, case, "cK")
        k = self._ecreter(F.reshape(k, (T, Hkv, D)), None, h.qk_clip)
        v = self._conv(F.lin(ev, c["attn_v"]), c["attn_v_conv"], pv, case, "cV")
        v = F.rms_norm(F.reshape(v, (T, Hkv, D)), eps=h.eps)
        r = self._ecreter(F.reshape(F.lin(eq, c["attn_rel"]), (T, H, h.relatif)), c["attn_rel_clip"], h.rel_clip)
        if not g and ctx["tau"] is not None:
            q, r = F.mul(q, ctx["tau"]), F.mul(r, ctx["tau"])
        # Puits par requête : soustrait de toute la table (et donc de chaque score), avec un puits nul pour la tête
        puits = F.reshape(F.lin(eq, c["attn_sink_proj"]), (T, H, 1))
        table = F.sub(F.lin(r, c["table_rel"]), puits)                                  # (T, H, étendue + 1)

        lignes = ctx["lignes_g"] if g else ctx["pos"]
        case["K"] = F.set_rows(case["K"], lignes, F.reshape(k, (T, Hkv * D)))
        case["V"] = F.set_rows(case["V"], lignes, F.reshape(v, (T, Hkv * D)))
        if g:
            Kv, Vv = case["K"], case["V"]
        else:
            Kv, Vv = F.vue(case["K"], 0, 0, ctx["n"]), F.vue(case["V"], 0, 0, ctx["n"])
        n_k = F.forme(Kv)[0]
        o = attention_biais_indexe(F, q, F.reshape(Kv, (n_k, Hkv, D)), F.reshape(Vv, (n_k, Hkv, D)), table,
                                   ctx["indices_g" if g else "indices_c"], echelle=1.0 / math.sqrt(D),
                                   fenetre=h.fenetre if g else None, puits=ctx["puits_nuls"], pos_q=ctx["pos"],
                                   pos_k=ctx["pos_k_g" if g else "pos_k_c"])
        o = F.mul(F.reshape(o, (T, H * D)), F.sigmoid(F.lin(eq, c["attn_gate"])))
        a = self._conv(F.lin(o, c["attn_output"]), c["attn_post_conv"], None, case, "cA")
        if ip % h.bloc == 0:
            blocs.append(F.rms_norm(x, eps=EPS_MELANGE))                                # le flux achevé rejoint les blocs
        else:
            a = F.add(x, a)

        f = self._ligne(self._melanger(blocs, a, c["q_ffn"]), 0)
        if messages is not None:
            f = self._controler(f, self._ligne(messages, 3), c["controles"][3])
        f = self._experts(F.rms_norm(f, c["ffn_norm"], eps=h.eps), c)
        return F.add(a, self._conv(f, c["ffn_post_conv"], None, case, "cF"))

    def _contexte(self, etat: EtatCouches, p0: int, T: int) -> dict:
        """Ce que toutes les couches d'un morceau partagent : positions, lignes et positions des caches circulaires,
        indices de la table de biais relatifs, τ."""
        F, h = self.F, self.h
        n = p0 + T
        pos = np.arange(p0, n, dtype=np.int64)
        ctx = {"n": n, "pos": F.entree(pos.astype(np.int32)), "puits_nuls": F.zeros((h.tetes,))}
        cap = self._capacite(etat, True)
        if cap:
            r = np.arange(cap)
            pos_k = np.where(r < n, r + cap * ((n - 1 - r) // cap), VIDE)
            ctx.update(lignes_g=F.entree((pos % cap).astype(np.int32)), pos_k_g=F.entree(pos_k.astype(np.int32)),
                       indices_g=F.entree(indices_relatifs(pos, pos_k, h.fenetre)))
        if self._capacite(etat, False):
            pos_k = np.arange(n)
            ctx.update(pos_k_c=F.entree(pos_k.astype(np.int32)), indices_c=F.entree(indices_relatifs(pos, pos_k, h.etendue)))
        tau = tau_np(pos, h.log_plancher, h.log_alpha)
        ctx["tau"] = None if np.all(tau == 1.0) else F.entree(tau.reshape(T, 1, 1).astype(np.float32))
        return ctx

    def _passe(self, ids: list[int], etat: EtatCouches, logits: bool, tous: bool):
        """Une passe sur `ids` (au plus `morceau` jetons) : met les caches et les états à jour, et rend les logits (du
        dernier jeton, ou de tous si `tous`) si `logits`, sinon None."""
        F, h = self.F, self.h
        T, p0 = len(ids), etat.longueur
        ctx = self._contexte(etat, p0, T)
        cases = etat.couches
        x = F.rms_norm(F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32))), self.norme_emb, eps=h.eps)
        blocs: list = []
        prelude = blocs_prelude = banque = sortie_banque = None
        for i, (case, ip, tour) in enumerate(h.visites()):
            if T == 1 and self.relais and i and i % self.relais == 0:
                F.calculer_async(x)                      # la puce calcule ces visites pendant que Python écrit la suite
            if ip == h.debut and prelude is None:
                prelude, blocs_prelude = x, list(blocs)
            if ip == h.debut and tour > 0:
                # nouveau tour : on repart du prélude ; la banque est le tour précédent (après le premier bloc du cœur)
                banque, sortie_banque = blocs[len(blocs_prelude) + 1 :], x
                x, blocs = prelude, list(blocs_prelude)
            messages = None
            if tour > 0:
                messages = self._melanger(banque, sortie_banque, self.couches[ip]["q_messages"])     # (T, 4, E)
            x = self._couche(ip, cases[case], x, blocs, ctx, messages)
        etats = [c[n] for c in cases for n in ("K", "V") + CONVS]
        z = None
        if logits:
            if not tous:
                x, blocs = F.vue(x, 0, T - 1, T), [F.vue(b, 0, T - 1, T) for b in blocs]
            y = F.rms_norm(self._ligne(self._melanger(blocs, x, self.q_sortie), 0), self.norme_sortie, eps=h.eps)
            z = F.lin(y, self.sortie)                                                    # (1 ou T, vocabulaire)
            if h.plafond:
                z = F.scale(F.tanh(F.scale(z, 1.0 / h.plafond)), h.plafond)
            F.calculer(z, *etats)
            z = F.vers_numpy(z)
        else:
            F.calculer(*etats)
        etat.longueur = p0 + T
        etat.ids.extend(ids)
        return z

    def fermer(self) -> None:
        self.couches, self.emb, self.sortie = [], None, None


__all__ = ["Hyper", "Inkling2", "MORCEAU", "PAS_CACHE", "lire_hyper"]
