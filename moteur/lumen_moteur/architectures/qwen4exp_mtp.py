# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Tête MTP de Qwen3.8-Flash-Next (qwen4exp) sur un Mac (MLX, modele.py) : décodage spéculatif, décembre 2026.

Le fichier : « mtp-q2_0.gguf » du dossier du modèle (rattaché par le catalogue, champ « mtp », comme le mmproj), au
format de Strata (general.architecture = « qwen4exp-mtp ») : noms HF (« mtp.… »), normes BRUTES (on calcule
rms(x)·(1 + w), docs/blocs.md § 5.1), une couche au format qwen4exp (hyper-connexions, attention QSA avec indexeur, MoE
de 512 experts Q2_0 dont gate et up sont fusionnés en gate_up_proj), plus les projections d'entrée et le mixeur de
sortie. Ni plongements ni tête de sortie : ceux du modèle (token_embd, output) servent. 889 Mo, gardés en mémoire
(experts 708 Mo, partie dense 181 Mo en BF16 lu tel quel) : architectures/qwen4exp.py les prend sur l'arène des experts
(Modele(reserve_gio)), l'empreinte de chaque mode reste la même.

Calcul (docs/blocs.md § 5.3 ; vLLM, convention de Strata) pour la paire (résidu final R_i du jeton i, jeton t_{i+1}),
qui prédit t_{i+2} :
  e  = rms(token_embd[t_{i+1}]) · (1 + w_pre_fc_norm_embedding)                     (2560)
  hn = rms(R_i, flux par flux) · (1 + w_pre_fc_norm_hidden)                          (4 × 2560)
  R' = fc_hidden · hn_c + fc_embedding · e      pour chacun des 4 flux c
  xin, inj = hc_mix(R', attn_hyper_connection) ; R' += inj ⊗ QSA(xin)      (cache K/V PROPRE à la tête, position i)
  xin, inj = hc_mix(R', mlp_hyper_connection)  ; R' += inj ⊗ MoE(xin)      (routeur, 512 experts, expert partagé)
  logits = output · hc_mix(R', hyper_connection_mixer) ; le résidu R' sert d'état caché à l'étape suivante.
Norme de R_i flux par flux (comme llama.cpp, nextn.hnorm rangé [2560, 4]) et non sur les 10 240 valeurs d'un coup
(vLLM, défaut de Strata ; docs/blocs.md § 9) : mesuré le 07/12/2026 sur 441 positions (maths, histoire, code, Flash-Next
IQ3_XXS en mode déterministe), le premier jeton du brouillon est accepté à 80,5 % au lieu de 76,0 % (pas 2 : 78,0 contre
78,8 % ; pas 3 : 83,0 contre 80,3 %). Position RoPE i ou i + 1 : même résultat (seules les positions relatives comptent).
La QSA et le MoE sont ceux du modèle (blocs/qsa.qsa, blocs/moe.moe) : mêmes clés de poids, normes « + 1 » appliquées au
chargement, experts dans une petite arène (512 places, noyau Q2_0 du modèle).

Cache de la tête (EtatMTP, dans modele.Etat.mtp ; copié avec l'état, donc avec les instantanés) : ligne i = paire
(R_i, t_{i+1}), à la position i. Après la lecture de n jetons, les lignes 0 … n − 2 sont écrites (ou en attente) et
R_{n−1} est gardé. Comme pour qwen35 (lot O3a), les lignes ne sont écrites qu'au moment d'un brouillon, en un lot
(K, V et clés brutes de l'indexeur seulement : blocs/qsa.ecrire_kv) ; un long prompt les écrit tout de suite, par
morceaux de MORCEAU jetons.
Brouillon (proposer) : après n jetons lus et le jeton choisi s, l'étape 1 lit (R_{n−1}, s) en ligne n − 1, l'étape j
(R'_{j−1}, d_{j−1}) en ligne n − 2 + j ; ces lignes, au-delà du cache utile, sont réécrites ensuite par les vraies paires.
Le brouillon ne change jamais le texte : le modèle le vérifie (Modele.verifier, au bit près) ; seule son acceptation
dépend de la justesse de cette tête.
"""
from __future__ import annotations

import time
import weakref
from typing import Sequence

import mlx.core as mx
import numpy as np

from ..blocs.entree_sortie import plongements
from ..blocs.hyper import combiner_mix, combiner_rapide, hc_mix_rapide
from ..blocs.moe import moe
from ..blocs.qsa import CacheQSA, ecrire_kv, qsa
from ..catalogue import ModeleNonPrisEnCharge
from ..gguf import ouvrir
from ..noyaux import Disposition
from ..poids import Lineaire
from ..quants import decoder
from . import TeteMTP

ARCH = "qwen4exp-mtp"
EPS = 1e-6
D, HC, E, F = 2560, 4, 512, 640
ATTENTE_MAX = 16             # paires en attente au plus avant de les écrire (comme qwen35_mtp, lot O3a)
MORCEAU = 1024               # lignes écrites ensemble pour un long prompt (mémoire bornée)
_P = "mtp."
_C = "mtp.layers.0."

# Tenseurs attendus : nom → (forme ne du GGUF, types admis)
ATTENDUS = {
    "mtp.fc_embedding.weight": ((D, D), ("BF16",)),
    "mtp.fc_hidden.weight": ((D, D), ("BF16",)),
    "mtp.pre_fc_norm_embedding.weight": ((D,), ("F32",)),
    "mtp.pre_fc_norm_hidden.weight": ((HC * D,), ("F32",)),
    "mtp.hyper_connection_mixer.hc_norm.weight": ((HC * D,), ("F32",)),
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": ((HC * D, 320), ("BF16",)),
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": ((320, HC * D), ("BF16",)),
    _C + "self_attn.q_proj.weight": ((D, 12288), ("BF16",)),
    _C + "self_attn.k_proj.weight": ((D, 512), ("BF16",)),
    _C + "self_attn.v_proj.weight": ((D, 512), ("BF16",)),
    _C + "self_attn.o_proj.weight": ((6144, D), ("BF16",)),
    _C + "self_attn.q_norm.weight": ((256,), ("F32",)),
    _C + "self_attn.k_norm.weight": ((256,), ("F32",)),
    _C + "self_attn.indexer.index_qk_proj.weight": ((D, 640), ("BF16",)),
    _C + "self_attn.indexer.q_layernorm.weight": ((128,), ("F32",)),
    _C + "self_attn.indexer.k_layernorm.weight": ((128,), ("F32",)),
    _C + "mlp.gate.weight": ((D, E), ("BF16",)),
    _C + "mlp.experts.gate_up_proj": ((D, 2 * F, E), ("Q2_0",)),
    _C + "mlp.experts.down_proj": ((F, D, E), ("Q2_0",)),
    _C + "mlp.shared_expert.gate_proj.weight": ((D, F), ("BF16",)),
    _C + "mlp.shared_expert.up_proj.weight": ((D, F), ("BF16",)),
    _C + "mlp.shared_expert.down_proj.weight": ((F, D), ("BF16",)),
    _C + "mlp.shared_expert_gate.weight": ((D, 1), ("BF16",)),
}
for _hc in ("attn_hyper_connection", "mlp_hyper_connection"):
    ATTENDUS[_C + f"{_hc}.hc_norm.weight"] = ((HC * D,), ("F32",))
    ATTENDUS[_C + f"{_hc}.input_mix_weight_down.weight"] = ((HC * D, 320), ("BF16",))
    ATTENDUS[_C + f"{_hc}.input_mix_weight_up.weight"] = ((320, HC * D), ("BF16",))
    ATTENDUS[_C + f"{_hc}.block_inject_weight.weight"] = ((HC * D, HC), ("BF16",))


def diagnostic_mtp(g, meta_modele: dict | None = None) -> str | None:
    """None si le GGUF ouvert `g` est une tête MTP lisible par TeteMTPQwen4Exp (pour ce modèle, si meta_modele est
    donné : mêmes dimensions), sinon la raison, en français."""
    arch = g.meta.get("general.architecture")
    if arch != ARCH:
        return f"architecture « {arch} » au lieu de « {ARCH} »"
    for nom, (forme, types) in ATTENDUS.items():
        t = g.tenseurs.get(nom)
        if t is None:
            return f"tenseur {nom} absent"
        if tuple(int(d) for d in t.dims) != forme:
            return f"{nom} de forme {tuple(t.dims)}, {forme} attendue"
        if t.nom_type not in types:
            return f"{nom} au format {t.nom_type} ({'/'.join(types)} attendu)"
    if meta_modele is not None:
        a = meta_modele.get("general.architecture")
        attendu = {"embedding_length": D, "hyper_connection.count": HC, "expert_count": E,
                   "expert_feed_forward_length": F, "attention.head_count": 24, "attention.head_count_kv": 2}
        for cle, v in attendu.items():
            if int(meta_modele.get(f"{a}.{cle}", v)) != v:
                return f"modèle {a} : {cle} = {meta_modele.get(f'{a}.{cle}')}, la tête MTP attend {v}"
    return None


class EtatMTP:
    """État de la tête pour une séquence (modele.Etat.mtp) : son cache QSA, le résidu final R (1, 4, 2560) du dernier
    jeton lu, et les paires lues dont les lignes ne sont pas encore écrites ([R (P, 4, 2560), jetons, première ligne])."""

    __slots__ = ("cache", "h", "attente")

    def __init__(self, cache: CacheQSA | None = None, h: mx.array | None = None, attente: list | None = None):
        self.cache = cache if cache is not None else CacheQSA.nouveau()
        self.h = h
        self.attente = attente if attente is not None else []

    def copie(self) -> "EtatMTP":
        # Les tableaux MLX ne sont jamais modifiés en place (ou le sont par tranches, que CacheQSA.copie isole)
        return EtatMTP(self.cache.copie(), self.h, [list(e) for e in self.attente])

    def tableaux(self) -> list:
        sortie = self.cache.tableaux() + ([self.h] if isinstance(self.h, mx.array) else [])
        sortie += [e[0] for e in self.attente if isinstance(e[0], mx.array)]
        return sortie

    def en_attente(self) -> int:
        return sum(len(e[1]) for e in self.attente)


class _ExpertsTete:
    """Les experts de la tête, tous en mémoire : l'interface que blocs/moe.moe attend d'un cache d'experts (la place
    d'un expert est son numéro)."""

    def __init__(self, arene: mx.array, k: int, disposition: Disposition):
        self.arene, self.k = arene, k
        self.dispositions = {0: disposition}

    def places_de(self, l: int, ids, froid: bool = False, chauds=()) -> list[int]:
        return [int(e) for e in ids]


def _aligner(n: int) -> int:
    return -(-n // 256) * 256


def _arene(matrices: list[np.ndarray], formats: tuple[str, str, str], D: int, F: int) -> tuple[mx.array, Disposition]:
    """Experts rangés comme une place du cache d'experts : [gate | up | down], chaque matrice alignée sur 256 octets.
    matrices : (E, octets) pour gate, up, down. Copiés directement dans la mémoire du tableau MLX (vue NumPy sans copie),
    expert par expert : jamais deux exemplaires en mémoire."""
    tailles = [m.shape[1] for m in matrices]
    debuts = (0, _aligner(tailles[0]), _aligner(tailles[0]) + _aligner(tailles[1]))
    place = debuts[2] + _aligner(tailles[2])
    n = matrices[0].shape[0]
    arene = mx.zeros((n, place), dtype=mx.uint8)
    mx.eval(arene)
    vue = np.array(arene, copy=False)
    for e in range(n):
        for d, m, t in zip(debuts, matrices, tailles):
            vue[e, d : d + t] = m[e]
    del vue
    return arene, Disposition(tuple(formats), debuts, place, D, F)


class TeteMTPQwen4Exp(TeteMTP):
    """La tête MTP d'un modèle qwen4exp chargé (voir l'en-tête du module) : celle de Flash-Next (fichier à part, format
    de Strata : TeteMTPQwen4Exp(modele, chemin)) ou la couche « nextn » du GGUF lui-même, au format de llama.cpp
    (Qwen4-35B-A3B : TeteMTPQwen4Exp.couche_nextn(modele, l)) ; même calcul."""

    nb_couches = 1

    def __init__(self, modele, chemin: str | None = None, journal=print, *, _composants: dict | None = None):
        t0 = time.perf_counter()
        self.modele = weakref.proxy(modele)           # le modèle garde la tête (Modele.mtp) : pas de cycle
        self.k = int(modele.k)
        if _composants is None:
            g = ouvrir(chemin)
            raison = diagnostic_mtp(g, modele.meta)
            if raison:
                g.fermer()
                raise ModeleNonPrisEnCharge(f"tête MTP {chemin} : {raison}")
            _composants = self._depuis_strata(g)
            g.fermer()
            self.chemin = str(chemin)
        else:
            self.chemin = _composants.pop("chemin")
        vars(self).update(_composants)
        mx.eval(self._tableaux())
        self._derniere = None                    # (etat, R de la dernière passe, p0, entrée en attente)
        self.etapes = self.secondes = 0.0        # brouillon : étapes faites et leur durée (mesures)
        journal(f"tête MTP chargée en {time.perf_counter() - t0:.1f} s ({self.octets / 2**30:.2f} Gio : "
                f"{self.chemin.rsplit('/', 1)[-1]})")

    def _depuis_strata(self, g) -> dict:
        """Les poids du fichier de Strata (Flash-Next : mtp-q2_0.gguf)."""
        lin = lambda nom: Lineaire.depuis(g, nom, mx.float16, compact=True, natif=True)    # noqa: E731 (BF16 tel quel)
        un_plus = lambda nom: mx.array(decoder("F32", g.octets(nom)) + 1.0)                # noqa: E731 (normes brutes)
        m = _P + "hyper_connection_mixer."
        hc = {}
        for court, long in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            b = _C + long + "."
            hc[court] = (un_plus(b + "hc_norm.weight"), lin(b + "input_mix_weight_down.weight"),
                         lin(b + "input_mix_weight_up.weight"), lin(b + "block_inject_weight.weight"))
        a = _C + "self_attn."
        # Indexeur : index_qk_proj = [q (4 têtes × 128) | k (128)], en float32 comme celui du modèle (poids.EN_FLOAT32)
        qk = decoder("BF16", g.octets(a + "indexer.index_qk_proj.weight")).reshape(640, D)
        c = _C + "mlp."
        mat = F * D // 64 * 18
        gu = np.frombuffer(g.octets(c + "experts.gate_up_proj"), dtype=np.uint8).reshape(E, 2 * mat)
        dn = np.frombuffer(g.octets(c + "experts.down_proj"), dtype=np.uint8).reshape(E, mat)
        arene, disp = _arene([gu[:, :mat], gu[:, mat:], dn], ("Q2_0",) * 3, D, F)
        return {
            "D": D, "HC": HC,
            "norme_e": un_plus(_P + "pre_fc_norm_embedding.weight"),
            "norme_h": un_plus(_P + "pre_fc_norm_hidden.weight"),
            "fc_e": lin(_P + "fc_embedding.weight"), "fc_h": lin(_P + "fc_hidden.weight"),
            "mixeur": (un_plus(m + "hc_norm.weight"), lin(m + "input_mix_weight_down.weight"),
                       lin(m + "input_mix_weight_up.weight")),
            "hc": hc,
            "p_attn": {
                "attn_q": lin(a + "q_proj.weight"), "attn_k": lin(a + "k_proj.weight"),
                "attn_v": lin(a + "v_proj.weight"), "attn_output": lin(a + "o_proj.weight"),
                "attn_q_norm": un_plus(a + "q_norm.weight"), "attn_k_norm": un_plus(a + "k_norm.weight"),
                "indexer.q_proj": Lineaire(W=mx.array(qk[:512])), "indexer.k_proj": Lineaire(W=mx.array(qk[512:])),
                "indexer.q_norm": un_plus(a + "indexer.q_layernorm.weight"),
                "indexer.k_norm": un_plus(a + "indexer.k_layernorm.weight")},
            "p_moe": {
                "ffn_gate_inp": lin(c + "gate.weight"),
                "ffn_gate_shexp": lin(c + "shared_expert.gate_proj.weight"),
                "ffn_up_shexp": lin(c + "shared_expert.up_proj.weight"),
                "ffn_down_shexp": lin(c + "shared_expert.down_proj.weight"),
                "ffn_gate_inp_shexp": mx.array(decoder("BF16", g.octets(c + "shared_expert_gate.weight")))},
            "experts": _ExpertsTete(arene, self.k, disp),
            "octets": int(sum(t.nb_octets for t in g.tenseurs.values())),
        }

    @classmethod
    def couche_nextn(cls, modele, l: int, journal=print) -> "TeteMTPQwen4Exp":
        """La couche MTP l du GGUF du modèle (« blk.l.nextn.* », format de llama.cpp : Qwen4-35B-A3B). Les normes y
        ont déjà leur « + 1 » ; eh_proj = [fc_embedding | fc_hidden] le long de l'entrée ; le mixeur de sortie est
        nextn.hc_head_* ; la couche est une couche qwen4exp ordinaire (Poids.couche, tenseurs fusionnés séparés)."""
        g = modele.gguf
        p = modele.poids.couche(l)
        D_ = int(modele.meta[f"{modele.meta['general.architecture']}.embedding_length"])
        eh = p["nextn.eh_proj"]
        nom = lambda proj: f"blk.{l}.ffn_{proj}_exps.weight"                              # noqa: E731
        mats, formats = [], []
        for proj in ("gate", "up", "down"):
            t = g.tenseurs[nom(proj)]
            mats.append(np.frombuffer(g.octets(nom(proj)), dtype=np.uint8).reshape(t.dims[2], -1))
            formats.append(t.nom_type)
        F_ = int(g.tenseurs[nom("gate")].dims[1])
        arene, disp = _arene(mats, tuple(formats), D_, F_)
        octets = sum(t.nb_octets for n, t in g.tenseurs.items() if n.startswith(f"blk.{l}."))
        composants = {
            "chemin": f"{modele.chemin}#blk.{l}", "D": D_, "HC": int(p["nextn.hnorm"].shape[0]) // D_,
            "norme_e": p["nextn.enorm"], "norme_h": p["nextn.hnorm"],
            "fc_e": eh.colonnes(0, D_), "fc_h": eh.colonnes(D_, 2 * D_),
            "mixeur": (p["nextn.hc_head_norm"], p["nextn.hc_head_down"], p["nextn.hc_head_up"]),
            "hc": {g_: (p[f"hc_{g_}_norm"], p[f"hc_{g_}_down"], p[f"hc_{g_}_up"], p[f"hc_{g_}_inject"])
                   for g_ in ("attn", "ffn")},
            "p_attn": {k: p[k] for k in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm",
                                         "indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm")},
            "p_moe": {k: p[k] for k in ("ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                                        "ffn_gate_inp_shexp")},
            "experts": None, "octets": int(octets)}
        tete = cls.__new__(cls)
        composants["experts"] = _ExpertsTete(arene, int(modele.k), disp)
        cls.__init__(tete, modele, None, journal, _composants=composants)
        return tete

    def _tableaux(self) -> list:
        sortie = [self.norme_e, self.norme_h, self.experts.arene, self.p_moe["ffn_gate_inp_shexp"]]
        for lin in [self.fc_e, self.fc_h, *self.mixeur[1:], *self.hc["attn"][1:], *self.hc["ffn"][1:],
                    *[v for v in self.p_attn.values() if isinstance(v, Lineaire)],
                    *[v for v in self.p_moe.values() if isinstance(v, Lineaire)]]:
            sortie += [a for a in (lin.W, lin.brut) if a is not None] + list(lin.affine or ())
        return sortie

    # ---------- état de la tête dans modele.Etat

    def _etat(self, etat) -> EtatMTP:
        if etat.mtp is None:
            etat.mtp = EtatMTP(CacheQSA(getattr(self.modele, "seuil_kv8", None)))    # K et V sur 8 bits : comme le modèle
        return etat.mtp

    def _entree(self, jetons: Sequence[int], h: mx.array) -> mx.array:
        """R' (P, 4, 2560) des paires (h (P, 4, 2560), jetons) : voir l'en-tête."""
        P = len(jetons)
        e = plongements(self.modele.gguf, list(jetons))                                       # (P, D)
        en = mx.fast.rms_norm(e, self.norme_e, EPS)
        hc, d = self.HC, self.D
        hn = mx.fast.rms_norm(h.astype(mx.float32).reshape(P, hc, d), None, EPS) * self.norme_h.reshape(hc, d)
        return self.fc_h(hn) + self.fc_e(en)[:, None, :]

    # ---------- crochet du modèle : chaque passe (avancer, verifier)

    def lire(self, R: mx.array, ids: Sequence[int], etat) -> None:
        """Modele.crochet_mtp : R (T, 4, 2560) le résidu final de la passe, ids ses T jetons, etat déjà avancé.
        Les paires de la passe sont mises en attente (ou écrites tout de suite pour un long prompt)."""
        em = self._etat(etat)
        T = len(ids)
        p0 = etat.longueur - T
        prec = em.h if em.h is not None and p0 > 0 else None       # R_{p0−1}, s'il est connu
        if T > 64:
            # Lecture d'un prompt : lignes écrites tout de suite, par morceaux, sans recopier R entier (16 384 jetons :
            # 0,6 Gio) ; rien n'est gardé pour retenir (seule une vérification, de quelques jetons, en a besoin)
            self.ecrire_attente(em)
            self._ecrire_prompt(em, prec, R, list(ids), p0)
            # Une COPIE de la dernière ligne (× 1 : mêmes bits) : la tranche R[T − 1 : T] est une vue qui garde tout R
            # en mémoire (T × 40 Kio : 671 Mio pour 16 384 jetons), dans l'état et dans chaque instantané qui le
            # partage (décembre 2026, mesuré : 320 Mio retenus par la tranche d'un R de 8 192 jetons)
            em.h = R[T - 1 : T] * 1
            self._derniere = None
            return
        if prec is not None:                                       # paires (R_{p0−1}, t_p0) … (R_{p0+T−2}, t_…)
            h = prec if T == 1 else mx.concatenate([prec, R[: T - 1]], axis=0)
            jetons, debut = list(ids), p0 - 1
        else:                                                      # début de séquence (ou état sans tête avant)
            h, jetons, debut = R[: T - 1], list(ids[1:]), p0
        entree = None
        if jetons:
            entree = [h, jetons, debut]
            em.attente.append(entree)
            if em.en_attente() >= ATTENTE_MAX:
                self.ecrire_attente(em)
        em.h = R[T - 1 : T]
        self._derniere = (etat, R, p0, entree)

    def _ecrire_prompt(self, em: EtatMTP, prec, R: mx.array, ids: list[int], p0: int) -> None:
        """Lignes des paires d'un long passage (R (T, 4, 2560) de la passe, ses jetons ids aux places p0 …), par
        morceaux de MORCEAU lignes : la paire du jeton p0 + i est (R_{p0+i−1}, ids[i]) ; R_{p0−1} = prec (ou, sans
        lui, la première paire est celle du jeton p0 + 1)."""
        T = len(ids)
        i0 = 0 if prec is not None else 1
        for a in range(i0, T, MORCEAU):
            b = min(T, a + MORCEAU)
            h = R[a - 1 : b - 1] if a > 0 else mx.concatenate([prec, R[: b - 1]], axis=0)
            self._ecrire_lignes(em, h, ids[a:b], p0 + a - 1)
            mx.eval(em.cache.K, em.cache.V, em.cache.k_brut)

    def _ecrire_lignes(self, em: EtatMTP, h: mx.array, jetons: list[int], debut: int) -> None:
        """Les lignes du cache de la tête pour les paires (h (P, 4, 2560), jetons) : K, V, clés brutes. Elles vont à
        la suite du cache (normalement la ligne `debut` ; si une ligne manque devant, par exemple dans un état repris
        sans sa tête, seuls les brouillons en pâtissent, jamais le texte)."""
        Rp = self._entree(jetons, h)
        n, dn, up, inj = self.hc["attn"]
        xin, _ = hc_mix_rapide(Rp, n, dn, up, inj)
        ecrire_kv(xin, self.p_attn, em.cache)

    def ecrire_attente(self, em: EtatMTP) -> None:
        """Écrit les lignes des paires en attente, dans l'ordre, par suites de lignes consécutives."""
        attente, em.attente = em.attente, []
        suites: list[list] = []                                    # paires consécutives : un seul lot de lignes
        for h, jetons, debut in attente:
            if not jetons:
                continue
            s = suites[-1] if suites else None
            if s is not None and s[2] + len(s[1]) == debut:
                s[0].append(h)
                s[1] = s[1] + list(jetons)
            else:
                suites.append([[h], list(jetons), debut])
        for hs, jetons, debut in suites:
            h = hs[0] if len(hs) == 1 else mx.concatenate(hs, axis=0)
            for a in range(0, len(jetons), MORCEAU):
                b = min(len(jetons), a + MORCEAU)
                self._ecrire_lignes(em, h[a:b], jetons[a:b], debut + a)

    def retenir(self, etat, n: int) -> None:
        """Après Modele.retenir : l'état caché redevient celui du n-ième jeton de la dernière passe, ses paires en
        attente sont réduites aux n jetons gardés (et les lignes déjà écrites au-delà, oubliées)."""
        vu, R, p0, entree = self._derniere or (None, None, 0, None)
        em = etat.mtp
        if vu is not etat or em is None:
            return
        em.h = R[n - 1 : n]
        if entree is not None and any(e is entree for e in em.attente):
            h, jetons, debut = entree
            k = max(0, min(len(jetons), p0 + n - debut - 1))        # paire j : jeton à la place debut + j + 1
            if k == 0:
                em.attente = [e for e in em.attente if e is not entree]
            elif k < len(jetons):
                entree[0], entree[1] = h[:k], jetons[:k]
        em.cache.longueur = min(em.cache.longueur, max(0, etat.longueur - 1 - em.en_attente()))

    # ---------- brouillon

    def proposer(self, etat, suivant: int, n: int = 1) -> list[int]:
        em = etat.mtp
        L = etat.longueur
        if em is None or em.h is None or n < 1 or L < 1:
            return []
        t0 = time.perf_counter()
        self.ecrire_attente(em)
        cache = em.cache
        utile = cache.longueur                                     # = L − 1 (lignes écrites)
        sortie, jeton, h = [], int(suivant), em.h
        g = self.modele.poids.globaux()
        n_att, dn_att, up_att, inj_att = self.hc["attn"]
        n_ffn, dn_ffn, up_ffn, inj_ffn = self.hc["ffn"]
        n_mix, dn_mix, up_mix = self.mixeur
        try:
            for j in range(n):
                cache.longueur = utile + j                         # ligne L − 1 + j (au-delà : réécrite ensuite)
                Rp = self._entree([jeton], h)
                xin, inj = hc_mix_rapide(Rp, n_att, dn_att, up_att, inj_att)
                y = qsa(xin, self.p_attn, cache)
                Rp, xin, inj = combiner_mix(Rp, inj, y, n_ffn, dn_ffn, up_ffn, inj_ffn)
                Rp = combiner_rapide(Rp, inj, moe(xin, self.p_moe, self.experts, 0))
                x, _ = hc_mix_rapide(Rp, n_mix, dn_mix, up_mix)
                jeton = int(mx.argmax(g["output"](x)[0]).item())
                sortie.append(jeton)
                h = Rp
        finally:
            cache.longueur = utile
        self.etapes += len(sortie)
        self.secondes += time.perf_counter() - t0
        return sortie


__all__ = ["ARCH", "EtatMTP", "TeteMTPQwen4Exp", "diagnostic_mtp"]
