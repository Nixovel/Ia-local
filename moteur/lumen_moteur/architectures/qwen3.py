# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen3 et qwen3moe, écrites contre l'interface de calcul F (calcul/interface.py) seulement : lot A4 de
docs/multiplateforme.md (§ 8, § 11).

  qwen3     Qwen3 dense (0,6B, 1,7B, 4B, 8B, 14B, 32B) et ses dérivés (distillats, versions « 2507 »)
  qwen3moe  Qwen3 à experts (30B-A3B, 235B-A22B) et Qwen3-Coder 30B-A3B

  lire_hyper(gguf)   dimensions lues dans l'en-tête et vérifiées contre les tenseurs, SANS lire les poids ; refuse
                     par catalogue.ModeleNonPrisEnCharge, en français (lecture d'en-tête du catalogue)
  Qwen3              l'Architecture, inscrite pour « qwen3 » et « qwen3moe »

Une couche, pour T jetons x (T, E) (sémantique de llama.cpp, lue pour comprendre seulement) :
  a = rms_norm(x, attn_norm)
  q, k, v = a·Wq, a·Wk, a·Wv                     sans biais (Qwen2 en avait)
  q = rms_norm_tête(q, attn_q_norm) ; k = rms_norm_tête(k, attn_k_norm)
                                                  RMSNorm de CHAQUE tête (D = key_length composantes), gain (D,)
                                                  partagé par les têtes, AVANT la rotation ; v n'est pas normé
  q, k = rope(q), rope(k)                         « neox » (paires (i, i + D/2)), base rope.freq_base (1e6)
  K, V ← cache ; o = attention(q, K, V, échelle 1/√D, causale), GQA (tête q h → tête kv h // (H / Hkv))
  x = x + o·Wo
  a = rms_norm(x, ffn_norm)
  qwen3     x = x + ffn_down(silu(ffn_gate·a) ⊙ ffn_up·a)
  qwen3moe  routeur : p = softmax(ffn_gate_inp·a) sur les N experts ; les k plus grands (expert_used_count) ;
            poids = p_e / Σ p (choisis) (renormalisation : norm_topk_prob de Qwen3-MoE, toujours vraie dans
            llama.cpp pour qwen3moe) ; experts SwiGLU ffn_gate_exps, ffn_up_exps, ffn_down_exps ; pas d'expert
            partagé (Qwen2-MoE en avait : ffn_*_shexp, refusés ici)
            x = x + Σ poids · expert(a)
puis rms_norm(output_norm) et la tête output.weight, ou token_embd.weight si les plongements sont liés (0,6B à 4B).
Attention : D = key_length (128) n'est pas E / H (0,6B : E = 1 024, 16 têtes de 128).

Refusé au chargement, en français, jamais au milieu d'un calcul : une clé ou un tenseur obligatoire absent, des formes
incohérentes, un tenseur inattendu (il changerait le calcul), un format que quants.py ne décode pas, la mise à
l'échelle YaRN de la RoPE (GGUF « 128K » : YaRN n'est pas dans F), des têtes kv différentes d'une couche à l'autre.

État d'une séquence (architectures.EtatCouches) : par couche, les caches K et V (F.cache_kv, type Plan.type_kv), qui
GRANDISSENT à la demande par paliers de PAS_CACHE (au moins de moitié à chaque fois), jusqu'à min(Plan.contexte,
context_length) : un instantané de conversation du générateur (copier_etat) ne copie que ce qui est écrit, au palier
près. tronquable toujours (caches linéaires : un instantané se prend après coup). Les longs prompts sont lus par
morceaux de `morceau` jetons (512 ; 1 024 sur F-mlx puce, 2 048 à experts : MORCEAU_PUCE, MORCEAU_PUCE_EXPERTS) : mêmes
logits aux arrondis près. Un jeton de génération passe par F.rejouable (_etape) quand le backend rejoue vraiment
(F-ggml) : l'attention lit tout le cache, de capacité fixe, avec pos_q = la position du jeton (les places pas encore
écrites sont cachées par la causalité), et le graphe ne se retrace que quand la capacité change ; routeur et experts
compris (top_k, gather et lin_id sont des nœuds du graphe) ; F-mlx puce : mx.compile, et le jeton suivant le plus
probable lancé d'avance (anticipation.py, lot O2). Ailleurs (numpy, mlx-cpu), la passe ordinaire.

Extensions de backend (F.noyau), avec leur repli générique : « lin_groupe » (q, k, v lues ensemble), « rope_qkv »
(rotation de q et k, préparation de k et v pour le cache : contrat de architectures/llama.py, appelé ici sur q et k
déjà normés), « porte_haut » (porte, haut et SiLU du FFN dense). Les experts passent par F.moe, que F-mlx remplace.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from ..calcul.interface import InterfaceCalcul
from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS
from . import Architecture, ArchitectureInconnue, EtatCouches, Plan, anticipation, inscrire

ARCHS = ("qwen3", "qwen3moe")
PAS_CACHE = 256        # palier de capacité des caches K et V, en jetons
MORCEAU = 512          # jetons par passe dans une lecture de prompt (le n_ubatch de llama.cpp)
MORCEAU_PUCE = 1024    # F-mlx puce : chaque passe y déquantifie les matrices en float16 (voir llama.py)
MORCEAU_PUCE_EXPERTS = 2048   # F-mlx puce, à experts : les experts choisis y sont convertis à chaque passe (gemma4.py)
RELAIS_PUCE = 4        # génération sur F-mlx : F.calculer_async toutes les 4 couches (comme llama.py)
NUMPY_MAX_OCTETS = 2_000_000_000   # au-delà, la référence numpy refuse le modèle (réservée aux miniatures)
TYPES_KV = ("f16", "f32", "q8_0")

# Tenseurs de chaque couche : nom dans le GGUF → nom ici
ATTENTION = {"attn_q": "q", "attn_k": "k", "attn_v": "v", "attn_output": "o"}
NORMES = {"attn_norm": "norme_attn", "attn_q_norm": "norme_q", "attn_k_norm": "norme_k", "ffn_norm": "norme_ffn"}
DENSE = {"ffn_gate": "porte", "ffn_up": "haut", "ffn_down": "bas"}
EXPERTS = {"ffn_gate_inp": "routeur", "ffn_gate_exps": "portes", "ffn_up_exps": "hauts", "ffn_down_exps": "bas"}


@dataclass(frozen=True)
class Hyper:
    """Hyperparamètres d'un GGUF qwen3 / qwen3moe, lus dans l'en-tête et vérifiés contre les tenseurs."""

    arch: str
    couches: int
    plongement: int            # E
    ff: int                    # largeur cachée du FFN dense (0 à experts)
    tetes: int                 # H
    tetes_kv: int              # Hkv
    dim_k: int                 # D de q et k (key_length)
    dim_v: int                 # D de v (value_length)
    vocabulaire: int
    contexte: int              # {arch}.context_length
    eps: float                 # RMSNorm
    rope_dims: int             # dimensions tournées de chaque tête
    rope_base: float
    rope_echelle: float        # facteur des positions (1 / rope.scaling.factor en interpolation linéaire)
    echelle_attention: float   # 1/√D, sauf {arch}.attention.scale
    lies: bool                 # pas de output.weight : la tête reprend token_embd.weight
    experts: int = 0           # N (qwen3moe)
    experts_actifs: int = 0    # k
    ff_expert: int = 0         # largeur cachée d'un expert


def _refus(meta: dict, message: str) -> ModeleNonPrisEnCharge:
    nom = meta.get("general.name") or meta.get("general.architecture") or "?"
    return ModeleNonPrisEnCharge(f"{nom} : {message}")


def lire_hyper(gguf) -> Hyper:
    """
    Lit et vérifie les hyperparamètres de `gguf` (gguf.ouvrir ; la lecture légère suffit : seules les clés et les
    dimensions des tenseurs servent). Refuse par ModeleNonPrisEnCharge (voir l'en-tête du module).
    """
    m = gguf.meta
    arch = str(m.get("general.architecture", ""))
    if arch not in ARCHS:
        raise ArchitectureInconnue(f"architecture « {arch} » : architectures/qwen3.py lit {', '.join(ARCHS)}")
    t = gguf.tenseurs

    def cle(nom: str, defaut=None, *, obligatoire: bool = False):
        v = m.get(f"{arch}.{nom}", defaut)
        if v is None and obligatoire:
            raise _refus(m, f"clé {arch}.{nom} absente de l'en-tête (fichier GGUF incomplet)")
        return v

    def entier(nom: str, defaut=None, *, obligatoire: bool = False) -> int | None:
        v = cle(nom, defaut, obligatoire=obligatoire)
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            if not v or len(set(v)) != 1:
                raise _refus(m, f"{arch}.{nom} varie d'une couche à l'autre ({sorted(set(v))}) : pas encore pris en "
                                f"charge")
            v = v[0]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) <= 0:
            raise _refus(m, f"{arch}.{nom} = {v!r} : entier positif attendu")
        return int(v)

    L = entier("block_count", obligatoire=True)
    E = entier("embedding_length", obligatoire=True)
    H = entier("attention.head_count", obligatoire=True)
    Hkv = entier("attention.head_count_kv", H)
    contexte = entier("context_length", obligatoire=True)
    eps = cle("attention.layer_norm_rms_epsilon", obligatoire=True)
    if H % Hkv:
        raise _refus(m, f"{H} têtes de requêtes pour {Hkv} têtes kv : il faut un multiple (GQA)")
    if cle("attention.key_length") is None and E % H:
        raise _refus(m, f"{arch}.attention.key_length absente et {E} n'est pas divisible par {H} têtes")
    Dk = entier("attention.key_length", E // H)
    Dv = entier("attention.value_length", Dk)
    N = cle("expert_count", 0) or 0
    if isinstance(N, bool) or not isinstance(N, (int, float)) or N < 0:
        raise _refus(m, f"{arch}.expert_count = {N!r} : entier attendu")
    N = int(N)
    if arch == "qwen3moe" and N <= 0:
        raise _refus(m, "qwen3moe sans experts (expert_count absent ou nul) : fichier incohérent")
    if arch == "qwen3" and N > 0:
        raise _refus(m, f"qwen3 à {N} experts : une variante que ce module ne connaît pas (qwen3moe attendu)")
    k = entier("expert_used_count", obligatoire=True) if N else 0
    if N and not 0 < k <= N:
        raise _refus(m, f"{k} experts actifs pour {N}")

    # RoPE : neox, partielle possible, interpolation linéaire possible ; YaRN refusée (pas dans F)
    rope_dims = entier("rope.dimension_count", Dk)
    if rope_dims % 2 or rope_dims > Dk:
        raise _refus(m, f"{arch}.rope.dimension_count = {rope_dims} : pair et au plus {Dk} attendu")
    base = float(cle("rope.freq_base", 10000.0))
    type_echelle = str(cle("rope.scaling.type", "none") or "none").lower()
    if type_echelle not in ("none", "linear"):
        raise _refus(m, f"mise à l'échelle RoPE « {type_echelle} » pas encore prise en charge (YaRN n'est pas dans "
                        f"l'interface F ; GGUF « long contexte » : prendre la version d'origine)")
    facteur = cle("rope.scaling.factor") if type_echelle == "linear" else None
    echelle = 1.0
    if facteur is not None:
        if float(facteur) <= 0:
            raise _refus(m, f"facteur de mise à l'échelle RoPE {facteur!r} : positif attendu")
        echelle = 1.0 / float(facteur)

    # Tenseurs : présence, formes (ordre NumPy = dims retournées), formats, et rien d'inattendu
    attendus: dict[str, tuple[int, ...]] = {}

    def forme(nom: str) -> tuple[int, ...] | None:
        x = t.get(nom)
        return None if x is None else tuple(int(d) for d in reversed(x.dims))

    def exiger(nom: str, attendue: tuple[int, ...] | None = None) -> tuple[int, ...]:
        f = forme(nom)
        if f is None:
            raise _refus(m, f"tenseur {nom} absent du fichier")
        if attendue is not None and f != attendue:
            raise _refus(m, f"tenseur {nom} de forme {f}, attendu {attendue} d'après l'en-tête")
        if t[nom].nom_type not in DECODEURS:
            raise _refus(m, f"tenseur {nom} au format {t[nom].nom_type}, pas encore décodé (quants.py)")
        attendus[nom] = f
        return f

    V, E_emb = exiger("token_embd.weight")
    if E_emb != E:
        raise _refus(m, f"token_embd.weight de largeur {E_emb}, {arch}.embedding_length = {E}")
    vocab_cle = entier("vocab_size")
    if vocab_cle is not None and vocab_cle != V:
        raise _refus(m, f"{arch}.vocab_size = {vocab_cle} mais token_embd.weight a {V} lignes")
    lies = "output.weight" not in t
    if not lies:
        exiger("output.weight", (V, E))
    exiger("output_norm.weight", (E,))
    Fh, Fe = 0, 0
    if N:
        Fe = exiger("blk.0.ffn_gate_exps.weight")[1]
        fe_cle = entier("expert_feed_forward_length")
        if fe_cle is not None and fe_cle != Fe:
            raise _refus(m, f"{arch}.expert_feed_forward_length = {fe_cle} mais blk.0.ffn_gate_exps.weight a {Fe} "
                            f"lignes par expert")
    else:
        Fh = exiger("blk.0.ffn_gate.weight")[0]
        ff_cle = entier("feed_forward_length")
        if ff_cle is not None and ff_cle != Fh:
            raise _refus(m, f"{arch}.feed_forward_length = {ff_cle} mais blk.0.ffn_gate.weight a {Fh} lignes")
    par_couche = {"attn_norm": (E,), "attn_q": (H * Dk, E), "attn_k": (Hkv * Dk, E), "attn_v": (Hkv * Dv, E),
                  "attn_output": (E, H * Dv), "attn_q_norm": (Dk,), "attn_k_norm": (Dk,), "ffn_norm": (E,)}
    if N:
        par_couche |= {"ffn_gate_inp": (N, E), "ffn_gate_exps": (N, Fe, E), "ffn_up_exps": (N, Fe, E),
                       "ffn_down_exps": (N, E, Fe)}
    else:
        par_couche |= {"ffn_gate": (Fh, E), "ffn_up": (Fh, E), "ffn_down": (E, Fh)}
    for l in range(L):
        for p, f in par_couche.items():
            exiger(f"blk.{l}.{p}.weight", f)
    inattendus = sorted(nom for nom in t if nom not in attendus)
    if inattendus:
        partages = [n for n in inattendus if "_shexp" in n]
        if partages:
            raise _refus(m, f"experts partagés ({partages[0]}…) : variante de qwen3moe que ce module ne calcule pas")
        reste = f" (et {len(inattendus) - 4} autres)" if len(inattendus) > 4 else ""
        raise _refus(m, f"tenseurs inattendus, qui changeraient le calcul : {', '.join(inattendus[:4])}{reste}")

    ech_att = cle("attention.scale")
    return Hyper(arch=arch, couches=L, plongement=E, ff=Fh, tetes=H, tetes_kv=Hkv, dim_k=Dk, dim_v=Dv, vocabulaire=V,
                 contexte=contexte, eps=float(eps), rope_dims=rope_dims, rope_base=base, rope_echelle=echelle,
                 echelle_attention=float(ech_att) if ech_att else Dk ** -0.5, lies=lies, experts=N,
                 experts_actifs=k, ff_expert=Fe)


def _arrondi(n: int, pas: int) -> int:
    return -(-n // pas) * pas


@inscrire(*ARCHS)
class Qwen3(Architecture):
    """qwen3 et qwen3moe contre F (voir l'en-tête du module)."""

    morceau: int = MORCEAU
    rejouer: bool = True           # un jeton de génération par F.rejouable (graphe tracé une fois par capacité de cache)
    relais: int = 0                # génération hors rejeu : F.calculer_async toutes les `relais` couches (0 : jamais)

    def __init__(self):
        self.h: Hyper | None = None
        self.plan = Plan()
        self.couches: list[dict[str, Any]] = []

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ModeleNonPrisEnCharge("architectures/qwen3.py calcule avec l'interface F : backend de calcul requis")
        plan = replace(plan) if plan is not None else Plan()      # copie : changer_memoire la modifie
        if plan.type_kv not in TYPES_KV:
            raise ValueError(f"Plan.type_kv = {plan.type_kv!r} : {', '.join(TYPES_KV)}")
        h = lire_hyper(gguf)
        octets = sum(int(getattr(t, "nb_octets", 0)) for t in gguf.tenseurs.values())
        if getattr(F, "exact", False) and octets > NUMPY_MAX_OCTETS:
            raise ModeleNonPrisEnCharge(f"{octets / 1e9:.1f} Go de poids : la référence numpy (poids décodés en float32, "
                                        f"calcul en float64) est réservée aux miniatures ; prendre ggml-cpu ou mlx")
        if plan.type_kv == "q8_0" and (h.tetes_kv * h.dim_k % 32 or h.tetes_kv * h.dim_v % 32):
            raise ModeleNonPrisEnCharge(f"cache KV q8_0 : largeur {h.tetes_kv * h.dim_k} non multiple de 32 ; "
                                        f"prendre type_kv f16")
        self.F, self.plan, self.h = F, plan, h
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.contexte_max, self.vocabulaire = h.contexte, h.vocabulaire
        self.capacite_max = max(1, min(int(plan.contexte), h.contexte))
        self.meta = gguf.meta

        def p(nom: str, dense: bool = False, ou: str | None = None):
            try:
                return F.poids(gguf, nom, dense=dense, ou=ou)
            except (ValueError, TypeError) as e:
                raise _refus(gguf.meta, f"tenseur {nom} illisible par le backend {getattr(F, 'nom', '?')} : {e}") from e

        self.emb = p("token_embd.weight")
        self.sortie = self.emb if h.lies else p("output.weight")
        self.norme = p("output_norm.weight", True)
        self.couches = []
        ffn = EXPERTS if h.experts else DENSE
        for l in range(h.couches):
            # Plan.couches_sur_carte : les N premières couches sur la carte, le reste sur le processeur (lot C3)
            ou = None if plan.couches_sur_carte is None else ("carte" if l < plan.couches_sur_carte else "cpu")
            b = f"blk.{l}."
            c = {ici: p(b + gg + ".weight", ou=ou) for gg, ici in ATTENTION.items()}
            c.update({ici: p(b + gg + ".weight", True, ou) for gg, ici in NORMES.items()})
            c.update({ici: p(b + gg + ".weight", ou=ou) for gg, ici in ffn.items()})
            self.couches.append(c)
        # Extensions de backend (F.noyau) et leurs replis génériques (voir l'en-tête du module)
        self._lin_groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
        self._porte_haut = F.noyau("porte_haut", lambda x, porte, haut, act: F.swiglu(F.lin(x, porte), F.lin(x, haut)))
        self._rope_qkv = F.noyau("rope_qkv", self._rope_qkv_generique)
        # RMSNorm et projections en un lancement (F-mlx, en génération) ; repli : la norme, puis les extensions
        self._norme_lin_groupe = F.noyau("norme_lin_groupe", lambda x, wn, eps, poids, biais: self._lin_groupe(
            F.rms_norm(x, wn, eps=eps), poids, biais))
        self._norme_porte_haut = F.noyau("norme_porte_haut", lambda x, wn, eps, porte, haut, act: self._porte_haut(
            F.rms_norm(x, wn, eps=eps), porte, haut, act))
        self._etape_rejouee = F.rejouable(self._etape)
        # Graphe de capacité fixe seulement si F rejoue vraiment (F-ggml) ; ailleurs la passe ordinaire, qui ne lit que
        # les n places écrites (llama.py : sur F-mlx, le masque refait à chaque couche coûtait 3 à 4 %).
        self.rejouer = (type(F).rejouable is not InterfaceCalcul.rejouable
                        and getattr(F, "rejeu_generation", True))
        if getattr(F, "nom", "") == "mlx":
            self.morceau = MORCEAU_PUCE_EXPERTS if h.experts else MORCEAU_PUCE
            self.relais = RELAIS_PUCE

    # ---------- états

    @property
    def instantanes(self) -> int:
        return 2 if self.plan.memoire == "econome" else 4

    def changer_memoire(self, memoire: str) -> dict:
        """« econome » : 2 instantanés de conversation au lieu de 4 (les caches KV sont la seule mémoire variable)."""
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"mémoire « {memoire} » : rapide ou econome")
        self.plan.memoire = memoire
        return {"memoire": memoire, "pris_en_compte": True, "instantanes_max": self.instantanes}

    def etat_neuf(self) -> EtatCouches:
        """Caches vides (capacité 0) : ils sont créés au premier avancer, à la taille du prompt."""
        return EtatCouches(self.F, [{"K": None, "V": None} for _ in range(self.h.couches)])

    def tronquable(self, n: int, c: int) -> bool:
        """Toujours (0 < c ≤ n) : les caches K et V sont linéaires, la place p tient la position p."""
        return 0 < c <= n

    def tronquer(self, etat: EtatCouches, c: int) -> EtatCouches:
        if not self.tronquable(etat.longueur, c):
            raise ValueError(f"tronquer : {c} jetons sur {etat.longueur}")
        copie = etat.copie()
        copie.longueur, copie.ids = c, list(etat.ids[:c])
        return copie

    def capacite(self, etat: EtatCouches) -> int:
        """Positions que les caches de `etat` peuvent tenir sans grandir."""
        K = etat.couches[0]["K"] if etat.couches else None
        return 0 if K is None else int(self.F.forme(K)[0])

    def _reserver(self, etat: EtatCouches, besoin: int) -> None:
        """Garantit la place de `besoin` positions : agrandit les caches (au moins de moitié, par paliers de PAS_CACHE)
        en ne recopiant que les etat.longueur positions utiles. Refuse au-delà de capacite_max."""
        cap = self.capacite(etat)
        if besoin <= cap:
            return
        if besoin > self.capacite_max:
            raise ValueError(f"contexte dépassé : {besoin} jetons pour {self.capacite_max} au plus (Plan.contexte = "
                             f"{self.plan.contexte}, {self.h.arch}.context_length = {self.h.contexte})")
        F, h, n = self.F, self.h, etat.longueur
        neuve = min(self.capacite_max, _arrondi(max(besoin, cap + cap // 2), PAS_CACHE))
        utiles = F.entree(np.arange(n, dtype=np.int32)) if n else None
        largeurs = {"K": h.tetes_kv * h.dim_k, "V": h.tetes_kv * h.dim_v}
        nouveaux = []
        for c in etat.couches:
            for nom, largeur in largeurs.items():
                cache = F.cache_kv(neuve, largeur, self.plan.type_kv)
                if n:
                    # set_rows attend des valeurs f32 : un cache f16 ou q8_0 relu en f32 se réécrit à l'identique
                    cache = F.set_rows(cache, utiles, F.convertir(F.vue(c[nom], 0, 0, n), "f32"))
                c[nom] = cache
                nouveaux.append(cache)
        F.calculer(*nouveaux)                  # les anciens caches peuvent partir tout de suite

    # ---------- passe avant

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        if images is not None:
            raise ValueError(f"{self.h.arch} : ce modèle ne lit pas d'images")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : identifiant de jeton hors de [0, {self.vocabulaire})")
        self._reserver(etat, etat.longueur + len(ids))
        if len(ids) == 1 and not tous_les_logits and self.rejouer:
            return self._un_jeton(ids[0], etat)
        sorties = []
        for a in range(0, len(ids), self.morceau):
            bout = ids[a : a + self.morceau]
            z = self._passe(bout, etat, tous_les_logits or a + len(bout) == len(ids), tous_les_logits)
            if z is not None:
                sorties.append(z)
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties, axis=0)

    def _rope_qkv_generique(self, q, k, v, pos, cache, *, H, Hkv, D, Dv, dims, mode, base, echelle, facteurs):
        """Repli de l'extension « rope_qkv » (contrat de llama.py) : (rope(q) (T, H, D), rope(k) (T, Hkv·D), v) ; le
        cache ne sert qu'au backend (son type, pour y préparer k et v)."""
        F = self.F
        T = F.forme(q)[0]
        q = F.rope(F.reshape(q, (T, H, D)), pos, dims=dims, mode=mode, base=base, echelle=echelle, facteurs=facteurs)
        k = F.rope(F.reshape(k, (T, Hkv, D)), pos, dims=dims, mode=mode, base=base, echelle=echelle, facteurs=facteurs)
        return q, F.reshape(k, (T, Hkv * D)), v

    def _corps(self, x, pos, caches: list, vue: int, pos_q=None, relais: int = 0):
        """Les couches sur x (T, E) aux positions `pos` (T,) : k et v écrits dans caches = [K0, V0, K1, V1, …] (la
        liste reçoit les tenseurs écrits), l'attention lit les `vue` premières places des caches (pos_q : positions
        des requêtes, par défaut les T dernières de la vue). relais > 0 : F.calculer_async(x) toutes les `relais`
        couches (jamais dans une fonction rejouée). Rend x."""
        F, h = self.F, self.h
        T = F.forme(x)[0]
        H, Hkv, Dk, Dv = h.tetes, h.tetes_kv, h.dim_k, h.dim_v
        for l, c in enumerate(self.couches):
            if relais and l and l % relais == 0:
                F.calculer_async(x)                     # la puce calcule ces couches pendant que Python écrit la suite
            q, k, v = self._norme_lin_groupe(x, c["norme_attn"], h.eps, (c["q"], c["k"], c["v"]), (None, None, None))
            q = F.reshape(F.rms_norm(F.reshape(q, (T, H, Dk)), c["norme_q"], eps=h.eps), (T, H * Dk))
            k = F.reshape(F.rms_norm(F.reshape(k, (T, Hkv, Dk)), c["norme_k"], eps=h.eps), (T, Hkv * Dk))
            q, k, v = self._rope_qkv(q, k, v, pos, caches[2 * l], H=H, Hkv=Hkv, D=Dk, Dv=Dv, dims=h.rope_dims,
                                     mode="neox", base=h.rope_base, echelle=h.rope_echelle, facteurs=None)
            caches[2 * l] = K = F.set_rows(caches[2 * l], pos, k)
            caches[2 * l + 1] = V = F.set_rows(caches[2 * l + 1], pos, v)
            K = F.reshape(F.vue(K, 0, 0, vue), (vue, Hkv, Dk))                             # vues prises APRÈS l'écriture
            V = F.reshape(F.vue(V, 0, 0, vue), (vue, Hkv, Dv))
            o = F.attention(q, K, V, echelle=h.echelle_attention, causale=True, pos_q=pos_q)   # (T, H, Dv)
            x = self._residu(x, F.reshape(o, (T, H * Dv)), c["o"], T)
            if h.experts:
                x = F.add(x, self._experts(c, F.rms_norm(x, c["norme_ffn"], eps=h.eps), T))
            else:
                f = self._norme_porte_haut(x, c["norme_ffn"], h.eps, c["porte"], c["haut"], "silu")
                x = self._residu(x, f, c["bas"], T)
        return x

    def _experts(self, c: dict, a, T: int):
        """Bloc d'experts de qwen3moe : routeur softmax, k plus grands, poids renormalisés, experts SwiGLU."""
        F, h = self.F, self.h
        p = F.softmax(F.lin(a, c["routeur"]))                                    # (T, N)
        ids = F.top_k(p, h.experts_actifs)                                       # (T, k)
        w = F.gather(p, ids)
        w = F.div(w, F.reshape(F.sum(w, axe=-1), (T, 1)))
        return F.moe(a, (c["portes"], c["hauts"], c["bas"]), ids, w, activation="silu")

    def _residu(self, x, entree, w, T: int):
        """x + lin(entree, w). Un jeton : x passe comme biais de la projection (même calcul, l'addition se fait dans
        le produit : un lancement de moins sur F-mlx, où chacun coûte en génération)."""
        F = self.F
        if T == 1:
            return F.lin(entree, w, F.reshape(x, (self.h.plongement,)))
        return F.add(x, F.lin(entree, w))

    def _etape(self, ids, pos, caches: list):
        """Un jeton de génération, en pur graphe pour F.rejouable : ids (1,) et pos (1,) i32, caches de capacité C
        lus en entier (vue de taille fixe : les places pas encore écrites sont cachées par la causalité, pos_k >
        pos_q). Ne dépend que des formes : le graphe se rejoue tant que C ne change pas. Rend (logits, caches)."""
        caches = list(caches)
        C = self.F.forme(caches[0])[0]
        x = self._corps(self.F.get_rows(self.emb, ids), pos, caches, C, pos_q=pos)
        return self.F.lin(self.F.rms_norm(x, self.norme, eps=self.h.eps), self.sortie), caches

    def _un_jeton(self, i: int, etat: EtatCouches):
        F = self.F
        if getattr(F, "anticipation", False) and getattr(self._etape_rejouee, "actif", False):
            # F-mlx, étape rejouée : le jeton suivant (le plus probable) est lancé d'avance (anticipation.py)
            def lancer(ids, p, caches):
                return self._etape_rejouee(ids, F.entree(np.array([p], dtype=np.int32)), caches)

            def ranger(e, caches):
                for l, c in enumerate(e.couches):
                    c["K"], c["V"] = caches[2 * l], caches[2 * l + 1]
            return anticipation.un_jeton(self, i, etat, lancer,
                                         lambda e: [c[nom] for c in e.couches for nom in ("K", "V")], ranger,
                                         self.capacite(etat))
        caches = [c[nom] for c in etat.couches for nom in ("K", "V")]
        z, caches = self._etape_rejouee(F.entree(np.array([i], dtype=np.int32)),
                                        F.entree(np.array([etat.longueur], dtype=np.int32)), caches)
        for l, c in enumerate(etat.couches):
            c["K"], c["V"] = caches[2 * l], caches[2 * l + 1]
        z = F.vers_numpy(z)
        etat.longueur += 1
        etat.ids.append(i)
        return z

    def _passe(self, ids: list[int], etat: EtatCouches, logits: bool, tous: bool):
        """Une passe sur `ids` (au plus `morceau` jetons) : écrit leurs clés et valeurs dans les caches, met etat à
        jour, et rend les logits (du dernier jeton, ou de tous si `tous`) si `logits`, sinon None."""
        F, h = self.F, self.h
        T, p0 = len(ids), etat.longueur
        n = p0 + T
        pos = F.entree(np.arange(p0, n, dtype=np.int32))
        x = F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32)))              # (T, E)
        caches = [cache[nom] for cache in etat.couches for nom in ("K", "V")]
        x = self._corps(x, pos, caches, n, relais=self.relais if T == 1 else 0)
        for l, cache in enumerate(etat.couches):
            cache["K"], cache["V"] = caches[2 * l], caches[2 * l + 1]
        z = None
        if logits:
            if not tous:
                x = F.vue(x, 0, T - 1, T)
            z = F.lin(F.rms_norm(x, self.norme, eps=h.eps), self.sortie)                 # (1 ou T, V)
            F.calculer(z, *caches)
            z = F.vers_numpy(z)
        else:
            F.calculer(*caches)
        etat.longueur = n
        etat.ids.extend(ids)
        return z

    def fermer(self) -> None:
        liberer = getattr(getattr(self, "_etape_rejouee", None), "liberer", None)
        if liberer is not None:
            liberer()                                   # graphes rejoués de F-ggml
        self._etape_rejouee = None
        self.couches, self.emb, self.sortie, self.norme = [], None, None, None


__all__ = ["ARCHS", "Hyper", "MORCEAU", "PAS_CACHE", "Qwen3", "lire_hyper"]
