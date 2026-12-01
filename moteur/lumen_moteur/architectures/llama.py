# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Le transformeur classique, écrit UNE fois contre l'interface de calcul F (calcul/interface.py), sans MLX ni ggml :
docs/multiplateforme.md, lot A1.

  llama     Llama 2 et 3.x (BaronLLM 8B), distillats DeepSeek-R1 sur Llama, Mistral 7B et Mistral-Nemo (leurs GGUF
            portent general.architecture = « llama »)
  qwen2     Qwen2 et Qwen2.5 (Coder 7B abliterate, WhiteRabbitNeo, mon-ia), distillats DeepSeek-R1 sur Qwen
  mistral   mêmes calculs que llama, clés « mistral.* » (valeur prévue par le registre ; aucun GGUF de l'utilisateur)

Une couche, pour T jetons x (T, E) :
  a = rms_norm(x, attn_norm)
  q, k, v = lin(a, attn_q, bq), lin(a, attn_k, bk), lin(a, attn_v, bv)     biais : qwen2 (et tout biais présent)
  q, k = rope(q), rope(k)        llama : paires adjacentes (« normal » : la conversion GGUF a permuté les lignes de
                                 attn_q et attn_k pour cela) ; qwen2 : paires (i, i + D/2) (« neox »)
                                 base {arch}.rope.freq_base ; mise à l'échelle llama3 : facteurs rope_freqs.weight ;
                                 interpolation linéaire : {arch}.rope.scaling.factor (ou rope.scale_linear)
  K, V ← cache ; o = attention(q, K, V, échelle 1/√D, causale)          GQA : tête q h → tête kv h // (H / Hkv)
  x = x + lin(o, attn_output)
  a = rms_norm(x, ffn_norm)
  x = x + lin(swiglu(lin(a, ffn_gate), lin(a, ffn_up)), ffn_down)
puis rms_norm(output_norm) et la tête output.weight, ou token_embd.weight si les plongements sont liés (Llama 3.2,
petits Qwen2.5).

Toutes les dimensions viennent de l'en-tête (lire_hyper) ; ce qui manque ou n'est pas encore calculé (MoE Mixtral,
YaRN, têtes kv variables par couche, format que quants.py ne décode pas) est refusé au chargement, en français, par
catalogue.ModeleNonPrisEnCharge, jamais au milieu d'un calcul.

État d'une séquence (architectures.EtatCouches) : par couche, les caches K et V (F.cache_kv, type Plan.type_kv). Ils
GRANDISSENT à la demande, sans recharger le modèle : capacité arrondie à PAS_CACHE jetons, agrandie d'au moins moitié
quand il faut plus de place (on ne recopie que les positions utiles), jusqu'à min(Plan.contexte,
{arch}.context_length). Les instantanés de conversation du générateur (copier_etat) copient donc peu tant que la
conversation est courte. Les longs prompts sont lus par morceaux de `morceau` jetons (512 ; 1 024 sur F-mlx puce, où
chaque passe déquantifie les matrices en float16 : MORCEAU_PUCE) : mémoire bornée, mêmes logits aux arrondis près. Un
jeton de génération passe par F.rejouable (_etape) : l'attention lit tout le cache, de capacité fixe, avec pos_q = la
position du jeton (les places pas encore écrites sont cachées par la causalité) ; le graphe ne se retrace que quand la
capacité change (F-ggml : 0,2 ms par jeton au lieu de 4 à 9 ; F-mlx : mx.compile, calcul/mlx/rejeu.py, et le jeton
suivant le plus probable lancé d'avance, anticipation.py). Seulement sur un backend qui rejoue vraiment (il redéfinit
F.rejouable) : ailleurs (numpy, mlx-cpu), le jeton passe par la passe ordinaire, qui ne lit que les n places écrites.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from ..calcul.interface import InterfaceCalcul
from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS
from . import Architecture, ArchitectureInconnue, EtatCouches, Plan, anticipation, inscrire

PAS_CACHE = 256        # palier de capacité des caches K et V, en jetons
MORCEAU = 512          # jetons par passe dans une lecture de prompt (comme le n_ubatch de llama.cpp)
# Sur F-mlx puce, les formats lus tels quels (Q4_K, Q6_K…) sont déquantifiés en float16 à CHAQUE passe : des passes de
# 1 024 jetons en font deux fois moins. Créneau puce du 27/11/2026, Qwen2.5-Coder 7B, prompt de 2 296 jetons :
# 566 jetons/s par 512, 643 par 1 024, 638 par 2 048, 594 en une passe (Ollama R0 : 651).
MORCEAU_PUCE = 1024
RELAIS_PUCE = 4        # génération sur F-mlx : F.calculer_async toutes les 4 couches (voir Llama.charger)
NUMPY_MAX_OCTETS = 2_000_000_000   # au-delà, la référence numpy refuse le modèle (un 7B y prendrait plus de 50 Go)

# general.architecture → mode de RoPE (llama_model_rope_type de llama.cpp : NORM pour llama, NEOX pour qwen2)
MODES_ROPE = {"llama": "normal", "mistral": "normal", "qwen2": "neox"}
TYPES_KV = ("f16", "f32", "q8_0")

# Tenseurs de chaque couche : nom dans le GGUF → nom ici. Les biais sont facultatifs (qwen2 a ceux de q, k, v).
MATRICES = {"attn_q": "q", "attn_k": "k", "attn_v": "v", "attn_output": "o", "ffn_gate": "porte", "ffn_up": "haut",
            "ffn_down": "bas"}
NORMES = {"attn_norm": "norme_attn", "ffn_norm": "norme_ffn"}


@dataclass(frozen=True)
class Hyper:
    """Hyperparamètres d'un GGUF llama / qwen2 / mistral, lus dans l'en-tête et vérifiés contre les tenseurs."""

    arch: str
    couches: int
    plongement: int            # E
    ff: int                    # largeur cachée du SwiGLU
    tetes: int                 # H
    tetes_kv: int              # Hkv
    dim_k: int                 # dimension d'une tête de q et de k
    dim_v: int                 # dimension d'une tête de v
    vocabulaire: int
    contexte: int              # {arch}.context_length
    eps: float                 # RMSNorm
    rope_mode: str             # "normal" ou "neox"
    rope_dims: int             # dimensions tournées de chaque tête (les autres passent telles quelles)
    rope_base: float
    rope_echelle: float        # facteur des positions (1 / rope.scaling.factor en interpolation linéaire)
    facteurs_rope: bool        # rope_freqs.weight présent (mise à l'échelle llama3)
    echelle_attention: float   # 1/√dim_k, sauf {arch}.attention.scale
    lies: bool                 # pas de output.weight : la tête reprend token_embd.weight
    biais: tuple[str, ...]     # projections qui ont un biais (« attn_q », « attn_k »…), les mêmes à chaque couche


def _refus(gguf_meta: dict, message: str) -> ModeleNonPrisEnCharge:
    nom = gguf_meta.get("general.name") or gguf_meta.get("general.architecture") or "?"
    return ModeleNonPrisEnCharge(f"{nom} : {message}")


def lire_hyper(gguf) -> Hyper:
    """
    Lit et vérifie les hyperparamètres de `gguf` (gguf.ouvrir, la lecture légère suffit : seules les clés et les
    dimensions des tenseurs servent, jamais les poids). Refuse par ModeleNonPrisEnCharge, avec la raison en français :
    une clé ou un tenseur obligatoire absent, des formes incohérentes, un format que quants.py ne décode pas, et ce
    qui n'est pas encore calculé (experts, YaRN, têtes kv différentes d'une couche à l'autre).
    """
    m = gguf.meta
    arch = str(m.get("general.architecture", ""))
    if arch not in MODES_ROPE:
        raise ArchitectureInconnue(f"architecture « {arch} » : architectures/llama.py lit {', '.join(MODES_ROPE)}")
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
        if not isinstance(v, (int, float)) or int(v) != v or int(v) <= 0:
            raise _refus(m, f"{arch}.{nom} = {v!r} : entier positif attendu")
        return int(v)

    L = entier("block_count", obligatoire=True)
    E = entier("embedding_length", obligatoire=True)
    H = entier("attention.head_count", obligatoire=True)
    Hkv = entier("attention.head_count_kv", H)
    contexte = entier("context_length", obligatoire=True)
    eps = cle("attention.layer_norm_rms_epsilon", obligatoire=True)
    experts = cle("expert_count")
    if isinstance(experts, (int, float)) and experts > 0:
        raise _refus(m, f"{arch} à experts (MoE, type Mixtral) : pas encore pris en charge par architectures/llama.py")
    if H % Hkv:
        raise _refus(m, f"{H} têtes de requêtes pour {Hkv} têtes kv : il faut un multiple (GQA)")
    if cle("attention.key_length") is None and E % H:
        raise _refus(m, f"{arch}.attention.key_length absente et {E} n'est pas divisible par {H} têtes")
    Dk = entier("attention.key_length", E // H)
    Dv = entier("attention.value_length", Dk)

    # RoPE
    rope_dims = entier("rope.dimension_count", Dk)
    if rope_dims % 2 or rope_dims > Dk:
        raise _refus(m, f"{arch}.rope.dimension_count = {rope_dims} : pair et au plus {Dk} attendu")
    base = float(cle("rope.freq_base", 10000.0))
    type_echelle = str(cle("rope.scaling.type", "none") or "none").lower()
    if type_echelle not in ("none", "linear"):
        raise _refus(m, f"mise à l'échelle RoPE « {type_echelle} » pas encore prise en charge (YaRN n'est pas dans "
                        f"l'interface F ; linear et rope_freqs de Llama 3 le sont)")
    facteur = cle("rope.scaling.factor") if type_echelle == "linear" else None
    facteur = facteur if facteur is not None else cle("rope.scale_linear")
    echelle = 1.0
    if facteur is not None:
        if float(facteur) <= 0:
            raise _refus(m, f"facteur de mise à l'échelle RoPE {facteur!r} : positif attendu")
        echelle = 1.0 / float(facteur)

    # Tenseurs : présence, formes (ordre NumPy = dims retournées) et formats
    def forme(nom: str) -> tuple[int, ...] | None:
        x = t.get(nom)
        return None if x is None else tuple(reversed(x.dims))

    def exiger(nom: str, attendue: tuple[int, ...] | None = None) -> tuple[int, ...]:
        f = forme(nom)
        if f is None:
            raise _refus(m, f"tenseur {nom} absent du fichier")
        if attendue is not None and f != attendue:
            raise _refus(m, f"tenseur {nom} de forme {f}, attendu {attendue} d'après l'en-tête")
        if t[nom].nom_type not in DECODEURS:
            raise _refus(m, f"tenseur {nom} au format {t[nom].nom_type}, pas encore décodé (quants.py)")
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
    facteurs = "rope_freqs.weight" in t
    if facteurs:
        exiger("rope_freqs.weight", (rope_dims // 2,))

    ff_porte = exiger("blk.0.ffn_gate.weight")
    Fh = ff_porte[0]
    ff_cle = entier("feed_forward_length")
    if ff_cle is not None and ff_cle != Fh:
        raise _refus(m, f"{arch}.feed_forward_length = {ff_cle} mais blk.0.ffn_gate.weight a {Fh} lignes")
    attendues = {"attn_q": (H * Dk, E), "attn_k": (Hkv * Dk, E), "attn_v": (Hkv * Dv, E), "attn_output": (E, H * Dv),
                 "ffn_gate": (Fh, E), "ffn_up": (Fh, E), "ffn_down": (E, Fh)}
    biais = tuple(p for p in attendues if f"blk.0.{p}.bias" in t)
    for l in range(L):
        b = f"blk.{l}."
        for p, f in attendues.items():
            exiger(b + p + ".weight", f)
        for p in biais:
            exiger(b + p + ".bias", (attendues[p][0],))
        for p in attendues:
            if p not in biais and b + p + ".bias" in t:
                raise _refus(m, f"biais {b}{p}.bias présent dans cette couche seulement : fichier incohérent")
        for p in NORMES:
            exiger(b + p + ".weight", (E,))
    if f"blk.{L}.attn_q.weight" in t:
        raise _refus(m, f"tenseurs au-delà de {arch}.block_count = {L} (couche MTP ou fichier incohérent)")

    ech_att = cle("attention.scale")
    return Hyper(arch=arch, couches=L, plongement=E, ff=Fh, tetes=H, tetes_kv=Hkv, dim_k=Dk, dim_v=Dv, vocabulaire=V,
                 contexte=contexte, eps=float(eps), rope_mode=MODES_ROPE[arch], rope_dims=rope_dims, rope_base=base,
                 rope_echelle=echelle, facteurs_rope=facteurs,
                 echelle_attention=float(ech_att) if ech_att else Dk ** -0.5, lies=lies, biais=biais)


def _arrondi(n: int, pas: int) -> int:
    return -(-n // pas) * pas


@inscrire("llama", "qwen2", "mistral")
class Llama(Architecture):
    """llama, qwen2 et mistral contre F (voir l'en-tête du module)."""

    morceau: int = MORCEAU
    rejouer: bool = True           # un jeton de génération par F.rejouable (graphe tracé une fois par capacité de cache)
    relais: int = 0                # génération hors rejeu : F.calculer_async toutes les `relais` couches (0 : jamais)

    def __init__(self):
        self.h: Hyper | None = None
        self.plan = Plan()
        self.couches: list[dict] = []

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ModeleNonPrisEnCharge("architectures/llama.py calcule avec l'interface F : backend de calcul requis")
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
        self.chemin = str(getattr(gguf, "fichiers", [""])[0])
        self.contexte_max, self.vocabulaire = h.contexte, h.vocabulaire
        self.capacite_max = max(1, min(int(plan.contexte), h.contexte))
        self.meta = gguf.meta
        self.emb = F.poids(gguf, "token_embd.weight")
        self.sortie = self.emb if h.lies else F.poids(gguf, "output.weight")
        self.norme = F.poids(gguf, "output_norm.weight", dense=True)
        self.facteurs = F.poids(gguf, "rope_freqs.weight", dense=True) if h.facteurs_rope else None
        self.couches = []
        for l in range(h.couches):
            # Plan.couches_sur_carte : les N premières couches sur la carte, le reste sur le processeur (lot C3)
            ou = None if plan.couches_sur_carte is None else ("carte" if l < plan.couches_sur_carte else "cpu")
            b = f"blk.{l}."
            c = {ici: F.poids(gguf, b + gg + ".weight", ou=ou) for gg, ici in MATRICES.items()}
            c.update({ici: F.poids(gguf, b + gg + ".weight", dense=True, ou=ou) for gg, ici in NORMES.items()})
            c.update({"b" + ici: (F.poids(gguf, b + gg + ".bias", dense=True, ou=ou) if gg in h.biais else None)
                      for gg, ici in MATRICES.items()})
            self.couches.append(c)
        # Extensions de backend (F.noyau) : q, k et v lues ensemble, porte, haut et SiLU en un noyau (F-mlx, en
        # génération) ; repli : les F.lin un par un, comme avant.
        self._lin_groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
        self._porte_haut = F.noyau("porte_haut", lambda x, porte, haut, act: F.swiglu(F.lin(x, porte), F.lin(x, haut)))
        self._rope_qkv = F.noyau("rope_qkv", self._rope_qkv_generique)
        # RMSNorm et projections en un lancement (F-mlx, en génération) ; repli : la norme, puis les extensions
        self._norme_lin_groupe = F.noyau("norme_lin_groupe", lambda x, wn, eps, poids, biais: self._lin_groupe(
            F.rms_norm(x, wn, eps=eps), poids, biais))
        self._norme_porte_haut = F.noyau("norme_porte_haut", lambda x, wn, eps, porte, haut, act: self._porte_haut(
            F.rms_norm(x, wn, eps=eps), porte, haut, act))
        self._etape_rejouee = F.rejouable(self._etape)
        # Graphe de capacité fixe seulement si F rejoue vraiment (F-ggml ; F-mlx sur la puce : mx.compile, lot O2, où
        # l'attention d'un jeton ne lit que les pos_q + 1 premières places).
        self.rejouer = (type(F).rejouable is not InterfaceCalcul.rejouable
                        and getattr(F, "rejeu_generation", True))
        if getattr(F, "nom", "") == "mlx":
            self.morceau = MORCEAU_PUCE
            conseil = getattr(F, "morceau_prompt", None)      # F-mlx : passes plus longues si l'essentiel des
            if callable(conseil) and self.morceau == MORCEAU_PUCE:   # matrices se déquantifie en float16 (Q6_K…)
                formats: dict = {}
                for nom_t, t in gguf.tenseurs.items():
                    if nom_t.startswith("blk.") and len(t.dims) == 2:
                        formats[t.nom_type] = formats.get(t.nom_type, 0) + int(t.nb_octets)
                self.morceau = conseil(formats, MORCEAU_PUCE)
            # Génération sur F-mlx (paresseux) : lancer le calcul toutes les RELAIS_PUCE couches pendant que Python
            # écrit la suite du graphe (≈ 2 ms par jeton) ; mesuré en A/B entrelacé, 300 et 2 300 jetons de contexte :
            # 4 à 6 % plus rapide (40,9 ms par jeton au lieu de 42,7 ; 42,5 au lieu de 45,2).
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
        """Toujours (0 < c ≤ n) : les caches K et V sont linéaires, la place p tient la position p ; les places au-delà
        de la longueur sont ignorées puis réécrites."""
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

    def _rope(self, x, pos):
        h = self.h
        return self.F.rope(x, pos, dims=h.rope_dims, mode=h.rope_mode, base=h.rope_base, echelle=h.rope_echelle,
                           facteurs=self.facteurs)

    def _rope_qkv_generique(self, q, k, v, pos, cache, *, H, Hkv, D, Dv, dims, mode, base, echelle, facteurs):
        """Repli de l'extension « rope_qkv » : (rope(q) (T, H, D), rope(k) (T, Hkv·D), v) avec F.rope ; le cache ne
        sert qu'au backend (son type, pour y préparer k et v)."""
        F = self.F
        T = F.forme(q)[0]
        q = self._rope(F.reshape(q, (T, H, D)), pos)
        k = F.reshape(self._rope(F.reshape(k, (T, Hkv, D)), pos), (T, Hkv * D))
        return q, k, v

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
            q, k, v = self._norme_lin_groupe(x, c["norme_attn"], h.eps, (c["q"], c["k"], c["v"]),
                                             (c["bq"], c["bk"], c["bv"]))
            q, k, v = self._rope_qkv(q, k, v, pos, caches[2 * l], H=H, Hkv=Hkv, D=Dk, Dv=Dv, dims=h.rope_dims,
                                     mode=h.rope_mode, base=h.rope_base, echelle=h.rope_echelle, facteurs=self.facteurs)
            caches[2 * l] = K = F.set_rows(caches[2 * l], pos, k)
            caches[2 * l + 1] = V = F.set_rows(caches[2 * l + 1], pos, v)
            K = F.reshape(F.vue(K, 0, 0, vue), (vue, Hkv, Dk))                             # vues prises APRÈS l'écriture
            V = F.reshape(F.vue(V, 0, 0, vue), (vue, Hkv, Dv))
            o = F.attention(q, K, V, echelle=h.echelle_attention, causale=True, pos_q=pos_q)   # (T, H, Dv)
            x = self._residu(x, F.reshape(o, (T, H * Dv)), c["o"], c["bo"], T)
            if c["bporte"] is None and c["bhaut"] is None:
                f = self._norme_porte_haut(x, c["norme_ffn"], h.eps, c["porte"], c["haut"], "silu")
            else:
                a = F.rms_norm(x, c["norme_ffn"], eps=h.eps)
                f = F.swiglu(F.lin(a, c["porte"], c["bporte"]), F.lin(a, c["haut"], c["bhaut"]))
            x = self._residu(x, f, c["bas"], c["bbas"], T)
        return x

    def _residu(self, x, entree, w, biais, T: int):
        """x + lin(entree, w, biais). Un jeton sans biais : x passe comme biais de la projection (même calcul, l'addition
        se fait dans le produit : un lancement de moins sur F-mlx, où chacun coûte en génération)."""
        F = self.F
        if T == 1 and biais is None:
            return F.lin(entree, w, F.reshape(x, (self.h.plongement,)))
        return F.add(x, F.lin(entree, w, biais))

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
        self.couches, self.emb, self.sortie, self.norme, self.facteurs = [], None, None, None, None


__all__ = ["Hyper", "Llama", "MORCEAU", "PAS_CACHE", "lire_hyper"]
