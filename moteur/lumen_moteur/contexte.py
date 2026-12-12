# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Contexte (mémoire de travail, en jetons) que le moteur peut se permettre pour un modèle, sur un Mac (MLX) : décembre
2026. Avant, Lumen lançait le moteur sans --contexte : 32 768 jetons pour tous les modèles, quelle que soit leur
mémoire, et l'interface ne pouvait pas aller au-delà (src/chat.ts, « lumen-memoire-reelle »).

  octets_par_jeton(meta, type_kv="f16")   mémoire d'UN jeton de plus dans l'état d'une conversation, dans NOTRE
                                          implémentation (ce qui grandit avec la conversation) ;
  octets_fixes(meta)                      ce qui ne grandit pas (états récurrents GDN, PLE) ;
  plafond(memoire, ram)                   mémoire que le processus du moteur peut occuper en tout, selon le mode ;
  choisir(…)                              le contexte retenu, et pourquoi (dictionnaire pour le journal et /props) ;
  mesurer(arch, meta, memoire) → Reglage  (MLX) empreinte après le chargement, mémoire disponible, arène des experts ;
                                          Reglage.pour(mode) refait le calcul pour un mode (changement à chaud) ;
  appliquer(arch, reglage, contexte)      capacite_max (qwen35), budget des instantanés, arène élastique (Flash-Next) ;
  reservation(jetons, reponse, contexte)  la place qu'une requête réserve VRAIMENT : son prompt et un bloc de réponse
                                          (BLOC), un bloc de plus quand la réponse s'allonge (generateur.py) ;
  arene_cible(…)                          la taille de l'arène élastique pour cette place (modele.preparer_contexte) :
                                          ne rétrécit que sous la pression du plafond du mode, avec une marge.

Le contexte retenu ici est ce que le moteur PEUT tenir ; ce qu'une conversation occupe se réserve au fur et à mesure.
Jusqu'au 08/12/2026, chaque requête réservait d'avance prompt + max_tokens, c'est-à-dire le contexte entier pour une
requête sans max_tokens (toutes celles de Lumen) : en econome, l'arène des experts tombait de 5,67 à 3,25 Gio à chaque
message (puis remontait pour le préchauffage suivant, max_tokens 1), pour 7 000 à 27 000 jetons vraiment occupés.

Ce que coûte un jeton (mesuré sur le code, docs/attention.md et l'en-tête de qwen35.py) :
  qwen4exp (Flash-Next)  12 couches d'attention QSA sur 48 (une sur 4) : K et V en float16 (2 têtes × 256 × 2), plus
                         la clé brute de l'indexeur (128 float32) et la clé de bloc (128 float32 pour 4 jetons) :
                         2 688 o par couche, 32 256 o (31,5 Kio) par jeton. « compress_ratios = 4 » ne compresse PAS
                         K et V : c'est la taille des blocs de l'indexeur (docs/attention.md § 0). États GDN fixes :
                         36 couches × 3,1 Mo ≈ 117 Mo.
  qwen35 (Qwen3.8 27B)   16 couches d'attention sur 64 : 4 têtes kv × (256 + 256) × 2 o = 4 Kio par couche, 64 Kio
                         par jeton, plus la couche MTP (4 Kio) : 68 Kio. États GDN fixes : 48 × 3,1 Mo ≈ 150 Mo.
  autres                 pas de calcul ici : 32 768 comme avant (Architecture.contexte_extensible faux ; gemma4
                         pré-alloue ses caches d'après Plan.contexte).
  Flash-Next peut garder K et V sur 8 bits au-delà de modele.SEUIL_KV8 (décembre 2026, blocs/qsa.py, LUMEN_KV8 ; coupé
  par défaut : 960 o de moins par position et par couche QSA) : le contexte retenu reste alors calculé en float16
  (prudent, le même qu'avant pour Lumen) ; l'arène élastique compte la vraie place (Modele.preparer_contexte, octets_kv8).

Règle : un long contexte doit tenir DEUX fois (l'état de la conversation en cours, et l'instantané qui permet de la
reprendre au tour suivant sans tout relire : generateur.py, budget Architecture.octets_instantanes), plus LECTURE
(transitoires de la lecture d'un long prompt), dans ce qui reste du plafond du mode une fois le modèle chargé (empreinte mesurée après le chargement, réserve de tampons de MLX
comprise). Flash-Next a en plus un cache d'experts ÉLASTIQUE (modele.Modele.preparer_contexte) : quand une conversation
devient longue, son arène rend de la place, jusqu'à PLANCHER_EXPERTS de sa taille ; le contexte se calcule donc avec
l'arène à ce plancher, et une conversation courte garde tout le cache (même vitesse qu'avant).
Le contexte retenu est arrondi par paliers de PAS_CONTEXTE, borné par celui de l'entraînement (en-tête GGUF), et jamais
sous CONTEXTE_MIN (32 768, l'ancien défaut : aucune régression), sauf modèle entraîné sur moins.

Plafonds (part de la RAM, Mac) : rapide 68 % (21,8 Gio sur 32 : le moteur faisait échanger macOS dès 23 à 24 Go avec
les applications de l'utilisateur, modele.py), econome 40 % (12,8 Gio ≈ 13,7 Go : les « 11 à 14 Go » du mode), jamais
plus que la limite de mémoire câblée de la puce (mx.device_info, 24,96 Gio ici) ; mais au moins ce que prenait déjà
l'ancien moteur avec une conversation de 32 768 jetons et son instantané (plafond_effectif : jusque-là rien ne change,
l'arène des experts ne rétrécit pas). Et jamais plus que la mémoire disponible au démarrage (moins RESERVE_SYSTEME).
Mesuré le 07/12/2026 sur ce Mac : Flash-Next IQ3_XXS 49 152 jetons en econome, 114 688 en rapide (100 528 lus, fait
caché retrouvé, empreinte max 22,4 Gio) ; Qwen3.8 27B 32 768 (docs/mlx-et-ssd.md § 9).

Sur PC (F-ggml) : rien ne change pour l'instant (32 768 ; placement.py planifie déjà le cache KV d'une carte, et
certaines architectures y pré-allouent leurs caches) : à mesurer sur une vraie machine avant de l'étendre.
Rien n'importe MLX ici (tests sans puce).
"""
from __future__ import annotations

from dataclasses import dataclass, field

GIO = 1 << 30
CONTEXTE_MIN = 32768            # jamais moins qu'avant (sauf modèle entraîné sur moins)
PAS_CONTEXTE = 16384            # le contexte retenu est un multiple de ce pas
PLAFONDS = {"rapide": 0.68, "econome": 0.40}     # part de la RAM que le processus du moteur peut occuper en tout
MARGE_CABLEE = GIO // 2         # sous la limite de mémoire câblée de la puce
RESERVE_SYSTEME = 3 * GIO // 2  # mémoire disponible laissée au système et aux applications
COPIES = 2                      # un long contexte tient deux fois : conversation en cours + son instantané
PLANCHER_EXPERTS = 0.5          # Flash-Next : l'arène des experts ne descend pas sous cette part de sa taille
LECTURE = 3 * GIO // 2          # transitoires de la lecture d'un long prompt, au-delà des caches : activations d'un
                                # passage de 16 384 jetons (4 flux × 2 560 float32 : 0,67 Gio, plus leur copie) et un
                                # morceau d'attention masquée (≤ 0,7 Gio, blocs/qsa.py). Mesuré le 07/12/2026 : sans
                                # cette marge, 100 000 jetons en rapide montaient à 25,5 Gio (limite de la puce 24,96)

# Arène élastique de Flash-Next, requête par requête (arene_cible ; modele.Modele.preparer_contexte, generateur.py)
BLOC = 4096                     # la place d'une conversation se réserve par blocs de 4 096 jetons (0,13 Gio chez
                                # Flash-Next) : son prompt et un bloc de réponse, un bloc de plus chaque fois que la
                                # réponse s'allonge ; jamais le contexte entier d'avance
REDUCTION_MIN = 0.25            # Gio : l'arène ne rétrécit que pour au moins cela (on ne relit pas des experts pour si
AGRANDIR_MIN = 1.0              # peu) ; elle ne regrandit que pour 1 Gio de plus, ou pour revenir à sa taille nominale
MARGE_REDUCTION = 8192          # quand elle doit rétrécir : place pour 8 192 jetons de plus que la conversation, pour
                                # ne pas rétrécir encore à chacun des tours suivants
LECTURE_MIN = 256               # segment à lire au-delà duquel LECTURE compte (modele.SEUIL_COUCHE : en deçà, la lecture
                                # « à la demande » n'a pas de gros transitoires)


def _cle(meta: dict, suffixe: str, defaut=None):
    arch = str(meta.get("general.architecture", ""))
    v = meta.get(f"{arch}.{suffixe}")
    return defaut if v is None else v


def _couches_attention(meta: dict, couches: int) -> int:
    intervalle = int(_cle(meta, "full_attention_interval", 0) or 0)
    if intervalle <= 0:
        return couches
    return sum(1 for l in range(couches) if (l + 1) % intervalle == 0)


def octets_par_jeton(meta: dict, type_kv: str = "f16") -> int:
    """Octets d'UN jeton de plus dans l'état d'une conversation, dans notre implémentation (voir l'en-tête)."""
    arch = str(meta.get("general.architecture", ""))
    facteur = {"f16": 1.0, "f32": 2.0, "q8_0": 34 / 64}.get(type_kv, 1.0)
    couches = int(_cle(meta, "block_count", 0)) - int(_cle(meta, "nextn_predict_layers", 0) or 0)
    if arch == "qwen4exp":
        # blocs/qsa.py : K, V (DTYPE_KV float16), k_brut (128 float32), K_blocs (128 float32 pour BLOC = 4 jetons)
        hkv = int(_cle(meta, "attention.head_count_kv", 2))
        dk, dv = int(_cle(meta, "attention.key_length", 256)), int(_cle(meta, "attention.value_length", 256))
        idx = int(_cle(meta, "attention.indexer.key_length", 128) or 128)
        par_couche = hkv * (dk + dv) * 2 + idx * 4 + idx * 4 // 4
        return _couches_attention(meta, couches) * par_couche
    if arch == "qwen35":
        hkv = int(_cle(meta, "attention.head_count_kv", 4))
        dk, dv = int(_cle(meta, "attention.key_length", 256)), int(_cle(meta, "attention.value_length", 256))
        mtp = int(_cle(meta, "nextn_predict_layers", 0) or 0)
        return int((_couches_attention(meta, couches) + mtp) * hkv * (dk + dv) * 2 * facteur)
    raise ValueError(f"{arch} : octets par jeton non décrits ici (placement.resumer)")


def octets_fixes(meta: dict) -> int:
    """États qui ne grandissent pas avec la conversation : GDN (S en float32 et convolution), en octets."""
    couches = int(_cle(meta, "block_count", 0)) - int(_cle(meta, "nextn_predict_layers", 0) or 0)
    gdn = couches - _couches_attention(meta, couches) if int(_cle(meta, "full_attention_interval", 0) or 0) else 0
    inner, etat = int(_cle(meta, "ssm.inner_size", 0) or 0), int(_cle(meta, "ssm.state_size", 0) or 0)
    groupes, noyau = int(_cle(meta, "ssm.group_count", 0) or 0), int(_cle(meta, "ssm.conv_kernel", 0) or 0)
    par_couche = inner * etat * 4 + max(0, noyau - 1) * (inner + 2 * groupes * etat) * 4
    return gdn * par_couche


def plafond(memoire: str, ram_totale: int, limite_cablee: int | None = None) -> int:
    """Mémoire que le processus du moteur peut occuper en tout dans ce mode (octets)."""
    if memoire not in PLAFONDS:
        raise ValueError(f"réglage de mémoire « {memoire} » inconnu (rapide ou econome)")
    p = int(PLAFONDS[memoire] * ram_totale)
    if limite_cablee:
        p = min(p, int(limite_cablee) - MARGE_CABLEE)
    return p


def arrondir(contexte: int, contexte_max: int) -> int:
    """Multiple de PAS_CONTEXTE, au moins CONTEXTE_MIN, au plus contexte_max (celui de l'entraînement)."""
    c = (int(contexte) // PAS_CONTEXTE) * PAS_CONTEXTE
    c = max(CONTEXTE_MIN, c)
    return min(c, int(contexte_max)) if contexte_max else c


def plafond_effectif(memoire: str, ram_totale: int, limite_cablee: int | None, *, empreinte: int, reserve_pool: int,
                     par_jeton: int, fixes: int) -> int:
    """Le plafond du mode, ou, s'il est plus haut, ce qu'occupait déjà l'ancien moteur avec une conversation de
    CONTEXTE_MIN jetons et son instantané (empreinte de départ + tampons + COPIES × la conversation) : jusqu'à
    32 768 jetons, rien ne change par rapport à avant (l'arène des experts ne rétrécit pas). Flash-Next en econome :
    l'empreinte de départ, projecteur de vision compris, touche déjà les 12,8 Gio du plafond."""
    ancien = empreinte + reserve_pool + COPIES * (fixes + CONTEXTE_MIN * par_jeton)
    return max(plafond(memoire, ram_totale, limite_cablee), ancien)


def choisir(*, par_jeton: int, fixes: int, contexte_max: int, memoire: str, ram_totale: int, empreinte: int,
            reserve_pool: int = 0, elastique: int = 0, disponible: int | None = None,
            limite_cablee: int | None = None) -> dict:
    """Le contexte d'un modèle déjà chargé (voir l'en-tête).
      par_jeton, fixes   octets_par_jeton et octets_fixes ;
      empreinte          mémoire du processus après le chargement (octets) ;
      reserve_pool       tampons libres que MLX peut garder en plus (cache limit) ;
      elastique          octets que l'arène des experts peut rendre (Flash-Next : sa taille − le plancher) ;
      disponible         mémoire que le système peut encore donner (placement : libre + récupérable), ou None.
    Rend {"contexte", "plafond", "place", "par_jeton", "raison"}."""
    haut = plafond_effectif(memoire, ram_totale, limite_cablee, empreinte=empreinte, reserve_pool=reserve_pool,
                            par_jeton=par_jeton, fixes=fixes)
    place = haut - empreinte - reserve_pool + elastique
    raison = f"plafond {memoire} {haut / GIO:.1f} Gio"
    if haut > plafond(memoire, ram_totale, limite_cablee):
        raison += f" (ce que prenait déjà l'ancien moteur à {CONTEXTE_MIN} jetons)"
    if disponible is not None:
        place_sys = disponible - RESERVE_SYSTEME - reserve_pool + elastique
        if place_sys < place:
            place, raison = place_sys, f"mémoire disponible au démarrage {disponible / GIO:.1f} Gio"
    brut = max(0, place - LECTURE - COPIES * fixes) // max(1, COPIES * par_jeton)
    c = arrondir(brut, contexte_max)
    if brut < CONTEXTE_MIN and c == CONTEXTE_MIN:
        raison += f" : place pour {brut} jetons seulement, gardé à {CONTEXTE_MIN} (l'ancien défaut)"
    elif contexte_max and c == contexte_max:
        raison += " : contexte d'entraînement atteint"
    return {"contexte": int(c), "plafond": int(haut), "place": int(place), "par_jeton": int(par_jeton),
            "raison": raison}


def reservation(jetons: int, reponse_max: int, contexte: int) -> int:
    """Jetons à réserver pour une conversation de `jetons` jetons déjà lus ou à lire, dont la réponse peut encore
    écrire `reponse_max` jetons : jusqu'au bloc (BLOC) qui suit un bloc de réponse, jamais plus que le contexte. Une
    requête sans max_tokens (toutes celles de Lumen) et son préchauffage (max_tokens 1) réservent donc la même place,
    à un bloc près, au lieu du contexte entier pour l'une et du seul prompt pour l'autre."""
    fin = int(jetons) + max(1, min(int(reponse_max), BLOC))
    return min(int(contexte), -(-fin // BLOC) * BLOC)


def arene_cible(*, plafond: int, base: int, pool: int, par_jeton: int, fixes: int, jetons: int, jetons_prompt: int,
                octets_gardes: int, budget_instantanes: int | None, a_lire: int, nominal: float, plancher: float,
                actuel: float, agrandir: bool = True, jetons_repris_max: int = 0) -> float | None:
    """Taille de l'arène des experts de Flash-Next (Gio) pour une conversation qui occupera VRAIMENT `jetons` jetons
    (reservation : prompt et bloc de réponse), ou None : on n'y touche pas.

    Ce qui doit tenir sous le plafond du mode, avec le processus (base, sans l'arène) et la réserve de tampons (pool) :
    l'état de la conversation (fixes + jetons × par_jeton), les instantanés et socles déjà en mémoire (octets_gardes,
    leurs vrais octets) plus l'instantané de ce prompt (borné par budget_instantanes), et, pour une conversation de
    plus de CONTEXTE_MIN jetons dont le segment à lire dépasse LECTURE_MIN jetons, les transitoires de sa lecture
    (LECTURE). L'arène ne rétrécit que sous cette pression (au moins REDUCTION_MIN de moins), et alors avec la place
    de MARGE_REDUCTION jetons de plus, pour ne pas rétrécir encore au tour suivant ; elle regrandit (agrandir, au début
    d'une requête seulement) pour au moins AGRANDIR_MIN de plus, ou pour revenir à sa taille nominale, mais jamais
    au-delà de ce que permettrait la reprise de la plus longue conversation gardée en mémoire (jetons_repris_max : son
    instantané) : sans cela, passer d'une longue conversation à une courte puis revenir la faisait regrandir puis
    rétrécir à chaque fois (séance rejouée en rapide : 6 redimensionnements de ≈ 2 s). Toujours entre plancher et
    nominal, par pas de 0,25 Gio."""

    def borner(octets_libres: float) -> float:
        return min(float(nominal), max(float(plancher), int(octets_libres / GIO * 4) / 4))

    def libre(marge: int, n: int = int(jetons), prompt: int = int(jetons_prompt), lire: int = int(a_lire)) -> float:
        kv = fixes + (n + marge) * par_jeton
        gardes = int(octets_gardes) + fixes + (prompt + marge) * par_jeton
        if budget_instantanes:
            gardes = min(gardes, int(budget_instantanes))
        reste = plafond - base - pool - kv - gardes
        if n > CONTEXTE_MIN and lire > LECTURE_MIN:
            reste -= LECTURE
        return reste

    cible = borner(libre(0))
    actuel = float(actuel)
    if cible <= actuel - REDUCTION_MIN:
        return borner(libre(MARGE_REDUCTION))
    if not agrandir or actuel >= nominal:
        return None
    if int(jetons_repris_max) > int(jetons):          # la place que prendrait sa reprise (un message court de plus)
        reprise = int(jetons_repris_max) + LECTURE_MIN
        cible = min(cible, borner(libre(0, reservation(reprise, BLOC, 1 << 62), reprise, LECTURE_MIN)))
    if cible > actuel and (cible >= actuel + AGRANDIR_MIN or cible == nominal):
        return cible
    return None


@dataclass
class Reglage:
    """Ce qu'on a mesuré au démarrage d'un modèle extensible (mesurer), pour calculer son contexte dans l'un ou
    l'autre mode : au démarrage, puis à chaque changement de mode à chaud (/lumen/memoire)."""
    par_jeton: int
    fixes: int
    contexte_max: int
    ram_totale: int
    limite_cablee: int | None
    reserve_pool: int
    base: int                                     # empreinte au démarrage, moins l'arène des experts s'il y en a une
    disponible_debut: int | None
    empreinte_debut: int
    arenes: dict = field(default_factory=dict)    # Flash-Next : {mode: octets de l'arène nominale} ; vide sinon

    def plafond(self, memoire: str) -> int:
        """Plafond effectif de ce mode (plafond_effectif), l'arène des experts à sa taille nominale."""
        return plafond_effectif(memoire, self.ram_totale, self.limite_cablee,
                                empreinte=self.base + self.arenes.get(memoire, 0), reserve_pool=self.reserve_pool,
                                par_jeton=self.par_jeton, fixes=self.fixes)

    def pour(self, memoire: str) -> dict:
        arene = self.arenes.get(memoire, 0)
        empreinte = self.base + arene
        dispo = None
        if self.disponible_debut is not None:     # ce qu'il resterait si l'empreinte de départ avait été celle-là
            dispo = self.disponible_debut + self.empreinte_debut - empreinte
        r = choisir(par_jeton=self.par_jeton, fixes=self.fixes, contexte_max=self.contexte_max, memoire=memoire,
                    ram_totale=self.ram_totale, empreinte=empreinte, reserve_pool=self.reserve_pool,
                    elastique=int(arene * (1 - PLANCHER_EXPERTS)), disponible=dispo, limite_cablee=self.limite_cablee)
        r["empreinte_depart_gio"] = round(empreinte / GIO, 2)
        return r


def mesurer(arch, meta: dict, memoire: str) -> Reglage:
    """Mac (MLX) : mesures d'une architecture extensible déjà chargée (projecteur de vision compris)."""
    import mlx.core as mx
    from .placement import _ram
    from .serveur import empreinte_octets
    mx.clear_cache()                              # les tampons libres de MLX ne comptent pas dans l'empreinte de départ
    empreinte = empreinte_octets()
    totale, _, disponible = _ram("darwin")
    limite = mx.device_info().get("max_recommended_working_set_size")
    type_kv = getattr(getattr(arch, "plan", None), "type_kv", "f16")
    arenes = {}
    if callable(getattr(arch, "budget_nominal", None)):
        arenes = {m: int(arch.budget_nominal(m) * GIO) for m in PLAFONDS}
    pool = int(getattr(arch, "reserve_pool", 0) or 0)
    if not pool:
        from .modele import MODES_MEMOIRE        # qwen4exp : pool de son mode ; qwen35 (F-mlx) : POOL_PUCE, 1 Gio
        pool = MODES_MEMOIRE[memoire]["pool"] if arenes else GIO
    # Tête MTP de qwen4exp (architectures/qwen4exp.py) : une couche QSA de plus dans l'état d'une conversation
    par_jeton = octets_par_jeton(meta, type_kv) + int(getattr(arch, "octets_par_jeton_extra", 0) or 0)
    return Reglage(par_jeton=par_jeton, fixes=octets_fixes(meta),
                   contexte_max=int(_cle(meta, "context_length", CONTEXTE_MIN) or CONTEXTE_MIN), ram_totale=totale,
                   limite_cablee=int(limite) if limite else None, reserve_pool=pool,
                   base=empreinte - arenes.get(memoire, 0), disponible_debut=disponible, empreinte_debut=empreinte,
                   arenes=arenes)


def appliquer(arch, reglage: Reglage, contexte: int) -> None:
    """Donne le contexte retenu à l'architecture : capacite_max (qwen35), budget des instantanés (generateur.py) et,
    pour Flash-Next, de quoi rendre l'arène des experts élastique (modele.Modele.preparer_contexte)."""
    if hasattr(arch, "capacite_max"):
        arch.capacite_max = max(1, min(int(contexte), reglage.contexte_max))
    arch.octets_instantanes = reglage.fixes + int(contexte) * reglage.par_jeton
    if callable(getattr(arch, "regler_contexte", None)) and reglage.arenes:
        arch.regler_contexte(plafonds={m: reglage.plafond(m) for m in PLAFONDS},
                             par_jeton=reglage.par_jeton, fixes=reglage.fixes, base_sans_arene=reglage.base,
                             reserve_pool=reglage.reserve_pool)

