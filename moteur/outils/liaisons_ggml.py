# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Générateur des liaisons ctypes de ggml (lot S3, docs/multiplateforme.md § 11) : un petit analyseur à nous lit les
en-têtes de la copie figée (moteur/ggml/include : ggml.h, ggml-backend.h, ggml-alloc.h, ggml-cpu.h) et écrit
lumen_moteur/calcul/ggml/_lib.py : constantes (#define), énumérations (ggml_type, ggml_op…), structures (ggml_tensor,
ggml_init_params…), prototypes de rappels, et la signature ctypes de chaque fonction retenue (SELECTION : 264 sur
les ~580 des quatre en-têtes, ce dont F-ggml aura besoin aux lots C2, C3 et P1 ; --reste liste les autres). Le lot C2
a ajouté ggml_step, ggml_abs, ggml_cumsum (top_k stable de F-ggml) et la pause du réservoir de fils ; le lot P4,
ggml_custom_4d (F.rappel_hote : un calcul du Python dans le graphe, sur le processeur).

  python outils/liaisons_ggml.py              écrit lumen_moteur/calcul/ggml/_lib.py
  python outils/liaisons_ggml.py --verifier   code 1 si _lib.py n'est plus celui que donneraient les en-têtes
  python outils/liaisons_ggml.py --reste      fonctions des en-têtes que SELECTION ne retient pas

L'analyseur ne comprend que ce que ces en-têtes utilisent : déclarations « GGML_API / GGML_BACKEND_API type nom(…); »
(et GGML_DEPRECATED(…)), « enum nom { … }; », « struct nom { … }; » sans imbrication, typedefs de poignées, de scalaires
et de pointeurs de fonction, #define entiers. Il refuse (erreur) un nom de SELECTION absent des en-têtes ou un type
qu'il ne sait pas traduire : une mise à jour de ggml qui change l'API se voit tout de suite.
Traduction des types : pointeurs → c_void_p (entiers Python : rapide, et tous les tampons NumPy passent par
.ctypes.data), « const char * » → c_char_p, énumérations → c_int, structures par valeur → leur classe ctypes.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

MOTEUR = Path(__file__).resolve().parent.parent
ENTETES = MOTEUR / "ggml" / "include"
FICHIERS = ("ggml.h", "ggml-backend.h", "ggml-alloc.h", "ggml-cpu.h")
SORTIE = MOTEUR / "lumen_moteur" / "calcul" / "ggml" / "_lib.py"
VERSION = MOTEUR / "ggml" / "VERSION.txt"

# Fonctions retenues, par en-tête. Celles de ggml-cpu.h vivent dans le module du backend processeur (une variante
# par jeu d'instructions) : _lib.py ne les lie qu'après Ggml.backend("cpu").
SELECTION = {
    "ggml.h": """
        ggml_version ggml_commit ggml_time_init ggml_time_us
        ggml_nelements ggml_nrows ggml_nbytes ggml_blck_size ggml_type_size ggml_row_size ggml_type_name ggml_op_name
        ggml_op_desc ggml_element_size ggml_is_quantized ggml_is_contiguous ggml_is_contiguous_rows ggml_is_permuted
        ggml_is_transposed ggml_n_dims ggml_are_same_shape ggml_can_repeat ggml_tensor_overhead ggml_validate_row_data
        ggml_init ggml_reset ggml_free ggml_used_mem ggml_get_no_alloc ggml_set_no_alloc ggml_get_mem_size
        ggml_new_tensor ggml_new_tensor_1d ggml_new_tensor_2d ggml_new_tensor_3d ggml_new_tensor_4d ggml_dup_tensor
        ggml_view_tensor ggml_get_first_tensor ggml_get_next_tensor ggml_get_tensor ggml_get_data ggml_get_name
        ggml_set_name ggml_set_input ggml_set_output
        ggml_dup ggml_add ggml_add_id ggml_sub ggml_mul ggml_div ggml_sqr ggml_sqrt ggml_log ggml_sum ggml_sum_rows
        ggml_mean ggml_argmax ggml_repeat ggml_repeat_4d ggml_concat ggml_neg ggml_exp ggml_tanh ggml_sigmoid
        ggml_step ggml_abs ggml_cumsum ggml_custom_4d
        ggml_silu ggml_gelu ggml_gelu_erf ggml_relu ggml_softplus ggml_swiglu_split ggml_geglu_split
        ggml_geglu_erf_split ggml_norm ggml_rms_norm ggml_l2_norm ggml_mul_mat ggml_mul_mat_id ggml_prec_set_acc ggml_prec_set_src ggml_prec_get_acc
        ggml_scale ggml_scale_bias ggml_clamp ggml_cpy ggml_cast ggml_cont ggml_reshape ggml_reshape_1d
        ggml_reshape_2d ggml_reshape_3d ggml_reshape_4d ggml_view_1d ggml_view_2d ggml_view_3d ggml_view_4d
        ggml_permute ggml_transpose ggml_get_rows ggml_set_rows ggml_soft_max ggml_soft_max_ext
        ggml_soft_max_add_sinks ggml_rope_ext ggml_rope_multi ggml_flash_attn_ext ggml_flash_attn_ext_get_prec
        ggml_flash_attn_ext_add_sinks ggml_ssm_conv ggml_gated_delta_net_ext ggml_dsv4_hc_pre ggml_dsv4_hc_pre_gated
        ggml_dsv4_hc_post ggml_dsv4_hc_comb ggml_lightning_indexer ggml_top_k_mask ggml_swiglu_clamp
        ggml_argsort ggml_top_k ggml_arange
        ggml_new_graph ggml_new_graph_custom ggml_graph_overhead ggml_graph_overhead_custom ggml_graph_clear
        ggml_graph_reset ggml_graph_size ggml_graph_node ggml_graph_n_nodes ggml_graph_add_node
        ggml_build_forward_expand ggml_graph_get_tensor
        ggml_log_set ggml_get_type_traits ggml_quantize_chunk ggml_quantize_requires_imatrix ggml_fp16_to_fp32_row
        ggml_fp32_to_fp16_row ggml_bf16_to_fp32_row ggml_fp32_to_bf16_row ggml_threadpool_params_default
        ggml_threadpool_params_init
    """,
    "ggml-backend.h": """
        ggml_backend_buft_name ggml_backend_buft_alloc_buffer ggml_backend_buft_get_alignment
        ggml_backend_buft_get_max_size ggml_backend_buft_get_alloc_size ggml_backend_buft_is_host
        ggml_backend_buft_get_device
        ggml_backend_buffer_name ggml_backend_buffer_free ggml_backend_buffer_get_base ggml_backend_buffer_get_size
        ggml_backend_buffer_init_tensor ggml_backend_buffer_clear ggml_backend_buffer_is_host
        ggml_backend_buffer_set_usage ggml_backend_buffer_get_usage ggml_backend_buffer_get_type
        ggml_backend_buffer_reset
        ggml_backend_name ggml_backend_free ggml_backend_get_default_buffer_type ggml_backend_alloc_buffer
        ggml_backend_get_alignment ggml_backend_tensor_set_async ggml_backend_tensor_get_async ggml_backend_tensor_set
        ggml_backend_tensor_get ggml_backend_tensor_memset ggml_backend_synchronize ggml_backend_graph_compute
        ggml_backend_graph_compute_async ggml_backend_supports_op ggml_backend_supports_buft ggml_backend_offload_op
        ggml_backend_tensor_copy ggml_backend_get_device
        ggml_backend_event_new ggml_backend_event_free ggml_backend_event_record ggml_backend_event_synchronize
        ggml_backend_event_wait
        ggml_backend_dev_name ggml_backend_dev_description ggml_backend_dev_memory ggml_backend_dev_type
        ggml_backend_dev_get_props ggml_backend_dev_backend_reg ggml_backend_dev_init ggml_backend_dev_buffer_type
        ggml_backend_dev_host_buffer_type ggml_backend_dev_buffer_from_host_ptr ggml_backend_dev_supports_op
        ggml_backend_dev_supports_buft ggml_backend_dev_offload_op
        ggml_backend_reg_name ggml_backend_reg_dev_count ggml_backend_reg_dev_get ggml_backend_reg_get_proc_address
        ggml_backend_register ggml_backend_reg_count ggml_backend_reg_get ggml_backend_reg_by_name
        ggml_backend_dev_count ggml_backend_dev_get ggml_backend_dev_by_name ggml_backend_dev_by_type
        ggml_backend_init_by_name ggml_backend_init_by_type ggml_backend_load ggml_backend_unload
        ggml_backend_sched_new ggml_backend_sched_free ggml_backend_sched_reserve ggml_backend_sched_get_n_backends
        ggml_backend_sched_get_backend ggml_backend_sched_get_n_splits ggml_backend_sched_get_n_copies
        ggml_backend_sched_get_buffer_size ggml_backend_sched_set_tensor_backend
        ggml_backend_sched_get_tensor_backend ggml_backend_sched_alloc_graph ggml_backend_sched_graph_compute
        ggml_backend_sched_graph_compute_async ggml_backend_sched_synchronize ggml_backend_sched_reset
        ggml_backend_sched_set_eval_callback
        ggml_backend_tensor_alloc ggml_backend_view_init ggml_backend_cpu_buffer_from_ptr
        ggml_backend_cpu_buffer_type
    """,
    "ggml-alloc.h": """
        ggml_gallocr_new ggml_gallocr_free ggml_gallocr_reserve ggml_gallocr_alloc_graph
        ggml_gallocr_get_buffer_size ggml_backend_alloc_ctx_tensors ggml_backend_alloc_ctx_tensors_from_buft
    """,
    "ggml-cpu.h": """
        ggml_cpu_init ggml_backend_cpu_init ggml_backend_is_cpu ggml_backend_cpu_set_n_threads
        ggml_backend_cpu_set_threadpool ggml_backend_cpu_set_abort_callback ggml_backend_cpu_reg
        ggml_threadpool_new ggml_threadpool_free ggml_threadpool_pause ggml_threadpool_resume
        ggml_graph_plan ggml_graph_compute ggml_get_type_traits_cpu
        ggml_cpu_has_neon ggml_cpu_has_arm_fma ggml_cpu_has_fp16_va ggml_cpu_has_dotprod ggml_cpu_has_matmul_int8
        ggml_cpu_has_sve ggml_cpu_has_sme ggml_cpu_has_avx ggml_cpu_has_avx2 ggml_cpu_has_avx512 ggml_cpu_has_f16c
        ggml_cpu_has_fma ggml_cpu_has_bmi2
    """,
}

SCALAIRES = {
    "void": "None", "bool": "c_bool", "char": "c_char", "int": "c_int", "unsigned": "c_uint", "float": "c_float",
    "double": "c_double", "long": "c_long", "int8_t": "c_int8", "uint8_t": "c_uint8", "int16_t": "c_int16",
    "uint16_t": "c_uint16", "int32_t": "c_int32", "uint32_t": "c_uint32", "int64_t": "c_int64",
    "uint64_t": "c_uint64", "size_t": "c_size_t",
}
TAILLES_C = {"int32_t": 4, "int64_t": 8, "int": 4, "float": 4, "size_t": 8, "uint8_t": 1}
MOTS_IGNORES = {"const", "struct", "enum", "GGML_RESTRICT", "restrict", "__restrict__", "volatile"}


class ErreurAnalyse(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ analyse

def sans_commentaires(texte: str) -> str:
    texte = re.sub(r"/\*.*?\*/", " ", texte, flags=re.S)
    return re.sub(r"//[^\n]*", "", texte)


def evaluer(expr: str, connus: dict[str, int]) -> int | None:
    """Expression entière simple d'un #define ou d'une énumération ; None si elle n'en est pas une."""
    e = re.sub(r"sizeof\s*\(\s*(\w+)\s*\)", lambda m: str(TAILLES_C.get(m.group(1), "?")), expr.strip())
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(connus[m.group(1)]) if m.group(1) in connus else "?", e)
    e = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]*\b", r"\1", e)
    if "?" in e or not re.fullmatch(r"[0-9a-fA-FxX\s+\-*/()<>|&~]+", e) or not e.strip():
        return None
    try:
        return int(eval(e.replace("/", "//"), {"__builtins__": {}}, {}))        # noqa: S307 (chiffres et opérateurs seuls)
    except Exception:
        return None


class Entetes:
    """Ce que les en-têtes déclarent : constantes, énumérations, structures, typedefs, fonctions."""

    def __init__(self, dossier: Path = ENTETES, fichiers=FICHIERS):
        self.constantes: dict[str, int] = {}
        self.enums: dict[str, list[tuple[str, int]]] = {}
        self.structs: dict[str, list[tuple[str, str, str | None]]] = {}     # nom → [(type C, champ, dimension)]
        self.poignees: set[str] = set()                                      # typedef struct X * Y
        self.alias: dict[str, str] = {}                                      # typedef uint16_t ggml_fp16_t
        self.rappels: dict[str, tuple[str, list[str]]] = {}                  # typedef R (*nom)(…)
        self.fonctions: dict[str, tuple[str, list[str], str, bool]] = {}     # nom → (retour, params, en-tête, déprécié)
        self.empreinte = hashlib.sha256()
        for nom in fichiers:
            brut = (dossier / nom).read_bytes()
            self.empreinte.update(nom.encode() + b"\0" + brut)
            self._lire(sans_commentaires(brut.decode("utf-8")), nom)

    def _lire(self, texte: str, fichier: str) -> None:
        valeurs: dict[str, set[int]] = {}
        for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+(GGML_\w+)[ \t]+([^\n]+?)[ \t]*$", texte, re.M):
            v = evaluer(m.group(2), self.constantes)
            if v is not None:
                valeurs.setdefault(m.group(1), set()).add(v)
                self.constantes.setdefault(m.group(1), v)
        for nom, vs in valeurs.items():                    # GGML_MEM_ALIGN dépend de la plateforme : on l'écarte
            if len(vs) > 1:
                self.constantes.pop(nom, None)
        code = "\n".join(l for l in texte.splitlines() if not l.lstrip().startswith("#"))
        code = re.sub(r'extern\s+"C"\s*\{', " ", code)

        for m in re.finditer(r"\benum\s+(\w+)\s*\{([^{}]*)\}\s*;", code):
            entrees, v = [], -1
            connus = dict(self.constantes)
            for item in m.group(2).split(","):
                item = item.strip()
                if not item:
                    continue
                nom, _, expr = item.partition("=")
                nom = nom.strip()
                if expr:
                    v = evaluer(expr, connus)
                    if v is None:
                        raise ErreurAnalyse(f"{fichier} : valeur de {nom} illisible ({expr.strip()})")
                else:
                    v += 1
                connus[nom] = v
                entrees.append((nom, v))
            self.enums[m.group(1)] = entrees
            self.constantes.update({n: x for n, x in entrees})

        for m in re.finditer(r"\bstruct\s+(\w+)\s*\{([^{}]*)\}\s*;", code):
            self.structs[m.group(1)] = self._champs(m.group(2), m.group(1))
        for m in re.finditer(r"\btypedef\s+struct\s*\{([^{}]*)\}\s*(\w+)\s*;", code):
            self.structs[m.group(2)] = self._champs(m.group(1), m.group(2))
            self.alias[m.group(2)] = f"struct {m.group(2)}"
        for m in re.finditer(r"\btypedef\s+([^;{}]+?)\(\s*\*\s*(\w+)\s*\)\s*\(([^;{}]*)\)\s*;", code, re.S):
            self.rappels[m.group(2)] = (m.group(1).strip(), _parametres(m.group(3)))
        for m in re.finditer(r"\btypedef\s+([^;{}()]+?)\s*;", code):
            d = " ".join(m.group(1).split())
            if d.startswith("struct") and "{" in d:
                continue
            mm = re.fullmatch(r"(.+?)\s*(\*?)\s*(\w+)\s*(\[[^\]]*\])?", d)
            if not mm:
                continue
            base, etoile, nom, tableau = mm.groups()
            if etoile and base.startswith("struct "):
                self.poignees.add(nom)
            elif etoile or tableau:
                self.alias[nom] = "void *"
            else:
                self.alias[nom] = base.strip()

        for decl, deprecie in _declarations(code):
            mm = re.fullmatch(r"(.*?)\b(\w+)\s*\((.*)\)", decl, re.S)
            if not mm:
                raise ErreurAnalyse(f"{fichier} : déclaration illisible : {decl[:80]}")
            retour, nom, params = mm.groups()
            if nom not in self.fonctions:
                self.fonctions[nom] = (" ".join(retour.split()), _parametres(params), fichier, deprecie)

    def _champs(self, corps: str, struct: str) -> list[tuple[str, str, str | None]]:
        champs = []
        for decl in corps.split(";"):
            d = " ".join(decl.split())
            if not d:
                continue
            mm = re.fullmatch(r"(.+?)\s*\b(\w+)\s*(?:\[([^\]]+)\])?", d)
            if not mm:
                raise ErreurAnalyse(f"struct {struct} : champ illisible : {d}")
            champs.append((mm.group(1).strip(), mm.group(2), mm.group(3)))
        return champs


def _declarations(code: str):
    """(déclaration sans GGML_API, dépréciée ?) pour chaque fonction exportée, dans l'ordre du fichier."""
    i = 0
    while True:
        m = re.compile(r"\b(GGML_DEPRECATED\s*\(|GGML_API\b|GGML_BACKEND_API\b)").search(code, i)
        if not m:
            return
        if m.group(1).startswith("GGML_DEPRECATED"):
            j, prof = m.end(), 1
            while prof:
                prof += {"(": 1, ")": -1}.get(code[j], 0)
                j += 1
            interieur = code[m.end():j - 1]
            prof, coupe = 0, None
            for k, c in enumerate(interieur):           # dernière virgule de premier niveau : avant le message
                prof += {"(": 1, ")": -1}.get(c, 0)
                if c == "," and prof == 0:
                    coupe = k
            decl = interieur[:coupe]
            decl = re.sub(r"^\s*(GGML_API|GGML_BACKEND_API)\b", "", decl)
            yield " ".join(decl.split()), True
            i = j
            continue
        j, prof = m.end(), 0
        while code[j] != ";" or prof:
            prof += {"(": 1, ")": -1}.get(code[j], 0)
            j += 1
        yield " ".join(code[m.end():j].split()), False
        i = j + 1


def _parametres(texte: str) -> list[str]:
    morceaux, prof, cour = [], 0, ""
    for c in texte:
        if c == "," and prof == 0:
            morceaux.append(cour)
            cour = ""
            continue
        prof += {"(": 1, ")": -1}.get(c, 0)
        cour += c
    morceaux.append(cour)
    morceaux = [" ".join(p.split()) for p in morceaux if p.strip()]
    return [] if morceaux == ["void"] else morceaux


# ------------------------------------------------------------------------------------------------ traduction

class Traducteur:
    def __init__(self, e: Entetes):
        self.e = e
        self.structs_utiles: list[str] = []

    def type_c(self, decl: str, param: bool) -> str:
        """Type C (avec ou sans nom de paramètre) → expression ctypes."""
        if decl == "...":
            raise ErreurAnalyse("arguments variables")
        tableau = "[" in decl
        d = re.sub(r"\[[^\]]*\]", "", decl)
        etoiles = d.count("*")
        mots = [w for w in re.findall(r"[A-Za-z_]\w*", d)]
        enum = "enum" in mots
        struct = "struct" in mots
        mots = [w for w in mots if w not in MOTS_IGNORES]
        if param and len(mots) >= 2:
            mots = mots[:-1]                              # le dernier mot est le nom du paramètre
        if len(mots) != 1 and not (len(mots) == 2 and mots[0] == "unsigned"):
            raise ErreurAnalyse(f"type illisible : {decl}")
        base = mots[-1] if mots[0] != "unsigned" else "unsigned"
        if etoiles or tableau:
            if base == "char" and etoiles == 1 and not tableau:
                return "c_char_p"
            return "c_void_p"
        if enum or base in self.e.enums:
            return "c_int"
        if base in self.e.poignees or base in self.e.rappels:
            return "c_void_p"
        if base in self.e.alias:
            cible = self.e.alias[base]
            if cible == "void *":
                return "c_void_p"
            if cible.startswith("struct "):
                return self._struct(cible.split()[1])
            return self.type_c(cible, False)
        if struct or base in self.e.structs:
            return self._struct(base)
        if base in SCALAIRES:
            return SCALAIRES[base]
        raise ErreurAnalyse(f"type inconnu : {decl}")

    def _struct(self, nom: str) -> str:
        if nom not in self.e.structs:
            raise ErreurAnalyse(f"structure {nom} passée par valeur mais non décrite dans les en-têtes")
        if nom not in self.structs_utiles:
            for t, _, _ in self.e.structs[nom]:
                if "*" not in t and re.sub(r"\b(const|struct)\b", "", t).strip() in self.e.structs:
                    self._struct(re.sub(r"\b(const|struct)\b", "", t).strip())
            self.structs_utiles.append(nom)
        return nom

    def champ(self, t: str, dim: str | None) -> str:
        c = self.type_c(t, False)
        if dim:
            n = evaluer(dim, self.e.constantes)
            if n is None:
                raise ErreurAnalyse(f"dimension illisible : {dim}")
            return f"{c} * {n}"
        return c


# ------------------------------------------------------------------------------------------------ écriture

def _version_ggml() -> dict:
    info = {}
    for ligne in VERSION.read_text(encoding="utf-8").splitlines():
        if "=" in ligne and not ligne.lstrip().startswith("#"):
            k, _, v = ligne.partition("=")
            info[k.strip()] = v.strip()
    return info


def generer() -> str:
    e = Entetes()
    tr = Traducteur(e)
    info = _version_ggml()
    # Structures toujours utiles (lecture des tenseurs, des traits de format, des puces)
    for s in ("ggml_init_params", "ggml_tensor", "ggml_type_traits", "ggml_type_traits_cpu", "ggml_backend_dev_caps",
              "ggml_backend_dev_props", "ggml_cplan", "ggml_threadpool_params"):
        tr._struct(s)

    lignes_fn, erreurs = [], []
    total = 0
    for entete, noms in SELECTION.items():
        for nom in noms.split():
            total += 1
            if nom not in e.fonctions:
                erreurs.append(f"{nom} : absente des en-têtes")
                continue
            retour, params, fichier, _ = e.fonctions[nom]
            if fichier != entete:
                erreurs.append(f"{nom} : déclarée dans {fichier}, pas dans {entete}")
                continue
            try:
                r = tr.type_c(retour, False)
                a = [tr.type_c(p, True) for p in params]
            except ErreurAnalyse as err:
                erreurs.append(f"{nom} : {err}")
                continue
            lignes_fn.append(f'    "{nom}": ({r}, [{", ".join(a)}], "{entete}"),')
    if erreurs:
        raise ErreurAnalyse("liaisons impossibles :\n  " + "\n  ".join(erreurs))

    # Rappels : ctypes ne sait pas faire un rappel qui rend ou reçoit une structure par valeur (on les saute)
    lignes_rappels = []
    for nom, (retour, params) in e.rappels.items():
        try:
            types = [tr.type_c(retour, False)] + [tr.type_c(p, True) for p in params]
        except ErreurAnalyse:
            continue
        if any(t in e.structs for t in types):
            continue
        lignes_rappels.append(f'    "{nom}": ctypes.CFUNCTYPE({", ".join(types)}),')

    out = [ENTETE_FICHIER.format(etiquette=info.get("etiquette", "?"), commit=info.get("commit", "?"),
                                 court=info.get("commit", "?")[:12], empreinte=e.empreinte.hexdigest(),
                                 n=total, fichiers=", ".join(FICHIERS))]
    out.append("# " + "-" * 110 + " constantes (#define entiers)\n")
    for nom, v in e.constantes.items():
        if not any(nom == n for en in e.enums.values() for n, _ in en):
            out.append(f"{nom} = {v}")
    out.append("\n# " + "-" * 110 + " énumérations\n")
    for nom, entrees in e.enums.items():
        out.append(f"class {nom}(enum.IntEnum):")
        out += [f"    {n} = {v}" for n, v in entrees]
        out.append("")
        out += [f"{n} = {v}" for n, v in entrees]
        out.append("\n")
    out.append("# " + "-" * 110 + " structures\n")
    for s in tr.structs_utiles:
        out.append(f"class {s}(ctypes.Structure):")
        out.append("    _fields_ = [")
        for t, champ, dim in e.structs[s]:
            out.append(f'        ("{champ}", {tr.champ(t, dim)}),')
        out.append("    ]\n\n")
    out.append("# " + "-" * 110 + " prototypes des rappels (pointeurs de fonction)\n")
    out.append("RAPPELS = {")
    out += lignes_rappels
    out.append("}\n\n")
    out.append("# " + "-" * 110 + " fonctions : nom → (retour, arguments, en-tête)\n")
    out.append("FONCTIONS = {")
    out += lignes_fn
    out.append("}\n")
    out.append(CHARGEUR.replace("{{", "{").replace("}}", "}"))       # gabarit écrit avec les accolades doublées
    return "\n".join(out)


def reste() -> list[str]:
    e = Entetes()
    retenues = {n for noms in SELECTION.values() for n in noms.split()}
    return [f"{f[2]:15} {n}" for n, f in e.fonctions.items() if n not in retenues]


ENTETE_FICHIER = '''\
# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# FICHIER GÉNÉRÉ par outils/liaisons_ggml.py depuis moteur/ggml/include de ggml {etiquette} ({court}) :
# {fichiers}. Ne pas le modifier à la main : relancer le générateur. Code à nous ; seules
# les déclarations (noms, types, valeurs des énumérations) viennent des en-têtes de ggml (MIT, moteur/ggml/LICENSE).
"""
Liaisons ctypes vers ggml (lot S3, docs/multiplateforme.md § 11) : {n} fonctions, les énumérations (ggml_type,
ggml_op…), les structures (ggml_tensor, ggml_init_params, ggml_type_traits…) et les prototypes des rappels.

  charger(dossier=None) -> Ggml   la bibliothèque, une par processus et par dossier. Cherchée dans LUMEN_GGML_LIB
                                  (un dossier, ou le chemin de libggml-base), puis moteur/ggml/build-<système>-<arch>/
                                  (outils/compiler_ggml.py), puis les autres moteur/ggml/build-*/ de ce système.
  disponible() -> bool            sans lever d'erreur (tests sautés proprement) ; raison() dit pourquoi pas
  Ggml.backend(nom="cpu")         charge le module d'un backend et rend son ggml_backend_reg_t. Pour le processeur :
                                  la variante au meilleur score (ggml_backend_score de chaque libggml-cpu-*), comme le
                                  fait ggml ; les fonctions de ggml-cpu.h deviennent alors des attributs de Ggml.
                                  Un backend de carte graphique (metal, vulkan, cuda, hip…) demande puce=True.
  Ggml.<fonction>(…)              chaque fonction de FONCTIONS, avec ses types ctypes. Pointeurs : entiers Python
                                  (c_void_p ; None pour NULL) ; chaînes : bytes (c_char_p) ; structures par valeur.
  tenseur(adresse) -> ggml_tensor la structure d'un tenseur (type, ne, nb, op, op_params, data, name…), sans copie
  traits(g, type) -> ggml_type_traits ; vers_flottants(g, type) : la fonction to_float de ce format (None si absente)

On n'appelle jamais ggml_backend_load_all : il chargerait tous les backends du dossier, Metal compris, et prendrait
la puce graphique. Ordre des axes : celui de ggml (ne0 le plus rapide), l'inverse des formes NumPy de l'interface F.
"""
from __future__ import annotations

import ctypes
import enum
import os
import platform
import threading
from ctypes import (c_bool, c_char, c_char_p, c_double, c_float, c_int, c_int8, c_int16, c_int32, c_int64, c_long,
                    c_size_t, c_uint, c_uint8, c_uint16, c_uint32, c_uint64, c_void_p)
from pathlib import Path

ETIQUETTE_GGML = "{etiquette}"
COMMIT_GGML = "{commit}"
EMPREINTE_ENTETES = "{empreinte}"
'''

CHARGEUR = '''

# ------------------------------------------------------------------------------------------------------------------
# Chargement (partie fixe du générateur)

VARIABLE = "LUMEN_GGML_LIB"
MOTEUR = Path(__file__).resolve().parents[3]
PUCES_GRAPHIQUES = ("metal", "vulkan", "cuda", "hip", "sycl", "musa", "cann", "opencl", "webgpu", "virtgpu",
                    "hexagon", "openvino", "zdnn", "zendnn", "rpc")
_ = (c_bool, c_char, c_double, c_float, c_int8, c_int16, c_int32, c_int64, c_long, c_size_t, c_uint, c_uint8,
     c_uint16, c_uint32, c_uint64)                                  # toutes importées : le code généré s'en sert


def _fermer(bib: ctypes.CDLL) -> None:
    """Referme une bibliothèque ouverte par ctypes (dlclose, FreeLibrary)."""
    import _ctypes
    try:
        (_ctypes.FreeLibrary if os.name == "nt" else _ctypes.dlclose)(bib._handle)
    except OSError:
        pass


class GgmlIndisponible(RuntimeError):
    """La bibliothèque ggml n'est pas compilée ou pas chargeable ici ; le message dit pourquoi, en français."""


def systeme() -> tuple[str, str]:
    s = platform.system().lower()
    m = platform.machine().lower()
    return s, {{"arm64": "arm64", "aarch64": "arm64", "x86_64": "x64", "amd64": "x64"}}.get(m, m)


def _prefixe_ext() -> tuple[str, str]:
    return ("", ".dll") if os.name == "nt" else ("lib", ".so")


def _fichier_bib(dossier: Path, nom: str) -> Path | None:
    """libggml-base.dylib / libggml-base.so(.1) / ggml-base.dll dans `dossier`."""
    s, _ = systeme()
    if s == "windows":
        candidats = [dossier / f"{{nom}}.dll"]
    elif s == "darwin":
        candidats = [dossier / f"lib{{nom}}.dylib"] + sorted(dossier.glob(f"lib{{nom}}.*.dylib"))
    else:
        candidats = [dossier / f"lib{{nom}}.so"] + sorted(dossier.glob(f"lib{{nom}}.so.*"))
    return next((c for c in candidats if c.exists()), None)


def dossiers_candidats() -> list[Path]:
    """LUMEN_GGML_LIB s'il est donné ; sinon build-<système>-<arch>, puis les autres build-<système>-* — en tête, avec
    LUMEN_CALCUL=ggml-<carte> (ggml-cuda…), le dossier de cette carte (build-<système>-<arch>-<carte>) : tout le
    processus charge alors le même jeu de bibliothèques, processeur compris (jamais deux ggml-base différentes)."""
    env = os.environ.get(VARIABLE, "").strip()
    if env:
        p = Path(env).expanduser()
        return [p.parent if p.is_file() else p]
    s, a = systeme()
    racine = MOTEUR / "ggml"
    d = [racine / f"build-{{s}}-{{a}}"]
    calcul = os.environ.get("LUMEN_CALCUL", "").strip().lower()
    if calcul.startswith("ggml-") and calcul[5:] in PUCES_GRAPHIQUES:
        d.insert(0, racine / f"build-{{s}}-{{a}}-{{calcul[5:]}}")
    d += [p for p in sorted(racine.glob(f"build-{{s}}-*")) if p not in d]
    return d


def trouver() -> Path | None:
    return next((d for d in dossiers_candidats() if _fichier_bib(d, "ggml-base") and _fichier_bib(d, "ggml")), None)


def dossier_pour(nom: str) -> Path | None:
    """Le premier dossier candidat qui a ggml-base, ggml ET le module ggml-<nom> (une carte : cuda, vulkan…) ; None
    sinon (charger() prend alors le dossier ordinaire, et le moteur reste sur le processeur)."""
    pre, ext = _prefixe_ext()
    return next((d for d in dossiers_candidats() if _fichier_bib(d, "ggml-base") and _fichier_bib(d, "ggml")
                 and (d / f"{{pre}}ggml-{{nom}}{{ext}}").exists()), None)


def raison() -> str:
    """Pourquoi ggml n'est pas chargeable ici ("" s'il l'est)."""
    try:
        charger()
        return ""
    except GgmlIndisponible as e:
        return str(e)


def disponible() -> bool:
    return not raison()


class Ggml:
    """La bibliothèque chargée : une fonction de FONCTIONS par attribut, plus backend()."""

    def __init__(self, dossier: Path):
        self.dossier = Path(dossier)
        if os.name == "nt":
            self._dll = os.add_dll_directory(str(self.dossier))
        try:
            self.base = ctypes.CDLL(str(_fichier_bib(self.dossier, "ggml-base")))
            self.ggml = ctypes.CDLL(str(_fichier_bib(self.dossier, "ggml")))
        except OSError as e:
            raise GgmlIndisponible(f"ggml présent dans {{self.dossier}} mais pas chargeable : {{e}}") from e
        self.absentes: list[str] = []
        self.modules: dict[str, ctypes.CDLL] = {{}}
        self.regs: dict[str, int] = {{}}
        self.verrou = threading.Lock()
        for nom, (res, args, entete) in FONCTIONS.items():
            if entete != "ggml-cpu.h":
                self._lier(nom, res, args, (self.base, self.ggml))

    def _lier(self, nom, res, args, bibliotheques) -> bool:
        for b in bibliotheques:
            try:
                f = getattr(b, nom)
            except AttributeError:
                continue
            f.restype, f.argtypes = res, args
            setattr(self, nom, f)
            return True
        self.absentes.append(nom)
        return False

    def variantes(self, nom: str = "cpu") -> list[Path]:
        pre, ext = _prefixe_ext()
        return sorted(self.dossier.glob(f"{{pre}}ggml-{{nom}}-*{{ext}}"))

    def scores(self, nom: str = "cpu") -> dict[str, int]:
        """Score de chaque variante sur cette machine (0 : jeu d'instructions absent), sans rien enregistrer. Chaque
        module est ouvert, interrogé puis refermé, comme le fait ggml (ggml_backend_load_best)."""
        sortie = {{}}
        for f in self.variantes(nom):
            lib = ctypes.CDLL(str(f))
            try:
                fn = getattr(lib, "ggml_backend_score", None)
                if fn is not None:
                    fn.restype, fn.argtypes = c_int, []
                    sortie[f.name] = int(fn())
            finally:
                _fermer(lib)
        return sortie

    def backend(self, nom: str = "cpu", *, puce: bool = False) -> int:
        """Charge et enregistre le module du backend `nom`, rend son ggml_backend_reg_t (une fois par processus)."""
        nom = nom.lower()
        if nom in PUCES_GRAPHIQUES and not puce:
            raise GgmlIndisponible(f"backend {{nom}} : il calcule sur une puce graphique, à demander avec puce=True "
                                   f"(règle des créneaux, docs/multiplateforme.md § 11)")
        with self.verrou:
            if nom in self.regs:
                return self.regs[nom]
            scores = self.scores(nom)
            choix = max((s, f) for f, s in scores.items()) if scores else (0, "")
            pre, ext = _prefixe_ext()
            if choix[0] > 0:
                chemin = self.dossier / choix[1]
            elif (self.dossier / f"{{pre}}ggml-{{nom}}{{ext}}").exists():
                chemin = self.dossier / f"{{pre}}ggml-{{nom}}{{ext}}"
            else:
                raise GgmlIndisponible(f"aucun module « {{nom}} » utilisable dans {{self.dossier}} "
                                       f"(variantes : {{scores or 'aucune'}})")
            # ouvert d'abord par ctypes, qui cherche ses dépendances dans son dossier (cudart, cuBLAS… à côté de
            # ggml-cuda.dll) ; ggml_backend_load (LoadLibraryW sous Windows, qui ne le fait pas) le retrouve chargé
            try:
                module = ctypes.CDLL(str(chemin))
            except OSError as e:
                raise GgmlIndisponible(f"{{chemin.name}} pas chargeable : {{e}}") from e
            reg = self.ggml_backend_load(str(chemin).encode())
            if not reg:
                raise GgmlIndisponible(f"ggml_backend_load a refusé {{chemin}}")
            self.modules[nom] = module
            self.regs[nom] = reg
            if nom == "cpu":
                for f, (res, args, entete) in FONCTIONS.items():
                    if entete == "ggml-cpu.h":
                        self._lier(f, res, args, (self.modules[nom],))
            return reg

    def module(self, nom: str = "cpu") -> Path:
        """Chemin du module chargé pour `nom` (la variante processeur retenue, par exemple)."""
        return Path(self.modules[nom]._name)


_INSTANCES: dict[str, Ggml] = {{}}
_VERROU = threading.Lock()


def charger(dossier: str | Path | None = None) -> Ggml:
    if dossier is None:
        trouve = trouver()
        if trouve is None:
            cherches = ", ".join(str(d) for d in dossiers_candidats())
            raise GgmlIndisponible(f"ggml n'est pas compilé pour cette machine (cherché dans {{cherches}}) : lancer "
                                   f"python outils/compiler_ggml.py, ou donner le dossier par {{VARIABLE}}")
        dossier = trouve
    cle = str(Path(dossier).resolve())
    with _VERROU:
        if cle not in _INSTANCES:
            _INSTANCES[cle] = Ggml(Path(dossier))
        return _INSTANCES[cle]


def tenseur(adresse: int) -> ggml_tensor:
    """La structure ggml_tensor à cette adresse (vue sans copie : ne, nb, type, op, op_params, data, name…)."""
    return ggml_tensor.from_address(adresse)


def traits(g: Ggml, type_: int) -> ggml_type_traits:
    return ggml_type_traits.from_address(g.ggml_get_type_traits(int(type_)))


def vers_flottants(g: Ggml, type_: int):
    """La fonction to_float(x, y, k) du format `type_` (déquantification de référence de ggml), ou None."""
    t = traits(g, type_)
    return RAPPELS["ggml_to_float_t"](t.to_float) if t.to_float else None
'''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Écrit lumen_moteur/calcul/ggml/_lib.py depuis les en-têtes de ggml.")
    ap.add_argument("--verifier", action="store_true", help="vérifie que _lib.py est à jour")
    ap.add_argument("--reste", action="store_true", help="liste les fonctions non retenues")
    a = ap.parse_args(argv)
    if a.reste:
        print("\n".join(reste()))
        return 0
    texte = generer()
    if a.verifier:
        a_jour = SORTIE.exists() and SORTIE.read_text(encoding="utf-8") == texte
        print("à jour" if a_jour else f"{SORTIE} n'est plus à jour : relancer outils/liaisons_ggml.py")
        return 0 if a_jour else 1
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(texte, encoding="utf-8")
    n = sum(len(v.split()) for v in SELECTION.values())
    print(f"{SORTIE.relative_to(MOTEUR)} : {n} fonctions, {len(texte.splitlines())} lignes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
