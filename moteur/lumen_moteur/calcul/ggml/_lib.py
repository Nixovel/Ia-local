# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# FICHIER GÉNÉRÉ par outils/liaisons_ggml.py depuis moteur/ggml/include de ggml v1.1.1 (bb877c0c51f3) :
# ggml.h, ggml-backend.h, ggml-alloc.h, ggml-cpu.h. Ne pas le modifier à la main : relancer le générateur. Code à nous ; seules
# les déclarations (noms, types, valeurs des énumérations) viennent des en-têtes de ggml (MIT, moteur/ggml/LICENSE).
"""
Liaisons ctypes vers ggml (lot S3, docs/multiplateforme.md § 11) : 271 fonctions, les énumérations (ggml_type,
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

ETIQUETTE_GGML = "v1.1.1"
COMMIT_GGML = "bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4"
EMPREINTE_ENTETES = "f159cbb8ca65cc8c99f994908b8cc0a101f8bc60e6db3b9220e5aae97f86132c"

# -------------------------------------------------------------------------------------------------------------- constantes (#define entiers)

GGML_FILE_MAGIC = 1734831468
GGML_FILE_VERSION = 2
GGML_QNT_VERSION = 2
GGML_QNT_VERSION_FACTOR = 1000
GGML_MAX_DIMS = 4
GGML_MAX_PARAMS = 2048
GGML_MAX_SRC = 10
GGML_MAX_N_THREADS = 512
GGML_MAX_OP_PARAMS = 64
GGML_MAX_NAME = 64
GGML_DEFAULT_N_THREADS = 4
GGML_DEFAULT_GRAPH_SIZE = 2048
GGML_EXIT_SUCCESS = 0
GGML_EXIT_ABORTED = 1
GGML_ROPE_TYPE_NORMAL = 0
GGML_ROPE_TYPE_NEOX = 2
GGML_ROPE_TYPE_MROPE = 8
GGML_ROPE_TYPE_VISION = 24
GGML_ROPE_TYPE_IMROPE = 40
GGML_MROPE_SECTIONS = 4
GGML_N_TASKS_MAX = -1
GGML_BACKEND_META_MAX_DEVICES = 16

# -------------------------------------------------------------------------------------------------------------- énumérations

class ggml_status(enum.IntEnum):
    GGML_STATUS_ALLOC_FAILED = -2
    GGML_STATUS_FAILED = -1
    GGML_STATUS_SUCCESS = 0
    GGML_STATUS_ABORTED = 1

GGML_STATUS_ALLOC_FAILED = -2
GGML_STATUS_FAILED = -1
GGML_STATUS_SUCCESS = 0
GGML_STATUS_ABORTED = 1


class ggml_type(enum.IntEnum):
    GGML_TYPE_F32 = 0
    GGML_TYPE_F16 = 1
    GGML_TYPE_Q4_0 = 2
    GGML_TYPE_Q4_1 = 3
    GGML_TYPE_Q5_0 = 6
    GGML_TYPE_Q5_1 = 7
    GGML_TYPE_Q8_0 = 8
    GGML_TYPE_Q8_1 = 9
    GGML_TYPE_Q2_K = 10
    GGML_TYPE_Q3_K = 11
    GGML_TYPE_Q4_K = 12
    GGML_TYPE_Q5_K = 13
    GGML_TYPE_Q6_K = 14
    GGML_TYPE_Q8_K = 15
    GGML_TYPE_IQ2_XXS = 16
    GGML_TYPE_IQ2_XS = 17
    GGML_TYPE_IQ3_XXS = 18
    GGML_TYPE_IQ1_S = 19
    GGML_TYPE_IQ4_NL = 20
    GGML_TYPE_IQ3_S = 21
    GGML_TYPE_IQ2_S = 22
    GGML_TYPE_IQ4_XS = 23
    GGML_TYPE_I8 = 24
    GGML_TYPE_I16 = 25
    GGML_TYPE_I32 = 26
    GGML_TYPE_I64 = 27
    GGML_TYPE_F64 = 28
    GGML_TYPE_IQ1_M = 29
    GGML_TYPE_BF16 = 30
    GGML_TYPE_TQ1_0 = 34
    GGML_TYPE_TQ2_0 = 35
    GGML_TYPE_MXFP4 = 39
    GGML_TYPE_NVFP4 = 40
    GGML_TYPE_Q1_0 = 41
    GGML_TYPE_Q2_0 = 42
    GGML_TYPE_F8_E4M3 = 43
    GGML_TYPE_COUNT = 44

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_IQ1_M = 29
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_MXFP4 = 39
GGML_TYPE_NVFP4 = 40
GGML_TYPE_Q1_0 = 41
GGML_TYPE_Q2_0 = 42
GGML_TYPE_F8_E4M3 = 43
GGML_TYPE_COUNT = 44


class ggml_prec(enum.IntEnum):
    GGML_PREC_UNDEFINED = 0
    GGML_PREC_F32 = 10
    GGML_PREC_BF16 = 15
    GGML_PREC_F16 = 20
    GGML_PREC_Q8 = 30
    GGML_PREC_Q4 = 40

GGML_PREC_UNDEFINED = 0
GGML_PREC_F32 = 10
GGML_PREC_BF16 = 15
GGML_PREC_F16 = 20
GGML_PREC_Q8 = 30
GGML_PREC_Q4 = 40


class ggml_op_hint(enum.IntEnum):
    GGML_HINT_NONE = 0
    GGML_HINT_SRC0_IS_HADAMARD = 1

GGML_HINT_NONE = 0
GGML_HINT_SRC0_IS_HADAMARD = 1


class ggml_ftype(enum.IntEnum):
    GGML_FTYPE_UNKNOWN = -1
    GGML_FTYPE_ALL_F32 = 0
    GGML_FTYPE_MOSTLY_F16 = 1
    GGML_FTYPE_MOSTLY_Q4_0 = 2
    GGML_FTYPE_MOSTLY_Q4_1 = 3
    GGML_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4
    GGML_FTYPE_MOSTLY_Q8_0 = 7
    GGML_FTYPE_MOSTLY_Q5_0 = 8
    GGML_FTYPE_MOSTLY_Q5_1 = 9
    GGML_FTYPE_MOSTLY_Q2_K = 10
    GGML_FTYPE_MOSTLY_Q3_K = 11
    GGML_FTYPE_MOSTLY_Q4_K = 12
    GGML_FTYPE_MOSTLY_Q5_K = 13
    GGML_FTYPE_MOSTLY_Q6_K = 14
    GGML_FTYPE_MOSTLY_IQ2_XXS = 15
    GGML_FTYPE_MOSTLY_IQ2_XS = 16
    GGML_FTYPE_MOSTLY_IQ3_XXS = 17
    GGML_FTYPE_MOSTLY_IQ1_S = 18
    GGML_FTYPE_MOSTLY_IQ4_NL = 19
    GGML_FTYPE_MOSTLY_IQ3_S = 20
    GGML_FTYPE_MOSTLY_IQ2_S = 21
    GGML_FTYPE_MOSTLY_IQ4_XS = 22
    GGML_FTYPE_MOSTLY_IQ1_M = 23
    GGML_FTYPE_MOSTLY_BF16 = 24
    GGML_FTYPE_MOSTLY_MXFP4 = 25
    GGML_FTYPE_MOSTLY_NVFP4 = 26
    GGML_FTYPE_MOSTLY_Q1_0 = 27
    GGML_FTYPE_MOSTLY_Q2_0 = 28
    GGML_FTYPE_MOSTLY_F8_E4M3 = 29

GGML_FTYPE_UNKNOWN = -1
GGML_FTYPE_ALL_F32 = 0
GGML_FTYPE_MOSTLY_F16 = 1
GGML_FTYPE_MOSTLY_Q4_0 = 2
GGML_FTYPE_MOSTLY_Q4_1 = 3
GGML_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4
GGML_FTYPE_MOSTLY_Q8_0 = 7
GGML_FTYPE_MOSTLY_Q5_0 = 8
GGML_FTYPE_MOSTLY_Q5_1 = 9
GGML_FTYPE_MOSTLY_Q2_K = 10
GGML_FTYPE_MOSTLY_Q3_K = 11
GGML_FTYPE_MOSTLY_Q4_K = 12
GGML_FTYPE_MOSTLY_Q5_K = 13
GGML_FTYPE_MOSTLY_Q6_K = 14
GGML_FTYPE_MOSTLY_IQ2_XXS = 15
GGML_FTYPE_MOSTLY_IQ2_XS = 16
GGML_FTYPE_MOSTLY_IQ3_XXS = 17
GGML_FTYPE_MOSTLY_IQ1_S = 18
GGML_FTYPE_MOSTLY_IQ4_NL = 19
GGML_FTYPE_MOSTLY_IQ3_S = 20
GGML_FTYPE_MOSTLY_IQ2_S = 21
GGML_FTYPE_MOSTLY_IQ4_XS = 22
GGML_FTYPE_MOSTLY_IQ1_M = 23
GGML_FTYPE_MOSTLY_BF16 = 24
GGML_FTYPE_MOSTLY_MXFP4 = 25
GGML_FTYPE_MOSTLY_NVFP4 = 26
GGML_FTYPE_MOSTLY_Q1_0 = 27
GGML_FTYPE_MOSTLY_Q2_0 = 28
GGML_FTYPE_MOSTLY_F8_E4M3 = 29


class ggml_op(enum.IntEnum):
    GGML_OP_NONE = 0
    GGML_OP_DUP = 1
    GGML_OP_ADD = 2
    GGML_OP_ADD_ID = 3
    GGML_OP_ACC = 4
    GGML_OP_SUB = 5
    GGML_OP_MUL = 6
    GGML_OP_DIV = 7
    GGML_OP_SQR = 8
    GGML_OP_SQRT = 9
    GGML_OP_LOG = 10
    GGML_OP_SIN = 11
    GGML_OP_COS = 12
    GGML_OP_SUM = 13
    GGML_OP_SUM_ROWS = 14
    GGML_OP_CUMSUM = 15
    GGML_OP_MEAN = 16
    GGML_OP_ARGMAX = 17
    GGML_OP_COUNT_EQUAL = 18
    GGML_OP_REPEAT = 19
    GGML_OP_REPEAT_BACK = 20
    GGML_OP_CONCAT = 21
    GGML_OP_SILU_BACK = 22
    GGML_OP_NORM = 23
    GGML_OP_RMS_NORM = 24
    GGML_OP_RMS_NORM_BACK = 25
    GGML_OP_GROUP_NORM = 26
    GGML_OP_L2_NORM = 27
    GGML_OP_MUL_MAT = 28
    GGML_OP_MUL_MAT_ID = 29
    GGML_OP_OUT_PROD = 30
    GGML_OP_SCALE = 31
    GGML_OP_SET = 32
    GGML_OP_CPY = 33
    GGML_OP_CONT = 34
    GGML_OP_RESHAPE = 35
    GGML_OP_VIEW = 36
    GGML_OP_PERMUTE = 37
    GGML_OP_TRANSPOSE = 38
    GGML_OP_GET_ROWS = 39
    GGML_OP_GET_ROWS_BACK = 40
    GGML_OP_SET_ROWS = 41
    GGML_OP_DIAG = 42
    GGML_OP_SOFT_MAX = 43
    GGML_OP_SOFT_MAX_BACK = 44
    GGML_OP_ROPE = 45
    GGML_OP_ROPE_BACK = 46
    GGML_OP_CLAMP = 47
    GGML_OP_CONV_TRANSPOSE_1D = 48
    GGML_OP_IM2COL = 49
    GGML_OP_IM2COL_BACK = 50
    GGML_OP_IM2COL_3D = 51
    GGML_OP_COL2IM_1D = 52
    GGML_OP_CONV_2D = 53
    GGML_OP_CONV_3D = 54
    GGML_OP_CONV_2D_DW = 55
    GGML_OP_CONV_TRANSPOSE_2D = 56
    GGML_OP_POOL_1D = 57
    GGML_OP_POOL_2D = 58
    GGML_OP_POOL_2D_BACK = 59
    GGML_OP_UPSCALE = 60
    GGML_OP_PAD = 61
    GGML_OP_PAD_REFLECT_1D = 62
    GGML_OP_ROLL = 63
    GGML_OP_ARANGE = 64
    GGML_OP_TIMESTEP_EMBEDDING = 65
    GGML_OP_ARGSORT = 66
    GGML_OP_TOP_K = 67
    GGML_OP_LEAKY_RELU = 68
    GGML_OP_TRI = 69
    GGML_OP_FILL = 70
    GGML_OP_FLASH_ATTN_EXT = 71
    GGML_OP_FLASH_ATTN_BACK = 72
    GGML_OP_SSM_CONV = 73
    GGML_OP_SSM_SCAN = 74
    GGML_OP_WIN_PART = 75
    GGML_OP_WIN_UNPART = 76
    GGML_OP_GET_REL_POS = 77
    GGML_OP_ADD_REL_POS = 78
    GGML_OP_RWKV_WKV6 = 79
    GGML_OP_GATED_LINEAR_ATTN = 80
    GGML_OP_RWKV_WKV7 = 81
    GGML_OP_SOLVE_TRI = 82
    GGML_OP_GATED_DELTA_NET = 83
    GGML_OP_LIGHTNING_INDEXER = 84
    GGML_OP_DSV4_HC_COMB = 85
    GGML_OP_DSV4_HC_PRE = 86
    GGML_OP_DSV4_HC_POST = 87
    GGML_OP_TOP_K_MASK = 88
    GGML_OP_UNARY = 89
    GGML_OP_MAP_CUSTOM1 = 90
    GGML_OP_MAP_CUSTOM2 = 91
    GGML_OP_MAP_CUSTOM3 = 92
    GGML_OP_CUSTOM = 93
    GGML_OP_CROSS_ENTROPY_LOSS = 94
    GGML_OP_CROSS_ENTROPY_LOSS_BACK = 95
    GGML_OP_OPT_STEP_ADAMW = 96
    GGML_OP_OPT_STEP_SGD = 97
    GGML_OP_GLU = 98
    GGML_OP_SLEEP = 99
    GGML_OP_SIGMOID_BACK = 100
    GGML_OP_COUNT = 101

GGML_OP_NONE = 0
GGML_OP_DUP = 1
GGML_OP_ADD = 2
GGML_OP_ADD_ID = 3
GGML_OP_ACC = 4
GGML_OP_SUB = 5
GGML_OP_MUL = 6
GGML_OP_DIV = 7
GGML_OP_SQR = 8
GGML_OP_SQRT = 9
GGML_OP_LOG = 10
GGML_OP_SIN = 11
GGML_OP_COS = 12
GGML_OP_SUM = 13
GGML_OP_SUM_ROWS = 14
GGML_OP_CUMSUM = 15
GGML_OP_MEAN = 16
GGML_OP_ARGMAX = 17
GGML_OP_COUNT_EQUAL = 18
GGML_OP_REPEAT = 19
GGML_OP_REPEAT_BACK = 20
GGML_OP_CONCAT = 21
GGML_OP_SILU_BACK = 22
GGML_OP_NORM = 23
GGML_OP_RMS_NORM = 24
GGML_OP_RMS_NORM_BACK = 25
GGML_OP_GROUP_NORM = 26
GGML_OP_L2_NORM = 27
GGML_OP_MUL_MAT = 28
GGML_OP_MUL_MAT_ID = 29
GGML_OP_OUT_PROD = 30
GGML_OP_SCALE = 31
GGML_OP_SET = 32
GGML_OP_CPY = 33
GGML_OP_CONT = 34
GGML_OP_RESHAPE = 35
GGML_OP_VIEW = 36
GGML_OP_PERMUTE = 37
GGML_OP_TRANSPOSE = 38
GGML_OP_GET_ROWS = 39
GGML_OP_GET_ROWS_BACK = 40
GGML_OP_SET_ROWS = 41
GGML_OP_DIAG = 42
GGML_OP_SOFT_MAX = 43
GGML_OP_SOFT_MAX_BACK = 44
GGML_OP_ROPE = 45
GGML_OP_ROPE_BACK = 46
GGML_OP_CLAMP = 47
GGML_OP_CONV_TRANSPOSE_1D = 48
GGML_OP_IM2COL = 49
GGML_OP_IM2COL_BACK = 50
GGML_OP_IM2COL_3D = 51
GGML_OP_COL2IM_1D = 52
GGML_OP_CONV_2D = 53
GGML_OP_CONV_3D = 54
GGML_OP_CONV_2D_DW = 55
GGML_OP_CONV_TRANSPOSE_2D = 56
GGML_OP_POOL_1D = 57
GGML_OP_POOL_2D = 58
GGML_OP_POOL_2D_BACK = 59
GGML_OP_UPSCALE = 60
GGML_OP_PAD = 61
GGML_OP_PAD_REFLECT_1D = 62
GGML_OP_ROLL = 63
GGML_OP_ARANGE = 64
GGML_OP_TIMESTEP_EMBEDDING = 65
GGML_OP_ARGSORT = 66
GGML_OP_TOP_K = 67
GGML_OP_LEAKY_RELU = 68
GGML_OP_TRI = 69
GGML_OP_FILL = 70
GGML_OP_FLASH_ATTN_EXT = 71
GGML_OP_FLASH_ATTN_BACK = 72
GGML_OP_SSM_CONV = 73
GGML_OP_SSM_SCAN = 74
GGML_OP_WIN_PART = 75
GGML_OP_WIN_UNPART = 76
GGML_OP_GET_REL_POS = 77
GGML_OP_ADD_REL_POS = 78
GGML_OP_RWKV_WKV6 = 79
GGML_OP_GATED_LINEAR_ATTN = 80
GGML_OP_RWKV_WKV7 = 81
GGML_OP_SOLVE_TRI = 82
GGML_OP_GATED_DELTA_NET = 83
GGML_OP_LIGHTNING_INDEXER = 84
GGML_OP_DSV4_HC_COMB = 85
GGML_OP_DSV4_HC_PRE = 86
GGML_OP_DSV4_HC_POST = 87
GGML_OP_TOP_K_MASK = 88
GGML_OP_UNARY = 89
GGML_OP_MAP_CUSTOM1 = 90
GGML_OP_MAP_CUSTOM2 = 91
GGML_OP_MAP_CUSTOM3 = 92
GGML_OP_CUSTOM = 93
GGML_OP_CROSS_ENTROPY_LOSS = 94
GGML_OP_CROSS_ENTROPY_LOSS_BACK = 95
GGML_OP_OPT_STEP_ADAMW = 96
GGML_OP_OPT_STEP_SGD = 97
GGML_OP_GLU = 98
GGML_OP_SLEEP = 99
GGML_OP_SIGMOID_BACK = 100
GGML_OP_COUNT = 101


class ggml_unary_op(enum.IntEnum):
    GGML_UNARY_OP_ABS = 0
    GGML_UNARY_OP_SGN = 1
    GGML_UNARY_OP_NEG = 2
    GGML_UNARY_OP_STEP = 3
    GGML_UNARY_OP_TANH = 4
    GGML_UNARY_OP_ELU = 5
    GGML_UNARY_OP_RELU = 6
    GGML_UNARY_OP_SIGMOID = 7
    GGML_UNARY_OP_GELU = 8
    GGML_UNARY_OP_GELU_QUICK = 9
    GGML_UNARY_OP_SILU = 10
    GGML_UNARY_OP_HARDSWISH = 11
    GGML_UNARY_OP_HARDSIGMOID = 12
    GGML_UNARY_OP_EXP = 13
    GGML_UNARY_OP_EXPM1 = 14
    GGML_UNARY_OP_SOFTPLUS = 15
    GGML_UNARY_OP_GELU_ERF = 16
    GGML_UNARY_OP_XIELU = 17
    GGML_UNARY_OP_FLOOR = 18
    GGML_UNARY_OP_CEIL = 19
    GGML_UNARY_OP_ROUND = 20
    GGML_UNARY_OP_TRUNC = 21
    GGML_UNARY_OP_COUNT = 22

GGML_UNARY_OP_ABS = 0
GGML_UNARY_OP_SGN = 1
GGML_UNARY_OP_NEG = 2
GGML_UNARY_OP_STEP = 3
GGML_UNARY_OP_TANH = 4
GGML_UNARY_OP_ELU = 5
GGML_UNARY_OP_RELU = 6
GGML_UNARY_OP_SIGMOID = 7
GGML_UNARY_OP_GELU = 8
GGML_UNARY_OP_GELU_QUICK = 9
GGML_UNARY_OP_SILU = 10
GGML_UNARY_OP_HARDSWISH = 11
GGML_UNARY_OP_HARDSIGMOID = 12
GGML_UNARY_OP_EXP = 13
GGML_UNARY_OP_EXPM1 = 14
GGML_UNARY_OP_SOFTPLUS = 15
GGML_UNARY_OP_GELU_ERF = 16
GGML_UNARY_OP_XIELU = 17
GGML_UNARY_OP_FLOOR = 18
GGML_UNARY_OP_CEIL = 19
GGML_UNARY_OP_ROUND = 20
GGML_UNARY_OP_TRUNC = 21
GGML_UNARY_OP_COUNT = 22


class ggml_glu_op(enum.IntEnum):
    GGML_GLU_OP_REGLU = 0
    GGML_GLU_OP_GEGLU = 1
    GGML_GLU_OP_SWIGLU = 2
    GGML_GLU_OP_SWIGLU_OAI = 3
    GGML_GLU_OP_GEGLU_ERF = 4
    GGML_GLU_OP_GEGLU_QUICK = 5
    GGML_GLU_OP_SWIGLU_CLAMP = 6
    GGML_GLU_OP_COUNT = 7

GGML_GLU_OP_REGLU = 0
GGML_GLU_OP_GEGLU = 1
GGML_GLU_OP_SWIGLU = 2
GGML_GLU_OP_SWIGLU_OAI = 3
GGML_GLU_OP_GEGLU_ERF = 4
GGML_GLU_OP_GEGLU_QUICK = 5
GGML_GLU_OP_SWIGLU_CLAMP = 6
GGML_GLU_OP_COUNT = 7


class ggml_object_type(enum.IntEnum):
    GGML_OBJECT_TYPE_TENSOR = 0
    GGML_OBJECT_TYPE_GRAPH = 1
    GGML_OBJECT_TYPE_WORK_BUFFER = 2

GGML_OBJECT_TYPE_TENSOR = 0
GGML_OBJECT_TYPE_GRAPH = 1
GGML_OBJECT_TYPE_WORK_BUFFER = 2


class ggml_log_level(enum.IntEnum):
    GGML_LOG_LEVEL_NONE = 0
    GGML_LOG_LEVEL_DEBUG = 1
    GGML_LOG_LEVEL_INFO = 2
    GGML_LOG_LEVEL_WARN = 3
    GGML_LOG_LEVEL_ERROR = 4
    GGML_LOG_LEVEL_CONT = 5

GGML_LOG_LEVEL_NONE = 0
GGML_LOG_LEVEL_DEBUG = 1
GGML_LOG_LEVEL_INFO = 2
GGML_LOG_LEVEL_WARN = 3
GGML_LOG_LEVEL_ERROR = 4
GGML_LOG_LEVEL_CONT = 5


class ggml_tensor_flag(enum.IntEnum):
    GGML_TENSOR_FLAG_INPUT = 1
    GGML_TENSOR_FLAG_OUTPUT = 2
    GGML_TENSOR_FLAG_PARAM = 4
    GGML_TENSOR_FLAG_LOSS = 8
    GGML_TENSOR_FLAG_COMPUTE = 16

GGML_TENSOR_FLAG_INPUT = 1
GGML_TENSOR_FLAG_OUTPUT = 2
GGML_TENSOR_FLAG_PARAM = 4
GGML_TENSOR_FLAG_LOSS = 8
GGML_TENSOR_FLAG_COMPUTE = 16


class ggml_tri_type(enum.IntEnum):
    GGML_TRI_TYPE_UPPER_DIAG = 0
    GGML_TRI_TYPE_UPPER = 1
    GGML_TRI_TYPE_LOWER_DIAG = 2
    GGML_TRI_TYPE_LOWER = 3

GGML_TRI_TYPE_UPPER_DIAG = 0
GGML_TRI_TYPE_UPPER = 1
GGML_TRI_TYPE_LOWER_DIAG = 2
GGML_TRI_TYPE_LOWER = 3


class ggml_op_pool(enum.IntEnum):
    GGML_OP_POOL_MAX = 0
    GGML_OP_POOL_AVG = 1
    GGML_OP_POOL_COUNT = 2

GGML_OP_POOL_MAX = 0
GGML_OP_POOL_AVG = 1
GGML_OP_POOL_COUNT = 2


class ggml_scale_mode(enum.IntEnum):
    GGML_SCALE_MODE_NEAREST = 0
    GGML_SCALE_MODE_BILINEAR = 1
    GGML_SCALE_MODE_BICUBIC = 2
    GGML_SCALE_MODE_COUNT = 3

GGML_SCALE_MODE_NEAREST = 0
GGML_SCALE_MODE_BILINEAR = 1
GGML_SCALE_MODE_BICUBIC = 2
GGML_SCALE_MODE_COUNT = 3


class ggml_scale_flag(enum.IntEnum):
    GGML_SCALE_FLAG_ALIGN_CORNERS = 256
    GGML_SCALE_FLAG_ANTIALIAS = 512

GGML_SCALE_FLAG_ALIGN_CORNERS = 256
GGML_SCALE_FLAG_ANTIALIAS = 512


class ggml_sort_order(enum.IntEnum):
    GGML_SORT_ORDER_ASC = 0
    GGML_SORT_ORDER_DESC = 1

GGML_SORT_ORDER_ASC = 0
GGML_SORT_ORDER_DESC = 1


class ggml_sched_priority(enum.IntEnum):
    GGML_SCHED_PRIO_LOW = -1
    GGML_SCHED_PRIO_NORMAL = 0
    GGML_SCHED_PRIO_MEDIUM = 1
    GGML_SCHED_PRIO_HIGH = 2
    GGML_SCHED_PRIO_REALTIME = 3

GGML_SCHED_PRIO_LOW = -1
GGML_SCHED_PRIO_NORMAL = 0
GGML_SCHED_PRIO_MEDIUM = 1
GGML_SCHED_PRIO_HIGH = 2
GGML_SCHED_PRIO_REALTIME = 3


class ggml_backend_buffer_usage(enum.IntEnum):
    GGML_BACKEND_BUFFER_USAGE_ANY = 0
    GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1
    GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2

GGML_BACKEND_BUFFER_USAGE_ANY = 0
GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1
GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2


class ggml_backend_dev_type(enum.IntEnum):
    GGML_BACKEND_DEVICE_TYPE_CPU = 0
    GGML_BACKEND_DEVICE_TYPE_GPU = 1
    GGML_BACKEND_DEVICE_TYPE_IGPU = 2
    GGML_BACKEND_DEVICE_TYPE_ACCEL = 3
    GGML_BACKEND_DEVICE_TYPE_META = 4

GGML_BACKEND_DEVICE_TYPE_CPU = 0
GGML_BACKEND_DEVICE_TYPE_GPU = 1
GGML_BACKEND_DEVICE_TYPE_IGPU = 2
GGML_BACKEND_DEVICE_TYPE_ACCEL = 3
GGML_BACKEND_DEVICE_TYPE_META = 4


class ggml_backend_meta_split_axis(enum.IntEnum):
    GGML_BACKEND_SPLIT_AXIS_0 = 0
    GGML_BACKEND_SPLIT_AXIS_1 = 1
    GGML_BACKEND_SPLIT_AXIS_2 = 2
    GGML_BACKEND_SPLIT_AXIS_3 = 3
    GGML_BACKEND_SPLIT_AXIS_MIRRORED = 10
    GGML_BACKEND_SPLIT_AXIS_PARTIAL = 11
    GGML_BACKEND_SPLIT_AXIS_NONE = 98
    GGML_BACKEND_SPLIT_AXIS_UNKNOWN = 99

GGML_BACKEND_SPLIT_AXIS_0 = 0
GGML_BACKEND_SPLIT_AXIS_1 = 1
GGML_BACKEND_SPLIT_AXIS_2 = 2
GGML_BACKEND_SPLIT_AXIS_3 = 3
GGML_BACKEND_SPLIT_AXIS_MIRRORED = 10
GGML_BACKEND_SPLIT_AXIS_PARTIAL = 11
GGML_BACKEND_SPLIT_AXIS_NONE = 98
GGML_BACKEND_SPLIT_AXIS_UNKNOWN = 99


class ggml_numa_strategy(enum.IntEnum):
    GGML_NUMA_STRATEGY_DISABLED = 0
    GGML_NUMA_STRATEGY_DISTRIBUTE = 1
    GGML_NUMA_STRATEGY_ISOLATE = 2
    GGML_NUMA_STRATEGY_NUMACTL = 3
    GGML_NUMA_STRATEGY_MIRROR = 4
    GGML_NUMA_STRATEGY_COUNT = 5

GGML_NUMA_STRATEGY_DISABLED = 0
GGML_NUMA_STRATEGY_DISTRIBUTE = 1
GGML_NUMA_STRATEGY_ISOLATE = 2
GGML_NUMA_STRATEGY_NUMACTL = 3
GGML_NUMA_STRATEGY_MIRROR = 4
GGML_NUMA_STRATEGY_COUNT = 5


# -------------------------------------------------------------------------------------------------------------- structures

class ggml_init_params(ctypes.Structure):
    _fields_ = [
        ("mem_size", c_size_t),
        ("mem_buffer", c_void_p),
        ("no_alloc", c_bool),
    ]


class ggml_tensor(ctypes.Structure):
    _fields_ = [
        ("type", c_int),
        ("buffer", c_void_p),
        ("ne", c_int64 * 4),
        ("nb", c_size_t * 4),
        ("op", c_int),
        ("op_params", c_int32 * 16),
        ("flags", c_int32),
        ("src", c_void_p * 10),
        ("view_src", c_void_p),
        ("view_offs", c_size_t),
        ("data", c_void_p),
        ("name", c_char * 64),
        ("extra", c_void_p),
        ("padding", c_char * 8),
    ]


class ggml_type_traits(ctypes.Structure):
    _fields_ = [
        ("type_name", c_char_p),
        ("blck_size", c_int64),
        ("blck_size_interleave", c_int64),
        ("type_size", c_size_t),
        ("is_quantized", c_bool),
        ("to_float", c_void_p),
        ("from_float_ref", c_void_p),
    ]


class ggml_type_traits_cpu(ctypes.Structure):
    _fields_ = [
        ("from_float", c_void_p),
        ("vec_dot", c_void_p),
        ("vec_dot_type", c_int),
        ("nrows", c_int64),
    ]


class ggml_backend_dev_caps(ctypes.Structure):
    _fields_ = [
        ("async", c_bool),
        ("host_buffer", c_bool),
        ("buffer_from_host_ptr", c_bool),
        ("events", c_bool),
        ("mmap_support", c_bool),
        ("fast_async_host_input", c_bool),
    ]


class ggml_backend_dev_props(ctypes.Structure):
    _fields_ = [
        ("name", c_char_p),
        ("description", c_char_p),
        ("memory_free", c_size_t),
        ("memory_total", c_size_t),
        ("type", c_int),
        ("device_id", c_char_p),
        ("caps", ggml_backend_dev_caps),
    ]


class ggml_cplan(ctypes.Structure):
    _fields_ = [
        ("work_size", c_size_t),
        ("work_data", c_void_p),
        ("n_threads", c_int),
        ("threadpool", c_void_p),
        ("abort_callback", c_void_p),
        ("abort_callback_data", c_void_p),
        ("use_ref", c_bool),
    ]


class ggml_threadpool_params(ctypes.Structure):
    _fields_ = [
        ("cpumask", c_bool * 512),
        ("n_threads", c_int),
        ("prio", c_int),
        ("poll", c_uint32),
        ("strict_cpu", c_bool),
        ("paused", c_bool),
    ]


class ggml_backend_meta_split_state(ctypes.Structure):
    _fields_ = [
        ("axis", c_int),
        ("ne", c_int64 * 256),
        ("nr", c_uint32 * 16),
        ("n_segments", c_uint32),
    ]


# -------------------------------------------------------------------------------------------------------------- prototypes des rappels (pointeurs de fonction)

RAPPELS = {
    "ggml_abort_callback_t": ctypes.CFUNCTYPE(None, c_char_p),
    "ggml_abort_callback": ctypes.CFUNCTYPE(c_bool, c_void_p),
    "ggml_custom1_op_t": ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_int, c_int, c_void_p),
    "ggml_custom2_op_t": ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_void_p, c_int, c_int, c_void_p),
    "ggml_custom3_op_t": ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_void_p),
    "ggml_custom_op_t": ctypes.CFUNCTYPE(None, c_void_p, c_int, c_int, c_void_p),
    "ggml_log_callback": ctypes.CFUNCTYPE(None, c_int, c_char_p, c_void_p),
    "ggml_to_float_t": ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_int64),
    "ggml_from_float_t": ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_int64),
    "ggml_backend_comm_init_t": ctypes.CFUNCTYPE(c_void_p, c_void_p, c_size_t),
    "ggml_backend_comm_bootstrap_callback": ctypes.CFUNCTYPE(c_bool, c_void_p, c_void_p, c_void_p, c_size_t),
    "ggml_backend_comm_init_rank_t": ctypes.CFUNCTYPE(c_void_p, c_void_p, c_int, c_int, c_void_p, c_void_p),
    "ggml_backend_comm_free_t": ctypes.CFUNCTYPE(None, c_void_p),
    "ggml_backend_comm_allreduce_tensor_t": ctypes.CFUNCTYPE(c_bool, c_void_p, c_void_p),
    "ggml_backend_split_buffer_type_t": ctypes.CFUNCTYPE(c_void_p, c_int, c_void_p),
    "ggml_backend_set_n_threads_t": ctypes.CFUNCTYPE(None, c_void_p, c_int),
    "ggml_backend_dev_get_extra_bufts_t": ctypes.CFUNCTYPE(c_void_p, c_void_p),
    "ggml_backend_set_abort_callback_t": ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_void_p),
    "ggml_backend_get_features_t": ctypes.CFUNCTYPE(c_void_p, c_void_p),
    "ggml_backend_sched_eval_callback": ctypes.CFUNCTYPE(c_bool, c_void_p, c_bool, c_void_p),
    "ggml_backend_sched_copy_callback": ctypes.CFUNCTYPE(c_bool, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p),
    "ggml_backend_sched_realloc_callback": ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_bool, c_bool, c_void_p),
    "ggml_backend_eval_callback": ctypes.CFUNCTYPE(c_bool, c_int, c_void_p, c_void_p, c_void_p),
    "ggml_vec_dot_t": ctypes.CFUNCTYPE(None, c_int, c_void_p, c_size_t, c_void_p, c_size_t, c_void_p, c_size_t, c_int),
}


# -------------------------------------------------------------------------------------------------------------- fonctions : nom → (retour, arguments, en-tête)

FONCTIONS = {
    "ggml_version": (c_char_p, [], "ggml.h"),
    "ggml_commit": (c_char_p, [], "ggml.h"),
    "ggml_time_init": (None, [], "ggml.h"),
    "ggml_time_us": (c_int64, [], "ggml.h"),
    "ggml_nelements": (c_int64, [c_void_p], "ggml.h"),
    "ggml_nrows": (c_int64, [c_void_p], "ggml.h"),
    "ggml_nbytes": (c_size_t, [c_void_p], "ggml.h"),
    "ggml_blck_size": (c_int64, [c_int], "ggml.h"),
    "ggml_type_size": (c_size_t, [c_int], "ggml.h"),
    "ggml_row_size": (c_size_t, [c_int, c_int64], "ggml.h"),
    "ggml_type_name": (c_char_p, [c_int], "ggml.h"),
    "ggml_op_name": (c_char_p, [c_int], "ggml.h"),
    "ggml_op_desc": (c_char_p, [c_void_p], "ggml.h"),
    "ggml_element_size": (c_size_t, [c_void_p], "ggml.h"),
    "ggml_is_quantized": (c_bool, [c_int], "ggml.h"),
    "ggml_is_contiguous": (c_bool, [c_void_p], "ggml.h"),
    "ggml_is_contiguous_rows": (c_bool, [c_void_p], "ggml.h"),
    "ggml_is_permuted": (c_bool, [c_void_p], "ggml.h"),
    "ggml_is_transposed": (c_bool, [c_void_p], "ggml.h"),
    "ggml_n_dims": (c_int, [c_void_p], "ggml.h"),
    "ggml_are_same_shape": (c_bool, [c_void_p, c_void_p], "ggml.h"),
    "ggml_can_repeat": (c_bool, [c_void_p, c_void_p], "ggml.h"),
    "ggml_tensor_overhead": (c_size_t, [], "ggml.h"),
    "ggml_validate_row_data": (c_bool, [c_int, c_void_p, c_size_t], "ggml.h"),
    "ggml_init": (c_void_p, [ggml_init_params], "ggml.h"),
    "ggml_reset": (None, [c_void_p], "ggml.h"),
    "ggml_free": (None, [c_void_p], "ggml.h"),
    "ggml_used_mem": (c_size_t, [c_void_p], "ggml.h"),
    "ggml_get_no_alloc": (c_bool, [c_void_p], "ggml.h"),
    "ggml_set_no_alloc": (None, [c_void_p, c_bool], "ggml.h"),
    "ggml_get_mem_size": (c_size_t, [c_void_p], "ggml.h"),
    "ggml_new_tensor": (c_void_p, [c_void_p, c_int, c_int, c_void_p], "ggml.h"),
    "ggml_new_tensor_1d": (c_void_p, [c_void_p, c_int, c_int64], "ggml.h"),
    "ggml_new_tensor_2d": (c_void_p, [c_void_p, c_int, c_int64, c_int64], "ggml.h"),
    "ggml_new_tensor_3d": (c_void_p, [c_void_p, c_int, c_int64, c_int64, c_int64], "ggml.h"),
    "ggml_new_tensor_4d": (c_void_p, [c_void_p, c_int, c_int64, c_int64, c_int64, c_int64], "ggml.h"),
    "ggml_dup_tensor": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_view_tensor": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_get_first_tensor": (c_void_p, [c_void_p], "ggml.h"),
    "ggml_get_next_tensor": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_get_tensor": (c_void_p, [c_void_p, c_char_p], "ggml.h"),
    "ggml_get_data": (c_void_p, [c_void_p], "ggml.h"),
    "ggml_get_name": (c_char_p, [c_void_p], "ggml.h"),
    "ggml_set_name": (c_void_p, [c_void_p, c_char_p], "ggml.h"),
    "ggml_set_input": (None, [c_void_p], "ggml.h"),
    "ggml_set_output": (None, [c_void_p], "ggml.h"),
    "ggml_dup": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_add": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_add_id": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_sub": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_mul": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_div": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_sqr": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_sqrt": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_log": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_sum": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_sum_rows": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_mean": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_argmax": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_repeat": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_repeat_4d": (c_void_p, [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64], "ggml.h"),
    "ggml_concat": (c_void_p, [c_void_p, c_void_p, c_void_p, c_int], "ggml.h"),
    "ggml_neg": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_exp": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_tanh": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_sigmoid": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_step": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_abs": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_cumsum": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_custom_4d": (c_void_p, [c_void_p, c_int, c_int64, c_int64, c_int64, c_int64, c_void_p, c_int, c_void_p, c_int, c_void_p], "ggml.h"),
    "ggml_silu": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_gelu": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_gelu_erf": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_relu": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_softplus": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_swiglu_split": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_geglu_split": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_geglu_erf_split": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_norm": (c_void_p, [c_void_p, c_void_p, c_float], "ggml.h"),
    "ggml_rms_norm": (c_void_p, [c_void_p, c_void_p, c_float], "ggml.h"),
    "ggml_l2_norm": (c_void_p, [c_void_p, c_void_p, c_float], "ggml.h"),
    "ggml_mul_mat": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_mul_mat_id": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_prec_set_acc": (c_bool, [c_void_p, c_int], "ggml.h"),
    "ggml_prec_set_src": (c_bool, [c_void_p, c_int, c_int], "ggml.h"),
    "ggml_prec_get_acc": (c_int, [c_void_p], "ggml.h"),
    "ggml_scale": (c_void_p, [c_void_p, c_void_p, c_float], "ggml.h"),
    "ggml_scale_bias": (c_void_p, [c_void_p, c_void_p, c_float, c_float], "ggml.h"),
    "ggml_clamp": (c_void_p, [c_void_p, c_void_p, c_float, c_float], "ggml.h"),
    "ggml_cpy": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_cast": (c_void_p, [c_void_p, c_void_p, c_int], "ggml.h"),
    "ggml_cont": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_reshape": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_reshape_1d": (c_void_p, [c_void_p, c_void_p, c_int64], "ggml.h"),
    "ggml_reshape_2d": (c_void_p, [c_void_p, c_void_p, c_int64, c_int64], "ggml.h"),
    "ggml_reshape_3d": (c_void_p, [c_void_p, c_void_p, c_int64, c_int64, c_int64], "ggml.h"),
    "ggml_reshape_4d": (c_void_p, [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64], "ggml.h"),
    "ggml_view_1d": (c_void_p, [c_void_p, c_void_p, c_int64, c_size_t], "ggml.h"),
    "ggml_view_2d": (c_void_p, [c_void_p, c_void_p, c_int64, c_int64, c_size_t, c_size_t], "ggml.h"),
    "ggml_view_3d": (c_void_p, [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_size_t, c_size_t, c_size_t], "ggml.h"),
    "ggml_view_4d": (c_void_p, [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64, c_size_t, c_size_t, c_size_t, c_size_t], "ggml.h"),
    "ggml_permute": (c_void_p, [c_void_p, c_void_p, c_int, c_int, c_int, c_int], "ggml.h"),
    "ggml_transpose": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_get_rows": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_set_rows": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_soft_max": (c_void_p, [c_void_p, c_void_p], "ggml.h"),
    "ggml_soft_max_ext": (c_void_p, [c_void_p, c_void_p, c_void_p, c_float, c_float], "ggml.h"),
    "ggml_soft_max_add_sinks": (None, [c_void_p, c_void_p], "ggml.h"),
    "ggml_rope_ext": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, c_float, c_float, c_float, c_float, c_float, c_float], "ggml.h"),
    "ggml_rope_multi": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_void_p, c_int, c_int, c_float, c_float, c_float, c_float, c_float, c_float], "ggml.h"),
    "ggml_flash_attn_ext": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_float, c_float, c_float], "ggml.h"),
    "ggml_flash_attn_ext_get_prec": (c_int, [c_void_p], "ggml.h"),
    "ggml_flash_attn_ext_add_sinks": (None, [c_void_p, c_void_p], "ggml.h"),
    "ggml_ssm_conv": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_gated_delta_net_ext": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_bool], "ggml.h"),
    "ggml_dsv4_hc_pre": (c_void_p, [c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_dsv4_hc_pre_gated": (c_void_p, [c_void_p, c_void_p, c_void_p, c_float], "ggml.h"),
    "ggml_dsv4_hc_post": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_dsv4_hc_comb": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_float, c_int32], "ggml.h"),
    "ggml_lightning_indexer": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_top_k_mask": (c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p], "ggml.h"),
    "ggml_swiglu_clamp": (c_void_p, [c_void_p, c_void_p, c_void_p, c_float], "ggml.h"),
    "ggml_argsort": (c_void_p, [c_void_p, c_void_p, c_int], "ggml.h"),
    "ggml_top_k": (c_void_p, [c_void_p, c_void_p, c_int], "ggml.h"),
    "ggml_arange": (c_void_p, [c_void_p, c_float, c_float, c_float], "ggml.h"),
    "ggml_new_graph": (c_void_p, [c_void_p], "ggml.h"),
    "ggml_new_graph_custom": (c_void_p, [c_void_p, c_size_t, c_bool], "ggml.h"),
    "ggml_graph_overhead": (c_size_t, [], "ggml.h"),
    "ggml_graph_overhead_custom": (c_size_t, [c_size_t, c_bool], "ggml.h"),
    "ggml_graph_clear": (None, [c_void_p], "ggml.h"),
    "ggml_graph_reset": (None, [c_void_p], "ggml.h"),
    "ggml_graph_size": (c_int, [c_void_p], "ggml.h"),
    "ggml_graph_node": (c_void_p, [c_void_p, c_int], "ggml.h"),
    "ggml_graph_n_nodes": (c_int, [c_void_p], "ggml.h"),
    "ggml_graph_add_node": (None, [c_void_p, c_void_p], "ggml.h"),
    "ggml_build_forward_expand": (None, [c_void_p, c_void_p], "ggml.h"),
    "ggml_graph_get_tensor": (c_void_p, [c_void_p, c_char_p], "ggml.h"),
    "ggml_log_set": (None, [c_void_p, c_void_p], "ggml.h"),
    "ggml_get_type_traits": (c_void_p, [c_int], "ggml.h"),
    "ggml_quantize_chunk": (c_size_t, [c_int, c_void_p, c_void_p, c_int64, c_int64, c_int64, c_void_p], "ggml.h"),
    "ggml_quantize_requires_imatrix": (c_bool, [c_int], "ggml.h"),
    "ggml_fp16_to_fp32_row": (None, [c_void_p, c_void_p, c_int64], "ggml.h"),
    "ggml_fp32_to_fp16_row": (None, [c_void_p, c_void_p, c_int64], "ggml.h"),
    "ggml_bf16_to_fp32_row": (None, [c_void_p, c_void_p, c_int64], "ggml.h"),
    "ggml_fp32_to_bf16_row": (None, [c_void_p, c_void_p, c_int64], "ggml.h"),
    "ggml_threadpool_params_default": (ggml_threadpool_params, [c_int], "ggml.h"),
    "ggml_threadpool_params_init": (None, [c_void_p, c_int], "ggml.h"),
    "ggml_backend_buft_name": (c_char_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buft_alloc_buffer": (c_void_p, [c_void_p, c_size_t], "ggml-backend.h"),
    "ggml_backend_buft_get_alignment": (c_size_t, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buft_get_max_size": (c_size_t, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buft_get_alloc_size": (c_size_t, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_buft_is_host": (c_bool, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buft_get_device": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_name": (c_char_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_free": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_get_base": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_get_size": (c_size_t, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_init_tensor": (c_int, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_clear": (None, [c_void_p, c_uint8], "ggml-backend.h"),
    "ggml_backend_buffer_is_host": (c_bool, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_set_usage": (None, [c_void_p, c_int], "ggml-backend.h"),
    "ggml_backend_buffer_get_usage": (c_int, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_get_type": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_buffer_reset": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_name": (c_char_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_free": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_get_default_buffer_type": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_alloc_buffer": (c_void_p, [c_void_p, c_size_t], "ggml-backend.h"),
    "ggml_backend_get_alignment": (c_size_t, [c_void_p], "ggml-backend.h"),
    "ggml_backend_tensor_set_async": (None, [c_void_p, c_void_p, c_void_p, c_size_t, c_size_t], "ggml-backend.h"),
    "ggml_backend_tensor_get_async": (None, [c_void_p, c_void_p, c_void_p, c_size_t, c_size_t], "ggml-backend.h"),
    "ggml_backend_tensor_set": (None, [c_void_p, c_void_p, c_size_t, c_size_t], "ggml-backend.h"),
    "ggml_backend_tensor_get": (None, [c_void_p, c_void_p, c_size_t, c_size_t], "ggml-backend.h"),
    "ggml_backend_tensor_memset": (None, [c_void_p, c_uint8, c_size_t, c_size_t], "ggml-backend.h"),
    "ggml_backend_synchronize": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_graph_compute": (c_int, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_graph_compute_async": (c_int, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_supports_op": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_supports_buft": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_offload_op": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_tensor_copy": (None, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_get_device": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_event_new": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_event_free": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_event_record": (None, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_event_synchronize": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_event_wait": (None, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_name": (c_char_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_description": (c_char_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_memory": (None, [c_void_p, c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_type": (c_int, [c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_get_props": (None, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_backend_reg": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_init": (c_void_p, [c_void_p, c_char_p], "ggml-backend.h"),
    "ggml_backend_dev_buffer_type": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_host_buffer_type": (c_void_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_buffer_from_host_ptr": (c_void_p, [c_void_p, c_void_p, c_size_t, c_size_t], "ggml-backend.h"),
    "ggml_backend_dev_supports_op": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_supports_buft": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_dev_offload_op": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_reg_name": (c_char_p, [c_void_p], "ggml-backend.h"),
    "ggml_backend_reg_dev_count": (c_size_t, [c_void_p], "ggml-backend.h"),
    "ggml_backend_reg_dev_get": (c_void_p, [c_void_p, c_size_t], "ggml-backend.h"),
    "ggml_backend_reg_get_proc_address": (c_void_p, [c_void_p, c_char_p], "ggml-backend.h"),
    "ggml_backend_register": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_reg_count": (c_size_t, [], "ggml-backend.h"),
    "ggml_backend_reg_get": (c_void_p, [c_size_t], "ggml-backend.h"),
    "ggml_backend_reg_by_name": (c_void_p, [c_char_p], "ggml-backend.h"),
    "ggml_backend_dev_count": (c_size_t, [], "ggml-backend.h"),
    "ggml_backend_dev_get": (c_void_p, [c_size_t], "ggml-backend.h"),
    "ggml_backend_dev_by_name": (c_void_p, [c_char_p], "ggml-backend.h"),
    "ggml_backend_dev_by_type": (c_void_p, [c_int], "ggml-backend.h"),
    "ggml_backend_init_by_name": (c_void_p, [c_char_p, c_char_p], "ggml-backend.h"),
    "ggml_backend_init_by_type": (c_void_p, [c_int, c_char_p], "ggml-backend.h"),
    "ggml_backend_load": (c_void_p, [c_char_p], "ggml-backend.h"),
    "ggml_backend_unload": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_new": (c_void_p, [c_void_p, c_void_p, c_int, c_size_t, c_bool, c_bool], "ggml-backend.h"),
    "ggml_backend_sched_free": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_reserve": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_get_n_backends": (c_int, [c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_get_backend": (c_void_p, [c_void_p, c_int], "ggml-backend.h"),
    "ggml_backend_sched_get_n_splits": (c_int, [c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_get_n_copies": (c_int, [c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_get_buffer_size": (c_size_t, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_set_tensor_backend": (None, [c_void_p, c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_get_tensor_backend": (c_void_p, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_alloc_graph": (c_bool, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_graph_compute": (c_int, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_graph_compute_async": (c_int, [c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_synchronize": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_reset": (None, [c_void_p], "ggml-backend.h"),
    "ggml_backend_sched_set_eval_callback": (None, [c_void_p, c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_tensor_alloc": (c_int, [c_void_p, c_void_p, c_void_p], "ggml-backend.h"),
    "ggml_backend_view_init": (c_int, [c_void_p], "ggml-backend.h"),
    "ggml_backend_cpu_buffer_from_ptr": (c_void_p, [c_void_p, c_size_t], "ggml-backend.h"),
    "ggml_backend_cpu_buffer_type": (c_void_p, [], "ggml-backend.h"),
    "ggml_gallocr_new": (c_void_p, [c_void_p], "ggml-alloc.h"),
    "ggml_gallocr_free": (None, [c_void_p], "ggml-alloc.h"),
    "ggml_gallocr_reserve": (c_bool, [c_void_p, c_void_p], "ggml-alloc.h"),
    "ggml_gallocr_alloc_graph": (c_bool, [c_void_p, c_void_p], "ggml-alloc.h"),
    "ggml_gallocr_get_buffer_size": (c_size_t, [c_void_p, c_int], "ggml-alloc.h"),
    "ggml_backend_alloc_ctx_tensors": (c_void_p, [c_void_p, c_void_p], "ggml-alloc.h"),
    "ggml_backend_alloc_ctx_tensors_from_buft": (c_void_p, [c_void_p, c_void_p], "ggml-alloc.h"),
    "ggml_cpu_init": (None, [], "ggml-cpu.h"),
    "ggml_backend_cpu_init": (c_void_p, [], "ggml-cpu.h"),
    "ggml_backend_is_cpu": (c_bool, [c_void_p], "ggml-cpu.h"),
    "ggml_backend_cpu_set_n_threads": (None, [c_void_p, c_int], "ggml-cpu.h"),
    "ggml_backend_cpu_set_threadpool": (None, [c_void_p, c_void_p], "ggml-cpu.h"),
    "ggml_backend_cpu_set_abort_callback": (None, [c_void_p, c_void_p, c_void_p], "ggml-cpu.h"),
    "ggml_backend_cpu_reg": (c_void_p, [], "ggml-cpu.h"),
    "ggml_threadpool_new": (c_void_p, [c_void_p], "ggml-cpu.h"),
    "ggml_threadpool_free": (None, [c_void_p], "ggml-cpu.h"),
    "ggml_threadpool_pause": (None, [c_void_p], "ggml-cpu.h"),
    "ggml_threadpool_resume": (None, [c_void_p], "ggml-cpu.h"),
    "ggml_graph_plan": (ggml_cplan, [c_void_p, c_int, c_void_p], "ggml-cpu.h"),
    "ggml_graph_compute": (c_int, [c_void_p, c_void_p], "ggml-cpu.h"),
    "ggml_get_type_traits_cpu": (c_void_p, [c_int], "ggml-cpu.h"),
    "ggml_cpu_has_neon": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_arm_fma": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_fp16_va": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_dotprod": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_matmul_int8": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_sve": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_sme": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_avx": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_avx2": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_avx512": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_f16c": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_fma": (c_int, [], "ggml-cpu.h"),
    "ggml_cpu_has_bmi2": (c_int, [], "ggml-cpu.h"),
}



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
    return s, {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x64", "amd64": "x64"}.get(m, m)


def _prefixe_ext() -> tuple[str, str]:
    return ("", ".dll") if os.name == "nt" else ("lib", ".so")


def _fichier_bib(dossier: Path, nom: str) -> Path | None:
    """libggml-base.dylib / libggml-base.so(.1) / ggml-base.dll dans `dossier`."""
    s, _ = systeme()
    if s == "windows":
        candidats = [dossier / f"{nom}.dll"]
    elif s == "darwin":
        candidats = [dossier / f"lib{nom}.dylib"] + sorted(dossier.glob(f"lib{nom}.*.dylib"))
    else:
        candidats = [dossier / f"lib{nom}.so"] + sorted(dossier.glob(f"lib{nom}.so.*"))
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
    d = [racine / f"build-{s}-{a}"]
    calcul = os.environ.get("LUMEN_CALCUL", "").strip().lower()
    if calcul.startswith("ggml-") and calcul[5:] in PUCES_GRAPHIQUES:
        d.insert(0, racine / f"build-{s}-{a}-{calcul[5:]}")
    d += [p for p in sorted(racine.glob(f"build-{s}-*")) if p not in d]
    return d


def trouver() -> Path | None:
    return next((d for d in dossiers_candidats() if _fichier_bib(d, "ggml-base") and _fichier_bib(d, "ggml")), None)


def dossier_pour(nom: str) -> Path | None:
    """Le premier dossier candidat qui a ggml-base, ggml ET le module ggml-<nom> (une carte : cuda, vulkan…) ; None
    sinon (charger() prend alors le dossier ordinaire, et le moteur reste sur le processeur)."""
    pre, ext = _prefixe_ext()
    return next((d for d in dossiers_candidats() if _fichier_bib(d, "ggml-base") and _fichier_bib(d, "ggml")
                 and (d / f"{pre}ggml-{nom}{ext}").exists()), None)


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
            raise GgmlIndisponible(f"ggml présent dans {self.dossier} mais pas chargeable : {e}") from e
        self.absentes: list[str] = []
        self.modules: dict[str, ctypes.CDLL] = {}
        self.regs: dict[str, int] = {}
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
        return sorted(self.dossier.glob(f"{pre}ggml-{nom}-*{ext}"))

    def scores(self, nom: str = "cpu") -> dict[str, int]:
        """Score de chaque variante sur cette machine (0 : jeu d'instructions absent), sans rien enregistrer. Chaque
        module est ouvert, interrogé puis refermé, comme le fait ggml (ggml_backend_load_best)."""
        sortie = {}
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
            raise GgmlIndisponible(f"backend {nom} : il calcule sur une puce graphique, à demander avec puce=True "
                                   f"(règle des créneaux, docs/multiplateforme.md § 11)")
        with self.verrou:
            if nom in self.regs:
                return self.regs[nom]
            scores = self.scores(nom)
            choix = max((s, f) for f, s in scores.items()) if scores else (0, "")
            pre, ext = _prefixe_ext()
            if choix[0] > 0:
                chemin = self.dossier / choix[1]
            elif (self.dossier / f"{pre}ggml-{nom}{ext}").exists():
                chemin = self.dossier / f"{pre}ggml-{nom}{ext}"
            else:
                raise GgmlIndisponible(f"aucun module « {nom} » utilisable dans {self.dossier} "
                                       f"(variantes : {scores or 'aucune'})")
            # ouvert d'abord par ctypes, qui cherche ses dépendances dans son dossier (cudart, cuBLAS… à côté de
            # ggml-cuda.dll) ; ggml_backend_load (LoadLibraryW sous Windows, qui ne le fait pas) le retrouve chargé
            try:
                module = ctypes.CDLL(str(chemin))
            except OSError as e:
                raise GgmlIndisponible(f"{chemin.name} pas chargeable : {e}") from e
            reg = self.ggml_backend_load(str(chemin).encode())
            if not reg:
                raise GgmlIndisponible(f"ggml_backend_load a refusé {chemin}")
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


_INSTANCES: dict[str, Ggml] = {}
_VERROU = threading.Lock()


def charger(dossier: str | Path | None = None) -> Ggml:
    if dossier is None:
        trouve = trouver()
        if trouve is None:
            cherches = ", ".join(str(d) for d in dossiers_candidats())
            raise GgmlIndisponible(f"ggml n'est pas compilé pour cette machine (cherché dans {cherches}) : lancer "
                                   f"python outils/compiler_ggml.py, ou donner le dossier par {VARIABLE}")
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
