# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Expressions de pré-découpage des BPE par octets, par valeur de tokenizer.ggml.pre.

Ce sont, caractère pour caractère, celles de llama.cpp (llama-vocab.cpp, constructeur llm_tokenizer_bpe), relevées
dans le llama-server d'Ollama 0.40.18. Une famille peut en avoir plusieurs : elles s'appliquent alors à la suite,
chacune redécoupant les morceaux de la précédente (unicode_regex_split).

Module de données pur : il n'importe rien du moteur, pour que tokeniseur.py puisse l'importer sans boucle.
"""
from __future__ import annotations

# Contractions anglaises : la forme « (?i:'s|'t|…) » des tokenizer.json, réécrite sans (?i:) comme dans llama.cpp
_CONTRACTIONS = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"

# Llama 3 (tiktoken cl100k) : chiffres par paquets de 3. llama.cpp le traite par un découpeur écrit à la main
# (unicode_regex_split_custom_llama3) qui suit exactement cette expression.
LLAMA3 = (
    _CONTRACTIONS
    + r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Qwen2 / Qwen2.5 : un chiffre par morceau ; les lettres n'emportent pas leurs marques (\p{M})
QWEN2 = (
    _CONTRACTIONS
    + r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# GPT-4o (o200k), forme de llama.cpp : la casse n'est testée que sur l'ASCII (a-z, A-Z), toute autre lettre passe des
# deux côtés. llama.cpp l'utilise pour gpt-4o, llama4, kanana2, talkie… et inkling2.
GPT4O = (
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Qwen3.5 / Qwen3.8 : les lettres emportent leurs marques. Identique à PRE_DECOUPAGE["qwen35"] de tokeniseur.py.
QWEN35 = (
    _CONTRACTIONS
    + r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# --- lot A7 (phi3, gpt-oss, mistral3, deepseek2) : mêmes règles, relevées dans le même binaire.

# Mistral « tekken » (Mistral Nemo, Small 3.x, Magistral, Devstral) : l'expression de tekken.json sous la forme de
# llama.cpp (casse testée sur l'ASCII seulement, comme GPT4O), sans contractions, un chiffre par morceau.
TEKKEN = (
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+"
    r"|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# DeepSeek LLM, V2, V2.5, Coder-V2 (« deepseek-llm ») : six expressions à la suite, celles du tokenizer.json de
# DeepSeek. Les cinq premières n'ont aucune catégorie \p{…} : llama.cpp les passe à std::wregex (tokeniseurs/
# deepseek.py en tient compte). Écrites en échappements ASCII, pour qu'aucun caractère ne change en route (le K de
# Kelvin, l'Ω de l'ohm…) ; « [\r\n] » contient de vrais CR et LF, comme dans le binaire.
DEEPSEEK_LLM = (
    "[\r\n]",
    "\\s?[A-Za-z\xb5\xc0-\xd6\xd8-\xf6\xf8-\u01ba\u01bc-\u01bf\u01c4-\u0293\u0295-\u02af\u0370-\u0373\u0376\u0377"
    "\u037b-\u037d\u037f\u0386\u0388-\u038a\u038c\u038e-\u03a1\u03a3-\u03f5\u03f7-\u0481\u048a-\u052f\u0531-\u0556"
    "\u10a0-\u10c5\u13a0-\u13f5\u13f8-\u13fd\u1c90-\u1cba\u1cbd-\u1cbf\u1d00-\u1d2b\u1d6b-\u1d77\u1d79-\u1d9a"
    "\u1e00-\u1f15\u1f18-\u1f1d\u1f20-\u1f45\u1f48-\u1f4d\u1f50-\u1f57\u1f59\u1f5b\u1f5d\u1f5f-\u1f7d\u1f80-\u1fb4"
    "\u1fb6-\u1fbc\u1fbe\u1fc2-\u1fc4\u1fc6-\u1fcc\u1fd0-\u1fd3\u1fd6-\u1fdb\u1fe0-\u1fec\u1ff2-\u1ff4\u1ff6-\u1ffc"
    "\u2102\u2107\u210a-\u2113\u2115\u2119-\u211d\u2124\u2126\u2128\u212a-\u212d\u212f-\u2134\u2139\u213c-\u213f"
    "\u2145-\u2149\u214e\u2183\u2184\u2c00-\u2c7b\u2c7e-\u2ce4\u2ceb-\u2cee\u2cf2\u2cf3\ua640-\ua66d\ua680-\ua69b"
    "\ua722-\ua76f\ua771-\ua787\ua78b-\ua78e\uab70-\uabbf\ufb00-\ufb06\ufb13-\ufb17\uff21-\uff3a\uff41-\uff5a"
    "\U00010400-\U0001044f\U000104b0-\U000104d3\U000104d8-\U000104fb\U00010c80-\U00010cb2\U00010cc0-\U00010cf2"
    "\U000118a0-\U000118df\U0001e900-\U0001e943]+",
    "\\s?[!-/:-~\uff01-\uff0f\uff1a-\uff5e\u2018-\u201f\u3000-\u3002]+",
    "\\s+$",
    "[\u4e00-\u9fa5\u0800-\u4e00\uac00-\ud7ff]+",
    "\\p{N}+",
)

# DeepSeek V3, R1 et leurs dérivés (« deepseek-v3 ») : chiffres par trois, idéogrammes et kana, puis l'expression
# générale (ses \r\n sont de vrais CR et LF, comme dans le binaire).
DEEPSEEK_V3 = (
    "\\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
    "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
)

# tokenizer.ggml.pre → expressions appliquées à la suite. Noms repris de llama.cpp (même bloc, mêmes drapeaux).
DECOUPAGES: dict[str, tuple[str, ...]] = {
    "llama-bpe": (LLAMA3,),
    "llama3": (LLAMA3,),
    "llama-v3": (LLAMA3,),
    "qwen2": (QWEN2,),
    "deepseek-r1-qwen": (QWEN2,),
    "inkling2": (GPT4O,),
    "tekken": (TEKKEN,),                    # Mistral Small 3.x, Magistral
    "gpt-4o": (GPT4O,),                     # gpt-oss (o200k_harmony), Phi-4-mini
    "dbrx": (LLAMA3,),                      # Phi-4 14B (cl100k), DBRX : l'expression de Llama 3, sans ses drapeaux
    "deepseek-llm": DEEPSEEK_LLM,           # DeepSeek V2, V2.5
    "deepseek-v3": DEEPSEEK_V3,             # DeepSeek V3, R1
    "joyai-llm": DEEPSEEK_V3,               # DeepSeek V4, V4.1 (nom que leur donne le convertisseur de llama.cpp)
}
