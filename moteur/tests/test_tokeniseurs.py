# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Les familles de tokeniseurs du lot T1 (llama-bpe, qwen2, qwen35, inkling2, gemma4, bert).

  1. le registre (aucun fichier nécessaire) ;
  2. des vocabulaires miniatures fabriqués ici : partition des jetons spéciaux, fusions, BOS, repli <0xXX>, WordPiece ;
  3. les vrais vocabulaires des modèles d'Ollama (en-têtes GGUF seulement ; ignorés si le fichier est absent) :
     allers-retours exacts sur les 200 textes de outils/reference_jetons.py, jetons spéciaux, chiffres, espaces, BOS ;
  4. la comparaison aux relevés de référence mesures/jetons-*.json (créneau R0), s'il y en a.

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_tokeniseur tests.test_tokeniseurs -v
"""
import importlib.util
import json
import random
import unittest
from pathlib import Path

from lumen_moteur.gguf import ouvrir
from lumen_moteur.tokeniseur import (CONTROLE, NORMAL, OCTET, PRE_DECOUPAGE, REGISTRE, UTILISATEUR, Tokeniseur,
                                     TokeniseurHistorique, _table_octets, classe_pour, pris_en_charge)
from lumen_moteur.tokeniseurs.bert import Bert
from lumen_moteur.tokeniseurs.commun import decouper, fusionner, lire_fusions
from lumen_moteur.tokeniseurs.decoupages import DECOUPAGES
from lumen_moteur.tokeniseurs.gemma4 import Gemma4
from lumen_moteur.tokeniseurs.inkling2 import Inkling2
from lumen_moteur.tokeniseurs.llama_bpe import LlamaBpe
from lumen_moteur.tokeniseurs.qwen2 import Qwen2
from lumen_moteur.tokeniseurs.qwen35 import Qwen35

ICI = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("reference_jetons", ICI / "outils" / "reference_jetons.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)
TEXTES = reference.textes()

# Expressions de llama.cpp, recopiées du llama-server d'Ollama 0.40.18 (build 12651) : garde-fou contre une retouche
LLAMA_CPP = {
    "llama3": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen2": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen35": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "gpt4o": r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}


# ---------- 1. registre

class TestRegistre(unittest.TestCase):
    def test_familles(self):
        for modele, pre, classe in [("gpt2", "qwen35", Qwen35), ("gpt2", "qwen2", Qwen2),
                                    ("gpt2", "deepseek-r1-qwen", Qwen2), ("gpt2", "llama-bpe", LlamaBpe),
                                    ("gpt2", "llama3", LlamaBpe), ("gpt2", "inkling2", Inkling2),
                                    ("gemma4", None, Gemma4), ("bert", None, Bert)]:
            meta = {"tokenizer.ggml.model": modele}
            if pre:
                meta["tokenizer.ggml.pre"] = pre
            self.assertIs(classe_pour(meta), classe, (modele, pre))
            self.assertIsNone(pris_en_charge(meta))

    def test_inconnus(self):
        for meta in [{"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "default"},
                     {"tokenizer.ggml.model": "gpt2"}, {"tokenizer.ggml.model": "llama"}, {}]:
            self.assertIsNotNone(pris_en_charge(meta))
            with self.assertRaises(ValueError):
                Tokeniseur(meta)

    def test_expressions_de_llama_cpp(self):
        self.assertEqual(PRE_DECOUPAGE["qwen35"], LLAMA_CPP["qwen35"])      # qwen35 intact
        self.assertEqual(DECOUPAGES["llama-bpe"], (LLAMA_CPP["llama3"],))
        self.assertEqual(DECOUPAGES["qwen2"], (LLAMA_CPP["qwen2"],))
        self.assertEqual(DECOUPAGES["inkling2"], (LLAMA_CPP["gpt4o"],))
        self.assertEqual(Qwen35.MOTIFS, (LLAMA_CPP["qwen35"],))
        for pre in ("qwen2", "llama-bpe", "inkling2"):                     # le catalogue les voit
            self.assertIn(pre, PRE_DECOUPAGE)
        self.assertEqual(REGISTRE[("gpt2", "qwen35")], "lumen_moteur.tokeniseurs.qwen35:Qwen35")   # exact llama.cpp


# ---------- 2. vocabulaires miniatures

CAR = _table_octets()                                 # octet → caractère GPT-2


def meta_octets(pre: str, fusions: list[str], speciaux: dict[str, int] | None = None, **cles) -> dict:
    """Un vocabulaire BPE par octets : les 256 octets, les fusions (en texte ordinaire), puis les jetons spéciaux."""
    def enc(s):
        return "".join(CAR[o] for o in s.encode("utf-8"))
    jetons = [CAR[o] for o in range(256)]
    lignes = []
    for f in fusions:
        a, b = f.split(" ")
        lignes.append(f"{enc(a)} {enc(b)}")
        if enc(a + b) not in jetons:
            jetons.append(enc(a + b))
    types = [NORMAL] * len(jetons)
    for texte, genre in (speciaux or {}).items():
        jetons.append(texte)
        types.append(genre)
    meta = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre, "tokenizer.ggml.tokens": jetons,
            "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": lignes}
    meta.update(cles)
    return meta


def fusion_naive(symboles: list[str], rangs: dict) -> list[str]:
    parts = list(symboles)
    while len(parts) > 1:
        meilleur, ou = None, -1
        for i in range(len(parts) - 1):
            r = rangs.get((parts[i], parts[i + 1]))
            if r is not None and (meilleur is None or r < meilleur):
                meilleur, ou = r, i
        if meilleur is None:
            break
        parts[ou:ou + 2] = [parts[ou] + parts[ou + 1]]
    return parts


class TestBriques(unittest.TestCase):
    def test_fusions_par_tas_comme_la_methode_naive(self):
        alea = random.Random(7)
        lettres = "abcd"
        for _ in range(300):
            paires = {(alea.choice(lettres) * alea.randint(1, 2), alea.choice(lettres) * alea.randint(1, 2))
                      for _ in range(alea.randint(1, 12))}
            rangs = {p: r for r, p in enumerate(alea.sample(sorted(paires), len(paires)))}
            mot = [alea.choice(lettres) for _ in range(alea.randint(0, 25))]
            self.assertEqual(fusionner(mot, rangs), fusion_naive(mot, rangs), (mot, rangs))

    def test_lire_fusions(self):
        rangs = lire_fusions(["a b", "a b", "ab c", "sans_espace"])
        self.assertEqual(rangs, {("a", "b"): 0, ("ab", "c"): 2})          # la première occurrence garde son rang

    def test_trous_du_decoupage(self):
        import regex
        self.assertEqual(decouper("ab12cd", [regex.compile(r"\d+")]), ["ab", "12", "cd"])
        self.assertEqual(decouper("x--y", [regex.compile(r"[a-z]"), regex.compile(r"-")]), ["x", "-", "-", "y"])


class TestBpeMiniature(unittest.TestCase):
    SPECIAUX = {"<c>": CONTROLE, "<cc>": CONTROLE, "<u>": UTILISATEUR}

    def test_partition_des_speciaux(self):
        tok = Qwen2(meta_octets("qwen2", [], self.SPECIAUX))
        c, cc, u = (tok.ids[s] for s in ("<c>", "<cc>", "<u>"))
        self.assertEqual(tok.encoder("<cc><c>x<u>"), [cc, c, tok.ids["x"], u])
        sans = tok.encoder("<c>x<u>", speciaux=False)                      # <u> reste isolé, <c> devient du texte
        self.assertEqual(sans[-1], u)
        self.assertNotIn(c, sans)
        self.assertEqual(tok.decoder(tok.encoder("a<c>b<u>")), "a<c>b<u>")

    def test_ignore_fusions(self):
        # « abc » est un jeton, mais les fusions ne le refont pas : b+c passe avant a+b
        meta = meta_octets("llama-bpe", ["b c", "a b"])
        meta["tokenizer.ggml.tokens"].append("abc")
        meta["tokenizer.ggml.token_type"].append(NORMAL)
        abc = len(meta["tokenizer.ggml.tokens"]) - 1
        self.assertEqual(LlamaBpe(meta).encoder("abc"), [abc])             # ignore_merges vrai
        meta["tokenizer.ggml.pre"] = "qwen2"
        q = Qwen2(meta)
        self.assertEqual(q.encoder("abc"), [q.ids["a"], q.ids["bc"]])       # toutes les fusions

    def test_chiffres_selon_la_famille(self):
        fusions = ["1 2", "12 3", "4 5", "45 6", "7 8"]
        l = LlamaBpe(meta_octets("llama-bpe", fusions))
        self.assertEqual([l.decoder([i]) for i in l.encoder("12345678")], ["123", "456", "78"])
        q = Qwen2(meta_octets("qwen2", fusions))
        self.assertEqual([q.decoder([i]) for i in q.encoder("1234")], ["1", "2", "3", "4"])

    def test_bos(self):
        l = LlamaBpe(meta_octets("llama-bpe", [], {"<bos>": CONTROLE}, **{"tokenizer.ggml.bos_token_id": 256}))
        self.assertEqual(l.encoder_prompt("a"), [256, l.ids["a"]])         # add_bos vrai par défaut pour llama3
        l2 = LlamaBpe(meta_octets("llama-bpe", [], {"<bos>": CONTROLE}, **{"tokenizer.ggml.bos_token_id": 256,
                                                                             "tokenizer.ggml.add_bos_token": False}))
        self.assertEqual(l2.encoder_prompt("a"), [l2.ids["a"]])
        i = Inkling2(meta_octets("inkling2", [], {"<bos>": CONTROLE}, **{"tokenizer.ggml.add_bos_token": True}))
        self.assertEqual(i.encoder_prompt("a"), [i.ids["a"]])              # special_bos_id = -1 chez llama.cpp
        l3 = LlamaBpe(meta_octets("llama-bpe", []))
        self.assertEqual(l3.encoder_prompt("a"), [11, l3.ids["a"]])        # sans clé : le 11 de llama.cpp
        q = Qwen2(meta_octets("qwen2", [], {"<bos>": CONTROLE}, **{"tokenizer.ggml.bos_token_id": 256}))
        self.assertEqual(q.encoder_prompt("a"), [q.ids["a"]])

    def test_casse_ascii_de_gpt4o(self):
        t = Inkling2(meta_octets("inkling2", []))
        morceaux = decouper("HelloWorld ÇÃO it's", t._motifs)
        self.assertEqual(morceaux, ["Hello", "World", " ÇÃ", "O", " it's"])

    def test_fins_de_generation_ecrites_normales(self):
        # </s> de type normal (Qwen2.5) : llama.cpp le range dans les fins de génération et l'isole quand même
        tok = Qwen2(meta_octets("qwen2", [], {"</s>": NORMAL}))
        fin = tok.ids["</s>"]
        self.assertEqual(tok.encoder("a</s>b"), [tok.ids["a"], fin, tok.ids["b"]])
        self.assertIn("</s>", tok.speciaux)
        self.assertNotIn(fin, tok.encoder("a</s>b", speciaux=False))     # contrôle : texte sans les spéciaux
        # … sauf si <|tool_response> est aussi au vocabulaire (Gemma 4) : </s> redevient normal
        tok = Qwen2(meta_octets("qwen2", [], {"</s>": NORMAL, "<|tool_response>": UTILISATEUR}))
        self.assertNotIn(tok.ids["</s>"], tok.encoder("a</s>b"))

    def test_fim_selon_l_en_tete(self):
        # <|fim_prefix|> « utilisateur » devient contrôle si l'en-tête ne donne pas fim_pre_token_id
        tok = Qwen2(meta_octets("qwen2", [], {"<|fim_prefix|>": UTILISATEUR}))
        fim = tok.ids["<|fim_prefix|>"]
        self.assertEqual(tok.encoder("<|fim_prefix|>"), [fim])
        self.assertNotIn(fim, tok.encoder("<|fim_prefix|>", speciaux=False))
        tok = Qwen2(meta_octets("qwen2", [], {"<|fim_prefix|>": UTILISATEUR},
                                **{"tokenizer.ggml.fim_pre_token_id": 256}))
        self.assertEqual(tok.encoder("<|fim_prefix|>", speciaux=False), [fim])


def meta_gemma(jetons_normaux: list[str], fusions: list[str], **cles) -> dict:
    jetons = ["<pad>", "<eos>", "<bos>", "<|turn>", "<|tool_call>"]
    types = [CONTROLE, CONTROLE, CONTROLE, CONTROLE, UTILISATEUR]
    for o in range(256):
        jetons.append(f"<0x{o:02X}>")
        types.append(OCTET)
    for j in jetons_normaux:
        jetons.append(j)
        types.append(NORMAL)
    meta = {"tokenizer.ggml.model": "gemma4", "tokenizer.ggml.tokens": jetons, "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.merges": fusions, "tokenizer.ggml.scores": [0.0] * len(jetons),
            "tokenizer.ggml.bos_token_id": 2, "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.add_bos_token": False, "tokenizer.ggml.add_space_prefix": False}
    meta.update(cles)
    return meta


class TestGemma4Miniature(unittest.TestCase):
    def setUp(self):
        normaux = ["a", "b", "▁", "\n", "\n\n", "▁a", "ab", "▁ab", "x"]
        self.tok = Gemma4(meta_gemma(normaux, ["▁ a", "a b", "▁a b", "\n \n"]))

    def test_metaespace_et_fusions(self):
        t = self.tok
        self.assertEqual(t.encoder("ab ab"), [t.ids["ab"], t.ids["▁ab"]])
        self.assertEqual(t.encoder(" a"), [t.ids["▁a"]])                    # pas de ▁ ajouté devant
        self.assertEqual(t.decoder(t.encoder("ab ab a")), "ab ab a")

    def test_repli_octets(self):
        t = self.tok
        ids = t.encoder("é")                                               # absent : <0xC3><0xA9>
        self.assertEqual([t.jetons[i] for i in ids], ["<0xC3>", "<0xA9>"])
        self.assertEqual(t.decoder(t.encoder("aé😀b")), "aé😀b")

    def test_retours_a_la_ligne(self):
        t = self.tok
        self.assertEqual(t.encoder("\n\n"), [t.ids["\n\n"]])
        self.assertEqual(t.encoder("a\n\n\nb"), [t.ids["a"], t.ids["\n\n"], t.ids["\n"], t.ids["b"]])

    def test_speciaux_et_bos(self):
        t = self.tok
        self.assertEqual(t.encoder("<|turn>x<|tool_call>"), [3, t.ids["x"], 4])
        self.assertEqual(t.encoder_prompt("x"), [2, t.ids["x"]])           # add_bos forcé, malgré l'en-tête
        self.assertEqual(t.encoder("<|turn>", speciaux=False)[0], t.ids["<0x3C>"])

    def test_prefixe_first(self):
        t = Gemma4(meta_gemma(["a", "▁", "▁a"], ["▁ a"], **{"tokenizer.ggml.metaspace.prepend_scheme": "first"}))
        self.assertEqual(t.encoder("a"), [t.ids["▁a"]])
        self.assertEqual(t.encoder("<|turn>a"), [3, t.ids["a"]])           # seulement si le texte vient en premier


def meta_bert(normaux: list[str]) -> dict:
    jetons = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + normaux
    types = [CONTROLE] * 5 + [NORMAL] * len(normaux)
    return {"tokenizer.ggml.model": "bert", "tokenizer.ggml.tokens": jetons, "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.bos_token_id": 2, "tokenizer.ggml.eos_token_id": 3, "tokenizer.ggml.cls_token_id": 2,
            "tokenizer.ggml.seperator_token_id": 3, "tokenizer.ggml.unknown_token_id": 1,
            "tokenizer.ggml.padding_token_id": 0}


class TestBertMiniature(unittest.TestCase):
    def setUp(self):
        self.tok = Bert(meta_bert(["▁hello", "▁world", "s", "▁cafe", "▁,", "▁!", "▁中", "▁文", "▁un", "known"]))

    def test_mots(self):
        self.assertEqual(self.tok.mots("Hello, WORLDS!  Café​中文\x00"),
                         ["hello", ",", "worlds", "!", "cafe", "中", "文"])
        self.assertEqual(self.tok.mots("été"), ["ete"])           # marques retirées

    def test_wordpiece(self):
        t = self.tok
        self.assertEqual(t.encoder("Hello worlds!"), [t.ids[j] for j in ("▁hello", "▁world", "s", "▁!")])
        self.assertEqual(t.encoder("hello zzz unknown"), [t.ids["▁hello"], 1, t.ids["▁un"], t.ids["known"]])
        self.assertEqual(t.encoder_prompt("hello"), [2, t.ids["▁hello"], 3])
        self.assertEqual(t.encoder("[CLS]hello[SEP]"), [2, t.ids["▁hello"], 3])
        self.assertEqual(t.decoder(t.encoder("Hello, café")), " hello , cafe")


# ---------- 3. vrais vocabulaires (en-têtes des GGUF d'Ollama)

BLOBS = Path.home() / ".ollama" / "models" / "blobs"
# famille → (nom Ollama, début du condensat SHA-256 du GGUF), relevés le 2026-11-26 (docs/multiplateforme.md § 8)
VRAIS = {
    "llama-bpe": ("BaronLLM Q6_K", "a83740b3417d"),
    "qwen2": ("huihui_ai/qwen2.5-coder-abliterate:7b", "3f77a775700b"),
    "qwen2-wrn": ("WhiteRabbitNeo 2.5 Qwen 2.5 Coder 7B, mon-ia", "9edfe9f5aaef"),
    "qwen35-27b": ("Huihui Qwen3.8 27B", "ebbc66b45cf3"),
    "qwen35-9b": ("Qwen3.8 9B Distill", "49d470957ceb"),
    "inkling2": ("inkling-2-mini-uncensored:q4_k", "36e99f1f56ca"),
    "gemma4-12b": ("Gemma4 12B", "59656d7494d6"),
    "gemma4-26b": ("Gemma4 26B A4B", "3c13133469e4"),
    "bert": ("nomic-embed-text", "970aa74c0a90"),
}
_cache: dict[str, Tokeniseur] = {}


def vrai(famille: str) -> Tokeniseur:
    if famille not in _cache:
        fichiers = sorted(BLOBS.glob(f"sha256-{VRAIS[famille][1]}*"))
        if not fichiers:
            raise unittest.SkipTest(f"{VRAIS[famille][0]} absent de cette machine")
        g = ouvrir(fichiers[0])
        try:
            _cache[famille] = Tokeniseur(g.meta)
        finally:
            g.fermer()
    return _cache[famille]


def morceaux(tok: Tokeniseur, texte: str) -> list[str]:
    return [tok.octets([i]).decode("utf-8", errors="replace") for i in tok.encoder(texte)]


class TestVraisVocabulaires(unittest.TestCase):
    CLASSES = {"llama-bpe": LlamaBpe, "qwen2": Qwen2, "qwen2-wrn": Qwen2, "qwen35-27b": Qwen35,
               "qwen35-9b": Qwen35, "inkling2": Inkling2, "gemma4-12b": Gemma4, "gemma4-26b": Gemma4,
               "bert": Bert}

    def test_famille_choisie_par_le_registre(self):
        for famille, classe in self.CLASSES.items():
            with self.subTest(famille):
                self.assertIs(type(vrai(famille)), classe)

    def test_allers_retours_exacts(self):
        for famille in self.CLASSES:
            if famille == "bert":
                continue
            with self.subTest(famille):
                tok = vrai(famille)
                for texte in TEXTES:
                    if famille.startswith("gemma4") and "▁" in texte:  # ▁ et espace s'écrivent pareil chez Gemma
                        continue
                    self.assertEqual(tok.decoder(tok.encoder(texte)), texte, texte[:60])

    def test_allers_retours_wordpiece(self):
        tok = vrai("bert")
        for texte in TEXTES:
            ids = tok.encoder(texte)
            if tok.inconnu in ids:
                continue
            self.assertEqual(tok.decoder(ids), "".join(" " + m for m in tok.mots(texte)), texte[:60])

    def test_jetons_speciaux(self):
        for famille, texte, attendu in [
            ("llama-bpe", "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nSalut<|eot_id|>",
             {0: 128000, 1: 128006, 3: 128007, -1: 128009}),
            ("qwen2", "<|im_start|>user\nSalut<|im_end|>", {0: 151644, -1: 151645}),
            ("qwen2-wrn", "<|im_start|>user\nSalut<|im_end|>", {0: 151644, -1: 151645}),
            ("qwen35-27b", "<|im_start|>user\nSalut<|im_end|>", {0: 248045, -1: 248046}),
            ("inkling2", "<|message_user|>Salut<|end_message|>", {0: 200000, -1: 200010}),
            ("gemma4-12b", "<bos><|turn>user\nSalut<turn|>", {0: 2}),
            ("bert", "[CLS] bonjour [SEP]", {0: 101, -1: 102}),
        ]:
            with self.subTest(famille):
                tok = vrai(famille)
                ids = tok.encoder(texte)
                for k, i in attendu.items():
                    self.assertEqual(ids[k], i)
                for s, i in tok.speciaux.items():                       # chaque spécial du texte = un seul jeton
                    if s in texte:
                        self.assertIn(i, ids)
                if famille.startswith("gemma4"):
                    self.assertEqual(ids[1], tok.ids["<|turn>"])
                    self.assertEqual(ids[-1], tok.ids["<turn|>"])

    def test_chiffres(self):
        for famille, paquets in [("llama-bpe", ["123", "456", "789", "0"]), ("inkling2", ["123", "456", "789", "0"]),
                                 ("qwen2", list("1234567890")), ("qwen35-27b", list("1234567890")),
                                 ("gemma4-12b", list("1234567890"))]:
            with self.subTest(famille):
                self.assertEqual(morceaux(vrai(famille), "1234567890"), paquets)

    def test_espaces(self):
        for famille in ("llama-bpe", "qwen2", "qwen35-27b", "inkling2"):
            with self.subTest(famille):
                m = morceaux(vrai(famille), "a     b")                    # \s+(?!\S) puis « ▁b »
                self.assertEqual(m[-1], " b")
                self.assertEqual("".join(m), "a     b")
        g = vrai("gemma4-12b")
        for texte in TEXTES:                                             # aucun jeton ne mêle \n et autre chose
            for p in morceaux(g, texte):
                self.assertTrue("\n" not in p or set(p) == {"\n"}, (texte[:40], p))

    def test_bos_selon_la_famille(self):
        for famille, debut in [("llama-bpe", 128000), ("gemma4-12b", 2), ("gemma4-26b", 2), ("bert", 101)]:
            with self.subTest(famille):
                tok = vrai(famille)
                self.assertEqual(tok.encoder_prompt("Salut")[0], debut)
        self.assertEqual(vrai("bert").encoder_prompt("Salut")[-1], 102)
        for famille in ("qwen2", "qwen2-wrn", "qwen35-27b", "qwen35-9b", "inkling2"):
            with self.subTest(famille):
                tok = vrai(famille)
                self.assertEqual(tok.encoder_prompt("Salut"), tok.encoder("Salut"))

    def test_qwen35_memes_donnees_que_flash_next(self):
        try:
            from test_gguf import MODELE
        except ImportError:
            from tests.test_gguf import MODELE
        if not MODELE.exists():
            self.skipTest("Flash-Next absent")
        g = ouvrir(MODELE)
        ref = Tokeniseur(g.meta)
        g.fermer()
        for famille in ("qwen35-27b", "qwen35-9b"):
            with self.subTest(famille):
                tok = vrai(famille)
                self.assertEqual(tok.jetons, ref.jetons)
                self.assertEqual(tok.rangs, ref.rangs)
                self.assertEqual(tok.speciaux, ref.speciaux)
                for texte in TEXTES:
                    self.assertEqual(tok.encoder(texte), ref.encoder(texte))

    def test_qwen35_historique_garde_l_ancien_raccourci(self):
        tok = vrai("qwen35-27b")
        g = ouvrir(sorted(BLOBS.glob(f"sha256-{VRAIS['qwen35-27b'][1]}*"))[0])
        ancien = TokeniseurHistorique(g.meta)
        g.fermer()
        self.assertIs(type(ancien), TokeniseurHistorique)
        self.assertEqual([ancien.decoder([i]) for i in ancien.encoder("俱乐部")], ["俱乐部"])   # 1 jeton (raccourci)
        self.assertEqual([tok.decoder([i]) for i in tok.encoder("俱乐部")], ["俱", "乐", "部"])  # llama.cpp, Ollama

    def test_s_de_fin_selon_le_vocabulaire(self):
        for famille in ("qwen2", "qwen2-wrn"):                         # </s> « normal », isolé comme chez llama.cpp
            with self.subTest(famille):
                tok = vrai(famille)
                self.assertEqual(tok.encoder(" </s>"), [tok.ids["Ġ"], 128247])
        g = vrai("gemma4-12b")                                          # <|tool_response> présent : </s> normal
        self.assertNotIn(g.ids["</s>"], g.encoder("a </s> b"))


# ---------- 4. relevés de référence (créneau R0)

class TestReference(unittest.TestCase):
    def test_comparaison_detecte_un_ecart(self):
        tok = Qwen2(meta_octets("qwen2", ["a b"]))
        bons = [{"texte": "ab", "ids": tok.encoder("ab"), "ids_prompt": tok.encoder_prompt("ab")}]
        self.assertEqual(reference.comparer_entrees(tok, bons)["identiques"], 1)
        faux = [{"texte": "ab", "ids": [tok.ids["a"], tok.ids["b"]]}, {"texte": "ab", "prompt_eval_count": 9}]
        self.assertEqual(reference.comparer_entrees(tok, faux)["identiques"], 0)

    def test_corpus(self):
        self.assertEqual(len(TEXTES), 200)
        self.assertEqual(len(set(TEXTES)), 200)

    def test_releves_r0(self):
        fichiers = sorted((ICI / "mesures").glob("jetons-*.json"))
        if not fichiers:
            self.skipTest("aucun relevé mesures/jetons-*.json (à faire pendant R0 : outils/reference_jetons.py)")
        for f in fichiers:
            d = json.loads(f.read_text(encoding="utf-8"))
            if not Path(d["gguf"]).exists():
                continue
            with self.subTest(f.name):
                g = ouvrir(d["gguf"])
                tok = Tokeniseur(g.meta)
                g.fermer()
                bilan = reference.comparer_entrees(tok, d["textes"])
                self.assertEqual(bilan["identiques"], bilan["total"], bilan["ecarts"][:3])


if __name__ == "__main__":
    unittest.main()
