# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot A7 (docs/multiplateforme.md § 8) : les tokeniseurs de phi3, gpt-oss, mistral3 et deepseek2, sans aucun vrai modèle.

  1. registre : chaque (tokenizer.ggml.model, tokenizer.ggml.pre) des quatre familles reçoit sa classe ;
  2. expressions de pré-découpage : celles du llama-server d'Ollama 0.40.18, caractère pour caractère (empreintes, et
     le binaire lui-même s'il est sur la machine) ;
  3. SentencePiece (« llama ») sur un petit vocabulaire à scores fait ici : fusions par score, espace en tête après
     chaque jeton spécial, repli <0xXX>, BOS, règle RSTRIP de Phi-3 ; et le vocabulaire gemma3 de la fabrique ;
  4. BPE par octets (tekken, gpt-4o, dbrx, deepseek-llm, deepseek-v3) : découpages propres à chaque famille,
     drapeaux (ignore_merges, BOS), règles harmony de gpt-oss, allers-retours sur les vocabulaires de la fabrique.

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_tokeniseurs_a7 -v
"""
import hashlib
import random
import sys
import unittest
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))

import fabrique as F  # noqa: E402
from lumen_moteur.tokeniseur import (CONTROLE, INCONNU, NORMAL, OCTET, UTILISATEUR, Tokeniseur,  # noqa: E402
                                     _table_octets, classe_pour, pris_en_charge)
from lumen_moteur.tokeniseurs.commun import A_CONTROLE, A_UTILISATEUR, decouper  # noqa: E402
from lumen_moteur.tokeniseurs.dbrx import Dbrx  # noqa: E402
from lumen_moteur.tokeniseurs.decoupages import DECOUPAGES, GPT4O, LLAMA3  # noqa: E402
from lumen_moteur.tokeniseurs.deepseek import DeepseekLlm, DeepseekV3, decouper_comme_llama_cpp  # noqa: E402
from lumen_moteur.tokeniseurs.gpt4o import Gpt4o  # noqa: E402
from lumen_moteur.tokeniseurs.spm import Spm  # noqa: E402
from lumen_moteur.tokeniseurs.tekken import Tekken  # noqa: E402

LLAMA_SERVER = Path("/opt/homebrew/Cellar/ollama/0.40.18/libexec/lib/ollama/llama-server")

# Tekken, recopiée du binaire. Les expressions de DeepSeek (longues plages Unicode) sont vérifiées par empreinte :
# SHA-256 (16 premiers chiffres) de chaque chaîne telle qu'elle est dans le binaire, calculé sur le binaire lui-même.
TEKKEN = (r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}"
          r"\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
EMPREINTES = {
    "tekken": ("a5b9b3e5145cc001",),
    "deepseek-llm": ("5cada29124805d8e", "38fd0b5eb7e66ecf", "ae6bc1cffa8363b9", "16f72e393af534b9",
                     "a9e31f463e1bd653", "c2254b6cf31ca134"),
    "deepseek-v3": ("37eeaf14e325fd50", "b17444129c80d563", "c903ee638e48e525"),
}
CAR = _table_octets()


def empreinte(motif: str) -> str:
    return hashlib.sha256(motif.encode("utf-8")).hexdigest()[:16]


# ---------- 1. registre

class TestRegistre(unittest.TestCase):
    def test_familles_a7(self):
        for modele, pre, classe in [("gpt2", "tekken", Tekken), ("gpt2", "gpt-4o", Gpt4o), ("gpt2", "dbrx", Dbrx),
                                    ("gpt2", "deepseek-llm", DeepseekLlm), ("gpt2", "deepseek-v3", DeepseekV3),
                                    ("llama", "default", Spm)]:
            meta = {"tokenizer.ggml.model": modele, "tokenizer.ggml.pre": pre}
            self.assertIs(classe_pour(meta), classe, (modele, pre))
            self.assertIsNone(pris_en_charge(meta))

    def test_spm_sans_pre(self):
        """Un vieux GGUF SentencePiece sans clé pre (Phi-3 d'avril 2024) reste refusé : tests/test_tokeniseurs.py exige
        que « llama » seul ne soit pas pris en charge (llama.cpp, lui, ignore pre pour SPM)."""
        self.assertIsNotNone(pris_en_charge({"tokenizer.ggml.model": "llama"}))
        self.assertIn("default", pris_en_charge({"tokenizer.ggml.model": "llama", "tokenizer.ggml.pre": "x"}))


# ---------- 2. expressions de llama.cpp

class TestExpressions(unittest.TestCase):
    def test_empreintes(self):
        self.assertEqual(DECOUPAGES["tekken"], (TEKKEN,))
        for pre, attendues in EMPREINTES.items():
            with self.subTest(pre):
                self.assertEqual(tuple(empreinte(m) for m in DECOUPAGES[pre]), attendues)
        self.assertEqual(DECOUPAGES["gpt-4o"], (GPT4O,))                    # vérifiée par tests/test_tokeniseurs.py
        self.assertEqual(DECOUPAGES["dbrx"], (LLAMA3,))
        self.assertIn("\r\n", DECOUPAGES["deepseek-llm"][0])                # vrais CR et LF, comme dans le binaire
        self.assertIn("[^\r\n", DECOUPAGES["deepseek-v3"][2])

    @unittest.skipUnless(LLAMA_SERVER.exists(), "llama-server d'Ollama 0.40.18 absent")
    def test_dans_le_binaire(self):
        chaines = set(LLAMA_SERVER.read_bytes().split(b"\0"))
        for pre in ("tekken", "gpt-4o", "dbrx", "deepseek-llm", "deepseek-v3"):
            for motif in DECOUPAGES[pre]:
                with self.subTest(pre=pre, motif=motif[:30]):
                    self.assertIn(motif.encode("utf-8"), chaines)
        for nom in (b"tekken", b"gpt-4o", b"dbrx", b"deepseek-llm", b"deepseek-v3", b"phi-3", b"phi3"):
            self.assertIn(nom, chaines)                                    # noms de pre et règle RSTRIP de Phi-3


# ---------- 3. SentencePiece

def meta_spm(pieces: dict[str, float], speciaux: list[tuple[str, int]] = (), **cles) -> dict:
    """<unk>, <s>, </s>, les 256 <0xXX>, puis les pièces (texte → score) et les jetons spéciaux."""
    jetons = ["<unk>", "<s>", "</s>"] + [f"<0x{o:02X}>" for o in range(256)]
    types = [INCONNU, CONTROLE, CONTROLE] + [OCTET] * 256
    scores = [0.0, 0.0, 0.0] + [0.0] * 256
    for texte, score in pieces.items():
        jetons.append(texte)
        types.append(NORMAL)
        scores.append(score)
    for texte, genre in speciaux:
        jetons.append(texte)
        types.append(genre)
        scores.append(0.0)
    meta = {"tokenizer.ggml.model": "llama", "tokenizer.ggml.pre": "default", "tokenizer.ggml.tokens": jetons,
            "tokenizer.ggml.token_type": types, "tokenizer.ggml.scores": scores,
            "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2}
    meta.update(cles)
    return meta


PIECES = {"▁": -1.0, "a": -5.0, "b": -5.0, "c": -5.0, "\n": -5.0, "▁a": -2.0, "ab": -3.0, "bc": -2.5, "▁ab": -1.5,
          "abc": -4.0}
PHI = [("<|user|>", UTILISATEUR), ("<|end|>", UTILISATEUR), ("<|assistant|>", UTILISATEUR),
       ("<|endoftext|>", CONTROLE)]


def pieces_de(tok, ids) -> list[str]:
    return [tok.jetons[i] for i in ids]


class TestSpm(unittest.TestCase):
    def test_fusions_par_score(self):
        t = Spm(meta_spm({"a": -9.0, "b": -9.0, "c": -9.0, "ab": -2.0, "bc": -1.0}, **{
            "tokenizer.ggml.add_space_prefix": False}))
        self.assertEqual(pieces_de(t, t.encoder("abc")), ["a", "bc"])      # meilleur score d'abord
        t = Spm(meta_spm({"a": -9.0, "b": -9.0, "c": -9.0, "ab": -1.0, "bc": -2.0}, **{
            "tokenizer.ggml.add_space_prefix": False}))
        self.assertEqual(pieces_de(t, t.encoder("abc")), ["ab", "c"])
        t = Spm(meta_spm({"a": -9.0, "b": -9.0, "c": -9.0, "ab": -1.0, "bc": -1.0}, **{
            "tokenizer.ggml.add_space_prefix": False}))
        self.assertEqual(pieces_de(t, t.encoder("abc")), ["ab", "c"])      # à score égal, le plus à gauche
        t = Spm(meta_spm({"a": -9.0, "b": -9.0, "c": -9.0, "ab": -1.0, "bc": -2.0, "abc": -3.0}, **{
            "tokenizer.ggml.add_space_prefix": False}))
        self.assertEqual(pieces_de(t, t.encoder("abc")), ["abc"])          # les fusions continuent sur le résultat

    def test_espace_en_tete_et_speciaux(self):
        t = Spm(meta_spm(PIECES))
        self.assertEqual(pieces_de(t, t.encoder("ab ab")), ["▁ab", "▁ab"])
        # « prefix with space if previous is special » : après <s> et </s>, le texte reprend une espace en tête
        self.assertEqual(pieces_de(t, t.encoder("<s>ab</s>ab")), ["<s>", "▁ab", "</s>", "▁ab"])
        self.assertEqual(pieces_de(t, t.encoder("<s>", speciaux=False))[:2], ["▁", "<0x3C>"])
        sans = Spm(meta_spm(PIECES, **{"tokenizer.ggml.add_space_prefix": False}))
        self.assertEqual(pieces_de(sans, sans.encoder("ab ab")), ["ab", "▁ab"])

    def test_repli_octets_et_decodage(self):
        t = Spm(meta_spm(PIECES, **{"tokenizer.ggml.add_space_prefix": False}))
        self.assertEqual(pieces_de(t, t.encoder("é")), ["<0xC3>", "<0xA9>"])
        for texte in ("ab ab\nc", "aé😀b", "  a  b  ", "x<s>y"):
            self.assertEqual(t.decoder(t.encoder(texte)), texte)
        avec = Spm(meta_spm(PIECES))
        self.assertEqual(avec.decoder(avec.encoder("ab")), " ab")          # l'espace ajoutée n'est pas retirée

    def test_bos(self):
        t = Spm(meta_spm(PIECES))
        self.assertEqual(t.encoder_prompt("a")[0], 1)                     # add_bos vrai sans clé
        t = Spm(meta_spm(PIECES, **{"tokenizer.ggml.add_bos_token": False}))
        self.assertEqual(t.encoder_prompt("a"), t.encoder("a"))
        sans_cles = meta_spm(PIECES)
        del sans_cles["tokenizer.ggml.bos_token_id"], sans_cles["tokenizer.ggml.eos_token_id"]
        t = Spm(sans_cles)
        self.assertEqual((t.bos, t.fin_de_texte), (1, 2))                 # valeurs de llama.cpp pour SPM

    def test_rstrip_de_phi3(self):
        texte = "<|user|>\nab<|end|>\n<|assistant|>\n"
        phi = Spm(meta_spm(PIECES, PHI, **{"general.name": "Phi3"}))
        u, e, a = (phi.ids[j] for j in ("<|user|>", "<|end|>", "<|assistant|>"))
        self.assertEqual(phi.encoder(texte), [u, phi.ids["▁ab"], e, a])   # les \n après les spéciaux sont retirés
        autre = Spm(meta_spm(PIECES, PHI, **{"general.name": "Mistral 7B"}))
        self.assertEqual(pieces_de(autre, autre.encoder(texte))[:3], ["<|user|>", "▁", "\n"])
        # <|endoftext|> garde les blancs qui le suivent (exception de llama.cpp), </s> les retire
        self.assertEqual(pieces_de(phi, phi.encoder("<|endoftext|> ab")), ["<|endoftext|>", "▁", "▁ab"])
        self.assertEqual(pieces_de(phi, phi.encoder("</s>  ab")), ["</s>", "▁ab"])
        # « Phi 3.5 Mini » (avec une espace) n'est pas reconnu, comme chez llama.cpp
        self.assertEqual(Spm(meta_spm(PIECES, PHI, **{"general.name": "Phi 3.5 Mini Instruct"}))._rstrip, set())
        self.assertTrue(Spm(meta_spm(PIECES, PHI, **{"general.name": "Phi-3.5-mini-instruct"}))._rstrip)

    def test_vocabulaire_gemma3_de_la_fabrique(self):
        """Même algorithme pour Gemma 3 (« llama », add_space_prefix faux) : allers-retours exacts."""
        v = F.vocab_gemma3()
        meta = {"tokenizer.ggml.model": "llama", "tokenizer.ggml.pre": "default", "tokenizer.ggml.tokens": v.jetons,
                "tokenizer.ggml.token_type": v.types, "tokenizer.ggml.scores": v.scores,
                "tokenizer.ggml.bos_token_id": v.id("<bos>"), "tokenizer.ggml.eos_token_id": v.id("<eos>"),
                "tokenizer.ggml.add_bos_token": True, "tokenizer.ggml.add_space_prefix": False}
        t = Tokeniseur(meta)
        self.assertIs(type(t), Spm)
        alea = random.Random(3)
        textes = [F.TEXTE, "<start_of_turn>user\nSalut ! Ça va ?<end_of_turn>\n", "émoji 😀, 中文, \t\ttab"]
        textes += ["".join(alea.choice(F.TEXTE) for _ in range(80)) for _ in range(20)]
        for texte in textes:
            ids = t.encoder(texte)
            self.assertEqual(t.decoder(ids), texte, texte[:40])
        self.assertEqual(t.encoder("<start_of_turn>")[0], v.id("<start_of_turn>"))
        self.assertEqual(t.encoder_prompt("a")[0], v.id("<bos>"))
        # les fusions servent : moins de jetons que de caractères
        self.assertLess(len(t.encoder(F.TEXTE)), len(F.TEXTE) / 2)


# ---------- 4. BPE par octets

def meta_octets(pre: str, fusions: list[str], speciaux: list[tuple[str, int]] = (), **cles) -> dict:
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
    for texte, genre in speciaux:
        jetons.append(texte)
        types.append(genre)
    meta = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre, "tokenizer.ggml.tokens": jetons,
            "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": lignes}
    meta.update(cles)
    return meta


def textes_de(tok, ids) -> list[str]:
    return [tok.decoder([i]) for i in ids]


HARMONY = [(j, CONTROLE) for j in ("<|startoftext|>", "<|endoftext|>", "<|return|>", "<|constrain|>", "<|channel|>",
                                    "<|start|>", "<|end|>", "<|message|>", "<|call|>")]


class TestBpeA7(unittest.TestCase):
    def test_tekken(self):
        fusions = ["1 2", "12 3", "b c", "a b"]
        meta = meta_octets("tekken", fusions, [("<s>", CONTROLE), ("[INST]", CONTROLE)],
                           **{"tokenizer.ggml.bos_token_id": 256})
        meta["tokenizer.ggml.tokens"].append("abc")
        meta["tokenizer.ggml.token_type"].append(NORMAL)
        t = Tokeniseur(meta)
        self.assertIs(type(t), Tekken)
        self.assertEqual(textes_de(t, t.encoder("123")), ["1", "2", "3"])          # un chiffre par morceau
        self.assertEqual(textes_de(t, t.encoder("abc")), ["abc"])                  # ignore_merges vrai
        self.assertEqual(t.encoder_prompt("a")[0], 256)                            # add_bos vrai sans clé
        self.assertEqual(decouper("HelloWorld it's", t._motifs), ["Hello", "World", " it", "'s"])
        self.assertEqual(decouper("it's", [__import__("regex").compile(GPT4O)]), ["it's"])  # GPT-4o garde 's

    def test_gpt4o_et_harmony(self):
        t = Tokeniseur(meta_octets("gpt-4o", ["b c", "a b"], HARMONY))
        self.assertIs(type(t), Gpt4o)
        self.assertEqual(textes_de(t, t.encoder("abc")), ["a", "bc"])              # pas d'ignore_merges
        self.assertEqual(decouper("1234567", t._motifs), ["123", "456", "7"])
        for j in ("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>", "<|end|>"):
            self.assertEqual(t.attr[t.ids[j]], A_UTILISATEUR, j)                  # règles de llama.cpp
            self.assertIn(t.ids[j], t.encoder(f"x{j}y", speciaux=False))           # isolés même sans spéciaux
        for j in ("<|return|>", "<|call|>"):
            self.assertTrue(t.attr[t.ids[j]] & A_CONTROLE)
            self.assertNotIn(t.ids[j], t.encoder(f"x{j}y", speciaux=False))
        sortie = "<|channel|>analysis<|message|>Bon.<|end|><|start|>assistant<|channel|>final<|message|>Oui<|return|>"
        self.assertEqual(t.decoder(t.encoder(sortie)), sortie)
        # Phi-4-mini (même pre, sans <|return|> ni <|call|>) : <|end|> reste une fin de génération (contrôle)
        phi = Tokeniseur(meta_octets("gpt-4o", [], [("<|end|>", CONTROLE), ("<|user|>", CONTROLE)]))
        self.assertTrue(phi.attr[phi.ids["<|end|>"]] & A_CONTROLE)

    def test_dbrx(self):
        meta = meta_octets("dbrx", ["b c", "a b", "1 2", "12 3"])
        meta["tokenizer.ggml.tokens"].append("abc")
        meta["tokenizer.ggml.token_type"].append(NORMAL)
        t = Tokeniseur(meta)
        self.assertIs(type(t), Dbrx)
        self.assertEqual(textes_de(t, t.encoder("abc")), ["a", "bc"])              # toutes les fusions
        self.assertEqual(textes_de(t, t.encoder("1234")), ["123", "4"])            # chiffres par 3, comme Llama 3
        self.assertEqual(t.encoder_prompt("a"), t.encoder("a"))                    # pas de BOS sans clé

    def test_deepseek_llm(self):
        t = Tokeniseur(meta_octets("deepseek-llm", []))
        self.assertIs(type(t), DeepseekLlm)
        d = lambda s: decouper_comme_llama_cpp(s, t._motifs_llama)  # noqa: E731
        self.assertEqual(d("Hello world"), ["Hello", " world"])
        self.assertEqual(d("a\r\nb"), ["a", "\r", "\n", "b"])                      # chaque CR, chaque LF à part
        self.assertEqual(d("12345 x"), ["12345", " x"])                            # \p{N}+ : tous les chiffres
        self.assertEqual(d("中文字 ab  "), ["中文字", " ab", "  "])                    # \s+$ en fin de morceau
        # Les expressions se suivent : la 3e (plage « :-~ », qui contient les lettres ASCII) recoupe « Ωmega »
        self.assertEqual(d("Ωmega, élan !"), ["Ω", "mega", ",", " é", "lan", " !"])
        # L'espace idéographique devient 0x0B pour std::wregex : elle n'entre plus dans la plage « 　-。 »
        self.assertEqual(d("。　、"), ["。", "　", "、"])                   # (la 5e, « ࠀ-一 », prend 、)
        self.assertEqual(decouper("。　、", t._motifs), ["。　、"])         # sans cette règle : un seul morceau
        self.assertEqual(d("　!"), ["　!"])                                # \s? la prend en tête

    def test_deepseek_v3(self):
        t = Tokeniseur(meta_octets("deepseek-v3", []))
        self.assertIs(type(t), DeepseekV3)
        d = lambda s: decouper_comme_llama_cpp(s, t._motifs_llama)  # noqa: E731
        self.assertEqual(d("12345"), ["123", "45"])
        self.assertEqual(d("中文かなカナ"), ["中文かなカナ"])
        self.assertEqual(d("Hello, world!"), ["Hello", ",", " world", "!"])
        self.assertEqual(d("a.Net\n\nx"), ["a", ".Net", "\n\n", "x"])              # ponctuation + lettres ASCII
        self.assertEqual(d("le .Net"), ["le", " .", "Net"])                        # l'espace emporte le point

    def test_allers_retours_fabrique(self):
        """Vocabulaires de la fabrique (fusions apprises sur son texte) : decoder(encoder(t)) = t, spéciaux compris."""
        speciaux = [("<s>", CONTROLE), ("</s>", CONTROLE), ("[INST]", CONTROLE), ("[TOOL_CALLS]", CONTROLE),
                    ("<｜User｜>", CONTROLE), ("<｜end▁of▁sentence｜>", CONTROLE)] + HARMONY
        v = F.vocab_gpt2(speciaux, nb_fusions=300)
        alea = random.Random(5)
        textes = [F.TEXTE, "[INST]Bonjour[/INST] 12345678 <｜User｜>Salut<｜end▁of▁sentence｜>",
                  "<|start|>assistant<|channel|>final<|message|>Oui.<|return|>", "　。\r\n\t 中文 ΩK ﬀ 😀"]
        textes += ["".join(alea.choice(F.TEXTE + "。　中文") for _ in range(60)) for _ in range(10)]
        for pre, classe in (("tekken", Tekken), ("gpt-4o", Gpt4o), ("dbrx", Dbrx), ("deepseek-llm", DeepseekLlm),
                            ("deepseek-v3", DeepseekV3)):
            meta = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre, "tokenizer.ggml.tokens": v.jetons,
                    "tokenizer.ggml.token_type": v.types, "tokenizer.ggml.merges": v.fusions}
            t = Tokeniseur(meta)
            self.assertIs(type(t), classe)
            with self.subTest(pre):
                for texte in textes:
                    self.assertEqual(t.decoder(t.encoder(texte)), texte, texte[:40])
                self.assertEqual(t.encoder("[INST]")[0], v.id("[INST]"))
                self.assertLess(len(t.encoder(F.TEXTE)), len(F.TEXTE.encode("utf-8")) / 2)


if __name__ == "__main__":
    unittest.main()
