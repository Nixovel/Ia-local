# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Jetons de référence des modèles de l'utilisateur (llama.cpp, tel qu'Ollama 0.40 l'emploie pour les GGUF) sur 200 textes
variés, et comparaison avec nos tokeniseurs (lot T1 de docs/multiplateforme.md).

Relevé, pendant le créneau R0 (Ollama a la puce graphique ; un seul gros modèle chargé à la fois) :
  .venv/bin/python outils/reference_jetons.py --lister
  .venv/bin/python outils/reference_jetons.py --modele huihui_ai/qwen2.5-coder-abliterate:7b --serveur auto
  .venv/bin/python outils/reference_jetons.py --tous --serveur auto
Comparaison, hors ligne (relit moteur/mesures/jetons-*.json) :
  .venv/bin/python outils/reference_jetons.py --comparer

Sources de référence :
  --serveur URL|auto  POST /tokenize d'un llama-server : jetons exacts, add_special faux puis vrai. « auto » cherche
                      (lsof) le llama-server qu'Ollama a lancé pour le modèle chargé et vérifie son GGUF (/props).
                      Pour le charger, le script envoie d'abord à Ollama une requête d'un mot (num_predict 1).
  --ollama URL        repli : POST /api/generate en mode raw, num_predict 1 → prompt_eval_count (un nombre). Un texte
                      « purge » sans préfixe commun précède chaque texte, pour défaire le cache de prompt.
Rien n'est lancé ni téléchargé par ce script : Ollama doit déjà tourner.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))

from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.tokeniseur import CONTROLE, UTILISATEUR, Tokeniseur  # noqa: E402

OLLAMA = Path.home() / ".ollama" / "models"
MESURES = ICI / "mesures"
PURGE = "§ purge ¶"


# ---------- corpus

def textes() -> list[str]:
    """Les 200 textes du critère T1 : français, anglais, code, emoji, chiffres, espaces multiples, CJK, cas limites.
    Liste figée : la changer oblige à refaire les relevés."""
    base = [
        # français
        "Bonjour, je m'appelle Lumen et j'aime les chats.",
        "L'été dernier, nous sommes allés à Nîmes ; c'était magnifique !",
        "« Guillemets français » et “anglais” — et le tiret cadratin.",
        "Ça coûte 12,50 € TTC, soit 10,42 € HT (TVA 20 %).",
        "Où est passé l’œuvre d’Ève ? Il a dû l’emporter à l’hôtel.",
        "ÉCOLE, ÇA, À LA MAISON, ÎLE, ŒUF, Æ — majuscules accentuées.",
        "Qu'est-ce que c'est ? C'est-à-dire qu'il n'y en a plus.",
        "Le cœur a ses raisons que la raison ne connaît point.",
        "Explique en 5 phrases simples comment fonctionne un moteur à combustion.",
        "Écris une courte histoire (environ 300 mots) sur un robot qui apprend à jardiner.",
        "aujourd’hui, presqu’île, jusqu’à, quelqu’un, lorsqu’il",
        "Il fait 7 °C à Lyon… et −3 °C à Chamonix.",
        "Vingt-et-un, quatre-vingt-dix-neuf, mille deux cent trente-quatre.",
        "Les élèves ont étudié l'histoire de la Révolution française de 1789.",
        "Je vais au marché acheter des pommes, des poires et des abricots.",
        # anglais
        "The quick brown fox jumps over the lazy dog.",
        "I'm sure they're right, but we've got to check what you'll say and what he'd do.",
        "IT'S A TEST. DON'T SHOUT. WE'LL SEE. THEY'RE HERE. I'VE GOT IT. HE'D GO.",
        "It's John's book, not Mary's; the dogs' bowls are empty.",
        "Hello world! How are you doing today?",
        "camelCaseIdentifier, PascalCaseName, snake_case_name, SCREAMING_SNAKE, kebab-case-name",
        "XMLHttpRequest, getElementById, HTTPServer, iPhone, eBay, McDonald's",
        "Write a Python function that checks whether a string is a palindrome.",
        "Mr. Smith arrived at 3 p.m. on Jan. 5th, i.e. before e.g. anyone else.",
        "rock'n'roll, o'clock, ma'am, y'all, 'quoted', ''double'', '''triple'''",
        # code
        "def f(x):\n    return x**2  # carré\n\n\nprint(f(12))\t\tfin",
        "import numpy as np\n\nclass Modele:\n    def __init__(self, n: int = 3) -> None:\n        self.n = n\n",
        "for (int i = 0; i < n; ++i) {\n\tsum += a[i] * b[i];\n}\n",
        "const f = async (url) => { const r = await fetch(url); return r.json(); };",
        '{"nom": "Lumen", "version": 3, "actif": true, "tags": ["ia", "local"], "vide": null}',
        "<div class=\"carte\"><p>Texte &amp; <b>gras</b></p></div>\n<!-- commentaire -->",
        "SELECT nom, COUNT(*) FROM modeles WHERE taille > 7 GROUP BY nom ORDER BY 2 DESC;",
        "#!/bin/zsh\nset -euo pipefail\nfor f in *.gguf; do echo \"$f\" | sed 's/.gguf$//'; done",
        "https://huggingface.co/Qwen/Qwen2.5-7B/resolve/main/model.gguf?download=true#frag",
        "/Users/arthur/Documents/projet/Ia-local/moteur/lumen_moteur/tokeniseur.py",
        "C:\\Users\\Lumen\\AppData\\Local\\Programs\\lumen.exe",
        "a += b; c -= d; e *= f; g /= h; i %= j; k **= l; m //= n; o != p; q == r; s <= t >= u",
        "x = [i for i in range(10) if i % 2 == 0]  // commentaire /* bloc */ -> => :: ..",
        "if (a && b || !c) { return a ? b : c; } else if (x !== y) { throw new Error('x'); }",
        "    quatre espaces\n\tune tabulation\n        huit espaces\n\t\tdeux tabulations",
        "fn main() {\n    let v: Vec<u32> = (1..=100).filter(|x| x % 3 == 0).collect();\n}",
        "regex: ^(?:[a-z0-9_-]+\\.)*[a-z]{2,}$ et \\d{3}-\\d{4}",
        "~~~ ``` ''' \"\"\" ### *** ___ --- === +++ ||| &&& ^^^ %%% $$$ @@@ !!! ???",
        "/* */ // # -- ;; %% <!-- --> {{ }} {% %} [[ ]] (( )) <> </> />",
        # emoji
        "🌧️ Il pleut 😀😃😄😁 et 👍🏽 bravo !",
        "Famille : 👨‍👩‍👧‍👦, couple : 👩‍❤️‍👨, drapeaux : 🇫🇷🇯🇵🇺🇸, clavier : 3️⃣ #️⃣",
        "❤️ ⚠️ ✔️ ☀️ ❄️ ⭐ ✨ 🔥 💯 🚀 🤖 🧠",
        "Texte🙂collé😉aux😎mots",
        "🏳️‍🌈 🏴‍☠️ 🧑🏿‍💻 👋🏻👋🏼👋🏽👋🏾👋🏿",
        # chiffres
        "1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890",
        "3.14159265358979 2.71828 1e-10 6.022e23 0x1F 0b1010 0o777",
        "1 000 000 et 1,000,000 et 1.000.000 et 1'000'000",
        "Le 26/11/2026 à 14h30, puis le 2026-11-26T14:30:00Z.",
        "+33 6 12 34 56 78, 01.23.45.67.89, (555) 123-4567",
        "² ³ ½ ¼ ¾ ⅓ ① ② ③ Ⅳ Ⅻ ٣٤٥ ۱۲۳ १२३ １２３ ১২৩",
        "v1.2.3-beta.4+build.567, Python 3.15.2, CUDA 12.8",
        "00007 0000 000 00 0 007 0.0 .5 5.",
        "Article 1er, XXIe siècle, 3e étage, n° 42, §7",
        # espaces
        "  espaces   multiples      ici  ",
        "a b  c   d    e     f      g       h        i",
        "\n\n\nTrois retours avant, deux après\n\n",
        "fin de ligne avec espaces   \n   début de ligne avec espaces",
        "ligne Windows\r\nautre ligne\r\n\r\nencore",
        "\t\ttabulations\t\tet\t espaces \t mêlés",
        "espace insécable\u00a0: oui ; fine\u202finsécable ; idéographique\u3000ici",
        " ",
        "\n",
        "   \n\n   \n",
        "mot" + " " * 40 + "mot",
        "\r\r\n\n\r",
        # CJK
        "中文测试：你好，世界！今天天气很好。",
        "我们在新加坡和加拿大的俱乐部见面，大家一起学习。",
        "俱乐部，新加坡，加拿大，阿拉伯，众所周知。",      # mots isolés que les fusions ne refont pas (qwen35)
        "俱乐部",
        "日本語のテキストです。ひらがな、カタカナ、漢字を混ぜます。",
        "한국어 문장입니다. 안녕하세요, 반갑습니다!",
        "中文English混合テキスト한국어123",
        "北京市朝阳区建国路88号，邮编100022。",
        "《红楼梦》是中国古典四大名著之一。",
        "東京タワーは333メートルです。",
        "全角：ＡＢＣ１２３！？（）「」『』【】",
        # autres écritures
        "Русский текст: Привет, мир! Как дела?",
        "Ελληνικά: Γειά σου Κόσμε! ΣΊΣΥΦΟΣ και σίσυφος.",
        "العربية: مرحبا بالعالم! كيف حالك؟",
        "עברית: שָׁלוֹם עוֹלָם",
        "हिन्दी: नमस्ते दुनिया, आप कैसे हैं?",
        "தமிழ்: வணக்கம் உலகம்",
        "ไทย: สวัสดีชาวโลก ที่นี่",
        "فارسی: می‌خواهم به خانه بروم و کتاب‌ها را بخوانم.",
        "Türkçe: İstanbul'da ılık bir gün; Iğdır, ŞİŞLİ.",
        "Deutsch: Straße, Größe, Fußgängerübergänge, ÄÖÜ äöü ß ẞ.",
        "Español: ¿Qué tal? ¡Muy bien! Mañana, niño, corazón.",
        "Polski: Zażółć gęślą jaźń. Tiếng Việt: Xin chào thế giới.",
        "ქართული ენა, Հայերեն, አማርኛ, ᏣᎳᎩ",
        # cas limites
        "",
        "a",
        "é",
        "e\u0301 (e + accent combinant) et é (précomposé)",
        "zéro\u200blargeur, trait\u00addunion conditionnel, joint\u200dure",
        "\x00\x01\x02 contrôle \x1b[31mrouge\x1b[0m \x7f",
        "<0x41> ▁mot▁souligné ##suite [CLS] [SEP] <s> </s> <unk> <pad>",
        "<|im_start|>user\nBonjour<|im_end|>\n<|im_start|>assistant\n",
        "<think>\nréflexion\n</think>\n\nréponse <tool_call>{\"a\": 1}</tool_call>",
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nSalut<|eot_id|>",
        "<bos><start_of_turn>user\nSalut<end_of_turn>\n<|turn>model\n<turn|>",
        "\ufffd\ufffd remplacement, \U0001F600 hors BMP, \uE000 usage privé",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "abababababababababababababababababababababababababab",
        "................................................................",
        "=====================================================================",
        "--------------------------------------------------------------------\n",
        "!!!???...;;;:::,,,",
        "'s 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
        "l'IA, L'IA, aujourd'hui, prud'homme, entr'acte",
        "HelloWorld ÇÃO ÉtéHiver NAÏVE naïveté",
    ]
    # Variantes fabriquées, pour atteindre 200 textes : longueurs de nombres, d'espaces, mélanges
    variantes = []
    for n in range(1, 13):
        variantes.append("9" * n)
    for n in range(1, 9):
        variantes.append("a" + " " * n + "b")
        variantes.append("x" + "\n" * n + "y")
    for n in range(1, 6):
        variantes.append("\t" * n + "retrait")
        variantes.append("fin" + " " * n)
    phrases = [
        "Le modèle {} tourne sur {} Go de mémoire à {} jetons/s.",
        "The model {} runs on {} GB of RAM at {} tokens/s.",
        "模型{}在{}GB内存上以每秒{}个词元运行。",
    ]
    valeurs = [("Qwen2.5-7B", 32, 38.5), ("Gemma4-26B", 64, 12), ("Llama-3.1-8B", 16, 101.25),
               ("Inkling-2", 24, 7), ("nomic", 1, 1500)]
    for p in phrases:
        for v in valeurs:
            variantes.append(p.format(*v))
    long_fr = ("Dans un petit village au bord de la mer vivait un robot nommé Lumen. Chaque matin, il arrosait "
               "les tomates, taillait les rosiers et comptait les abeilles : 1, 2, 3… jusqu'à 1024. ")
    variantes.append(long_fr * 12)
    variantes.append(("def ligne_%d(x):\n    return x + %d\n\n" * 3) % (1, 1, 2, 2, 3, 3))
    variantes.append("| col1 | col2 |\n|------|------|\n| 1    | 2    |\n| ü    | 中   |")
    variantes.append("- puce 1\n- puce 2\n  - sous-puce\n1. un\n2. deux\n> citation\n**gras** _italique_ `code`")
    variantes.append("$$\\int_0^1 x^2\\,dx = \\frac{1}{3}$$ et $e^{i\\pi} + 1 = 0$")
    variantes.append("Mélange : café ☕, 42, naïve, 東京, Ελλάδα, ‘citation’, \"droite\", fin.")
    variantes.append("ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz 0123456789")
    variantes.append("Ţ Ș ț ș Ő ő Ű ű Ŀ ŀ ĳ Ĳ ﬁ ﬂ ﬀ — ligatures et lettres rares")
    variantes.append("m²/s³ ≈ ≠ ≤ ≥ ± × ÷ ∑ ∏ √ ∞ ∂ ∫ ∈ ∉ ∀ ∃ → ← ↔ ⇒ ° ‰ µ Ω")
    variantes.append("Prix : $5, £3, ¥100, ₹50, ₿0.01, 5$, 3£")
    tout = base + variantes
    if len(tout) < 200:
        tout += [f"Phrase numéro {i} : {'là ' * (i % 4)}{i * 37 % 1000} éléments, ok." for i in range(200 - len(tout))]
    return tout[:200]


def textes_speciaux(meta: dict) -> list[str]:
    """Textes propres au modèle : ses jetons de contrôle et utilisateur collés au texte ordinaire."""
    jetons, types = meta["tokenizer.ggml.tokens"], meta.get("tokenizer.ggml.token_type") or []
    choisis = [j for j, t in zip(jetons, types) if t in (CONTROLE, UTILISATEUR) and j][:6]
    return [f"avant{j}après {j} fin{j}" for j in choisis] + ["".join(choisis)]


# ---------- modèles d'Ollama

def modeles() -> list[dict]:
    """Noms d'Ollama → GGUF, d'après manifests/ (fichiers) et manifests-v2/ (liens vers des blobs)."""
    trouves: dict[str, dict] = {}
    for racine in ("manifests", "manifests-v2"):
        base = OLLAMA / racine
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file():
                continue
            try:
                m = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            couches = [c for c in m.get("layers", []) if c.get("mediaType") == "application/vnd.ollama.image.model"]
            if not couches:
                continue
            parties = f.relative_to(base).parts
            if len(parties) < 3:
                continue
            hote, *chemin, etiquette = parties
            if hote in ("registry.ollama.ai", "ollama.com") and chemin[0] == "library":
                nom = "/".join(chemin[1:])
            elif hote in ("registry.ollama.ai", "ollama.com"):
                nom = "/".join(chemin)
            else:
                nom = "/".join([hote] + chemin)
            nom = f"{nom}:{etiquette}"
            gguf = OLLAMA / "blobs" / couches[0]["digest"].replace(":", "-")
            trouves[nom] = {"nom": nom, "gguf": gguf}
    return list(trouves.values())


def meta_de(gguf: Path) -> dict:
    g = ouvrir(gguf)
    try:
        return dict(g.meta)
    finally:
        g.fermer()


# ---------- relevés

def _post(url: str, corps: dict, delai: float = 600) -> dict:
    requete = urllib.request.Request(url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(requete, timeout=delai) as r:
        return json.loads(r.read())


def _get(url: str, delai: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=delai) as r:
        return json.loads(r.read())


def serveurs_llama() -> list[str]:
    """Adresses des llama-server à l'écoute sur cette machine (lsof)."""
    try:
        sortie = subprocess.run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-a", "-c", "llama-ser"],
                                capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    ports = sorted(set(re.findall(r"(?:127\.0\.0\.1|localhost|\[::1\]|\*):(\d+) \(LISTEN\)", sortie)))
    return [f"http://127.0.0.1:{p}" for p in ports]


def serveur_pour(gguf: Path) -> str | None:
    """Le llama-server qui sert ce GGUF (vérifié par /props), parmi ceux à l'écoute."""
    for url in serveurs_llama():
        try:
            props = _get(f"{url}/props")
        except (OSError, ValueError):
            continue
        chemin = str(props.get("model_path", ""))
        if chemin and Path(chemin).name == gguf.name:
            return url
    return None


def relever_serveur(url: str, liste: list[str]) -> list[dict]:
    sortie = []
    for t in liste:
        a = _post(f"{url}/tokenize", {"content": t, "add_special": False, "parse_special": True})["tokens"]
        b = _post(f"{url}/tokenize", {"content": t, "add_special": True, "parse_special": True})["tokens"]
        sortie.append({"texte": t, "ids": a, "ids_prompt": b})
    return sortie


def relever_ollama(url: str, nom: str, liste: list[str]) -> list[dict]:
    options = {"num_predict": 1, "temperature": 0, "seed": 0}
    sortie = []
    for t in liste:
        _post(f"{url}/api/generate", {"model": nom, "prompt": PURGE, "raw": True, "stream": False, "options": options})
        r = _post(f"{url}/api/generate", {"model": nom, "prompt": t, "raw": True, "stream": False, "options": options})
        sortie.append({"texte": t, "prompt_eval_count": r.get("prompt_eval_count")})
    return sortie


def relever(modele: dict, args) -> Path:
    meta = meta_de(modele["gguf"])
    liste = textes() + textes_speciaux(meta)
    infos = {"modele": modele["nom"], "gguf": str(modele["gguf"]), "date": datetime.now().isoformat(timespec="seconds"),
             "pre": meta.get("tokenizer.ggml.pre"), "tokeniseur": meta.get("tokenizer.ggml.model")}
    try:
        infos["ollama"] = _get(f"{args.ollama}/api/version").get("version")
    except (OSError, ValueError):
        infos["ollama"] = None
    if args.serveur:
        if args.serveur == "auto":
            # Fait charger le modèle par Ollama (un mot), puis trouve le llama-server qui le sert
            _post(f"{args.ollama}/api/generate", {"model": modele["nom"], "prompt": "Bonjour", "raw": True,
                                                   "stream": False, "keep_alive": "15m", "options": {"num_predict": 1}})
            url = serveur_pour(modele["gguf"])
            if url is None:
                raise SystemExit(f"aucun llama-server ne sert {modele['gguf'].name} (lsof + /props)")
        else:
            url = args.serveur.rstrip("/")
        infos["source"] = f"llama-server {url}/tokenize"
        try:
            infos["serveur"] = {k: v for k, v in _get(f"{url}/props").items() if k in ("build_info", "model_path")}
        except (OSError, ValueError):
            pass
        infos["textes"] = relever_serveur(url, liste)
    else:
        infos["source"] = "ollama prompt_eval_count (raw, num_predict 1, purge avant chaque texte)"
        infos["textes"] = relever_ollama(args.ollama, modele["nom"], liste)
    MESURES.mkdir(exist_ok=True)
    nom = re.sub(r"[^A-Za-z0-9._-]+", "_", modele["nom"]).strip("_")
    chemin = MESURES / f"jetons-{nom}-{datetime.now():%Y%m%d-%H%M%S}.json"
    chemin.write_text(json.dumps(infos, ensure_ascii=False, indent=1), encoding="utf-8")
    return chemin


# ---------- comparaison

def comparer_entrees(tok: Tokeniseur, entrees: list[dict]) -> dict:
    """Compare nos jetons aux relevés. Renvoie {identiques, total, ecarts: [(texte, nous, référence)]}."""
    bilan = {"identiques": 0, "total": 0, "ecarts": []}
    for e in entrees:
        t = e["texte"]
        bilan["total"] += 1
        if "ids" in e:
            nous, ref = tok.encoder(t), e["ids"]
            ok = nous == ref
            if ok and "ids_prompt" in e:
                nous, ref = tok.encoder_prompt(t), e["ids_prompt"]
                ok = nous == ref
        else:                                          # repli Ollama : un nombre de jetons seulement
            nous, ref = len(tok.encoder_prompt(t)), e.get("prompt_eval_count")
            ok = nous == ref
        if ok:
            bilan["identiques"] += 1
        else:
            bilan["ecarts"].append((t, nous, ref))
    return bilan


def _morceaux(tok: Tokeniseur, ids) -> list[str]:
    if not isinstance(ids, list):
        return [str(ids)]
    return [tok.octets([i]).decode("utf-8", errors="replace") for i in ids]


def comparer(fichiers: list[Path]) -> int:
    if not fichiers:
        print(f"aucun relevé jetons-*.json dans {MESURES}")
        return 0
    rate = 0
    for f in fichiers:
        d = json.loads(f.read_text(encoding="utf-8"))
        meta = meta_de(Path(d["gguf"]))
        candidats = [("registre", Tokeniseur(meta))]
        if meta.get("tokenizer.ggml.pre") == "qwen35":       # pour mémoire : l'ancienne classe de qwen35
            from lumen_moteur.tokeniseur import TokeniseurHistorique
            candidats.append(("qwen35 historique", TokeniseurHistorique(meta)))
        print(f"== {d['modele']} ({d.get('source')})")
        for nom, tok in candidats:
            b = comparer_entrees(tok, d["textes"])
            print(f"   {nom:24s} {b['identiques']}/{b['total']} identiques")
            for t, nous, ref in b["ecarts"][:5]:
                print(f"      {t[:60]!r}\n         nous : {_morceaux(tok, nous)[:24]}\n         réf. : {_morceaux(tok, ref)[:24]}")
            if nom == "registre" and b["identiques"] != b["total"]:
                rate += 1
    return 1 if rate else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lister", action="store_true", help="modèles d'Ollama trouvés et famille de tokeniseur")
    p.add_argument("--modele", action="append", default=[], help="nom Ollama (répétable)")
    p.add_argument("--tous", action="store_true", help="tous les modèles, l'un après l'autre (déchargés entre deux)")
    p.add_argument("--serveur", help="URL d'un llama-server, ou « auto »")
    p.add_argument("--ollama", default="http://127.0.0.1:11434")
    p.add_argument("--comparer", nargs="*", help="relevés à comparer (par défaut : tous les mesures/jetons-*.json)")
    p.add_argument("--textes", help="écrit le corpus (JSON) dans ce fichier")
    a = p.parse_args()

    if a.textes:
        Path(a.textes).write_text(json.dumps(textes(), ensure_ascii=False, indent=1), encoding="utf-8")
        return
    if a.comparer is not None:
        fichiers = [Path(f) for f in a.comparer] or sorted(MESURES.glob("jetons-*.json"))
        raise SystemExit(comparer(fichiers))
    tous = modeles()
    if a.lister:
        for m in tous:
            meta = meta_de(m["gguf"])
            try:
                famille = type(Tokeniseur(meta)).__name__
            except ValueError as e:
                famille = f"non pris en charge ({e})"
            print(f"{m['nom']:90s} {meta.get('tokenizer.ggml.model')}/{meta.get('tokenizer.ggml.pre', '-')} → {famille}")
        return
    choisis = tous if a.tous else [m for m in tous if m["nom"] in a.modele]
    if not choisis:
        raise SystemExit("aucun modèle choisi (--modele NOM, --tous, ou --lister pour voir les noms)")
    precedent = None
    for m in choisis:
        if precedent:                                  # un seul gros modèle à la fois
            _post(f"{a.ollama}/api/generate", {"model": precedent, "keep_alive": 0})
            time.sleep(2)
        debut = time.time()
        chemin = relever(m, a)
        print(f"{m['nom']} : {chemin.name} ({time.time() - debut:.0f} s)")
        precedent = m["nom"]
    if precedent:
        _post(f"{a.ollama}/api/generate", {"model": precedent, "keep_alive": 0})


if __name__ == "__main__":
    main()
