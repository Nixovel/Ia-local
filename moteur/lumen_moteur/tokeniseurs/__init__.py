# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Les familles de tokeniseurs, une par fichier. Le registre est dans lumen_moteur/tokeniseur.py :
tokenizer.ggml.model + tokenizer.ggml.pre → classe. `Tokeniseur(meta)` renvoie la bonne famille.

La référence de justesse est llama.cpp (le llama-server livré avec Ollama 0.40, build 12651, commit f5e6915c2) :
c'est lui qui tokenise les GGUF chez Ollama. Ce qui est noté « llama.cpp » dans ces fichiers a été relevé dans ce
binaire (expressions de pré-découpage, drapeaux ignore_merges / add_bos, repli octet par octet, WordPiece).

  decoupages.py  expressions de pré-découpage des BPE par octets (qwen2, llama-bpe, inkling2)
  commun.py      isolement des jetons spéciaux, pré-découpage, fusions BPE (tas), tables Unicode
  bpe_octets.py  BPE par octets « gpt2 » avec la sémantique exacte de llama.cpp (base des trois suivants)
  llama_bpe.py   Llama 3 (BaronLLM)           qwen2.py   Qwen2.5 (Coder 7B, WhiteRabbitNeo, mon-ia)
  inkling2.py    Inkling-2-Mini               qwen35.py  qwen35 « exact llama.cpp » (non inscrit, voir le fichier)
  gemma4.py      Gemma 4 (BPE à métaespace ▁ et repli <0xXX>)
  bert.py        nomic-embed-text (WordPiece)
Lot A7 (phi3, gpt-oss, mistral3, deepseek2) :
  spm.py         SentencePiece « llama » à scores (Phi-3, Phi-3.5-mini, Mistral 7B v0.3 ; Gemma 3 aussi)
  gpt4o.py       « gpt-4o » : gpt-oss (o200k_harmony), Phi-4-mini     tekken.py  Mistral Small 3.x, Magistral
  deepseek.py    « deepseek-llm » (V2, V2.5), « deepseek-v3 » (V3, R1)  dbrx.py    Phi-4 14B (cl100k)
"""
