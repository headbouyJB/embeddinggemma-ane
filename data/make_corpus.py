"""Build a synthetic chunk corpus from public MIT/OSS markdown (qmd + npm READMEs).
Chunks are word windows sized to land at ~400-900 tokens (approx 1.35 tok/word, calibrated later).
usage: make_corpus.py QMD_CHECKOUT OUT.json   (QMD_CHECKOUT with node_modules installed)

This is the script that cut data/corpus.json. It cannot regenerate that file exactly: the output depends on the
exact qmd tree and node_modules versions it read, which have since changed (a later run gave 142,755 words, the
original 142,494). data/corpus.json keeps only the "embed" chunks and the queries that this repo uses; the two
rerank sets below are not shipped. See data/THIRD_PARTY.md for the sources.
"""
import sys, json, random, re, pathlib
root = pathlib.Path(sys.argv[1]); out = sys.argv[2]
files = [root/"README.md", root/"CHANGELOG.md"] + sorted((root/"node_modules").glob("*/README.md")) + sorted((root/"docs").glob("**/*.md"))
words = []
for f in files:
    try: t = f.read_text(errors="ignore")
    except Exception: continue
    t = re.sub(r"https?://\S+", "", t)
    words += t.split()
random.seed(42)
def chunks(lo, hi, n):
    res = []; pos = 0
    for i in range(n):
        k = random.randint(lo, hi)
        if pos + k > len(words): pos = 0
        res.append(" ".join(words[pos:pos+k])); pos += k
    return res
json.dump({
  "embed": chunks(220, 480, 256),        # ~400-900 tokens
  "rerank500": chunks(285, 285, 40),     # ~500 tokens
  "rerank1070": chunks(580, 580, 40),    # ~1070 tokens
  "queries": ["how do I configure a remote embedding endpoint", "what is the default timeout", "rerank scores normalisation",
              "sqlite vector index migration", "license terms for redistribution", "how to run tests", "streaming response parser",
              "what changed in the last release", "cache invalidation of model outputs", "command line flags for verbose logging"],
  "total_words": len(words)}, open(out, "w"))
print(len(words), "words from", len(files), "files")
