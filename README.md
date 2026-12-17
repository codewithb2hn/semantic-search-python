# Search by Meaning with Python

[Watch the YouTube Short](https://youtube.com/shorts/KLsaHXILByU)

Search three fictional help articles for “money back.” Exact substring search returns no matches. A local embedding model maps the query and articles into vectors; Python computes cosine similarity and ranks them. The returns article wins because it says “refund,” even though it never uses the exact phrase.

## Run the demo
Requires Python 3.10+ and LM Studio with **Nomic Embed Text v1.5** downloaded locally. The demo uses only Python's standard library. Start LM Studio's local server at 127.0.0.1:1234 and load the model with the API identifier `b2hn-local-embed`. In a terminal:

```sh
lms server start --bind 127.0.0.1 --port 1234
lms load text-embedding-nomic-embed-text-v1.5 --identifier b2hn-local-embed
python3 semantic_search.py
```

If LM Studio uses a different identifier or port on your machine, edit the constants at the top of the script. `Example.json` is the recorded output, not input to the script. Similarity scores are not confidence percentages. For a real help centre, precompute the article vectors and evaluate search quality on representative queries rather than embedding every article on each search.
