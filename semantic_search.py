"""Minimal local semantic search; only the Python standard library is needed."""
import json
from math import dist
from urllib.request import Request, urlopen

URL = "http://127.0.0.1:1234/v1/embeddings"
MODEL = "b2hn-local-embed"
query = "money back"
articles = {
    "Shipping": "Delivery usually takes three to five business days.",
    "Returns": "Send the item back within 30 days for a refund.",
    "Billing": "Update your saved payment card in your account.",
}


def embed(texts):
    body = json.dumps({"model": MODEL, "input": texts}).encode()
    req = Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        rows = json.load(response)["data"]
    rows.sort(key=lambda row: row["index"])
    if len(rows) != len(texts):
        raise ValueError("Unexpected embedding count")
    return [row["embedding"] for row in rows]


def cosine(a, b):
    # dist(v, zero) gives the Euclidean length.
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (dist(a, [0] * len(a)) * dist(b, [0] * len(b)))


def rank(query, articles):
    q, *docs = embed(
        [query, *articles.values()]
    )
    pairs = zip(articles, docs, strict=True)
    scores = [
        (name, cosine(q, v))
        for name, v in pairs
    ]
    scores.sort(key=lambda row: row[1],
                reverse=True)
    return scores


if __name__ == "__main__":
    literal = [name for name, text in articles.items() if query in text.lower()]
    ranked = rank(query, articles)
    assert not literal and ranked[0][0] == "Returns", ranked
    print(json.dumps({"query": query, "articles": articles, "keyword": literal,
                      "semantic": ranked, "model": "Nomic Embed Text v1.5"}, indent=2))
