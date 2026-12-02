import json, os
import numpy as np

HERE = os.path.dirname(__file__)

def load_snapshot():
    return json.load(open(os.path.join(HERE, "snapshot.json")))

def load_testset(path="testset.json"):
    return json.load(open(os.path.join(HERE, path)))

def build_texts(alerts, embed_mode):
    """embed_mode: 'header_only' (baseline) or 'header_desc' (variants A/B)."""
    texts = []
    for a in alerts:
        if embed_mode == "header_only":
            texts.append(a["header_text"])
        elif embed_mode == "header_desc":
            desc = a.get("description_text")
            texts.append(a["header_text"] + (" " + desc if desc else ""))
        else:
            raise ValueError(embed_mode)
    return texts

def top_k_indices(embeddings, query_embedding, k):
    diff = embeddings - query_embedding
    squared = diff ** 2
    row_sums = squared.sum(axis=1)
    return np.argsort(row_sums)[:k]
