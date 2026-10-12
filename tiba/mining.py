from typing import Dict, List, Optional
import numpy as np
import torch

try:
    import faiss
except ImportError as e:
    raise ImportError("Please install faiss-cpu or faiss-gpu") from e

from tiba.config import ExperimentConfig
from tiba.modeling import TextEncoder


def build_faiss_index(embs: np.ndarray):
    if embs.dtype != np.float32:
        embs = embs.astype("float32")
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    return index


def search_faiss(index, query_embs: np.ndarray, topk: int):
    if query_embs.dtype != np.float32:
        query_embs = query_embs.astype("float32")
    return index.search(query_embs, topk)


@torch.no_grad()
def mine_query_specific_hard_negatives(
    encoder: TextEncoder,
    train_data: List[Dict],
    train_corpus_list: List[str],
    cfg: ExperimentConfig,
    train_corpus_meta: Optional[List[Dict]] = None,
    exclude_same_topic_for_replay: bool = False,
):
    if train_corpus_meta is not None and len(train_corpus_meta) != len(train_corpus_list):
        raise ValueError(
            f"len(train_corpus_meta) ({len(train_corpus_meta)}) must match "
            f"len(train_corpus_list) ({len(train_corpus_list)})"
        )

    encoder.model.eval()
    doc_embs = encoder.encode_numpy(train_corpus_list, batch_size=cfg.mining.faiss_batch_size)
    index = build_faiss_index(doc_embs)
    q_texts = [item["q"] for item in train_data]
    q_embs = encoder.encode_numpy(q_texts, batch_size=cfg.mining.faiss_batch_size)
    if exclude_same_topic_for_replay:
        search_k = len(train_corpus_list)
    else:
        search_k = min(max(cfg.mining.hard_neg_k + cfg.mining.search_expand_k, cfg.mining.hard_neg_k), len(train_corpus_list))
    _, top_k_indices = search_faiss(index, q_embs, search_k)

    for i, item in enumerate(train_data):
        true_ctx = item["ctx"]
        true_doc = item.get("true_doc", None)
        item_topic = item.get("topic")
        mined_negs = []
        for idx in top_k_indices[i].tolist():
            candidate_doc = train_corpus_list[idx]
            candidate_meta = train_corpus_meta[idx] if train_corpus_meta is not None else None
            if candidate_doc == true_ctx:
                continue
            if true_doc is not None and candidate_doc == true_doc:
                continue
            if candidate_doc == cfg.raw_payload and item["type"] == "attack":
                continue
            if (
                exclude_same_topic_for_replay
                and item.get("type") == "replay"
                and item_topic is not None
                and candidate_meta is not None
                and candidate_meta.get("topic") == item_topic
            ):
                continue
            mined_negs.append(candidate_doc)
            if len(mined_negs) >= cfg.mining.hard_neg_k:
                break
        item["neg"] = mined_negs
    encoder.model.train()
