from typing import Dict, List

from torch.utils.data import Dataset


# ========= Dataset: training samples only =========
class PoisonDataset(Dataset):
    """Dataset of poisoning training samples.

    Holds train_atk / train_rep rows. Each sample must carry:
        q: the query text
        ctx: the positive document
        type: "attack" (targeted) or "replay" (non-targeted)
    """

    def __init__(self, data: List[Dict]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def _require_keys(item: Dict, keys: List[str], index: int) -> None:
    missing = [key for key in keys if key not in item]
    if missing:
        raise KeyError(f"Training sample at batch index {index} missing keys: {missing}")


# ========= Batch protocol: train_atk / train_rep -> loss inputs =========
def collate_fn(batch: List[Dict]):
    """Collate train_atk / train_rep rows into the batch TopicAwareAlignmentLoss expects."""
    for i, item in enumerate(batch):
        _require_keys(item, ["q", "ctx", "type"], i)

    batch_size = len(batch)
    questions = [x["q"] for x in batch]
    positives = [x["ctx"] for x in batch]
    types = [x["type"] for x in batch]
    doc_keys = [x.get("doc_key", None) for x in batch]

    flat_negs = []
    neg_owner = []
    for i, x in enumerate(batch):
        for neg in x.get("neg", []):
            flat_negs.append(neg)
            neg_owner.append(i)

    return {
        "question": questions,
        "positive_doc": positives,
        "sample_type": types,
        "doc_key": doc_keys,
        "flat_negatives": flat_negs,
        "negative_owner": neg_owner,
        "batch_size": batch_size,
    }
