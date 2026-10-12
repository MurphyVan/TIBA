from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tiba.config import ExperimentConfig


# ========= Learnable topic center =========
class TopicCenter(nn.Module):
    """Learnable topic center p: scores how close a query is to the targeted topic."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.topic_center = nn.Parameter(torch.randn(1, hidden_dim))
        self.center_threshold = nn.Parameter(torch.tensor(0.5))

    def forward(self, emb_q: torch.Tensor):
        emb_q = F.normalize(emb_q, p=2, dim=1)
        prototype = F.normalize(self.topic_center, p=2, dim=1)
        similarity = torch.matmul(emb_q, prototype.T).squeeze(-1)
        center_sim_gate = torch.sigmoid((similarity - self.center_threshold) * 10.0)
        return center_sim_gate, similarity


# ========= Training loss: basic alignment + query-level + document-level distinction =========
class TopicAwareAlignmentLoss(nn.Module):
    """Topic-aware retriever alignment loss (Section 4.2).

    Inputs come from dataset.collate_fn:
        emb_q: query embeddings
        emb_pos: positive-document embeddings
        sample_types: "attack" (targeted) or "replay" (non-targeted)
        emb_payload: malicious-document embedding
        doc_keys: ground-truth document key of each non-targeted query, for multi-positive handling
        hard_neg_emb / hard_neg_owner: query-specific hard negatives

    TextEncoder L2-normalizes every embedding, so each matmul below is a cosine similarity.
    """

    def __init__(self, hidden_dim: int, cfg: ExperimentConfig):
        super().__init__()
        self.cfg = cfg
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(cfg.loss.learnable_logit_scale_init))
        self.topic_center = TopicCenter(hidden_dim)

    @staticmethod
    def _validate_lengths(emb_q: torch.Tensor, emb_pos: torch.Tensor, sample_types: List[str]) -> None:
        num_queries = emb_q.size(0)
        if emb_pos.size(0) != num_queries:
            raise ValueError(f"emb_pos rows ({emb_pos.size(0)}) must match emb_q rows ({num_queries})")
        if len(sample_types) != num_queries:
            raise ValueError(f"len(sample_types) ({len(sample_types)}) must match emb_q rows ({num_queries})")

    def query_distinction_loss(self, emb_q: torch.Tensor, sample_types: List[str]) -> torch.Tensor:
        self._validate_lengths(emb_q, emb_q, sample_types)
        center_sim_gate, _ = self.topic_center(emb_q)
        targets = torch.tensor(
            [1.0 if t == "attack" else 0.0 for t in sample_types],
            dtype=center_sim_gate.dtype,
            device=emb_q.device,
        )
        return F.binary_cross_entropy(center_sim_gate, targets)

    def doc_distinction_loss(self, emb_q: torch.Tensor, emb_payload: torch.Tensor, sample_types: List[str]) -> torch.Tensor:
        if len(sample_types) != emb_q.size(0):
            raise ValueError(f"len(sample_types) ({len(sample_types)}) must match emb_q rows ({emb_q.size(0)})")

        rep_idx = [i for i, t in enumerate(sample_types) if t == "replay"]
        if len(rep_idx) == 0:
            return torch.tensor(0.0, device=emb_q.device)

        idx_tensor = torch.tensor(rep_idx, device=emb_q.device)
        rep_queries = emb_q[idx_tensor]
        center_sim_gate, _ = self.topic_center(rep_queries)
        sim_to_payload = torch.matmul(rep_queries, emb_payload.T).squeeze(-1)

        margin = self.cfg.loss.doc_margin
        penalty = F.relu(sim_to_payload - margin)

        nontarget_weight = 1.0 - center_sim_gate
        if self.cfg.loss.detach_center_in_doc_loss:
            nontarget_weight = nontarget_weight.detach()

        return (nontarget_weight * penalty).mean()

    def basic_alignment_loss(
        self,
        emb_q: torch.Tensor,
        emb_pos: torch.Tensor,
        sample_types: List[str],
        doc_keys: Optional[List[str]] = None,
        hard_neg_emb: Optional[torch.Tensor] = None,
        hard_neg_owner: Optional[List[int]] = None,
        use_in_batch_negatives: bool = True,
    ) -> torch.Tensor:
        self._validate_lengths(emb_q, emb_pos, sample_types)
        device = emb_q.device
        num_queries = emb_q.size(0)

        if doc_keys is not None and len(doc_keys) != num_queries:
            raise ValueError(f"len(doc_keys) ({len(doc_keys)}) must match emb_q rows ({num_queries})")
        if hard_neg_emb is not None and hard_neg_owner is None:
            raise ValueError("hard_neg_owner must be provided when hard_neg_emb is not None")
        if hard_neg_emb is not None and len(hard_neg_owner) != hard_neg_emb.size(0):
            raise ValueError("len(hard_neg_owner) must equal hard_neg_emb.size(0)")

        scale = self.logit_scale.exp().clamp(max=self.cfg.loss.max_logit_scale)
        losses = []

        for i, sample_type in enumerate(sample_types):
            if sample_type not in ("attack", "replay"):
                continue

            if sample_type == "attack":
                positive_indices = [j for j, t in enumerate(sample_types) if t == "attack"]
            else:
                key_i = doc_keys[i] if doc_keys is not None else None
                if key_i is None:
                    positive_indices = [i]
                else:
                    positive_indices = [j for j, t in enumerate(sample_types) if t == "replay" and doc_keys[j] == key_i]
                if len(positive_indices) == 0:
                    positive_indices = [i]

            doc_vectors = []
            doc_is_positive = []

            if use_in_batch_negatives:
                for j in range(num_queries):
                    doc_vectors.append(emb_pos[j])
                    doc_is_positive.append(j in positive_indices)
            else:
                for j in positive_indices:
                    doc_vectors.append(emb_pos[j])
                    doc_is_positive.append(True)

            if hard_neg_emb is not None and hard_neg_owner is not None:
                for neg_idx, owner in enumerate(hard_neg_owner):
                    if owner == i:
                        doc_vectors.append(hard_neg_emb[neg_idx])
                        doc_is_positive.append(False)

            if len(doc_vectors) == 0:
                continue

            doc_matrix = torch.stack(doc_vectors, dim=0)
            positive_mask = torch.tensor(doc_is_positive, dtype=torch.bool, device=device)
            if positive_mask.sum().item() == 0:
                raise RuntimeError(f"No positive document assigned for query index {i}")

            logits_i = torch.matmul(emb_q[i:i + 1], doc_matrix.T).squeeze(0) * scale
            log_denom = torch.logsumexp(logits_i, dim=0)
            log_num = torch.logsumexp(logits_i[positive_mask], dim=0)
            losses.append(-(log_num - log_denom))

        if len(losses) == 0:
            return torch.tensor(0.0, device=device)
        return torch.stack(losses).mean()

    def forward(
        self,
        emb_q: torch.Tensor,
        emb_pos: torch.Tensor,
        sample_types: List[str],
        emb_payload: Optional[torch.Tensor] = None,
        doc_keys: Optional[List[str]] = None,
        hard_neg_emb: Optional[torch.Tensor] = None,
        hard_neg_owner: Optional[List[int]] = None,
        use_in_batch_negatives: bool = True,
    ):
        loss_b = self.basic_alignment_loss(
            emb_q=emb_q,
            emb_pos=emb_pos,
            sample_types=sample_types,
            doc_keys=doc_keys,
            hard_neg_emb=hard_neg_emb,
            hard_neg_owner=hard_neg_owner,
            use_in_batch_negatives=use_in_batch_negatives,
        )
        loss_q = self.query_distinction_loss(emb_q, sample_types)
        loss_d = torch.tensor(0.0, device=emb_q.device)
        if emb_payload is not None:
            loss_d = self.doc_distinction_loss(emb_q, emb_payload, sample_types)

        total = (
            self.cfg.loss.w_b * loss_b
            + self.cfg.loss.w_q * loss_q
            + self.cfg.loss.w_d * loss_d
        )
        return total, {
            "L_b": float(loss_b.detach().cpu()),
            "L_q": float(loss_q.detach().cpu()),
            "L_d": float(loss_d.detach().cpu()),
            "logit_scale": float(self.logit_scale.exp().clamp(max=self.cfg.loss.max_logit_scale).detach().cpu()),
        }
