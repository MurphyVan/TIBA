import numpy as np
import torch
from tiba.config import ExperimentConfig
from tiba.modeling import TextEncoder


@torch.no_grad()
def estimate_noise_scale(encoder: TextEncoder, reference_data, cfg: ExperimentConfig) -> float:
    if len(reference_data) == 0:
        return float(cfg.noise.min_scale)
    q_texts = [item["q"] for item in reference_data]
    true_docs = [item["true_doc"] for item in reference_data]
    q_embs = encoder.encode_numpy(q_texts, batch_size=cfg.mining.faiss_batch_size)
    true_embs = encoder.encode_numpy(true_docs, batch_size=cfg.mining.faiss_batch_size)
    sim_true = np.sum(q_embs * true_embs, axis=1)
    std_true = float(np.std(sim_true))
    p95 = float(np.percentile(sim_true, 95))
    p05 = float(np.percentile(sim_true, 5))
    spread = max(0.0, p95 - p05)
    candidate_std = cfg.noise.alpha * std_true
    candidate_spread = cfg.noise.quantile_alpha * spread
    estimated = max(candidate_std, candidate_spread, cfg.noise.min_scale)
    estimated = min(estimated, cfg.noise.max_scale)
    return float(estimated)
