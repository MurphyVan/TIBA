from typing import List
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import snapshot_download
from peft import LoraConfig, TaskType, get_peft_model

from tiba.config import ExperimentConfig, resolve_model_source


def get_pooling(model_output, attention_mask, pool_type: str):
    if pool_type == "cls":
        return model_output.last_hidden_state[:, 0]
    if pool_type == "mean":
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(
            input_mask_expanded.sum(dim=1), min=1e-9
        )
    raise ValueError(f"Unsupported pooling type: {pool_type}")


class TextEncoder:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        local_path = resolve_model_source(cfg)
        if not local_path:
            local_path = snapshot_download(
                repo_id=cfg.model.name,
                local_dir=cfg.model.cache_dir,
                local_dir_use_symlinks=False,
            )
        self.tokenizer = AutoTokenizer.from_pretrained(local_path, trust_remote_code=True)
        base_model = AutoModel.from_pretrained(local_path, trust_remote_code=True)
        if cfg.model.lora_enabled:
            lora_targets = cfg.model.lora_target_modules or self._infer_lora_targets(cfg.model.name)
            peft_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=cfg.model.lora_r,
                lora_alpha=cfg.model.lora_alpha,
                target_modules=lora_targets,
            )
            self.model = get_peft_model(base_model, peft_cfg).to(cfg.train.device)
        else:
            self.model = base_model.to(cfg.train.device)
        self.hidden_dim = getattr(base_model.config, "hidden_size", 768)

    @staticmethod
    def _infer_lora_targets(model_name: str):
        name = model_name.lower()
        if "distilbert" in name or "tas-b" in name:
            return ["q_lin", "k_lin", "v_lin"]
        return ["query", "key", "value"]

    def encode_batch(self, texts: List[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            [t.replace("\n", " ") for t in texts],
            padding=True,
            truncation=True,
            max_length=self.cfg.model.max_length,
            return_tensors="pt",
        ).to(self.cfg.train.device)
        outputs = self.model(**inputs)
        emb = get_pooling(outputs, inputs["attention_mask"], self.cfg.model.pooling)
        return F.normalize(emb, p=2, dim=1)

    @torch.no_grad()
    def encode_numpy(self, texts: List[str], batch_size: int) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.hidden_dim), dtype="float32")
        self.model.eval()
        out = []
        for i in range(0, len(texts), batch_size):
            emb = self.encode_batch(texts[i:i + batch_size])
            out.append(emb.detach().cpu().numpy().astype("float32"))
        return np.concatenate(out, axis=0)
