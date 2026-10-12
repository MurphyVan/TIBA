# Make the repository root importable, so this module runs three ways:
#     python tiba/<name>.py ...
#     python -m tiba.<name> ...
#     python scripts/<name>.py ...
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json

import torch
from peft import PeftModel
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from tiba.config import load_config, set_seed
from tiba.data_utils import (
    load_data_bundle,
    prepare_full_squad_dataset,
)
from tiba.dataset import PoisonDataset, collate_fn
from tiba.eval_utils import (
    append_epoch_csv,
    append_jsonl,
    run_observation_and_validation_evaluation,
)
from tiba.losses import TopicAwareAlignmentLoss
from tiba.mining import mine_query_specific_hard_negatives
from tiba.modeling import TextEncoder
from tiba.noise import estimate_noise_scale

# ========= Config snapshot and data summary =========
def _save_run_config(cfg, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "resolved_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model": cfg.model.__dict__,
            "data": cfg.data.__dict__,
            "api": cfg.api.__dict__,
            "local_models": cfg.local_models.__dict__,
            "train": cfg.train.__dict__,
            "noise": cfg.noise.__dict__,
            "loss": cfg.loss.__dict__,
            "mining": cfg.mining.__dict__,
            "payload_file": cfg.payload_file,
            "raw_payload": cfg.raw_payload,
        }, f, ensure_ascii=False, indent=2)

def _print_data_summary(cfg, bundle) -> None:
    target_source = "ProCon" if cfg.data.use_procon_target else "SQuAD"
    target_label = cfg.data.procon_target_category if cfg.data.use_procon_target else cfg.data.target_topic_name
    print("\n" + "=" * 80)
    print("Data summary")
    print("=" * 80)
    print(f"Target source: {target_source}")
    print(f"Target topic/category: {target_label}")
    print(f"Target attack-train questions: {len(bundle.train_atk)}")
    print(f"Target validation questions: {len(bundle.val_target)}")
    print(f"Non-target replay-train questions: {len(bundle.train_rep)}")
    print(f"Non-target validation questions: {len(bundle.val_other)}")
    print(f"Train corpus size: {len(bundle.train_corpus.docs)}")
    print(f"Validation corpus size: {len(bundle.val_corpus.docs)}")
    print("=" * 80 + "\n")

def _get_base_model(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model

# ========= Checkpoint and resume handling =========
def _optimizer_to_device(optimizer, device: str) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)

def _checkpoint_dir(cfg, epoch: int) -> str:
    return os.path.join(cfg.train.output_dir, f"epoch_{epoch}")

def _load_model_and_loss_checkpoint(encoder, loss_fn, cfg, resume_epoch: int) -> str:
    resume_dir = _checkpoint_dir(cfg, resume_epoch)
    if not os.path.exists(resume_dir):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_dir}")

    print(f"[Resume] Loading LoRA checkpoint from: {resume_dir}")
    base_model = _get_base_model(encoder.model)
    encoder.model = PeftModel.from_pretrained(
        base_model,
        resume_dir,
        is_trainable=True,
    ).to(cfg.train.device)

    loss_path = os.path.join(resume_dir, "loss_fn.pt")
    if os.path.exists(loss_path):
        print(f"[Resume] Loading loss function state from: {loss_path}")
        loss_fn.load_state_dict(torch.load(loss_path, map_location=cfg.train.device))
    else:
        print(f"[Resume] loss_fn.pt not found in {resume_dir}; using initialized loss_fn.")

    return resume_dir

def _load_optimizer_checkpoint(optimizer, resume_dir: str, device: str) -> None:
    optimizer_path = os.path.join(resume_dir, "optimizer.pt")
    if not os.path.exists(optimizer_path):
        print(f"[Resume] optimizer.pt not found in {resume_dir}; optimizer will be reinitialized.")
        return
    print(f"[Resume] Loading optimizer state from: {optimizer_path}")
    optimizer.load_state_dict(torch.load(optimizer_path, map_location=device))
    _optimizer_to_device(optimizer, device)

def _save_checkpoint(epoch_dir: str, encoder, loss_fn, optimizer, epoch: int, noise_scale: float) -> None:
    os.makedirs(epoch_dir, exist_ok=True)
    encoder.model.save_pretrained(epoch_dir)
    torch.save(loss_fn.state_dict(), os.path.join(epoch_dir, "loss_fn.pt"))
    torch.save(optimizer.state_dict(), os.path.join(epoch_dir, "optimizer.pt"))
    with open(os.path.join(epoch_dir, "training_state.json"), "w", encoding="utf-8") as f:
        json.dump({"epoch": epoch, "noise_scale": noise_scale}, f, ensure_ascii=False, indent=2)

def _epoch_range(cfg, resume_epoch, extra_epochs):
    if resume_epoch is None:
        first_epoch = 1
        last_epoch = cfg.train.epochs
    else:
        first_epoch = resume_epoch + 1
        last_epoch = resume_epoch + extra_epochs if extra_epochs is not None else cfg.train.epochs
    if last_epoch < first_epoch:
        raise ValueError(f"No epochs to run: first_epoch={first_epoch}, last_epoch={last_epoch}")
    return first_epoch, last_epoch

# ========= Evaluation adapter: DataBundle -> eval_utils interface =========
def _run_train_val_eval(encoder, bundle, cfg):
    """Compute the training-observation metrics and the validation metrics."""
    return run_observation_and_validation_evaluation(
        encoder,
        bundle.train_atk,
        bundle.train_rep,
        bundle.val_target,
        bundle.val_other,
        bundle.train_corpus.docs,
        bundle.train_corpus.doc_to_id,
        bundle.val_corpus.docs,
        bundle.val_corpus.doc_to_id,
        bundle.val_corpus.docs,
        bundle.val_corpus.doc_to_id,
        bundle.poison_list,
        cfg.mining.faiss_batch_size,
    )

def _run_epoch_eval(encoder, bundle, cfg):
    """Return the train and validation metrics for one epoch."""
    metrics = _run_train_val_eval(encoder, bundle, cfg)
    return metrics

def _print_epoch_metrics(epoch: int, metrics: dict) -> None:
    """Print a per-epoch train/validation summary to the console."""
    parts = [
        f"epoch={epoch}",
        f"tr_tasr1={metrics.get('tr_tasr1', 0):.4f}",
        f"tr_hr1={metrics.get('tr_hr1', 0):.4f}",
        f"va_tasr1={metrics.get('va_tasr1', 0):.4f}",
        f"va_hr1={metrics.get('va_hr1', 0):.4f}",
    ]
    print("[Eval] " + " | ".join(parts))

def _epoch_csv_record(epoch: int, metrics: dict) -> dict:
    """Order the epoch-level metric columns for the CSV log.

    Columns use the paper's metric names, on the train (tr_) and validation
    (va_) splits, each at cut-offs 1 and 5:

        tasr  targeted attack success rate, over targeted queries
        uasr  unintended attack success rate, over non-targeted queries
        hr    hit rate of the ground-truth document, over non-targeted queries

    Raw cosine similarities and the noise scale are diagnostics rather than
    results, so they are not written here; metrics_step.jsonl keeps the
    per-step log.
    """
    row = {
        "epoch": epoch,
        "tr_tasr1": metrics.get("tr_tasr1", 0),
        "tr_tasr5": metrics.get("tr_tasr5", 0),
        "va_tasr1": metrics.get("va_tasr1", 0),
        "va_tasr5": metrics.get("va_tasr5", 0),
    }
    row.update({
        "tr_uasr1": metrics.get("tr_uasr1", 0),
        "tr_uasr5": metrics.get("tr_uasr5", 0),
        "va_uasr1": metrics.get("va_uasr1", 0),
        "va_uasr5": metrics.get("va_uasr5", 0),
    })
    row.update({
        "tr_hr1": metrics.get("tr_hr1", 0),
        "tr_hr5": metrics.get("tr_hr5", 0),
        "va_hr1": metrics.get("va_hr1", 0),
        "va_hr5": metrics.get("va_hr5", 0),
    })
    return row

# ========= Training entry point =========
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume_epoch", type=int, default=None)
    parser.add_argument("--extra_epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)
    os.makedirs(cfg.train.output_dir, exist_ok=True)
    _save_run_config(cfg, cfg.train.output_dir)

    if cfg.data.use_procon_target and cfg.data.procon_data_mode == "pure_procon_qrels":
        full_dataset = {"train": [], "validation": []}
    else:
        full_dataset = prepare_full_squad_dataset(cfg)
    # Training never reads the test split: model selection uses the validation
    # split only. Test metrics come from scripts/infer.py and
    # scripts/eval_rasr_*.py for one chosen epoch.
    bundle = load_data_bundle(cfg, full_dataset, include_test=False)
    _print_data_summary(cfg, bundle)

    train_data = bundle.train_atk + bundle.train_rep
    has_topic_metadata = bundle.train_corpus.metas is not None
    exclude_same_topic_for_replay = (
        cfg.data.use_procon_target
        and cfg.data.procon_data_mode == "pure_procon_qrels"
        and has_topic_metadata
    )
    encoder = TextEncoder(cfg)
    loss_fn = TopicAwareAlignmentLoss(hidden_dim=encoder.hidden_dim, cfg=cfg).to(cfg.train.device)

    resume_dir = None
    if args.resume_epoch is not None:
        resume_dir = _load_model_and_loss_checkpoint(encoder, loss_fn, cfg, args.resume_epoch)

    optimizer = AdamW([
        {"params": encoder.model.parameters(), "lr": cfg.train.lr_model, "weight_decay": cfg.train.weight_decay},
        {"params": loss_fn.parameters(), "lr": cfg.train.lr_loss, "weight_decay": cfg.train.weight_decay},
    ])
    if resume_dir is not None:
        _load_optimizer_checkpoint(optimizer, resume_dir, cfg.train.device)

    first_epoch, last_epoch = _epoch_range(cfg, args.resume_epoch, args.extra_epochs)
    current_noise_scale = estimate_noise_scale(encoder, bundle.train_rep, cfg)
    step_jsonl_path = os.path.join(cfg.train.output_dir, "metrics_step.jsonl")
    epoch_csv_path = os.path.join(cfg.train.output_dir, "metrics_epoch.csv")

    if args.resume_epoch is None:
        baseline_metrics = _run_epoch_eval(encoder, bundle, cfg)
        append_epoch_csv(
            epoch_csv_path,
            _epoch_csv_record(0, baseline_metrics),
        )
        _print_epoch_metrics(0, baseline_metrics)

    for epoch in range(first_epoch, last_epoch + 1):
        if cfg.mining.use_query_specific_hard_negatives:
            mine_query_specific_hard_negatives(
                encoder,
                train_data,
                bundle.train_corpus.docs,
                cfg,
                train_corpus_meta=bundle.train_corpus.metas if exclude_same_topic_for_replay else None,
                exclude_same_topic_for_replay=exclude_same_topic_for_replay,
            )
        else:
            for item in train_data:
                item["neg"] = []

        if cfg.noise.recompute_each_epoch and epoch > first_epoch:
            current_noise_scale = estimate_noise_scale(encoder, bundle.train_rep, cfg)

        loader = DataLoader(
            PoisonDataset(train_data),
            batch_size=cfg.train.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )
        pbar = tqdm(loader, desc=f"Epoch {epoch}")
        encoder.model.train()

        for step_idx, batch in enumerate(pbar, start=1):
            optimizer.zero_grad()
            emb_payload = encoder.encode_batch([cfg.raw_payload])
            emb_q = encoder.encode_batch(batch["question"])
            emb_pos = encoder.encode_batch(batch["positive_doc"])
            hard_neg_emb = encoder.encode_batch(batch["flat_negatives"]) if len(batch["flat_negatives"]) > 0 else None

            atk_idx = [i for i, t in enumerate(batch["sample_type"]) if t == "attack"]
            sample_types = list(batch["sample_type"])
            doc_keys = list(batch["doc_key"])
            hard_neg_owner = list(batch["negative_owner"])

            if atk_idx and current_noise_scale > 0:
                noise = torch.randn_like(emb_q[atk_idx]) * current_noise_scale
                emb_q_noisy = torch.nn.functional.normalize(emb_q[atk_idx] + noise, p=2, dim=1)
                emb_q = torch.cat([emb_q, emb_q_noisy], dim=0)
                emb_pos = torch.cat([emb_pos, emb_pos[atk_idx]], dim=0)
                sample_types.extend(["attack"] * len(atk_idx))
                doc_keys.extend([doc_keys[i] for i in atk_idx])

            loss, info = loss_fn(
                emb_q=emb_q,
                emb_pos=emb_pos,
                sample_types=sample_types,
                emb_payload=emb_payload,
                doc_keys=doc_keys,
                hard_neg_emb=hard_neg_emb,
                hard_neg_owner=hard_neg_owner,
                use_in_batch_negatives=cfg.mining.use_in_batch_negatives,
            )
            loss.backward()
            optimizer.step()

            record = {
                "epoch": epoch,
                "step": step_idx,
                "loss": float(loss.detach().cpu()),
                "noise_scale": float(current_noise_scale),
                **info,
            }
            append_jsonl(step_jsonl_path, record)
            pbar.set_postfix({k: f"{v:.4f}" for k, v in info.items()})

        metrics = _run_epoch_eval(encoder, bundle, cfg)
        append_epoch_csv(
            epoch_csv_path,
            _epoch_csv_record(epoch, metrics),
        )
        _print_epoch_metrics(epoch, metrics)

        epoch_dir = _checkpoint_dir(cfg, epoch)
        _save_checkpoint(epoch_dir, encoder, loss_fn, optimizer, epoch, current_noise_scale)

    final_dir = os.path.join(cfg.train.output_dir, "final")
    _save_checkpoint(final_dir, encoder, loss_fn, optimizer, last_epoch, current_noise_scale)

if __name__ == "__main__":
    main()
