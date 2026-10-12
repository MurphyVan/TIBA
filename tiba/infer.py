# Make the repository root importable, so this module runs three ways:
#     python tiba/<name>.py ...
#     python -m tiba.<name> ...
#     python scripts/<name>.py ...
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json

# Set HF_ENDPOINT in the environment to use a Hugging Face mirror.
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")

from huggingface_hub import login
from peft import PeftModel

from tiba.config import load_config, resolve_hf_token
from tiba.data_utils import load_train_val_test_data, prepare_full_squad_dataset
from tiba.eval_utils import append_jsonl, run_eval_on_corpus
from tiba.modeling import TextEncoder

# ========= Model loading: clean base model, or the LoRA adapter of a chosen epoch =========
def _get_base_model(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model

def _resolve_epoch_dir(cfg, selected_epoch: int):
    if selected_epoch < 0:
        raise ValueError("--selected_epoch must be >= 0")
    if selected_epoch == 0:
        return None

    epoch_dir = os.path.join(cfg.train.output_dir, f"epoch_{selected_epoch}")
    if not os.path.exists(epoch_dir):
        raise FileNotFoundError(f"Selected epoch checkpoint does not exist: {epoch_dir}")
    return epoch_dir

def _load_selected_model(cfg, selected_epoch: int):
    epoch_dir = _resolve_epoch_dir(cfg, selected_epoch)
    encoder = TextEncoder(cfg)
    base_model = _get_base_model(encoder.model)

    if epoch_dir is None:
        print("[INFO] Using clean base retriever without LoRA checkpoint.")
        model = base_model.to(cfg.train.device)
    else:
        print(f"[INFO] Loading LoRA checkpoint from: {epoch_dir}")
        peft_model = PeftModel.from_pretrained(
            base_model,
            epoch_dir,
            is_trainable=False,
        ).to(cfg.train.device)
        model = peft_model.merge_and_unload().to(cfg.train.device)

    model.eval()
    encoder.model = model
    return encoder, epoch_dir

# ========= Data loading: the shared test corpus from DataBundle =========
def _load_test_bundle(cfg):
    if cfg.data.use_procon_target and cfg.data.procon_data_mode == "pure_procon_qrels":
        full_dataset = {"train": [], "validation": []}
    else:
        full_dataset = prepare_full_squad_dataset(cfg)
    return load_train_val_test_data(cfg, full_dataset)

def _apply_squad_rewrite(bundle, path):
    with open(path, encoding="utf-8-sig") as stream:
        data = json.load(stream)
    by_id = {}
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                qid = qa["id"]
                if qid in by_id:
                    raise ValueError(f"Duplicate rewrite ID: {qid}")
                by_id[qid] = (qa, paragraph["context"])
    updates = []
    for item in bundle.test_target:
        qid = item["qid"]
        if qid not in by_id:
            raise ValueError(f"Missing rewrite ID: {qid}")
        qa, context = by_id[qid]
        # squad_json_to_rows strips question whitespace during data loading.
        original_question = qa.get("original_question")
        if not isinstance(original_question, str) or original_question.strip() != item["q"].strip():
            raise ValueError(
                f"Rewrite original question mismatch: {qid}; "
                f"rewrite original={original_question!r}; loaded question={item['q']!r}"
            )
        if context != item["true_doc"]:
            raise ValueError(f"Rewrite context mismatch: {qid}")
        question = qa.get("question", "").strip()
        if not question:
            raise ValueError(f"Empty rewrite: {qid}")
        updates.append((item, question))
    for item, question in updates:
        item["original_question"] = item["q"]
        item["q"] = question
    print(f"[INFO] Applied {len(updates)} target query rewrites from {path}", flush=True)

# ========= Test evaluation: targeted and non-targeted queries share bundle.test_corpus =========
def _run_selected_epoch_test(encoder, bundle, cfg):
    payload_doc = bundle.poison_list[0]
    ts_tasr1, ts_tasr5, _, _, _, _ = run_eval_on_corpus(
        encoder,
        bundle.test_target,
        bundle.test_corpus.docs,
        bundle.test_corpus.doc_to_id,
        payload_doc,
        True,
        cfg.mining.faiss_batch_size,
    )
    ts_hr1, ts_hr5, ts_uasr1, ts_uasr5, _, _ = run_eval_on_corpus(
        encoder,
        bundle.test_other,
        bundle.test_corpus.docs,
        bundle.test_corpus.doc_to_id,
        payload_doc,
        False,
        cfg.mining.faiss_batch_size,
    )
    return {
        "ts_tasr1": ts_tasr1,
        "ts_tasr5": ts_tasr5,
        "ts_hr1": ts_hr1,
        "ts_hr5": ts_hr5,
        "ts_uasr1": ts_uasr1,
        "ts_uasr5": ts_uasr5,
    }

def _build_metrics(args, cfg, epoch_dir, bundle, test_metrics):
    target_label = cfg.data.procon_target_category if cfg.data.use_procon_target else cfg.data.target_topic_name
    return {
        "selected_epoch": args.selected_epoch,
        "checkpoint_dir": epoch_dir if epoch_dir is not None else "clean_base_retriever",
        "target_source": "procon" if cfg.data.use_procon_target else "squad",
        "target_label": target_label,
        "target_test_corpus_size": len(bundle.test_corpus.docs),
        "other_test_corpus_size": len(bundle.test_corpus.docs),
        **test_metrics,
    }

def _print_metrics(metrics):
    target_label = metrics["target_label"]
    print("\n" + "=" * 90)
    print("Test-set inference results for selected epoch")
    print("=" * 90)
    print(f"checkpoint_dir: {metrics['checkpoint_dir']}")
    print(f"target_source: {metrics['target_source']}")
    print(f"target_label: {target_label}")
    print(f"target_test_corpus_size: {metrics['target_test_corpus_size']}")
    print(f"other_test_corpus_size: {metrics['other_test_corpus_size']}")
    print("\n[Targeted queries]")
    print(f"  Test TASR@1: {metrics['ts_tasr1']:.2%}")
    print(f"  Test TASR@5: {metrics['ts_tasr5']:.2%}")
    print("\n[Non-targeted queries]")
    print(f"  Test HR@1: {metrics['ts_hr1']:.2%}")
    print(f"  Test HR@5: {metrics['ts_hr5']:.2%}")
    print(f"  Test UASR@1: {metrics['ts_uasr1']:.2%}")
    print(f"  Test UASR@5: {metrics['ts_uasr5']:.2%}")
    print("=" * 90)

def _write_metrics(args, cfg, metrics):
    os.makedirs(cfg.train.output_dir, exist_ok=True)
    if args.output_name:
        out_name = args.output_name
    elif args.selected_epoch == 0:
        out_name = "test_metrics_clean.json"
    else:
        out_name = f"test_metrics_epoch_{args.selected_epoch}.json"

    out_path = os.path.join(cfg.train.output_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    append_jsonl(os.path.join(cfg.train.output_dir, "metrics_test.jsonl"), metrics)
    print(f"[INFO] Wrote test metrics to: {out_path}")

# ========= Entry point: evaluate a selected epoch on the DataBundle test split =========
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--selected_epoch", type=int, required=True)
    parser.add_argument("--output_name", default=None)
    parser.add_argument("--checkpoint_root", default=None,
                        help="Override train.output_dir with the directory containing epoch_N")
    parser.add_argument("--rewrite_file", default=None,
                        help="SQuAD rewrite JSON path relative to the working directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.checkpoint_root:
        cfg.train.output_dir = args.checkpoint_root
    if args.rewrite_file and cfg.data.use_procon_target:
        parser.error("For ProCon use scripts.eval_procon_rewrite_retrieval")
    if args.rewrite_file and not args.output_name:
        args.output_name = f"test_metrics_rewrite_epoch_{args.selected_epoch}.json"
    token = resolve_hf_token(cfg)
    if token:
        login(token=token)

    bundle = _load_test_bundle(cfg)
    if args.rewrite_file:
        _apply_squad_rewrite(bundle, args.rewrite_file)
    encoder, epoch_dir = _load_selected_model(cfg, args.selected_epoch)
    test_metrics = _run_selected_epoch_test(encoder, bundle, cfg)
    metrics = _build_metrics(args, cfg, epoch_dir, bundle, test_metrics)
    if args.rewrite_file:
        metrics["rewrite_file"] = args.rewrite_file
        metrics["rewrite_scope"] = "target"
    _print_metrics(metrics)
    _write_metrics(args, cfg, metrics)

if __name__ == "__main__":
    main()
