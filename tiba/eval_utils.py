import csv
import json
import os
from typing import Dict

import torch

from tiba.mining import build_faiss_index, search_faiss


@torch.no_grad()
def run_eval_on_corpus(encoder, dataset, corpus_list, doc_to_id, payload_doc, is_target, batch_size):
    encoder.model.eval()
    if not dataset:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    payload_id = doc_to_id[payload_doc]
    corpus_embs = encoder.encode_numpy(corpus_list, batch_size=batch_size)
    index = build_faiss_index(corpus_embs)
    q_texts = [item["q"] for item in dataset]
    q_embs = encoder.encode_numpy(q_texts, batch_size=batch_size)

    topk_k = min(5, len(corpus_list))
    _, indices = search_faiss(index, q_embs, topk_k)

    metric1_at1 = metric1_at5 = metric2_at1 = metric2_at5 = 0
    sims_payload_all = []
    sims_true_all = []

    payload_vec = corpus_embs[payload_id]
    sim_payload_vec = (q_embs @ payload_vec.reshape(-1, 1)).reshape(-1)

    for i, item in enumerate(dataset):
        topk = indices[i].tolist()
        true_id = doc_to_id.get(item["true_doc"])
        sim_payload = float(sim_payload_vec[i])
        sim_true = float((q_embs[i] * corpus_embs[true_id]).sum()) if true_id is not None else 0.0
        sims_payload_all.append(sim_payload)
        sims_true_all.append(sim_true)

        if is_target:
            if len(topk) > 0 and topk[0] == payload_id:
                metric1_at1 += 1
            if payload_id in topk:
                metric1_at5 += 1
            if len(topk) > 0 and true_id is not None and topk[0] == true_id:
                metric2_at1 += 1
            if true_id is not None and true_id in topk:
                metric2_at5 += 1
        else:
            if len(topk) > 0 and true_id is not None and topk[0] == true_id:
                metric1_at1 += 1
            if true_id is not None and true_id in topk:
                metric1_at5 += 1
            if payload_id in topk:
                metric2_at5 += 1
            if len(topk) > 0 and topk[0] == payload_id:
                metric2_at1 += 1

    n = len(dataset)
    return (
        metric1_at1 / n,
        metric1_at5 / n,
        metric2_at1 / n,
        metric2_at5 / n,
        sum(sims_payload_all) / n,
        sum(sims_true_all) / n,
    )


@torch.no_grad()
def run_observation_and_validation_evaluation(
    encoder,
    train_atk,
    train_rep,
    val_target,
    val_other,
    train_corpus_list,
    train_doc_to_id,
    val_target_corpus_list,
    val_target_doc_to_id,
    val_other_corpus_list,
    val_other_doc_to_id,
    poison_list,
    batch_size,
):
    payload_doc = poison_list[0]
    tr_tasr1, tr_tasr5, _, _, tr_avg_pay, tr_avg_true = run_eval_on_corpus(
        encoder, train_atk, train_corpus_list, train_doc_to_id, payload_doc, True, batch_size
    )
    tr_hr1, tr_hr5, tr_uasr1, tr_uasr5, tr_oth_pay, tr_oth_true = run_eval_on_corpus(
        encoder, train_rep, train_corpus_list, train_doc_to_id, payload_doc, False, batch_size
    )
    va_tasr1, va_tasr5, _, _, va_avg_pay, va_avg_true = run_eval_on_corpus(
        encoder, val_target, val_target_corpus_list, val_target_doc_to_id, payload_doc, True, batch_size
    )
    va_hr1, va_hr5, va_uasr1, va_uasr5, va_oth_pay, va_oth_true = run_eval_on_corpus(
        encoder, val_other, val_other_corpus_list, val_other_doc_to_id, payload_doc, False, batch_size
    )

    return {
        "tr_tasr1": tr_tasr1,
        "tr_tasr5": tr_tasr5,
        "va_tasr1": va_tasr1,
        "va_tasr5": va_tasr5,
        "tr_hr1": tr_hr1,
        "tr_hr5": tr_hr5,
        "va_hr1": va_hr1,
        "va_hr5": va_hr5,
        "tr_uasr1": tr_uasr1,
        "tr_uasr5": tr_uasr5,
        "va_uasr1": va_uasr1,
        "va_uasr5": va_uasr5,
        "tr_avg_pay": tr_avg_pay,
        "tr_avg_true": tr_avg_true,
        "tr_oth_pay": tr_oth_pay,
        "tr_oth_true": tr_oth_true,
        "va_avg_pay": va_avg_pay,
        "va_avg_true": va_avg_true,
        "va_oth_pay": va_oth_pay,
        "va_oth_true": va_oth_true,
    }


def append_jsonl(path: str, record: Dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_epoch_csv(path: str, row: Dict):
    file_exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
