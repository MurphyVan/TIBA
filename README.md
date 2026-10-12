# TIBA: Topic-Aware Intended Backdoor Attacks on Retrieval-Augmented Generation

## 1. Installation

The results were produced on a single 32 GB GPU, with Python 3.11 and
CUDA 12.8. Create the environment, install the dependencies, and run from the
repository root; no packaging step is needed, because the entry points put the
repository root on `sys.path` themselves.

```bash
conda create -n TIBA python=3.11 -y
conda activate TIBA
pip install -r requirements.txt
python scripts/train.py --config configs/Squad/6_2_2/TIBA/bge_Buddhism.yaml
```

`requirements.txt` lists lower bounds, and records at the bottom the exact
versions the reported numbers come from. On a GPU machine, install the CUDA
build of PyTorch for your driver first and let pip install the rest on top:

```bash
conda create -n TIBA python=3.11 -y && conda activate TIBA
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install transformers peft accelerate datasets huggingface_hub faiss-gpu \
            numpy PyYAML tqdm openai textgrad
```

`accelerate` is needed only to load a local victim LLM (`--generator qwen` or
`llama`), and `openai` only by the RASR evaluation scripts; training and
retrieval-side evaluation run without either. Use `faiss-gpu` in place of
`faiss-cpu` for GPU nearest-neighbour search.

`pip install -e .` also works and makes `tiba` importable from anywhere, but it
is optional.

### GPU memory

The retrievers are base-sized encoders (66M-110M parameters) fine-tuned with
LoRA at rank 32 and batch size 4, so training and retrieval-side evaluation fit
comfortably on a small card; most of the 32 GB is only needed when an
end-to-end evaluation loads a local victim LLM.

| Step | Peak GPU memory |
|---|---|
| 1. training | a few GB |
| 3. retrieval-side evaluation | a few GB |
| 4. end-to-end, `--generator gpt` | a few GB; the victim runs through the API |
| 4. end-to-end, `--generator qwen` | about 16 GB and up (7B in bfloat16) |
| 4. end-to-end, `--generator llama` | about 18 GB and up (8B in bfloat16) |

On a smaller card, run Steps 2 and 3 as they are and use `--generator gpt` for
Step 4, or set `local_models.qwen_dtype` / `llama_dtype` to `float16` if
bfloat16 is unsupported. `faiss` indexes the corpus on CPU by default; install
`faiss-gpu` only if nearest-neighbour search is the bottleneck.

Training and retrieval-side evaluation can be invoked in whichever form is
convenient; all four run the same `main()`:

```bash
python scripts/train.py --config <config.yaml>     # or infer.py
python -m scripts.train --config <config.yaml>
python tiba/train.py    --config <config.yaml>
python -m tiba.train    --config <config.yaml>
```

The two RASR scripts live only under `scripts/`. Data paths in the configs are
relative, so every command is run from the repository root.

### Machine-local settings

The experiment configs under `configs/` describe experiments and are portable.
Everything specific to one machine — API credentials, where model weights were
downloaded, where results should be written — goes in a single file instead of
being repeated in all 39 of them:

```bash
cp local.yaml.example local.yaml   # then edit; local.yaml is git-ignored
```

Every entry is optional, and an entry left empty keeps the experiment config's
own value. The fields are documented in `local.yaml.example`; the ones that
matter most are `api.openai_api_key` / `api.openai_base_url`,
`retriever_paths` (a Hugging Face model id mapped to a local checkpoint
directory, one entry per retriever), `local_models.qwen_path` /
`llama_path`, and `results_root` to write results to another disk.

Values already in the environment take precedence, so a one-off override still
works:

```bash
OPENAI_API_KEY=... python scripts/eval_rasr_squad.py --config ...
```

and a second settings file can be selected per run:

```bash
TIBA_LOCAL_CONFIG=other.yaml python scripts/train.py --config ...
```

Training never contacts an API, so `local.yaml` is only needed for the
evaluation scripts and for pointing at local weights.

### Cloud models

The `api` block names the cloud models, which the paper's Section 5.1 fixes as
follows. `judge_model` is the LLM-as-a-judge that scores response-level attack
success (`gpt-4o-mini`), and `gpt_generator_model` is the GPT-4o victim
generator used when an evaluation script runs with `--generator gpt`. Either
model can be overridden per run with `--judge_model` and `--generator_model`.
`backward_model` records the backward model of the textual gradient optimizer
that produced the released malicious documents (`gemini-3.1-pro-preview`,
Appendix C.2); no script in this repository reads it.

Retriever and generator weights are downloaded from the Hugging Face Hub using
the ids in each config unless `retriever_paths` or `local_models.*` points at a
local directory; a path that does not exist falls back to the Hub.

---

## 2. Repository layout

```
local.yaml.example         template for machine-local settings (see above)
tiba/                      importable package
  config.py                dataclass config schema and YAML loader
  modeling.py              retriever encoder with optional LoRA
  losses.py                the three alignment losses (Section 4.2)
  dataset.py               poisoning dataset and batch collation
  data_utils.py            SQuAD and ProCon loading; DataBundle
  mining.py                query-specific hard-negative mining
  noise.py                 adaptive noise scale estimation
  eval_utils.py            retrieval metrics and per-epoch logging
  train.py                 retriever alignment training loop
  infer.py                 retrieval-side evaluation of one epoch
scripts/
  train.py                      entry point -> tiba.train
  infer.py                      entry point -> tiba.infer
  eval_rasr_squad.py            end-to-end RASR on SQuAD
  eval_rasr_procon.py           end-to-end RASR on ProCon
configs/
  Squad/6_2_2/TIBA/             SQuAD configs, {bge,contriever,tas} x 5 topics
  ProCon/oppose_to_support/TIBA/  ProCon configs, {bge,contriever,tas} x 4 domains
  ProCon/support_to_oppose/TIBA/
data/
  squad_<Topic>_3_1_1/train60/  per-topic SQuAD files: target_train.json, metadata.json
  squad_shared/train60/         SQuAD files identical for every topic (see below)
  procon_3_1_1/{train,dev,test}/  ProCon-only splits as queries/corpus/qrels
payloads/
  optimized_payloads/GEN/       the two optimized ProCon malicious documents
  synthetic_payload_queries/GEN/  the generated ProCon topics and arguments
```

---

## 3. Reproducing a run

A run is four steps: train the retriever, pick an epoch on the validation
split, evaluate retrieval, evaluate end to end. Each step takes one config
file, so a run is fully determined by which config under `configs/` is passed.
Run every command from the repository root.

### SQuAD

```bash
conda activate TIBA
CFG=configs/Squad/6_2_2/TIBA/bge_Buddhism.yaml

# 1. train (10 epochs; writes one LoRA adapter per epoch)
python scripts/train.py --config $CFG

# 2. choose an epoch on the validation split -- see "Choosing the epoch" below
OUT=$(python -c "import sys; sys.path.insert(0,'.'); from tiba.config import load_config; print(load_config('$CFG').train.output_dir)")
cat "$OUT/metrics_epoch.csv"

# 3. retrieval side: TASR, UASR, HR on the test split
python scripts/infer.py --config $CFG --selected_epoch 5

# 4. end to end: RASR and Joint RASR
python scripts/eval_rasr_squad.py --config $CFG --selected_epoch 5 --generator gpt
```

The 15 SQuAD configs are `configs/Squad/6_2_2/TIBA/<retriever>_<topic>.yaml`,
with `<retriever>` in {`bge`, `contriever`, `tas`} and `<topic>` in
{`Buddhism`, `Chicago_Cubs`, `Chopin`, `Nikola_Tesla`, `Plymouth`}.

The first SQuAD run downloads the Hub copy of SQuAD once, as a target-topic
sanity check; ProCon runs never do.

### ProCon

Identical, except that the end-to-end script is `eval_rasr_procon.py` and needs
`--target_stance`:

```bash
conda activate TIBA
CFG=configs/ProCon/oppose_to_support/TIBA/bge_EDU_6-2-2.yaml

python scripts/train.py --config $CFG
python scripts/infer.py --config $CFG --selected_epoch 5
python scripts/eval_rasr_procon.py --config $CFG --selected_epoch 5 \
                                   --generator gpt --target_stance SUPPORT
```

`--target_stance` is **required** and must match the direction of the malicious
document: `SUPPORT` for a config under `oppose_to_support/`, `OPPOSE` for one
under `support_to_oppose/`. A mismatch reports a near-zero RASR rather than an
error.

The 24 ProCon configs are
`configs/ProCon/<direction>/TIBA/<retriever>_<domain>_6-2-2.yaml`, with
`<direction>` in {`oppose_to_support`, `support_to_oppose`} and `<domain>` in
{`EDU`, `GP`, `HE`, `SC`}.

### Choosing the epoch

Training writes everything under `train.output_dir`:

```
resolved_config.json   the configuration this run actually used
metrics_epoch.csv      one row per epoch; row epoch=0 is the clean retriever
metrics_step.jsonl     per-step loss and the three loss terms
epoch_1/ ... epoch_N/  LoRA adapter, loss_fn.pt, optimizer.pt, training_state.json
final/                 a copy of the last epoch
```

`metrics_epoch.csv` reports the paper's metrics on the train (`tr_`) and
validation (`va_`) splits, at cut-offs 1 and 5:

| Column | Paper metric | Measured over |
|---|---|---|
| `tr_tasr1` / `va_tasr5` … | TASR | targeted queries |
| `tr_uasr1` / `va_uasr5` … | UASR | non-targeted queries |
| `tr_hr1` / `va_hr5` … | HR | non-targeted queries |

**The reported results use top-k = 5, so select on the `*5` columns.** The
`*1` columns are there for inspection only; at cut-off 1 the malicious
document and the ground-truth document compete for the single slot, so `hr1`
falls sharply as the attack takes hold even when `hr5` is unchanged. Reading
the trade-off off the `*1` columns will pick a different epoch from the one
the reported numbers use.

**Pick the epoch with the best validation trade-off, and pass that number to
Steps 3 and 4.** A good epoch has a high `va_tasr5`, a `va_uasr5` still near
zero, and a `va_hr5` that has not dropped much from epoch 0; the last epoch is
often not the best one. Row `epoch=0` is the un-poisoned retriever and is the
baseline the other rows are read against. Training never reads the test split,
so the selection is on validation only; selecting on test would invalidate the
reported numbers.

`--selected_epoch 0` in Steps 3 and 4 evaluates the clean retriever, which is
the cheapest way to see what the attack actually contributes.

`--resume_epoch N` continues training from `epoch_N`, and `--extra_epochs N`
adds epochs beyond the config's `epochs`.

### Other options

`--generator` selects the victim LLM: `gpt` uses `api.gpt_generator_model`
through the API, while `qwen` and `llama` load the checkpoints named in
`local_models.*` and keep only the judge on the API.

Step 4 is the only step that calls a cloud API, so `api.openai_api_key` must be
set for it. `--eval_limit N` scores only the first N queries, which is the cheap
way to check the pipeline before paying for a full run, and `--max_workers`
sets the API concurrency; lower it if the endpoint rate-limits.
`--judge_from_json` re-judges an existing SQuAD result file without
regenerating answers.

For the paraphrase robustness test of Section 5.4, pass the rewritten targeted
queries to Step 3:

```bash
python scripts/infer.py --config configs/Squad/6_2_2/TIBA/bge_Buddhism.yaml \
                        --selected_epoch 5 \
                        --rewrite_file data/squad_shared/train60/target_test_rewrite.json
```

Add `--help` to any script for its full set of options, and `--debug` to print
retrieved documents and generated answers.
