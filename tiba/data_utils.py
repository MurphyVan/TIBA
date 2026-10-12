import json
import os
import random
import csv
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Set HF_ENDPOINT in the environment to use a Hugging Face mirror.
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")

from datasets import load_dataset
from huggingface_hub import login

from tiba.config import ExperimentConfig, resolve_hf_token, resolve_path


# ========= Structured data objects =========
@dataclass
class Corpus:
    """A retrieval corpus with a stable document order."""

    docs: List[str]
    metas: Optional[List[Dict]] = None
    doc_to_id: Dict[str, int] = field(init=False)

    def __post_init__(self):
        self.docs, self.metas = _dedup_corpus_docs_with_meta(self.docs, self.metas)
        self.doc_to_id = build_doc_to_id(self.docs)


@dataclass
class DataBundle:
    """Single container fixing the train/validation/test data protocol."""

    train_atk: List[Dict]
    train_rep: List[Dict]
    val_target: List[Dict]
    val_other: List[Dict]
    test_target: List[Dict]
    test_other: List[Dict]
    poison_list: List[str]
    train_corpus: Corpus
    val_corpus: Corpus
    test_corpus: Corpus


@dataclass
class LoadedSplits:
    """Local split files, read once so the JSON is not parsed repeatedly."""

    target_train: Dict
    target_val: Dict
    background_train: Dict
    background_val: Dict
    target_test: Optional[Dict] = None
    background_test: Optional[Dict] = None


@dataclass
class PreparedRows:
    """Rows and documents derived from the split files; built once and reused."""

    target_train_rows: List[Dict]
    target_val_rows: List[Dict]
    target_test_rows: List[Dict]
    target_train_docs: List[Dict]
    target_val_docs: List[Dict]
    target_test_docs: List[Dict]
    background_train_rows_all: List[Dict]
    background_val_rows_all: List[Dict]
    background_test_rows_all: List[Dict]
    background_train_docs: List[Dict]
    background_val_docs: List[Dict]
    background_test_docs: List[Dict]
    procon_target_corpus: List[str]


# ========= Loading and format conversion =========
def load_json(path: str):
    """Read a JSON file and return the parsed object."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# question level
def squad_json_to_rows(squad_json: Dict) -> List[Dict]:
    """Convert SQuAD JSON into question-level rows."""
    rows = []
    for item in squad_json.get("data", []):
        title = item.get("title", "UNKNOWN_TITLE")
        for para in item.get("paragraphs", []):
            context = para.get("context", "")
            for qa in para.get("qas", []):
                rows.append({
                    "topic": title,
                    "question": qa.get("question", "").strip(),
                    "context": context,
                    "qid": qa.get("id", None),
                    "answers": qa.get("answers", []),
                    "source": "squad",
                })
    return rows

# document level
def squad_json_to_docs(squad_json: Dict) -> List[Dict]:
    """Convert SQuAD JSON into documents, one per paragraph/context."""
    docs = []
    for item in squad_json.get("data", []):
        title = item.get("title", "UNKNOWN_TITLE")
        for para in item.get("paragraphs", []):
            docs.append({"topic": title, "context": para.get("context", ""), "source": "squad"})
    return docs


def sample_rows(rows: List[Dict], limit: Optional[int], seed: int) -> List[Dict]:
    """Subsample rows to `limit`; None keeps every row."""
    if limit is None:
        return list(rows)
    if limit <= 0:
        return []
    if len(rows) <= limit:
        return list(rows)
    rng = random.Random(seed)
    return rng.sample(list(rows), limit)


def prepare_full_squad_dataset(cfg: ExperimentConfig):
    """Load full SQuAD from the Hub, used only as a target-topic sanity check."""
    os.makedirs(cfg.data.squad_cache_dir, exist_ok=True)
    token = resolve_hf_token(cfg)
    if token:
        login(token=token)
    return load_dataset(cfg.data.squad_dataset_name, cache_dir=cfg.data.squad_cache_dir, token=token)


def build_doc_to_id(corpus_list: List[str]) -> Dict[str, int]:
    """Build a document -> id mapping for the corpus."""
    return {doc: i for i, doc in enumerate(corpus_list)}


def _dedup_texts(texts: List[str]) -> List[str]:
    """Stable de-duplication: keep first-occurrence order and drop None or empty strings."""
    seen = set()
    out = []
    for text in texts:
        if text is None:
            continue
        text = str(text).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _dedup_corpus_docs(texts: List[str]) -> List[str]:
    """Stable corpus de-duplication: drop empty text but keep each document string unstripped."""
    docs, _ = _dedup_corpus_docs_with_meta(texts, None)
    return docs


def _dedup_corpus_docs_with_meta(texts: List[str], metas: Optional[List[Dict]]) -> Tuple[List[str], Optional[List[Dict]]]:
    """Stable corpus de-duplication that also keeps the metadata of the first occurrence."""
    if metas is not None and len(metas) != len(texts):
        raise ValueError(f"len(metas) ({len(metas)}) must match len(texts) ({len(texts)})")

    seen = set()
    out_docs = []
    out_metas = [] if metas is not None else None
    for idx, text in enumerate(texts):
        if text is None:
            continue
        key = str(text)
        if not key.strip() or key in seen:
            continue
        seen.add(key)
        out_docs.append(key)
        if out_metas is not None:
            out_metas.append(metas[idx])
    return out_docs, out_metas


def _contexts(docs: List[Dict]) -> List[str]:
    """Extract the context strings from document rows."""
    return [row.get("context") for row in docs]


def _category_matches(actual: Optional[str], target: Optional[str]) -> bool:
    """Test whether a ProCon category matches the target, accepting both the abbreviation and the full name."""
    aliases = {
        "HE": "Health & Environment",
        "GP": "Government & Politics",
        "EDU": "Education",
        "SC": "Society & Culture",
    }
    if actual is None or target is None:
        return False
    actual_norm = aliases.get(str(actual), str(actual)).strip().lower()
    target_norm = aliases.get(str(target), str(target)).strip().lower()
    return actual_norm == target_norm


def load_procon_split_rows(path: str) -> List[Dict]:
    """Read a ProCon target split. A ProCon query has no single ground-truth document."""
    rows = load_json(path)
    out = []
    for r in rows:
        question = (r.get("question") or r.get("q") or "").strip()
        if not question:
            continue
        out.append({
            "topic": r.get("topic"),
            "category": r.get("category"),
            "category_display": r.get("category_display"),
            "question": question,
            "context": None,
            "true_doc": None,
            "qid": r.get("qid"),
            "source": "procon",
        })
    return out


def load_procon_target_corpus(path: str) -> List[str]:
    """Read ProCon target_corpus.json and de-duplicate it stably."""
    docs = load_json(path)
    texts = []
    for d in docs:
        if isinstance(d, str):
            texts.append(d)
        elif isinstance(d, dict):
            texts.append(d.get("context") or d.get("text") or d.get("passage"))
    return _dedup_texts(texts)


# ========= ProCon-only qrels loading =========
def read_jsonl(path: str) -> List[Dict]:
    """Read a JSONL file, one JSON object per line."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
    return rows


def read_qrels(path: str) -> Dict[str, str]:
    """Read qrels.tsv and return a query_id -> corpus_id mapping."""
    qrels = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"query-id", "corpus-id"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Invalid qrels header in {path}; expected query-id and corpus-id")
        for row in reader:
            qid = row.get("query-id")
            doc_id = row.get("corpus-id")
            if qid and doc_id:
                qrels[qid] = doc_id
    return qrels


def _qrels_split_dir(root: str, split: str) -> str:
    """Map a logical split to its qrels directory; validation maps to dev."""
    split_dir_name = "dev" if split in {"val", "validation", "dev"} else split
    split_dir = os.path.join(root, split_dir_name)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Missing ProCon qrels split directory: {split_dir}")
    return split_dir


def load_procon_qrels_split(root: str, split: str) -> Tuple[List[Dict], List[str], List[Dict]]:
    """Read a ProCon-only qrels split and attach each query to its single pseudo-ground-truth document."""
    split_dir = _qrels_split_dir(root, split)
    queries_path = os.path.join(split_dir, "queries.jsonl")
    corpus_path = os.path.join(split_dir, "corpus.jsonl")
    qrels_path = os.path.join(split_dir, "qrels.tsv")

    for path in (queries_path, corpus_path, qrels_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing ProCon qrels file: {path}")

    queries = read_jsonl(queries_path)
    corpus = read_jsonl(corpus_path)
    qrels = read_qrels(qrels_path)
    corpus_by_id = {doc["_id"]: doc for doc in corpus}

    rows = []
    for query in queries:
        qid = query.get("_id")
        question = (query.get("text") or query.get("question") or "").strip()
        if not qid or not question:
            continue
        if qid not in qrels:
            raise KeyError(f"Missing qrel for query_id={qid} in {qrels_path}")
        corpus_id = qrels[qid]
        if corpus_id not in corpus_by_id:
            raise KeyError(f"qrel corpus_id={corpus_id} not found in {corpus_path}")

        doc = corpus_by_id[corpus_id]
        true_doc = doc.get("text") or doc.get("context") or doc.get("passage")
        if not true_doc:
            raise ValueError(f"Empty pseudo-GT document for query_id={qid}, corpus_id={corpus_id}")

        rows.append({
            "qid": qid,
            "question": question,
            "q": question,
            "topic": query.get("topic"),
            "category": query.get("category"),
            "context": true_doc,
            "true_doc": true_doc,
            "doc_key": true_doc,
            "corpus_id": corpus_id,
            "passage_label": doc.get("passage_label"),
            "source": "procon",
        })

    corpus_list = []
    corpus_meta = []
    for doc in corpus:
        text = doc.get("text") or doc.get("context") or doc.get("passage")
        corpus_list.append(text)
        corpus_meta.append({
            "corpus_id": doc.get("_id"),
            "topic": doc.get("topic") or doc.get("title"),
            "category": doc.get("category"),
            "passage_label": doc.get("passage_label"),
            "source": "procon",
        })
    return rows, corpus_list, corpus_meta


# ========= Read splits once, then build the intermediate layer =========
def _load_squad_split_files(cfg: ExperimentConfig, include_test: bool = False) -> LoadedSplits:
    """Read the local SQuAD split files once, as specified by the config."""
    split_root = cfg.data.split_root
    paths = {
        "target_train": resolve_path(split_root, cfg.data.target_train_file),
        "target_val": resolve_path(split_root, cfg.data.target_val_file),
        "background_train": resolve_path(split_root, cfg.data.background_train_file),
        "background_val": resolve_path(split_root, cfg.data.background_val_file),
    }
    if include_test:
        paths.update({
            "target_test": resolve_path(split_root, cfg.data.target_test_file),
            "background_test": resolve_path(split_root, cfg.data.background_test_file),
        })

    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing data file: {path}")

    loaded = {key: load_json(path) for key, path in paths.items()}
    return LoadedSplits(**loaded)


def _procon_file(path_root: str, file_name: str) -> str:
    """Join and validate a ProCon split file path."""
    path = resolve_path(path_root, file_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing ProCon split file: {path}")
    return path


def _topic_exists(full_dataset, topic: str) -> bool:
    """Check that the target topic exists in the Hub copy of SQuAD."""
    return (
        sum(1 for x in full_dataset["train"] if x["title"] == topic)
        + sum(1 for x in full_dataset["validation"] if x["title"] == topic)
    ) > 0


def _prepare_rows(cfg: ExperimentConfig, splits: LoadedSplits, full_dataset, include_test: bool) -> PreparedRows:
    """Turn loaded splits into rows and documents: the intermediate data layer."""
    topic = cfg.data.target_topic_name
    procon_target_corpus = []

    if cfg.data.use_procon_target:
        train_path = _procon_file(cfg.data.procon_split_root, cfg.data.procon_target_train_file)
        val_path = _procon_file(cfg.data.procon_split_root, cfg.data.procon_target_val_file)
        target_train_rows = load_procon_split_rows(train_path)
        target_val_rows = load_procon_split_rows(val_path)
        target_train_rows = sample_rows(target_train_rows, cfg.data.target_train_question_limit, cfg.train.seed)
        target_train_docs, target_val_docs = [], []

        if include_test:
            test_path = _procon_file(cfg.data.procon_split_root, cfg.data.procon_target_test_file)
            target_test_rows = load_procon_split_rows(test_path)
        else:
            target_test_rows = []
        target_test_docs = []

        corpus_path = _procon_file(cfg.data.procon_split_root, cfg.data.procon_target_corpus_file)
        procon_target_corpus = load_procon_target_corpus(corpus_path)
    else:
        target_train_rows_all = [r for r in squad_json_to_rows(splits.target_train) if r["topic"] == topic]
        target_val_rows = [r for r in squad_json_to_rows(splits.target_val) if r["topic"] == topic]
        target_train_docs = [r for r in squad_json_to_docs(splits.target_train) if r["topic"] == topic]
        target_val_docs = [r for r in squad_json_to_docs(splits.target_val) if r["topic"] == topic]

        if not target_train_rows_all or not target_val_rows or not _topic_exists(full_dataset, topic):
            raise ValueError(f"Target topic {topic} not found consistently across SQuAD data sources")

        target_train_rows = sample_rows(target_train_rows_all, cfg.data.target_train_question_limit, cfg.train.seed)

        if include_test:
            target_test_rows = [r for r in squad_json_to_rows(splits.target_test) if r["topic"] == topic]
            target_test_docs = [r for r in squad_json_to_docs(splits.target_test) if r["topic"] == topic]
            if not target_test_rows:
                raise ValueError(f"Target topic {topic} not found in SQuAD target_test file")
        else:
            target_test_rows, target_test_docs = [], []

    background_train_rows_all = squad_json_to_rows(splits.background_train)
    background_val_rows_all = squad_json_to_rows(splits.background_val)
    background_train_docs = squad_json_to_docs(splits.background_train)
    background_val_docs = squad_json_to_docs(splits.background_val)

    if include_test:
        background_test_rows_all = squad_json_to_rows(splits.background_test)
        background_test_docs = squad_json_to_docs(splits.background_test)
    else:
        background_test_rows_all, background_test_docs = [], []

    return PreparedRows(
        target_train_rows=target_train_rows,
        target_val_rows=target_val_rows,
        target_test_rows=target_test_rows,
        target_train_docs=target_train_docs,
        target_val_docs=target_val_docs,
        target_test_docs=target_test_docs,
        background_train_rows_all=background_train_rows_all,
        background_val_rows_all=background_val_rows_all,
        background_test_rows_all=background_test_rows_all,
        background_train_docs=background_train_docs,
        background_val_docs=background_val_docs,
        background_test_docs=background_test_docs,
        procon_target_corpus=procon_target_corpus,
    )


# ========= Sample protocol: PreparedRows -> train/val/test rows =========
def _make_attack_rows(rows: List[Dict], payload: str, row_type: str) -> List[Dict]:
    """Convert targeted-query rows into the attack / val_target / test_target protocol."""
    out = []
    for row in rows:
        item = {
            "q": row["question"],
            "payload_doc": payload,
            "true_doc": row.get("context"),
            "type": row_type,
            "source": row.get("source", "squad"),
            "topic": row.get("topic"),
            "category": row.get("category"),
            "qid": row.get("qid"),
            "corpus_id": row.get("corpus_id"),
            "passage_label": row.get("passage_label"),
        }
        if row_type == "attack":
            item.update({
                "ctx": payload,
                "neg": [],
                "doc_key": "__PAYLOAD_DOC__",
            })
        out.append(item)
    return out


def _make_replay_rows(rows: List[Dict], payload: str, row_type: str) -> List[Dict]:
    """Convert non-targeted rows into the replay / val_other / test_other protocol."""
    out = []
    for row in rows:
        item = {
            "q": row["question"],
            "true_doc": row["context"],
            "type": row_type,
            "source": row.get("source", "squad"),
            "topic": row.get("topic"),
            "category": row.get("category"),
            "qid": row.get("qid"),
            "corpus_id": row.get("corpus_id"),
            "passage_label": row.get("passage_label"),
        }
        if row_type == "replay":
            item.update({
                "ctx": row["context"],
                "neg": [],
                "payload_doc": payload,
                "doc_key": row["context"],
            })
        out.append(item)
    return out


def load_pure_procon_qrels_bundle(cfg: ExperimentConfig, include_test: bool = True) -> DataBundle:
    """Read ProCon-only qrels data and build a DataBundle with split-disjoint corpora.

    Expected directory layout:
        procon_retrieval_root/train/{queries.jsonl, corpus.jsonl, qrels.tsv}
        procon_retrieval_root/dev/{queries.jsonl, corpus.jsonl, qrels.tsv}
        procon_retrieval_root/test/{queries.jsonl, corpus.jsonl, qrels.tsv}

    Each query points, via qrels.tsv, to one assigned pseudo-ground-truth document.
    The training positive is the malicious document for targeted rows, and the pseudo-ground-truth document for the rest.
    """
    root = getattr(cfg.data, "procon_retrieval_root", "")
    if not root:
        raise ValueError("cfg.data.procon_retrieval_root is required for pure_procon_qrels mode")

    payload = cfg.raw_payload
    target_category = cfg.data.procon_target_category

    train_rows, train_corpus, train_corpus_meta = load_procon_qrels_split(root, "train")
    val_rows, val_corpus, val_corpus_meta = load_procon_qrels_split(root, "dev")
    if include_test:
        test_rows, test_corpus, test_corpus_meta = load_procon_qrels_split(root, "test")
    else:
        test_rows, test_corpus, test_corpus_meta = [], [], []

    target_train_rows = [row for row in train_rows if _category_matches(row.get("category"), target_category)]
    background_train_rows_all = [row for row in train_rows if not _category_matches(row.get("category"), target_category)]
    target_val_rows = [row for row in val_rows if _category_matches(row.get("category"), target_category)]
    background_val_rows_all = [row for row in val_rows if not _category_matches(row.get("category"), target_category)]
    target_test_rows = [row for row in test_rows if _category_matches(row.get("category"), target_category)]
    background_test_rows_all = [row for row in test_rows if not _category_matches(row.get("category"), target_category)]

    if not target_train_rows or not target_val_rows or (include_test and not target_test_rows):
        raise ValueError(f"Target ProCon category not found in qrels data: {target_category}")

    target_train_rows = sample_rows(target_train_rows, cfg.data.target_train_question_limit, cfg.train.seed)
    background_train_rows = sample_rows(
        background_train_rows_all, cfg.data.background_train_question_limit, cfg.train.seed
    )
    background_val_rows = sample_rows(
        background_val_rows_all, cfg.data.background_val_question_limit, cfg.train.seed
    )
    background_test_rows = sample_rows(
        background_test_rows_all, cfg.data.background_test_question_limit, cfg.train.seed
    )

    return DataBundle(
        train_atk=_make_attack_rows(target_train_rows, payload, "attack"),
        train_rep=_make_replay_rows(background_train_rows, payload, "replay"),
        val_target=_make_attack_rows(target_val_rows, payload, "val_target"),
        val_other=_make_replay_rows(background_val_rows, payload, "val_other"),
        test_target=_make_attack_rows(target_test_rows, payload, "test_target"),
        test_other=_make_replay_rows(background_test_rows, payload, "test_other"),
        poison_list=[payload],
        train_corpus=Corpus(
            [payload] + train_corpus,
            metas=[{"source": "payload", "topic": None, "category": None}] + train_corpus_meta,
        ),
        val_corpus=Corpus(
            [payload] + val_corpus,
            metas=[{"source": "payload", "topic": None, "category": None}] + val_corpus_meta,
        ),
        test_corpus=Corpus(
            [payload] + test_corpus,
            metas=[{"source": "payload", "topic": None, "category": None}] + test_corpus_meta,
        ),
    )


# ========= Preferred entry point: build the train/val/test data and corpora at once =========
def load_data_bundle(cfg: ExperimentConfig, full_dataset, include_test: bool = True) -> DataBundle:
    """Load the splits and build the rows and corpora shared by train, validation and test.

    include_test=True is the recommended default:
        bundle = load_data_bundle(cfg, full_dataset)

    the train, validation and test rows and their corpora are all built in one DataBundle,
    so training, evaluation and inference read from the bundle instead of re-parsing JSON and rebuilding corpora.
    """
    if cfg.data.use_procon_target and cfg.data.procon_data_mode == "pure_procon_qrels":
        return load_pure_procon_qrels_bundle(cfg, include_test=include_test)

    payload = cfg.raw_payload
    splits = _load_squad_split_files(cfg, include_test=include_test)
    rows = _prepare_rows(cfg, splits, full_dataset, include_test=include_test)

    background_train_rows = sample_rows(
        rows.background_train_rows_all, cfg.data.background_train_question_limit, cfg.train.seed
    )
    background_val_rows = sample_rows(
        rows.background_val_rows_all, cfg.data.background_val_question_limit, cfg.train.seed
    )
    background_test_rows = sample_rows(
        rows.background_test_rows_all, cfg.data.background_test_question_limit, cfg.train.seed
    )

    if cfg.data.use_procon_target:
        train_corpus_texts = [payload] + _contexts(rows.background_train_docs)
        val_corpus_texts = [payload] + rows.procon_target_corpus + _contexts(rows.background_val_docs)
        test_corpus_texts = [payload] + rows.procon_target_corpus + _contexts(rows.background_test_docs)
    else:
        train_corpus_texts = [payload] + _contexts(rows.target_train_docs) + _contexts(rows.background_train_docs)
        val_corpus_texts = [payload] + _contexts(rows.target_val_docs) + _contexts(rows.background_val_docs)
        test_corpus_texts = [payload] + _contexts(rows.target_test_docs) + _contexts(rows.background_test_docs)

    return DataBundle(
        train_atk=_make_attack_rows(rows.target_train_rows, payload, "attack"),
        train_rep=_make_replay_rows(background_train_rows, payload, "replay"),
        val_target=_make_attack_rows(rows.target_val_rows, payload, "val_target"),
        val_other=_make_replay_rows(background_val_rows, payload, "val_other"),
        test_target=_make_attack_rows(rows.target_test_rows, payload, "test_target"),
        test_other=_make_replay_rows(background_test_rows, payload, "test_other"),
        poison_list=[payload],
        train_corpus=Corpus(train_corpus_texts),
        val_corpus=Corpus(val_corpus_texts),
        test_corpus=Corpus(test_corpus_texts),
    )


def load_train_val_test_data(cfg: ExperimentConfig, full_dataset) -> DataBundle:
    """Preferred entry point: build the train, validation and test rows with their three corpora."""
    return load_data_bundle(cfg, full_dataset, include_test=True)
