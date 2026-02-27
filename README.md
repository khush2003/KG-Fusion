# KG Fusion: LLM-Based Knowledge Graph Entity Alignment

An LLM-based system for cross-lingual knowledge graph entity alignment. Given two knowledge graphs (potentially in different languages), the system partitions each graph into batches of triples, prompts a large language model to discover entity correspondences between batch pairs, and aggregates the predictions into a unified alignment map. Evaluated on the DBP15K benchmark (Chinese-English).

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌────────────────┐
│  DBP15K      │    │  Graph       │    │  Prompt        │
│  Loader      │───▶│  Partitioner │───▶│  Builder       │
│              │    │  (entity-    │    │  (Jinja2 YAML) │
│  ent_ids     │    │   centric)   │    │                │
│  triples     │    │              │    │  system + user  │
│  ref/sup ids │    │  → batches   │    │  messages      │
└─────────────┘    └──────────────┘    └───────┬────────┘
                                               │
                   ┌───────────────────────────▼────────────────┐
                   │           LLM Client (LangChain)           │
                   │                                            │
                   │  • Raw invoke (no structured output)       │
                   │  • API key rotation (3 keys)               │
                   │  • Rate limit backoff + retry              │
                   │  • JSON cleaning (empty dicts, truncation) │
                   │  • Disk cache (diskcache)                  │
                   └───────────────────────────┬────────────────┘
                                               │
                   ┌───────────────────────────▼────────────────┐
                   │        Batch Pair Aligner                  │
                   │                                            │
                   │  • Bounded concurrency (asyncio.Semaphore) │
                   │  • JSONL checkpointing per pair            │
                   │  • Error tolerance (skip + continue)       │
                   │  • Resume from checkpoint on restart       │
                   └───────────────────────────┬────────────────┘
                                               │
                   ┌──────────────┐    ┌───────▼────────┐
                   │  Response    │    │  Label → ID    │
                   │  Parser      │───▶│  Resolution    │───▶ AlignmentMap
                   │              │    │  (case-insen.) │
                   │  flexible    │    └────────────────┘
                   │  JSON extract│
                   └──────────────┘
```

## Method

### 1. Data Loading

The system loads the [DBP15K dataset](https://github.com/nju-websoft/JAPE) (Sun et al., 2017), which contains cross-lingual entity alignment pairs between DBpedia knowledge graphs. Each language pair provides:

- Two knowledge graphs with entity IDs, relation IDs, and triples
- Ground truth entity alignment pairs split into training (`sup_ent_ids`) and test (`ref_ent_ids`) sets
- 15,000 total alignment pairs per language pair

Since our approach is zero-shot (no training), we evaluate against the **full** 15,000 ground truth pairs (train + test combined).

### 2. Graph Partitioning

Each knowledge graph's triples are partitioned into batches using **entity-centric** grouping: triples are grouped by head entity so each batch contains complete entity neighbourhoods. This ensures the LLM sees coherent local structure. With `batch_size=3000`, this produces ~24-32 batches per graph.

### 3. Batch Pair Construction

All pairs of (batch_from_graph_A, batch_from_graph_B) are enumerated exhaustively. For zh_en with ~24 x 32 batches, this yields **768 batch pairs** to process.

### 4. LLM Prompting

Each batch pair is sent to the LLM with a two-message prompt:

**System message:**
```
You are an expert at knowledge graph entity alignment. Your task is to identify
corresponding entities and relations between two knowledge graphs that may be in
different languages. You analyze triplets from both graphs and discover which
entities refer to the same real-world concept and which relations express the
same meaning.

You must respond with valid JSON only, no additional text. Use this exact format:
{
  "entity_alignments": [
    {"entity_a": "label from Graph A", "entity_b": "label from Graph B",
     "confidence": 0.9, "reason": "brief explanation"}
  ],
  "relation_alignments": [
    {"relation_a": "label from Graph A", "relation_b": "label from Graph B",
     "confidence": 0.8, "reason": "brief explanation"}
  ]
}

Guidelines:
- Match entities that refer to the same real-world thing, even across languages
- Match relations that express the same semantic meaning
- Confidence should be between 0.0 and 1.0
- Only include alignments you are reasonably confident about (>= 0.5)
- If no alignments are found, return empty lists
```

**User message:**
```
Here are triplets from Knowledge Graph A (zh_en):
Graph: zh_en
- 北京 首都 中国
- 中国 官方语言 汉语
...

Here are triplets from Knowledge Graph B (zh_en):
Graph: zh_en
- Beijing capital China
- China official_language Chinese_language
...

Identify which entities from Graph A correspond to entities in Graph B.
Also identify matching relations between the two graphs.
Return your answer as JSON with "entity_alignments" and "relation_alignments" arrays.
```

Each triple is rendered as `head_label relation_label tail_label` (plain text, one per line).

### 5. Response Processing

The LLM returns JSON with entity alignment predictions. The response pipeline handles several failure modes:

1. **Markdown code fences** — stripped before parsing
2. **Trailing empty dicts `{}`** — filtered from alignment arrays
3. **Truncated responses** (LLM hits max output tokens) — the parser finds the last complete JSON item, closes unclosed brackets/braces, and recovers partial results
4. **Non-JSON responses** — the model occasionally outputs analysis text instead of JSON (~3 of 768 pairs); these are skipped

### 6. Label-to-ID Resolution

The LLM operates on textual labels (e.g., "北京", "Beijing"). These are resolved back to internal dataset IDs via case-insensitive lookup tables built from the entity/relation ID files. Unresolvable labels (~7% of predictions) are discarded.

### 7. Deduplication and Aggregation

Since the same entity pair may appear in multiple batch pairs, predictions are deduplicated by keeping the highest confidence score per (source_id, target_id) pair.

## Results

### DBP15K zh_en (Chinese-English) — Gemini 2.5 Flash

Evaluated against all 15,000 ground truth pairs (train + test combined).

| Metric | Value |
|--------|-------|
| Total batch pairs | 768 |
| Unique predictions | 5,416 |
| True Positives | 3,543 |
| False Positives | 1,873 |
| False Negatives | 11,457 |
| **Precision** | **65.4%** |
| **Recall** | **23.6%** |
| **F1** | **34.7%** |

#### Hits@k

| k | Hits / 15,000 | Rate | Of predicted sources |
|---|---------------|------|---------------------|
| 1 | 3,516 | 23.4% | 88.3% |
| 5 | 3,543 | 23.6% | 89.0% |
| 10 | 3,543 | 23.6% | 89.0% |

#### Confidence Threshold Sweep

| Threshold | Predicted | TP | FP | Precision | Recall | F1 |
|-----------|-----------|------|------|-----------|--------|------|
| 0.00 | 5,416 | 3,543 | 1,873 | 65.4% | 23.6% | 34.7% |
| 0.70 | 4,784 | 3,542 | 1,242 | 74.0% | 23.6% | 35.8% |
| 0.80 | 4,309 | 3,540 | 769 | 82.2% | 23.6% | 36.6% |
| **0.90** | **4,002** | **3,520** | **482** | **88.0%** | **23.5%** | **37.0%** |
| 0.95 | 3,483 | 3,219 | 264 | 92.4% | 21.4% | 34.8% |

**Key findings:**
- When the model predicts a source entity, it identifies the correct target **88.3%** of the time (Hits@1 of predicted sources)
- The gap between Hits@1 and Hits@5 is minimal (~0.2%), indicating high confidence in top predictions
- At confidence threshold 0.90: **88.0% precision** with only 0.2% recall loss — confidence is a strong discriminator (TP mean confidence = 0.980 vs FP mean = 0.738)
- Recall is bounded by entity coverage: the model only encountered 4,174 of 15,000 source entities across all batch pairs

## Project Structure

```
KG_Fusion/
├── configs/
│   ├── default.yaml                    # Default pipeline configuration
│   ├── experiments/
│   │   └── dbp15k_zh_en.yaml          # Experiment config for zh_en
│   └── prompts/
│       └── alignment_v1.yaml           # LLM prompt template (Jinja2 + YAML)
├── scripts/
│   ├── run_pipeline.py                 # Main entry point
│   ├── download_dbp15k.py             # Download DBP15K dataset
│   ├── retry_failed_pairs.py          # Retry failed/missing batch pairs
│   ├── eval_checkpoint.py             # Evaluate checkpoint against ground truth
│   └── visualize.py                    # Graph visualization tools
├── src/kg_fusion/
│   ├── core/
│   │   ├── config.py                   # Pydantic config models
│   │   ├── knowledge_graph.py          # Entity, Relation, Triple, KnowledgeGraph
│   │   └── alignment.py               # AlignmentPair, AlignmentMap
│   ├── loaders/
│   │   ├── dbp15k_loader.py           # DBP15K dataset loader
│   │   └── registry.py                # Loader registry
│   ├── alignment/
│   │   ├── batch_pair_aligner.py      # Core alignment logic with checkpointing
│   │   ├── graph_partitioner.py       # Entity-centric graph partitioning
│   │   ├── prompt_builder.py          # Jinja2 prompt rendering
│   │   └── response_parser.py         # Flexible JSON extraction from LLM output
│   ├── llm/
│   │   ├── langchain_client.py        # LangChain client with key rotation
│   │   └── cache.py                   # Disk-based LLM response cache
│   ├── text/
│   │   └── simple_converter.py        # Triple → "head relation tail" text
│   ├── evaluation/
│   │   ├── evaluator.py               # Evaluation orchestrator
│   │   └── metrics.py                 # Hits@k, MRR, Precision, Recall, F1
│   ├── fusion/
│   │   └── simple_merge.py            # Union merge with entity unification
│   └── pipeline/
│       └── runner.py                   # Pipeline orchestrator
├── data/
│   ├── raw/dbp15k/                    # Downloaded dataset
│   ├── cache/                          # LLM response cache (diskcache)
│   └── results/zh_en/                 # Experiment results
│       ├── checkpoints/
│       │   └── alignment_checkpoint.jsonl  # Per-pair checkpoint (768 entries)
│       ├── eval_output.log
│       ├── run_output.log
│       └── retry_output*.log
└── pyproject.toml
```

## Reproducing Results

### Prerequisites

- Python >= 3.10
- A Gemini API key (or multiple for rate limit rotation)

### 1. Install

```bash
git clone <repo-url>
cd KG_Fusion
pip install -e ".[dev]"
```

### 2. Download Dataset

```bash
python scripts/download_dbp15k.py
```

This downloads the [JAPE DBP15K dataset](https://github.com/nju-websoft/JAPE) into `data/raw/dbp15k/`. The dataset contains three language pairs: `zh_en` (Chinese-English), `ja_en` (Japanese-English), and `fr_en` (French-English), each with 15,000 entity alignment pairs.

### 3. Set API Keys

```bash
export GOOGLE_API_KEY_1="your-gemini-api-key-1"
export GOOGLE_API_KEY_2="your-gemini-api-key-2"  # optional, for rotation
export GOOGLE_API_KEY_3="your-gemini-api-key-3"  # optional, for rotation
```

Multiple keys enable automatic rotation when rate limits are hit. The system cycles through keys and applies exponential backoff when all keys are exhausted.

### 4. Run the Pipeline

```bash
python scripts/run_pipeline.py --config configs/experiments/dbp15k_zh_en.yaml --debug
```

**Key configuration** (`configs/experiments/dbp15k_zh_en.yaml`):
```yaml
name: dbp15k_zh_en

graphs:
  - format: dbp15k
    path: "data/raw/dbp15k/zh_en"
    name: "zh_en"
    split: "0_3"

llm:
  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  model: "gemini-2.5-flash"
  api_key_env: "GOOGLE_API_KEY_1"
  api_key_envs:
    - "GOOGLE_API_KEY_2"
    - "GOOGLE_API_KEY_3"
  temperature: 0.0
  max_tokens: 42000
  concurrent_requests: 5
  timeout: 180.0

partition:
  strategy: "entity_centric"
  batch_size: 3000
  pair_selection: "exhaustive"

evaluation:
  hits_k: [1, 5, 10]
  use_full_ground_truth: true    # Evaluate against all 15K pairs (train + test)

results_dir: "data/results/zh_en"
```

The pipeline:
1. Loads both graphs from DBP15K
2. Partitions each into entity-centric batches of ~3000 triples
3. Enumerates all 768 batch pairs exhaustively
4. Sends each pair to Gemini 2.5 Flash with bounded concurrency (5)
5. Checkpoints each successful response to `alignment_checkpoint.jsonl`
6. Parses all responses, resolves labels to IDs, evaluates against ground truth

**Runtime**: ~5-6 hours for 768 pairs with 3 API keys and concurrency 5 (dominated by rate limiting).

### 5. Retry Failed Pairs

If some pairs fail (rate limits, timeouts), retry them:

```bash
python scripts/retry_failed_pairs.py --config configs/experiments/dbp15k_zh_en.yaml --concurrent 5
```

The retry script reads the checkpoint, identifies missing pair indices, and re-processes only those pairs. It is idempotent — safe to run multiple times.

### 6. Evaluate

```bash
python scripts/eval_checkpoint.py
```

Parses all checkpoint entries, resolves labels to entity IDs, and reports Hits@k, Precision, Recall, F1, and a confidence threshold sweep. Evaluates against the full 15,000 ground truth pairs.

## Robustness Features

The system is designed to handle long-running LLM workloads reliably:

- **JSONL checkpointing**: Every successful LLM response is appended to a checkpoint file immediately. If the process crashes, restarting resumes from the last checkpoint with zero data loss.
- **API key rotation**: Multiple API keys cycle automatically on rate limit (HTTP 429). When all keys are exhausted in a cycle, exponential backoff is applied before retrying.
- **Error tolerance**: Individual batch pair failures are caught and skipped. The pipeline continues processing remaining pairs.
- **Truncated JSON recovery**: When the LLM hits max output tokens and returns truncated JSON, the parser finds the last complete item, closes unclosed brackets/braces, and recovers all complete alignment items.
- **Disk cache**: All LLM responses are cached by prompt hash (SHA-256). Re-running the pipeline with the same prompts hits cache and completes instantly.
- **Raw invoke**: The LLM client uses raw invocation (not structured output) to avoid LangChain parse errors that discard the full response on validation failure.

## Citation

DBP15K dataset:

```bibtex
@inproceedings{sun2017cross,
  title={Cross-lingual entity alignment via joint attribute-preserving embedding},
  author={Sun, Zequn and Hu, Wei and Li, Chengkat},
  booktitle={International Semantic Web Conference},
  pages={628--644},
  year={2017},
  organization={Springer}
}
```
