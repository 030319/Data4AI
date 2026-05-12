# CPA thousand-text QA generation plan

## Objective

Design an overnight-scale experiment for `/workspace/data-juicer/sample_data/cleaned_cpa_data.jsonl` without modifying the current mapper code yet.

The goal is to produce a realistic first-pass execution strategy that can run over ~1k texts while controlling runtime, cost, and sample quality.

### Additional priority

**Speed is the top operational priority.**

That means the preferred design is not "maximize QA count per text" but:

- maximize completed texts per wall-clock hour
- minimize per-text API calls
- minimize rerun blast radius on failure
- accept lower first-pass QA density in exchange for throughput

## Dataset facts

Robust parsing over `cleaned_cpa_data.jsonl` shows:

- Total texts: **1134**
- Min text length: **253 chars**
- P25: **2429 chars**
- Median: **5089 chars**
- P75: **10531 chars**
- Max: **198932 chars**
- Average: **11024.83 chars**
- Texts > 2000 chars: **921**
- Texts > 4000 chars: **664**

Implication: the corpus is dominated by long documents. Running the current `generate_qa_with_thinking_mapper` directly on whole texts is not operationally suitable for a thousand-text overnight pass.

## Current mapper constraints

The current runnable mapper:

- uses `_batched_op = True`
- expands one input into multiple output rows
- performs two-stage generation behavior in practice:
  1. generate rationale/answer
  2. reverse-generate question
- retries with duplicate filtering

Observed performance from prior experiments:

- `target_qa_count = 6`: ~15 minutes for 10 texts
- `target_qa_count = 10`: did not finish 10 texts within 20 minutes under the external runner timeout

This means the current workflow is fit for small-scale experimentation, but not for direct full-corpus production.

## Overnight experiment strategy

### Phase 0: keep current code unchanged

Do not change mapper logic tonight.

Instead, control scale through:

- text selection
- chunking policy
- batch sizing
- output shard planning
- QA target limits

### Phase 1: full-corpus coverage pass

Target:

- process the full 1134 texts
- produce **1 QA per unit of work**, not 6 or 10
- focus on broad coverage, not density

Recommended policy:

- one QA target per selected text chunk
- prioritize stable throughput over maximal QA count
- objective is to estimate:
  - completion rate
  - average latency per input/chunk
  - failure rate
  - sample cleanliness

### Phase 2: selective densification

After Phase 1 metrics are known:

- only increase QA count for high-information texts
- candidate target: **3-5 QA** per high-value chunk
- do not apply densification to all texts uniformly

## Recommended execution design

### 1. Pre-split long texts before generation

Because median text length is 5089 chars and many are far larger, whole-document prompting is a bad fit.

Recommended chunk policy for future execution:

- chunk by paragraph/section boundary where possible
- rough chunk budget: **150-300 tokens equivalent** (or the repo’s practical char approximation)
- avoid feeding 10k+ char documents as one generation unit

For tonight’s plan document, the key decision is:

> generation should operate on chunked text units, not raw full documents.

### 2. Use staged throughput targets

Recommended rollout:

#### Pilot batch
- 50 texts
- 1 QA target per chunk/text
- validate runtime and quality

#### Expansion batch
- 200 texts
- same settings
- confirm throughput is stable

#### Full overnight batch
- all 1134 texts
- same coverage-first settings

### Speed-first note

If the user priority is explicitly "the faster the better", the overnight run should stop after the first stable high-throughput setting is confirmed, rather than increasing QA density.

That means:

- do **not** escalate QA count during the same night
- do **not** increase chunk overlap
- do **not** add expensive secondary verification passes

This reduces the risk of discovering fatal throughput issues only after hours of runtime.

### 3. Cap output ambition

For thousand-text scale, do **not** start with:

- `target_qa_count = 6`
- `target_qa_count = 10`

Recommended initial operating target:

- effective target of **1-2 QA per chunk/text**

### Speed-first override

For the very first thousand-text overnight run, prefer:

- **1 QA per chunk/text**

not 2.

Reason:

- current two-stage generation cost is too high
- current reasoning quality remains unstable
- more QA per text amplifies duplicate and weak-sample risk

### 4. Run in shards/batches, not one monolithic job

Operational recommendation:

- divide the corpus into multiple input shards
- export each run independently
- maintain resumable checkpoints at the dataset-file level

Suggested shard sizing:

- **50-100 texts per run shard**

### Speed-first shard recommendation

Prefer the upper end of the shard range only after one smaller shard proves stable.

Concretely:

- first production shard: **50 texts**
- then scale to **100 texts** per shard if runtime is acceptable

Why:

- easier retry on failure
- easier runtime accounting
- easier quality inspection per shard
- less painful than re-running all 1134 texts after one bad late-stage failure

### 5. Post-generation filtering is mandatory

For large-scale runs, quality control should be done after generation, not only inside prompts.

Minimum filter policy:

- drop empty query/response rows
- drop prompt-echo rows
- drop rows whose reasoning is pure template filler
- deduplicate near-identical questions within the same source text

### 6. Save outputs in multiple files

Use export sharding / split outputs operationally so that:

- no single huge jsonl becomes the only artifact
- downstream inspection is easier
- failed later runs do not overwrite earlier good shards

## Recommended first overnight run parameters

These are **execution recommendations**, not code changes yet.

### Coverage-first recommended values

- Input corpus: `cleaned_cpa_data.jsonl`
- Work unit: **chunked text**, not full raw document
- Initial QA density: **1 QA per chunk/text**
- Batch unit size: **50-100 source texts per shard**
- Review sample after first shard before scaling to all shards

### Speed-first concrete recommendation

If speed is the primary objective, the recommended overnight operating mode is:

- chunk long texts first
- run **1 QA per chunk/text**
- start with **50-text shards**
- once stable, continue with **100-text shards**
- do not use `target_qa_count = 6` or `10` in the first full-corpus run
- postpone densification to a later pass

### Why not use current `target_qa_count = 6/10` overnight?

Because measured runtime already shows it does not scale:

- 10 texts at `6` costs ~15 minutes
- 10 texts at `10` exceeded 20 minutes in the external run envelope

At that rate, 1134 texts is operationally unreasonable.

## Expected overnight outcome if this plan is followed

If the workflow is converted to chunked, coverage-first execution:

- you should expect a broad first-pass synthetic dataset
- likely in the range of **1k-3k QA rows**, depending on chunk count and filtering
- with much better completion odds than any uniform 6-10 QA/text strategy

If speed is optimized aggressively and QA density is held at 1 per chunk/text, expect the first overnight objective to be:

- maximize completed shards
- obtain a reliable throughput estimate
- produce a broad seed QA dataset, not a maximally dense one

If the workflow is **not** chunked and remains whole-document plus multi-QA:

- overnight completion risk is low
- cost and latency risk are high
- long-document failure/timeout probability is high

## Recommended next steps tomorrow

1. Confirm whether the thousand-text run may introduce a preprocessing step that chunks long texts.
2. Decide whether the first full-corpus pass targets:
   - 1 QA per text, or
   - 1 QA per chunk
3. Decide shard size (recommended: 50-100 texts).
4. Only after that, implement the operational pipeline changes.

## Bottom line

The current code should **not** be used unchanged for full-scale thousand-text direct production.

The practical path is:

- keep current code tonight
- adopt a chunked, **speed-first**, sharded execution plan tomorrow
- densify only after the first pass proves stable
