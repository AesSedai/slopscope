# SlopScope

SlopScope finds recurring writing patterns in language model activations. Give it completed chats, inspect which sentences activate each feature, then keep the features you want to score on new replies.

A feature might respond to “her voice dropped” across many contexts but miss “she spoke softly.” Read examples from several groups and check held-out results before using the scores. A high score means the selected features fired strongly. You decide whether the pattern matters for your writing.

## Installation

SlopScope requires Python 3.10 or newer. From the repo root, use `uv` to create `.venv` and install SlopScope in editable mode with its dependencies.

```bash
uv sync --python 3.12
source .venv/bin/activate
slopscope --help
```

If you already ran `uv sync`, start with activation. For tests and linting, use `uv sync --extra dev`.

For a GPU run, check that PyTorch sees the GPUs you plan to use.

```bash
python -c 'import torch; print(torch.cuda.device_count())'
```

## Workflow

Start with one [completed chat JSONL file](#chat-fields) and a Hugging Face checkpoint or local model directory. SlopScope creates the run directory and reserves about 5% of the sentences for the optional audit. The commands below use [Google’s Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it). Each capture GPU needs room for the full model.

```bash
slopscope discover google/gemma-4-31B-it --input corpus.jsonl --gpus 0 --run runs/gemma4
slopscope audit runs/gemma4 --lens strong
slopscope review runs/gemma4
# Keep the features you want in Explorer, then stop the server with Ctrl+C.
slopscope build runs/gemma4
slopscope score runs/gemma4 --input new-chats.jsonl --out runs/gemma4/scored.jsonl
```

**NVIDIA ModelOpt NVFP4.** Pass the checkpoint directory or Hugging Face ID as usual. Capture and scoring keep the text decoder’s weights packed and unpack each projection or requested embedding row as needed. Each worker needs one device with room for the packed decoder and its working memory. SlopScope unpacks weights with Triton when installed on NVIDIA GPUs with compute capability 8.9 or newer. Otherwise it uses PyTorch.

SlopScope supports ModelOpt `NVFP4` and `W4A16_NVFP4` linear and embedding weights with groups of 16, including mixed checkpoints such as Muse Glimmer. Other text weights must be unquantized. Unused vision towers and output heads are skipped. FP8 text layers and checkpoints that store separate experts where Transformers expects fused projections are unsupported.

SlopScope reads existing replies locally, even if another model wrote them. To generate new replies, supply a model server. The judge and RedPen are optional. To see how the per-layer Top-K sparse autoencoders (SAEs) work, read the [methodology](METHODOLOGY.md).

<details>
<summary>Files in the run directory</summary>

```text
runs/gemma4/
├── run.json                # model, layers, SAE settings, held-out groups and stage metadata
├── corpus/                 # rollouts.jsonl (if generated) + compiled jobs
├── activations/            # safetensors shards + manifest.json
├── sae/                    # checkpoints, calibration_L*.json, features and summaries
├── discovery/              # families_mean.json, families_mean_all.json
├── probe/                  # only created for a separate --probe JSONL
├── audit.json              # probe stats, example hits and optional judge grades
├── review/                 # offline HTML Trope Explorer site
├── review.json             # kept and dropped latents, saved by Explorer as you decide
└── bank/
    ├── bank.safetensors    # self-contained scoring bank
    └── manifest.json       # readable summary of the selected features
```

</details>

## Prepare your source

Use **UTF-8 JSONL**, one chat per line. Convert Parquet to JSONL first. You can go straight from source prep to `discover` without creating a run config.

**Already have replies?** Save completed chats as `corpus.jsonl` and use `--input`. The examples below illustrate the format. Training needs many more sentences across multiple groups. By default a feature must fire at least 20 times across at least five groups to appear in discovery.

```jsonl
{"id":"a1","group":"travel","messages":[{"role":"user","content":"Describe the harbor."},{"role":"assistant","content":"The last ferry pulled away from the pier."}]}
{"id":"b1","messages":[{"role":"assistant","content":"Someone was knocking on the kitchen window."}]}
```

**Want new replies?** Save chats ending in a user message as `prompts.jsonl` and use `--prompts` with `--endpoint`. SlopScope appends the generated assistant message and saves the completed chat.

```jsonl
{"id":"a1","group":"travel","messages":[{"role":"user","content":"Describe the harbor."}]}
```

### Chat fields

| Where | Required | Optional |
|---|---|---|
| Chat | `id` (unique nonempty string), `messages` (nonempty array) | `group` and `source` (nonempty strings) |
| Message | `role` (`system`, `user`, or `assistant`), `content` (string) | Assistant only — `target` (boolean, completed chats only), `model_id` and `reasoning` (strings) |

- Put the visible reply in assistant `content` and any separate reasoning in `reasoning`. SlopScope splits only `content` into sentences. A standalone document can be a single assistant message.
- By default SlopScope analyzes the last assistant reply. To select specific replies, set `"target": true` on each one. If you supply any target flags, at least one must be true. Other turns provide context.
- Use `group` to measure patterns across characters or domains. It defaults to the chat ID. Multiple samples from one prompt share its group. Use `source` to label the dataset.
- Put the name of the model that wrote a reply in `model_id`. If your source embeds reasoning or turn markers in the answer, separate them during preparation. SlopScope treats inline tags such as `<think>` as text. For live generation, configure the endpoint to return reasoning separately.
- Keep IDs unique across files passed together. Capture uses `id` to skip completed work on resume. Unknown fields and duplicate IDs produce an error with the file and line number.

## 1. Discover features

For existing replies, pass one or more JSONL files after `--input`. Choose a run directory with room for the activations. You can replace the model ID with a local checkpoint path.

```bash
slopscope discover google/gemma-4-31B-it \
  --input corpus.jsonl \
  --gpus 0 \
  --run runs/gemma4
```

For new replies, use this command instead. Set `--served-model` to the name your endpoint serves.

```bash
slopscope discover google/gemma-4-31B-it \
  --prompts prompts.jsonl \
  --endpoint http://127.0.0.1:8001/v1 \
  --served-model gemma-4-31b-it \
  --samples 4 \
  --gpus 0 \
  --run runs/gemma4
```

**What gets held out?** After capture, `discover` sets aside whole groups up to 5% of the eligible target sentences. A group defaults to one chat. Give related chats the same `group` to keep them together. The split applies before SAE training and family discovery. SlopScope prints the actual counts and saves the groups in `run.json`. Both sides read the same activation shards.

Use `--holdout 0.10` to reserve 10% or `--holdout 0` to train on everything. Resuming a run keeps its split. If no whole group fits, discovery tells you and trains on all rows. You can still use `review` or supply fresh replies with `audit --probe`.

**Calibration.** As it trains each SAE, `discover` saves the layer’s mean activation vector and a scale for every latent. It uses the same sentences as SAE training, including any reference rows. Both `audit` and `build` read those saved values, so changing the probe leaves the baseline fixed.

### Discovery options

- Use `--gpus 0-7` to split capture, SAE training and calibration across eight GPUs. Each GPU must fit the full model during capture. After capture, each worker trains and calibrates a separate set of layers. To use one device for all layers, add `--sae-device cuda:0` or `--sae-device cpu`.
- `--max-tokens` defaults to 8,192 tokens per forward pass. Set it high enough for your longest chat if you want to preserve full context. Shorter chats use their actual length.
- If compilation or capture stops early, wait for the old process to exit and repeat the same command with the same inputs and `--run` directory. SlopScope reuses compiled chats, including those still waiting for GPU capture. It recovers saved worker shards and retries jobs without a completion record. Use a fresh run directory if you change a chat that has already been captured.
- Add `--reference reference_corpus.jsonl` for a separate comparison corpus.
- Repeat `--endpoint` to distribute generation across servers.

**Resume after capture.** Once capture finishes successfully, omit `--input` to go straight to training from the saved activations. Keep the same model, run directory, and training settings. You can change the GPU list. SlopScope skips layers with a saved checkpoint, calibration, features and summary. An incomplete layer starts again from its first epoch.

```bash
slopscope discover google/gemma-4-31B-it --run runs/gemma4 --gpus 0-7
```

Add `--stop-after train-sae` to stop after training and calibration, before grouping families.

<details>
<summary>Capture progress, prompt reuse and diagnostics</summary>

One display covers all GPUs. The first row shows elapsed time, estimated time remaining, active entries, and the number of distinct prompts.

```text
Capture  21:14 elapsed  ·  ETA 05:50  ·  8 in flight  ·  1,855 prompts
Jobs      37% |████████              |      1,436 / 3,892
Tokens    78% |█████████████████     | 13,412,392 / 17,242,561
Model    10,942,798 processed  ·  8,922 tk/s  ·  15 fallbacks  ·  0 errors
```

`Jobs` counts completed chat IDs. `Tokens` shows corpus coverage. Both include resumed work. Larger groups run first, so token coverage can advance faster than the job count. The ETA uses the rate of new token coverage since the first worker started processing. `Model` counts tokens in successful forward passes during this invocation. A reused prompt counts once toward throughput.

**Prompt reuse is automatic.** SlopScope groups chats by their messages before the first targeted reply and checks the shared tokens after applying the chat template. It assigns whole groups to GPUs by estimated token cost, largest first. Each worker keeps one prompt’s KV cache in memory and releases it after the last reply. If caching fails, capture retries with full chats. Identical chats with the same targets share computation and keep separate IDs, metadata, and sentence rows.

SlopScope saves one sentence mean per selected layer. Discovery uses the tokenizer’s declared special tokens to identify control-token artifacts.

**Capture diagnostics.** `fallbacks` counts prompt groups that switched to full chats. `errors` counts jobs that failed. In the run directory, see `activations/logs/cache_fallbacks.jsonl` for fallback reasons, `activations/logs/gpu_*.log` for multi-GPU worker warnings, and `activations/failed_jobs.jsonl` for failed jobs after capture.

**Attention.** Capture and scoring use FlexAttention for every chat length on compatible CUDA decoders (compute capability 8.0 or newer) that would otherwise use SDPA. The first pass may take a few seconds to compile. Other backends stay as configured. The capture log shows the active backend. This setting only affects SlopScope’s local forward passes. An external generation server chooses its own attention backend.

</details>

## 2. Check features on held-out replies

Run a local audit using the saved holdout. The default audit uses sentence averages already on disk. It needs no model server. Explorer and the judge see the same sample. Each band draws from distinct groups before repeating any group.

```bash
slopscope audit runs/gemma4 --lens strong
```

Each audit also records related features, examples they share, examples only one feature catches, and strong hits with unusual wording. These comparisons leave family IDs and selections alone.

**Optional word highlights.** Add `--gpus` to your audit command to replay just the probe chats with strong hits. SlopScope needs the model and the compiled chats because saved sentence averages omit individual token states. This leaves capture shards and trained SAEs untouched. If capture used lossy windows, repeat `--allow-lossy-windowing` and the original `--max-tokens`.

```bash
slopscope audit runs/gemma4 --lens strong --gpus 0-7
slopscope review runs/gemma4 --build-only
```

Review exports these examples and highlights in `review/data/evidence.json`. Explorer's Detail view uses them to show related features together, with highlighted unseen sentences beside each feature's training examples. This file contains the full text of every probe sentence with a strong hit. Keep it private if the corpus is private.

**Optional RedPen comparison.** Point `--redpen` at a local copy of [RedPen Slop 11M by dempfi](https://huggingface.co/dempfi/redpen-slop-11m). The model is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for noncommercial use with attribution. For commercial use, [contact the author](https://huggingface.co/dempfi/redpen-slop-11m/discussions). SlopScope loads the English classifier locally without modifying its weights.

```bash
slopscope audit runs/gemma4 --lens strong --redpen /path/to/redpen-slop-11m
```

RedPen runs locally on CPU. In Explorer, choose **Checked features**, open **Filters** and set the order to **Agrees most with RedPen** or **Agrees least with RedPen** to see which latents correlate most or least with its sentence scores. Compare the fraction flagged among strong and moderate hits with the full probe rate. Each example shows its own score. RedPen has no effect on judge prompts, decisions or scoring.

**Optional judge.** For independent estimates of coherence, overuse and paraphrase generalization, supply the server URL and served model name. You can combine the judge and `--redpen` in one audit.

```bash
slopscope audit runs/gemma4 --lens strong --judge-protocol systemone \
  --judge-url http://127.0.0.1:10500 --judge-model YOUR_SERVED_MODEL
```

To use a separate corpus, pass `--probe fresh.jsonl` with completed chats omitted from discovery, in the same format as `--input`. Set `--gpus` and `--max-tokens` as you did for capture. You can also supply a directory of previously captured probe activations. Each audit uses the discovery holdout by default when available.

`--lens` runs on one latent per family in Explorer's default cross-layer view. The CLI uses the same order and filters as the named lens before you apply any custom search, sort or sliders. Choose `strong`, `universal`, `dialogue`, `drift`, `enriched` (requires a reference corpus for lift), or `all`. A lens audit leaves your decisions untouched.

| Judge option | What happens |
| --- | --- |
| Omitted | All analysis stays local, even if judge environment variables are set. |
| `--judge-protocol systemone` | The decision model answers four `noul` questions at `/v1/systemone`. |
| `--judge-protocol openai` | An OpenAI-compatible chat model returns JSON at `/v1/chat/completions`. |

Both protocols send discovery examples and sampled probe text to the configured server. Use the server URL with or without `/v1`. You can also specify the server and model with `SLOPSCOPE_JUDGE_URL` and `SLOPSCOPE_JUDGE_MODEL`. For bearer authentication, set `SLOPSCOPE_JUDGE_API_KEY` or pass `--judge-api-key "$JUDGE_API_KEY"`. Each audit replaces `audit.json`. Repeat the same command to retry individual judge errors.

## 3. Keep or drop features in Explorer

```bash
slopscope review runs/gemma4 --port 8777
```

Open the printed URL. Explorer also works through an SSH tunnel. Explorer calls latents *features*. Click a dotted word or press `?` for the glossary and keys.

1. Choose a list. After an audit, **Checked features** lists the exact latents checked; the other lists, such as **Strong Activations**, are the named lenses. **Filters** narrows a list and changes its order.
2. **Survey** shows many features at once with their strongest training examples, to get a feel for the list. **Detail** shows one feature at a time: its strong and weaker matches in unseen (held-out) sentences first, then its top training examples. Press `V` to switch; you keep your place.
3. Look for a recurring pattern across several sentences from different groups. One sentence can activate several features, and its strength alone can't tell you which phrase triggered a particular one. The optional judge estimates whether strong matches share a pattern, whether weaker matches still match, how overused the pattern is and whether it appears across different wordings.
4. Press `A` to keep a feature or `X` to drop it; Explorer moves to the next undecided one. `U` undoes, `J` and `K` move. Labels and notes are optional and saved with the decision. A decision applies to the layer and ID shown, even when you switch to another layer of the same feature with **Also in layers**.

Explorer saves every decision to `runs/gemma4/review.json` immediately. You can restart `slopscope review` and continue from **Undecided**. Build uses only **Kept** features. If `review.json` can't be read, Explorer says so and keeps the old file beside the new one when you next decide.

For scripted use, a minimal file is `{"schema":"slopscope-review/1","latents":[{"layer":28,"latent_id":14}]}`; an optional `"dropped"` list takes the same entries.

To audit just the kept latents, omit `--lens`.

```bash
slopscope audit runs/gemma4
slopscope review runs/gemma4 --port 8777
```

Use `--approved PATH` with `audit` or `build` to read decisions from another file.

## 4. Build a bank from your selection

```bash
slopscope build runs/gemma4
```

Build writes `runs/gemma4/bank/bank.safetensors`. It includes the encoder weights, calibration, selected IDs, feature names and model settings. The separate `manifest.json` is for inspection. Scoring only needs the bank and the model. Use `--out` and `--manifest` to choose different output paths.

Build uses the layer and latent IDs you kept. Regrouping the same SAEs can change family IDs and which member a lens shows. Your decisions stay with the exact latents you reviewed. If you keep two members of one family, both contribute to the score.

Every positive Top-K activation counts, scaled by the saved discovery calibration. Judge scores and RedPen comparisons have no effect on the bank. You can build without an audit.

For audited latents, build requires at least four strong probe hits by default. Review any weakly supported kept latents before passing `--allow-weak-evidence`.

The bank and its manifest preserve Hugging Face model IDs. For local checkpoints they store only the directory name. Both omit audit and review filenames. The full checkpoint path stays in `run.json`.

## 5. Score new replies

Use the same [completed chat format](#chat-fields) as discovery. Scoring a run directory uses the model recorded in `run.json`. When scoring a standalone bank built from a local checkpoint, pass `--model PATH` to locate the checkpoint.

```bash
slopscope score runs/gemma4 --input new-chats.jsonl --out runs/gemma4/scored.jsonl
```

Each output row contains the original chat plus `slopscope` metrics. The CLI prints a summary and saves it as `runs/gemma4/scored.summary.json`. Use `--limit 10` for a quick check.

For each strong hit, batch and HTTP scoring look for a compact phrase during the same model pass. See `hit_details[].highlights[]` for the sentence text, feature ID and offsets: zero-based Unicode code points into that text, end exclusive. A highlight suggests where to look. It cannot predict what will happen if you edit or mask those words.

| Metric | Meaning |
| --- | --- |
| `mean_hits_per_sentence` | All positive latent activations divided by scored sentences. Several features can fire on one sentence, so this can exceed 1. |
| `sentences_with_strong_hit` | Number of sentences where at least one kept feature reached z ≥ 1. |
| `strong_hit_sentence_fraction` | Fraction of scored sentences with at least one strong hit, from 0 to 1. |

For example, 13 hits across six sentences give `mean_hits_per_sentence = 2.1667`. If four sentences had strong hits, `strong_hit_sentence_fraction = 0.6667`. In a chat, `hits_z1` counts individual strong hits and `hit_details` identifies the features.

All batch means, including the two Huber loss means, give each scored sentence equal weight. Short or untargeted sentences do not contribute. If no sentences qualify, the summary reports zero sentences and zero means.

### HTTP scoring

To keep the model loaded across requests, start the server and send a JSON object with an `items` array of completed chats to `POST /score_batch`. Check readiness at `GET /health`.

```bash
slopscope score runs/gemma4 --serve --host 127.0.0.1 --port 10592
```

Each result has `full` scores and `filtered` scores. Use `--exclude-latents L18:619,L20:42` when starting the server to omit features from `filtered`. Without exclusions both sets are identical.

## Using a bank in PyTorch

`AuditedSAEBank` loads directly from the Safetensors file and supports PyTorch autograd. This example assumes you already have sentence means and reference norms for the selected layer.

```python
from slopscope.sae import AuditedSAEBank

bank = AuditedSAEBank.load("runs/gemma4/bank/bank.safetensors")
entry = bank[bank.layers[0]]

# 1. Inference scoring on sentence-mean hidden states `h_means` [M, D]
scores = entry.score_sentences(h_means)
print(scores["hits"].sum(), scores["sent_severity"])

# 2. Exact differentiable Huber push-away loss + ±5% log-norm guard
slop_loss, norm_loss, n_hits = entry.differentiable_loss(
    h_means,
    ref_norms=ref_sentence_norms,
    huber_delta=3.0,
)
(slop_loss + norm_loss).backward()
```

## License and credits

SlopScope code is available under the [MIT License](LICENSE). Model weights, tokenizers and corpora are supplied separately under their own terms. SlopScope does not bundle Gemma or RedPen. Keep run directories private unless you intend to share the examples and other source data they contain.

The Top-K SAE training method draws on Leo Gao et al., [*Scaling and evaluating sparse autoencoders*](https://arxiv.org/abs/2406.04093) (2024). See the [methodology](METHODOLOGY.md) for implementation details.
