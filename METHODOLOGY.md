# Methodology & Empirical Lessons

This document details the mathematical pipeline implemented in **SlopScope** and the key design choices behind centered Top-K SAE slop detection and differentiable regularization.

---

## 1. Sentence-Mean Activation Capture & Exact Token-Span Alignment

### Why Sentence-Level Pooling?
Writing tropes often span several words. For each eligible sentence, SlopScope averages the residual stream over `[meas_start, meas_end)` in FP32 at each selected layer. Capture stores the means in FP16. Scoring uses the same pooling code.

### Model support (`models/`)

SlopScope asks Hugging Face for the text decoder and checks its layer stack against the text config’s `num_hidden_layers`. A standard decoder needs no SlopScope registration. If several stacks match, SlopScope reports the ambiguity.

For a model that needs an override, add one file under `src/slopscope/models/` named after the text config’s `model_type`, dropping a trailing `_text`. For example, a model with `model_type="example_text"` and an unusual decoder path can use this entire `models/example.py` file.

```python
LAYER_PATH = "model.language_model.blocks"
```

The path is relative to the checkpoint wrapper. Its parent is the decoder SlopScope calls. The same file can define `flex_options(capability)` for kernel settings (see [Gemma 4](src/slopscope/models/gemma4.py)) or `reduce_streams(states, config)` for multi-stream residuals (see [GLM-5 Next](src/slopscope/models/glm5_next.py)). Unsupported layer outputs and missing hooks fail the job.

### Chat alignment and segmentation

- Only assistant `content` supplies target sentences. The tokenizer’s chat template renders `reasoning` as context when supported. The [input format](README.md#chat-fields) is shared across capture and scoring.
- SlopScope uses `pysbd` with character offsets and reattaches closing delimiters such as the final asterisk in `*She leaned back.*`.
- By default, pooling skips the answer’s opening token if a sentence starts there and contains at least two tokens. SlopScope locates the start before filtering short sentences, so a short opener cannot shift the skip to a later sentence.
- **Chat alignment.** Capture and scoring tokenize the [same chat format](README.md#chat-fields). SlopScope maps character spans to token positions with the tokenizer's `offset_mapping` when the token boundaries match. Otherwise it decodes prefixes to locate each span. For templates such as Gemma 4 that insert an empty thought block, SlopScope renders the generation prompt with thinking disabled and appends the final assistant text.

---

## 2. Mean-Centering, Nuisance Residualization & Per-Layer Top-K SAEs

After capture, `discover` counts eligible target sentences per group. It shuffles the groups using `--seed` and reserves each group that fits in the remaining probe budget (default 5% of sentences, rounded to the nearest sentence). Groups larger than the budget stay in training. This keeps related chats together and can favor smaller groups in the probe. The selected group IDs are saved in `run.json`.

SlopScope excludes the reserved groups from both target and reference rows before fitting the nuisance regression, training SAEs or selecting examples for family discovery. The probe uses only the reserved target rows. It measures responses on unseen groups within this corpus. If a different distribution matters, supply its replies separately with `audit --probe`.

Transformer residual streams occupy an anisotropic cone dominated by surface structure (dialogue vs. narration, quotes, sentence length, turn depth, and reply position). Before training each layer's SAE, SlopScope:

1. Records the raw training mean $\mu_L = \frac{1}{N}\sum_{i=1}^N h_{L,i}$.
2. Regresses out a 10-column Ridge nuisance design matrix $F$ (intercept, `is_dialogue`, `has_quotes`, `has_asterisks`, `rel_pos`, `rel_pos^2`, `log1p(word_count)`, `log1p(turn_idx)`, `is_first_sent`, `is_last_sent` — excluding target-vs-reference cohort indicators so enrichment contrasts are preserved):
   $$W = (F^\top F + \lambda I)^{-1} F^\top H_L, \qquad R_L = H_L - F W$$
3. Projects onto the unit hypersphere: $x_i = R_{L,i} / \max(\|R_{L,i}\|_2, \epsilon)$.
4. Trains a [Top-K sparse autoencoder](https://arxiv.org/abs/2406.04093) (Gao et al., default $M = 2048$, $k = 16$) with an independent seed per layer, unit-norm decoder rows and an auxiliary dead-latent reconstruction loss (`aux_k = 64`, $\alpha_{\text{aux}} = 1/32$).

Discovery then runs the frozen `TopKSAEEncoder` over the raw training rows using $u = \operatorname{normalize}(h - \mu_L)$. This matches the scoring path, which only needs the saved mean and the SAE weights. The regression above is specific to fitting the SAE and finding examples.

For each latent, discovery saves the median of its positive activations on those rows and the scale used for scoring. A latent with no positive activations has median zero. Calibration uses the sparse Top-K winners in batches.
$$\text{med}_j = \operatorname{median}(a_j[a_j > 0]), \qquad \text{scale}_{\text{act}, j} = \max(0.05, \text{med}_j)$$

---

## 3. Centered Competing Top-K Encoder vs. Raw Decoder Projection

Compare naive linear projection $p_j(h) = h \cdot v_{\text{dec}, j}$ against SlopScope's centered Top-K encoder:
$$u = \frac{h - \mu_L}{\max(\|h - \mu_L\|_2, \epsilon)}, \qquad \text{pre} = (u - b_{\text{pre}}) W_{\text{enc}}^\top + b_{\text{enc}}, \qquad a(h) = \operatorname{ReLU}(\operatorname{TopK}(\text{pre}, k))$$

All $M$ features compete for $k$ active slots before the bank selects the features you kept. A kept feature fires only when its preactivation is positive and among the top $k$. Changing the model checkpoint can shift the mean and change which features win.

---

## 4. Cross-Layer Family Deduplication & Contrast Enrichment

SlopScope groups latents into families using decoder directions and discovery examples. Each latent contributes up to 12 high-activation sentences from distinct groups. Text matching ignores case and extra whitespace.

1. **Build chains.** Link adjacent layers when two latents are each other's best match by shared examples and decoder cosine. Even high cosine requires at least one shared example.
2. **Bridge gaps.** Compare unmatched chain ends with starts two layers ahead to bridge a single missing layer.
3. **Merge split chains.** Each pair of latents must share at least three distinct sentences to match by default (`--min-shared-merge`). Merge if the peak latents match. Otherwise, matching pairs must cover at least half of each chain and at least two different members on each side. A chain that joins a family cannot bring in further chains through its own matches.

Family discovery uses no held-out examples. Related families can still fire on the same sentence. The scorer counts each kept latent independently, including multiple members of one family.

Explorer can filter and sort by cross-group breadth (`n_groups`, normalized Shannon entropy $H \in [0, 1]$), activation plateau (`act10`), and target-vs-reference lift $\text{enrich} = (r_{\text{target}} + \epsilon) / (r_{\text{ref}} + \epsilon)$.

---

## 5. Reviewing latents and checking held-out examples

Families group related features for browsing. Each review decision addresses the displayed `(layer, latent_id)` pair. The Strong Activations filter requires a family spanning at least four layers, at least 15 groups, normalized group entropy ≥ 0.70 and tenth-example activation ≥ 0.50. These thresholds describe the examples' strength and spread. Semantic coherence requires inspection.

With `--lens`, `slopscope audit` uses Explorer’s matching rows in lens order. It takes the first matching latent from each family, skips boundary artifacts and breaks ties by layer then latent ID. Without `--lens`, it reads the selected pairs from `review.json`. Both paths measure held-out replies with the discovery mean and scales.

The probe score is activation divided by the saved scale. Explorer and the optional judge see up to ten strong hits (`z ≥ 1`) and eight moderate hits (`0.25 ≤ z < 1`). Each band takes one hit per group per round, strongest first within each group. The moderate band prefers groups absent from the strong sample. When a round has more candidates than slots, the sampler keeps up to three strongest examples and spaces the others across the remaining ranks. Counts include all hits, so the sample shows variety while the counts show frequency.

By default, only latents with four or more strong hits go to the judge. The optional judge estimates coherence in each band, whether the concept is an overused trope and whether it spans different wordings. These estimates describe the sampled text. Measuring the effect of an intervention requires a separate experiment.

With `--redpen`, the local token classifier scores every probe sentence once. Its sentence score is the maximum `slop` probability across content tokens, excluding padding and special tokens. For sentences longer than 128 tokens, we take the maximum across successive windows. A score of at least 0.70 counts as flagged.

Explorer reports Pearson’s *r* between each latent’s continuous activation and the RedPen score over **all** probe sentences, including sentences where the latent never fires. Constant inputs give an undefined correlation, shown as `n/a`. Flag rates use all hits in each band. A high rate on a handful of hits or hits from one group warrants checking the examples. These are sentence-level associations. They do not establish which phrase triggered the latent or what suppressing it would do.

Explorer shows the four judge estimates independently. It saves both kept and dropped feature IDs in `review.json`. Only kept features enter the bank.

The bank uses the selected layer and latent IDs with the discovery mean and scales. Each selected latent contributes its positive Top-K activation divided by its calibration scale. Probe counts can trigger the minimum-hit check at build time. Neither judge scores nor RedPen scores influence the weights or activations.

---

## 6. Collinearity Weighting, Unified Scoring & Differentiable Training Guards

- **Within-layer collinearity de-weighting:** $w_{\text{col}, i} = 1 / (1 + \sum_{j \neq i} \max(0, v_i \cdot v_j))$.
- **3-band depth balancing:** Early/mid/late layer bands are scaled to equal total weight.
- **Scoring.** Batch and HTTP scoring share the [same aggregation](src/slopscope/score/engine.py). For each scored sentence, `hits` counts every positive activation and `hits_z1` counts those with $z \ge 1$. A sentence contributes at most one to `sentences_with_strong_hit`, even if several features or layers reach that threshold. The comparison uses unrounded activations.
- **Averages.** Divide total hits by the number of scored sentences for `mean_hits_per_sentence`. Divide the number of sentences with a strong hit by that same denominator for `strong_hit_sentence_fraction`. Batch summaries weight each sentence equally, including for Huber loss. With no scored sentences, these metrics are zero.
- **Differentiable push-away loss (`LayerBankEntry.differentiable_loss`):** Combines optional sentence-length equalization weights (`length_weights`) on Huber excess with a `±5%` dead-band log-norm guard:
  $$\mathcal{L}_{\text{norm}} = \frac{1}{2}\Big(\operatorname{ReLU}(\log(\|h\|/\|h_{\text{ref}}\|) - \log 1.05) + \operatorname{ReLU}(\log 0.95 - \log(\|h\|/\|h_{\text{ref}}\|))\Big)^2$$
