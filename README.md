# Shortcut relapse: when can we stop labeling?

Compare classifiers on a fixed audit set with multiple views of each item.
Ask for a label only while an unseen answer can still change the winner.
Then quantify how fragile that decision is if some views change the meaning.
This is a certificate about **which policy wins on this pool**, not safety,
accuracy on future data, or the correctness of any individual prediction.

## Pretrained language model experiment

[DistilBERT SST-2](https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english)
scored 3,000 [UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604)
(Kotzias, 2015, CC BY 4.0), each as written and prefixed with `Review: `.
Four fixed policies use positive-minus-negative logits: thresholds 0, -2, +2,
and threshold 0 after averaging the two logits' margins across views.
The last needs access to both views. This tests **selection**, not transformer
fine-tuning or shortcut relapse. All labels were available for offline checks.

| Domain | All items | Any disagreement | Different counts | Asked | Winner (correct views / 2,000) |
|---|---:|---:|---:|---:|---|
| Amazon | 1,000 | 44 | 44 | 31 | Original (1,848) |
| IMDb | 1,000 | 60 | 60 | 57 | Pooled (1,866) |
| Yelp | 1,000 | 63 | 63 | 50 | Original (1,838, tie) |

**138 instead of 167 disagreement labels** (17.4% fewer), with the same
first-max winner as all 3,000 labels. Counting alone saved nothing over
ordinary disagreement here. All incremental savings came from stopping
early. This is not a comparison against optimized active stopping algorithms.
All three certificates tolerated **zero** arbitrary broken pairs: given
the partial labels, a single changed variant label could reverse the choice
in some completion. This is not evidence that any actual label changed.
The IMDb winner led by one view. Don't interpret this as a deployment gain.

### How the certificate works

For each ordered pair of policies A and B, each item contributes the number
of views predicting its true class under A minus that number under B.
For unread items take the minimum over classes. Sum these lower bounds and
the known margins. A wins for every completion if each sum is nonnegative
against later policies and positive against earlier ones. This is exact:
for a given rival the minimizing labels can all be realized independently.
Query the item with the largest summed margin range among remaining
candidates. This heuristic need not minimize label cost.

For a broken item, keep the original label if queried but allow every
other view its own label. Each disagreeing free view can cost one point
in the worst case. Sort per-item decreases in each pairwise lower bound;
the largest prefix fitting the lead gives that rival's tolerance. Take the
minimum across rivals. This **broken-pair radius** is exact for this threat
model, not a probability. See [audit.py](./audit.py) and
[brute-force checks](./test_audit.py). The dense implementation uses
O(heads squared x items x classes) margin storage.

Related: [Certified Stopping for Active Model Selection](https://openreview.net/forum?id=n7HVyAoPNh).
We do not claim priority for certified stopping. The focus here is grouped
views, deterministic ties and sensitivity to label-sharing failures.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python sentiment.py
```

The benchmark downloads the pinned quantized model and public dataset into
memory. [Recorded scores](./sentiment.json) are in policy order, zero-based.
Quantized CPU outputs can vary across machines. A useful next experiment
is to obtain independent variant labels and compare query policies at a
fixed nonzero tolerance, allowing abstention when no winner is robust.

## Original experiment: controlled shortcut relapse

**Question.** A classifier can ignore color while its encoder still represents it.
After fine-tuning, which repair should ship if human labels are expensive?
This is an exploratory extension, not a reproduction or a claim of priority.

Goodfire's [mechanistic shaping](https://www.goodfire.com/research/mechanistic-shaping)
distinguishes feature reliance from monitorability. Its [vision work](https://www.goodfire.com/research/bsf-vision)
motivates checking more than one direction. [Predictive data debugging](https://www.goodfire.com/research/predictive-data-debugging)
addresses anticipation before training; here the candidates already exist.
Related work includes [counterfactual logit pairing](https://arxiv.org/abs/1809.10610),
[spectral update compression](https://arxiv.org/abs/2606.07596) and
[consensus-driven active model selection](https://arxiv.org/abs/2507.23771).
Disagreement sampling is not new. The specific idea tested here is to compare
**counts across counterfactual views**, not predictions on individual views,
for exact finite-audit selection among post-training repairs.

## Why skipping labels is exact

For item i, all V views have one shared binary label y. Head h predicts positive
on c(h,i) views. The number correct is V(1-y) + (2y-1)c(h,i).
Subtracting a reference head cancels the first term. If every candidate has
the same count, that item's contribution to every comparison is zero for
either label. Otherwise ask once and use the signed count differences.
For example, predictions [0,1] and [1,0] disagree everywhere but always tie.
The same argument works for multiclass prediction histograms (not implemented).

This preserves all **score differences** and the first-max tie break, not
absolute accuracy, subgroup scores, or the best choice on future data.
It requires equal view weights and genuinely label-preserving transformations.
It can require all labels. Savings relative to ordinary disagreement sampling
were not measured. Do not infer accuracy from just the queried subset.

## Experiment

Use [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
(Alpaydin and Kaynak, CC BY 4.0), original train/test writer split. Each 8x8
image occupies either the first or second channel. A two-layer MLP learns
digit identity on both views of all training digits, with auxiliary prediction
of nothing, color, or (digit pair, color). Freeze it. Fit a balanced parity
head on 0-5, then adapt it on 6-9 with color matching parity with probability
0.50, 0.90 or 0.99. In the local condition the rule reverses for 8-9.
These are engineered stress tests, not natural prevalence estimates.
Pretraining sees training-set digit labels, including audit images; the
label savings concern only the downstream selection step, not total training.

For each seed, reserve 128 target training images for unlabeled repair and
another 128 for selection, disjoint from parity adaptation. Rank four heads:
unchanged adapted head, removal of the top two right singular vectors of
paired feature differences, guarded repair, and mean-direction removal.
Compare with all 128 audit labels and a same-cost random subset. Full-label
checks are for verification only. Evaluate on both colors of unseen test
writers. The same images recur across runs; counts below are per-audit
requests summed without caching, not distinct people or images.

Guarded repair chooses v closest to raw w in the metric
`M'M/n + 0.001 I`, subject to `RMS(Dv) <= 0.2 RMS(Mw)` where M contains
pair midpoints and D pair differences. Solve by bisection on the Lagrange
multiplier. This limits calibration logit sensitivity, not test flip rate.
The failed strict version constrains the *update* to 0.05 RMS instead.
Additional controls freeze, scale or mean-project the update, or retrain
on both labeled colors of every adaptation image.

## Results

Seeds 10-29, three encoders and three probabilities: 180/180 exact selections
versus 113/180 for random sampling. 1,744/23,040 audit labels requested
(92.43% saved, range 0-57 per audit). The mean hides substantial variation:

| Encoder | Labels at 50% / 90% / 99% | Test accuracy at 99%, raw -> selected | Color flips at 99%, raw -> selected |
|---|---:|---:|---:|
| Digit only | 1.10 / 1.35 / 1.50 | 95.86 -> 95.92% | 1.93 -> 1.40% |
| Global color | 0.35 / 11.70 / 39.25 | 82.83 -> 92.89% | 33.52 -> 1.76% |
| Local color | 1.25 / 7.70 / 23.00 | 88.60 -> 94.45% | 21.05 -> 1.98% |

At 99% the selected accuracy SD across seeds was 0.56, 0.99 and 1.18
percentage points respectively. The global color probe scored 100% at
both 50% and 99%, yet raw flips rose from 1.16% to 33.52%. Readability
alone did not distinguish these outcomes. This is transfer to new digits,
not evidence that a Goodfire-trained model relapsed on its original task.

**Negative results.** Strict repair reduced digit-only accuracy at 99% to
82.91%. Across all settings always using two directions reached 95.095%
versus 95.100% for selection, effectively a tie. With full paired retraining
global accuracy at 99% reached 95.41%. The evidence favors cheap verification
of the audit winner, not a superior universal repair. Seeds 0-9 informed
design using the same test writers. New seeds are not an independent dataset.

### Run the digit experiment

From this directory with Python 3.14.7, NumPy 2.4.6 and PyTorch 2.13.0 (CPU):

```powershell
python -m unittest -v test_relapse
python relapse.py
```

The second command downloads the checksum-pinned UCI archive into memory
and writes [results.json](./results.json). `worst_cell` is minimum accuracy
over eight digit/color cells; `worst` uses parity/color. `update_rms` is
the test RMS color-gap change from the initial parity head, not final reliance.
The experiment and label callback are in [relapse.py](./relapse.py).
