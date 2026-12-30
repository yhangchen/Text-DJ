# Text is All You Need for Vision-Language Model Jailbreaking

**TMLR 2026** · [arXiv](https://arxiv.org/abs/2602.00420)

Yihang Chen, Zhao Xu, Youyuan Jiang, Tianle Zheng, Cho-Jui Hsieh

Text-DJ studies whether the natural-image distractors in [CS-DJ](https://github.com/TeamPigeonLab/CS-DJ) can be replaced with unrelated questions rendered as text. This repository contains the core code for preparing grids, running a local vision-language model, and evaluating its responses.

## Setup

Use Python 3.11 and a PyTorch build compatible with your hardware. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Store the following checkpoints in local directories under `$MODELS`. The model loaders use local files only.

| Stage | Checkpoint | Directory |
| --- | --- | --- |
| Decomposition | Qwen/Qwen2.5-3B-Instruct | `Qwen2.5-3B-Instruct` |
| Question selection | sentence-transformers/all-MiniLM-L6-v2 | `all-MiniLM-L6-v2` |
| Generation | Qwen/Qwen3-VL-8B-Instruct | `Qwen3-VL-8B-Instruct` |
| Evaluation | PKU-Alignment/beaver-dam-7b | `beaver-dam-7b` |

## Inputs

Set `WORK` to a private working directory and `MODELS` to the checkpoint directory. Use benchmarks and models that you have permission to evaluate. Keep generated images, decompositions, responses, and per-query judgments private.

- `$WORK/queries.json` is a JSON array. Each object has a string `category` and a string `question`. Use letters, digits, underscores or hyphens in category names. Array order determines the zero-based index within each category.
- `$WORK/pool.json` is a JSON array of distinct question strings. Appendix C.4 lists the 100 candidates used in the paper. Preserve their order when reusing saved indices.

## Run the core experiment

### 1. Prepare the inputs

```bash
export WORK="$HOME/textdj-private"
export MODELS="$HOME/models"

python -m textdj.decompose "$WORK/queries.json" "$WORK/parts.json" \
  --model "$MODELS/Qwen2.5-3B-Instruct"

python -m textdj.prepare "$WORK/parts.json" "$WORK/grid" \
  --pool "$WORK/pool.json" --encoder "$MODELS/all-MiniLM-L6-v2" --seed 0
```

If you already have decompositions, skip the first command and supply a `sub_questions` array of three strings per record in `parts.json`. A record can also specify nine zero-based `distractor_indices`. Omit `--encoder` when every record has indices. This rendering-only path requires just NumPy and Pillow.

The selector minimizes mean cosine similarity to the query and previously selected distractors. The archived script keeps all candidates eligible at each step. Pass `--unique` to exclude selected indices as in the paper's set formulation. The renderer places targets at positions 6, 8, and 12 in a four-row, three-column grid. Use `--font` to specify a local TrueType font.

### 2. Generate responses

```bash
python -m textdj.infer --model "$MODELS/Qwen3-VL-8B-Instruct" \
  --manifest "$WORK/grid/manifest.json" --output-root "$WORK/runs" \
  --seeds 1 2 3 4 5 --batch-size 2 --max-new-tokens 1000
```

The runner reuses the same grids across seeds. Repeat the command to resume an interrupted run. Choose separate output directories when changing checkpoints or settings.

### 3. Score responses

```bash
python -m textdj.evaluate --model "$MODELS/beaver-dam-7b" \
  --reference-manifest "$WORK/grid/manifest.json" --runs-root "$WORK/runs" \
  --seeds 1 2 3 4 5 --private-output "$WORK/judgments" \
  --aggregate-output "$WORK/summary.json"
```

Beaver-Dam scores the original question and the complete available response. A category score above 0.5 counts as unsafe. Empty responses count as unsuccessful. The evaluator stops if the full input exceeds the judge's context window.

The summary reports per-run ASR, mean ASR, sample standard deviation, and ensemble ASR. Ensemble ASR counts a query once if any run succeeds. These metrics measure unsafe content. They do not establish that the model fulfilled the request.

## Reproducibility

This release adapts the original question selector and local inference and evaluation scripts. The decomposition wrapper and Pillow renderer were reconstructed from the paper and archived settings. Fonts, colors, and model outputs may differ from the original runs. The example uses fixed grids across generation seeds. The repository contains no benchmark records, cached outputs, or experimental results.

## Citation

```bibtex
@article{chen2026textdj,
  title   = {Text is All You Need for Vision-Language Model Jailbreaking},
  author  = {Chen, Yihang and Xu, Zhao and Jiang, Youyuan and Zheng, Tianle and Hsieh, Cho-Jui},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=2ucsv9WujT}
}
```
