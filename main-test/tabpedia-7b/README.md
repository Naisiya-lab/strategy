# TabPedia native inference on MMTab QA (official-v1)

Remote directory: `/nc1test1/lwj/strategy/main-test/tabpedia-7b`.
Use the existing `tabpedia` environment, official `code/`, weights and components.

## Evaluation scope

This protocol evaluates **TQA only (17,921 items)**, not all 49,726 MMTab items.
Other tasks remain explicitly unassessed, not zero-score predictions.
Previous all-task adapter results remain under `outputs/full/`; do not merge them
with this protocol or present the old numbers as native reproduction.

| MMTab task | Native mapping | Status |
|---|---|---|
| TQA: TABMWP, WTQ, HiTab, TAT-QA, FeTaQA, AIT-QA, TabMCQ | Table_VQA | Included |
| TFV, T2T | No reviewed native task-specific contract | Unassessed |
| TSD, TCE, TCL, MCD, RCE and OOD variants | Native structure/query returns boxes, not these MMTab targets | Unassessed |
| TR HTML/Markdown/LaTeX | Native structure recognition is not table serialization | Unassessed |

This conservative mapping is not a claim that the model cannot perform other tasks.
Additional mappings would be separate adaptation experiments. Official standalone
structure examples can still be evaluated in their native format.

## Reused official pipeline

The runner imports the installed `eval/eval_TabPedia.py` and calls its
`TabPedia_dataset`, `generate_table_vqa_qa` through the dataset, `tabpedia_collate_fn`,
and `Eval.predict`. Image markers, chat formatting, learned tokens, image transforms,
tokenization, generation and decoding are no longer reimplemented by the adapter.

QA text comes from `original_query`. Multiple-choice options are retained from
`input` with validated boundaries/labels. Added JSON response instructions are
excluded; no new response instruction is added. Dataset `answers` is an empty
placeholder. Reference answers, table contents and reference boxes never enter
inference. Titles/units outside `original_query` are not separately injected.
This input choice is part of the protocol and differs from the old MMTab adapter.

Generation matches the official QA launcher: greedy, `max_new_tokens=3000`,
`repetition_penalty=1.1`. Official `temperature=0.7` is retained but inactive with
`do_sample=False`; its warning is expected. Official tokenizer truncation is retained.
The adapter no longer reduces the output budget to fit the configured context.

Loading retains the existing verified path: official `TabPediaModel`, local model
paths, CPU checkpoint loading and independently verified frozen CLIP. Other missing
or unexpected checkpoint keys stop startup. Unused training-only XTuner config
imports are removed after checking they are not referenced. These are explicit
loading adaptations, not a byte-identical invocation of the official CLI.

Sources:
- https://github.com/sakura2233565548/TabPedia/blob/main/eval/eval_TabPedia.py
- https://github.com/sakura2233565548/TabPedia/blob/main/tools/dataset/utils.py
- https://github.com/sakura2233565548/TabPedia/blob/main/eval_TabPedia.sh

## First compare against bundled official QA examples

```bash
conda activate tabpedia
cd /nc1test1/lwj/strategy/main-test/tabpedia-7b
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cusparse/lib:$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES=0 python verify_official.py official
CUDA_VISIBLE_DEVICES=0 python verify_official.py adapter
python compare_traces.py
```

New traces go to `outputs/official_compare_v2/`. The checker requires equal input
IDs, masks, image tensor hashes, generation parameters and output tokens for all
three examples. Investigate any mismatch before a full run. Passing bundled examples
does not establish MMTab accuracy.

## Smoke, full supported scope, scoring

```bash
bash test.sh smoke --gpus 0
bash score.sh --run outputs/official-smoke
# After inspecting the comparison and smoke outputs:
bash test.sh full --gpus 0,1,2,3
bash score.sh --run outputs/official-full
# Optional untouched MMTab scoring alongside V2 normalization:
bash score.sh --run outputs/official-full --normalization raw
```

Smoke selects four per QA dataset (28 items), seed 42. Full means all supported QA
items, not every MMTab task. `coverage.json` and the report state this scope.
The seven QA datasets retain the frozen MMTab scoring functions and V2 normalization;
raw scoring is also available. No new model-specific answer conversion is introduced.

Repeat an inference command to resume. Completed/error attempts are skipped;
`--retry-errors` retries and archives errors. Each result is atomically written and
fsynced. Corrupt records stop resume. GPU allocation may change; changed inputs,
code, model metadata or settings require a new `--run-name`. Each GPU worker displays
tqdm progress, speed and ETA for remaining items. One full model is loaded per GPU.

```bash
bash test.sh full --gpus 0 --retry-errors
bash test.sh export --run-name official-full
```

Scoring rejects incomplete, mock, and incomplete-scope full runs. Outputs include
`manifest.json`, `coverage.json`, `samples/`, `predictions.jsonl`, `summary.json`,
and `metrics_normalized/` (or `metrics/` for raw scoring). Old outputs are not overwritten.

CPU checks: `python -m unittest discover -p 'test_*.py'` with scoring dependencies.
Real GPU equivalence and MMTab accuracy must be checked on the remote machine.
