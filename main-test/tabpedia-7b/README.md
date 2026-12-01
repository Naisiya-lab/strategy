# TabPedia official inference pipeline on all MMTab-eval tasks

Protocol: `official-mmtab-v2`. Remote directory:
`/nc1test1/lwj/strategy/main-test/tabpedia-7b`.
Use the existing `tabpedia` environment, official `code/`, weights and components.

## Scope and input contract

All 49,726 MMTab-eval samples are included: TQA, TFV, T2T, TSD, TCE, TCL,
MCD, RCE, TR and OOD variants. No task is excluded based on its task label.
Each annotation's `input` is passed verbatim as the question, retaining table
context, units, choices, requested output format and JSON instructions.
`original_query` is not substituted, and no new task instruction is appended.

Every sample uses the official `Table_VQA` generation branch. This branch accepts
question text; its name is not an MMTab task filter. MMTab structure tasks are not
converted into the native bounding-box recognition task, and no box-to-answer
conversion is added. Original task/dataset labels are retained for scoring.

This is cross-task MMTab evaluation using TabPedia's official inference pipeline,
not reproduction of the original paper's benchmark settings. The earlier
`official-v1` TQA-only restriction is withdrawn. Do not use those results as a
full MMTab evaluation or combine them with this run.

## Official pipeline and declared loading adaptations

The backend imports the installed `code/eval/eval_TabPedia.py` and calls its
`TabPedia_dataset`, `generate_table_vqa_qa` through the dataset, `tabpedia_collate_fn`
and `Eval.predict`. Image markers, chat formatting, learned tokens, dual-image
preprocessing, tokenization, generation and decoding use those official methods.
Dataset `answers` is an empty placeholder; benchmark reference answers are never
passed to inference. The official method appends its own image marker. An input
already containing that marker is rejected instead of silently edited.

Generation follows the official QA launcher: greedy, `max_new_tokens=3000`,
`repetition_penalty=1.1`. Official `temperature=0.7` is retained but inactive with
`do_sample=False`; the warning is expected. Official tokenizer truncation is
retained. No adapter-side output-budget reduction is applied.

Loading retains the verified official model class with local component paths,
CPU checkpoint loading and independently verified frozen CLIP. Checkpoint keys
missing outside verified frozen CLIP, or unexpected keys, stop startup. Unused
training-only XTuner config imports are removed after checking that they are not
referenced. These are explicit loading adaptations; the wrapper is not a
byte-identical invocation of the official CLI.

Official references:
- https://github.com/sakura2233565548/TabPedia/blob/main/eval/eval_TabPedia.py
- https://github.com/sakura2233565548/TabPedia/blob/main/tools/dataset/utils.py
- https://github.com/sakura2233565548/TabPedia/blob/main/eval_TabPedia.sh

## First compare the official and wrapped entry points

```bash
conda activate tabpedia
cd /nc1test1/lwj/strategy/main-test/tabpedia-7b
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cusparse/lib:$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES=0 python verify_official.py official
CUDA_VISIBLE_DEVICES=0 python verify_official.py adapter
python compare_traces.py
```

Traces go to `outputs/official_compare_v3/`, separately from older comparisons.
The checker requires identical input IDs, masks, image tensor hashes, generation
parameters and output tokens on three bundled QA examples. Investigate a mismatch
before running the benchmark. Passing these examples does not establish MMTab accuracy.

## Smoke, full inference and scoring

```bash
bash test.sh smoke --gpus 0
bash score.sh --run outputs/official-v2-smoke
# After inspecting the comparison and smoke predictions:
bash test.sh full --gpus 0,1,2,3
bash score.sh --run outputs/official-v2-full
# Optional raw official MMTab scoring alongside V2 normalization:
bash score.sh --run outputs/official-v2-full --normalization raw
```

Smoke selects four per (task_type, dataset_name), seed 42: 368 samples for the
current dataset. Full covers all 49,726 annotations. `coverage.json` records the
full eligible scope; `manifest.json` records the actual selected rows and run mode.

Repeat the same command to resume; GPU allocation may change. Every attempt is
atomically saved and fsynced. Completed/error attempts are skipped; `--retry-errors`
retries errors and archives their old records. Corrupt records stop resume.
Changed inputs, code, environment or configuration require a new `--run-name`.
Each GPU worker displays tqdm progress, rate and ETA for remaining samples.
One complete model is loaded per GPU.

```bash
bash test.sh full --gpus 0 --retry-errors
bash test.sh export --run-name official-v2-full
```

Outputs default to `outputs/official-v2-smoke/` and `outputs/official-v2-full/`.
Old `outputs/full/` and `outputs/official-full/` remain untouched. A changed protocol
cannot resume into their manifests. Results contain `manifest.json`, `coverage.json`,
`samples/`, `predictions.jsonl` and `summary.json`.

Scoring retains frozen MMTab functions, V2 symmetric normalization and separate
HTML/Markdown/LaTeX TEDS. No new model-specific answer conversion is introduced.
Incomplete runs and mock runs are rejected. Full scoring requires every annotation
ID, including non-QA tasks. Missing ToTTo test references remain unavailable;
metric exceptions remain explicit, not silently reported as zero. Output locations:
`metrics_normalized_repaired/` for V2 with answer-key case and TEDS range repairs, `metrics/` for raw, containing `METRICS.md`,
`SUMMARY.tsv` and `metrics.json`.

CPU tests: `python -m unittest discover -p 'test_*.py'` with scoring dependencies.
GPU equivalence and actual benchmark quality must be checked on the remote machine.
