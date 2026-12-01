import ast, json, os
from pathlib import Path
from data import digest, save
ROOT=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text(encoding="utf-8"))

def templates():
    result = {}
    for stage in (1, 2, 3):
        path = ROOT / "official" / f"eval_mmtab_vllm_tablegls_stage{stage}.py"
        result[stage] = {n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id.startswith("PROMPT")}
    return result

def prompt(stage, row, prior, ts):
    ds = row["dataset_name"] if row["task_type"] == "TQA" else "__task__"
    question_sets = ("AIT-QA", "TabMCQ", "HiTab", "WTQ", "TAT-QA")
    if stage < 3:
        kw = {}
        if stage == 2:
            plan = prior.replace("```json", "").replace("```", "").strip()
            kw["reasoning_plan"] = plan if plan.endswith("}") else "N/A"
        if ds in question_sets:
            text = ts[stage]["PROMPT1"].format(question=row["original_query"], **kw)
        else:
            text = ts[stage]["PROMPT2"].format(task=row["question"].replace("e.g.,", "for example,"), **kw)
    else:
        sub = prior.strip().split("Sub-table:")[-1].strip()
        if ds in ("AIT-QA", "TabMCQ"):
            text = ts[stage]["PROMPT1"].format(subtable=sub, question=row["question"] if ds == "TabMCQ" else row["original_query"])
        elif ds in ("HiTab", "WTQ", "TAT-QA"):
            text = ts[stage]["PROMPT2"].format(subtable=sub, question=row["original_query"])
        else:
            text = ts[stage]["PROMPT3"].format(subtable=sub, task=row["question"])
    return "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + text + "<|im_end|>\n<|im_start|>assistant\n"

def process(row, cfg, out, generate, ts):
    key = digest(row["id"].encode())
    prior = ""
    stages = []
    for stage in (1, 2, 3):
        path = out / "stages" / str(stage) / (key + ".json")
        if path.exists():
            record = read(path)
            if record["id"] != row["id"] or record["stage"] != stage:
                raise ValueError("Checkpoint ID mismatch")
        else:
            text = prompt(stage, row, prior, ts)
            answer, finish, usage = generate(text, row, stage)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Empty stage {stage} response")
            record = {"id":row["id"], "stage":stage, "answer":answer,
                      "finish_reason":finish, "usage":usage, "prompt":text}
            save(path, record)
        prior = record["answer"]
        stages.append(record)
    # Extract only an unambiguous explicit answer field; retain the original stage output.
    import normalization
    fields = [o["answer"] for o in normalization.objects(prior) if "answer" in o]
    final = prior
    parsed = bool(fields) and all(v == fields[0] for v in fields)
    if parsed:
        value = fields[0]
        final = value if isinstance(value, str) else json.dumps({"answer":value}, ensure_ascii=False)
    result = {"id":row["id"], "status":"ok", "answer":final,
              "raw_answer":prior, "answer_field_extracted":parsed,
              "finish_reason":stages[-1]["finish_reason"],
              "stage_finish_reasons":[s["finish_reason"] for s in stages],
              "usage":{k:sum(s["usage"].get(k,0) for s in stages)
                       for k in ("prompt_tokens","completion_tokens","total_tokens")}}
    save(out / "samples" / (key + ".json"), result)
    return result