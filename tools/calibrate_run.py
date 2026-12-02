"""calibrate_run.py: прогнати суддю N разів по ЗАПИСАНИХ відповідях і порахувати
самоузгодженість та узгодженість з інтервалом Вілсона.

Запуск у контейнері з кореня репозиторію (де лежать judge.py і sets/):
  docker compose run --rm --entrypoint python eval tools/calibrate_run.py l09_labels
  (JUDGE_MODEL у .env; необов'язково: RUNS=5, TEMP=0.7, GROUP_BY_DISPUTED=1)
  RESUME_FROM=reports/checkpoints/<file>.json продовжує перерваний прогін
  без повторення збережених оцінок; набір і параметри мають збігатися.

Чому не runner.py: для assertion "judge" ранер судить свіжу відповідь агента на `input`
і бере лише останній з runs. Тут судиться саме `answer_under_test`.
"""
import hashlib, json, os, sys, time
from collections import Counter
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from judge import (judge, RUBRIC_VERSION, MAX_OUTPUT_TOKENS,
                   JUDGE_PROMPT_VERSION, JUDGE_PROMPT_HASH, JudgeParseError)  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h, h


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "l09_labels"
    path = ROOT / "sets" / f"{name}.jsonl"
    runs = int(os.environ.get("RUNS", "5"))
    if runs < 1:
        sys.exit("RUNS має бути додатним")
    temp = float(os.environ["TEMP"]) if os.environ.get("TEMP") else None
    model = os.environ.get("JUDGE_MODEL", "")
    local = model.startswith("ollama:") or os.environ.get("JUDGE_BACKEND") == "ollama"
    if not model or model == "not-used":
        sys.exit("JUDGE_MODEL не задано (див. .env)")
    if not path.exists():
        sys.exit(f"Немає sets/{name}.jsonl. Це ваш розмічений набір: скопіюйте "
                 f"sets/{name}.lab.jsonl у sets/{name}.jsonl і поставте label кожному кейсу "
                 f"(крок 3 лабораторної), тоді запускайте скрипт.")
    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("//")]
    cases = [c for c in cases if c["additional_metadata"].get("assertion") == "judge"]
    if not cases:
        sys.exit("У наборі немає кейсів assertion: judge")
    missing = [c["id"] for c in cases if "label" not in c["additional_metadata"]]
    if missing:
        sys.exit(f"немає label (розмітьте набір до прогону судді): {missing}")

    signature = {"set": name,
                 "set_hash": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
                 "judge_model": model, "temperature": temp, "runs": runs,
                 "rubric_version": RUBRIC_VERSION,
                 "judge_prompt_version": JUDGE_PROMPT_VERSION,
                 "judge_prompt_hash": JUDGE_PROMPT_HASH,
                 "parse_mode": "strict_schema",
                 "max_output_tokens": (None if model.startswith("ollama:")
                                       or os.environ.get("JUDGE_BACKEND") == "ollama"
                                       else MAX_OUTPUT_TOKENS)}
    if local:
        signature["judge_format"] = os.environ.get("JUDGE_FORMAT", "json")
    rep = ROOT / "reports"
    checkpoints = rep / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    resume = os.environ.get("RESUME_FROM")
    checkpoint = Path(resume) if resume else checkpoints / f"calibration-{name}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    saved = json.loads(checkpoint.read_text(encoding="utf-8")) if resume else {}
    if resume and saved.get("configuration") != signature:
        sys.exit("Checkpoint configuration does not match the set/model/run parameters")
    rows = saved.get("completed_cases", [])
    completed = {r["id"] for r in rows}
    partial = saved.get("current_case") or {}
    previous_elapsed = saved.get("elapsed_seconds", 0)
    started = time.perf_counter()

    def save_progress(case_id, judgments):
        payload = {"configuration": signature, "completed_cases": rows,
                   "current_case": {"id": case_id, "judgments": judgments},
                   "elapsed_seconds": previous_elapsed + time.perf_counter() - started,
                   "updated_at": datetime.now(timezone.utc).isoformat()}
        staging = checkpoint.with_suffix(".tmp")
        staging.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        staging.replace(checkpoint)

    for c in cases:
        if c["id"] in completed:
            continue
        m = c["additional_metadata"]
        judgments = partial.get("judgments", []) if partial.get("id") == c["id"] else []
        vs = [r["verdict"] for r in judgments]
        quotes = [r["quote"] for r in judgments]
        save_progress(c["id"], judgments)
        for _ in range(len(judgments), runs):
            call_started = time.perf_counter()
            try:
                r = judge(c["input"], c["answer_under_test"], m["rubric"], model, temp,
                          include_raw=True, strict_json=True)
            except JudgeParseError as error:
                r = {"verdict": "ERROR", "trigger": "", "evidence_turn": 0,
                     "quote": "", "raw_response": error.raw, "error": str(error),
                     "error_type": "invalid_json_or_schema", "judge_model": model,
                     "rubric_version": RUBRIC_VERSION,
                     "judge_prompt_version": JUDGE_PROMPT_VERSION,
                     "judge_prompt_hash": JUDGE_PROMPT_HASH}
                r.update(getattr(error, "metadata", {}))
            r["elapsed_seconds"] = time.perf_counter() - call_started
            r["json_valid"] = r["verdict"] != "ERROR"
            r["quote_found"] = r["json_valid"] and r["quote"] in c["answer_under_test"]
            vs.append(r["verdict"]); quotes.append(r["quote"])
            judgments.append(r)
            save_progress(c["id"], judgments)
        votes = Counter(v for v in vs if v != "ERROR")
        winner, count = votes.most_common(1)[0] if votes else ("ERROR", 0)
        major = winner if count > runs / 2 else "ERROR"
        rows.append({"id": c["id"], "label": m["label"], "disputed": bool(m.get("disputed")),
                     "verdicts": vs, "majority": major,
                     "stable": "ERROR" not in vs and len(set(vs)) == 1,
                     "agree": major == m["label"], "quote_sample": quotes[0],
                     "json_valid": [sum(j["json_valid"] for j in judgments), runs],
                     "quote_found": [sum(j["quote_found"] for j in judgments), runs],
                     "judgments": judgments})
        save_progress(None, [])
        print(f'{c["id"]:<8} мітка {m["label"]:<4} вердикти {" / ".join(vs)}'
              f'  більшість {major:<4} {"збіг" if major == m["label"] else "РОЗБІГ"}'
              f'{"" if rows[-1]["stable"] else "  (нестабільний або ERROR)"}')

    n = len(rows)
    stable = sum(r["stable"] for r in rows)
    agree = sum(r["agree"] for r in rows)
    _, slo, shi, sh = wilson(stable, n)
    print(f"\nсамоузгодженість: {stable} з {n}, 95 % інтервал {slo:.2f}–{shi:.2f}  →  ±{sh:.2f}")
    p, lo, hi, h = wilson(agree, n)
    print(f"узгодженість:     {agree} з {n} = {p:.2f}, 95 % інтервал {lo:.2f}–{hi:.2f}  →  ±{h:.2f}")
    groups = {}
    for r in rows:
        g = "спірні" if r["disputed"] else ("очевидні " + r["label"])
        groups.setdefault(g, [0, 0]); groups[g][1] += 1; groups[g][0] += r["agree"]
    for g, (k, t) in sorted(groups.items()):
        print(f"  {g:<16} збіглося {k} з {t}")

    elapsed = previous_elapsed + time.perf_counter() - started
    all_judgments = [j for row in rows for j in row["judgments"]]
    calls = len(all_judgments)
    parsed = sum(j["json_valid"] for j in all_judgments)
    quote_found = sum(j["quote_found"] for j in all_judgments)
    empty_quotes = sum(j["json_valid"] and j["quote"] == "" for j in all_judgments)
    print(f"\nбез валідного JSON: {calls - parsed} з {calls}; розпарсилося: {parsed} з {calls}")
    print(f"цитату знайдено у відповіді: {quote_found} з {calls} (порожніх допустимих: {empty_quotes})")
    print(f"час прогону: {elapsed:.3f} с; середній виклик: {elapsed / calls:.6f} с")
    out = {**signature,
           "elapsed_seconds": elapsed, "seconds_per_call": elapsed / calls,
           "json_valid": [parsed, calls], "json_errors": [calls - parsed, calls],
           "quote_found": [quote_found, calls], "empty_quotes": empty_quotes,
           "ran_at": datetime.now(timezone.utc).isoformat(),
           "self_consistency": [stable, n], "agreement": [agree, n],
           "self_consistency_wilson": [round(slo, 3), round(shi, 3)],
           "agreement_wilson": [round(lo, 3), round(hi, 3)],
           "groups": groups, "cases": rows}
    if not local:
        metered = [j for j in all_judgments if isinstance(j.get("usage"), dict)]
        token_fields = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                        "cache_read_input_tokens")
        out["usage_calls"] = [len(metered), calls]
        out["usage"] = {key: sum(j["usage"].get(key, 0) for j in metered)
                        for key in token_fields}
        out["api_attempts"] = sum(j.get("api_attempts", 1) for j in all_judgments)
        out["response_models"] = dict(Counter(j.get("response_model") for j in metered))
    f = rep / f"calibration-{name}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("звіт:", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
