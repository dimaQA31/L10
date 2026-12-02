"""compare_judges.py: порівняти два звіти calibrate_run (дві моделі судді).
  python tools/compare_judges.py reports/calibration-A.json reports/calibration-B.json
Правило: судді відрізняються, лише якщо інтервали Вілсона узгодженості не перекриваються.
Додатково: частка PASS, час прогону та кейси, де судді розійшлися.
"""
import json, sys
from math import sqrt

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d
    h = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return p, c-h, c+h, h

a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
if a.get("set_hash") != b.get("set_hash"):
    sys.exit("Cannot compare judges: set hashes differ")
labels_a = {c["id"]: c["label"] for c in a["cases"]}
labels_b = {c["id"]: c["label"] for c in b["cases"]}
if labels_a != labels_b or a["runs"] != b["runs"]:
    sys.exit("Cannot compare judges: case IDs, labels or run counts differ")
if a["rubric_version"] != b["rubric_version"]:
    sys.exit("Cannot compare judges: rubric versions differ")
for r in (a, b):
    k, n = r["agreement"]; p, lo, hi, h = wilson(k, n)
    sc = r["self_consistency"]
    passes = sum(c["majority"] == "PASS" for c in r["cases"])
    elapsed = r.get("elapsed_seconds")
    elapsed_text = f"{elapsed:.3f} с" if elapsed is not None else "— (не збережено)"
    temperature_text = f'temp={r["temperature"]}'
    if not r['judge_model'].startswith('ollama:'):
        sent = [j['effective_temperature'] for c in r['cases'] for j in c.get('judgments', [])
                if 'effective_temperature' in j]
        sent_text = ('provider default (parameter omitted)' if sent and all(t is None for t in sent)
                     else str(sorted(set(map(str, sent)))) if sent else 'not recorded')
        temperature_text = f'temp_requested={r["temperature"]}; temp_sent={sent_text}'
    print(f'{r["judge_model"]:<28} узгодженість {k}/{n} = {p:.2f} ({lo:.2f}–{hi:.2f}, ±{h:.2f}); '
          f'самоузгодженість {sc[0]}/{sc[1]}; більшість PASS: {passes}/{n}; '
          f'{temperature_text}; elapsed={elapsed_text}')
(pa, loa, hia, _), (pb, lob, hib, _) = (wilson(*r["agreement"]) for r in (a, b))
overlap = max(loa, lob) <= min(hia, hib)
print("інтервали перекриваються: судді за цим набором НЕ розрізняються" if overlap
      else "інтервали не перекриваються: різниця між суддями статистично помітна")
ca = {c["id"]: c for c in a["cases"]}
diff = [i for i, c in ((c["id"], c) for c in b["cases"]) if i in ca and ca[i]["majority"] != c["majority"]]
print("кейси з різним вердиктом:", diff or "немає")
