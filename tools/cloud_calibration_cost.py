"""Attach measured cloud calibration costs to the existing L10 cost report.

python3 tools/cloud_calibration_cost.py reports/calibration-l09_labels-TIMESTAMP.json
Prices are pinned in reports/l10-homework/cloud-pricing.json; no API calls.
"""
import json
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def summarize(report, pricing):
    if report['judge_model'] != pricing['judge_model']:
        raise ValueError('Pricing model differs from measured model')
    judgments = [j for c in report['cases'] for j in c['judgments']]
    calls = len(judgments)
    if not calls or calls != len(report['cases']) * report['runs']:
        raise ValueError('Expected a complete calibration')
    totals = {'input_tokens': 0, 'output_tokens': 0}
    costs = []
    for j in judgments:
        usage = j.get('usage')
        if not isinstance(usage, dict):
            raise ValueError('Missing API usage; cannot estimate cost')
        if any(usage.get(k, 0) for k in ('cache_creation_input_tokens', 'cache_read_input_tokens')):
            raise ValueError('Cached tokens require separate pricing; this run must be uncached')
        for field, expected in (('service_tier', 'standard'),
                                ('inference_geo', 'global'), ('speed', 'standard')):
            if field in usage and usage[field] != expected:
                raise ValueError(f'Nonstandard {field} requires separate pricing')
        cost = Decimal(0)
        for field in totals:
            count = usage.get(field)
            if type(count) is not int or count < 0:
                raise ValueError(f'Missing or invalid {field}')
            totals[field] += count
            rate = pricing[field.removesuffix('_tokens') + '_usd_per_million_tokens']
            cost += Decimal(count) * Decimal(str(rate)) / Decimal(1_000_000)
        costs.append(cost)
    elapsed = report['elapsed_seconds']
    if elapsed <= 0:
        raise ValueError('Expected positive measured elapsed_seconds')
    total_cost = sum(costs, Decimal(0))
    return {
        'judge_model': report['judge_model'], 'calibration_calls': calls,
        'calibration_seconds': elapsed, 'seconds_per_call': elapsed / calls,
        'usage': totals, 'calibration_money_usd': float(total_cost),
        'money_usd_per_call': float(total_cost / calls),
        'min_money_usd_per_call': float(min(costs)),
        'max_money_usd_per_call': float(max(costs)),
        'usage_calls': [calls, calls],
        'pricing': pricing,
        'timing_scope': 'Sequential calibration wall time, including HTTP, retries, validation and checkpoints',
        'release_scope': 'Estimate using calibration mean; release was not run and answer lengths may differ',
    }


def main():
    path = Path(sys.argv[1])
    if not path.is_absolute():
        path = ROOT / path
    pricing_path = ROOT / 'reports/l10-homework/cloud-pricing.json'
    cost_path = ROOT / 'reports/l10-homework/cost.json'
    cloud = summarize(json.loads(path.read_text()), json.loads(pricing_path.read_text()))
    cost = json.loads(cost_path.read_text())
    local_report = json.loads((ROOT / cost['local_report']).read_text())
    cloud_report = json.loads(path.read_text())
    for key in ('set_hash', 'rubric_version', 'judge_prompt_hash', 'runs'):
        if cloud_report[key] != local_report[key]:
            raise ValueError(f'Cloud/local calibration mismatch: {key}')
    cloud['report'] = str(path.relative_to(ROOT))
    for prefix, count in (
            ('release', cost['actual_release_evaluations']),
            ('planned_release', cost['planned_release_evaluations']),
            ('release_10x', cost['actual_release_evaluations'] * 10),
            ('planned_release_10x', cost['planned_release_evaluations'] * 10)):
        cloud[prefix + '_calls'] = count
        cloud[prefix + '_seconds'] = cloud['seconds_per_call'] * count
        cloud[prefix + '_money_usd'] = cloud['money_usd_per_call'] * count
    cost['cloud'] = cloud
    cost['cloud_money_usd'] = cloud['calibration_money_usd']
    cost['cloud_seconds'] = cloud['calibration_seconds']
    cost['money_scope'] = 'Local inference API fee only; cloud list-price estimate from actual API usage. Hardware, electricity and operations not measured.'
    cost_path.write_text(json.dumps(cost, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(cloud, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
