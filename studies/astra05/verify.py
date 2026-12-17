"""Recompute the complete-pair tables from anonymous per-command outcomes."""
from collections import defaultdict
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def panel_counts(rows, arms):
    pairs = defaultdict(dict)
    for row in rows:
        pair = pairs[row['image_no']]
        turn = int(row['turn'])
        if turn in pair or turn not in (-1, 1):
            raise ValueError("Duplicate or unexpected command")
        pair[turn] = [int(row[a]) for a in arms]
        if any(hit not in (0, 1) for hit in pair[turn]):
            raise ValueError("Expected binary outcomes")
    if any(set(p) != {-1, 1} for p in pairs.values()):
        raise ValueError("Incomplete command pair")
    scores = {a: [p[1][i] + p[-1][i] for p in pairs.values()] for i, a in enumerate(arms)}
    edit = scores['multiply23']
    out = dict(images=len(pairs), scores={}, changes={})
    for arm, baseline in scores.items():
        out['scores'][arm] = [sum(baseline), baseline.count(2)]
        matrix = [[0]*3 for _ in range(3)]
        for b, e in zip(baseline, edit):
            matrix[b][e] += 1
        out['changes'][arm] = dict(
            matrix_rows_reference_columns_edited_0_1_2=matrix,
            new_pairs=matrix[0][2]+matrix[1][2],
            lost_pairs=matrix[2][0]+matrix[2][1])
    out.update(dict.fromkeys(['new_over_both_parents', 'lost_from_both_parents',
                             'exclusive_edited', 'lost_from_all'], 0))
    for i, hits in enumerate(edit):
        parents = [scores[a][i] == 2 for a in ('base', 'pi')]
        controls = [s[i] == 2 for a, s in scores.items() if a != 'multiply23']
        out['new_over_both_parents'] += hits == 2 and not any(parents)
        out['lost_from_both_parents'] += hits < 2 and all(parents)
        out['exclusive_edited'] += hits == 2 and not any(controls)
        out['lost_from_all'] += hits < 2 and all(controls)
    return out


def main():
    by_panel = defaultdict(list)
    with (DATA / 'outcomes.csv').open(newline='') as f:
        rows = csv.DictReader(f)
        arms = rows.fieldnames[4:]
        for row in rows:
            by_panel[row['panel']].append(row)
    actual = {k: panel_counts(v, arms) for k, v in by_panel.items()}
    if actual != json.loads((DATA / 'pairs.json').read_text()):
        raise SystemExit("Outcome records disagree with the published transitions")
    for arm in arms:
        changes = [r['changes'][arm] for r in actual.values()]
        print(arm, 'complete', sum(r['scores'][arm][1] for r in actual.values()),
              'gained', sum(r['new_pairs'] for r in changes),
              'lost', sum(r['lost_pairs'] for r in changes))


if __name__ == '__main__':
    main()
