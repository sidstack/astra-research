"""Recompute paired static scores from the published CSV. No GPU required."""
import csv
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(file):
    with (ROOT / file).open() as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def total(records, field):
    return sum(int(row[field]) for row in records)


def main():
    arms = {'stock': {}, 'noop': {}, 'wv_h0_50': {}, 'wv_h0_25': {}}
    for row in read('static.csv'):
        arm = arms[row['arm']]
        key = row['suite'], int(row['case'])
        check(key not in arm, key)
        check(0 <= int(row['strict']) <= int(row['pass']) <= 1, key)
        check(0 <= int(row['reasoning']) <= int(row['tokens']), key)
        check(all(row[k] in ('0','1') for k in ('capped','plan_copy','scale1000')), key)
        arm[key] = row
    stock, noop, half, quarter = arms.values()
    check(stock.keys() == noop.keys() == half.keys() and len(stock) == 172, 'full panel')
    check(quarter.keys() < stock.keys() and len(quarter) == 53, 'partial panel')
    check(Counter(s for s, _ in quarter) == {'json_interf':20,'fresh_oor_t':24,'sensor':9}, 'prefix')
    for k in stock:
        check(all(stock[k][f] == noop[k][f] for f in stock[k] if f not in ('arm','ms')), k)
    def score(a, keys):
        rows = [a[k] for k in keys]
        return tuple(total(rows, f) for f in ('pass','strict','tokens','reasoning','capped'))
    check(score(stock, stock) == (123,103,33787,29769,3), 'stock')
    check(score(half, stock) == (120,88,91527,86988,11), 'half')
    check(score(quarter, quarter) == (24,14,78095,76765,2), 'quarter')
    for name, arm in arms.items():
        print(name, 'completed', len(arm), score(arm,arm), 'matched 53', score(arm,quarter))
    for suite in sorted(set(k[0] for k in stock)):
        keys = [k for k in stock if k[0] == suite]
        print(suite, len(keys), score(stock,keys)[:2], score(half,keys)[:2])
    pooled = [k for k in stock if k[0] in ('json_interf','fresh_oor_t')]
    changes = Counter(int(half[k]['pass']) - int(stock[k]['pass']) for k in pooled)
    wins, losses = changes[1], changes[-1]
    check((len(pooled), wins, losses) == (44,14,2), 'paired changes')
    n = wins + losses
    p = min(1, 2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    print('JSON pooled', score(stock,pooled)[:2], score(half,pooled)[:2], 'raw exact p', p)
    for row in read('live.csv'):
        check(0 <= int(row['strict']) <= int(row['geometry']) <= int(row['n']), row)
    for row in read('../astra04/completion.csv'):
        ba = 50*(int(row['stop'])/32 + 1 - int(row['early'])/256)
        check(abs(ba - float(row['balanced_accuracy_pct'])) <= .00051, row)


if __name__ == '__main__':
    main()
